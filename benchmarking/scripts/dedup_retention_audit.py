# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare information retention across deduplication runs with a shared audit sample."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

MIN_ARMS = 2


def jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def final_keepers(path: Path) -> dict[str, str]:
    """Resolve removal edges to the actual surviving document."""
    edges = {}
    for row in jsonl(path):
        source, keeper = row["removed_id"], row["keeper_id"]
        if not all(isinstance(value, str) and value for value in (source, keeper)):
            msg = f"{path}: IDs must be nonempty strings"
            raise ValueError(msg)
        if source in edges:
            msg = f"{path}: repeated removal for {source!r}"
            raise ValueError(msg)
        edges[source] = keeper

    resolved = {}
    for source in edges:
        pending = set()
        current = source
        while current in edges and current not in resolved:
            if current in pending:
                msg = f"{path}: removal chain contains a cycle through {current!r}"
                raise ValueError(msg)
            pending.add(current)
            current = edges[current]
        survivor = resolved.get(current, current)
        resolved.update(dict.fromkeys(pending, survivor))
    return resolved


def prepare(arms: dict[str, Path], size: int, seed: int) -> dict[str, Any]:
    """Sample affected source documents once, then replay all arms on the same IDs."""
    if len(arms) < MIN_ARMS or size < 1:
        msg = "Provide at least two arms and a positive sample size"
        raise ValueError(msg)
    keepers = {name: final_keepers(path) for name, path in arms.items()}
    affected = sorted(set().union(*(set(edges) for edges in keepers.values())))
    if not affected:
        msg = "No documents were removed in any arm"
        raise ValueError(msg)
    rng = random.Random(seed)  # noqa: S311 - The audit sample must be reproducible.
    sampled = sorted(rng.sample(affected, min(size, len(affected))))
    return {
        "seed": seed,
        "affected_documents": len(affected),
        "arm_removal_counts": {name: len(edges) for name, edges in keepers.items()},
        "sample": [
            {
                "source_id": source,
                "keepers": {name: edges.get(source, source) for name, edges in keepers.items()},
            }
            for source in sampled
        ],
    }


def score_document(
    source: str, keepers: dict[str, str], units: list[dict[str, Any]], results: dict[str, Counter[str]]
) -> None:
    if not units:
        msg = f"{source!r}: no assessed units"
        raise ValueError(msg)
    required_keepers = set(keepers.values()) - {source}
    unit_ids = set()
    lost = set()
    unresolved = set()
    for unit in units:
        unit_id, kind, judgments = unit["unit_id"], unit["importance"], unit["coverage"]
        if not unit_id or unit_id in unit_ids or kind not in {"protected", "useful", "boilerplate"}:
            msg = f"{source!r}: invalid or repeated unit {unit_id!r}"
            raise ValueError(msg)
        unit_ids.add(unit_id)
        if set(judgments) != required_keepers or any(
            value not in {"covered", "missing", "changed", "uncertain"} for value in judgments.values()
        ):
            msg = f"{source!r}, {unit_id!r}: expected one valid judgment per final keeper"
            raise ValueError(msg)

        for arm, keeper in keepers.items():
            status = "covered" if keeper == source else judgments[keeper]
            results[arm][f"{kind}_{status}"] += 1
            if kind == "boilerplate":
                continue
            if status in {"missing", "changed"}:
                lost.add(arm)
            if status == "uncertain":
                unresolved.add(arm)

    for arm, keeper in keepers.items():
        results[arm]["documents_removed"] += int(keeper != source)
        results[arm]["documents_with_loss"] += int(arm in lost)
        results[arm]["documents_with_uncertainty"] += int(arm in unresolved)


def score(packet: dict[str, Any], assessments: Iterable[dict[str, Any]]) -> dict[str, Any]:
    expected = {item["source_id"]: item["keepers"] for item in packet["sample"]}
    results = {arm: Counter() for arm in packet["arm_removal_counts"]}
    seen = set()
    for record in assessments:
        source = record["source_id"]
        if source not in expected or source in seen:
            msg = f"Unexpected or repeated assessment for {source!r}"
            raise ValueError(msg)
        seen.add(source)
        score_document(source, expected[source], record["units"], results)

    if seen != expected.keys():
        msg = f"Missing assessments for {len(expected.keys() - seen)} sampled documents"
        raise ValueError(msg)

    summaries = {}
    for arm, counts in results.items():
        useful = {
            status: counts[f"protected_{status}"] + counts[f"useful_{status}"]
            for status in ("covered", "missing", "changed", "uncertain")
        }
        total = sum(useful.values())
        summaries[arm] = {
            "documents_audited": len(seen),
            "counts": dict(sorted(counts.items())),
            "important_units": useful,
            "confirmed_preservation_fraction": useful["covered"] / total if total else None,
            "protected_units_lost_or_changed": counts["protected_missing"] + counts["protected_changed"],
        }
    return {"arm_removal_counts": packet["arm_removal_counts"], "arms": summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="Create a common audit sample from removal decisions")
    build.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "REMOVALS_JSONL"), required=True)
    build.add_argument("--size", type=int, default=200)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--output", type=Path, required=True)
    measure = commands.add_parser("score", help="Summarize judgments from reviewed audit units")
    measure.add_argument("packet", type=Path)
    measure.add_argument("assessments", type=Path)
    measure.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        arms = {name: Path(path) for name, path in args.arm}
        if len(arms) != len(args.arm):
            parser.error("Arm names must be distinct")
        payload = prepare(arms, args.size, args.seed)
    else:
        payload = score(json.loads(args.packet.read_text(encoding="utf-8")), jsonl(args.assessments))
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump(payload, destination, indent=2)
        destination.write("\n")


if __name__ == "__main__":
    main()
