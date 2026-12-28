# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from benchmarking.scripts.dedup_retention_audit import final_keepers, prepare, score

if TYPE_CHECKING:
    from pathlib import Path


def test_audit_compares_against_final_survivor(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline.jsonl"
    baseline.write_text(
        '{"removed_id":"b","keeper_id":"a"}\n{"removed_id":"c","keeper_id":"b"}\n',
        encoding="utf-8",
    )
    verifier = tmp_path / "verifier.jsonl"
    verifier.write_text('{"removed_id":"b","keeper_id":"a"}\n', encoding="utf-8")
    packet = prepare({"baseline": baseline, "verifier": verifier}, size=2, seed=42)
    assert packet["sample"][1] == {"source_id": "c", "keepers": {"baseline": "a", "verifier": "c"}}

    assessments = [
        {
            "source_id": "b",
            "units": [{"unit_id": "condition", "importance": "useful", "coverage": {"a": "uncertain"}}],
        },
        {
            "source_id": "c",
            "units": [{"unit_id": "limit", "importance": "protected", "coverage": {"a": "changed"}}],
        },
    ]
    arms = score(packet, assessments)["arms"]
    assert arms["baseline"]["protected_units_lost_or_changed"] == 1
    assert arms["verifier"]["protected_units_lost_or_changed"] == 0
    assert arms["verifier"]["confirmed_preservation_fraction"] == 0.5
    assert arms["verifier"]["important_units"]["uncertain"] == 1

    with pytest.raises(ValueError, match="Missing assessments"):
        score(packet, assessments[:1])


def test_cycles_cannot_supply_a_keeper(tmp_path: Path) -> None:
    edges = tmp_path / "cycle.jsonl"
    edges.write_text(
        "".join(
            json.dumps({"removed_id": source, "keeper_id": keeper}) + "\n"
            for source, keeper in (("a", "b"), ("b", "a"))
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="contains a cycle"):
        final_keepers(edges)
