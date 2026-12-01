"""Run one extraction or one retrieval phase on the assigned host."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = "3fcf048cea1f9bd2942cc2e88570bee9ac0920d9"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inventory():
    with gzip.open(HERE / "cohort.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    check(len(rows) == len({r["pdf_name"] for r in rows}) == 10000, "Document count differs")
    check(sum(r["physical_page_count"] for r in rows) == 213538, "Physical page count differs")
    return rows


def ids(rows):
    return {f"{Path(r['pdf_name']).stem}_{i}" for r in rows for i in range(1, r["physical_page_count"] + 1)}


def paths(rows):
    root = Path(os.environ["DC10K_PDFS"])
    files = {p.name: p for p in root.rglob("*.pdf")}
    # Resolve duplicate basenames explicitly before using a mirror.
    check(len(files) == sum(1 for _ in root.rglob("*.pdf")), "Duplicate PDF basenames on SSD")
    return [files[r["pdf_name"]] for r in rows]


def devices():
    assigned = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    check(len(set(assigned)) == len(assigned) == 8 and all(s.startswith("GPU-") for s in assigned),
          "Assign eight distinct GPU UUIDs")
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                         "--format=csv,noheader"], text=True)
    check(set(assigned).isdisjoint(processes.splitlines()), "Assigned GPU is in use")
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    check(set(assigned) <= set(inventory.splitlines()), "Assigned device missing on host")
    return assigned


def extract(args, rows):
    import ray
    from nemo_retriever.common.params.models import BatchTuningParams, ExtractParams, ParseParams
    from nemo_retriever.common.ray_resource_hueristics import gather_cluster_resources
    from nemo_retriever.graph.executor import RayDataExecutor
    from nemo_retriever.graph.ingestor_runtime import build_graph, batch_tuning_to_node_overrides
    from nemo_retriever.operators.extract.parse import nemotron_parse

    repo = Path(nemotron_parse.__file__).resolve().parent
    git = lambda *opts: subprocess.check_output(["git", "-C", str(repo), *opts], text=True).strip()
    check(not git("status", "--porcelain", "--untracked-files=no"), "Tracked NRL changes in working tree")
    sha = git("rev-parse", "HEAD")
    matrix = json.loads((HERE / "matrix.json").read_text())
    arm = matrix[args.arm]
    check(sha.startswith(arm["commit"]), f"Wrong NRL checkout for {args.arm}: {sha}")
    files = paths(rows)
    expected = ids(rows)
    pool = devices()
    cpu = int(os.environ["RAY_CPU_SLOTS"])
    check(8 < cpu <= len(os.sched_getaffinity(0)), "CPU allocation mismatch")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    ray.init(address="local", num_cpus=cpu, num_gpus=8, include_dashboard=False,
             object_store_memory=int(os.environ["OBJECT_STORE_GIB"]) * 1024**3)
    try:
        parse = ParseParams(model="nvidia/Nemotron-3.5-Parse", **({"detect_repetition": True} if arm["guard"] else {}))
        params = ExtractParams(method="nemotron_parse", parse=parse, nemotron_parse_dflash_tokens=arm["draft"],
                               batch_tuning=BatchTuningParams(nemotron_parse_workers=8, gpu_nemotron_parse=1))
        overrides = batch_tuning_to_node_overrides(params, None, cluster_resources=gather_cluster_resources(ray), extraction_mode="pdf")
        graph = build_graph(extract_params=params)
        executor = RayDataExecutor(graph, node_overrides=overrides)
        start = time.monotonic()
        with (dest / "pages.jsonl").open("x") as stream:
            for batch in executor.build_dataset([str(f) for f in files]).iter_batches(batch_format="pyarrow"):
                for row in batch.select(["path", "page_number", "nemotron_parse_v1_2", "ordered_page_text", "text"]).to_pylist():
                    key = f"{Path(row['path']).stem}_{row['page_number']}"
                    expected.remove(key)
                    meta = row["nemotron_parse_v1_2"] or {}
                    completion = meta.get("completion") or {}
                    reason = completion.get("finish_reason")
                    text = row["ordered_page_text"]
                    if text is None:
                        text = row["text"] or ""
                    status = "valid_populated" if text.strip() else "valid_empty"
                    if meta.get("error") or completion.get("status") != "complete":
                        status = "failed"
                    record = dict(page_id=key, text=text, status=status, completion=completion, error=meta.get("error"))
                    if reason == "repetition":
                        record["raw_response"] = meta.get("raw_response")
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        check(not expected, "Missing pages")
        counts = Counter()
        failure_reasons = Counter()
        seen = set()
        with (dest / "pages.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                check(row["page_id"] not in seen, "Duplicate persisted page")
                seen.add(row["page_id"])
                counts[row["status"]] += 1
                if row["status"] == "failed":
                    failure_reasons[row["completion"].get("finish_reason") or "other"] += 1
        check(seen == ids(rows), "Readback differs from manifest")
        elapsed = time.monotonic() - start
        result = dict(commit=sha, arm=args.arm, gpu_uuids=pool, cpu_slots=cpu, counts=counts,
                      failure_reasons=failure_reasons, object_store_gib=int(os.environ["OBJECT_STORE_GIB"]),
                      config=params.model_dump(mode="json"), overrides=overrides, seconds=elapsed,
                      populated_pps=counts["valid_populated"]/elapsed, clock="graph submission through file readback")
        (dest / "extraction.json").write_text(json.dumps(result, indent=2, default=str))
    finally:
        ray.shutdown()


def score(args, rows):
    pool = devices()
    sys.path.insert(0, str(HERE / "scorer"))
    import evaluate_3k as ev
    from evaluate import model_snapshot
    model_snapshot()
    p = args.output
    receipt = json.loads((p / "extraction.json").read_text())
    check(receipt["gpu_uuids"] == pool, "GPU allocation differs from extraction")
    with (p / "pages.jsonl").open() as stream:
        pages = [json.loads(line) for line in stream]
    check(len(pages) == len(ids(rows)) and {r["page_id"] for r in pages} == ids(rows), "Scoring inventory differs")
    labels = HERE / "labels"
    read = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
    queries = {r["query_id"]: r["query"] for r in read(labels / "queries.jsonl")}
    audit = {r["query_id"]: r for r in read(labels / "query-audit.jsonl")}
    qrels = json.loads((labels / "qrels.json").read_text())
    check(len(queries) == 1347 and queries.keys() == audit.keys() == qrels.keys(), "Judgments differ")
    arms = {receipt["arm"]: pages}
    inputs, indexes = ev.graph_inputs(queries, arms)
    out = p / "evaluation"
    out.mkdir(exist_ok=False)
    vectors, actors = ev.embed(inputs, pool, out)
    result = ev.score(vectors, queries, qrels, audit, arms, indexes)
    (out / "scores.json").write_text(json.dumps(dict(actors=actors, model=ev.MODEL, revision=ev.REVISION, arms=result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("phase", choices=["inventory", "verify-ssd", "extract", "score"])
    parser.add_argument("--arm", default="main")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="First 32 frozen PDFs, extraction only")
    args = parser.parse_args()
    rows = inventory()
    if args.smoke:
        check(args.phase == "extract", "--smoke applies only to extraction")
        rows = rows[:32]
    if args.phase == "verify-ssd":
        for row, file in zip(rows, paths(rows), strict=True):
            with file.open("rb") as stream:
                check(hashlib.file_digest(stream, "sha256").hexdigest() == row["pdf_sha256"], str(file))
    elif args.phase in ("extract", "score"):
        if args.output is None:
            parser.error("--output required")
        (extract if args.phase == "extract" else score)(args, rows)
    print(f"{args.phase} complete, {len(rows)} documents")
