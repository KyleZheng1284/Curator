# C · Stock NRL default PDF extraction

C answers how NRL's ordinary PDF extraction and retrieval compare with Parse on the same assigned machine. A versus B isolates the Parse changes. C uses different models, GPU placement and generation semantics. Run it after the Parse experiments. This page is a protocol for the target agent. The existing Parse-only launcher and its matrix do not implement C.

## Definition and pinned models

Use NRL main `3fcf048cea1f9bd2942cc2e88570bee9ac0920d9` for C and A. If using a newer main, pin both arms there and requalify the candidate. Public `ExtractParams()` defaults to `pdfium_hybrid`, native PDF text where available, Page Elements v3, table/chart extraction and multilingual OCR v2. Table crops go through OCR. Dedicated table-structure recognition is off. A run with `use_table_structure=True` is an additional comparison and needs its own label. For this extraction-only graph the SDK resolves image crop extraction to false; page images stay on. Main defaults to a 200-DPI ceiling, fit-to-model render, JPEG quality 100. [Extraction defaults](https://github.com/NVIDIA/NeMo-Retriever/blob/3fcf048cea1f9bd2942cc2e88570bee9ac0920d9/nemo_retriever/src/nemo_retriever/common/params/models.py) · [SDK image-crop resolution](https://github.com/NVIDIA/NeMo-Retriever/blob/3fcf048cea1f9bd2942cc2e88570bee9ac0920d9/nemo_retriever/src/nemo_retriever/ingestor/plans.py)

| Phase | Model | Revision expected at this NRL base |
|---|---|---|
| C extraction | nvidia/nemotron-page-elements-v3 | `df62dbb631502575ac4d43b44d700b1674ab1d56` |
| C extraction | nvidia/nemotron-ocr-v2, multilingual | `0e83e83f17943524b90afa6c0fd82ac2bc1a40ca` |
| Retrieval for every full extraction | nvidia/Nemotron-3.5-Embed-1B-BF16 | `31c680be8801b56d4376550c678301bbb2d18f31` |

Check pinned snapshots in the target cache and record package versions, any OCR model-directory override, the actual files resolved and their hashes. Keep GPU model, eight UUIDs, CPU affinity, Ray CPU slots, host memory allowance, object store, PDF manifest and SSD paths fixed. C uses local detector/OCR models; there is no Parse vLLM process, DFlash setting, KV cache, or 0.30 GPU-memory setting for those models. Record their observed peak VRAM. A Ray GPU fraction controls scheduling; it does not impose a VRAM cap. [Model registry](https://github.com/NVIDIA/NeMo-Retriever/blob/3fcf048cea1f9bd2942cc2e88570bee9ac0920d9/nemo_retriever/src/nemo_retriever/models/hf_model_registry.py)

## Use the stock admission rules

CPU planning with 112 free Ray CPU slots, eight free GPUs and one CPU reserved for source reads produced this plan for C. It contains conversion, split, PDF extraction, page detection and OCR in that order.

| Stage | Requested concurrency | Admitted concurrency | Ray batch / model inference batch | GPU reservation per actor |
|---|---:|---:|---|---:|
| PDF extraction | 128 | 50 | 4 / — | 0 |
| Page Elements | 24 | 24 | 24 / 8 | 0.1 |
| OCR | 24 | 24 | 32 / 8 | 0.1 |

These are planner values. The two GPU pools request 4.8 logical GPU slots combined; Ray may pack them on fewer than eight physical devices. Keep the machine exclusively assigned to C, log per-device activity/peak memory and report how many devices actually worked. For a requirement of work on every physical GPU, a supplementary placement or replica-tuned arm needs its own name and score. Embedding still requires eight participating devices. On another CPU allocation regenerate the planner result.

The low-level executor needs the same default-pool metadata as stock GraphIngestor. Omitting it turns all requested pools into fixed pools and the simulated 112-CPU admission fails (139 CPUs for A and 179 for C). For all arms, use equivalent effective parameters and admission code:

```python
from nemo_retriever.common.params.models import ExtractParams
from nemo_retriever.common.ray_resource_hueristics import gather_cluster_resources
from nemo_retriever.graph.executor import RayDataExecutor, preflight_executors
from nemo_retriever.graph.ingestor_runtime import (
    batch_tuning_to_node_overrides, build_graph, default_concurrency_node_names,
)
from nemo_retriever.ingestor.plans import resolve_effective_extract_params

params = ExtractParams()  # C; start from the chosen Parse params for A/B.
params = resolve_effective_extract_params(params, caption_params=None, dedup_params=None, store_params=None)
cluster = gather_cluster_resources(ray)  # inside the dedicated initialized Ray runtime
graph = build_graph(extract_params=params)
requested = batch_tuning_to_node_overrides(params, None, cluster_resources=cluster, extraction_mode="pdf")
executor = RayDataExecutor(
    graph, node_overrides=requested, source_cpu_reservation=1,
    auto_concurrency_nodes=default_concurrency_node_names(params, None, None, None),
)
preflight_executors([executor], cluster)
# Persist requested and effective stage resources (only nodes in graph), then start the common timer.
ds = executor.build_dataset(verified_manifest_paths)
```

## C page records and retrieval

Use the identical ordered input manifest, warm filesystem policy and lazy-graph-submission-through-persisted-readback clock used for A/B. Walk the stock graph's terminal Arrow batches. Preserve the original physical key from path stem and one-based page number. Every expected key must occur exactly once. A document-level error with page zero or a missing key invalidates the throughput measurement. Preserve the diagnostic and partial run for inspection.

Read `metadata`, `page_elements_v3`, and `ocr` stage diagnostics and the top-level `error` column when present. Inspect populated errors using stock `iter_stage_errors_from_value` on a dictionary of those fields. Require per-row evidence of detector and OCR execution (including empty detections). Treat absent completion evidence as unqualified, and a reported stage error as a retained failed page even if some text survived. Store the partial text and stage/reason in the record. C has no Parse finish reason; do not feed it through the Parse-only status check.

On healthy rows with completed OCR, stock `finalize_page_regions` produces `ordered_page_text` from body/native text and structured regions. Use that finalized text for page retrieval. A table-only page with text counts as populated. A healthy page with an empty final string counts as empty. A healthy row unexpectedly missing finalized text is a schema mismatch. Exclude failed/empty pages from the index and keep all evaluation judgments in the denominator. Preserve stage errors without claiming every partial failure lost the entire page. [Stock OCR finalization](https://github.com/NVIDIA/NeMo-Retriever/blob/3fcf048cea1f9bd2942cc2e88570bee9ac0920d9/nemo_retriever/src/nemo_retriever/common/modality/ocr/shared.py) · [Ordered page construction](https://github.com/NVIDIA/NeMo-Retriever/blob/3fcf048cea1f9bd2942cc2e88570bee9ac0920d9/nemo_retriever/src/nemo_retriever/common/modality/page_postprocessing.py)

Smoke C on the same first 32 PDFs. Inspect a native-text page, a scanned page, a table-only page when present, and any blank or error; confirm the page index includes structured text exactly once. Record actual detector/OCR model paths, devices and pool sizes. For full C, require all 213,538 physical page IDs, fresh disk readback, stage error counts and clean GPU release. Once C writes the common `pages.jsonl` and `extraction.json` contract, run the existing score phase with the same Embed environment, manifest, 1,347 queries, eight embedding actors, ranking and metrics as A/B. Report C as an additional pipeline comparison, separate from the A→B optimization percentage.

**Evidence status.** CPU graph construction and admission were exercised with a synthetic resource inventory. Eight-GPU placement, full stage execution, C page projection on actual output, timing and retrieval remain target-host checks.
