# Eight-RTX DC10K comparison

**Question for the team:** how much does the combined Parse change improve native NRL Parse 3.5 on the same machine, and how do those two Parse pipelines compare with native layout/OCR on the same corpus?

**Status on December 1, 2026:** the pinned main revision was verified against upstream. Three reviewers checked the native API, placement and historical PRs. A CPU admission test exposed a blocker in the existing low-level launcher. The corrections below are documented work for the next implementation pass. A, B and C have no eight-GPU results from this campaign yet.

## Run order on the assigned host

Score every full extraction before moving to the next row, including single changes and the control repeat. Each uses the same 10,000 PDFs, 213,538 physical pages and 1,347 retrieval judgments. Use the same ordered input list without prioritizing expensive documents.

| Order | Extraction | Only change relative to A | What the result establishes |
|---:|---|---|---|
| 1 | **A · stock NRL Parse 3.5** | NRL main at `3fcf048cea1f9bd2942cc2e88570bee9ac0920d9`. Local single-pass Parse on eight TP1 actors. Guard off, stock RGB handling, native DFlash2 auto (32). | Baseline PPS, coverage and retrieval |
| 2 | Guard only | `7fe10fa6b9077abb9f3beff893a7122b170a0c30`. Stop after 200 repeats of an 8–128-token pattern. Keep the raw stopped response and mark the page failed. | Decode work saved and pages affected |
| 3 | RGB copy only | `f46623b1fb0352fcd23d9a2e89379c71c8d737dd`, guard disabled. Eliminate one decoded-array copy. | CPU-side saving with the existing blank check |
| 4 | Draft 16 only | Main SHA, set the stock DFlash2 draft-length parameter to 16. | Engine tuning effect |
| 5 | **B · combined Parse** | Candidate `f46623b1fb0352fcd23d9a2e89379c71c8d737dd`, guard on, RGB copy removed, draft 16. | Measured combined effect, including interactions |
| 6 | A repeat | Restore exact A. Score it again. | Run-to-run variation and drift |
| 7 | **C · stock default NRL** | Same main SHA as A, public SDK `ExtractParams()` on PDFs. Native PDF text, Page Elements v3 and OCR v2; table/chart extraction enabled, dedicated table-structure model and infographics off. | Separate extraction-system comparison under the same hardware and retrieval budget |

Keep A first among full jobs. Before each new graph, use a small untimed qualification on the assigned host. Run the candidate finish-reason witness separately from the blind cohort. Report B even when a single factor hurts; any later reduced stack is another named experiment. Preserve the stock PDFium path in every timed arm. A CPU test of direct rendering from an open document changed RGB pixels on 3 of 235 sampled pages. [Audit from the earlier handoff](https://github.com/KyleZheng1284/Curator/blob/d44086e19c5c5e5ebae9f0a2a1acffff185c4df0/RUNBOOK.md#why-the-renderer-stays-stock)

## Before authorizing a timed run

1. **Fix and qualify A's baseline first.** The current lower-level graph builder enables image crop extraction when passed the unresolved SDK auto value. Stock extraction-only GraphIngestor turns it off. Also pass stock automatic-pool metadata to the Ray executor. Without it the launcher asks for 139 CPUs for Parse at a 112-slot allocation; the analogous stock C graph asks for 179. The exact constructor and CPU preflight are in [DEFAULT_NRL.md](DEFAULT_NRL.md). Apply identical SDK resolution to all arms, retain the actual admitted settings and compare the planned graph with the stock SDK graph.
2. **Implement C on native output.** The bundled matrix/launcher currently supports Parse. C needs its stock row-to-passage projection, page/stage failure accounting, and the same independent output readback as A/B. The report currently requires every run's stage overrides to match A; preserve that check for the Parse runs and compare C on the common allocation and scoring contract while reporting its native stage layout. Qualify with digital text, a scanned page, tables, an empty page and a stage failure. [C page contract](DEFAULT_NRL.md)
3. **Freeze the allocation and inputs.** Use an exclusive eight-RTX allocation on local SSD. Record GPU model, total memory and eight UUIDs, CPU affinity and Ray slots, host RAM budget, object-store bytes, filesystem/cache policy, and run order. Verify the manifest and labels using the repository's INPUTS.sha256, then verify PDF contents using `python3 campaign.py verify-ssd`. Record the full NRL, candidate, handoff and evaluator commits and resolved model/draft hashes. If main advances, freeze a new common base and requalify the candidate before claiming a current-main comparison.
4. **Collect actual runtime evidence.** The SDK requests eight one-GPU Parse replicas. Verify eight distinct worker-to-GPU mappings, engine startup, DFlash configuration, selected attention backend, actual memory use and active time. Stock C can pack fractional actors on fewer devices; record that count and observed peak VRAM. Eight GPUs remain reserved to both systems. A forced spread of C would be a fourth, tuned configuration.
5. **Qualify the scorer and the resource handoff.** Release extraction actors before scoring. Use the identical pinned NRL retrieval graph and verified labels for every full output. Check all eight embedding UUIDs produced vectors, score all 1,347 queries, and save per-query rankings and per-stage times.

## Eight-device sign-off

A fresh CPU replay against the published launcher reproduced the 139-CPU Parse request. A prospective default graph constructed the same way requested 179 CPUs. The SDK-equivalent plans below both admitted at 112 slots. On the preparation host the candidate Git bundle, frozen manifest and judgment hashes verified. The target still needs its own input, memory, CUDA and placement checks.

| Phase | Evidence required from the target host | Status in the existing runner |
|---|---|---|
| Allocation | Record host, GPU model, physical memory, eight assigned UUIDs, exclusivity, CPU affinity and actual Ray resources. | Checks for eight distinct assigned UUIDs present and idle at entry. Model and capacity need a separate receipt. |
| Parse A, each ablation and B | For each of eight distinct physical UUIDs record the Ray actor and engine process, engine-ready event, and a positive count of completed inference requests on real pages. Map vLLM child processes to their owning actors. Summarize each device's busy time and peak VRAM over the same measured window including idle periods. | The launcher starts a one-second device sampler. A sampler failure can go unreported; verify the file covers the interval. The current extraction receipt records the requested UUID list and aggregate page outcomes. It lacks per-engine work attribution. |
| Default C | Record placements and actual work for both the detector and OCR pools. Report how many of the eight assigned devices did extraction work. Keep a forced-spread trial separate if requested. | The documented native pools reserve 4.8 logical GPUs. Evidence from actual C page outputs and device telemetry is pending. |
| Retrieval after each full job | Save the eight UUID/PID/vector-count entries, successful vector coverage and 1,347 scored judgments. Verify the owned GPU processes release after the final job as well as between phases. | Scorer enforces eight distinct UUID-bound embedding actors and validates every expected vector slot. Exact top-ten ranking runs on CPU after the embedding graph releases Ray. |

Jacob reported an equivalent form of placement evidence for the table-enabled layout experiment: he mapped GPU processes to actors and reported active-window busy time ranging from 86% to 93% across all eight cards. His separate Parse PR documents fractional colocated Parse and embedding actors; its 99% busy figure comes from a **single-GPU** profile. Keep those clocks, graphs and claims labeled separately. [Table-enabled layout evidence](https://github.com/NVIDIA/NeMo-Retriever/pull/2867) · [Batched Parse evidence](https://github.com/NVIDIA/NeMo-Retriever/pull/2862)

## Settings and reporting

At 112 available Ray CPUs and eight GPUs, the corrected CPU planner admitted 91 PDF rendering actors for Parse, eight local Parse replicas and 64 pages per Ray Parse batch. Each BF16 Parse engine has TP1, 128 sequences, 16,384 context, 16,384 batched tokens, 24 GiB KV and configured GPU utilization 0.30. Parse, draft, raster, prompt and generation details and exact pins are in [SETTINGS_AUDIT.md](SETTINGS_AUDIT.md).

At the same allocation, stock C admitted 50 PDF rendering actors, 24 Page Elements actors at 0.1 GPU and 24 OCR actors at 0.1 GPU. The two inference pools total 4.8 logical GPU reservations. They use detector/OCR models and have no Parse KV cache. Recompute both plans if the target CPU allocation differs; record realized placements and GPU memory separately.

For each full run, reopen the written output and reconcile every physical page. Report **populated PPS = independently verified populated pages / wall seconds from lazy graph submission through persisted page readback**. Include model startup, reading, rasterization and publication on this clock. Give retrieval its own elapsed time. Report populated, empty, failed and partial outcomes with reasons, Recall@5, Recall@10 and nDCG@10. Use the same eight-GPU Embed 1B BF16 revision and page-level ranking procedure. Keep failed pages in the inventory and their judgments in the denominator. Count each page once.

For the stand-up table use one row per run: revision, actual GPUs used, elapsed extraction seconds, populated PPS, percent versus A, failures, empties, Recall@5, Recall@10, nDCG@10 and scoring time. Percentage gain is 100 × (run PPS / A PPS − 1). Use **B versus A** for the engineering claim. Show the A repeat beside it. Treat C as the default product comparison and explain its different output and failure semantics. Compare close results against repeat variation before ranking them.

## Historical references

Jacob's eight-RTX PR reports 303 ingest pages/s for a main layout run with infographics enabled, and 186–205 for tuned Parse with embedding colocated during ingestion. Those settings and clocks differ from this extraction-plus-separate-scoring protocol. The exact commits, models, replica fractions and retrieval scores are in [PRIOR_ART.md](PRIOR_ART.md). [Upstream PR #2862](https://github.com/NVIDIA/NeMo-Retriever/pull/2862)

## Files for the target agent

- GitHub benchmark checkout: [codex/nrl-eight-gpu-handoff](https://github.com/KyleZheng1284/Curator/tree/codex/nrl-eight-gpu-handoff). The existing candidate commits travel in `candidate.bundle`. Follow the settings and C qualifications above before executing any existing launcher commands.
- Shared handoff: the NFS documentation mirror contains these five Markdown files, starting with RUNBOOK.md. The GitHub branch is the fallback on hosts without that mount.
- Frozen data handoff: use the approved DC10K PDFs, `cohort.jsonl.gz` and `labels/` from the benchmark data archive. Verify against INPUTS.sha256. Access to the source corpus, judgments, pretrained weights and GPU allocation is separate from access to the documentation.
