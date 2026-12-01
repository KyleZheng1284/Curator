# Eight-GPU NRL Parse 3.5 qualification on blind DC10K

Measure stock NRL main at the frozen revision and the measured candidate on the same eight GPUs. Run single-factor arms to explain the difference. Every full extraction gets its own full NRL Graph retrieval evaluation. All rates below are historical until the eight-GPU receipts exist.

## What we can already reuse


Current main already uses one model per Parse actor, concurrent actor calls, a local asynchronous vLLM engine, and in-process PDFium. The Curator measurement of 16 helper starts for 3,949 ranges belonged to its old subprocess launch boundary. First count PDF opens, render calls and worker PIDs in NRL on a short profile. Consider document-handle reuse only if repeated opens of the same source dominate a measured interval. Qualify handle ownership, page pixels, resets, crash isolation, timeouts and RSS before a full arm. Keep the renderer unchanged in this campaign. Likewise Curator HTTP frontend counts, its verified PNG cache and its overlapping Ray stages do not translate one-for-one into NRL nodes. Keep native resolution, aspect ratio, blank handling, prompt, sampling, output cap and table format fixed.

## Measured factors

| Arm | Source | Difference from stock control |
|---|---|---|
| main | 3fcf048 | Native local, single-pass Parse 3.5, auto DFlash2 (32 on vLLM) |
| guard | 7fe10fa | Guard only. A pattern of 8–128 tokens repeated 200 times stops generation. Preserve raw output and failed page identity; exclude failed text from retrieval. |
| rgb | f46623b | Guard off. Remove the extra NumPy RGB copy after image decode. Preserve the ndarray blank-page check. |
| draft16 | 3fcf048 | Native public DFlash parameter set to 16. This is configuration tuning. |
| stack | f46623b | All three together. Report interaction from the measured stack. If a factor hurts, freeze and measure a reduced stack separately. |

The RGB arm includes the disabled guard code. Verify guard-off sampling matches stock in the smoke. The candidate branch contains only NRL changes. The manifest, judgments, evidence and controller stay outside the public PR.

## Prepare the assigned host

1. Obtain an exclusive eight-GPU allocation. Record host, GPU names, memory and UUIDs, CPU affinity, local SSD capacity, driver, Ray/vLLM/PDFium versions, and resolved model and draft revisions. Stage PDFs on local SSD. Check free space after the smoke and estimate projected disk use before continuing. Retain page outcomes, raw repetition responses, timing and scores. Do not use the RTX host's device IDs or kill existing workers.
2. Use the host's NRL Parse environment and a separate environment matching the historical NRL evaluator API. Set HF_HUB_CACHE to a cache containing the pinned Parse snapshot, its dflash2 subfolder and Embed 1B BF16 at 31c680be8801b56d4376550c678301bbb2d18f31. The runner uses offline model loading. Confirm both environments and workers resolve those snapshots. Check that the parse environment's vLLM implements RepetitionDetectionParams and returns finish_reason=repetition on an actual stopped generation.
3. Use eight TP1 actors, one per GPU. Main specifies 128 sequences, 16,384 context, 16,384 batched tokens, 24 GiB KV per replica, memory utilization 0.30, BF16, FA3, no prefix or processor cache, full-decode graphs. Scale replica count, not per-device memory or batch budget. Confirm FA3 support on the target GPU and actual engine startup logs. For a proportional resource comparison to the historical 96 logical CPUs / 56 Ray slots, request 192 logical CPUs / 112 Ray slots when available. Record the allocation actually granted. Set object-store size from granted host RAM and /dev/shm; keep it fixed. Record all eight actors and GPU use from the allocator or a 1-second sample from nvidia-smi across each extraction before claiming eight-device performance.
4. The supplied base is the December 1 snapshot. Compare its full SHA with upstream main before launch. If main advanced, review the diff, rebase, repeat the CPU qualification, update the matrix SHAs and identify the new base in the report. Alternatively run the frozen comparison and name the revision explicitly.

Set these environment variables to actual absolute paths before running. NRL_REPO is a full NeMo-Retriever clone on SSD; PARSE_PYTHON and EVAL_PYTHON are the respective environment executables. OUTPUT_ROOT is a fresh SSD directory. DC10K_PDFS is the root containing the source files. CUDA_VISIBLE_DEVICES must contain the eight assigned full UUIDs. RAY_CPU_SLOTS and OBJECT_STORE_GIB must match the allocation. The eval graph uses eight embedding actors and an independent 6 GiB Ray object store. Use Python 3.11+ for the manifest hash check.

```bash
cd /path/to/benchmark-clone
sha256sum -c INPUTS.sha256
git -C "$NRL_REPO" fetch origin main
git -C "$NRL_REPO" fetch "$PWD/candidate.bundle" refs/heads/codex/parse35-dc10k-ablation:refs/heads/codex/parse35-dc10k-ablation
python3 campaign.py verify-ssd
./run-arm.sh main smoke-main --smoke
./run-arm.sh stack smoke-stack --smoke
```

Check the two smoke inventories and inspected output examples (ordinary page, table, blank, failure). Confirm parsed ordered text is the retrieval passage, every stopped page is excluded, no duplicate identity or silent fallback occurred, and the memory budget fits. A 32-PDF smoke is too small to establish throughput or guarantee observing a repetition. Use a known stopped page separately for the contract check; keep the blind manifest unchanged.

```bash
set -e
./run-arm.sh main main-a
./run-arm.sh guard guard-a
./run-arm.sh rgb rgb-a
./run-arm.sh draft16 draft-a
./run-arm.sh stack stack-a
./run-arm.sh main main-b
```

Each full command streams NRL graph output to local disk, independently reopens the persisted page records, checks all physical IDs, releases Ray, then runs the pinned NRL Graph embedder on the same eight UUIDs and scores all 1,347 judgments. The page projection retains text and completion metadata. It does not preserve the entire native NRL result. On evaluator failure, preserve extraction.json and pages.jsonl, inspect the error, move any incomplete evaluation directory to an attempt-specific name and run only `"$EVAL_PYTHON" campaign.py score --output "$OUTPUT_ROOT/<attempt>"`. Allocation conflicts require waiting for the assigned GPUs to clear.

## Report to the team

Use populated pages divided by wall time from lazy graph submission through page-file readback. This includes engine startup, input loading, preprocessing, inference, output writing and readback. Retrieval has a separate clock. Direct comparisons require the identical output projection and clock. Leave warm PPS unreported unless actual eight-engine readiness and the population at that instant were recorded. Fail incomplete inventories; list repeated, truncated, other failures and valid empties separately. For each completed arm report seconds, validated PPS, populated/failure counts, Recall@5, Recall@10, nDCG@10 and changes against main. Use 100 × (arm PPS / main PPS − 1); report recall changes in percentage points. Show both controls and repeat close or surprising results in reverse order. Inspect gained/lost judged pages and representative source PDFs before recommending a default. Preserve changed text and raw stops for review. A single main versus stack comparison cannot isolate an individual factor.

The launcher records one-second device samples adjacent to each extraction directory. Check that all eight devices did work, verify eight engine startups and inspect any foreign processes. The scoring receipt independently requires eight distinct embedding actors and UUIDs. Generate the completed comparison table with `python3 report.py "$OUTPUT_ROOT"`.
