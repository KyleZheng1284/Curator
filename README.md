# NRL Parse 3.5 on eight GPUs

Use this benchmark branch to compare the December 1 NRL main snapshot with three individual changes and their combination on the same blind DC10K manifest. Follow RUNBOOK.md for resource settings, run order, timing and quality metrics.

## Start on the eight-GPU machine

1. Clone this branch onto local SSD. The operator supplies the DC10K PDFs, frozen inventory, judgments, offline model cache and assigned eight GPU UUIDs.
2. Copy `cohort.jsonl.gz` and the `labels/` directory from the approved handoff into the root of this clone. If you already have the original tarball, run the following from the clone.

```bash
tar -xzf /path/to/nrl-eight-gpu-handoff-20261201.tar.gz --strip-components=1 \
    nrl-eight-gpu-handoff-20261201/cohort.jsonl.gz nrl-eight-gpu-handoff-20261201/labels
sha256sum -c INPUTS.sha256
python3 campaign.py inventory
```

3. Read RUNBOOK.md, set the allocation and environment variables, import the two candidate commits from candidate.bundle, verify SSD input hashes and run both smokes before the full campaign. The host needs an installed Parse environment and a compatible NRL retrieval environment.
4. Run each full extraction and its eight-GPU retrieval evaluation in the documented order. Report validated populated PPS, retained failures, Recall@5, Recall@10 and nDCG@10. Keep receipts on the assigned machine. The source branch pins the benchmark and contains no eight-GPU results.

The [renderer and guard audit](RUNBOOK.md#why-the-renderer-stays-stock) links the source on both frameworks and gives CPU reproduction commands. The direct-document PDFium shortcut changed decoded pixels on 3/235 sampled pages. The eight-GPU matrix therefore compares three candidates while preserving NRL's current renderer.
