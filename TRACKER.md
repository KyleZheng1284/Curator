# Curator PR #2624 work tracker

Use this file to check who owns a change, what each checkout is validating, and which commit is ready to pick up. Each checkout keeps its own working branch. [PR #2624](https://github.com/NVIDIA-NeMo/Curator/pull/2624)

The common cleanup base is `256c3a1a`. Use `review/2624-tracker` for this file.

## Preparation session

Working branch `review/2624-lean-in-place-v4` at `e50a983d`. Updated at 2026-12-02 20:46 UTC.

| Project | State and evidence | Next handoff |
| --- | --- | --- |
| Single-open PDF rendering | `27d2a2a3` is shared. Both subprocess modes matched the frozen 1,000-PDF renders. | Compare the renderer diffs before selecting one implementation for integration. |
| Shared manifest admission | `e50a983d` is shared. The planner, merger, and readback use the same rules. All frozen 1,000-PDF packing, renders, reassembly, and both readback paths matched. 753 CPU tests and 44 launcher tests passed. | Compare this commit with the RTX implementation before integrating the manifest changes. |

## Eight-RTX session

Working branch `review/2624-lean-next`, reported cleanup tip `c36b8812`. Benchmark candidate `56d69ff6`. Status reported at 2026-12-02 20:42 UTC.

| Project | State and evidence | Next handoff |
| --- | --- | --- |
| Broader cleanup | The independent branch has 1,758 fewer net lines than the PR head. All 21,288 render outputs and persisted-output checks on 444 saved-response pages matched. | Publish the exact candidate and final test results for integration. |
| Throughput and retrieval | Both four-GPU crossover waves finished on `dc21333c` and `56d69ff6`. The eight-GPU comparison is running, with retrieval validation queued. | Record the final timing and evaluation receipts against those exact commits. |

## Handoffs

- The two overlapping areas are single-open rendering and manifest validation. The preparation session published `27d2a2a3` and `e50a983d`. Compare both implementations against `256c3a1a` and choose one per area before combining branches.
- Each session updates its own section at a milestone with the UTC time, exact SHA, workload, result, and next owner. Run the relevant checks again on any combined candidate.
- Fetch the latest `review/2624-tracker` before editing. Commit only this file to the tracker branch and keep active code and benchmarks on their own branches. The preparation session publishes updates while the RTX checkout has read access.
