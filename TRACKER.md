# Curator PR #2624 work tracker

Use this file to check who owns a change, what each checkout is validating, and which commit is ready to pick up. Each checkout keeps its own working branch. [PR #2624](https://github.com/NVIDIA-NeMo/Curator/pull/2624)

The common cleanup base is `256c3a1a`. Use `review/2624-tracker` for this file.

## Preparation session

Working branch `review/2624-lean-in-place-v4` at `e50a983d`. Updated at 2026-12-02 23:14 UTC.

| Project | State and evidence | Next handoff |
| --- | --- | --- |
| Single-open PDF rendering | `27d2a2a3` is shared. Both subprocess modes matched the frozen 1,000-PDF renders. | Compare the renderer diffs before selecting one implementation for integration. |
| Shared manifest admission | `e50a983d` is shared. The planner, merger, and readback use the same rules. All frozen 1,000-PDF packing, renders, reassembly, and both readback paths matched. 753 CPU tests and 44 launcher tests passed. | Compare this commit with the RTX implementation before integrating the manifest changes. |
| Four-RTX rerun of the review revision | `c3555de6` passed full DC10K on the original four devices. **128.19 validated populated PPS** versus **125.57** archived, with all 213,538 page identities and all 213,508 request bodies matched. | Use the results for review of the exact runtime revision. |

## Eight-RTX session

The RTX session supplied the final review bundle at `c3555de6`. The preparation session imported that exact tree for the four-GPU rerun.

| Project | State and evidence | Next handoff |
| --- | --- | --- |
| Broader cleanup | The final review revision has 1,989 fewer net lines than the original PR head. Its reported behavior checks matched all 21,288 page renders and 444 saved-response pages. | Track later test-only work with its own SHA. |
| Throughput and retrieval | The eight-GPU full DC10K extraction and retrieval evaluation finished. The RTX bundle records their exact revision and results. | Keep the eight-GPU and four-GPU comparisons tied to their own runs. |

## Handoffs

- The two overlapping areas are single-open rendering and manifest validation. The preparation session published `27d2a2a3` and `e50a983d`. Compare both implementations against `256c3a1a` and choose one per area before combining branches.
- Each session updates its own section at a milestone with the UTC time, exact SHA, workload, result, and next owner. Run the relevant checks again on any combined candidate.
- Fetch the latest `review/2624-tracker` before editing. Commit only this file to the tracker branch and keep active code and benchmarks on their own branches. The preparation session publishes updates while the RTX checkout has read access.
