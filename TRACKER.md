# Curator PR #2624 work tracker

Use this file to check who owns a change, what each checkout is validating, and which commit is ready to pick up. Each checkout keeps its own working branch. [PR #2624](https://github.com/NVIDIA-NeMo/Curator/pull/2624)

## Current work

| Checkout | Working branch | Active work | Validation and handoff |
| --- | --- | --- | --- |
| Preparation | `review/2624-lean-in-place-v4` | Shared manifest admission for page planning, streaming merge, and final readback | Renderer commit `27d2a2a3` is shared and passed the 1,000-PDF CPU comparison in both subprocess modes. Manifest edge tests and the same 1,000-PDF replay are running. |
| Independent validation | `review/2624-lean-next` | Broader cleanup, integration checks, and benchmarks | The previous benchmark belongs to `069e68df`. The next cleanup is under review. Record its exact commit and test results before handing it back. |

## Integration

1. The preparation checkout owns manifest admission and single-open PDF rendering. The independent checkout can continue benchmarking its own candidate and compare the shared commits at its next checkpoint.
2. Before taking an overlapping change, compare the two diffs and pick one implementation for that area. Record the chosen commit in the table.
3. After a validation run, update your row with the candidate commit, workload, result, and what the other checkout can pick up. Keep benchmark claims tied to the commit that ran.
4. To share a tracker update, fetch the latest `review/2624-tracker`, edit your row, and push a normal fast-forward update. If someone else published first, bring in that update before retrying.
