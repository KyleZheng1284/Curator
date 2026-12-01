"""Print results only when extraction and retrieval receipts exist."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
load = lambda p: json.loads(p.read_text())
baseline = load(root / 'main-a/extraction.json')
print('| Attempt | Populated PPS | vs main-a | Failed | Empty | Recall@5 | Recall@10 | nDCG@10 |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for path in sorted(root.glob('*/evaluation/scores.json')):
    arm = path.parents[1]
    run = load(arm / 'extraction.json')
    if any(run[key] != baseline[key] for key in ('gpu_uuids', 'cpu_slots', 'object_store_gib', 'overrides')):
        raise ValueError(f'{arm}: allocation changed')
    metrics = load(path)['arms'][run['arm']]['metrics']
    rate = run['populated_pps']
    print(f"| {arm.name} | {rate:.2f} | {100*(rate/baseline['populated_pps']-1):+.2f}% |"
          f" {run['counts'].get('failed', 0)} | {run['counts'].get('valid_empty', 0)} |"
          f" {metrics['recall@5']:.2%} | {metrics['recall@10']:.2%} | {metrics['ndcg@10']:.5f} |")
