"""Run the NRL native embedding graph and rank the same DC10K pages per arm."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE
sys.path.insert(0, str(PRIOR))

from evaluate import (  # noqa: E402
    BATCH as PRIOR_BATCH,
    Bridge,
    DIMENSIONS,
    EVALUATOR,
    MODEL,
    MODEL_CACHE,
    METRICS,
    NativePageEmbedding,
    REVISION,
    SmokeEmbedding,
    beir,
    binding_paths,
    digest,
    metrics,
    model_snapshot,
    read_json,
    read_rows,
    save,
)
from nemo_retriever.graph.executor import RayDataExecutor  # noqa: E402
from nemo_retriever.graph.pipeline_graph import Graph, Node  # noqa: E402


ARMS = ('control', 'curator150', 'native150')
FROZEN = HERE / 'frozen'
BATCH = PRIOR_BATCH * 4
DEVICES = 8
CPU_COUNT = int(os.environ['RAY_CPU_SLOTS'])


def inputs():
    file_names = ['queries.jsonl', 'qrels.json', 'query-audit.jsonl',
                  *(f'{arm}-pages.jsonl' for arm in ARMS)]
    input_hashes = {}
    for name in file_names:
        source = FROZEN / ('native-receipt.json' if name == 'native150-pages.jsonl'
                           else 'curator-receipt.json')
        input_hashes[name] = digest(FROZEN / name)
        if read_json(source)['files'][name] != input_hashes[name]:
            raise ValueError(f'Sealed input changed: {name}')
    queries = {str(row['query_id']): row['query'] for row in read_rows(FROZEN / 'queries.jsonl')}
    qrels = read_json(FROZEN / 'qrels.json')
    audit = {str(row['query_id']): row for row in read_rows(FROZEN / 'query-audit.jsonl')
             if str(row['query_id']) in queries}
    pages = {arm: read_rows(FROZEN / f'{arm}-pages.jsonl') for arm in ARMS}
    ids = {row['page_id'] for row in pages['control']}
    targets = {p for labels in qrels.values() for p in labels}
    if (len(queries) != 414 or set(queries) != set(qrels) or set(queries) != set(audit)
            or len(ids) != 63759 or not targets <= ids or len(targets) != 323
            or any(len(gold) != 1 or set(gold.values()) != {1} for gold in qrels.values())):
        raise ValueError('Full 3k cohort or its official judgments differ from the frozen contract')
    for arm, records in pages.items():
        if (len(records) != len(ids) or {r['page_id'] for r in records} != ids
                or any(r['status'] not in ('valid_populated', 'valid_empty', 'failed')
                       or (r['status'] != 'valid_populated' and r['text'].strip()) for r in records)):
            raise ValueError(f'Page identity or extraction status mismatch in {arm}')
    return queries, qrels, audit, pages, input_hashes


def graph_inputs(queries, pages):
    rows = [{'slot': i, 'query': True, 'text': value}
            for i, value in enumerate(queries.values())]
    document_slots = {}
    indexes = {}
    for arm, records in pages.items():
        index = {}
        for row in records:
            value = row['text']
            if row['status'] != 'valid_populated' or not value.strip():
                continue
            slot = document_slots.setdefault(value, len(rows))
            if slot == len(rows):
                rows.append({'slot': slot, 'query': False, 'text': value})
            index[row['page_id']] = slot
        indexes[arm] = index
    return rows, indexes


class NativeEmbedding(NativePageEmbedding):
    def process(self, data, **kwargs):
        frames = []
        for is_query, rows in data.groupby('query', sort=False):
            encode = self.model.embed_queries if is_query else self.model.embed
            values = encode(rows['text'].tolist(), batch_size=BATCH).detach().cpu().float().numpy()
            frames.append(pd.DataFrame({'slot': rows['slot'].to_numpy(), 'vector': list(values),
                                        'gpu_uuid': self.gpu_uuid, 'actor_pid': os.getpid()}))
        return pd.concat(frames, ignore_index=True)


class Smoke(Bridge):
    def process(self, data, **kwargs):
        fixture = data.rename(columns={'query': 'unused'})
        return SmokeEmbedding().process(fixture)


def embed(rows, gpu_uuids, output, *, smoke=False):
    import ray

    batch_size = 16 if smoke else BATCH
    dims = 16 if smoke else DIMENSIONS
    vectors = np.empty((len(rows), dims), dtype=np.float32)
    filled = np.zeros(len(rows), dtype=bool)
    actors = {}
    with tempfile.TemporaryDirectory(prefix='d10e3-', dir='/tmp') as temp:
        try:
            ray.init(address='local', num_cpus=4 if smoke else CPU_COUNT,
                     num_gpus=0 if smoke else DEVICES, include_dashboard=False, log_to_driver=False,
                     _temp_dir=temp, object_store_memory=(256 if smoke else 6144) * 1024**2,
                     runtime_env={'py_executable': sys.executable, 'env_vars': {
                         'PYTHONPATH': os.pathsep.join((str(HERE), str(PRIOR))),
                         'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                         'HF_HUB_CACHE': str(MODEL_CACHE), 'HUGGINGFACE_HUB_CACHE': str(MODEL_CACHE),
                         'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                     }})
            context = ray.data.DataContext.get_current()
            context.enable_tensor_extension_casting = False
            context.batch_to_block_arrow_format = False
            graph = Graph()
            name = 'PageTextEmbedding'
            graph.add_root(Node(Bridge(), name=name, operator_class=Smoke if smoke else NativeEmbedding,
                                operator_kwargs={} if smoke else {'gpu_uuids': gpu_uuids}))
            executor = RayDataExecutor(graph, batch_format='pandas', node_overrides={name: {
                'batch_size': batch_size, 'num_cpus': 1 if smoke else max(1, (CPU_COUNT - 8) // 8),
                'num_gpus': 0 if smoke else 1, 'concurrency': 1 if smoke else DEVICES,
            }})
            source = ray.data.from_pandas([pd.DataFrame(rows[i:i + 256])
                                           for i in range(0, len(rows), 256)])
            seen = 0
            last_update = time.monotonic()
            for batch in executor.build_dataset(source).iter_batches(batch_format='pandas'):
                slots = batch['slot'].to_numpy(dtype=np.intp)
                values = np.stack(batch['vector']).astype(np.float32, copy=False)
                if ((slots < 0).any() or (slots >= len(rows)).any() or filled[slots].any()
                        or len(set(slots)) != len(slots) or values.shape != (len(slots), dims)
                        or not np.isfinite(values).all()
                        or not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-4)):
                    raise ValueError('The graph emitted an invalid or duplicate embedding')
                vectors[slots] = values
                filled[slots] = True
                if not smoke:
                    for (uuid, pid), vector_count in batch.groupby(['gpu_uuid', 'actor_pid']).size().items():
                        entry = actors.setdefault(uuid, {'pid': int(pid), 'vectors': 0})
                        if entry['pid'] != int(pid):
                            raise ValueError(f'Embedding actor changed on {uuid}')
                        entry['vectors'] += int(vector_count)
                seen += len(slots)
                if seen == len(rows) or time.monotonic() - last_update > 15:
                    last_update = time.monotonic()
                    progress = output / 'progress.json'
                    temporary = progress.with_suffix('.tmp')
                    temporary.write_text(json.dumps({'embeddings': seen, 'total': len(rows),
                                                     'actors': actors}) + '\n')
                    temporary.replace(progress)
                    print(f'Embedded {seen:,}/{len(rows):,} inputs', flush=True)
            if not filled.all() or (not smoke and (set(actors) != set(gpu_uuids)
                    or len({r['pid'] for r in actors.values()}) != DEVICES)):
                raise ValueError(f'Embedding coverage or GPU participation differs: {actors}')
        finally:
            ray.shutdown()
    return vectors, actors


def score(vectors, queries, qrels, audit, pages, indexes):
    query_ids = list(queries)
    if set(query_ids) != set(qrels):
        raise ValueError('Query embeddings and judgments differ')
    scores = {}
    for arm, index in indexes.items():
        ids = sorted(index)
        data = vectors[[index[identity] for identity in ids]]
        rankings, values = [], []
        for start in range(0, len(query_ids), 32):
            distances = vectors[start:min(start + 32, len(query_ids))] @ data.T
            top = np.argsort(-distances, axis=1, kind='stable')[:, :10]
            rankings.extend([[ids[i] for i in order] for order in top])
            values.extend(np.take_along_axis(distances, top, axis=1).tolist())
        run = beir.build_beir_run_from_ranked_doc_ids(query_ids, rankings)
        per_query = {qid: {'relevant_pages': qrels[qid], 'top10': rankings[i],
                           'cosine_scores': values[i], 'modality': audit[qid]['modality'],
                           'indexed_relevant_pages': sorted(set(qrels[qid]) & index.keys()),
                           'metrics': metrics({qid: qrels[qid]}, run)}
                     for i, qid in enumerate(query_ids)}
        per_modality = {}
        for modality in sorted({row['modality'] for row in audit.values()}):
            labels = {qid: qrels[qid] for qid in query_ids if audit[qid]['modality'] == modality}
            per_modality[modality] = {'queries': len(labels), **metrics(labels, run)}
        scores[arm] = {'metrics': metrics(qrels, run), 'queries': len(query_ids),
                       'indexed_pages': len(index), 'page_outcomes': dict(Counter(
                           row['status'] for row in pages[arm])), 'per_query': per_query,
                       'per_modality': per_modality}
    return scores


def smoke(output):
    queries = {'q1': 'apple fruit', 'q2': 'indigo metal'}
    qrels = {'q1': {'101_1': 1}, 'q2': {'101_2': 1}}
    audit = {identity: {'modality': 'text'} for identity in queries}
    a = {'page_id': '101_1', 'status': 'valid_populated', 'text': 'apple fruit'}
    b = {'page_id': '101_2', 'status': 'valid_populated', 'text': 'indigo metal'}
    pages = {'control': [a, b], 'candidate': [a, {**b, 'status': 'failed', 'text': ''}]}
    rows, indexes = graph_inputs(queries, pages)
    if len(rows) != 4:
        raise ValueError('Identical document text should only be embedded once')
    vectors, _ = embed(rows, [], output, smoke=True)
    result = score(vectors, queries, qrels, audit, pages, indexes)
    if (any(result['control']['metrics'][m] != 1 for m in METRICS)
            or any(result['candidate']['metrics'][m] != .5 for m in METRICS)):
        raise ValueError('Graph/scorer fixture dropped a failed extraction from the denominator')
    save(output / 'smoke.json', {'passed': True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke', 'native'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--guard-admission', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if Path(sys.prefix) != EVALUATOR or not output.is_relative_to(HERE) or not output.is_dir():
        parser.error('Use the pinned Python and an existing study output directory')
    if args.mode == 'smoke':
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            parser.error('A CPU smoke requires empty CUDA visibility')
        smoke(output)
        return
    if args.guard_admission is None:
        parser.error('Native evaluation requires a fresh resource guard')
    admission = read_json(args.guard_admission)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if (len(visible) != DEVICES or admission['availability']['gpu_uuids'] != visible
            or not read_json(HERE / 'cpu-smoke/smoke.json')['passed']):
        raise ValueError('Missing GPU admission or CPU scorer validation')
    snapshot = model_snapshot()
    queries, qrels, audit, pages, hashes = inputs()
    rows, indexes = graph_inputs(queries, pages)
    source_pins = {**binding_paths(), str(Path(__file__).resolve()): digest(Path(__file__))}
    save(output / 'embedding-plan.json', {
        'inputs': hashes, 'source_pins': source_pins, 'unique_inputs': len(rows),
        'per_arm_passages': {arm: len(values) for arm, values in indexes.items()},
        'queries': len(queries), 'model': MODEL, 'model_revision': REVISION,
        'model_snapshot': str(snapshot), 'model_config_sha256': digest(snapshot / 'config.json'),
        'batch': BATCH, 'dimensions': DIMENSIONS, 'query_tokens': 128, 'passage_tokens': 8192,
    })
    print(f'Starting NRL Graph for {len(rows):,} unique inputs on {DEVICES} GPUs', flush=True)
    start = time.monotonic()
    vectors, actors = embed(rows, visible, output)
    graph_time = time.monotonic() - start
    scores = score(vectors, queries, qrels, audit, pages, indexes)
    save(output / 'results.json', {
        'kind': 'dc10k_3k_paired_dense_extracted_page_text', 'model': MODEL,
        'revision': REVISION, 'physical_pages_per_arm': 63759, 'eligible_queries': len(queries),
        'unique_embedding_inputs': len(rows), 'embedding_actors': actors,
        'graph_seconds_including_startup_and_shutdown': graph_time,
        'scoring_seconds': time.monotonic() - start - graph_time,
        'arms': scores, 'delta_vs_control': {arm: {
            key: scores[arm]['metrics'][key] - scores['control']['metrics'][key] for key in METRICS}
            for arm in ARMS if arm != 'control'},
    })


if __name__ == '__main__':
    main()
