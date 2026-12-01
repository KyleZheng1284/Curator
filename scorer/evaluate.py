"""Embed both frozen raster outputs in one NRL Graph and score exact dense retrieval."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from nemo_retriever.graph.executor import RayDataExecutor
from nemo_retriever.graph.pipeline_graph import Graph, Node
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.gpu_operator import GPUOperator
from nemo_retriever.tools.recall import beir


HERE = Path(__file__).resolve().parent
FROZEN = HERE / 'frozen'
RECOVERY = HERE.parent / 'dc10k-local-python-recovery-20261027T205838Z'
EVALUATOR = RECOVERY / 'evaluator-environment'
MODEL_CACHE = Path(os.environ['HF_HUB_CACHE'])
MODEL = 'nvidia/Nemotron-3.5-Embed-1B-BF16'
REVISION = '31c680be8801b56d4376550c678301bbb2d18f31'
ARMS = ('control', 'fit1024')
METRICS = ('recall@5', 'recall@10', 'ndcg@10')
BATCH = 16
DIMENSIONS = 2048
REPLICAS = 4


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def binding_paths():
    import nemo_retriever

    package = Path(nemo_retriever.__file__).resolve().parent
    paths = [Path(__file__).resolve(), *[package / name for name in (
        'graph/executor.py', 'graph/pipeline_graph.py', 'models/__init__.py',
        'models/local/nemotron35_embedder.py', 'models/inference/nemotron35_vllm.py',
        'models/inference/vllm.py', 'models/inference/retrieval_template.py', 'tools/recall/beir.py',
    )]]
    return {str(path): digest(path) for path in paths}


def model_snapshot():
    snapshot = MODEL_CACHE / 'models--nvidia--Nemotron-3.5-Embed-1B-BF16' / 'snapshots' / REVISION
    required = ('config.json', 'model-00001-of-00001.safetensors', 'chat_template.jinja', 'tokenizer.json')
    if not all((snapshot / name).is_file() for name in required):
        raise ValueError('The pinned offline embedding checkpoint is incomplete')
    return snapshot


def load_inputs():
    receipt = read_json(FROZEN / 'receipt.json')
    for name in ('queries.jsonl', 'qrels.json', 'query-audit.jsonl',
                 'control-pages.jsonl', 'fit1024-pages.jsonl'):
        if digest(FROZEN / name) != receipt['files'][name]:
            raise ValueError(f'Sealed input changed: {name}')
    queries = {str(row['query_id']): row['query'] for row in read_rows(FROZEN / 'queries.jsonl')}
    qrels = read_json(FROZEN / 'qrels.json')
    audit = {str(row['query_id']): row for row in read_rows(FROZEN / 'query-audit.jsonl')
             if str(row['query_id']) in queries}
    pages = {arm: read_rows(FROZEN / f'{arm}-pages.jsonl') for arm in ARMS}
    ids = {row['page_id'] for row in pages['control']}
    if (len(queries) != 18 or set(queries) != set(qrels) or set(queries) != set(audit)
            or len(ids) != 1000 or any(len(rows) != 1000 or {r['page_id'] for r in rows} != ids
                                       for rows in pages.values())
            or any(len(gold) != 1 or any(p not in ids or v != 1 for p, v in gold.items())
                   for gold in qrels.values())):
        raise ValueError('The 1,000 page or 18-query join differs from its frozen contract')
    return queries, qrels, audit, pages


def graph_inputs(queries, pages):
    rows = [{'arm': 'query', 'identity': qid, 'text': value} for qid, value in queries.items()]
    for arm, records in pages.items():
        rows.extend({'arm': arm, 'identity': row['page_id'], 'text': row['text']}
                    for row in records if row['status'] == 'valid_populated' and row['text'].strip())
    return rows


class Bridge(AbstractOperator):
    PRESERVE_PANDAS_OUTPUT = True

    def preprocess(self, data, **kwargs):
        return data

    def process(self, data, **kwargs):
        return data

    def postprocess(self, data, **kwargs):
        return data


class NativePageEmbedding(Bridge, GPUOperator):
    def __init__(self, gpu_uuids):
        super().__init__()
        from nemo_retriever.models import create_local_embedder

        self.gpu_uuid = os.environ.get('CUDA_VISIBLE_DEVICES')
        if self.gpu_uuid not in gpu_uuids:
            raise ValueError(f'Each embedding actor must see one assigned GPU, got {self.gpu_uuid!r}')
        self.model = create_local_embedder(
            MODEL, revision=REVISION, backend='vllm', hf_cache_dir=str(MODEL_CACHE),
            dimensions=DIMENSIONS, normalize=True, max_length=8192, query_max_length=128,
            gpu_memory_utilization=0.45, enforce_eager=False,
        )

    def process(self, data, **kwargs):
        output = []
        for arm, rows in data.groupby('arm', sort=False):
            embed = self.model.embed_queries if arm == 'query' else self.model.embed
            vectors = embed(rows['text'].tolist(), batch_size=BATCH).detach().cpu().float().numpy()
            output.extend({'arm': arm, 'identity': identity, 'vector': vector.tolist(),
                           'gpu_uuid': self.gpu_uuid, 'actor_pid': os.getpid()}
                          for identity, vector in zip(rows['identity'], vectors, strict=True))
        return pd.DataFrame(output, columns=['arm', 'identity', 'vector', 'gpu_uuid', 'actor_pid'])


class SmokeEmbedding(Bridge):
    def process(self, data, **kwargs):
        vectors = []
        for value in data['text']:
            vector = np.zeros(16, dtype=np.float32)
            for word in re.findall(r'\w+', value):
                vector[sha256(word.encode()).digest()[0] % len(vector)] += 1
            vectors.append((vector / np.linalg.norm(vector)).tolist())
        return data.assign(vector=vectors).drop(columns=['text'])


def run_graph(rows, *, smoke, gpu_uuids=()):
    import ray

    operator = SmokeEmbedding if smoke else NativePageEmbedding
    dims = 16 if smoke else DIMENSIONS
    expected = {(row['arm'], row['identity']) for row in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate graph input identity')
    with tempfile.TemporaryDirectory(prefix='d10e-', dir='/tmp') as temp:
        try:
            ray.init(address='local', num_cpus=2 if smoke else 24, num_gpus=0 if smoke else REPLICAS,
                     include_dashboard=False, log_to_driver=False, _temp_dir=temp,
                     object_store_memory=256 * 1024**2 if smoke else 1024**3,
                     runtime_env={'py_executable': sys.executable, 'env_vars': {
                         'PYTHONPATH': str(HERE), 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                         'HF_HUB_CACHE': str(MODEL_CACHE), 'HUGGINGFACE_HUB_CACHE': str(MODEL_CACHE),
                         'PYTHONDONTWRITEBYTECODE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                     }})
            context = ray.data.DataContext.get_current()
            context.enable_tensor_extension_casting = False
            context.batch_to_block_arrow_format = False
            name = 'PageTextEmbedding'
            graph = Graph()
            graph.add_root(Node(Bridge(), name=name, operator_class=operator,
                                operator_kwargs={} if smoke else {'gpu_uuids': gpu_uuids}))
            executor = RayDataExecutor(graph, batch_format='pandas', node_overrides={name: {
                'batch_size': BATCH, 'num_cpus': 1 if smoke else 4,
                'num_gpus': 0 if smoke else 1, 'concurrency': 1 if smoke else REPLICAS,
            }})
            source = ray.data.from_pandas([pd.DataFrame(rows[i:i + 64]) for i in range(0, len(rows), 64)])
            result = {}
            actors = {}
            for batch in executor.build_dataset(source).iter_batches(batch_format='pandas'):
                for row in batch.to_dict('records'):
                    key = (row['arm'], row['identity'])
                    vector = np.asarray(row['vector'], dtype=np.float32)
                    if (key in result or vector.shape != (dims,) or not np.isfinite(vector).all()
                            or not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4)):
                        raise ValueError(f'Invalid or duplicate embedding result for {key}')
                    result[key] = vector
                    if not smoke:
                        record = actors.setdefault(row['gpu_uuid'], {'pid': row['actor_pid'], 'vectors': 0})
                        if record['pid'] != row['actor_pid']:
                            raise ValueError('An embedding actor changed during its GPU assignment')
                        record['vectors'] += 1
            if result.keys() != expected:
                raise ValueError(f'Embedding coverage differs: {sorted(expected ^ result.keys())[:10]}')
            if not smoke and (set(actors) != set(gpu_uuids) or len({r['pid'] for r in actors.values()}) != REPLICAS):
                raise ValueError(f'Expected embeddings from all {REPLICAS} assigned GPUs, observed {actors}')
            return result, actors
        finally:
            ray.shutdown()


def metrics(qrels, run):
    values = beir.compute_beir_metrics(qrels, run, ks=(5, 10))
    return {key: values[key] for key in METRICS}


def score(embeddings, qrels, audit, pages):
    outcome = {}
    query_ids = list(qrels)
    q = np.stack([embeddings[('query', qid)] for qid in query_ids])
    for arm, rows in pages.items():
        ids = sorted(identity for label, identity in embeddings if label == arm)
        index = np.stack([embeddings[(arm, p)] for p in ids])
        similarities = q @ index.T
        # Stable ties follow the sorted page identities, independent of Ray order.
        ranked = np.argsort(-similarities, axis=1, kind='stable')[:, :10]
        page_rank = [[ids[i] for i in order] for order in ranked]
        run = beir.build_beir_run_from_ranked_doc_ids(query_ids, page_rank)
        per_query = {qid: {'relevant_pages': qrels[qid], 'top10': page_rank[i],
                           'cosine_scores': similarities[i, ranked[i]].tolist(),
                           'modality': audit[qid]['modality'],
                           'indexed_relevant_pages': [p for p in qrels[qid] if (arm, p) in embeddings],
                           'metrics': metrics({qid: qrels[qid]}, run)}
                     for i, qid in enumerate(query_ids)}
        outcome[arm] = {'metrics': metrics(qrels, run), 'queries': len(query_ids), 'indexed_pages': len(ids),
                        'page_outcomes': dict(Counter(row['status'] for row in rows)), 'per_query': per_query}
    return {'arms': outcome, 'fit1024_minus_control': {
        key: outcome['fit1024']['metrics'][key] - outcome['control']['metrics'][key] for key in METRICS}}


def smoke(output):
    queries = {'q1': 'apple fruit', 'q2': 'indigo metal'}
    qrels = {'q1': {'101_1': 1}, 'q2': {'101_2': 1}}
    audit = {qid: {'modality': 'text'} for qid in queries}
    first = {'page_id': '101_1', 'status': 'valid_populated', 'text': 'apple fruit'}
    second = {'page_id': '101_2', 'status': 'valid_populated', 'text': 'indigo metal'}
    pages = {'control': [first, second],
             'fit1024': [first, {**second, 'status': 'failed', 'text': ''}]}
    vectors, _ = run_graph(graph_inputs(queries, pages), smoke=True)
    value = score(vectors, qrels, audit, pages)
    if (any(value['arms']['control']['metrics'][m] != 1 for m in METRICS)
            or any(value['arms']['fit1024']['metrics'][m] != .5 for m in METRICS)):
        raise ValueError('The CPU Graph/scorer fixture did not retain the failed-page query')
    save(output, {'kind': 'cpu_synthetic_smoke', 'passed': True, 'result': value})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'smoke', 'native'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--guard-admission', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(HERE) or output.exists() or Path(sys.prefix) != EVALUATOR:
        parser.error('use the pinned evaluator Python and a new output path in this study')
    if args.mode in ('check', 'smoke') and os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('CPU validation requires CUDA_VISIBLE_DEVICES to be empty')
    if args.mode == 'smoke':
        smoke(output)
        return
    queries, qrels, audit, pages = load_inputs()
    snapshot = model_snapshot()
    pins = binding_paths()
    rows = graph_inputs(queries, pages)
    frozen_sha = digest(FROZEN / 'receipt.json')
    token_report = HERE / 'TOKEN_LIMITS.json'
    limits = read_json(token_report)
    if (limits['frozen_receipt_sha256'] != frozen_sha or limits['revision'] != REVISION
            or limits['model'] != MODEL):
        raise ValueError('Token audit refers to different inputs or model')
    token_sha = digest(token_report)
    if args.mode == 'check':
        save(output, {'kind': 'cpu_input_preflight', 'model': MODEL, 'revision': REVISION,
                      'snapshot': str(snapshot), 'frozen_receipt_sha256': frozen_sha, 'native_replicas': REPLICAS,
                      'token_limits_sha256': token_sha,
                      'source_pins': pins, 'model_config_sha256': digest(snapshot / 'config.json'),
                      'eligible_queries': len(queries), 'eligible_targets': len({p for gold in qrels.values() for p in gold}),
                      'embeddable_by_arm': dict(Counter(r['arm'] for r in rows)),
                      'unindexed_query_targets': {arm: [qid for qid, gold in qrels.items()
                                                          if not set(gold) & {r['identity'] for r in rows if r['arm'] == arm}]
                                                  for arm in ARMS}})
        return
    if args.guard_admission is None:
        parser.error('native evaluation requires the existing resource guard')
    admission = read_json(args.guard_admission)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != REPLICAS or admission['availability']['gpu_uuids'] != visible:
        raise ValueError('CUDA visibility differs from the guarded assignment')
    check = read_json(HERE / 'INPUT_PREFLIGHT.json')
    if (check['frozen_receipt_sha256'] != frozen_sha or check['source_pins'] != pins
            or check['token_limits_sha256'] != token_sha
            or check['model_config_sha256'] != digest(snapshot / 'config.json')):
        raise ValueError('Inputs, runtime or embedding checkpoint changed after preflight')
    started = time.monotonic()
    vectors, actors = run_graph(rows, smoke=False, gpu_uuids=visible)
    graph_seconds = time.monotonic() - started
    value = score(vectors, qrels, audit, pages)
    save(output, {'kind': 'paired_subset_dense_retrieval', 'model': MODEL, 'revision': REVISION,
                  'embedding_backend': 'local_vllm', 'document_tokens': 8192, 'query_tokens': 128,
                  'frozen_receipt_sha256': frozen_sha, 'token_limits_sha256': token_sha,
                  'embedding_actors': actors, 'graph_wall_seconds_including_startup_and_shutdown': graph_seconds,
                  'scoring_seconds': time.monotonic() - started - graph_seconds, **value})


if __name__ == '__main__':
    main()
