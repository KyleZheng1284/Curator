"""Run the NRL native embedding graph and rank the same DC10K pages per arm."""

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

from evaluate import (  # noqa: E402
    BATCH as PRIOR_BATCH,
    Bridge,
    DIMENSIONS,
    MODEL,
    MODEL_CACHE,
    METRICS,
    NativePageEmbedding,
    REVISION,
    SmokeEmbedding,
    beir,
    metrics,
    save,
)
from nemo_retriever.graph.executor import RayDataExecutor  # noqa: E402
from nemo_retriever.graph.pipeline_graph import Graph, Node  # noqa: E402


BATCH = PRIOR_BATCH * 4
DEVICES = 8
CPU_COUNT = int(os.environ['RAY_CPU_SLOTS'])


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
                         'PYTHONPATH': str(HERE),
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
