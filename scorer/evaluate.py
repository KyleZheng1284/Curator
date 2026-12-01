"""Embed both frozen raster outputs in one NRL Graph and score exact dense retrieval."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
from nemo_retriever.operators.abstract_operator import AbstractOperator
from nemo_retriever.operators.gpu_operator import GPUOperator
from nemo_retriever.tools.recall import beir


MODEL_CACHE = Path(os.environ['HF_HUB_CACHE'])
MODEL = 'nvidia/Nemotron-3.5-Embed-1B-BF16'
REVISION = '31c680be8801b56d4376550c678301bbb2d18f31'
METRICS = ('recall@5', 'recall@10', 'ndcg@10')
BATCH = 16
DIMENSIONS = 2048


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def model_snapshot():
    snapshot = MODEL_CACHE / 'models--nvidia--Nemotron-3.5-Embed-1B-BF16' / 'snapshots' / REVISION
    required = ('config.json', 'model-00001-of-00001.safetensors', 'chat_template.jinja', 'tokenizer.json')
    if not all((snapshot / name).is_file() for name in required):
        raise ValueError('The pinned offline embedding checkpoint is incomplete')
    return snapshot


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


def metrics(qrels, run):
    values = beir.compute_beir_metrics(qrels, run, ks=(5, 10))
    return {key: values[key] for key in METRICS}
