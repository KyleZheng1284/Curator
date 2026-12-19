# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Inference-server configuration for Nemotron-Parse."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import torch

from nemo_curator.core.serve import (
    DynamoRouterConfig,
    DynamoServerConfig,
    DynamoVLLMModelConfig,
    InferenceServer,
    RayServeModelConfig,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
    DEFAULT_MODEL_PATH,
    set_nemotron_parse_attention_backend,
)

NemotronParseServerBackend = Literal["ray-serve", "dynamo"]

_PARSE35_MODEL_PATH = "nvidia/Nemotron-3.5-Parse"
_DEFAULT_ENGINE_KWARGS: dict[str, Any] = {
    "trust_remote_code": True,
    "dtype": "bfloat16",
    "limit_mm_per_prompt": {"image": 1},
    "enable_prefix_caching": False,
    "disable_hybrid_kv_cache_manager": False,
}


def _parse35_runtime_env(nemotron_parse_path: str) -> dict[str, Any]:
    # Ray clones the driver environment. Replace CPU wheels in the actor only.
    options = ["--extra-index-url", "https://flashinfer.ai/whl"]
    if torch.__version__.endswith("+cpu"):
        options.extend(["--reinstall-package", "torch", "--reinstall-package", "torchvision"])
    return {
        "uv": {
            "packages": [
                # vLLM 0.26 needs newer OpenAI response types, matching FlashInfer
                # wheels and a QuACK release compatible with CUTLASS 4.6.
                "openai>=3.37,<4",
                "flashinfer-python==0.6.14",
                "flashinfer-cubin==0.6.14",
                "quack-kernels==0.6.3",
                str(Path(nemotron_parse_path).absolute()),
            ],
            "uv_pip_install_options": options,
        },
    }


def create_nemotron_parse_inference_server(  # noqa: PLR0913
    *,
    model_path: str | None = None,
    model_name: str | None = None,
    backend: NemotronParseServerBackend = "dynamo",
    num_replicas: int = 1,
    engine_kwargs: dict[str, Any] | None = None,
    request_timeout_s: float = 300.0,
    health_check_timeout_s: int = 900,
    nemotron_parse_path: str | None = None,
) -> InferenceServer:
    """Return an inference server configured for Nemotron-Parse PDFs.

    The returned server is not started. Use it as a context manager or call
    :meth:`InferenceServer.start` and :meth:`InferenceServer.stop` explicitly.

    Set ``nemotron_parse_path`` to the local Parse 3.5 repository to install
    its vLLM plugin on Dynamo workers and use the native multimodal template.
    ``model_path`` defaults to ``nvidia/Nemotron-3.5-Parse`` in this mode and
    to the legacy model otherwise. Set it to the repository path to load local
    weights. ``model_name`` overrides the served name, which defaults to
    ``model_path``. Local paths must be accessible on every serving node.
    """
    if num_replicas < 1:
        msg = f"num_replicas must be at least 1, got {num_replicas}"
        raise ValueError(msg)
    if request_timeout_s < 1:
        msg = f"request_timeout_s must be at least 1, got {request_timeout_s}"
        raise ValueError(msg)

    if model_path is None:
        model_path = _PARSE35_MODEL_PATH if nemotron_parse_path is not None else DEFAULT_MODEL_PATH
    resolved_engine_kwargs = _DEFAULT_ENGINE_KWARGS.copy()
    runtime_env: dict[str, Any] = {"uv": {"packages": ["albumentations==2.0.8"]}}
    dynamo_kwargs: dict[str, Any] = {"enable_multimodal": True}
    router_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if nemotron_parse_path is not None:
        if backend != "dynamo":
            msg = "Managed Parse 3.5 requires the dynamo backend"
            raise ValueError(msg)
        if not nemotron_parse_path.strip():
            msg = "nemotron_parse_path must point to a local Parse 3.5 repository"
            raise ValueError(msg)
        model_name = model_name or model_path
        runtime_env = _parse35_runtime_env(nemotron_parse_path)
        resolved_engine_kwargs.update(
            tensor_parallel_size=1,
            distributed_executor_backend="uni",
            max_model_len=16384,
            max_num_batched_tokens=16384,
        )
        dynamo_kwargs["custom_jinja_template"] = str(Path(__file__).with_name("parse35_dynamo.jinja"))
        router_kwargs = {"dyn_chat_processor": "dynamo", "model_name": model_name}
        # The frontend's --model-path accepts only local directories, not Hub IDs.
        if Path(model_path).is_dir():
            model_path = str(Path(model_path).absolute())
            router_kwargs["model_path"] = model_path

    resolved_engine_kwargs.update(engine_kwargs or {})
    model_kwargs: dict[str, Any] = {
        "model_identifier": model_path,
        "model_name": model_name,
        "engine_kwargs": resolved_engine_kwargs,
        "runtime_env": runtime_env,
    }

    if backend == "dynamo":
        model = DynamoVLLMModelConfig(
            **model_kwargs,
            num_replicas=num_replicas,
            dynamo_kwargs=dynamo_kwargs,
        )
        server_config = DynamoServerConfig(
            request_plane="tcp",
            router=DynamoRouterConfig(router_kwargs=router_kwargs),
            subprocess_env={"DYN_TCP_REQUEST_TIMEOUT": str(int(request_timeout_s))},
        )
        return InferenceServer(
            models=[model],
            backend=server_config,
            health_check_timeout_s=health_check_timeout_s,
        )
    if backend == "ray-serve":
        # Assumes the driver's GPU architecture matches the serving replicas;
        # a CPU-only or heterogeneous driver cannot select their fallback.
        set_nemotron_parse_attention_backend(resolved_engine_kwargs)
        model = RayServeModelConfig(
            **model_kwargs,
            deployment_config={"num_replicas": num_replicas},
        )
        return InferenceServer(models=[model], health_check_timeout_s=health_check_timeout_s)

    msg = f"Unsupported inference server backend: {backend}"
    raise ValueError(msg)
