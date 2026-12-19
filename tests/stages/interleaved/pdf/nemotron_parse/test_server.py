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

"""Tests for Nemotron-Parse inference-server configuration."""

from pathlib import Path

import pytest
from jinja2 import Template, TemplateError
from ray.runtime_env import RuntimeEnv

from nemo_curator.core.serve import DynamoServerConfig, DynamoVLLMModelConfig, RayServeModelConfig
from nemo_curator.core.serve.dynamo.vllm import dynamo_runtime_env, merge_model_runtime_envs
from nemo_curator.stages.interleaved.pdf.nemotron_parse.server import create_nemotron_parse_inference_server


def test_default_server_keeps_legacy_model() -> None:
    model = create_nemotron_parse_inference_server().models[0]
    assert isinstance(model, DynamoVLLMModelConfig)
    assert model.resolved_model_name == "nvidia/NVIDIA-Nemotron-Parse-v1.2"
    assert "distributed_executor_backend" not in model.engine_kwargs


def test_dynamo_server_has_pdf_defaults_and_overrides() -> None:
    server = create_nemotron_parse_inference_server(
        model_path="/models/nemotron-parse",
        model_name="nemotron-parse",
        num_replicas=2,
        engine_kwargs={"enforce_eager": True},
        request_timeout_s=123,
    )

    model = server.models[0]
    assert isinstance(model, DynamoVLLMModelConfig)
    assert model.model_identifier == "/models/nemotron-parse"
    assert model.model_name == "nemotron-parse"
    assert model.num_replicas == 2
    assert model.engine_kwargs["limit_mm_per_prompt"] == {"image": 1}
    assert model.engine_kwargs["enforce_eager"] is True
    assert "attention_backend" not in model.engine_kwargs
    assert model.dynamo_kwargs == {"enable_multimodal": True}
    assert model.runtime_env == {"uv": {"packages": ["albumentations==2.0.8"]}}
    assert isinstance(server.backend, DynamoServerConfig)
    assert server.backend.request_plane == "tcp"
    assert server.backend.router.router_kwargs == {"trust_remote_code": True}
    assert server.backend.subprocess_env == {"DYN_TCP_REQUEST_TIMEOUT": "123"}


@pytest.mark.parametrize("driver_torch", ["2.11.0+cu130", "2.11.0+cpu"])
def test_parse35_local_model_and_worker_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver_torch: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("torch.__version__", driver_torch)
    server = create_nemotron_parse_inference_server(
        model_path=".",
        model_name="nemotron-parse",
        nemotron_parse_path=".",
        engine_kwargs={"max_model_len": 8192},
    )
    model = server.models[0]
    assert isinstance(model, DynamoVLLMModelConfig)
    assert model.model_identifier == str(tmp_path)
    assert model.resolved_model_name == "nemotron-parse"
    assert model.engine_kwargs["distributed_executor_backend"] == "uni"
    assert model.engine_kwargs["max_model_len"] == 8192
    assert model.engine_kwargs["max_num_batched_tokens"] == 16384
    assert model.dynamo_kwargs["enable_multimodal"] is True
    assert isinstance(server.backend, DynamoServerConfig)
    assert server.backend.router.router_kwargs == {
        "dyn_chat_processor": "dynamo",
        "model_name": model.resolved_model_name,
        "model_path": str(tmp_path),
    }
    for env in (dynamo_runtime_env(model), merge_model_runtime_envs([model])):
        uv = RuntimeEnv.deserialize(RuntimeEnv(**env).serialize())["uv"]
        assert str(tmp_path) in uv["packages"]
        assert any(pkg.startswith("ai-dynamo[vllm]") for pkg in uv["packages"])
        options = uv["uv_pip_install_options"]
        assert "--override" in options
        assert "https://flashinfer.ai/whl" in options
        assert ("--reinstall-package" in options) == driver_torch.endswith("+cpu")


def test_parse35_hub_id_is_not_a_frontend_local_path(tmp_path: Path) -> None:
    server = create_nemotron_parse_inference_server(nemotron_parse_path=str(tmp_path))
    model = server.models[0]
    assert model.model_identifier == model.resolved_model_name == "nvidia/Nemotron-3.5-Parse"
    assert isinstance(server.backend, DynamoServerConfig)
    router = server.backend.router.router_kwargs
    assert router["model_name"] == model.resolved_model_name
    assert "model_path" not in router


@pytest.mark.parametrize("image_type", ["image", "image_url"])
def test_parse35_template_places_image_before_unescaped_prompt(tmp_path: Path, image_type: str) -> None:
    model = create_nemotron_parse_inference_server(nemotron_parse_path=str(tmp_path)).models[0]
    assert isinstance(model, DynamoVLLMModelConfig)
    template = Template(Path(model.dynamo_kwargs["custom_jinja_template"]).read_text())
    content = [{"type": "text", "text": "extract <table>\n"}, {"type": image_type, image_type: "page.png"}]
    assert template.render(messages=[{"content": content}]) == "<pad>\nextract <table>\n"

    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    with pytest.raises(TemplateError, match="requires content arrays"):
        template.render(messages=[{"content": "text only"}], raise_exception=raise_exception)


def test_rejects_invalid_parse35_settings() -> None:
    with pytest.raises(ValueError, match="requires the dynamo backend"):
        create_nemotron_parse_inference_server(backend="ray-serve", nemotron_parse_path="/models/parse35")
    with pytest.raises(ValueError, match="nemotron_parse_path"):
        create_nemotron_parse_inference_server(nemotron_parse_path="")


def test_ray_serve_server_uses_driver_attention_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda: (10, 0))
    monkeypatch.setattr(
        "nemo_curator.stages.interleaved.pdf.nemotron_parse.inference.importlib.metadata.version",
        lambda _package: "0.22.0",
    )
    server = create_nemotron_parse_inference_server(backend="ray-serve", num_replicas=3)

    model = server.models[0]
    assert isinstance(model, RayServeModelConfig)
    assert model.deployment_config == {"num_replicas": 3}
    assert model.engine_kwargs["limit_mm_per_prompt"] == {"image": 1}
    assert model.engine_kwargs["attention_backend"] == "TRITON_ATTN"


@pytest.mark.parametrize("num_replicas", [0, -1])
def test_rejects_non_positive_replica_count(num_replicas: int) -> None:
    with pytest.raises(ValueError, match="num_replicas must be at least 1"):
        create_nemotron_parse_inference_server(num_replicas=num_replicas)
