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

"""Run the Nemotron-Parse PDF tutorial with Dynamo or an external endpoint."""

from __future__ import annotations

import os

from pipeline_utils import create_nemotron_parse_pdf_argparser, create_nemotron_parse_pdf_pipeline

from nemo_curator.backends.ray_data import RayDataExecutor
from nemo_curator.backends.utils import get_available_cpu_gpu_resources
from nemo_curator.stages.interleaved.pdf.nemotron_parse import create_nemotron_parse_inference_server
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import DEFAULT_MODEL_PATH


def main() -> None:
    """Launch a managed server or connect the reader to a running endpoint."""
    parser = create_nemotron_parse_pdf_argparser()
    parser.set_defaults(inference_batch_size=32, model_path=None, max_tokens=None)
    parser.add_argument("--parse-version", choices=["1.x", "3.5"], default="1.x")
    parser.add_argument("--inference-server-endpoint", help="External OpenAI-compatible base URL, including /v1")
    parser.add_argument("--inference-server-model-name", help="Model name advertised by the server")
    parser.add_argument("--inference-server-client-num-workers", type=int, help="Number of HTTP client workers")
    parser.add_argument("--raster-max-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--nemotron-parse-path", help="Local Parse 3.5 model repository for managed Dynamo")
    args = parser.parse_args()
    if args.nemotron_parse_path and (args.inference_server_endpoint or args.parse_version != "3.5"):
        parser.error("--nemotron-parse-path is only for managed Parse 3.5")
    if args.parse_version == "3.5" and not (args.inference_server_endpoint or args.nemotron_parse_path):
        parser.error("Parse 3.5 requires --inference-server-endpoint or --nemotron-parse-path")
    if args.inference_server_client_num_workers is not None and args.inference_server_client_num_workers < 1:
        parser.error("--inference-server-client-num-workers must be positive")
    args.model_path = args.model_path or (
        "nvidia/Nemotron-3.5-Parse" if args.parse_version == "3.5" else DEFAULT_MODEL_PATH
    )
    model_name = args.inference_server_model_name or args.model_path

    args.output_dir = os.path.abspath(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    def run(endpoint: str, workers: int) -> None:
        pipeline = create_nemotron_parse_pdf_pipeline(
            args,
            inference_server_endpoint=endpoint,
            inference_server_model_name=model_name,
            inference_server_client_num_workers=args.inference_server_client_num_workers or workers,
        )
        pipeline.run(RayDataExecutor())

    if args.inference_server_endpoint:
        run(args.inference_server_endpoint, 4)
        return

    _, available_gpus = get_available_cpu_gpu_resources(init_and_shutdown=True)
    num_gpus = int(available_gpus)
    if num_gpus < 1:
        parser.error("Dynamo serving requires at least one Ray-visible GPU")

    server = create_nemotron_parse_inference_server(
        model_path=args.model_path,
        model_name=model_name,
        backend="dynamo",
        num_replicas=num_gpus,
        nemotron_parse_path=args.nemotron_parse_path,
        engine_kwargs={"enforce_eager": True} if args.enforce_eager else None,
    )

    with server:
        run(server.endpoint, 4 * num_gpus)


if __name__ == "__main__":
    main()
