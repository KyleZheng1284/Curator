# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Composite stage that bundles the full PDF -> Nemotron-Parse -> interleaved pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nemo_curator.stages.base import CompositeStage, ProcessingStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL_PATH,
    NemotronParseHTTPClientStage,
    NemotronParseInferenceStage,
    ParseVersion,
    _validate_concurrent_tasks,
)
from nemo_curator.stages.interleaved.pdf.nemotron_parse.partitioning import PDFPartitioningStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.postprocess import NemotronParsePostprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.preprocess import PDFPreprocessStage
from nemo_curator.stages.interleaved.pdf.nemotron_parse.utils import DEFAULT_RASTER_MAX_SIZE
from nemo_curator.tasks import EmptyTask, InterleavedBatch


@dataclass
class NemotronParsePDFReader(CompositeStage[EmptyTask, InterleavedBatch]):
    """Composite reader: partition -> preprocess -> infer -> postprocess.

    Decomposes into four execution stages:

    1. :class:`PDFPartitioningStage` — read manifest, create FileGroupTasks
    2. :class:`PDFPreprocessStage` — extract PDFs, render pages to images
    3. :class:`NemotronParseInferenceStage` or :class:`NemotronParseHTTPClientStage` — model inference
    4. :class:`NemotronParsePostprocessStage` — parse output, align, crop

    Parameters
    ----------
    manifest_path
        Path to JSONL manifest listing PDFs.
    zip_base_dir
        Root of CC-MAIN zip archive hierarchy.
    pdf_dir
        Directory containing PDF files.
    jsonl_base_dir
        Root directory for JSONL-based PDF datasets (e.g. GitHub PDFs).
    model_path
        HuggingFace model ID or local path.
    parse_version
        ``"1.x"`` preserves the original reader. ``"3.5"`` requires a served
        endpoint and uses the model's single-pass prompt including picture text.
    raster_max_size
        Width and height in pixels of the box the page must fit inside.
    page_png_compress_level
        Lossless PNG level (0-9) for served 3.5 page transport. None uses Pillow's default.
    inference_server_sampling_params
        Overrides for Parse 3.5 generation settings on a compatible server.
    verify_blank_pages
        Skip inference for all-white Parse 3.5 pages with an empty PDF text layer.
    recover_partial_pages
        Retain usable blocks from stopped Parse 3.5 responses as labeled partials.
    backend
        Inference backend: ``"vllm"`` (recommended) or ``"hf"``.
    pdfs_per_task
        Number of PDFs per processing task.
    max_pdfs
        Maximum PDFs to process (for testing).
    dpi
        PDF rendering resolution.
    max_pages
        Maximum pages to render per PDF.
    inference_batch_size
        Pages per GPU forward pass for HF, or maximum concurrent page requests
        from each HTTP client worker for an inference server. Start with 32;
        tune on the target hardware and corpus.
    max_num_seqs
        Maximum concurrent sequences (vLLM only).
    text_in_pic
        Whether to predict text inside pictures (v1.2+ prompt control).
    min_crop_px
        Minimum pixel dimension for image crops.
    dataset_name
        Name assigned to output tasks.
    file_name_field
        JSONL field containing a single PDF filename.
    file_names_field
        JSONL field containing a list of PDF filenames (CC-MAIN style).
    url_field
        JSONL field containing the source URL.
    inference_server_endpoint
        OpenAI-compatible inference server endpoint. A Dynamo-backed server is
        the recommended production topology; when omitted, inference runs in
        process.
    inference_server_client_num_workers
        Fixed number of concurrent HTTP client stage workers. Use four times
        the number of inference GPUs.
    inference_server_concurrent_tasks
        Maximum simultaneous PDF groups per served 3.5 Ray Data worker.
        All groups share the worker's ``inference_batch_size`` request limit.
    """

    manifest_path: str | None = None
    zip_base_dir: str | None = None
    pdf_dir: str | None = None
    jsonl_base_dir: str | None = None
    model_path: str = DEFAULT_MODEL_PATH
    backend: str = "vllm"
    pdfs_per_task: int = 10
    max_pdfs: int | None = None
    dpi: int = 300
    max_pages: int = 50
    inference_batch_size: int = 4
    max_num_seqs: int = 64
    max_tokens: int | None = None
    text_in_pic: bool = False
    enforce_eager: bool = False
    min_crop_px: int = 10
    dataset_name: str = "pdf_dataset"
    file_name_field: str = "file_name"
    file_names_field: str = "cc_pdf_file_names"
    url_field: str = "url"
    inference_server_endpoint: str | None = None
    inference_server_model_name: str | None = None
    inference_server_client_num_workers: int = 4
    inference_server_request_timeout_s: float = 300.0
    inference_server_max_retries: int = 3
    parse_version: ParseVersion = field(default="1.x", kw_only=True)
    raster_max_size: tuple[int, int] = field(default=DEFAULT_RASTER_MAX_SIZE, kw_only=True)
    inference_server_sampling_params: dict[str, Any] = field(default_factory=dict, kw_only=True)
    verify_blank_pages: bool = field(default=False, kw_only=True)
    recover_partial_pages: bool = field(default=False, kw_only=True)
    page_png_compress_level: int | None = field(default=None, kw_only=True)
    inference_server_concurrent_tasks: int = field(default=1, kw_only=True)

    def __post_init__(self) -> None:
        super().__init__()
        if self.manifest_path is None:
            msg = "manifest_path is required"
            raise ValueError(msg)
        if self.parse_version not in ("1.x", "3.5"):
            msg = "parse_version must be '1.x' or '3.5'"
            raise ValueError(msg)
        _validate_concurrent_tasks(self.inference_server_concurrent_tasks, self.parse_version)
        if self.parse_version == "3.5":
            if not self.inference_server_endpoint:
                msg = "Parse 3.5 requires inference_server_endpoint"
                raise ValueError(msg)
            if self.model_path == DEFAULT_MODEL_PATH:
                self.model_path = "nvidia/Nemotron-3.5-Parse"
        elif self.inference_server_sampling_params or self.verify_blank_pages or self.recover_partial_pages:
            msg = "Sampling overrides require served Parse 3.5, as do blank verification and partial recovery"
            raise ValueError(msg)
        elif self.max_tokens is None:
            self.max_tokens = DEFAULT_MAX_TOKENS
        self._partitioner = PDFPartitioningStage(
            manifest_path=self.manifest_path,
            pdfs_per_task=self.pdfs_per_task,
            max_pdfs=self.max_pdfs,
            dataset_name=self.dataset_name,
            file_name_field=self.file_name_field,
            file_names_field=self.file_names_field,
            url_field=self.url_field,
        )
        self._preprocessor = PDFPreprocessStage(
            zip_base_dir=self.zip_base_dir,
            pdf_dir=self.pdf_dir,
            jsonl_base_dir=self.jsonl_base_dir,
            dpi=self.dpi,
            max_pages=self.max_pages,
            raster_max_size=self.raster_max_size,
            track_pages=self.parse_version == "3.5",
            verify_blank_pages=self.verify_blank_pages,
            page_png_compress_level=self.page_png_compress_level,
            page_batch_size=self.inference_batch_size,
        )
        if self.inference_server_endpoint is None:
            self._inference = NemotronParseInferenceStage(
                model_path=self.model_path,
                text_in_pic=self.text_in_pic,
                backend=self.backend,
                inference_batch_size=self.inference_batch_size,
                max_num_seqs=self.max_num_seqs,
                max_tokens=self.max_tokens if self.max_tokens is not None else DEFAULT_MAX_TOKENS,
                enforce_eager=self.enforce_eager,
            )
        else:
            if self.inference_server_client_num_workers < 1:
                msg = "inference_server_client_num_workers must be at least 1"
                raise ValueError(msg)
            client = NemotronParseHTTPClientStage(
                endpoint=self.inference_server_endpoint,
                model_name=self.inference_server_model_name or self.model_path,
                model_path=self.model_path,
                text_in_pic=self.text_in_pic,
                request_timeout_s=self.inference_server_request_timeout_s,
                max_retries=self.inference_server_max_retries,
                inference_batch_size=self.inference_batch_size,
                max_tokens=self.max_tokens,
                parse_version=self.parse_version,
                sampling_params=self.inference_server_sampling_params,
                recover_partial_pages=self.recover_partial_pages,
                concurrent_tasks=self.inference_server_concurrent_tasks,
            )
            self.max_tokens = client.max_tokens
            self._inference = client.with_(num_workers=self.inference_server_client_num_workers)
        self._postprocessor = NemotronParsePostprocessStage(
            min_crop_px=self.min_crop_px,
        )

    def inputs(self) -> tuple[list[str], list[str]]:
        return self._partitioner.inputs()

    def outputs(self) -> tuple[list[str], list[str]]:
        return self._postprocessor.outputs()

    def decompose(self) -> list[ProcessingStage]:
        return [self._partitioner, self._preprocessor, self._inference, self._postprocessor]
