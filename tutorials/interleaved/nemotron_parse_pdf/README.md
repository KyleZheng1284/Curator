# PDF Extraction Pipeline using Nemotron-Parse

Convert PDFs into structured, interleaved parquet — text blocks, tables, images, and captions in reading order — using **Nemotron-Parse v1.2** by default. For a served 3.5 model, see [Single-pass parsing with Nemotron-Parse 3.5](#single-pass-parsing-with-nemotron-parse-35).

We recommend using NeMo Curator's Dynamo-backed
`InferenceServer` with the HTTP client stage instead of loading vLLM inside the
pipeline stage. Internal comparisons found this to be the better default
because the serving layer can batch requests across pipeline tasks and keep
model replicas fed while PDF rendering and postprocessing scale independently.

We tested v1.2 on 8 H100 GPUs with request concurrency values of 32 and
64. Use this starting configuration:

- One inference-server replica per GPU.
- A fixed HTTP stage pool of `4 * num_gpus` workers.
- `inference_batch_size=32`, which is the maximum number of concurrent page
  requests sent by each HTTP client worker. Because the best value depends on
  the GPU and corpus, benchmark 64 on the target workload and keep it only if it
  improves throughput without request failures or out-of-memory errors.

## Setup

```bash
git clone https://github.com/NVIDIA-NeMo/Curator.git
cd Curator
pip install uv
uv sync --extra interleaved_cuda13 --extra inference_server --extra cv2
```

OpenCV is required for PDF page rendering and postprocessing but is not part of
the `all` extra, so the NeMo Curator container does not include it. Inside the
container, install it from the checkout's root with:

```bash
bash docker/common/install_cv2.sh
```

This installs the OpenCV dependencies using the checkout's constraints and
overrides while keeping the installed NumPy version.
Verify with `python -c "import cv2"`.

The NeMo Curator container includes the `etcd` and `nats-server` binaries that
Dynamo starts. For a source environment outside the container, install them
with [`docker/common/install_etcd_nats.sh`](https://github.com/NVIDIA-NeMo/Curator/blob/main/docker/common/install_etcd_nats.sh)
before running the recommended entry point.

## Run the tutorial

**Step 1 — Create a manifest listing your PDFs:**

```bash
# One JSON line per PDF
for f in /path/to/pdfs/*.pdf; do
    echo "{\"file_name\": \"$(basename $f)\"}" >> manifest.jsonl
done
```

**Step 2 — Start Dynamo and run the pipeline (recommended):**

```bash
uv run python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --model-path nvidia/NVIDIA-Nemotron-Parse-v1.2 \
    --inference-batch-size 32
```

`main.py` detects the Ray-visible GPUs, starts one Dynamo model replica per GPU,
waits for the OpenAI-compatible endpoint to become healthy, runs the pipeline,
and stops Dynamo. No separately managed server process is required. It fixes
the HTTP stage pool at `4 * num_gpus` workers. Use `CUDA_VISIBLE_DEVICES` or
your Ray cluster resources to control which GPUs are used.

`main.py` starts Dynamo with vLLM unless you supply `--inference-server-endpoint`.

**Alternative — Run inference in process:**

```bash
uv pip install albumentations==2.0.8  # required by the model's remote processor code
uv run python tutorials/interleaved/nemotron_parse_pdf/inprocess.py \
    --manifest manifest.jsonl \
    --pdf-dir /path/to/pdfs \
    --output-dir /path/to/output \
    --backend vllm \
    --enforce-eager
```

Use `inprocess.py` for local validation and debugging when you do not want a
separate serving topology.

The in-process and Ray Serve paths use Triton attention automatically on
Ampere GPUs, following the model's A100/A10 guidance. On Blackwell, they also
use Triton with vLLM versions before 0.23 to avoid the affected
FlashInfer/TRTLLM implementation. Ray Serve bases this choice on the
driver-visible GPU and assumes its architecture matches the serving replicas.
Explicit settings are preserved.

The entry point uses `create_nemotron_parse_inference_server`, which keeps the
Nemotron-Parse vLLM, Dynamo, and runtime-environment settings shared with the
benchmark. See the [Inference Server guide](https://docs.nvidia.com/nemo/curator/latest/curate-text/synthetic/inference-server)
for details about the underlying configuration objects.

## Single-pass parsing with Nemotron-Parse 3.5

After step 1, use this command instead of starting Dynamo if you
already have an OpenAI-compatible 3.5 endpoint. Install the official
`nemotron_parse` package from the matching local 3.5 checkpoint on the driver
and all PDF workers. Replace `localhost` with a host reachable from every
worker and match `--inference-server-model-name` to the served name.

```bash
python tutorials/interleaved/nemotron_parse_pdf/main.py \
    --manifest manifest.jsonl --pdf-dir /path/to/pdfs --output-dir /path/to/output \
    --parse-version 3.5 --inference-server-endpoint http://localhost:8000/v1 \
    --inference-server-model-name nemotron-parse --inference-server-client-num-workers 4 \
    --inference-batch-size 32 --dpi 200 --raster-max-size 1024 1024 --max-pages 50
```

The example processes the first 50 pages per PDF. Increase `--max-pages` if
needed. With `--inference-batch-size 32`, each of the four HTTP workers can
have up to 32 page requests in progress across all its tasks, including
request preparation and base64 encoding.

In Python, the keyword-only `NemotronParsePDFReader` argument
`inference_server_concurrent_tasks` limits how many independent PDF groups
each worker in the fixed HTTP pool can process at once. It defaults to `1`
and requires a positive integer, not a Boolean. Values above `1` require
served Parse 3.5 on Ray Data. There is no corresponding CLI flag.

All groups on a worker share its `inference_batch_size` limit. For example,
with `inference_server_concurrent_tasks=4` and `inference_batch_size=32`,
16 workers still allow at most 16 × 32 = 512 concurrent requests. Each
completed group can move on to postprocessing and writing independently.
The reader does not stream partially processed PDFs or guarantee group order.
Overlapping more groups can increase memory use.

In Python, `NemotronParsePDFReader` accepts the keyword-only argument
`page_png_compress_level` (`None` for Pillow's default or an integer from
0 to 9). It controls lossless PNG compression for pages sent to the 3.5
server, not output image crops. There is no corresponding CLI flag.

For Curator-managed Dynamo, replace `--inference-server-endpoint http://localhost:8000/v1`
with `--nemotron-parse-path /path/to/checkpoint --model-path /path/to/checkpoint`.
Use the complete 3.5 model repository, including weights, accessible on all serving nodes.

### Check page outcomes

With `parse_version="3.5"`, `page_number` and `source_ref.page` preserve the
zero-based physical page index, even if rendering stops early. The metadata
row's `text_content` JSON includes a `page_outcomes` entry with `page_number`,
`status`, and `reason` for each page up to `max_pages`. Extracted pages are
`populated`; `failed` rows carry `materialize_error`. For Parse 3.5 this
tutorial sets the Parquet writer's `on_materialize_error="warn"` to keep
failure rows. The writer's default policy stops the job instead.

Two optional `NemotronParsePDFReader` arguments in Python default to `False`:

- `verify_blank_pages=True` allows `empty` only if the source page renders
  entirely white and contains no PDF text.
- `recover_partial_pages=True` can retain usable blocks as `partial` after
  length or repetition stops. The page may be incomplete.

To check coverage, map each manifest `file_name` to its selected page count
and pass a list of output Parquet paths. For a single three-page PDF:

```python
from glob import glob

from nemo_curator.stages.interleaved.pdf.nemotron_parse.validation import validate_page_outputs

expected_pages: dict[str, int] = {"document.pdf": 3}
output_paths: list[str] = glob("/path/to/output/**/*.parquet", recursive=True)
counts = validate_page_outputs(expected_pages=expected_pages, output_paths=output_paths)
```

Inspect the returned status counts. Passing validation does not mean every
page succeeded.

## Input formats

The pipeline supports three input formats selected by a mutually exclusive flag:

| Flag | Description |
|------|-------------|
| `--pdf-dir PATH` | Flat directory of `.pdf` files |
| `--zip-base-dir PATH` | CC-MAIN-style numbered zip archives |
| `--jsonl-base-dir PATH` | GitHub-style JSONL with base64-encoded PDFs |

## Output schema

Each row in the output parquet is one **document element** in reading order:

| Column | Type | Description |
|--------|------|-------------|
| `sample_id` | string | PDF filename without extension |
| `position` | int | Element index within document |
| `modality` | string | `text`, `image`, `table`, or `metadata` |
| `content_type` | string | `text/markdown`, `image/png`, or `application/json` |
| `text_content` | string | Extracted text (markdown for text/tables) |
| `binary_content` | bytes | PNG bytes for image elements |
| `page_number` | int | Source page (0-indexed) |
| `url` | string | Source URL from manifest |

**Read the output:**

```python
import pandas as pd

df = pd.read_parquet("output/my_doc.parquet")
print(df[["modality", "content_type", "text_content"]].head(10))

# All text
text_blocks = df[df["modality"] == "text"]["text_content"].tolist()

# All images
from PIL import Image
import io
images = [Image.open(io.BytesIO(b)) for b in df[df["modality"] == "image"]["binary_content"]]
```

## Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--backend` | `vllm` | In-process engine (`inprocess.py` only); also supports `hf`. |
| `--enforce-eager` | off | Skip vLLM CUDA graph capture (~35 min savings on first run) |
| `--max-num-seqs` | 64 | Max concurrent sequences for vLLM |
| `--inference-batch-size` | 32 (`main.py`), 4 (`inprocess.py`) | Concurrent requests per HTTP worker, or pages per in-process HF pass |
| `--pdfs-per-task` | 10 | PDFs batched per processing task |
| `--max-pdfs` | — | Cap total PDFs (for testing) |
| `--dpi` | 300 | PDF rendering resolution |
| `--max-pages` | 50 | Max pages per PDF |
| `--text-in-pic` | off | Predict text inside images (v1.2+ feature) |
