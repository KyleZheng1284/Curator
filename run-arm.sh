#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
(cd "$kit" && sha256sum --quiet -c INPUTS.sha256)
arm=${1:?main|guard|rgb|draft16|stack}
attempt=${2:?unique attempt name}
: "${NRL_REPO:?}" "${PARSE_PYTHON:?}" "${EVAL_PYTHON:?}" "${OUTPUT_ROOT:?}" "${CUDA_VISIBLE_DEVICES:?}"
: "${HF_HUB_CACHE:?}" "${RAY_CPU_SLOTS:?}" "${OBJECT_STORE_GIB:?}" "${DC10K_PDFS:?}"
case "$attempt" in ""|.|..|*/*) exit 2;; esac
ref=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["commit"])' "$kit/matrix.json" "$arm")
mkdir -p "$OUTPUT_ROOT"
wt="$OUTPUT_ROOT/source-$ref"
if [[ ! -d "$wt" ]]; then git -C "$NRL_REPO" worktree add --detach "$wt" "$ref"; fi
out="$OUTPUT_ROOT/$attempt"
test ! -e "$out"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 1 > "$out.extraction-gpus.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
env PYTHONPATH="$wt/nemo_retriever/src${PYTHONPATH:+:$PYTHONPATH}" "$PARSE_PYTHON" "$kit/campaign.py" extract --arm "$arm" --output "$out" "${@:3}"
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
trap - EXIT
if [[ ${3:-} == --smoke ]]; then exit 0; fi
"$EVAL_PYTHON" "$kit/campaign.py" score --output "$out"
