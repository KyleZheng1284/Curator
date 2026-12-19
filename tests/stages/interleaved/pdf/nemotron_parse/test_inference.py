# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of served page outcomes with the Parse 3.5 decoder."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pyarrow as pa
import pytest
from openai import APIStatusError

from nemo_curator.models.client.openai_client import AsyncOpenAIClient
from nemo_curator.stages.interleaved.pdf.nemotron_parse.inference import NemotronParseHTTPClientStage
from nemo_curator.tasks import InterleavedBatch

_ENDPOINT = "http://localhost/v1"
_BLANK = '{"verified_blank":true}'
_TEXT = "This paragraph has a complete body and a closing class tag."
_BLOCK = f"<x_0.00><y_0.00>{_TEXT}<x_1.00><y_0.50><class_Text>"


def _stage(
    *,
    recover_partial_pages: bool = False,
    max_tokens: int | None = None,
    sampling_params: dict[str, Any] | None = None,
) -> NemotronParseHTTPClientStage:
    pytest.importorskip("nemotron_parse.inference")
    return NemotronParseHTTPClientStage(
        endpoint=_ENDPOINT,
        model_name="parse",
        parse_version="3.5",
        max_tokens=max_tokens,
        recover_partial_pages=recover_partial_pages,
        sampling_params=sampling_params or {},
    )


def _batch(*pages: dict[str, object]) -> InterleavedBatch:
    rows = [
        {
            "sample_id": "doc",
            "position": index,
            "modality": "page_image",
            "binary_content": b"image",
            "source_ref": None,
            "materialize_error": None,
            **page,
        }
        for index, page in enumerate(pages)
    ]
    return InterleavedBatch(dataset_name="test", data=pa.Table.from_pylist(rows))


def _response(text: str, reason: str = "stop") -> SimpleNamespace:
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=reason)
    return SimpleNamespace(choices=[choice], usage=None)


@pytest.mark.parametrize(("error", "source"), [("render_failed", None), (None, _BLANK)])
def test_missing_images_preserve_entire_batch_without_http(error: str | None, source: str | None) -> None:
    page: dict[str, object] = {"binary_content": None, "materialize_error": error, "source_ref": source}
    with patch.object(AsyncOpenAIClient, "query_model_response") as query:
        result = _stage().process(_batch(page, page))
    query.assert_not_called()
    assert result is not None
    table = result.to_pyarrow()
    assert table["position"].to_pylist() == [0, 1]
    assert table["source_ref"].to_pylist() == [source, source]
    assert table["materialize_error"].to_pylist() == [error, error]
    assert table["partial_reason"].to_pylist() == [None, None]
    assert table["text_content"].to_pylist() == ["", ""]


def test_page_failures_are_isolated_and_default_to_no_recovery() -> None:
    task = _batch(
        {"binary_content": None},
        {"source_ref": '{"page":1}'},
        {"materialize_error": "render_failed"},
        {},
        {"source_ref": _BLANK},
        {},
        {},
        {},
        {},
    )
    responses = [
        TimeoutError("sensitive transport details"),
        _response(_BLOCK, "length"),
        _response(_BLOCK, "repetition"),
        _response("   "),
        _response("sensitive server details", "error"),
        _response(_BLOCK),
    ]
    with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=responses) as query:
        result = _stage().process(task)
    assert result is not None
    assert query.await_count == len(responses)
    table = result.to_pyarrow()
    assert table["source_ref"].to_pylist() == task.to_pyarrow()["source_ref"].to_pylist()
    assert table["materialize_error"].to_pylist() == [
        "missing_image",
        "request_error",
        "render_failed",
        "length",
        None,
        "repetition",
        "empty_response",
        "incomplete_generation",
        None,
    ]
    assert table["text_content"].to_pylist() == [""] * 8 + [_BLOCK]
    assert table["partial_reason"].null_count == len(table)


def test_all_failed_requests_keep_rows_without_error_payloads() -> None:
    responses = [
        APIStatusError("private server details", response=Mock(status_code=503), body=None),
        SimpleNamespace(error="private server details"),
        SimpleNamespace(choices=[], usage=None),
    ]
    with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=responses):
        result = _stage().process(_batch({}, {}, {}))
    assert result is not None
    table = result.to_pyarrow()
    assert table["text_content"].to_pylist() == ["", "", ""]
    assert table["materialize_error"].to_pylist() == ["request_error", "request_error", "empty_response"]


def test_recovered_prefixes_decode_as_body_blocks_and_keep_generation_overrides() -> None:
    detection = {"max_pattern_size": 16, "min_count": 4, "min_pattern_size": 0}
    overrides = {"repetition_detection": detection, "temperature": 0.1, "top_k": 12}
    stage = _stage(recover_partial_pages=True, max_tokens=256, sampling_params=overrides)
    from nemotron_parse.postprocessing import postprocess_document

    responses = [
        _response(_BLOCK + "<x_0.00><y_0.50>unfinished", "length"),
        _response(_BLOCK + "loop " * 12, "repetition"),
        _response(_BLOCK),
    ]
    with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=responses) as query:
        result = stage.process(_batch({}, {}, {}))
    config = query.await_args_list[0].kwargs["generation_config"]
    assert config.max_tokens == 256
    assert config.temperature == 0.1
    assert config.extra_kwargs["extra_body"]["repetition_detection"] == detection
    assert config.extra_kwargs["extra_body"]["top_k"] == 12
    assert result is not None
    table = result.to_pyarrow()
    assert table["partial_reason"].to_pylist() == ["length", "repetition", None]
    assert table["materialize_error"].to_pylist() == [None, None, None]
    for raw in table["text_content"].to_pylist():
        assert raw == _BLOCK
        assert [block["content"] for block in postprocess_document(raw)["blocks"]] == [_TEXT]


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (_BLOCK, "repetition"),
        (_BLOCK + "...", "repetition"),
        (_BLOCK + "loop " * 12, "error"),
        (_BLOCK.replace("class_Text", "class_Page-header"), "length"),
        (_BLOCK.replace(_TEXT, "repeated phrase " * 30), "length"),
        (_BLOCK * 5, "length"),
        (_BLOCK.replace("0.00", "0..0"), "length"),
        (_BLOCK.replace("1.00", "1.20"), "length"),
        (_BLOCK.removesuffix("<class_Text>"), "length"),
    ],
)
def test_recovery_rejects_unsafe_or_unverified_output(raw: str, reason: str) -> None:
    with patch.object(AsyncOpenAIClient, "query_model_response", return_value=_response(raw, reason)):
        result = _stage(recover_partial_pages=True).process(_batch({}))
    assert result is not None
    (row,) = result.to_pyarrow().to_pylist()
    assert row["materialize_error"]
    assert row["text_content"] == ""
    assert row["partial_reason"] is None


@pytest.mark.parametrize(
    "detection",
    [
        (8, 3),
        {"max_pattern_size": True, "min_count": 3},
        {"max_pattern_size": 8, "min_count": 1},
        {"max_pattern_size": 8, "min_count": 2, "min_pattern_size": 9},
        {"max_pattern_size": 8, "min_count": 4, "min_pattern_size": 8},
        {"max_pattern_size": 32, "min_count": 2},
        {"max_pattern_size": 8, "min_count": 2, "bad_key": 0},
    ],
)
def test_invalid_detection_is_rejected_before_requests(detection: object) -> None:
    with pytest.raises(ValueError, match="repetition_detection"):
        _stage(max_tokens=32, sampling_params={"repetition_detection": detection})


def test_configuration_and_system_errors_propagate() -> None:
    stage = _stage()
    response = Mock(status_code=401)
    for exc in (APIStatusError("unauthorized", response=response, body=None), MemoryError(), ValueError()):
        with patch.object(AsyncOpenAIClient, "query_model_response", side_effect=exc), pytest.raises(type(exc)):
            stage.process(_batch({}))


def test_legacy_requests_still_fail_the_task() -> None:
    stage = NemotronParseHTTPClientStage(endpoint=_ENDPOINT, model_name="legacy")
    assert stage.process(_batch({"binary_content": None})) is None
    with (
        patch.object(AsyncOpenAIClient, "query_model_response", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        stage.process(_batch({}))
    with pytest.raises(ValueError, match="recover_partial_pages"):
        NemotronParseHTTPClientStage(endpoint=_ENDPOINT, model_name="legacy", recover_partial_pages=True)
