# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, serializable provenance contracts for opt-in PDF page budgets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nemo_curator.utils.hash_utils import is_sha256_hex

if TYPE_CHECKING:
    from collections.abc import Iterator

PAGE_BUDGET_SCHEMA = "pdf-page-budget.v1"
EXTRACTION_CONFIG_SCHEMA = "pdf-page-extraction.v1"
PROVENANCE_FIELDS = ("document_id", "source_locator", "source_version", "selection_sha256")


class ExtractionConfigMismatchError(ValueError):
    """An admitted extraction contract differs from effective runtime settings."""


def validate_boolean_flags(**flags: object) -> None:
    for name, value in flags.items():
        if type(value) is not bool:
            msg = f"{name} must be a boolean"
            raise TypeError(msg)


def validate_extraction_config(config: dict[str, Any] | None) -> dict[str, Any]:
    """Copy and check a resolved contract; task layout is not part of it."""
    keys = {"schema", "parser", "model", "request", "render", "transport", "projection"}
    if not isinstance(config, dict) or set(config) != keys or config["schema"] != EXTRACTION_CONFIG_SCHEMA:
        msg = "Page budgeting requires a resolved pdf-page-extraction.v1 configuration"
        raise ValueError(msg)
    for key in keys - {"schema"}:
        if not isinstance(config[key], dict) or not config[key]:
            msg = f"Missing extraction configuration section: {key}"
            raise ValueError(msg)
    for section, key in (("parser", "source_sha256"), ("model", "artifacts_sha256")):
        if not is_sha256_hex(config[section].get(key)):
            msg = f"Extraction configuration requires {section}.{key}"
            raise ValueError(msg)
    if not config["parser"].get("version") or not config["model"].get("revision"):
        msg = "Extraction configuration requires parser version and immutable model revision"
        raise ValueError(msg)
    request = config["request"]
    if set(request) != {"model", "stage", "prompt", "generation"} or request["stage"] != "fullpage":
        msg = "Page budgeting requires the resolved served single-mode request"
        raise ValueError(msg)
    if not request["model"] or not request["prompt"] or not isinstance(request["generation"], dict):
        msg = "Extraction request must include model, prompt and generation settings"
        raise ValueError(msg)
    return json.loads(json.dumps(config, sort_keys=True, allow_nan=False))


def identity_digest(value: Any) -> str:  # noqa: ANN401
    """Hash canonical JSON, independent of dictionary insertion order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def document_identity(entry: dict[str, Any]) -> dict[str, str]:
    """Require an explicit canonical locator and immutable source version.

    A caller must supply a version that identifies the actual source bytes
    (for example their SHA256). URL, task size and page-count metadata are not
    identities: changing any of those must not rename the document.
    """
    source = {}
    for key in ("source_locator", "source_version"):
        value = entry.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            msg = f"Page budgeting requires a nonempty {key} for {entry.get('file_name')!r}"
            raise ValueError(msg)
        source[key] = value
    return {**source, "document_id": identity_digest(source)}


def valid_page_indices(pages: object) -> bool:
    """A selection has at least one distinct, nonnegative physical page number."""
    return (
        isinstance(pages, list)
        and bool(pages)
        and all(isinstance(page, int) and not isinstance(page, bool) and page >= 0 for page in pages)
        and len(set(pages)) == len(pages)
    )


def selected_pages(entry: dict[str, Any]) -> list[int]:
    """Resolve authoritative page selections without opening or rendering PDFs."""
    count = entry.get("num_pages")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        msg = f"num_pages must be a positive integer for {entry.get('file_name')!r}"
        raise ValueError(msg)
    selection = entry.get("selected_page_indices")
    if selection is not None:
        if not valid_page_indices(selection) or (count is not None and max(selection) >= count):
            msg = f"Invalid selected_page_indices for {entry.get('file_name')!r}"
            raise ValueError(msg)
        return list(selection)
    if count is None:
        msg = f"Page budgeting requires num_pages or selected_page_indices for {entry.get('file_name')!r}"
        raise ValueError(msg)
    return list(range(count))


def iter_manifest_records(manifest_path: str) -> Iterator[dict[str, Any]]:
    """Read nonempty lines from a PDF manifest in order."""
    with open(manifest_path) as manifest:
        yield from (json.loads(line) for line in map(str.strip, manifest) if line)


def manifest_pdf_entry(
    record: dict[str, Any], file_name_field: str, file_names_field: str, url_field: str
) -> dict[str, Any]:
    """Normalize configured filename and URL fields for a single PDF."""
    aliases = (file_name_field, file_names_field, url_field, "file_name", "url")
    extra = {key: value for key, value in record.items() if key not in aliases}
    return {"file_name": record[file_name_field], "url": record.get(url_field, ""), **extra}


def iter_manifest_documents(
    manifest_path: str, max_pdfs: int | None, file_name_field: str, file_names_field: str, url_field: str
) -> Iterator[tuple[dict[str, Any], dict[str, str], str]]:
    """Yield page-budget entries, source identities and sample IDs in manifest order."""
    if max_pdfs is not None and (not isinstance(max_pdfs, int) or max_pdfs < 0):
        msg = "Page-budget max_pdfs must be a nonnegative integer"
        raise ValueError(msg)
    seen, samples = set(), set()
    for record in iter_manifest_records(manifest_path):
        if not isinstance(record, dict) or file_names_field in record:
            msg = "Page budgeting requires one counted, versioned PDF per manifest record"
            raise ValueError(msg)
        filename = record.get(file_name_field)
        if not isinstance(filename, str) or not filename:
            msg = f"Page-budget manifest record lacks a nonempty {file_name_field!r}"
            raise ValueError(msg)
        entry = manifest_pdf_entry(record, file_name_field, file_names_field, url_field)
        identity = document_identity(entry)
        key = identity["document_id"]
        sample = filename.rsplit(".", 1)[0]
        if key in seen or sample in samples:
            msg = f"Duplicate document or ambiguous sample_id: {filename!r}"
            raise ValueError(msg)
        seen.add(key)
        samples.add(sample)
        yield entry, identity, sample
        if max_pdfs == len(seen):
            break


def output_inventory_scope(
    manifest_path: str, max_pdfs: int | None, file_name_field: str, file_names_field: str, url_field: str
) -> tuple[str, str, int | None, str, str, str]:
    """Identify the finalizer for the same manifest selection."""
    path = str(Path(manifest_path).resolve())
    return "pdf_page_budget_validation", path, max_pdfs, file_name_field, file_names_field, url_field


def validate_chunk_pages(chunk: dict[str, Any], pages: list[dict[str, Any]]) -> None:
    """Verify actual physical pages against a chunk, rather than its row count."""
    expected = chunk["page_indices"]
    actual = [page.get("page_number") for page in pages]
    if len(actual) != len(expected) or set(actual) != set(expected):
        msg = f"Missing, duplicate or unexpected physical pages for {chunk['document_id']}: {actual!r}"
        raise ValueError(msg)
    for page in pages:
        if (
            page.get("document_id") != chunk["document_id"]
            or page.get("pdf_name") != chunk["pdf_name"]
            or page.get("sample_id") != chunk["sample_id"]
        ):
            msg = f"Page provenance does not match document {chunk['document_id']}"
            raise ValueError(msg)


def output_version(metadata: dict[str, Any]) -> str:
    """Identify effective served semantics, independent of ignored/layout knobs."""
    config = validate_extraction_config(metadata.get("pdf_extraction_config"))
    return identity_digest({"schema": PAGE_BUDGET_SCHEMA, "extraction": config})
