import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from hashlib import sha1
from inspect import signature
from itertools import combinations
from pathlib import Path

import pandas as pd

from ._path_utils import (
    is_unsafe_relative_path,
    relative_path_to_posix,
    resolve_relative_path_within_root,
)


DATASET_TASK_TYPES = ("plagiarism",)
DATASET_KINDS = ("pair_classification", "retrieval")
DATASET_CATALOG_KINDS = (*DATASET_KINDS, "clone_discovery", "single_snippet_classification")
DATASET_ACCESS_TYPES = ("bundled", "download", "manual", "external")
DATASET_TASK_FAMILIES = ("pair", "retrieval")
DATASET_MANIFEST_VERSION = 1
DATASET_MANIFEST_CREDENTIAL_FIELDS = {
    "access_token",
    "api_key",
    "apikey",
    "client_secret",
    "password",
    "secret",
    "token",
}
_DATASET_REGISTRY = {}
_DATASET_SOURCE_HANDLERS = {}
_DATASET_PRESETS = {}
_DATASET_ADAPTERS = {}
_STAGED_REMOTE_SOURCES = frozenset({"github", "zenodo", "huggingface", "kaggle"})
_REMOTE_PROVENANCE_FILENAME = ".matheel-source-provenance"
_DEFAULT_MAX_DOWNLOAD_BYTES = 10 * 1024**3
_DEFAULT_MAX_ARCHIVE_MEMBERS = 100_000
_DEFAULT_MAX_ARCHIVE_MEMBER_BYTES = 4 * 1024**3
_DEFAULT_MAX_ARCHIVE_TOTAL_BYTES = 20 * 1024**3


@dataclass(frozen=True)
class DatasetRegistryEntry:
    name: str
    task_type: str
    dataset_kind: str
    languages: tuple[str, ...]
    license: str
    source_url: str
    access: str
    citation: str = ""
    notes: str = ""
    task_families: tuple[str, ...] = ()
    pilot: bool = False


@dataclass(frozen=True)
class PairDataset:
    root: Path
    files: pd.DataFrame
    pairs: pd.DataFrame
    metadata: dict


@dataclass(frozen=True)
class RetrievalDataset:
    root: Path
    files: pd.DataFrame
    queries: pd.DataFrame
    corpus: pd.DataFrame
    qrels: pd.DataFrame
    metadata: dict


def available_dataset_task_types():
    """Return the domains declared by built-in and registered datasets."""
    return tuple(sorted({
        *DATASET_TASK_TYPES,
        *(entry.task_type for entry in _DATASET_REGISTRY.values()),
        *(preset["task_type"] for preset in _DATASET_PRESETS.values() if preset.get("task_type")),
    }))


def normalize_dataset_task_type(value, default="plagiarism"):
    """Validate an extensible dataset domain, independently of evaluation protocol.

    Missing metadata retains the historical plagiarism domain. Explicit domains
    use stable snake_case identifiers; protocol names cannot be used as domains.
    """
    if value is None:
        value = default
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", value.strip().lower()):
        raise ValueError("task_type must be a non-empty snake_case dataset domain, such as 'plagiarism'.")
    key = value.strip().lower()
    if key in {"pair", "pair_classification", "retrieval"}:
        raise ValueError("task_type describes a dataset domain; use dataset_kind/task_family for the evaluation protocol.")
    return key


def dataset_task_type(dataset_or_metadata):
    """Return a loaded dataset or metadata mapping's domain (legacy: plagiarism)."""
    metadata = getattr(dataset_or_metadata, "metadata", dataset_or_metadata)
    if not isinstance(metadata, dict):
        raise ValueError("dataset_task_type expects a dataset or metadata dict.")
    return normalize_dataset_task_type(metadata.get("task_type"))


def available_dataset_kinds():
    return DATASET_KINDS


def registered_datasets(task_type=None, dataset_kind=None):
    """List each named dataset once, including all protocols supported by its preset."""
    names = _DATASET_REGISTRY.keys() | _DATASET_PRESETS.keys()
    entries = tuple(get_dataset_entry(name) for name in sorted(names))
    if task_type is not None:
        requested_task = normalize_dataset_task_type(task_type)
        entries = tuple(entry for entry in entries if entry.task_type == requested_task)
    if dataset_kind is not None:
        requested_kind = _normalize_choice(dataset_kind, DATASET_CATALOG_KINDS, "dataset_kind")
        family = "pair" if requested_kind == "pair_classification" else requested_kind
        entries = tuple(entry for entry in entries if family in entry.task_families)
    return entries


def get_dataset_entry(name):
    key = _normalize_name(name)
    if key in _DATASET_REGISTRY:
        return _DATASET_REGISTRY[key]
    if key not in _DATASET_PRESETS:
        raise KeyError(f"Unknown registered dataset: {name}")
    # Project public fields at lookup time. Never expose a preset's local path,
    # credentials, or resolver options, and keep preset overrides visible.
    preset = _DATASET_PRESETS[key]
    families = preset["task_families"]
    return DatasetRegistryEntry(
        name=key,
        task_type=dataset_task_type(preset),
        dataset_kind="pair_classification" if families[0] == "pair" else "retrieval",
        task_families=families,
        languages=tuple(preset.get("languages") or ()),
        license=preset.get("license") or "unknown",
        source_url=preset.get("source_url") or preset.get("url") or "",
        access="download" if preset.get("source") in _STAGED_REMOTE_SOURCES else "manual",
        citation=preset.get("citation") or "",
        notes=preset.get("notes") or "",
    )


def register_dataset_entry(
    name,
    task_type,
    dataset_kind,
    languages=(),
    license="unknown",
    source_url="",
    access="manual",
    citation="",
    notes="",
    overwrite=False,
    *,
    pilot=False,
):
    key = _normalize_name(name)
    if key in _DATASET_REGISTRY and not overwrite:
        raise ValueError(f"Dataset registry entry already exists: {key}")
    kind = _normalize_choice(dataset_kind, DATASET_CATALOG_KINDS, "dataset_kind")
    entry = DatasetRegistryEntry(
        name=key,
        task_type=normalize_dataset_task_type(task_type),
        dataset_kind=kind,
        task_families=("pair" if kind == "pair_classification" else kind,),
        pilot=pilot,
        languages=tuple(str(language).strip().lower() for language in (languages or ()) if str(language).strip()),
        license=str(license or "unknown").strip() or "unknown",
        source_url=str(source_url or "").strip(),
        access=_normalize_choice(access, DATASET_ACCESS_TYPES, "access"),
        citation=str(citation or "").strip(),
        notes=str(notes or "").strip(),
    )
    _DATASET_REGISTRY[key] = entry
    return entry


def available_dataset_sources():
    return tuple(sorted(_DATASET_SOURCE_HANDLERS))


def register_dataset_source(name, resolver, overwrite=False):
    key = _normalize_name(name)
    if not callable(resolver):
        raise ValueError("Dataset source resolver must be callable.")
    if key in _DATASET_SOURCE_HANDLERS and not overwrite:
        raise ValueError(f"Dataset source already exists: {key}")
    _DATASET_SOURCE_HANDLERS[key] = resolver
    return resolver


def resolve_dataset_source(
    source,
    identifier,
    destination=None,
    revision="main",
    token=None,
    split=None,
):
    source_key = _normalize_name(source or "local")
    if source_key not in _DATASET_SOURCE_HANDLERS:
        supported = ", ".join(available_dataset_sources())
        raise KeyError(f"Unknown dataset source: {source_key}. Available sources: {supported}")

    resolved_destination = destination
    if resolved_destination is None and source_key != "local":
        resolved_destination = _default_dataset_destination(
            source_key,
            identifier,
            revision=revision,
            split=split,
        )
    if resolved_destination is not None:
        resolved_destination = _coerce_path(resolved_destination)

    resolver = _DATASET_SOURCE_HANDLERS[source_key]
    resolver_kwargs = {
        "identifier": identifier,
        "destination": resolved_destination,
        "revision": revision,
        "token": token,
        "split": split,
    }
    if source_key in _STAGED_REMOTE_SOURCES:
        resolved = _resolve_staged_remote_source(source_key, resolver, resolver_kwargs)
    else:
        resolved = _invoke_with_supported_kwargs(resolver, **resolver_kwargs)
    return _coerce_path(resolved)


def resolve_dataset_path(*args, **kwargs):
    return resolve_dataset_source(*args, **kwargs)


def available_dataset_adapters():
    return tuple(sorted(_DATASET_ADAPTERS))


def register_dataset_adapter(name, adapter, overwrite=False):
    key = _normalize_name(name)
    if not callable(adapter):
        raise ValueError("Dataset adapter must be callable.")
    if key in _DATASET_ADAPTERS and not overwrite:
        raise ValueError(f"Dataset adapter already exists: {key}")
    _DATASET_ADAPTERS[key] = adapter
    return adapter


def adapt_pair_dataset(
    source_root,
    adapter="auto_pair_tabular",
    destination=None,
    dataset_name=None,
    adapter_options=None,
    task_type=None,
):
    return _adapt_dataset(
        source_root,
        dataset_kind="pair_classification",
        adapter=adapter,
        destination=destination,
        dataset_name=dataset_name,
        adapter_options=_adapter_options_with_task_type(adapter_options, task_type),
    )


def adapt_retrieval_dataset(
    source_root,
    adapter="auto_retrieval_tabular",
    destination=None,
    dataset_name=None,
    adapter_options=None,
    task_type=None,
):
    return _adapt_dataset(
        source_root,
        dataset_kind="retrieval",
        adapter=adapter,
        destination=destination,
        dataset_name=dataset_name,
        adapter_options=_adapter_options_with_task_type(adapter_options, task_type),
    )


def available_dataset_presets():
    return tuple(sorted(_DATASET_PRESETS))


def register_dataset_preset(name, spec, overwrite=False):
    key = _normalize_name(name)
    if not isinstance(spec, dict):
        raise ValueError("Dataset preset spec must be a dict.")
    if "identifier" not in spec:
        raise ValueError("Dataset preset spec must include an identifier.")
    if key in _DATASET_PRESETS and not overwrite:
        raise ValueError(f"Dataset preset already exists: {key}")

    payload = dict(spec)
    payload.setdefault("name", key)
    if "task_type" in payload:
        payload["task_type"] = normalize_dataset_task_type(payload["task_type"], default=None)
    payload["task_families"] = _normalize_task_families(
        payload.get("task_families") or payload.get("task_family") or ("pair",)
    )
    _DATASET_PRESETS[key] = payload
    return get_dataset_preset(key)


def get_dataset_preset(name):
    key = _normalize_name(name)
    try:
        preset = _DATASET_PRESETS[key]
    except KeyError as exc:
        supported = ", ".join(available_dataset_presets())
        raise KeyError(f"Unknown dataset preset: {key}. Available presets: {supported}") from exc
    payload = dict(preset)
    payload["task_families"] = tuple(payload.get("task_families") or ("pair",))
    return payload


def dataset_preset_task_families(name):
    return get_dataset_preset(name)["task_families"]


def dataset_preset_task_type(name):
    return dataset_task_type(get_dataset_preset(name))


def available_dataset_presets_by_task_type(task_type):
    requested = normalize_dataset_task_type(task_type)
    return tuple(name for name in available_dataset_presets() if dataset_preset_task_type(name) == requested)


def available_dataset_presets_by_task(task_family):
    requested = _normalize_task_family(task_family)
    return tuple(
        preset_name
        for preset_name in available_dataset_presets()
        if requested in dataset_preset_task_families(preset_name)
    )


def load_dataset_manifest(manifest_path):
    path = _coerce_path(manifest_path)
    payload = _read_dataset_manifest_payload(path)
    if not isinstance(payload, dict):
        raise ValueError("Dataset manifest must be a JSON/YAML object.")
    _reject_dataset_manifest_credentials(payload)

    version = payload.get("version")
    if int(version or 0) != DATASET_MANIFEST_VERSION:
        raise ValueError(f"Dataset manifest version must be {DATASET_MANIFEST_VERSION}.")

    task = payload.get("task")
    normalized_task = _normalize_task_family(task) if task is not None else None
    specs = [
        _normalize_dataset_manifest_spec(spec, path.parent)
        for spec in _dataset_manifest_specs(payload)
    ]
    return {
        "version": DATASET_MANIFEST_VERSION,
        "task": normalized_task,
        "datasets": specs,
    }


def load_pair_datasets_from_manifest(manifest_path):
    manifest = load_dataset_manifest(manifest_path)
    _ensure_manifest_supports_task(manifest, "pair")
    return load_pair_datasets(manifest["datasets"])


def load_retrieval_datasets_from_manifest(manifest_path):
    manifest = load_dataset_manifest(manifest_path)
    _ensure_manifest_supports_task(manifest, "retrieval")
    return load_retrieval_datasets(manifest["datasets"])


def load_pair_datasets(dataset_specs):
    specs = _coerce_dataset_specs(dataset_specs)
    loaded = []
    names = []
    for spec in specs:
        _ensure_spec_supports_task(spec, "pair")
        root = _resolve_dataset_spec_root(spec)
        adapter = spec.get("adapter")
        if adapter:
            options = _adapter_options_with_split(spec)
            root = adapt_pair_dataset(
                root,
                adapter=adapter,
                destination=spec.get("adapted_destination"),
                dataset_name=spec.get("name"),
                adapter_options=options,
            )
        loaded.append(_dataset_with_spec_metadata(load_pair_dataset(root), spec))
        names.append(spec["name"])

    if len(loaded) == 1:
        return loaded[0]
    return merge_pair_datasets(loaded, dataset_names=names)


def load_retrieval_datasets(dataset_specs):
    specs = _coerce_dataset_specs(dataset_specs)
    loaded = []
    names = []
    for spec in specs:
        _ensure_spec_supports_task(spec, "retrieval")
        root = _resolve_dataset_spec_root(spec)
        adapter = spec.get("retrieval_adapter") or spec.get("adapter")
        if adapter:
            options = _adapter_options_with_split(spec)
            root = adapt_retrieval_dataset(
                root,
                adapter=adapter,
                destination=spec.get("adapted_destination"),
                dataset_name=spec.get("name"),
                adapter_options=options,
            )
        loaded.append(_dataset_with_spec_metadata(load_retrieval_dataset(root), spec))
        names.append(spec["name"])

    if len(loaded) == 1:
        return loaded[0]
    return merge_retrieval_datasets(loaded, dataset_names=names)


def load_pair_dataset(dataset_root):
    root = _coerce_path(dataset_root)
    metadata = _read_json(root / "metadata.json")
    files = _load_files_manifest(root)
    pairs_path = root / "pairs.csv"
    if not pairs_path.exists():
        raise ValueError(f"Missing pairs manifest: {pairs_path}")
    pairs = _read_csv_lossless(pairs_path)
    dataset = PairDataset(root=root, files=files, pairs=pairs, metadata=metadata)
    return validate_pair_dataset(dataset)


def write_pair_dataset(dataset_root, files, pairs, metadata=None):
    payload = _normalize_metadata(metadata, dataset_kind="pair_classification")
    root = _coerce_path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    files_manifest = _write_files_manifest(root, files, manifests=("pairs.csv",))
    pairs_frame = _coerce_frame(pairs, required_columns=("left_id", "right_id", "label"), frame_name="pairs")
    pairs_frame["left_id"] = pairs_frame["left_id"].map(lambda value: _normalize_id(value, "left_id"))
    pairs_frame["right_id"] = pairs_frame["right_id"].map(lambda value: _normalize_id(value, "right_id"))
    pairs_frame["label"] = pairs_frame["label"].map(_normalize_binary_label)
    pairs_frame.to_csv(root / "pairs.csv", index=False)
    _write_json(root / "metadata.json", payload)
    return validate_pair_dataset(
        PairDataset(root=root, files=files_manifest, pairs=pairs_frame, metadata=payload)
    )


def validate_pair_dataset(dataset):
    if isinstance(dataset, (str, os.PathLike)):
        dataset = load_pair_dataset(dataset)
    if not isinstance(dataset, PairDataset):
        raise ValueError("validate_pair_dataset expects a PairDataset or dataset path.")

    metadata = _normalize_metadata(dataset.metadata, dataset_kind="pair_classification")
    if metadata["dataset_kind"] != "pair_classification":
        raise ValueError("Pair datasets must use dataset_kind='pair_classification'.")

    files = _coerce_frame(dataset.files, required_columns=("file_id", "file_path"), frame_name="files")
    pairs = _coerce_frame(dataset.pairs, required_columns=("left_id", "right_id", "label"), frame_name="pairs")
    files["file_id"] = files["file_id"].map(lambda value: _normalize_id(value, "file_id"))
    files["file_path"] = files["file_path"].map(_normalize_relative_file_path)
    pairs["left_id"] = pairs["left_id"].map(lambda value: _normalize_id(value, "left_id"))
    pairs["right_id"] = pairs["right_id"].map(lambda value: _normalize_id(value, "right_id"))
    pairs["label"] = pairs["label"].map(_normalize_binary_label)

    duplicate_ids = files["file_id"][files["file_id"].duplicated()].tolist()
    if duplicate_ids:
        raise ValueError(f"files.csv contains duplicate file_id values: {', '.join(sorted(set(duplicate_ids)))}")

    file_ids = set(files["file_id"].tolist())
    missing = sorted(
        {file_id for file_id in pairs["left_id"].tolist() + pairs["right_id"].tolist() if file_id not in file_ids}
    )
    if missing:
        raise ValueError(f"pairs.csv references unknown file ids: {', '.join(missing)}")

    for file_path in files["file_path"].tolist():
        target = _resolve_dataset_file(dataset.root, file_path)
        if not target.exists():
            raise ValueError(f"files.csv references missing file: {file_path}")
        if not target.is_file():
            raise ValueError(f"files.csv references path that is not a file: {file_path}")

    return PairDataset(root=dataset.root, files=files, pairs=pairs, metadata=metadata)


def load_retrieval_dataset(dataset_root):
    root = _coerce_path(dataset_root)
    metadata = _read_json(root / "metadata.json")
    files = _load_files_manifest(root)

    queries_path = root / "queries.csv"
    corpus_path = root / "corpus.csv"
    qrels_path = root / "qrels.csv"
    for label, path in (
        ("queries manifest", queries_path),
        ("corpus manifest", corpus_path),
        ("qrels manifest", qrels_path),
    ):
        if not path.exists():
            raise ValueError(f"Missing {label}: {path}")

    dataset = RetrievalDataset(
        root=root,
        files=files,
        queries=_read_csv_lossless(queries_path),
        corpus=_read_csv_lossless(corpus_path),
        qrels=_read_csv_lossless(qrels_path),
        metadata=metadata,
    )
    return validate_retrieval_dataset(dataset)


def write_retrieval_dataset(dataset_root, files, queries, corpus, qrels, metadata=None):
    payload = _normalize_metadata(metadata, dataset_kind="retrieval")
    root = _coerce_path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    files_manifest = _write_files_manifest(
        root, files, manifests=("queries.csv", "corpus.csv", "qrels.csv")
    )

    queries_frame = _coerce_frame(queries, required_columns=("query_id", "file_id"), frame_name="queries")
    corpus_frame = _coerce_frame(corpus, required_columns=("document_id", "file_id"), frame_name="corpus")
    qrels_frame = _coerce_frame(
        qrels,
        required_columns=("query_id", "document_id", "relevance"),
        frame_name="qrels",
    )

    queries_frame["query_id"] = queries_frame["query_id"].map(lambda value: _normalize_id(value, "query_id"))
    queries_frame["file_id"] = queries_frame["file_id"].map(lambda value: _normalize_id(value, "file_id"))
    corpus_frame["document_id"] = corpus_frame["document_id"].map(
        lambda value: _normalize_id(value, "document_id")
    )
    corpus_frame["file_id"] = corpus_frame["file_id"].map(lambda value: _normalize_id(value, "file_id"))
    qrels_frame["query_id"] = qrels_frame["query_id"].map(lambda value: _normalize_id(value, "query_id"))
    qrels_frame["document_id"] = qrels_frame["document_id"].map(
        lambda value: _normalize_id(value, "document_id")
    )
    qrels_frame["relevance"] = qrels_frame["relevance"].map(_normalize_nonnegative_relevance)

    queries_frame.to_csv(root / "queries.csv", index=False)
    corpus_frame.to_csv(root / "corpus.csv", index=False)
    qrels_frame.to_csv(root / "qrels.csv", index=False)

    _write_json(root / "metadata.json", payload)
    return validate_retrieval_dataset(
        RetrievalDataset(
            root=root,
            files=files_manifest,
            queries=queries_frame,
            corpus=corpus_frame,
            qrels=qrels_frame,
            metadata=payload,
        )
    )


def validate_retrieval_dataset(dataset):
    if isinstance(dataset, (str, os.PathLike)):
        dataset = load_retrieval_dataset(dataset)
    if not isinstance(dataset, RetrievalDataset):
        raise ValueError("validate_retrieval_dataset expects a RetrievalDataset or dataset path.")

    metadata = _normalize_metadata(dataset.metadata, dataset_kind="retrieval")
    if metadata["dataset_kind"] != "retrieval":
        raise ValueError("Retrieval datasets must use dataset_kind='retrieval'.")

    files = _coerce_frame(dataset.files, required_columns=("file_id", "file_path"), frame_name="files")
    queries = _coerce_frame(dataset.queries, required_columns=("query_id", "file_id"), frame_name="queries")
    corpus = _coerce_frame(dataset.corpus, required_columns=("document_id", "file_id"), frame_name="corpus")
    qrels = _coerce_frame(
        dataset.qrels,
        required_columns=("query_id", "document_id", "relevance"),
        frame_name="qrels",
    )

    files["file_id"] = files["file_id"].map(lambda value: _normalize_id(value, "file_id"))
    files["file_path"] = files["file_path"].map(_normalize_relative_file_path)
    queries["query_id"] = queries["query_id"].map(lambda value: _normalize_id(value, "query_id"))
    queries["file_id"] = queries["file_id"].map(lambda value: _normalize_id(value, "file_id"))
    corpus["document_id"] = corpus["document_id"].map(lambda value: _normalize_id(value, "document_id"))
    corpus["file_id"] = corpus["file_id"].map(lambda value: _normalize_id(value, "file_id"))
    qrels["query_id"] = qrels["query_id"].map(lambda value: _normalize_id(value, "query_id"))
    qrels["document_id"] = qrels["document_id"].map(lambda value: _normalize_id(value, "document_id"))
    qrels["relevance"] = qrels["relevance"].map(_normalize_nonnegative_relevance)

    duplicate_file_ids = files["file_id"][files["file_id"].duplicated()].tolist()
    if duplicate_file_ids:
        raise ValueError(
            f"files.csv contains duplicate file_id values: {', '.join(sorted(set(duplicate_file_ids)))}"
        )

    duplicate_query_ids = queries["query_id"][queries["query_id"].duplicated()].tolist()
    if duplicate_query_ids:
        raise ValueError(
            f"queries.csv contains duplicate query_id values: {', '.join(sorted(set(duplicate_query_ids)))}"
        )

    duplicate_document_ids = corpus["document_id"][corpus["document_id"].duplicated()].tolist()
    if duplicate_document_ids:
        raise ValueError(
            "corpus.csv contains duplicate document_id values: "
            f"{', '.join(sorted(set(duplicate_document_ids)))}"
        )

    duplicate_qrels = qrels[qrels.duplicated(subset=["query_id", "document_id"])]
    if not duplicate_qrels.empty:
        pairs = sorted(
            f"{row['query_id']}->{row['document_id']}"
            for row in duplicate_qrels.to_dict(orient="records")
        )
        raise ValueError(f"qrels.csv contains duplicate query/document judgments: {', '.join(pairs)}")

    file_ids = set(files["file_id"].tolist())
    missing_query_files = sorted(file_id for file_id in queries["file_id"].tolist() if file_id not in file_ids)
    if missing_query_files:
        raise ValueError(f"queries.csv references unknown file ids: {', '.join(missing_query_files)}")

    missing_corpus_files = sorted(file_id for file_id in corpus["file_id"].tolist() if file_id not in file_ids)
    if missing_corpus_files:
        raise ValueError(f"corpus.csv references unknown file ids: {', '.join(missing_corpus_files)}")

    query_ids = set(queries["query_id"].tolist())
    document_ids = set(corpus["document_id"].tolist())
    missing_queries = sorted(query_id for query_id in qrels["query_id"].tolist() if query_id not in query_ids)
    if missing_queries:
        raise ValueError(f"qrels.csv references unknown query ids: {', '.join(missing_queries)}")

    missing_documents = sorted(
        document_id for document_id in qrels["document_id"].tolist() if document_id not in document_ids
    )
    if missing_documents:
        raise ValueError(f"qrels.csv references unknown document ids: {', '.join(missing_documents)}")

    for file_path in files["file_path"].tolist():
        target = _resolve_dataset_file(dataset.root, file_path)
        if not target.exists():
            raise ValueError(f"files.csv references missing file: {file_path}")
        if not target.is_file():
            raise ValueError(f"files.csv references path that is not a file: {file_path}")

    return RetrievalDataset(
        root=dataset.root,
        files=files,
        queries=queries,
        corpus=corpus,
        qrels=qrels,
        metadata=metadata,
    )


def load_code_texts(dataset):
    if isinstance(dataset, (str, os.PathLike)):
        root = _coerce_path(dataset)
        metadata = _read_json(root / "metadata.json")
        dataset_kind = str(metadata.get("dataset_kind") or "").strip().lower()
        if dataset_kind == "retrieval":
            dataset = load_retrieval_dataset(root)
        else:
            dataset = load_pair_dataset(root)
    if not isinstance(dataset, (PairDataset, RetrievalDataset)):
        raise ValueError("load_code_texts expects a PairDataset, RetrievalDataset, or dataset path.")

    texts = {}
    for row in dataset.files.to_dict(orient="records"):
        file_id = _normalize_id(row["file_id"], "file_id")
        file_path = _normalize_relative_file_path(row["file_path"])
        target = _resolve_dataset_file(dataset.root, file_path)
        if not target.is_file():
            raise ValueError(f"files.csv references path that is not a file: {file_path}")
        texts[file_id] = target.read_text(encoding="utf-8", errors="ignore")
    return texts


def _normalize_name(value):
    name = str(value or "").strip().lower()
    if not name:
        raise ValueError("Dataset registry names must be non-empty.")
    if any(separator in name for separator in ("/", "\\")):
        raise ValueError(f"Dataset registry names must not contain path separators. Got: {value}")
    return name


def _normalize_choice(value, choices, label):
    key = str(value or "").strip().lower()
    if key not in choices:
        supported = ", ".join(choices)
        raise ValueError(f"{label} must be one of: {supported}. Got: {value}")
    return key


def _normalize_metadata(metadata, dataset_kind):
    payload = dict(metadata or {})
    payload["task_type"] = normalize_dataset_task_type(payload.get("task_type"))
    payload["dataset_kind"] = _normalize_choice(
        payload.get("dataset_kind") or dataset_kind,
        DATASET_KINDS,
        "dataset_kind",
    )
    return payload


def _coerce_path(path):
    return Path(path).expanduser().resolve()


def _read_json(path):
    target = Path(path)
    if not target.exists():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


def _write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _coerce_frame(records, required_columns, frame_name):
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {', '.join(missing)}")
    return frame.copy()


def _normalize_id(value, label):
    try:
        is_missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        is_missing = False
    if value is None or is_missing:
        raise ValueError(f"{label} must be non-empty.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} must be non-empty.")
    if "/" in text or "\\" in text:
        raise ValueError(f"{label} must not contain path separators. Got: {value}")
    return text


def _normalize_relative_file_path(value):
    text = str(value or "").strip()
    if not text:
        raise ValueError("file_path must be non-empty.")
    if is_unsafe_relative_path(text):
        raise ValueError(f"file_path must be relative to the dataset root. Got: {value}")
    normalized = relative_path_to_posix(text)
    if not normalized:
        raise ValueError("file_path must be non-empty.")
    return normalized


def _resolve_dataset_file(root, file_path):
    try:
        return resolve_relative_path_within_root(root, file_path)
    except ValueError as exc:
        raise ValueError(
            f"file_path must resolve within the dataset root. Got: {file_path}"
        ) from exc


def _normalize_binary_label(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {
            "1",
            "1.0",
            "true",
            "yes",
            "y",
            "p",
            "positive",
            "cheating",
            "clone",
            "plagiarized",
            "plagiarised",
            "plagiarism",
            "match",
            "same",
        }:
            return 1
        if key in {
            "0",
            "0.0",
            "false",
            "no",
            "n",
            "np",
            "negative",
            "original",
            "not cheating",
            "not_cheating",
            "non-cheating",
            "non cheating",
            "non-clone",
            "nonplagiarized",
            "nonplagiarised",
            "non_plagiarized",
            "non_plagiarised",
            "not plagiarized",
            "not plagiarised",
            "not_plagiarized",
            "not_plagiarised",
            "non_plagiarism",
            "non-plagiarism",
            "nonmatch",
            "non-match",
            "different",
        }:
            return 0
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Binary labels must be 0 or 1. Got: {value}") from exc
    if not math.isfinite(numeric) or numeric not in (0.0, 1.0):
        raise ValueError(f"Binary labels must be 0 or 1. Got: {value}")
    return int(numeric)


def _normalize_nonnegative_relevance(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Relevance values must be finite and non-negative. Got: {value}") from exc
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"Relevance values must be finite and non-negative. Got: {value}")
    return numeric


def _output_suffix(row):
    for column in ("suffix", "extension"):
        value = row.get(column)
        if pd.notna(value) and str(value).strip():
            suffix = str(value).strip()
            if any(character in suffix for character in ("/", "\\", "\0")):
                raise ValueError("File suffix must not contain path separators or null bytes.")
            return suffix if suffix.startswith(".") else f".{suffix}"
    source_path = row.get("source_path")
    if pd.notna(source_path) and str(source_path).strip():
        return Path(str(source_path)).suffix or ".txt"
    return ".txt"


def _checked_dataset_output_path(dataset_root, relative_path):
    path = Path(dataset_root) / relative_path
    if path.is_symlink():
        raise ValueError(f"Dataset output must not be a symlink: {relative_path}")
    target = _resolve_dataset_file(dataset_root, str(relative_path))
    if target.exists() and not target.is_file():
        raise ValueError(f"Dataset output must be a file: {relative_path}")
    return target


def _write_files_manifest(dataset_root, files, *, manifests=()):
    files_frame = _coerce_frame(files, required_columns=("file_id",), frame_name="files")
    if "text" not in files_frame.columns and "source_path" not in files_frame.columns:
        raise ValueError("files must include either a text column or a source_path column.")

    files_dir = dataset_root / "files"
    if files_dir.is_symlink():
        raise ValueError("Dataset files directory must not be a symlink.")
    for name in ("files.csv", "metadata.json", *manifests):
        _checked_dataset_output_path(dataset_root, name)
    rows = []
    writes = []
    seen_ids = set()
    seen_paths = set()
    for row in files_frame.to_dict(orient="records"):
        file_id = _normalize_id(row.get("file_id"), "file_id")
        if file_id in seen_ids:
            raise ValueError(f"Duplicate file_id in files manifest: {file_id}")
        seen_ids.add(file_id)

        relative_path = Path("files") / f"{file_id}{_output_suffix(row)}"
        output_path = _checked_dataset_output_path(dataset_root, relative_path)
        if output_path in seen_paths:
            raise ValueError(f"File entries must have unique output paths: {relative_path}")
        seen_paths.add(output_path)
        text = row.get("text")
        source_path = row.get("source_path")
        if pd.notna(text):
            writes.append((output_path, str(text), None))
        elif pd.notna(source_path):
            writes.append((output_path, None, os.fspath(source_path)))
        else:
            raise ValueError(f"File entry for {file_id} must include text or source_path.")

        manifest = {
            key: value
            for key, value in row.items()
            if key not in {"text", "source_path", "suffix", "extension"}
        }
        manifest["file_id"] = file_id
        manifest["file_path"] = relative_path.as_posix()
        rows.append(manifest)

    # Check every generated destination before replacing any existing content.
    files_dir.mkdir(parents=True, exist_ok=True)
    for output_path, text, source_path in writes:
        if text is not None:
            output_path.write_text(text, encoding="utf-8")
        else:
            shutil.copyfile(source_path, output_path)
    manifest_frame = pd.DataFrame(rows).sort_values(by="file_id", ignore_index=True)
    manifest_frame.to_csv(dataset_root / "files.csv", index=False)
    return manifest_frame


def _load_files_manifest(dataset_root):
    files_path = Path(dataset_root) / "files.csv"
    if not files_path.exists():
        raise ValueError(f"Missing files manifest: {files_path}")
    return _read_csv_lossless(files_path)


def _read_csv_lossless(path, **kwargs):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        **kwargs,
    )


def _normalize_task_family(value):
    key = str(value or "").strip().lower()
    if key == "pair_classification":
        key = "pair"
    if key not in DATASET_TASK_FAMILIES:
        supported = ", ".join(DATASET_TASK_FAMILIES)
        raise ValueError(f"task_family must be one of: {supported}. Got: {value}")
    return key


def _normalize_task_families(values):
    if isinstance(values, str):
        raw_values = (values,)
    else:
        raw_values = tuple(values or ())
    families = tuple(dict.fromkeys(_normalize_task_family(value) for value in raw_values))
    if not families:
        raise ValueError("Dataset presets must support at least one task family.")
    return families


def _invoke_with_supported_kwargs(func, **kwargs):
    parameters = signature(func).parameters
    if any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters.values()):
        return func(**kwargs)
    accepted = {key: value for key, value in kwargs.items() if key in parameters}
    return func(**accepted)


def _default_dataset_destination(source, identifier, revision="main", split=None):
    fingerprint = {
        "identifier": str(identifier),
        "revision": str(revision or "main"),
        "source": str(source),
        "split": None if split is None else str(split),
    }
    digest = sha1(json.dumps(fingerprint, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    safe_identifier = _safe_name_component(identifier)[:48]
    safe_revision = _safe_name_component(revision or "main")[:24]
    return (
        Path(tempfile.gettempdir())
        / "matheel_datasets"
        / f"{source}_{safe_identifier}_{safe_revision}_{digest}"
    )


def _resolve_staged_remote_source(source, resolver, resolver_kwargs):
    destination = _coerce_path(resolver_kwargs["destination"])
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Remote dataset destination must be a directory: {destination}")
    provenance = {
        "identifier": str(resolver_kwargs["identifier"]),
        "revision": str(resolver_kwargs.get("revision") or "main"),
        "source": source,
        "split": None if resolver_kwargs.get("split") is None else str(resolver_kwargs["split"]),
    }
    cached = _cached_remote_source_path(destination, provenance)
    if cached is not None:
        return cached

    if destination.exists() and any(destination.iterdir()):
        raise ValueError(
            f"Remote dataset destination is not a complete cache for the requested source: {destination}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{_safe_name_component(destination.name)}.staging-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        staged_kwargs = dict(resolver_kwargs)
        staged_kwargs["destination"] = staging
        resolved = _coerce_path(_invoke_with_supported_kwargs(resolver, **staged_kwargs))
        try:
            resolved_relative = resolved.relative_to(staging)
        except ValueError as exc:
            raise ValueError(
                "Remote source resolver returned a path outside its staging directory."
            ) from exc
        if not _remote_dataset_path_has_content(resolved):
            raise ValueError("Remote source resolver did not produce a non-empty dataset directory.")
        marker = {
            **provenance,
            "complete": True,
            "resolved_path": resolved_relative.as_posix() or ".",
        }
        (staging / _REMOTE_PROVENANCE_FILENAME).write_text(
            json.dumps(marker, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        if destination.exists():
            destination.rmdir()
        os.replace(staging, destination)
        return destination / resolved_relative
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _cached_remote_source_path(destination, provenance):
    if not destination.is_dir() or not any(destination.iterdir()):
        return None
    marker_path = destination / _REMOTE_PROVENANCE_FILENAME
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    if not marker.get("complete") or any(
        marker.get(key) != value for key, value in provenance.items()
    ):
        return None
    relative = marker.get("resolved_path") or "."
    try:
        resolved = resolve_relative_path_within_root(destination, relative)
    except ValueError:
        return None
    return resolved if _remote_dataset_path_has_content(resolved) else None


def _remote_dataset_path_has_content(path):
    return path.is_dir() and any(
        child.name != _REMOTE_PROVENANCE_FILENAME for child in path.iterdir()
    )


def _safe_name_component(value):
    text = str(value or "").strip().lower()
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in text)
    safe = "_".join(part for part in safe.split("_") if part)
    return safe or "dataset"


def _resolve_local_dataset_source(identifier, destination=None, revision="main", token=None, split=None):
    _ = (destination, revision, token, split)
    root = _coerce_path(identifier)
    if not root.exists():
        raise ValueError(f"Local dataset source does not exist: {identifier}")
    return root


def _adapt_dataset(source_root, dataset_kind, adapter, destination, dataset_name, adapter_options):
    root = _coerce_path(source_root)
    options = dict(adapter_options or {})
    task_type = options.get("task_type")
    if adapter is None:
        return root
    if dataset_kind == "pair_classification" and _is_pair_dataset_root(root):
        return _copy_normalized_dataset(root, dataset_kind, destination, dataset_name, task_type)
    if dataset_kind == "retrieval" and _is_retrieval_dataset_root(root):
        return _copy_normalized_dataset(root, dataset_kind, destination, dataset_name, task_type)

    adapter_name = _normalize_name(adapter)
    try:
        adapter_fn = _DATASET_ADAPTERS[adapter_name]
    except KeyError as exc:
        supported = ", ".join(available_dataset_adapters())
        raise KeyError(f"Unknown dataset adapter: {adapter_name}. Available adapters: {supported}") from exc

    target = _coerce_path(destination) if destination is not None else _temporary_dataset_root(adapter_name)
    target.mkdir(parents=True, exist_ok=True)
    adapted = _invoke_with_supported_kwargs(
        adapter_fn,
        source_root=root,
        destination=target,
        dataset_name=dataset_name,
        **options,
    )
    adapted_root = _coerce_path(adapted)
    if task_type is not None:
        _check_task_type_conflict(_read_json(adapted_root / "metadata.json"), task_type)
    return adapted_root


def _copy_normalized_dataset(source_root, dataset_kind, destination=None, dataset_name=None, task_type=None):
    root = _coerce_path(source_root)
    raw_metadata = _read_json(root / "metadata.json")
    if task_type is not None:
        _check_task_type_conflict(raw_metadata, task_type)
    needs_domain_assignment = (
        task_type is not None
        and "task_type" not in raw_metadata
        and normalize_dataset_task_type(task_type) != "plagiarism"
    )
    if destination is None:
        if not needs_domain_assignment:
            return root
        destination = _temporary_dataset_root("normalized_domain")

    target = _coerce_path(destination)
    if target == root:
        if needs_domain_assignment:
            raise ValueError("Assigning a task_type to legacy data requires a different destination.")
        return root

    if dataset_kind == "pair_classification":
        dataset = load_pair_dataset(root)
        texts = load_code_texts(dataset)
        files = _files_with_embedded_text(dataset, texts)
        metadata = _metadata_with_name(dataset.metadata, dataset_name)
        if task_type is not None:
            metadata["task_type"] = normalize_dataset_task_type(task_type)
        return write_pair_dataset(target, files=files, pairs=dataset.pairs, metadata=metadata).root

    dataset = load_retrieval_dataset(root)
    texts = load_code_texts(dataset)
    files = _files_with_embedded_text(dataset, texts)
    metadata = _metadata_with_name(dataset.metadata, dataset_name)
    if task_type is not None:
        metadata["task_type"] = normalize_dataset_task_type(task_type)
    return write_retrieval_dataset(
        target,
        files=files,
        queries=dataset.queries,
        corpus=dataset.corpus,
        qrels=dataset.qrels,
        metadata=metadata,
    ).root


def _files_with_embedded_text(dataset, texts):
    files = dataset.files.copy()
    files["text"] = files["file_id"].map(lambda file_id: texts[str(file_id)])
    files["suffix"] = files["file_path"].map(lambda value: Path(str(value)).suffix or ".txt")
    return files


def _metadata_with_name(metadata, dataset_name):
    payload = dict(metadata or {})
    if dataset_name is not None:
        payload["name"] = dataset_name
    return payload


def _temporary_dataset_root(label):
    safe_label = _safe_name_component(label)
    return Path(tempfile.mkdtemp(prefix=f"matheel_{safe_label}_"))


def _is_pair_dataset_root(path):
    root = _coerce_path(path)
    return (root / "files.csv").exists() and (root / "pairs.csv").exists()


def _is_retrieval_dataset_root(path):
    root = _coerce_path(path)
    return all((root / name).exists() for name in ("files.csv", "queries.csv", "corpus.csv", "qrels.csv"))


def _read_dataset_manifest_payload(path):
    target = _coerce_path(path)
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("YAML dataset manifests require PyYAML.") from exc
        return yaml.safe_load(text)
    return json.loads(text)


def _dataset_manifest_specs(payload):
    if "datasets" in payload:
        raw_specs = payload["datasets"]
    elif "dataset" in payload:
        raw_specs = [payload["dataset"]]
    else:
        spec_keys = {
            "adapter",
            "adapted_destination",
            "destination",
            "identifier",
            "name",
            "path_in_archive",
            "preset",
            "retrieval_adapter",
            "revision",
            "source",
            "split",
            "task_families",
            "task_type",
            "languages",
            "granularity",
            "ground_truth",
            "license",
            "source_url",
            "url",
            "citation",
            "notes",
        }
        spec = {key: value for key, value in payload.items() if key in spec_keys}
        if not spec:
            raise ValueError("Dataset manifest must include dataset or datasets.")
        raw_specs = [spec]

    if isinstance(raw_specs, dict):
        raw_specs = [raw_specs]
    if isinstance(raw_specs, (str, os.PathLike)):
        raw_specs = [raw_specs]
    raw_specs = list(raw_specs or ())
    if not raw_specs:
        raise ValueError("Dataset manifest must include at least one dataset spec.")
    return raw_specs


def _normalize_dataset_manifest_spec(spec, manifest_dir):
    _reject_dataset_manifest_credentials(spec)
    if isinstance(spec, (str, os.PathLike)):
        text = os.fspath(spec)
        preset_key = text.strip().lower()
        if preset_key in _DATASET_PRESETS:
            _ensure_manifest_spec_is_reproducible(_coerce_dataset_spec(text))
            return text
        return _resolve_dataset_manifest_path(text, manifest_dir)
    if not isinstance(spec, dict):
        raise ValueError("Dataset manifest dataset specs must be objects, paths, or preset names.")

    payload = dict(spec)
    source = str(payload.get("source") or "local").strip().lower()
    if source == "local" and "identifier" in payload:
        payload["identifier"] = _resolve_dataset_manifest_path(payload["identifier"], manifest_dir)
    for path_key in ("destination", "adapted_destination"):
        if payload.get(path_key) is not None:
            payload[path_key] = _resolve_dataset_manifest_path(payload[path_key], manifest_dir)

    coerced = _coerce_dataset_spec(payload)
    _ensure_manifest_spec_is_reproducible(coerced)
    return payload


def _ensure_manifest_spec_is_reproducible(coerced):
    if (coerced.get("adapter") or coerced.get("retrieval_adapter")) and coerced.get("adapted_destination") is None:
        raise ValueError("Dataset manifest specs that use adapters must include adapted_destination.")
    if coerced.get("source") != "local" and coerced.get("destination") is None:
        raise ValueError("Dataset manifest specs for remote sources must include destination.")


def _resolve_dataset_manifest_path(value, manifest_dir):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (manifest_dir / path).resolve()


def _reject_dataset_manifest_credentials(value, path=()):
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized_key = str(key).strip().lower()
            if normalized_key in DATASET_MANIFEST_CREDENTIAL_FIELDS:
                dotted_path = ".".join((*path, str(key)))
                raise ValueError(f"Dataset manifests must not include credential fields: {dotted_path}")
            _reject_dataset_manifest_credentials(nested, (*path, str(key)))
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _reject_dataset_manifest_credentials(nested, (*path, str(index)))


def _ensure_manifest_supports_task(manifest, task_family):
    requested = _normalize_task_family(task_family)
    manifest_task = manifest.get("task")
    if manifest_task is not None and manifest_task != requested:
        raise ValueError(f"Dataset manifest task {manifest_task!r} does not support {requested} loading.")


def _coerce_dataset_specs(dataset_specs):
    if isinstance(dataset_specs, (str, os.PathLike, dict)):
        raw_specs = [dataset_specs]
    else:
        raw_specs = list(dataset_specs)
    if not raw_specs:
        raise ValueError("At least one dataset spec is required.")
    return [_coerce_dataset_spec(spec) for spec in raw_specs]


def _coerce_dataset_spec(spec):
    if isinstance(spec, (str, os.PathLike)):
        text = os.fspath(spec)
        preset_key = text.strip().lower()
        if preset_key in _DATASET_PRESETS:
            return _preset_to_spec(preset_key, {})
        return _explicit_dataset_spec({"source": "local", "identifier": spec})

    if isinstance(spec, dict):
        payload = dict(spec)
        preset_name = payload.pop("preset", None)
        if preset_name is None and "identifier" not in payload:
            maybe_name = str(payload.get("name") or "").strip().lower()
            if maybe_name in _DATASET_PRESETS:
                preset_name = maybe_name
        if preset_name is not None:
            return _preset_to_spec(preset_name, payload)
        return _explicit_dataset_spec(payload)

    raise ValueError("Dataset specs must be path-like values, preset names, or dicts.")


def _preset_to_spec(name, overrides):
    preset = get_dataset_preset(name)
    if "task_type" in overrides and preset.get("task_type") is not None:
        _check_task_type_conflict(preset, overrides["task_type"])
    payload = dict(preset)
    payload.update(overrides)
    payload["task_families"] = preset["task_families"]
    return _explicit_dataset_spec(payload)


def _explicit_dataset_spec(payload):
    if "identifier" not in payload:
        raise ValueError("Dataset specs must include an identifier.")

    name = str(payload.get("name") or Path(str(payload["identifier"])).name or "dataset").strip()
    task_families = payload.get("task_families") or DATASET_TASK_FAMILIES
    spec = {
        "source": str(payload.get("source") or "local").strip().lower(),
        "identifier": payload["identifier"],
        "name": _safe_name_component(name),
        "revision": str(payload.get("revision") or "main"),
        "destination": payload.get("destination"),
        "token": payload.get("token"),
        "split": payload.get("split"),
        "path_in_archive": payload.get("path_in_archive"),
        "adapter": payload.get("adapter"),
        "retrieval_adapter": payload.get("retrieval_adapter"),
        "adapter_options": dict(payload.get("adapter_options") or {}),
        "adapted_destination": payload.get("adapted_destination"),
        "task_families": _normalize_task_families(task_families),
    }
    for key in ("task_type", "languages", "granularity", "ground_truth", "license", "source_url", "url", "citation", "notes"):
        if key in payload:
            spec[key] = payload[key]
    if "task_type" in spec:
        spec["task_type"] = normalize_dataset_task_type(spec["task_type"], default=None)
    return spec


def _ensure_spec_supports_task(spec, task_family):
    requested = _normalize_task_family(task_family)
    if requested not in spec["task_families"]:
        name = spec.get("name") or "dataset"
        raise ValueError(f"Dataset spec {name!r} does not support {requested} loading.")


def _resolve_dataset_spec_root(spec):
    root = resolve_dataset_source(
        spec.get("source") or "local",
        spec["identifier"],
        destination=spec.get("destination"),
        revision=spec.get("revision") or "main",
        token=spec.get("token"),
        split=spec.get("split"),
    )
    nested = spec.get("path_in_archive")
    if nested:
        root = root / _normalize_relative_file_path(nested)
    return _coerce_path(root)


def _adapter_options_with_split(spec):
    options = _adapter_options_with_task_type(spec.get("adapter_options"), spec.get("task_type"))
    if spec.get("split") is not None and "split" not in options:
        options["split"] = spec["split"]
    return options


def _adapter_options_with_task_type(adapter_options, task_type):
    options = dict(adapter_options or {})
    if "task_type" in options:
        options["task_type"] = normalize_dataset_task_type(options["task_type"], default=None)
    if task_type is not None:
        requested = normalize_dataset_task_type(task_type)
        _check_task_type_conflict(options, requested)
        options["task_type"] = requested
    return options


def _check_task_type_conflict(metadata, requested):
    expected = normalize_dataset_task_type(requested, default=None)
    if "task_type" in metadata and normalize_dataset_task_type(metadata["task_type"]) != expected:
        raise ValueError(
            f"Dataset task_type conflict: metadata declares {metadata['task_type']!r}, requested {expected!r}."
        )


def _dataset_with_spec_metadata(dataset, spec):
    metadata = dict(dataset.metadata)
    if spec.get("task_type") is not None:
        # Read the persisted value before normalization supplies the legacy default.
        _check_task_type_conflict(_read_json(dataset.root / "metadata.json"), spec["task_type"])
        metadata["task_type"] = spec["task_type"]
    for key in ("languages", "granularity", "ground_truth", "license", "source_url", "url", "citation", "notes"):
        if key in spec:
            metadata.setdefault(key, spec[key])
    return replace(dataset, metadata=metadata)


def _merged_dataset_domain_metadata(datasets, names):
    domains = {dataset_task_type(dataset) for dataset in datasets}
    if len(domains) != 1:
        raise ValueError("Cannot merge datasets with different task_type domains: " + ", ".join(sorted(domains)))
    metadata = {
        "task_type": domains.pop(),
        "source_metadata": {name: dict(dataset.metadata) for name, dataset in zip(names, datasets)},
    }
    for key in ("languages", "granularity", "ground_truth"):
        values = [dataset.metadata.get(key) for dataset in datasets]
        if values[0] is not None and all(value == values[0] for value in values):
            metadata[key] = values[0]
    return metadata


def _prefixed_id(prefix, value):
    raw = _normalize_id(value, "file_id")
    return _normalize_id(f"{_safe_name_component(prefix)}__{raw}", "file_id")


def merge_pair_datasets(datasets, dataset_names=None):
    resolved_datasets = [validate_pair_dataset(dataset) for dataset in list(datasets)]
    if not resolved_datasets:
        raise ValueError("merge_pair_datasets requires at least one dataset.")

    names = list(dataset_names or [f"dataset_{index + 1}" for index in range(len(resolved_datasets))])
    if len(names) != len(resolved_datasets):
        raise ValueError("dataset_names must have the same length as datasets.")
    domain_metadata = _merged_dataset_domain_metadata(resolved_datasets, names)

    files = []
    pairs = []
    for dataset_name, dataset in zip(names, resolved_datasets):
        texts = load_code_texts(dataset)
        for file_row in dataset.files.to_dict(orient="records"):
            old_id = str(file_row["file_id"])
            files.append(
                {
                    **file_row,
                    "file_id": _prefixed_id(dataset_name, old_id),
                    "text": texts[old_id],
                    "suffix": Path(str(file_row["file_path"])).suffix or ".txt",
                    "dataset_name": dataset_name,
                    "original_file_id": old_id,
                }
            )
        for pair_row in dataset.pairs.to_dict(orient="records"):
            merged = dict(pair_row)
            merged["left_id"] = _prefixed_id(dataset_name, pair_row["left_id"])
            merged["right_id"] = _prefixed_id(dataset_name, pair_row["right_id"])
            merged["dataset_name"] = dataset_name
            pairs.append(merged)

    return write_pair_dataset(
        _temporary_dataset_root("merged_pair"),
        files=pd.DataFrame(files),
        pairs=pd.DataFrame(pairs),
        metadata={
            "name": "merged_pair_dataset",
            **domain_metadata,
            "dataset_kind": "pair_classification",
            "sources": names,
        },
    )


def merge_retrieval_datasets(datasets, dataset_names=None):
    resolved_datasets = [validate_retrieval_dataset(dataset) for dataset in list(datasets)]
    if not resolved_datasets:
        raise ValueError("merge_retrieval_datasets requires at least one dataset.")

    names = list(dataset_names or [f"dataset_{index + 1}" for index in range(len(resolved_datasets))])
    if len(names) != len(resolved_datasets):
        raise ValueError("dataset_names must have the same length as datasets.")
    domain_metadata = _merged_dataset_domain_metadata(resolved_datasets, names)

    files = []
    queries = []
    corpus = []
    qrels = []
    for dataset_name, dataset in zip(names, resolved_datasets):
        texts = load_code_texts(dataset)
        for file_row in dataset.files.to_dict(orient="records"):
            old_id = str(file_row["file_id"])
            files.append(
                {
                    **file_row,
                    "file_id": _prefixed_id(dataset_name, old_id),
                    "text": texts[old_id],
                    "suffix": Path(str(file_row["file_path"])).suffix or ".txt",
                    "dataset_name": dataset_name,
                    "original_file_id": old_id,
                }
            )
        for query_row in dataset.queries.to_dict(orient="records"):
            merged = dict(query_row)
            merged["query_id"] = _prefixed_id(dataset_name, query_row["query_id"])
            merged["file_id"] = _prefixed_id(dataset_name, query_row["file_id"])
            merged["dataset_name"] = dataset_name
            queries.append(merged)
        for corpus_row in dataset.corpus.to_dict(orient="records"):
            merged = dict(corpus_row)
            merged["document_id"] = _prefixed_id(dataset_name, corpus_row["document_id"])
            merged["file_id"] = _prefixed_id(dataset_name, corpus_row["file_id"])
            merged["dataset_name"] = dataset_name
            corpus.append(merged)
        for qrel_row in dataset.qrels.to_dict(orient="records"):
            merged = dict(qrel_row)
            merged["query_id"] = _prefixed_id(dataset_name, qrel_row["query_id"])
            merged["document_id"] = _prefixed_id(dataset_name, qrel_row["document_id"])
            merged["dataset_name"] = dataset_name
            qrels.append(merged)

    return write_retrieval_dataset(
        _temporary_dataset_root("merged_retrieval"),
        files=pd.DataFrame(files),
        queries=pd.DataFrame(queries),
        corpus=pd.DataFrame(corpus),
        qrels=pd.DataFrame(qrels),
        metadata={
            "name": "merged_retrieval_dataset",
            **domain_metadata,
            "dataset_kind": "retrieval",
            "sources": names,
        },
    )


def _find_tabular_files(root):
    base = _coerce_path(root)
    suffixes = {".csv", ".tsv", ".tab", ".json", ".jsonl"}
    return sorted(path for path in base.rglob("*") if path.is_file() and path.suffix.lower() in suffixes)


def _read_tabular_file(path):
    target = _coerce_path(path)
    suffix = target.suffix.lower()
    if suffix == ".tsv" or suffix == ".tab":
        return _read_csv_lossless(target, sep="\t")
    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in target.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return pd.DataFrame(rows)
    if suffix == ".json":
        return pd.DataFrame(json.loads(target.read_text(encoding="utf-8")))
    return _read_csv_lossless(target)


def _pick_column(columns, aliases):
    lowered = {str(column).strip().lower(): column for column in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _column_from_options(frame, options, option_name, aliases, label, required=False):
    configured = options.get(option_name)
    if configured:
        if configured not in frame.columns:
            raise ValueError(f"{label} column does not exist: {configured}")
        return configured
    column = _pick_column(frame.columns, aliases)
    if required and column is None:
        raise ValueError(f"Could not infer {label} column.")
    return column


def _prioritized_tabular_files(root, requested_table=None, split=None):
    base = _coerce_path(root)
    if requested_table:
        requested = _resolve_tabular_root_file(base, requested_table, "Tabular adapter table")
        if split is not None and not _tabular_path_matches_split(requested, base, split):
            raise ValueError(f"Requested table does not match split {split!r}: {requested_table}")
        return [requested]

    candidates = _find_tabular_files(base)
    if split is None:
        return candidates

    matching = [path for path in candidates if _tabular_path_matches_split(path, base, split)]
    if not matching:
        raise ValueError(f"Could not find a tabular dataset matching split {split!r}.")
    return matching


def _split_name_variants(split):
    key = str(split or "").strip().lower()
    if not key:
        return set()
    variants = {key, key.replace("-", "_"), key.replace("_", "-")}
    return variants.union({f"{variant}.csv" for variant in variants})


def _tabular_path_matches_split(path, root, split):
    variants = {value.removesuffix(".csv") for value in _split_name_variants(split)}
    relative = path.relative_to(root)
    for part in relative.parts:
        stem = Path(part).stem.lower()
        if stem in variants or variants.intersection(re.split(r"[^a-z0-9]+", stem)):
            return True
    return False


def _select_pair_table(root, options):
    requested_table = options.get("pair_table") or options.get("table")
    strict_errors = bool(requested_table) or _has_explicit_tabular_options(
        options,
        (
            "left_id_column",
            "left_path_column",
            "left_text_column",
            "right_id_column",
            "right_path_column",
            "right_text_column",
            "label_column",
        ),
    )
    for path in _prioritized_tabular_files(
        root,
        requested_table=requested_table,
        split=options.get("split"),
    ):
        frame = _read_tabular_file(path)
        try:
            _infer_pair_columns(frame, options)
        except ValueError:
            if strict_errors:
                raise
            continue
        return path, frame
    raise ValueError("Could not find a tabular pair dataset with left, right, and label columns.")


def _select_retrieval_table(root, options):
    requested_table = options.get("retrieval_table") or options.get("table")
    strict_errors = bool(requested_table) or _has_explicit_tabular_options(
        options,
        (
            "query_id_column",
            "query_path_column",
            "query_text_column",
            "document_id_column",
            "document_path_column",
            "document_text_column",
            "relevance_column",
        ),
    )
    for path in _prioritized_tabular_files(
        root,
        requested_table=requested_table,
        split=options.get("split"),
    ):
        frame = _read_tabular_file(path)
        try:
            _infer_retrieval_columns(frame, options)
        except ValueError:
            if strict_errors:
                raise
            continue
        return path, frame
    raise ValueError("Could not find a tabular retrieval dataset with query, document, and relevance columns.")


def _has_explicit_tabular_options(options, names):
    return any(options.get(name) is not None for name in names)


def _infer_pair_columns(frame, options):
    left_text = _column_from_options(
        frame,
        options,
        "left_text_column",
        (
            "left_text",
            "left_code",
            "code_a",
            "code1",
            "code_1",
            "func1",
            "student1_code",
            "student_1_code",
            "submission1_code",
            "submission_1_text",
            "submission_1_code",
            "source_1_text",
            "source_1_code",
        ),
        "left text",
    )
    right_text = _column_from_options(
        frame,
        options,
        "right_text_column",
        (
            "right_text",
            "right_code",
            "code_b",
            "code2",
            "code_2",
            "func2",
            "student2_code",
            "student_2_code",
            "submission2_code",
            "submission_2_text",
            "submission_2_code",
            "source_2_text",
            "source_2_code",
        ),
        "right text",
    )
    left_path = _column_from_options(
        frame,
        options,
        "left_path_column",
        ("left_path", "file1", "file_1", "path1", "submission_1", "source_1_path"),
        "left path",
    )
    right_path = _column_from_options(
        frame,
        options,
        "right_path_column",
        ("right_path", "file2", "file_2", "path2", "submission_2", "source_2_path"),
        "right path",
    )
    if left_text is None and left_path is None:
        raise ValueError("Pair table needs a left text or left path column.")
    if right_text is None and right_path is None:
        raise ValueError("Pair table needs a right text or right path column.")

    label = _column_from_options(
        frame,
        options,
        "label_column",
        (
            "label",
            "cheating",
            "is_cheating",
            "is_clone",
            "is_plagiarism",
            "plagiarism",
            "plagiarism_label",
            "verdict",
            "target",
        ),
        "label",
        required=True,
    )
    return {
        "left_id": _column_from_options(
            frame,
            options,
            "left_id_column",
            ("left_id", "left_file_id", "id1", "file_id_1", "submission_1_id"),
            "left id",
        ),
        "right_id": _column_from_options(
            frame,
            options,
            "right_id_column",
            ("right_id", "right_file_id", "id2", "file_id_2", "submission_2_id"),
            "right id",
        ),
        "left_text": left_text,
        "right_text": right_text,
        "left_path": left_path,
        "right_path": right_path,
        "label": label,
    }


def _infer_retrieval_columns(frame, options):
    query_text = _column_from_options(
        frame,
        options,
        "query_text_column",
        ("query_text", "query_code", "left_text", "code1", "code_1", "func1"),
        "query text",
    )
    document_text = _column_from_options(
        frame,
        options,
        "document_text_column",
        ("document_text", "doc_text", "document_code", "right_text", "code2", "code_2", "func2"),
        "document text",
    )
    query_path = _column_from_options(
        frame,
        options,
        "query_path_column",
        ("query_path", "query_file", "left_path", "file1", "file_1", "path1"),
        "query path",
    )
    document_path = _column_from_options(
        frame,
        options,
        "document_path_column",
        ("document_path", "doc_path", "document_file", "right_path", "file2", "file_2", "path2"),
        "document path",
    )
    if query_text is None and query_path is None:
        raise ValueError("Retrieval table needs a query text or query path column.")
    if document_text is None and document_path is None:
        raise ValueError("Retrieval table needs a document text or document path column.")

    relevance = _column_from_options(
        frame,
        options,
        "relevance_column",
        ("relevance", "label", "is_relevant", "is_clone", "is_plagiarism", "verdict", "target"),
        "relevance",
        required=True,
    )
    return {
        "query_id": _column_from_options(
            frame,
            options,
            "query_id_column",
            ("query_id", "qid", "left_id", "submission_1_id"),
            "query id",
        ),
        "document_id": _column_from_options(
            frame,
            options,
            "document_id_column",
            ("document_id", "doc_id", "did", "right_id", "submission_2_id"),
            "document id",
        ),
        "query_text": query_text,
        "document_text": document_text,
        "query_path": query_path,
        "document_path": document_path,
        "relevance": relevance,
    }


def _has_value(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _table_value(row, column):
    if column is None:
        return None
    value = row.get(column)
    return value if _has_value(value) else None


def _resolve_tabular_source_path(source_root, value):
    return _resolve_tabular_root_file(source_root, value, "Tabular adapter source file")


def _resolve_tabular_root_file(source_root, value, label):
    root = _coerce_path(source_root)
    raw_value = os.fspath(value)
    raw_path = Path(raw_value).expanduser()
    if raw_path.is_absolute():
        candidate = raw_path
    else:
        if is_unsafe_relative_path(raw_value):
            raise ValueError(f"{label} must stay within dataset root: {value}")
        candidate = root / relative_path_to_posix(raw_value)
    path = candidate.resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} must stay within dataset root: {value}") from exc
    if not path.exists():
        raise ValueError(f"{label} does not exist: {value}")
    if not path.is_file():
        raise ValueError(f"{label} path is not a file: {value}")
    return path


def _coerce_binary_like(value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {
            "1",
            "true",
            "yes",
            "y",
            "cheating",
            "clone",
            "positive",
            "plagiarized",
            "plagiarised",
            "plagiarism",
            "match",
            "same",
        }:
            return 1
        if key in {
            "0",
            "false",
            "no",
            "n",
            "not cheating",
            "not_cheating",
            "non-cheating",
            "non cheating",
            "non-clone",
            "negative",
            "original",
            "nonplagiarized",
            "nonplagiarised",
            "non_plagiarized",
            "non_plagiarised",
            "not plagiarized",
            "not plagiarised",
            "not_plagiarized",
            "not_plagiarised",
            "non_plagiarism",
            "non-plagiarism",
            "nonmatch",
            "non-match",
            "different",
            "np",
        }:
            return 0
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unable to coerce binary label value: {value}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Unable to coerce binary label value: {value}")
    return int(numeric > 0.0)


def _coerce_relevance_like(value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {
            "true",
            "yes",
            "y",
            "relevant",
            "positive",
            "plagiarized",
            "plagiarised",
            "plagiarism",
            "match",
            "same",
        }:
            return 1.0
        if key in {
            "false",
            "no",
            "n",
            "irrelevant",
            "negative",
            "original",
            "non_plagiarized",
            "non_plagiarised",
            "non_plagiarism",
            "non-plagiarism",
            "nonmatch",
            "non-match",
            "different",
            "np",
        }:
            return 0.0
    return _normalize_nonnegative_relevance(value)


def _external_id_or_generated(value, label, prefix):
    if _has_value(value):
        try:
            return _normalize_id(value, label)
        except ValueError:
            return _generated_id(prefix, value)
    return None


def _generated_id(prefix, value):
    digest = sha1(str(value).encode("utf-8")).hexdigest()[:16]
    return _normalize_id(f"{prefix}_{digest}", prefix)


def _add_tabular_file(
    files, file_ids_by_key, source_root, role, id_value, text_value, path_value, suffix
):
    source_path = None
    if _has_value(path_value):
        source_path = _resolve_tabular_source_path(source_root, path_value)
        content = source_path.read_bytes()
    elif _has_value(text_value):
        content = str(text_value).encode("utf-8")
    else:
        raise ValueError(f"Tabular {role} content must include non-blank text or a valid path.")
    content_digest = sha1(content).hexdigest()

    if _has_value(id_value):
        identity_role = "source" if role in {"left", "right"} else role
        normalized_identity = str(id_value).strip()
        key = ("id", identity_role, normalized_identity)
        preferred_id = _generated_id(identity_role, normalized_identity)
    elif source_path is not None:
        relative_path = source_path.relative_to(_coerce_path(source_root)).as_posix()
        key = ("path", relative_path)
        preferred_id = _generated_id(role, relative_path)
    else:
        key = ("text", str(text_value))
        preferred_id = _generated_id(role, text_value)

    if key in file_ids_by_key:
        file_id, previous_digest = file_ids_by_key[key]
        if previous_digest != content_digest:
            raise ValueError(f"Repeated {role} id {id_value!r} has conflicting content.")
        return file_id

    file_id = preferred_id
    file_ids_by_key[key] = (file_id, content_digest)
    row = {"file_id": file_id}
    if source_path is not None:
        row["source_path"] = source_path
        row["suffix"] = source_path.suffix or suffix
    else:
        row["text"] = str(text_value)
        row["suffix"] = suffix
    files.append(row)
    return file_id


def _adapt_pair_dataset_auto(source_root, destination, dataset_name=None, **options):
    root = _coerce_path(source_root)
    _, frame = _select_pair_table(root, options)
    columns = _infer_pair_columns(frame, options)
    suffix = str(options.get("suffix") or ".txt")

    files = []
    file_ids_by_key = {}
    pairs = []
    for index, row in enumerate(frame.to_dict(orient="records")):
        left_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "left",
            _table_value(row, columns["left_id"]),
            _table_value(row, columns["left_text"]),
            _table_value(row, columns["left_path"]),
            suffix,
        )
        right_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "right",
            _table_value(row, columns["right_id"]),
            _table_value(row, columns["right_text"]),
            _table_value(row, columns["right_path"]),
            suffix,
        )
        pairs.append(
            {
                "left_id": left_id,
                "right_id": right_id,
                "label": _coerce_binary_like(row[columns["label"]]),
                "row_index": index,
            }
        )

    metadata = {
        "name": dataset_name or root.name,
        "task_type": normalize_dataset_task_type(options.get("task_type")),
        "dataset_kind": "pair_classification",
        "adapter": "auto_pair_tabular",
    }
    if options.get("split") is not None:
        metadata["split"] = str(options["split"])
    return write_pair_dataset(destination, files=pd.DataFrame(files), pairs=pd.DataFrame(pairs), metadata=metadata).root


def _adapt_retrieval_dataset_auto(source_root, destination, dataset_name=None, **options):
    root = _coerce_path(source_root)
    _, frame = _select_retrieval_table(root, options)
    columns = _infer_retrieval_columns(frame, options)
    suffix = str(options.get("suffix") or ".txt")

    files = []
    file_ids_by_key = {}
    queries_by_id = {}
    corpus_by_id = {}
    qrels_by_pair = {}
    for index, row in enumerate(frame.to_dict(orient="records")):
        query_identity = _table_value(row, columns["query_id"])
        document_identity = _table_value(row, columns["document_id"])
        query_file_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "query",
            query_identity,
            _table_value(row, columns["query_text"]),
            _table_value(row, columns["query_path"]),
            suffix,
        )
        document_file_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "document",
            document_identity,
            _table_value(row, columns["document_text"]),
            _table_value(row, columns["document_path"]),
            suffix,
        )
        query_id = _external_id_or_generated(query_identity, "query_id", "query")
        if query_id is None:
            query_id = _generated_id("query", query_file_id)
        document_id = _external_id_or_generated(document_identity, "document_id", "document")
        if document_id is None:
            document_id = _generated_id("document", document_file_id)

        queries_by_id.setdefault(query_id, {"query_id": query_id, "file_id": query_file_id})
        corpus_by_id.setdefault(document_id, {"document_id": document_id, "file_id": document_file_id})
        relevance = _coerce_relevance_like(row[columns["relevance"]])
        key = (query_id, document_id)
        qrels_by_pair[key] = max(relevance, qrels_by_pair.get(key, relevance))

    metadata = {
        "name": dataset_name or root.name,
        "task_type": normalize_dataset_task_type(options.get("task_type")),
        "dataset_kind": "retrieval",
        "adapter": "auto_retrieval_tabular",
    }
    if options.get("split") is not None:
        metadata["split"] = str(options["split"])

    qrels = [
        {"query_id": query_id, "document_id": document_id, "relevance": relevance}
        for (query_id, document_id), relevance in qrels_by_pair.items()
    ]
    return write_retrieval_dataset(
        destination,
        files=pd.DataFrame(files),
        queries=pd.DataFrame(queries_by_id.values()),
        corpus=pd.DataFrame(corpus_by_id.values()),
        qrels=pd.DataFrame(qrels),
        metadata=metadata,
    ).root


def _normalize_soco14_split(split):
    key = str(split or "test").strip().lower()
    if key not in {"train", "test"}:
        raise ValueError("SOCO14 split must be 'train' or 'test'.")
    return key


def _find_soco14_split_root(source_root, split):
    root = _coerce_path(source_root)
    candidates = [
        root / f"fire14-source-code-{split}-dataset",
        root / f"fire14-source-code-{split}-dataset_unzipped" / f"fire14-source-code-{split}-dataset",
        root,
    ]
    for candidate in candidates:
        if candidate.exists() and any(candidate.rglob("*.qrel")):
            return candidate
    for candidate in root.rglob(f"fire14-source-code-{split}-dataset"):
        if candidate.is_dir() and any(candidate.rglob("*.qrel")):
            return candidate
    return root


def _index_source_files(root):
    indexed = {}
    for path in sorted(_coerce_path(root).rglob("*")):
        if not path.is_file() or "qrel" in path.name.lower() or path.name.startswith("."):
            continue
        indexed.setdefault(path.name, path)
        indexed.setdefault(path.stem, path)
    return indexed


def _parse_qrel_line(line):
    parts = line.split()
    if len(parts) >= 4:
        return parts[0], parts[2], _coerce_relevance_like(parts[3])
    if len(parts) >= 2:
        return parts[0], parts[1], 1.0
    return None


def _adapt_soco14_retrieval_dataset(source_root, destination, dataset_name=None, **options):
    split = _normalize_soco14_split(options.get("split"))
    split_root = _find_soco14_split_root(source_root, split)
    qrel_files = sorted(split_root.rglob("*.qrel"))
    if not qrel_files:
        raise ValueError("SOCO14 source root does not contain qrel files.")
    language = str(options.get("language") or "").strip().lower()
    if language == "cpp":
        language = "c"
    present_languages = [value for value in ("c", "java") if (split_root / value).is_dir()]
    if not language and len(present_languages) > 1:
        raise ValueError(
            "SOCO14 contains overlapping identifiers across languages. Set adapter_options={'language': 'cpp'} "
            "or {'language': 'java'}; use prepare_plagiarism_benchmark.py for separate judged scenario tasks."
        )
    language = language or next(iter(present_languages), "")
    if language and language not in {"c", "java"}:
        raise ValueError("SOCO14 language must be cpp, c, or java.")
    if language:
        qrel_files = [path for path in qrel_files if re.search(rf"(?:^|[-_]){language}(?:[-_.]|$)", path.name, re.IGNORECASE)]
    scenario = str(options.get("scenario") or "").strip().upper()
    if scenario and scenario not in {"A1", "A2", "B1", "B2", "C1", "C2"}:
        raise ValueError("SOCO14 scenario must be A1, A2, B1, B2, C1, or C2.")
    scoped_root = split_root / language if language else split_root
    source_index = _index_source_files(scoped_root / scenario if scenario else scoped_root)

    files = []
    file_ids_by_path = {}
    queries_by_id = {}
    corpus_by_id = {}
    qrels = []
    skipped = 0

    def file_id_for(path):
        resolved = _coerce_path(path)
        if resolved not in file_ids_by_path:
            file_id = _generated_id("soco14", resolved.relative_to(split_root).as_posix())
            file_ids_by_path[resolved] = file_id
            files.append({"file_id": file_id, "source_path": resolved, "suffix": resolved.suffix or ".txt"})
        return file_ids_by_path[resolved]

    for qrel_file in qrel_files:
        for line in qrel_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parsed = _parse_qrel_line(line.strip())
            if parsed is None:
                continue
            query_token, document_token, relevance = parsed
            if scenario and (not query_token.startswith(scenario) or not document_token.startswith(scenario)):
                continue
            query_path = source_index.get(query_token) or source_index.get(Path(query_token).name)
            document_path = source_index.get(document_token) or source_index.get(Path(document_token).name)
            if query_path is None or document_path is None:
                skipped += 1
                continue

            query_id = _external_id_or_generated(query_token, "query_id", "query")
            document_id = _external_id_or_generated(document_token, "document_id", "document")
            queries_by_id.setdefault(
                query_id,
                {"query_id": query_id, "file_id": file_id_for(query_path), "source_id": query_token},
            )
            corpus_by_id.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "file_id": file_id_for(document_path),
                    "source_id": document_token,
                },
            )
            qrels.append({"query_id": query_id, "document_id": document_id, "relevance": relevance})

    if not qrels:
        raise ValueError("SOCO14 adapter found no qrels with matching source files.")

    metadata = {
        "name": dataset_name or "soco14",
        "task_type": "plagiarism",
        "dataset_kind": "retrieval",
        "adapter": "soco14_retrieval",
        "split": split,
        "qrel_rows_skipped_missing_files": skipped,
    }
    if language:
        metadata["languages"] = ["cpp" if language == "c" else "java"]
    if scenario:
        metadata["scenario"] = scenario
    return write_retrieval_dataset(
        destination,
        files=pd.DataFrame(files),
        queries=pd.DataFrame(queries_by_id.values()),
        corpus=pd.DataFrame(corpus_by_id.values()),
        qrels=pd.DataFrame(qrels),
        metadata=metadata,
    ).root


def _normalize_irplag_source_identifier(value):
    text = str(value or "").strip().replace("\\", "/")
    cleaned = "/".join(part for part in text.split("/") if part and part != ".")
    return cleaned.lower() or text.lower()


def _find_irplag_dataset_root(source_root):
    root = _coerce_path(source_root)
    direct = root / "IR-Plag-Dataset"
    if direct.exists() and direct.is_dir():
        return direct
    for candidate in root.rglob("IR-Plag-Dataset"):
        if candidate.is_dir():
            return candidate
    for archive in sorted(root.rglob("IR-Plag-Dataset.zip")):
        extracted = root / "irplag_extracted"
        _safe_extract_zip(archive, extracted)
        extracted_root = extracted / "IR-Plag-Dataset"
        if extracted_root.exists():
            return extracted_root
    return None


def _build_irplag_case_tables(irplag_root):
    files = []
    pairs = []
    queries = {}
    corpus = {}
    qrels = []
    file_ids_by_path = {}

    def file_id_for(path):
        resolved = _coerce_path(path)
        if resolved not in file_ids_by_path:
            file_id = _generated_id("irplag", resolved.relative_to(_coerce_path(irplag_root)).as_posix())
            file_ids_by_path[resolved] = file_id
            files.append({"file_id": file_id, "source_path": resolved, "suffix": resolved.suffix or ".java"})
        return file_ids_by_path[resolved]

    for case_dir in sorted(path for path in _coerce_path(irplag_root).glob("case-*") if path.is_dir()):
        originals = sorted((case_dir / "original").rglob("*.java"))
        if not originals:
            continue
        original_path = originals[0]
        original_key = f"{case_dir.name}/original/{original_path.name}"
        original_file_id = file_id_for(original_path)
        document_id = _generated_id("document", original_key)
        corpus.setdefault(
            document_id,
            {"document_id": document_id, "file_id": original_file_id, "source_id": original_key},
        )

        for label, folder in ((0, "non-plagiarized"), (1, "plagiarized")):
            for submission_path in sorted((case_dir / folder).rglob("*.java")):
                relative = submission_path.relative_to(case_dir).as_posix()
                submission_key = f"{case_dir.name}/{relative}"
                submission_file_id = file_id_for(submission_path)
                pairs.append(
                    {
                        "left_id": original_file_id,
                        "right_id": submission_file_id,
                        "label": label,
                        "case_id": case_dir.name,
                    }
                )
                query_id = _generated_id("query", submission_key)
                queries.setdefault(
                    query_id,
                    {"query_id": query_id, "file_id": submission_file_id, "source_id": submission_key},
                )
                qrels.append({"query_id": query_id, "document_id": document_id, "relevance": float(label)})

    if not pairs:
        return None
    return files, pairs, list(queries.values()), list(corpus.values()), qrels


def _adapt_irplag_pair_dataset(source_root, destination, dataset_name=None, **options):
    root = _coerce_path(source_root)
    irplag_root = _find_irplag_dataset_root(root)
    if irplag_root is not None:
        tables = _build_irplag_case_tables(irplag_root)
        if tables is not None:
            files, pairs, _, _, _ = tables
            return write_pair_dataset(
                destination,
                files=pd.DataFrame(files),
                pairs=pd.DataFrame(pairs),
                metadata={
                    "name": dataset_name or "irplag",
                    "task_type": "plagiarism",
                    "dataset_kind": "pair_classification",
                    "adapter": "irplag_pair",
                },
            ).root

    adapter_options = dict(options)
    adapter_options.setdefault("label_column", "label")
    adapted_root = _adapt_pair_dataset_auto(
        root,
        destination,
        dataset_name=dataset_name or "irplag",
        **adapter_options,
    )
    metadata = _read_json(Path(adapted_root) / "metadata.json")
    metadata["adapter"] = "irplag_pair"
    _write_json(Path(adapted_root) / "metadata.json", metadata)
    return adapted_root


def _adapt_irplag_retrieval_dataset(source_root, destination, dataset_name=None, **options):
    root = _coerce_path(source_root)
    irplag_root = _find_irplag_dataset_root(root)
    if irplag_root is not None:
        tables = _build_irplag_case_tables(irplag_root)
        if tables is not None:
            files, _, queries, corpus, qrels = tables
            return write_retrieval_dataset(
                destination,
                files=pd.DataFrame(files),
                queries=pd.DataFrame(queries),
                corpus=pd.DataFrame(corpus),
                qrels=pd.DataFrame(qrels),
                metadata={
                    "name": dataset_name or "irplag",
                    "task_type": "plagiarism",
                    "dataset_kind": "retrieval",
                    "adapter": "irplag_retrieval",
                },
            ).root

    table_path, frame = _select_pair_table(root, options)
    _ = table_path
    columns = _infer_pair_columns(frame, options)
    files = []
    file_ids_by_key = {}
    queries_by_id = {}
    corpus_by_id = {}
    qrels = []
    for row in frame.to_dict(orient="records"):
        left_source_id = _normalize_irplag_source_identifier(
            _table_value(row, columns["left_id"]) or _table_value(row, columns["left_path"])
        )
        right_source_id = _normalize_irplag_source_identifier(
            _table_value(row, columns["right_id"]) or _table_value(row, columns["right_path"])
        )
        query_file_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "query",
            left_source_id,
            _table_value(row, columns["left_text"]),
            _table_value(row, columns["left_path"]),
            ".txt",
        )
        document_file_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "document",
            right_source_id,
            _table_value(row, columns["right_text"]),
            _table_value(row, columns["right_path"]),
            ".txt",
        )
        query_id = _generated_id("query", left_source_id)
        document_id = _generated_id("document", right_source_id)
        queries_by_id.setdefault(
            query_id,
            {"query_id": query_id, "file_id": query_file_id, "source_id": left_source_id},
        )
        corpus_by_id.setdefault(
            document_id,
            {"document_id": document_id, "file_id": document_file_id, "source_id": right_source_id},
        )
        qrels.append(
            {
                "query_id": query_id,
                "document_id": document_id,
                "relevance": float(_coerce_binary_like(row[columns["label"]])),
            }
        )

    return write_retrieval_dataset(
        destination,
        files=pd.DataFrame(files),
        queries=pd.DataFrame(queries_by_id.values()),
        corpus=pd.DataFrame(corpus_by_id.values()),
        qrels=pd.DataFrame(qrels),
        metadata={
            "name": dataset_name or "irplag",
            "task_type": "plagiarism",
            "dataset_kind": "retrieval",
            "adapter": "irplag_retrieval",
        },
    ).root


def _find_conplag_versions_root(source_root):
    root = _coerce_path(source_root)
    direct = root / "versions"
    if direct.exists():
        return direct
    for candidate in root.rglob("versions"):
        if candidate.is_dir():
            return candidate
    return None


def _index_conplag_submission_files(versions_root):
    base = _coerce_path(versions_root)
    files_by_stem = {}
    for path in sorted(candidate for candidate in base.rglob("*") if candidate.is_file()):
        files_by_stem.setdefault(path.stem, []).append(path)
    return files_by_stem


def _find_conplag_submission_file(versions_root, problem, submission, files_by_stem=None):
    base = _coerce_path(versions_root)
    problem_text = str(problem).strip()
    submission_text = str(submission).strip()
    index = files_by_stem if files_by_stem is not None else _index_conplag_submission_files(base)
    matches = index.get(submission_text, ())
    if problem_text:
        problem_root = base / f"version_{problem_text}"
        for match in matches:
            if _is_relative_to(match, problem_root):
                return match
    if matches:
        return matches[0]
    return None


def _adapt_conplag_pair_dataset(source_root, destination, dataset_name=None, **options):
    root = _coerce_path(source_root)
    versions_root = _find_conplag_versions_root(root)
    label_table = options.get("label_table") or "labels.csv"
    labels_path = None
    if versions_root is not None:
        candidate = versions_root / label_table
        if candidate.exists():
            labels_path = candidate
    if labels_path is None:
        return _adapt_pair_dataset_auto(root, destination, dataset_name=dataset_name or "conplag", **options)

    labels = pd.read_csv(labels_path)
    left_col = _column_from_options(labels, options, "left_id_column", ("sub1", "left_id"), "left id", required=True)
    right_col = _column_from_options(labels, options, "right_id_column", ("sub2", "right_id"), "right id", required=True)
    problem_col = _column_from_options(labels, options, "problem_column", ("problem", "version"), "problem")
    label_col = _column_from_options(labels, options, "label_column", ("verdict", "label"), "label", required=True)

    files = []
    file_ids_by_key = {}
    pairs = []
    files_by_stem = _index_conplag_submission_files(versions_root)
    for row in labels.to_dict(orient="records"):
        problem = row.get(problem_col) if problem_col else ""
        raw_pair_dirs = [versions_root / "version_1" / pair for pair in (
            f"{row[left_col]}_{row[right_col]}", f"{row[right_col]}_{row[left_col]}",
        )]
        pair_dir = next((path for path in raw_pair_dirs if path.is_dir()), None)
        if pair_dir is not None:
            left_path = pair_dir / f"{row[left_col]}.java"
            right_path = pair_dir / f"{row[right_col]}.java"
            if not left_path.is_file() or not right_path.is_file():
                raise ValueError(f"ConPlag raw pair directory is missing a submission: {pair_dir.name}")
        else:
            left_path = _find_conplag_submission_file(versions_root, problem, row[left_col], files_by_stem=files_by_stem)
            right_path = _find_conplag_submission_file(versions_root, problem, row[right_col], files_by_stem=files_by_stem)
        if left_path is None or right_path is None:
            continue
        left_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "left",
            f"{problem}:{pair_dir.name}:{row[left_col]}" if pair_dir is not None else f"{problem}:{row[left_col]}",
            None,
            left_path,
            ".java",
        )
        right_id = _add_tabular_file(
            files,
            file_ids_by_key,
            root,
            "right",
            f"{problem}:{pair_dir.name}:{row[right_col]}" if pair_dir is not None else f"{problem}:{row[right_col]}",
            None,
            right_path,
            ".java",
        )
        pairs.append(
            {
                "left_id": left_id,
                "right_id": right_id,
                "label": _coerce_binary_like(row[label_col]),
                "problem": problem,
            }
        )

    if not pairs:
        raise ValueError("ConPlag adapter found no labeled pairs with matching source files.")
    return write_pair_dataset(
        destination,
        files=pd.DataFrame(files),
        pairs=pd.DataFrame(pairs),
        metadata={
            "name": dataset_name or "conplag",
            "task_type": "plagiarism",
            "dataset_kind": "pair_classification",
            "adapter": "conplag_pair",
        },
    ).root


_IPCA_NAME_RE = re.compile(
    r"^(?P<assignment>A\d+)-(?P<label>P|NP)-(?P<solution>Sol-\d+)(?:-(?P<variant>.+))?$",
    re.IGNORECASE,
)
_SOURCE_FILE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".kt",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".swift",
    ".ts",
    ".txt",
}


def _find_ipca_root(source_root):
    root = _coerce_path(source_root)
    candidates = [root / "IPC"]
    candidates.extend(sorted(path for path in root.rglob("IPC") if path.is_dir()))
    candidates.append(root)
    for candidate in candidates:
        if candidate.exists() and any(candidate.rglob("*.txt")):
            return candidate

    for archive in sorted(root.rglob("IPC.zip")):
        extracted = root / "ipca_extracted"
        _safe_extract_zip(archive, extracted)
        candidate = extracted / "IPC"
        if candidate.exists():
            return candidate
    return None


def _parse_ipca_submission(path, ipca_root):
    relative = path.relative_to(ipca_root)
    match = _IPCA_NAME_RE.match(path.stem)
    if match is None:
        return None
    course = relative.parts[0] if len(relative.parts) > 1 else ""
    label_code = match.group("label").upper()
    solution = match.group("solution").lower()
    return {
        "path": path,
        "relative": relative.as_posix(),
        "course": course,
        "assignment": match.group("assignment").upper(),
        "label_code": label_code,
        "solution": solution,
        "variant": match.group("variant") or "base",
    }


def _adapt_ipca_pair_dataset(source_root, destination, dataset_name=None, **options):
    _ = options
    ipca_root = _find_ipca_root(source_root)
    if ipca_root is None:
        raise ValueError("IPCA adapter could not find an IPC directory or IPC.zip archive.")

    submissions = []
    for path in sorted(ipca_root.rglob("*.txt")):
        parsed = _parse_ipca_submission(path, ipca_root)
        if parsed is not None:
            submissions.append(parsed)
    if not submissions:
        raise ValueError("IPCA adapter found no labeled .txt submissions.")

    file_ids = {}
    files = []
    for submission in submissions:
        file_id = _generated_id("ipca", submission["relative"])
        file_ids[submission["relative"]] = file_id
        files.append(
            {
                "file_id": file_id,
                "source_path": submission["path"],
                "suffix": ".txt",
                "course": submission["course"],
                "assignment": submission["assignment"],
                "source_label": submission["label_code"],
                "solution": submission["solution"],
                "variant": submission["variant"],
            }
        )

    pairs = []
    groups = {}
    for submission in submissions:
        groups.setdefault((submission["course"], submission["assignment"]), []).append(submission)
    for (course, assignment), group in sorted(groups.items()):
        for left, right in combinations(sorted(group, key=lambda item: item["relative"]), 2):
            label = int(
                left["label_code"] == "P"
                and right["label_code"] == "P"
                and left["solution"] == right["solution"]
            )
            pairs.append(
                {
                    "left_id": file_ids[left["relative"]],
                    "right_id": file_ids[right["relative"]],
                    "label": label,
                    "course": course,
                    "assignment": assignment,
                }
            )
    if not pairs:
        raise ValueError("IPCA adapter found no pair rows.")

    return write_pair_dataset(
        destination,
        files=pd.DataFrame(files),
        pairs=pd.DataFrame(pairs),
        metadata={
            "name": dataset_name or "ipca",
            "task_type": "plagiarism",
            "dataset_kind": "pair_classification",
            "adapter": "ipca_pair",
            "ast_files_ignored": True,
        },
    ).root


def _adapt_student_code_similarity_pair_dataset(source_root, destination, dataset_name=None, **options):
    adapted_root = _adapt_pair_dataset_auto(
        source_root,
        destination,
        dataset_name=dataset_name or "student_code_similarity",
        **options,
    )
    metadata = _read_json(Path(adapted_root) / "metadata.json")
    metadata["adapter"] = "student_code_similarity_pair"
    _write_json(Path(adapted_root) / "metadata.json", metadata)
    return adapted_root


def _source_files_under(path):
    root = _coerce_path(path)
    if root.is_file():
        return [root] if root.suffix.lower() in _SOURCE_FILE_SUFFIXES and not root.name.startswith(".") else []
    return [
        child
        for child in sorted(root.rglob("*"))
        if child.is_file()
        and child.suffix.lower() in _SOURCE_FILE_SUFFIXES
        and not any(part.startswith(".") for part in child.parts)
    ]


def _read_submission_unit_text(path):
    source_files = _source_files_under(path)
    chunks = []
    for source_file in source_files:
        try:
            relative = source_file.relative_to(path).as_posix() if Path(path).is_dir() else source_file.name
        except ValueError:
            relative = source_file.name
        text = source_file.read_text(encoding="utf-8", errors="ignore")
        chunks.append(f"// {relative}\n{text}")
    return "\n\n".join(chunks)


def _criminal_minds_submission_key(path):
    tokens = [token for token in re.split(r"[^a-z0-9]+", str(path).lower()) if token]
    original = next((token for token in tokens if re.fullmatch(r"o\d+", token)), None)
    if original is None:
        return None
    group = next((token for token in tokens if token in {"a", "b"}), "")
    university = next((token for token in tokens if re.fullmatch(r"uni\d+", token)), "")
    return original, group, university


def _find_criminal_minds_code_root(source_root):
    root = _coerce_path(source_root)
    candidates = [root / "code", root]
    candidates.extend(path for path in root.rglob("code") if path.is_dir())
    for candidate in candidates:
        if (candidate / "orig").is_dir() and (candidate / "plag").is_dir():
            return candidate

    for archive in sorted(root.rglob("ReplicationPackage.zip")):
        extracted = root / "criminal_minds_extracted"
        _safe_extract_zip(archive, extracted)
        for candidate in [extracted / "code", *[path for path in extracted.rglob("code") if path.is_dir()]]:
            if (candidate / "orig").is_dir() and (candidate / "plag").is_dir():
                return candidate
    return None


def _collect_criminal_minds_units(section_root):
    root = _coerce_path(section_root)
    candidates = []
    for path in [root, *sorted(root.rglob("*"))]:
        if not (path.is_file() or path.is_dir()):
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        key = _criminal_minds_submission_key(relative)
        if key is not None and _source_files_under(path):
            candidates.append((path, relative, key))

    selected = []
    for path, relative, key in sorted(candidates, key=lambda item: (len(item[1].parts), item[1].as_posix())):
        if any(_is_relative_to(path, existing_path) for existing_path, _, _ in selected):
            continue
        selected.append((path, relative, key))
    return selected


def _adapt_criminal_minds_pair_dataset(source_root, destination, dataset_name=None, **options):
    _ = options
    code_root = _find_criminal_minds_code_root(source_root)
    if code_root is None:
        raise ValueError("Criminal Minds adapter could not find code/orig and code/plag directories.")

    originals = _collect_criminal_minds_units(code_root / "orig")
    plagiarized = _collect_criminal_minds_units(code_root / "plag")
    if not originals or not plagiarized:
        raise ValueError("Criminal Minds adapter found no original/plagiarized submission units.")

    records = []
    original_records = []
    plagiarized_records = []
    for source_label, units, target in (
        ("original", originals, original_records),
        ("plagiarized", plagiarized, plagiarized_records),
    ):
        for path, relative, key in units:
            rel_text = f"{source_label}/{relative.as_posix()}"
            record = {
                "file_id": _generated_id("criminal_minds", rel_text),
                "path": path,
                "relative": rel_text,
                "key": key,
                "original_id": key[0],
                "group": key[1],
                "university": key[2],
                "source_label": source_label,
            }
            target.append(record)
            records.append(record)

    files = [
        {
            "file_id": record["file_id"],
            "text": _read_submission_unit_text(record["path"]),
            "suffix": ".java",
            "source_label": record["source_label"],
            "source_id": record["relative"],
            "original_id": record["original_id"],
            "group": record["group"],
            "university": record["university"],
        }
        for record in records
    ]

    originals_by_key = {record["key"]: record for record in original_records}
    originals_by_original_id = {}
    for record in original_records:
        originals_by_original_id.setdefault(record["original_id"], []).append(record)

    pairs = []
    for plag_record in sorted(plagiarized_records, key=lambda item: item["relative"]):
        positive = originals_by_key.get(plag_record["key"])
        positive_records = [positive] if positive is not None else originals_by_original_id.get(plag_record["original_id"], [])
        positive_ids = {record["file_id"] for record in positive_records}
        for original_record in positive_records:
            pairs.append(
                {
                    "left_id": original_record["file_id"],
                    "right_id": plag_record["file_id"],
                    "label": 1,
                    "original_id": plag_record["original_id"],
                }
            )
        for original_record in original_records:
            if original_record["file_id"] in positive_ids:
                continue
            pairs.append(
                {
                    "left_id": original_record["file_id"],
                    "right_id": plag_record["file_id"],
                    "label": 0,
                    "original_id": plag_record["original_id"],
                }
            )

    if not any(row["label"] for row in pairs):
        raise ValueError("Criminal Minds adapter found no positive original/plagiarized pairs.")

    return write_pair_dataset(
        destination,
        files=pd.DataFrame(files),
        pairs=pd.DataFrame(pairs),
        metadata={
            "name": dataset_name or "criminal_minds",
            "task_type": "plagiarism",
            "dataset_kind": "pair_classification",
            "adapter": "criminal_minds_pair",
        },
    ).root


def register_default_dataset_adapters(overwrite=False):
    from .similarity_datasets import register_similarity_datasets

    register_dataset_adapter("auto_pair_tabular", _adapt_pair_dataset_auto, overwrite=overwrite)
    register_dataset_adapter("auto_retrieval_tabular", _adapt_retrieval_dataset_auto, overwrite=overwrite)
    register_dataset_adapter("soco14_retrieval", _adapt_soco14_retrieval_dataset, overwrite=overwrite)
    register_dataset_adapter("irplag_pair", _adapt_irplag_pair_dataset, overwrite=overwrite)
    register_dataset_adapter("irplag_retrieval", _adapt_irplag_retrieval_dataset, overwrite=overwrite)
    register_dataset_adapter("conplag_pair", _adapt_conplag_pair_dataset, overwrite=overwrite)
    register_dataset_adapter("ipca_pair", _adapt_ipca_pair_dataset, overwrite=overwrite)
    register_dataset_adapter(
        "student_code_similarity_pair",
        _adapt_student_code_similarity_pair_dataset,
        overwrite=overwrite,
    )
    register_dataset_adapter("criminal_minds_pair", _adapt_criminal_minds_pair_dataset, overwrite=overwrite)
    register_similarity_datasets(overwrite=overwrite)


def _is_relative_to(path, parent):
    try:
        _coerce_path(path).relative_to(_coerce_path(parent))
    except ValueError:
        return False
    return True


def _safe_extract_zip(
    archive_path,
    output_dir,
    *,
    max_members=_DEFAULT_MAX_ARCHIVE_MEMBERS,
    max_member_bytes=_DEFAULT_MAX_ARCHIVE_MEMBER_BYTES,
    max_total_bytes=_DEFAULT_MAX_ARCHIVE_TOTAL_BYTES,
):
    archive = _coerce_path(archive_path)
    destination = _coerce_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as archive_file:
        members = archive_file.infolist()
        _validate_archive_member_names(member.filename for member in members)
        _validate_archive_limits(
            ((member.filename, member.file_size) for member in members),
            max_members=max_members,
            max_member_bytes=max_member_bytes,
            max_total_bytes=max_total_bytes,
        )
        for member in members:
            target = destination / member.filename
            if not _is_relative_to(target, destination):
                raise ValueError(f"Archive member would escape output directory: {member.filename}")
        archive_file.extractall(destination)
    return destination


def _safe_extract_tar(
    archive_path,
    output_dir,
    *,
    max_members=_DEFAULT_MAX_ARCHIVE_MEMBERS,
    max_member_bytes=_DEFAULT_MAX_ARCHIVE_MEMBER_BYTES,
    max_total_bytes=_DEFAULT_MAX_ARCHIVE_TOTAL_BYTES,
):
    archive = _coerce_path(archive_path)
    destination = _coerce_path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as archive_file:
        members = archive_file.getmembers()
        _validate_archive_member_names(member.name for member in members)
        _validate_archive_limits(
            ((member.name, member.size if member.isfile() else 0) for member in members),
            max_members=max_members,
            max_member_bytes=max_member_bytes,
            max_total_bytes=max_total_bytes,
        )
        for member in members:
            target = destination / member.name
            if not _is_relative_to(target, destination):
                raise ValueError(f"Archive member would escape output directory: {member.name}")
            if member.issym() or member.islnk():
                link_target = target.parent / member.linkname
                if not _is_relative_to(link_target, destination):
                    raise ValueError(f"Archive link would escape output directory: {member.name}")
            if member.isdev() or member.isfifo():
                raise ValueError(f"Archive contains an unsupported special file: {member.name}")
        archive_file.extractall(destination)
    return destination


def _safe_extract_archive(archive_path, output_dir, **limits):
    archive = _coerce_path(archive_path)
    if zipfile.is_zipfile(archive):
        return _safe_extract_zip(archive, output_dir, **limits)
    if tarfile.is_tarfile(archive):
        return _safe_extract_tar(archive, output_dir, **limits)
    raise ValueError(f"Unsupported archive format: {archive.name}")


def _extract_downloaded_archives(destination):
    root = _coerce_path(destination)
    for archive_path in sorted(path for path in root.iterdir() if path.is_file()):
        if not (zipfile.is_zipfile(archive_path) or tarfile.is_tarfile(archive_path)):
            continue
        _safe_extract_archive(archive_path, root)
        archive_path.unlink(missing_ok=True)
    return root


def _single_child_directory_or_self(path):
    root = _coerce_path(path)
    children = [child for child in root.iterdir() if child.is_dir()]
    files = [child for child in root.iterdir() if child.is_file()]
    if len(children) == 1 and not files:
        return children[0]
    return root


def _validate_archive_limits(members, *, max_members, max_member_bytes, max_total_bytes):
    entries = list(members)
    if len(entries) > int(max_members):
        raise ValueError(f"Archive contains too many members ({len(entries)} > {max_members}).")
    total_bytes = 0
    for name, size in entries:
        size = int(size)
        if size > int(max_member_bytes):
            raise ValueError(f"Archive member exceeds the size limit: {name}")
        total_bytes += size
        if total_bytes > int(max_total_bytes):
            raise ValueError("Archive exceeds the total uncompressed size limit.")


def _validate_archive_member_names(names):
    seen = set()
    for name in names:
        parts = []
        for part in str(name).replace("\\", "/").split("/"):
            if part in {"", "."}:
                continue
            if part == "..":
                if parts:
                    parts.pop()
                continue
            parts.append(part)
        normalized = "/".join(parts).casefold()
        if normalized in seen:
            raise ValueError(f"Archive contains duplicate normalized member names: {normalized}")
        seen.add(normalized)


def _download_url_to_file(
    url,
    output_file,
    headers=None,
    *,
    max_bytes=_DEFAULT_MAX_DOWNLOAD_BYTES,
    timeout=60,
):
    target = _coerce_path(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers=dict(headers or {}))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_length = response.headers.get("Content-Length")
        if content_length is not None and int(content_length) > int(max_bytes):
            raise ValueError(f"Download exceeds the size limit of {max_bytes} bytes.")
        with target.open("wb") as handle:
            downloaded = 0
            while chunk := response.read(1024 * 1024):
                downloaded += len(chunk)
                if downloaded > int(max_bytes):
                    handle.close()
                    target.unlink(missing_ok=True)
                    raise ValueError(f"Download exceeds the size limit of {max_bytes} bytes.")
                handle.write(chunk)
    return target


def _read_json_url(url, headers=None, timeout=60):
    request = urllib.request.Request(url, headers=dict(headers or {}))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _authorization_headers(token):
    if token is None:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _resolve_github_dataset_source(identifier, destination, revision="main", token=None, split=None):
    _ = split
    repo = str(identifier).strip().rstrip("/")
    prefix = "https://github.com/"
    if repo.startswith(prefix):
        repo = repo[len(prefix) :]
    if repo.endswith(".git"):
        repo = repo[:-4]
    parts = [part for part in repo.split("/") if part]
    if len(parts) < 2:
        raise ValueError("GitHub dataset identifiers must use 'owner/repo'.")
    owner_repo = "/".join(parts[:2])

    destination = _coerce_path(destination)
    if destination.exists() and any(destination.iterdir()):
        return _single_child_directory_or_self(destination)
    destination.mkdir(parents=True, exist_ok=True)

    revision_path = urllib.parse.quote(str(revision or "main"), safe="")
    archive_url = f"https://github.com/{owner_repo}/archive/{revision_path}.zip"
    archive_path = destination / "github_archive.zip"
    _download_url_to_file(archive_url, archive_path, headers=_authorization_headers(token))
    _safe_extract_zip(archive_path, destination)
    archive_path.unlink(missing_ok=True)
    return _single_child_directory_or_self(destination)


def _resolve_zenodo_dataset_source(identifier, destination, revision="main", token=None, split=None):
    _ = (revision, split)
    record_id = str(identifier).strip()
    destination = _coerce_path(destination)
    if destination.exists() and any(destination.iterdir()):
        return destination
    destination.mkdir(parents=True, exist_ok=True)

    record = _read_json_url(
        f"https://zenodo.org/api/records/{urllib.parse.quote(record_id)}",
        headers=_authorization_headers(token),
    )
    for file_info in record.get("files", []):
        key = Path(str(file_info.get("key") or file_info.get("filename") or "download")).name
        links = file_info.get("links") or {}
        file_url = links.get("self") or links.get("download")
        if not file_url:
            continue
        output_file = _download_url_to_file(
            file_url,
            destination / key,
            headers=_authorization_headers(token),
        )
        if zipfile.is_zipfile(output_file) or tarfile.is_tarfile(output_file):
            _safe_extract_archive(output_file, destination / output_file.stem)
    return destination


def _resolve_huggingface_dataset_source(identifier, destination, revision="main", token=None, split=None):
    _ = split
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Hugging Face dataset resolution requires the optional 'huggingface_hub' package."
        ) from exc

    destination = _coerce_path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    return _invoke_with_supported_kwargs(
        snapshot_download,
        repo_id=str(identifier),
        repo_type="dataset",
        revision=revision,
        token=token,
        local_dir=destination,
    )


def _resolve_kaggle_dataset_source(identifier, destination, revision="main", token=None, split=None):
    _ = (revision, token, split)
    destination = _coerce_path(destination)
    if destination.exists() and any(destination.iterdir()):
        return destination
    destination.mkdir(parents=True, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        kaggle_binary = shutil.which("kaggle")
        if kaggle_binary is not None:
            subprocess.run(
                [
                    kaggle_binary,
                    "datasets",
                    "download",
                    "-d",
                    str(identifier),
                    "-p",
                    os.fspath(destination),
                ],
                check=True,
            )
        else:
            dataset_path = urllib.parse.quote(str(identifier).strip(), safe="/")
            _download_url_to_file(
                f"https://www.kaggle.com/api/v1/datasets/download/{dataset_path}",
                destination / "kaggle_dataset.zip",
            )
        return _extract_downloaded_archives(destination)

    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(str(identifier), path=os.fspath(destination), unzip=False)
    return _extract_downloaded_archives(destination)


def register_default_dataset_sources(overwrite=False):
    register_dataset_source("local", _resolve_local_dataset_source, overwrite=overwrite)
    register_dataset_source("github", _resolve_github_dataset_source, overwrite=overwrite)
    register_dataset_source("zenodo", _resolve_zenodo_dataset_source, overwrite=overwrite)
    register_dataset_source("huggingface", _resolve_huggingface_dataset_source, overwrite=overwrite)
    register_dataset_source("kaggle", _resolve_kaggle_dataset_source, overwrite=overwrite)


def register_default_dataset_presets(overwrite=False):
    register_dataset_preset(
        "soco14",
        {
            "task_type": "plagiarism",
            "source": "zenodo",
            "identifier": "7433031",
            "languages": ("cpp", "java"),
            "retrieval_adapter": "soco14_retrieval",
            "adapter_options": {"language": "cpp"},
            "task_families": ("retrieval",),
            "url": "https://zenodo.org/records/7433031",
            "notes": "SOCO14 C/C++ source-code reuse retrieval preset. The versioned benchmark separates language/scenario views.",
        },
        overwrite=overwrite,
    )
    register_dataset_preset(
        "irplag",
        {
            "task_type": "plagiarism",
            "source": "github",
            "identifier": "oscarkarnalim/sourcecodeplagiarismdataset",
            "languages": ("java",),
            "license": "Apache-2.0",
            "revision": "master",
            "adapter": "irplag_pair",
            "retrieval_adapter": "irplag_retrieval",
            "task_families": ("pair", "retrieval"),
            "url": "https://github.com/oscarkarnalim/sourcecodeplagiarismdataset",
            "notes": "IRPlag source-code plagiarism dataset.",
        },
        overwrite=overwrite,
    )
    register_dataset_preset(
        "conplag",
        {
            "task_type": "plagiarism",
            "source": "zenodo",
            "identifier": "7332790",
            "languages": ("java",),
            "license": "CC-BY-4.0",
            "adapter": "conplag_pair",
            "task_families": ("pair",),
            "url": "https://zenodo.org/records/7332790",
            "notes": "ConPlag source-code plagiarism pair-classification benchmark.",
        },
        overwrite=overwrite,
    )
    register_dataset_preset(
        "ipca",
        {
            "task_type": "plagiarism",
            "source": "github",
            "identifier": "humsha/IPCA",
            "languages": ("cpp",),
            "license": "GPL-3.0",
            "revision": "main",
            "adapter": "ipca_pair",
            "task_families": ("pair",),
            "url": "https://github.com/humsha/IPCA",
            "notes": "IPCA pair-classification dataset derived from P/NP filename labels.",
        },
        overwrite=overwrite,
    )
    register_dataset_preset(
        "student_code_similarity",
        {
            "task_type": "plagiarism",
            "source": "kaggle",
            "identifier": "ehsankhani/student-code-similarity-and-plagiarism-labels",
            "languages": ("python",),
            "license": "MIT",
            "adapter": "student_code_similarity_pair",
            "task_families": ("pair",),
            "url": "https://www.kaggle.com/datasets/ehsankhani/student-code-similarity-and-plagiarism-labels",
            "notes": "Student code similarity and plagiarism labels pair-classification dataset.",
        },
        overwrite=overwrite,
    )
    register_dataset_preset(
        "criminal_minds",
        {
            "task_type": "plagiarism",
            "source": "zenodo",
            "identifier": "19115559",
            "languages": ("java",),
            "license": "CC-BY-4.0",
            "adapter": "criminal_minds_pair",
            "task_families": ("pair",),
            "url": "https://zenodo.org/records/19115559",
            "notes": "Criminal Minds source-code plagiarism pair-classification replication package.",
        },
        overwrite=overwrite,
    )


register_default_dataset_sources(overwrite=True)
register_default_dataset_adapters(overwrite=True)
register_default_dataset_presets(overwrite=True)
register_dataset_entry(
    "bigclonebench_v2", "code_clone", "clone_discovery", languages=("java",),
    license="CC BY-NC 4.0 and upstream IJaDataset source terms",
    source_url="https://github.com/clonebench/BigCloneBench", access="manual",
    notes="Prepare local source-span reference records and use matheel evaluate-clones.", overwrite=True, pilot=True,
)
register_dataset_entry(
    "aigcodeset", "ai_authorship", "single_snippet_classification", languages=("python",),
    license="CDLA-Permissive-2.0 with Apache-2.0 source code",
    source_url="https://huggingface.co/datasets/basakdemirok/AIGCodeSet", access="manual",
    notes="Prepare the pinned local CSVs with matheel authorship prepare-aigcodeset.", overwrite=True,
)
