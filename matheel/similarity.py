import hashlib
import math
import os
import posixpath
import re
import warnings
import zipfile
from itertools import combinations

import numpy as np
import pandas as pd

from .code_metrics import (
    parse_component_weights,
    parser_tokenize_for_code_metrics,
    prepare_codebertscore_context,
    prepare_crystalbleu_context,
    prepare_ruby_context,
    prepare_tsed_context,
    score_code_metric_pair,
    tokenize_for_code_metrics,
)
from .chunking import available_chunk_aggregations, available_chunking_methods, chunk_text
from .feature_weights import combine_weighted_scores, resolve_feature_weights
from .lexical import available_lexical_metrics, score_lexical_metric
from .model_routing import (
    backend_is_multivector,
    load_hf_model_info,
    normalize_vector_backend_name,
    resolve_vector_backend,
)
from ._progress import emit_progress, progress_iter
from ._run_metadata import attach_run_metadata, elapsed_seconds_since, perf_counter
from .preprocessing import preprocess_code
from .vectors import (
    build_multivector_embeddings,
    build_static_hash_vectors,
    build_chunked_single_vectors,
    configure_sentence_transformer_pooling,
    detect_model_max_token_length,
    encode_single_vectors,
    load_vector_model,
    multivector_similarity_matrix,
    multivector_similarity,
    normalize_pooling_method_name,
    similarity_function_is_unbounded,
    resolve_max_token_length,
    normalize_similarity_function_name,
    single_vector_similarity,
)


DEFAULT_MODEL_NAME = "huggingface/CodeBERTa-small-v1"
RESULT_COLUMNS = ["file_name_1", "file_name_2", "similarity_score"]
LEXICAL_TOKENIZERS = ("raw", "parser", "raw-v2")
# Keep Unicode words and decimal runs intact, then capture every other non-space character.
_RAW_V2_TOKEN_RE = re.compile(r"[^\W\d]\w*|\d+|\S")
DEFAULT_ARCHIVE_MAX_MEMBERS = 10_000
DEFAULT_ARCHIVE_MAX_MEMBER_BYTES = 16 * 1024 * 1024
DEFAULT_ARCHIVE_MAX_TOTAL_BYTES = 256 * 1024 * 1024
DEFAULT_ARCHIVE_MAX_COMPRESSION_RATIO = 200.0


def _semantic_backend_dependency_error(vector_backend, exc):
    backend = normalize_vector_backend_name(vector_backend)
    if backend == "auto":
        backend = "sentence_transformers"
    package_by_backend = {
        "sentence_transformers": "sentence-transformers",
        "model2vec": "model2vec",
        "multivector": "sentence-transformers",
    }
    package_name = package_by_backend.get(backend, backend)
    return ImportError(
        f"Semantic scoring with vector_backend='{backend}' requires the optional "
        f"'{package_name}' dependency. Install `matheel[semantic]` or `matheel[all]`, "
        "or disable semantic scoring with lexical-only feature weights."
    )


def load_torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def available_runtime_devices():
    devices = ["cpu"]
    torch = load_torch()
    if torch is None:
        return tuple(devices)
    if getattr(torch.cuda, "is_available", lambda: False)():
        devices.insert(0, "cuda")
    mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
    if mps_backend and getattr(mps_backend, "is_available", lambda: False)():
        insert_at = 1 if devices and devices[0] == "cuda" else 0
        devices.insert(insert_at, "mps")
    return tuple(dict.fromkeys(devices))


def available_lexical_tokenizers():
    return LEXICAL_TOKENIZERS


def normalize_lexical_tokenizer(lexical_tokenizer):
    selected = (lexical_tokenizer or "raw").strip().lower().replace("_", "-")
    aliases = {
        "code": "raw",
        "regex": "raw",
        "code-metrics": "raw",
        "tree-sitter": "parser",
        "tree_sitter": "parser",
        "parser-derived": "parser",
        "parser_derived": "parser",
    }
    selected = aliases.get(selected, selected)
    if selected not in LEXICAL_TOKENIZERS:
        supported = ", ".join(LEXICAL_TOKENIZERS)
        raise ValueError(f"lexical_tokenizer must be one of: {supported}. Got: {lexical_tokenizer}")
    return selected


def detect_default_device():
    devices = available_runtime_devices()
    if "cuda" in devices:
        return "cuda"
    if "mps" in devices:
        return "mps"
    return "cpu"


def normalize_device(device):
    requested = (device or "auto").strip().lower()
    supported = available_runtime_devices()
    if requested in ("", "auto"):
        return detect_default_device()
    if requested not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unsupported runtime device: {device}")
    if requested != "cpu" and requested not in supported:
        raise ValueError(
            f"Requested runtime device '{requested}' is not available on this machine. Supported devices: {', '.join(supported)}"
        )
    return requested


def load_model(
    model_name,
    device="auto",
    similarity_function="cosine",
    pooling_method="mean",
    max_token_length=None,
):
    """Compatibility wrapper that loads a sentence-transformers backend model."""
    return load_vector_model(
        model_name or DEFAULT_MODEL_NAME,
        device=normalize_device(device),
        vector_backend="sentence_transformers",
        similarity_function=similarity_function,
        pooling_method=pooling_method,
        max_token_length=max_token_length,
    )


def load_backend_model(
    model_name,
    vector_backend="auto",
    device="auto",
    similarity_function="cosine",
    pooling_method="mean",
    max_token_length=None,
):
    normalized_device = normalize_device(device)
    selected_similarity = normalize_similarity_function_name(similarity_function)
    selected_pooling = normalize_pooling_method_name(pooling_method)
    try:
        return load_vector_model(
            model_name or DEFAULT_MODEL_NAME,
            vector_backend=vector_backend,
            device=normalized_device,
            similarity_function=selected_similarity,
            pooling_method=selected_pooling,
            max_token_length=max_token_length,
        )
    except ImportError as exc:
        raise _semantic_backend_dependency_error(vector_backend, exc) from exc


def inspect_model_settings(
    model_name,
    vector_backend="auto",
    device="auto",
    similarity_function="cosine",
    pooling_method="mean",
    max_token_length=None,
):
    model_key = model_name or DEFAULT_MODEL_NAME
    requested_backend = (vector_backend or "auto").strip() or "auto"
    normalized_device = normalize_device(device)
    selected_similarity = normalize_similarity_function_name(similarity_function)
    selected_pooling = normalize_pooling_method_name(pooling_method)

    model_info = None
    if requested_backend.lower() == "auto":
        model_info = load_hf_model_info(model_key)
    resolved_backend = resolve_vector_backend(
        requested_backend,
        model_name=model_key,
        model_info=model_info,
    )

    detected_max_token_length = detect_model_max_token_length(
        model_name=model_key,
    )
    configured_max_token_length = resolve_max_token_length(
        max_token_length,
        detected_max_token_length=detected_max_token_length,
    )

    return {
        "model_name": model_key,
        "requested_vector_backend": requested_backend,
        "resolved_vector_backend": resolved_backend,
        "runtime_device": normalized_device,
        "similarity_function": selected_similarity,
        "pooling_method": selected_pooling,
        "detected_max_token_length": int(detected_max_token_length),
        "configured_max_token_length": (
            int(configured_max_token_length)
            if configured_max_token_length is not None
            else None
        ),
        "supports_custom_max_token_length": resolved_backend in (
            "sentence_transformers",
            "model2vec",
            "multivector",
        ),
    }


def resolve_file_path(file_path):
    if isinstance(file_path, os.PathLike):
        return os.fspath(file_path)
    if hasattr(file_path, "name"):
        return os.fspath(file_path.name)
    return os.fspath(file_path)


def is_hidden_name(path_name):
    parts = str(path_name).replace("\\", "/").split("/")
    return any(part.startswith(".") for part in parts if part not in ("", "."))


def read_text_file(file_path):
    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def read_directory_source(directory_path):
    file_paths = []
    for root, _, files in os.walk(directory_path):
        for file_name in files:
            full_path = os.path.join(root, file_name)
            relative_name = os.path.relpath(full_path, directory_path)
            if is_hidden_name(relative_name):
                continue
            file_paths.append((relative_name, full_path))

    file_paths.sort(key=lambda item: item[0])
    file_names = [relative_name for relative_name, _ in file_paths]
    codes = [read_text_file(full_path) for _, full_path in file_paths]
    return file_names, codes


def read_zip_source(
    zip_path,
    archive_max_members=DEFAULT_ARCHIVE_MAX_MEMBERS,
    archive_max_member_bytes=DEFAULT_ARCHIVE_MAX_MEMBER_BYTES,
    archive_max_total_bytes=DEFAULT_ARCHIVE_MAX_TOTAL_BYTES,
    archive_max_compression_ratio=DEFAULT_ARCHIVE_MAX_COMPRESSION_RATIO,
):
    """Read visible UTF-8 ZIP members subject to configurable resource limits.

    Each ``archive_max_*`` limit accepts a positive value; pass ``None`` to
    disable that individual limit. Member names are normalized before duplicate
    detection so aliases such as ``a.py`` and ``./a.py`` are rejected.
    """
    max_members = _optional_positive_limit(
        "archive_max_members",
        archive_max_members,
        integer=True,
    )
    max_member_bytes = _optional_positive_limit(
        "archive_max_member_bytes",
        archive_max_member_bytes,
        integer=True,
    )
    max_total_bytes = _optional_positive_limit(
        "archive_max_total_bytes",
        archive_max_total_bytes,
        integer=True,
    )
    max_compression_ratio = _optional_positive_limit(
        "archive_max_compression_ratio",
        archive_max_compression_ratio,
        integer=False,
    )

    with zipfile.ZipFile(zip_path, "r") as archive:
        members = archive.infolist()
        if max_members is not None and len(members) > max_members:
            raise ValueError(
                f"ZIP archive contains {len(members)} members; limit is {max_members}."
            )

        selected = []
        seen_names = set()
        total_bytes = 0
        for member in members:
            if member.is_dir() or member.filename.endswith(("/", "\\")):
                continue
            normalized_name = _normalize_archive_member_name(member.filename)
            if normalized_name in seen_names:
                raise ValueError(
                    "ZIP archive contains duplicate normalized member name: "
                    f"{normalized_name}"
                )
            seen_names.add(normalized_name)
            if is_hidden_name(normalized_name):
                continue
            if member.flag_bits & 0x1:
                raise ValueError(f"Encrypted ZIP members are not supported: {normalized_name}")

            member_bytes = int(member.file_size)
            if max_member_bytes is not None and member_bytes > max_member_bytes:
                raise ValueError(
                    f"ZIP member {normalized_name!r} is {member_bytes} bytes; "
                    f"per-member limit is {max_member_bytes}."
                )
            total_bytes += member_bytes
            if max_total_bytes is not None and total_bytes > max_total_bytes:
                raise ValueError(
                    f"ZIP archive expands to more than {max_total_bytes} bytes."
                )
            compressed_bytes = int(member.compress_size)
            ratio = member_bytes / float(max(1, compressed_bytes))
            if max_compression_ratio is not None and ratio > max_compression_ratio:
                raise ValueError(
                    f"ZIP member {normalized_name!r} has compression ratio {ratio:.1f}; "
                    f"limit is {max_compression_ratio:.1f}."
                )
            selected.append((normalized_name, member))

        selected.sort(key=lambda item: item[0])
        file_names = []
        codes = []
        actual_total_bytes = 0
        for normalized_name, member in selected:
            with archive.open(member, "r") as handle:
                data = (
                    handle.read()
                    if max_member_bytes is None
                    else handle.read(max_member_bytes + 1)
                )
            if max_member_bytes is not None and len(data) > max_member_bytes:
                raise ValueError(
                    f"ZIP member {normalized_name!r} exceeds the per-member limit "
                    f"of {max_member_bytes} bytes."
                )
            actual_total_bytes += len(data)
            if max_total_bytes is not None and actual_total_bytes > max_total_bytes:
                raise ValueError(
                    f"ZIP archive expands to more than {max_total_bytes} bytes."
                )
            file_names.append(normalized_name)
            codes.append(data.decode("utf-8", errors="ignore"))
    return file_names, codes


def _normalize_archive_member_name(value):
    raw_name = str(value or "").replace("\\", "/")
    normalized = posixpath.normpath(raw_name)
    if normalized in {"", ".", ".."} or normalized.startswith(("/", "../")):
        raise ValueError(f"ZIP archive contains an unsafe member name: {value}")
    return normalized


def _optional_positive_limit(name, value, integer=False):
    if value is None:
        return None
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number or None.") from exc
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a positive finite number or None.")
    if integer:
        if not numeric.is_integer():
            raise ValueError(f"{name} must be a positive integer or None.")
        return int(numeric)
    return numeric


def extract_and_read_source(
    source_path,
    archive_max_members=DEFAULT_ARCHIVE_MAX_MEMBERS,
    archive_max_member_bytes=DEFAULT_ARCHIVE_MAX_MEMBER_BYTES,
    archive_max_total_bytes=DEFAULT_ARCHIVE_MAX_TOTAL_BYTES,
    archive_max_compression_ratio=DEFAULT_ARCHIVE_MAX_COMPRESSION_RATIO,
):
    """Read a directory or a ZIP archive using the configured archive limits."""
    resolved_path = resolve_file_path(source_path)
    if os.path.isdir(resolved_path):
        return read_directory_source(resolved_path)
    if not zipfile.is_zipfile(resolved_path):
        raise ValueError("source_path must be a directory or a ZIP archive.")
    return read_zip_source(
        resolved_path,
        archive_max_members=archive_max_members,
        archive_max_member_bytes=archive_max_member_bytes,
        archive_max_total_bytes=archive_max_total_bytes,
        archive_max_compression_ratio=archive_max_compression_ratio,
    )


def _validate_weight(name, value):
    numeric_value = float(value)
    if not np.isfinite(numeric_value):
        raise ValueError(f"{name} must be finite.")
    if numeric_value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return numeric_value


def validate_code_metric_options(code_metric_weight, codebleu_component_weights):
    return (
        _validate_weight("code_metric_weight", code_metric_weight),
        parse_component_weights(codebleu_component_weights),
    )


def validate_active_code_metric_weight(code_metric, feature_weights):
    metric_name = (code_metric or "none").strip().lower()
    metric_weight = float((feature_weights or {}).get("code_metric", 0.0))
    if metric_name in ("none", "") and metric_weight > 0.0:
        raise ValueError(
            "code_metric_weight requires an active code_metric. "
            "Set code_metric to a supported metric or set the code_metric feature weight to 0."
        )


def validate_edit_distance_options(levenshtein_weights=None, jaro_winkler_prefix_weight=0.1):
    if levenshtein_weights in (None, ""):
        parsed_levenshtein_weights = (1, 1, 1)
    elif isinstance(levenshtein_weights, str):
        values = [item.strip() for item in levenshtein_weights.split(",") if item.strip()]
        if len(values) != 3:
            raise ValueError("levenshtein_weights must contain exactly 3 values: insert, delete, substitute.")
        parsed_levenshtein_weights = tuple(
            _positive_integer_option("levenshtein_weights", value)
            for value in values
        )
    else:
        try:
            values = list(levenshtein_weights)
        except TypeError as exc:
            raise ValueError(
                "levenshtein_weights must contain exactly 3 values: "
                "insert, delete, substitute."
            ) from exc
        if len(values) != 3:
            raise ValueError("levenshtein_weights must contain exactly 3 values: insert, delete, substitute.")
        parsed_levenshtein_weights = tuple(
            _positive_integer_option("levenshtein_weights", value)
            for value in values
        )

    prefix_weight = _finite_numeric_option(
        "jaro_winkler_prefix_weight",
        jaro_winkler_prefix_weight,
    )
    if prefix_weight < 0 or prefix_weight > 0.25:
        raise ValueError("jaro_winkler_prefix_weight must be between 0.0 and 0.25.")

    return parsed_levenshtein_weights, prefix_weight


def validate_lexical_baseline_options(
    winnowing_kgram=5,
    winnowing_window=4,
    gst_min_match_length=5,
):
    parsed_winnowing_kgram = _positive_integer_option(
        "winnowing_kgram",
        winnowing_kgram,
    )
    parsed_winnowing_window = _positive_integer_option(
        "winnowing_window",
        winnowing_window,
    )
    parsed_gst_min_match_length = _positive_integer_option(
        "gst_min_match_length",
        gst_min_match_length,
    )

    return (
        parsed_winnowing_kgram,
        parsed_winnowing_window,
        parsed_gst_min_match_length,
    )


def _positive_integer_option(name, value):
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if not math.isfinite(numeric) or numeric < 1 or not numeric.is_integer():
        raise ValueError(f"{name} must be a positive integer.")
    return int(numeric)


def _finite_numeric_option(name, value):
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite.")
    return numeric


def normalize_chunking_method(chunking_method):
    selected = str(chunking_method or "none").strip().lower()
    if selected == "document":
        return "none"
    supported = available_chunking_methods()
    if selected not in supported:
        names = ", ".join(supported)
        raise ValueError(
            f"Unsupported chunking method: {chunking_method}. "
            f"Supported chunking methods: {names}"
        )
    return selected


def normalize_chunk_aggregation(chunk_aggregation):
    selected = str(chunk_aggregation or "mean").strip().lower()
    supported = available_chunk_aggregations()
    if selected not in supported:
        names = ", ".join(supported)
        raise ValueError(
            f"Unsupported chunk aggregation: {chunk_aggregation}. "
            f"Supported aggregations: {names}"
        )
    return selected


def validate_vector_options(vector_backend, static_vector_dim, model_name=None, model_info=None):
    backend = resolve_vector_backend(
        vector_backend,
        model_name=model_name or DEFAULT_MODEL_NAME,
        model_info=model_info,
    )
    parsed_static_vector_dim = _positive_integer_option(
        "static_vector_dim",
        static_vector_dim,
    )
    if parsed_static_vector_dim < 8:
        raise ValueError("static_vector_dim must be at least 8.")
    return backend, parsed_static_vector_dim


def validate_semantic_score_scale_options(
    feature_weights,
    vector_backend,
    similarity_function,
    normalize_semantic_scores=False,
):
    if normalize_semantic_scores or backend_is_multivector(vector_backend):
        return
    active_features = {
        name for name, value in (feature_weights or {}).items() if float(value) > 0.0
    }
    if "semantic" not in active_features or len(active_features) <= 1:
        return
    if not similarity_function_is_unbounded(similarity_function):
        return
    raise ValueError(
        "Raw semantic scores from this similarity function are not on the 0-1 feature scale. "
        "Set normalize_semantic_scores=True before combining semantic scores with other features."
    )


def validate_embedding_count(embeddings, code_count):
    embedding_count = 0 if embeddings is None else len(embeddings)
    if embedding_count != int(code_count):
        raise ValueError(
            f"Embedding count ({embedding_count}) must match code count ({int(code_count)})."
        )
    return embeddings


def semantic_similarity(
    embedding1,
    embedding2,
    vector_backend="sentence_transformers",
    multivector_bidirectional=False,
    similarity_function="cosine",
    normalize_semantic_scores=False,
):
    if backend_is_multivector(vector_backend):
        return multivector_similarity(
            embedding1,
            embedding2,
            bidirectional=multivector_bidirectional,
            vector_backend=vector_backend,
        )
    return single_vector_similarity(
        embedding1,
        embedding2,
        similarity_function=similarity_function,
        normalize_score=normalize_semantic_scores,
    )


def aggregate_chunk_embeddings(chunk_embeddings, chunk_aggregation="mean"):
    selected_aggregation = normalize_chunk_aggregation(chunk_aggregation)
    vectors = np.asarray(chunk_embeddings, dtype=float)
    if vectors.size == 0:
        return np.zeros(1, dtype=float)
    if vectors.ndim == 1:
        return vectors
    if selected_aggregation == "max":
        return vectors.max(axis=0)
    if selected_aggregation == "first":
        return vectors[0]
    return vectors.mean(axis=0)


def prepare_code(code, preprocess_mode="none", code_language=None):
    return preprocess_code(code, mode=preprocess_mode, language=code_language)


def _should_use_chunking(chunking_method):
    return normalize_chunking_method(chunking_method) != "none"


def _stable_token_hash(tokens):
    payload = "\x1f".join(tokens).encode("utf-8", errors="ignore")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def tokenize_for_lexical_matching(code, lexical_tokenizer="raw", code_language=None):
    selected = normalize_lexical_tokenizer(lexical_tokenizer)
    if selected == "parser":
        return parser_tokenize_for_code_metrics(code, code_language)
    if selected == "raw-v2":
        return _RAW_V2_TOKEN_RE.findall(code or "")
    tokens = tokenize_for_code_metrics(code)
    if not tokens and (code or "").strip():
        warnings.warn(
            "The raw lexical tokenizer produced no tokens for nonblank input. "
            "Two empty streams score 1.0. Use lexical_tokenizer='raw-v2' for Unicode identifiers.",
            RuntimeWarning,
            stacklevel=2,
        )
    return tokens


def _winnowing_fingerprints(tokens, kgram_size=5, window_size=4):
    if not tokens:
        return set()

    effective_kgram_size = min(max(1, int(kgram_size)), len(tokens))
    hashes = [
        _stable_token_hash(tokens[index : index + effective_kgram_size])
        for index in range(len(tokens) - effective_kgram_size + 1)
    ]
    if not hashes:
        return set()

    effective_window_size = min(max(1, int(window_size)), len(hashes))
    selected = {}
    for start in range(len(hashes) - effective_window_size + 1):
        current_window = hashes[start : start + effective_window_size]
        minimum_hash = min(current_window)
        relative_index = max(
            offset for offset, value in enumerate(current_window) if value == minimum_hash
        )
        absolute_index = start + relative_index
        selected[absolute_index] = minimum_hash
    if not selected:
        selected[0] = min(hashes)
    return set(selected.values())


def winnowing_similarity_from_tokens(tokens1, tokens2, kgram_size=5, window_size=4):
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0

    fingerprints1 = _winnowing_fingerprints(
        tokens1,
        kgram_size=kgram_size,
        window_size=window_size,
    )
    fingerprints2 = _winnowing_fingerprints(
        tokens2,
        kgram_size=kgram_size,
        window_size=window_size,
    )
    return _winnowing_similarity_from_fingerprints(fingerprints1, fingerprints2)


def _winnowing_similarity_from_fingerprints(fingerprints1, fingerprints2):
    union = fingerprints1 | fingerprints2
    if not union:
        return 1.0
    return len(fingerprints1 & fingerprints2) / float(len(union))


def _ranges_overlap(start1, length1, start2, length2):
    end1 = start1 + length1
    end2 = start2 + length2
    return start1 < end2 and start2 < end1


def gst_similarity_from_tokens(tokens1, tokens2, min_match_length=5):
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0

    effective_min_match_length = min(
        max(1, int(min_match_length)),
        min(len(tokens1), len(tokens2)),
    )
    marked1 = [False] * len(tokens1)
    marked2 = [False] * len(tokens2)
    covered_tokens = 0
    total_tokens = float(len(tokens1) + len(tokens2))
    index_length = min(effective_min_match_length, 8)

    # Repeatedly extract the longest non-overlapping matching tiles, then score
    # the proportion of both token streams that the tiles cover.
    while True:
        best_length = effective_min_match_length - 1
        matches = []
        # Every eligible tile starts with this exact, unmarked token prefix.
        # Indexing the whole window avoids extending every occurrence of common
        # punctuation. Tuple equality verifies hash collisions, and ascending
        # positions retain the existing deterministic tie-breaking behavior.
        # Cap prefix storage so very large configured minimum lengths cannot
        # create quadratic-sized tuples; extension still verifies the full tile.
        positions_by_window = {}
        for index in range(len(tokens2) - effective_min_match_length + 1):
            end = index + index_length
            if not any(marked2[index:end]):
                window = tuple(tokens2[index:end])
                positions_by_window.setdefault(window, []).append(index)

        for index1 in range(len(tokens1) - effective_min_match_length + 1):
            if len(tokens1) - index1 < best_length:
                break
            end = index1 + index_length
            if any(marked1[index1:end]):
                continue
            window = tuple(tokens1[index1:end])
            for index2 in positions_by_window.get(window, ()):
                if len(tokens2) - index2 < best_length:
                    continue
                length = index_length
                while index1 + length < len(tokens1) and index2 + length < len(tokens2):
                    if marked1[index1 + length] or marked2[index2 + length]:
                        break
                    if tokens1[index1 + length] != tokens2[index2 + length]:
                        break
                    length += 1

                if length < effective_min_match_length:
                    continue
                if length > best_length:
                    best_length = length
                    matches = [(index1, index2, length)]
                elif length == best_length:
                    matches.append((index1, index2, length))

        if best_length < effective_min_match_length or not matches:
            return (2.0 * covered_tokens) / total_tokens

        accepted_matches = []
        for index1, index2, length in sorted(matches, key=lambda item: (-item[2], item[0], item[1])):
            if any(marked1[index1 + offset] or marked2[index2 + offset] for offset in range(length)):
                continue
            if any(
                _ranges_overlap(index1, length, existing1, existing_length)
                or _ranges_overlap(index2, length, existing2, existing_length)
                for existing1, existing2, existing_length in accepted_matches
            ):
                continue
            accepted_matches.append((index1, index2, length))

        if not accepted_matches:
            return (2.0 * covered_tokens) / total_tokens

        for index1, index2, length in accepted_matches:
            for offset in range(length):
                marked1[index1 + offset] = True
                marked2[index2 + offset] = True
            covered_tokens += length


def build_document_embeddings(
    model,
    codes,
    chunking_method="none",
    chunk_size=200,
    chunk_overlap=0,
    max_chunks=0,
    chunk_aggregation="mean",
    chunk_language="text",
    chunker_options=None,
    vector_backend="sentence_transformers",
    static_vector_dim=256,
    static_vector_lowercase=True,
    pooling_method="mean",
    is_query=False,
):
    if not codes:
        return []

    chunking_method = normalize_chunking_method(chunking_method)
    chunk_aggregation = normalize_chunk_aggregation(chunk_aggregation)
    backend = normalize_vector_backend_name(vector_backend)
    if backend == "static_hash":
        if not _should_use_chunking(chunking_method):
            return build_static_hash_vectors(
                codes,
                dim=static_vector_dim,
                lowercase=static_vector_lowercase,
            )
        embeddings = []
        for code in codes:
            chunks = chunk_text(
                code,
                method=chunking_method,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                max_chunks=max_chunks,
                chunk_language=chunk_language,
                chunker_options=chunker_options,
            )
            vectors = build_static_hash_vectors(
                chunks,
                dim=static_vector_dim,
                lowercase=static_vector_lowercase,
            )
            embeddings.append(
                aggregate_chunk_embeddings(
                    vectors,
                    chunk_aggregation=chunk_aggregation,
                )
            )
        return embeddings
    if backend == "model2vec" and model is None:
        raise ValueError(
            "vector_backend='model2vec' requires a loaded Model2Vec model. "
            "Use vector_backend='static_hash' for dependency-free static hashing."
        )

    if backend_is_multivector(backend):
        return build_multivector_embeddings(
            model,
            codes,
            chunking_method=chunking_method,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            chunk_language=chunk_language,
            chunker_options=chunker_options,
            is_query=is_query,
        )

    if backend == "sentence_transformers" and model is not None:
        model = configure_sentence_transformer_pooling(model, pooling_method=pooling_method)

    if not _should_use_chunking(chunking_method):
        return encode_single_vectors(
            model,
            codes,
            vector_backend=backend,
            static_vector_dim=static_vector_dim,
            static_vector_lowercase=static_vector_lowercase,
        )

    chunk_vectors = build_chunked_single_vectors(
        model,
        codes,
        chunking_method=chunking_method,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_chunks=max_chunks,
        chunk_language=chunk_language,
        chunker_options=chunker_options,
    )
    return [
        aggregate_chunk_embeddings(item, chunk_aggregation=chunk_aggregation)
        for item in chunk_vectors
    ]


def build_feature_scores(
    code1,
    code2,
    embedding1,
    embedding2,
    code_metric_score=0.0,
    vector_backend="sentence_transformers",
    multivector_bidirectional=False,
    extra_feature_scores=None,
    similarity_function="cosine",
    levenshtein_weights=(1, 1, 1),
    jaro_winkler_prefix_weight=0.1,
    winnowing_kgram=5,
    winnowing_window=4,
    gst_min_match_length=5,
    lexical_tokenizer="raw",
    code_language=None,
    active_features=None,
    normalize_semantic_scores=False,
    precomputed_semantic_score=None,
):
    requested_features = None
    if active_features is not None:
        requested_features = {str(name) for name in active_features}

    supplied_scores = {
        str(name): float(value) for name, value in (extra_feature_scores or {}).items()
    }

    def needs_feature(name):
        return (
            requested_features is None or name in requested_features
        ) and name not in supplied_scores

    needs_token_features = needs_feature("winnowing") or needs_feature("gst")
    lexical_tokens1 = None
    lexical_tokens2 = None
    if needs_token_features:
        lexical_tokens1 = tokenize_for_lexical_matching(
            code1,
            lexical_tokenizer=lexical_tokenizer,
            code_language=code_language,
        )
        lexical_tokens2 = tokenize_for_lexical_matching(
            code2,
            lexical_tokenizer=lexical_tokenizer,
            code_language=code_language,
        )

    semantic_score = 0.0
    if (
        needs_feature("semantic")
        and embedding1 is not None
        and embedding2 is not None
    ):
        semantic_score = (
            float(precomputed_semantic_score)
            if precomputed_semantic_score is not None
            else semantic_similarity(
                embedding1,
                embedding2,
                vector_backend=vector_backend,
                multivector_bidirectional=multivector_bidirectional,
                similarity_function=similarity_function,
                normalize_semantic_scores=normalize_semantic_scores,
            )
        )

    feature_scores = {
        "semantic": semantic_score,
        "levenshtein": 0.0,
        "jaro_winkler": 0.0,
        "winnowing": (
            winnowing_similarity_from_tokens(
                lexical_tokens1,
                lexical_tokens2,
                kgram_size=winnowing_kgram,
                window_size=winnowing_window,
            )
            if needs_feature("winnowing")
            else 0.0
        ),
        "gst": (
            gst_similarity_from_tokens(
                lexical_tokens1,
                lexical_tokens2,
                min_match_length=gst_min_match_length,
            )
            if needs_feature("gst")
            else 0.0
        ),
        "code_metric": float(code_metric_score),
    }
    # Preserve the helper's original work when callers omit active_features.
    # Additional string metrics are opt-in, including expensive partial scorers.
    lexical_features = ("levenshtein", "jaro_winkler") if requested_features is None else (
        name for name in available_lexical_metrics() if name in requested_features
    )
    for name in lexical_features:
        if needs_feature(name):
            feature_scores[name] = score_lexical_metric(
                name,
                code1,
                code2,
                levenshtein_weights=levenshtein_weights,
                jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
            )
    feature_scores.update(supplied_scores)
    return feature_scores


def combined_similarity_from_embeddings(
    code1,
    code2,
    embedding1,
    embedding2,
    feature_weights,
    code_metric_score=0.0,
    vector_backend="sentence_transformers",
    multivector_bidirectional=False,
    extra_feature_scores=None,
    similarity_function="cosine",
    levenshtein_weights=(1, 1, 1),
    jaro_winkler_prefix_weight=0.1,
    winnowing_kgram=5,
    winnowing_window=4,
    gst_min_match_length=5,
    lexical_tokenizer="raw",
    code_language=None,
    normalize_semantic_scores=False,
    precomputed_semantic_score=None,
):
    validate_semantic_score_scale_options(
        feature_weights,
        vector_backend,
        similarity_function,
        normalize_semantic_scores=normalize_semantic_scores,
    )
    active_features = {
        name for name, value in (feature_weights or {}).items() if float(value) > 0.0
    }
    feature_scores = build_feature_scores(
        code1,
        code2,
        embedding1,
        embedding2,
        code_metric_score=code_metric_score,
        vector_backend=vector_backend,
        multivector_bidirectional=multivector_bidirectional,
        extra_feature_scores=extra_feature_scores,
        similarity_function=similarity_function,
        levenshtein_weights=levenshtein_weights,
        jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
        winnowing_kgram=winnowing_kgram,
        winnowing_window=winnowing_window,
        gst_min_match_length=gst_min_match_length,
        lexical_tokenizer=lexical_tokenizer,
        code_language=code_language,
        active_features=active_features,
        normalize_semantic_scores=normalize_semantic_scores,
        precomputed_semantic_score=precomputed_semantic_score,
    )
    return combine_weighted_scores(feature_scores, feature_weights)


def rank_code_pairs(
    codes,
    embeddings,
    feature_weights,
    code_metric="none",
    code_language="java",
    code_metric_bidirectional=False,
    codebleu_component_weights=None,
    crystalbleu_context=None,
    crystalbleu_max_order=4,
    crystalbleu_trivial_ngram_count=50,
    ruby_context=None,
    ruby_max_order=4,
    ruby_epsilon=1e-12,
    ruby_mode="auto",
    ruby_tokenizer="tranx",
    ruby_denominator="max",
    ruby_graph_timeout_seconds=1.0,
    ruby_graph_use_edge_cost=True,
    ruby_graph_include_leaf_edges=True,
    ruby_tree_max_nodes=180,
    ruby_tree_max_depth=10,
    ruby_tree_max_children=8,
    tsed_context=None,
    tsed_delete_cost=1.0,
    tsed_insert_cost=1.0,
    tsed_rename_cost=1.0,
    tsed_max_nodes=180,
    tsed_max_depth=10,
    tsed_max_children=8,
    codebertscore_context=None,
    codebertscore_model="microsoft/codebert-base",
    codebertscore_num_layers=None,
    codebertscore_batch_size=16,
    codebertscore_max_length=0,
    codebertscore_device="auto",
    codebertscore_lang=None,
    codebertscore_idf=False,
    codebertscore_rescale_with_baseline=False,
    codebertscore_use_fast_tokenizer=False,
    codebertscore_nthreads=4,
    codebertscore_verbose=False,
    vector_backend="sentence_transformers",
    multivector_bidirectional=False,
    similarity_function="cosine",
    levenshtein_weights=(1, 1, 1),
    jaro_winkler_prefix_weight=0.1,
    winnowing_kgram=5,
    winnowing_window=4,
    gst_min_match_length=5,
    lexical_tokenizer="raw",
    normalize_semantic_scores=False,
    progress=False,
    progress_callback=None,
):
    validate_embedding_count(embeddings, len(codes))
    results = []
    code_metric_name = (code_metric or "none").strip().lower()
    use_code_metric = code_metric_name not in ("none", "") and feature_weights.get("code_metric", 0.0) > 0.0
    pairs = combinations(range(len(codes)), 2)
    pair_count = len(codes) * (len(codes) - 1) // 2
    use_winnowing = float(feature_weights.get("winnowing", 0.0)) > 0.0
    use_gst = float(feature_weights.get("gst", 0.0)) > 0.0
    lexical_tokens = None
    winnowing_fingerprints = None
    if pair_count and (use_winnowing or use_gst):
        lexical_tokens = [
            tokenize_for_lexical_matching(
                code,
                lexical_tokenizer=lexical_tokenizer,
                code_language=code_language,
            )
            for code in codes
        ]
        if use_winnowing:
            winnowing_fingerprints = [
                _winnowing_fingerprints(
                    tokens,
                    kgram_size=winnowing_kgram,
                    window_size=winnowing_window,
                )
                for tokens in lexical_tokens
            ]
    semantic_score_matrix = None
    if (
        backend_is_multivector(vector_backend)
        and float(feature_weights.get("semantic", 0.0)) > 0.0
    ):
        semantic_score_matrix = multivector_similarity_matrix(
            embeddings,
            bidirectional=multivector_bidirectional,
        )

    pair_iter = progress_iter(
        pairs,
        total=pair_count,
        desc="Compare pairs",
        unit="pair",
        progress=progress,
        progress_callback=progress_callback,
        stage="compare_pairs",
    )
    for i, j in pair_iter:
        lexical_scores = {}
        if use_winnowing:
            lexical_scores["winnowing"] = _winnowing_similarity_from_fingerprints(
                winnowing_fingerprints[i], winnowing_fingerprints[j]
            )
        if use_gst:
            lexical_scores["gst"] = gst_similarity_from_tokens(
                lexical_tokens[i],
                lexical_tokens[j],
                min_match_length=gst_min_match_length,
            )
        code_metric_score = 0.0
        if use_code_metric:
            code_metric_score = score_code_metric_pair(
                codes[i],
                codes[j],
                metric_name=code_metric,
                language=code_language,
                bidirectional=code_metric_bidirectional,
                component_weights=codebleu_component_weights,
                crystalbleu_context=crystalbleu_context,
                reference_index=i,
                prediction_index=j,
                crystalbleu_max_order=crystalbleu_max_order,
                crystalbleu_trivial_ngram_count=crystalbleu_trivial_ngram_count,
                ruby_context=ruby_context,
                ruby_max_order=ruby_max_order,
                ruby_epsilon=ruby_epsilon,
                ruby_mode=ruby_mode,
                ruby_tokenizer=ruby_tokenizer,
                ruby_denominator=ruby_denominator,
                ruby_graph_timeout_seconds=ruby_graph_timeout_seconds,
                ruby_graph_use_edge_cost=ruby_graph_use_edge_cost,
                ruby_graph_include_leaf_edges=ruby_graph_include_leaf_edges,
                ruby_tree_max_nodes=ruby_tree_max_nodes,
                ruby_tree_max_depth=ruby_tree_max_depth,
                ruby_tree_max_children=ruby_tree_max_children,
                tsed_context=tsed_context,
                tsed_delete_cost=tsed_delete_cost,
                tsed_insert_cost=tsed_insert_cost,
                tsed_rename_cost=tsed_rename_cost,
                tsed_max_nodes=tsed_max_nodes,
                tsed_max_depth=tsed_max_depth,
                tsed_max_children=tsed_max_children,
                codebertscore_context=codebertscore_context,
                codebertscore_model=codebertscore_model,
                codebertscore_num_layers=codebertscore_num_layers,
                codebertscore_batch_size=codebertscore_batch_size,
                codebertscore_max_length=codebertscore_max_length,
                codebertscore_device=codebertscore_device,
                codebertscore_lang=codebertscore_lang,
                codebertscore_idf=codebertscore_idf,
                codebertscore_rescale_with_baseline=codebertscore_rescale_with_baseline,
                codebertscore_use_fast_tokenizer=codebertscore_use_fast_tokenizer,
                codebertscore_nthreads=codebertscore_nthreads,
                codebertscore_verbose=codebertscore_verbose,
            )
        score = combined_similarity_from_embeddings(
            codes[i],
            codes[j],
            embeddings[i],
            embeddings[j],
            feature_weights,
            code_metric_score=code_metric_score,
            vector_backend=vector_backend,
            multivector_bidirectional=multivector_bidirectional,
            extra_feature_scores=lexical_scores,
            similarity_function=similarity_function,
            levenshtein_weights=levenshtein_weights,
            jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
            winnowing_kgram=winnowing_kgram,
            winnowing_window=winnowing_window,
            gst_min_match_length=gst_min_match_length,
            lexical_tokenizer=lexical_tokenizer,
            code_language=code_language,
            normalize_semantic_scores=normalize_semantic_scores,
            precomputed_semantic_score=(
                semantic_score_matrix[i, j]
                if semantic_score_matrix is not None
                else None
            ),
        )
        results.append((score, i, j))
    return sorted(results, reverse=True)


def get_sim_list(
    zipped_file,
    model_name=DEFAULT_MODEL_NAME,
    threshold=0.0,
    number_results=10,
    preprocess_mode="none",
    chunking_method="none",
    chunk_size=200,
    chunk_overlap=0,
    max_chunks=0,
    chunk_aggregation="mean",
    chunk_language="text",
    chunker_options=None,
    code_metric="none",
    code_metric_weight=0.0,
    code_language="java",
    code_metric_bidirectional=False,
    codebleu_component_weights=None,
    crystalbleu_max_order=4,
    crystalbleu_trivial_ngram_count=50,
    ruby_max_order=4,
    ruby_epsilon=1e-12,
    ruby_mode="auto",
    ruby_tokenizer="tranx",
    ruby_denominator="max",
    ruby_graph_timeout_seconds=1.0,
    ruby_graph_use_edge_cost=True,
    ruby_graph_include_leaf_edges=True,
    ruby_tree_max_nodes=180,
    ruby_tree_max_depth=10,
    ruby_tree_max_children=8,
    tsed_delete_cost=1.0,
    tsed_insert_cost=1.0,
    tsed_rename_cost=1.0,
    tsed_max_nodes=180,
    tsed_max_depth=10,
    tsed_max_children=8,
    codebertscore_model="microsoft/codebert-base",
    codebertscore_num_layers=None,
    codebertscore_batch_size=16,
    codebertscore_max_length=0,
    codebertscore_device="auto",
    codebertscore_lang=None,
    codebertscore_idf=False,
    codebertscore_rescale_with_baseline=False,
    codebertscore_use_fast_tokenizer=False,
    codebertscore_nthreads=4,
    codebertscore_verbose=False,
    vector_backend="auto",
    similarity_function="cosine",
    static_vector_dim=256,
    static_vector_lowercase=True,
    pooling_method="mean",
    multivector_bidirectional=False,
    device="auto",
    feature_weights=None,
    max_token_length=None,
    levenshtein_weights=None,
    jaro_winkler_prefix_weight=0.1,
    winnowing_kgram=5,
    winnowing_window=4,
    gst_min_match_length=5,
    lexical_tokenizer="raw",
    normalize_semantic_scores=False,
    progress=False,
    progress_callback=None,
    archive_max_members=DEFAULT_ARCHIVE_MAX_MEMBERS,
    archive_max_member_bytes=DEFAULT_ARCHIVE_MAX_MEMBER_BYTES,
    archive_max_total_bytes=DEFAULT_ARCHIVE_MAX_TOTAL_BYTES,
    archive_max_compression_ratio=DEFAULT_ARCHIVE_MAX_COMPRESSION_RATIO,
):
    """Rank source pairs, enforcing configurable limits when the source is ZIP.

    The four ``archive_max_*`` keyword arguments cap member count, expanded
    member bytes, total expanded bytes, and compression ratio. Passing ``None``
    disables the corresponding limit.
    """
    start_time = perf_counter()
    chunking_method = normalize_chunking_method(chunking_method)
    chunk_aggregation = normalize_chunk_aggregation(chunk_aggregation)
    threshold = _finite_numeric_option("threshold", threshold)
    result_count = _positive_integer_option("number_results", number_results)
    code_metric_weight, component_weights = validate_code_metric_options(
        code_metric_weight,
        codebleu_component_weights,
    )
    levenshtein_weights, jaro_winkler_prefix_weight = validate_edit_distance_options(
        levenshtein_weights,
        jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
    )
    winnowing_kgram, winnowing_window, gst_min_match_length = validate_lexical_baseline_options(
        winnowing_kgram=winnowing_kgram,
        winnowing_window=winnowing_window,
        gst_min_match_length=gst_min_match_length,
    )
    lexical_tokenizer = normalize_lexical_tokenizer(lexical_tokenizer)
    model_info = None
    resolved_feature_weights = resolve_feature_weights(
        feature_weights=feature_weights,
        code_metric_weight=code_metric_weight,
    )
    validate_active_code_metric_weight(code_metric, resolved_feature_weights)
    use_semantic = resolved_feature_weights.get("semantic", 0.0) > 0.0
    file_names, raw_codes = extract_and_read_source(
        zipped_file,
        archive_max_members=archive_max_members,
        archive_max_member_bytes=archive_max_member_bytes,
        archive_max_total_bytes=archive_max_total_bytes,
        archive_max_compression_ratio=archive_max_compression_ratio,
    )
    if use_semantic and (vector_backend or "auto").strip().lower() in ("", "auto"):
        model_info = load_hf_model_info(model_name or DEFAULT_MODEL_NAME)
    vector_backend, static_vector_dim = validate_vector_options(
        vector_backend,
        static_vector_dim,
        model_name=model_name,
        model_info=model_info,
    )
    selected_similarity = normalize_similarity_function_name(similarity_function)
    selected_pooling = normalize_pooling_method_name(pooling_method)
    normalize_semantic_scores = bool(normalize_semantic_scores)
    validate_semantic_score_scale_options(
        resolved_feature_weights,
        vector_backend,
        selected_similarity,
        normalize_semantic_scores=normalize_semantic_scores,
    )
    source_iter = progress_iter(
        raw_codes,
        total=len(raw_codes),
        desc="Prepare files",
        unit="file",
        progress=progress,
        progress_callback=progress_callback,
        stage="prepare_files",
    )
    codes = [
        prepare_code(code, preprocess_mode=preprocess_mode, code_language=code_language)
        for code in source_iter
    ]
    if use_semantic:
        emit_progress(progress_callback, "build_embeddings", 0, 1, message="Build embeddings")
        model = load_backend_model(
            model_name,
            vector_backend=vector_backend,
            device=device,
            similarity_function=selected_similarity,
            pooling_method=selected_pooling,
            max_token_length=max_token_length,
        )
        embeddings = build_document_embeddings(
            model,
            codes,
            chunking_method=chunking_method,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            chunk_aggregation=chunk_aggregation,
            chunk_language=chunk_language,
            chunker_options=chunker_options,
            vector_backend=vector_backend,
            static_vector_dim=static_vector_dim,
            static_vector_lowercase=static_vector_lowercase,
            pooling_method=selected_pooling,
        )
        emit_progress(progress_callback, "build_embeddings", 1, 1, message="Build embeddings")
    else:
        embeddings = [None] * len(codes)
    code_metric_name = (code_metric or "none").strip().lower()
    use_code_metric = code_metric_name not in ("none", "") and resolved_feature_weights.get("code_metric", 0.0) > 0.0
    crystalbleu_context = None
    ruby_context = None
    tsed_context = None
    codebertscore_context = None
    if use_code_metric and code_metric_name == "crystalbleu":
        crystalbleu_context = prepare_crystalbleu_context(
            codes,
            max_order=crystalbleu_max_order,
            trivial_ngram_count=crystalbleu_trivial_ngram_count,
        )
    if use_code_metric and code_metric_name == "ruby":
        ruby_context = prepare_ruby_context(
            codes,
            language=code_language,
            max_order=ruby_max_order,
            tokenizer=ruby_tokenizer,
            tree_max_nodes=ruby_tree_max_nodes,
            tree_max_depth=ruby_tree_max_depth,
            tree_max_children=ruby_tree_max_children,
            graph_include_leaf_edges=ruby_graph_include_leaf_edges,
            mode=ruby_mode,
        )
    if use_code_metric and code_metric_name == "tsed":
        tsed_context = prepare_tsed_context(
            codes,
            language=code_language,
            max_nodes=tsed_max_nodes,
            max_depth=tsed_max_depth,
            max_children=tsed_max_children,
        )
    if use_code_metric and code_metric_name == "codebertscore":
        codebertscore_context = prepare_codebertscore_context(codes)
    code_pairs = rank_code_pairs(
        codes,
        embeddings,
        resolved_feature_weights,
        code_metric=code_metric,
        code_language=code_language,
        code_metric_bidirectional=code_metric_bidirectional,
        codebleu_component_weights=component_weights,
        crystalbleu_context=crystalbleu_context,
        crystalbleu_max_order=crystalbleu_max_order,
        crystalbleu_trivial_ngram_count=crystalbleu_trivial_ngram_count,
        ruby_context=ruby_context,
        ruby_max_order=ruby_max_order,
        ruby_epsilon=ruby_epsilon,
        ruby_mode=ruby_mode,
        ruby_tokenizer=ruby_tokenizer,
        ruby_denominator=ruby_denominator,
        ruby_graph_timeout_seconds=ruby_graph_timeout_seconds,
        ruby_graph_use_edge_cost=ruby_graph_use_edge_cost,
        ruby_graph_include_leaf_edges=ruby_graph_include_leaf_edges,
        ruby_tree_max_nodes=ruby_tree_max_nodes,
        ruby_tree_max_depth=ruby_tree_max_depth,
        ruby_tree_max_children=ruby_tree_max_children,
        tsed_context=tsed_context,
        tsed_delete_cost=tsed_delete_cost,
        tsed_insert_cost=tsed_insert_cost,
        tsed_rename_cost=tsed_rename_cost,
        tsed_max_nodes=tsed_max_nodes,
        tsed_max_depth=tsed_max_depth,
        tsed_max_children=tsed_max_children,
        codebertscore_context=codebertscore_context,
        codebertscore_model=codebertscore_model,
        codebertscore_num_layers=codebertscore_num_layers,
        codebertscore_batch_size=codebertscore_batch_size,
        codebertscore_max_length=codebertscore_max_length,
        codebertscore_device=codebertscore_device,
        codebertscore_lang=codebertscore_lang,
        codebertscore_idf=codebertscore_idf,
        codebertscore_rescale_with_baseline=codebertscore_rescale_with_baseline,
        codebertscore_use_fast_tokenizer=codebertscore_use_fast_tokenizer,
        codebertscore_nthreads=codebertscore_nthreads,
        codebertscore_verbose=codebertscore_verbose,
        vector_backend=vector_backend,
        multivector_bidirectional=multivector_bidirectional,
        similarity_function=selected_similarity,
        levenshtein_weights=levenshtein_weights,
        jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
        winnowing_kgram=winnowing_kgram,
        winnowing_window=winnowing_window,
        gst_min_match_length=gst_min_match_length,
        lexical_tokenizer=lexical_tokenizer,
        normalize_semantic_scores=normalize_semantic_scores,
        progress=progress,
        progress_callback=progress_callback,
    )

    pairs_results = [
        {
            "file_name_1": file_names[i],
            "file_name_2": file_names[j],
            "similarity_score": round(score, 4),
        }
        for score, i, j in code_pairs
        if score >= threshold
    ]

    similarity_df = pd.DataFrame(pairs_results, columns=RESULT_COLUMNS)
    result = similarity_df.head(result_count)
    return attach_run_metadata(
        result,
        elapsed_seconds=elapsed_seconds_since(start_time),
        feature_weights=resolved_feature_weights,
        vector_backend=vector_backend,
        code_metric=(code_metric or "none").strip().lower() or "none",
        chunking_method=(chunking_method or "none").strip().lower() or "none",
        lexical_tokenizer=lexical_tokenizer,
    )


def calculate_similarity(
    code1,
    code2,
    model_name=DEFAULT_MODEL_NAME,
    preprocess_mode="none",
    chunking_method="none",
    chunk_size=200,
    chunk_overlap=0,
    max_chunks=0,
    chunk_aggregation="mean",
    chunk_language="text",
    chunker_options=None,
    code_metric="none",
    code_metric_weight=0.0,
    code_language="java",
    code_metric_bidirectional=False,
    codebleu_component_weights=None,
    crystalbleu_max_order=4,
    crystalbleu_trivial_ngram_count=50,
    ruby_max_order=4,
    ruby_epsilon=1e-12,
    ruby_mode="auto",
    ruby_tokenizer="tranx",
    ruby_denominator="max",
    ruby_graph_timeout_seconds=1.0,
    ruby_graph_use_edge_cost=True,
    ruby_graph_include_leaf_edges=True,
    ruby_tree_max_nodes=180,
    ruby_tree_max_depth=10,
    ruby_tree_max_children=8,
    tsed_delete_cost=1.0,
    tsed_insert_cost=1.0,
    tsed_rename_cost=1.0,
    tsed_max_nodes=180,
    tsed_max_depth=10,
    tsed_max_children=8,
    codebertscore_model="microsoft/codebert-base",
    codebertscore_num_layers=None,
    codebertscore_batch_size=16,
    codebertscore_max_length=0,
    codebertscore_device="auto",
    codebertscore_lang=None,
    codebertscore_idf=False,
    codebertscore_rescale_with_baseline=False,
    codebertscore_use_fast_tokenizer=False,
    codebertscore_nthreads=4,
    codebertscore_verbose=False,
    vector_backend="auto",
    similarity_function="cosine",
    static_vector_dim=256,
    static_vector_lowercase=True,
    pooling_method="mean",
    multivector_bidirectional=False,
    device="auto",
    feature_weights=None,
    max_token_length=None,
    levenshtein_weights=None,
    jaro_winkler_prefix_weight=0.1,
    winnowing_kgram=5,
    winnowing_window=4,
    gst_min_match_length=5,
    lexical_tokenizer="raw",
    normalize_semantic_scores=False,
    progress=False,
    progress_callback=None,
):
    chunking_method = normalize_chunking_method(chunking_method)
    chunk_aggregation = normalize_chunk_aggregation(chunk_aggregation)
    code_metric_weight, component_weights = validate_code_metric_options(
        code_metric_weight,
        codebleu_component_weights,
    )
    levenshtein_weights, jaro_winkler_prefix_weight = validate_edit_distance_options(
        levenshtein_weights,
        jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
    )
    winnowing_kgram, winnowing_window, gst_min_match_length = validate_lexical_baseline_options(
        winnowing_kgram=winnowing_kgram,
        winnowing_window=winnowing_window,
        gst_min_match_length=gst_min_match_length,
    )
    lexical_tokenizer = normalize_lexical_tokenizer(lexical_tokenizer)
    model_info = None
    resolved_feature_weights = resolve_feature_weights(
        feature_weights=feature_weights,
        code_metric_weight=code_metric_weight,
    )
    validate_active_code_metric_weight(code_metric, resolved_feature_weights)
    use_semantic = resolved_feature_weights.get("semantic", 0.0) > 0.0
    if use_semantic and (vector_backend or "auto").strip().lower() in ("", "auto"):
        model_info = load_hf_model_info(model_name or DEFAULT_MODEL_NAME)
    vector_backend, static_vector_dim = validate_vector_options(
        vector_backend,
        static_vector_dim,
        model_name=model_name,
        model_info=model_info,
    )
    selected_similarity = normalize_similarity_function_name(similarity_function)
    selected_pooling = normalize_pooling_method_name(pooling_method)
    normalize_semantic_scores = bool(normalize_semantic_scores)
    validate_semantic_score_scale_options(
        resolved_feature_weights,
        vector_backend,
        selected_similarity,
        normalize_semantic_scores=normalize_semantic_scores,
    )
    prepared_codes = [
        prepare_code(code, preprocess_mode=preprocess_mode, code_language=code_language)
        for code in progress_iter(
            (code1, code2),
            total=2,
            desc="Prepare snippets",
            unit="snippet",
            progress=progress,
            progress_callback=progress_callback,
            stage="prepare_snippets",
        )
    ]
    prepared_code1, prepared_code2 = prepared_codes
    if use_semantic:
        emit_progress(progress_callback, "build_embeddings", 0, 1, message="Build embeddings")
        model = load_backend_model(
            model_name,
            vector_backend=vector_backend,
            device=device,
            similarity_function=selected_similarity,
            pooling_method=selected_pooling,
            max_token_length=max_token_length,
        )
        embeddings = build_document_embeddings(
            model,
            [prepared_code1, prepared_code2],
            chunking_method=chunking_method,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            chunk_aggregation=chunk_aggregation,
            chunk_language=chunk_language,
            chunker_options=chunker_options,
            vector_backend=vector_backend,
            static_vector_dim=static_vector_dim,
            static_vector_lowercase=static_vector_lowercase,
            pooling_method=selected_pooling,
        )
        emit_progress(progress_callback, "build_embeddings", 1, 1, message="Build embeddings")
    else:
        embeddings = [None, None]
    code_metric_score = 0.0
    score = 0.0
    for _ in progress_iter(
        (None,),
        total=1,
        desc="Compare pair",
        unit="pair",
        progress=progress,
        progress_callback=progress_callback,
        stage="compare_pairs",
    ):
        if (code_metric or "none").strip().lower() not in ("none", "") and resolved_feature_weights.get("code_metric", 0.0) > 0.0:
            code_metric_score = score_code_metric_pair(
                prepared_code1,
                prepared_code2,
                metric_name=code_metric,
                language=code_language,
                bidirectional=code_metric_bidirectional,
                component_weights=component_weights,
                crystalbleu_max_order=crystalbleu_max_order,
                crystalbleu_trivial_ngram_count=crystalbleu_trivial_ngram_count,
                ruby_max_order=ruby_max_order,
                ruby_epsilon=ruby_epsilon,
                ruby_mode=ruby_mode,
                ruby_tokenizer=ruby_tokenizer,
                ruby_denominator=ruby_denominator,
                ruby_graph_timeout_seconds=ruby_graph_timeout_seconds,
                ruby_graph_use_edge_cost=ruby_graph_use_edge_cost,
                ruby_graph_include_leaf_edges=ruby_graph_include_leaf_edges,
                ruby_tree_max_nodes=ruby_tree_max_nodes,
                ruby_tree_max_depth=ruby_tree_max_depth,
                ruby_tree_max_children=ruby_tree_max_children,
                tsed_delete_cost=tsed_delete_cost,
                tsed_insert_cost=tsed_insert_cost,
                tsed_rename_cost=tsed_rename_cost,
                tsed_max_nodes=tsed_max_nodes,
                tsed_max_depth=tsed_max_depth,
                tsed_max_children=tsed_max_children,
                codebertscore_model=codebertscore_model,
                codebertscore_num_layers=codebertscore_num_layers,
                codebertscore_batch_size=codebertscore_batch_size,
                codebertscore_max_length=codebertscore_max_length,
                codebertscore_device=codebertscore_device,
                codebertscore_lang=codebertscore_lang,
                codebertscore_idf=codebertscore_idf,
                codebertscore_rescale_with_baseline=codebertscore_rescale_with_baseline,
                codebertscore_use_fast_tokenizer=codebertscore_use_fast_tokenizer,
                codebertscore_nthreads=codebertscore_nthreads,
                codebertscore_verbose=codebertscore_verbose,
            )
        score = combined_similarity_from_embeddings(
            prepared_code1,
            prepared_code2,
            embeddings[0],
            embeddings[1],
            resolved_feature_weights,
            code_metric_score=code_metric_score,
            vector_backend=vector_backend,
            multivector_bidirectional=multivector_bidirectional,
            similarity_function=selected_similarity,
            levenshtein_weights=levenshtein_weights,
            jaro_winkler_prefix_weight=jaro_winkler_prefix_weight,
            winnowing_kgram=winnowing_kgram,
            winnowing_window=winnowing_window,
            gst_min_match_length=gst_min_match_length,
            lexical_tokenizer=lexical_tokenizer,
            code_language=code_language,
            normalize_semantic_scores=normalize_semantic_scores,
        )
    return score
