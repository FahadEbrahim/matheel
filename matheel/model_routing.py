import re
from pathlib import Path
from threading import RLock

from .feature_weights import resolve_feature_weights


_BACKEND_ALIASES = {
    "auto": "auto",
    "transformer": "sentence_transformers",
    "sentence-transformers": "sentence_transformers",
    "sentence_transformer": "sentence_transformers",
    "sentence_transformers": "sentence_transformers",
    "sbert": "sentence_transformers",
    "model2vec": "model2vec",
    "static": "model2vec",
    "static_vector": "model2vec",
    "pylate": "multivector",
    "multivector": "multivector",
    "multi-vector": "multivector",
    "multi_vector": "multivector",
    "late-interaction": "multivector",
    "late_interaction": "multivector",
    "colbert": "multivector",
    "static_hash": "static_hash",
}
_PUBLIC_VECTOR_BACKENDS = ("auto", "sentence_transformers", "model2vec", "multivector")
_DEPRECATED_VECTOR_BACKENDS = ("static_hash",)
_HF_MODEL_INFO_CACHE = {}
_HF_MODEL_INFO_CACHE_LOCK = RLock()


def available_vector_backends(include_deprecated=False):
    if include_deprecated:
        return _PUBLIC_VECTOR_BACKENDS + _DEPRECATED_VECTOR_BACKENDS
    return _PUBLIC_VECTOR_BACKENDS


def normalize_vector_backend_name(name):
    key = str(name or "auto").strip().lower()
    normalized = _BACKEND_ALIASES.get(key)
    if normalized is None:
        supported = ", ".join(available_vector_backends())
        raise ValueError(f"Unsupported vector backend: {name}. Supported backends: {supported}")
    return normalized


def resolve_model_snapshot(options, revision, *, required=False, custom=False):
    """Bind a method's encoder to an immutable Hub snapshot for execution only."""
    if "model_revision" in options:
        raise ValueError("Specify model_revision at the algorithm level, outside similarity_options.")
    if revision is None and not required:
        return options
    weights = {} if custom else resolve_feature_weights(
        options.get("feature_weights"), options.get("code_metric_weight", 0.0)
    )
    backend = normalize_vector_backend_name(options.get("vector_backend")) if weights.get("semantic") else None
    if backend in (None, "static_hash"):
        if revision is not None:
            raise ValueError("model_revision requires a built-in semantic method with a Hub model.")
        return options
    if backend == "auto":
        raise ValueError("Pinned semantic methods require an explicit vector_backend so snapshot paths cannot change model routing.")
    model = options.get("model_name")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision) or not model or Path(str(model)).exists():
        raise ValueError("Embedding methods require a canonical model_name and immutable 40-character model_revision.")

    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(repo_id=model, revision=revision, local_files_only=True)
    except OSError:
        snapshot = snapshot_download(
            repo_id=model, revision=revision,
            ignore_patterns=["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.tflite"],
        )
    return {**options, "model_name": snapshot}


def load_hf_model_info(model_name):
    if not model_name:
        return None
    model_key = str(model_name).strip()
    with _HF_MODEL_INFO_CACHE_LOCK:
        if model_key in _HF_MODEL_INFO_CACHE:
            return _HF_MODEL_INFO_CACHE[model_key]
        try:
            from huggingface_hub import HfApi
        except ImportError:  # pragma: no cover - sentence-transformers usually installs this
            return None

        try:
            model_info = HfApi().model_info(model_key)
        except Exception:  # pragma: no cover - network and auth are environment-specific
            return None
        _HF_MODEL_INFO_CACHE[model_key] = model_info
        return model_info


def _library_name_from_info(model_info):
    if model_info is None:
        return ""
    return str(getattr(model_info, "library_name", "") or "").strip().lower()


def _tags_from_info(model_info):
    if model_info is None:
        return ()
    tags = getattr(model_info, "tags", None) or ()
    return tuple(str(tag).strip().lower() for tag in tags if str(tag).strip())


def _architectures_from_info(model_info):
    config = getattr(model_info, "config", None) or {}
    if not isinstance(config, dict):
        return ()
    architectures = config.get("architectures") or ()
    return tuple(str(name).strip().lower() for name in architectures if str(name).strip())


def infer_model_capabilities(model_name, model_info=None):
    library_name = _library_name_from_info(model_info)
    tags = _tags_from_info(model_info)
    architectures = _architectures_from_info(model_info)
    model_name_key = str(model_name or "").strip().lower()
    has_static_tag = "static-embeddings" in tags
    has_pylate_tag = "pylate" in tags
    has_colbert_tag = "colbert" in tags
    has_multivector_tag = any(tag in tags for tag in ("multi-vector", "multi_vector", "multivector"))
    has_colbert_architecture = any("colbert" in name for name in architectures)

    supports_multivector = (
        library_name in ("pylate",)
        or has_pylate_tag
        or has_colbert_tag
        or has_multivector_tag
        or has_colbert_architecture
        or "late-interaction" in tags
        or "pylate" in model_name_key
        or "colbert" in model_name_key
        or "lateon" in model_name_key
    )
    supports_static = (
        library_name in ("model2vec",)
        or "model2vec" in tags
        or has_static_tag
        or "model2vec" in model_name_key
        or "/m2v" in model_name_key
        or model_name_key.startswith("m2v-")
    )

    if library_name in ("model2vec",):
        preferred_backend = "model2vec"
    elif supports_multivector:
        preferred_backend = "multivector"
    elif library_name in ("sentence-transformers", "sentence_transformers"):
        preferred_backend = "sentence_transformers"
    elif any(tag in ("sentence-transformers", "feature-extraction", "sentence-similarity") for tag in tags):
        preferred_backend = "sentence_transformers"
    elif "model2vec" in tags:
        preferred_backend = "model2vec"
    elif "model2vec" in model_name_key or "/m2v" in model_name_key or model_name_key.startswith("m2v-"):
        preferred_backend = "model2vec"
    else:
        preferred_backend = "sentence_transformers"

    return {
        "preferred_backend": preferred_backend,
        "supports_static": bool(supports_static),
        "supports_multivector": bool(supports_multivector),
    }


def infer_model_backend(model_name, model_info=None):
    return infer_model_capabilities(model_name, model_info=model_info)["preferred_backend"]


def resolve_vector_backend(requested_backend, model_name=None, model_info=None):
    backend = normalize_vector_backend_name(requested_backend)
    if backend != "auto":
        return backend
    return infer_model_backend(model_name, model_info=model_info)


def backend_is_multivector(vector_backend):
    return normalize_vector_backend_name(vector_backend) == "multivector"
