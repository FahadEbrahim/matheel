"""Reproducible, bounded local runs for similarity and clone datasets."""

import csv
import gzip
import hashlib
import io
import json
import math
import platform
import re
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from . import __version__
from .calibration import _threshold_metrics
from .datasets import (
    _is_pair_dataset_root, _is_retrieval_dataset_root, adapt_pair_dataset, adapt_retrieval_dataset,
    get_dataset_entry, load_code_texts, load_pair_dataset, load_retrieval_dataset,
)
from .evaluation import score_pair_dataset
from .similarity_datasets import (
    SIMILCODE_CATEGORIES, SIMILCODE_CLONE_TYPES, SIMILCODE_LABEL_VIEWS, _SPLITS, _TASK_FIELDS,
    _poj_filenames, _similcode_language, _split_name, similcode_score_slices,
)

SIMILARITY_BENCHMARK_ADAPTERS = ("similcode_pair", "codexglue_bcb_pair", "poj104_retrieval", "xlcost_retrieval")
_PAIR_COLUMNS = {
    "codexglue_bcb_pair": ["left_id", "right_id", "label", "split"],
    "similcode_pair": [
        "left_id", "right_id", "label", "case_id", "language", "reference_group",
        "similarity_category", "clone_type", "expected_similarity_min", "expected_similarity_max",
    ],
}
_PUBLIC_ID = re.compile(r"\w[\w.:+-]*")
_TFIDF_OPTIONS = {
    "analyzer": "char", "ngram_range": (3, 5), "min_df": 1, "max_features": 50000,
    "lowercase": False, "norm": "l2", "sublinear_tf": True,
}


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normalized_content_sha256(dataset, task):
    manifest_names = ("pairs.csv",) if task == "pair" else ("queries.csv", "corpus.csv", "qrels.csv")
    names = sorted(["metadata.json", "files.csv", *manifest_names, *set(dataset.files["file_path"])])
    digest = hashlib.sha256()
    for name in names:
        digest.update(json.dumps([name, _hash(dataset.root / name)], ensure_ascii=True).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _check_ids(values, field):
    if any(not isinstance(value, str) or not _PUBLIC_ID.fullmatch(value) for value in values):
        raise ValueError(f"{field} must contain only public identifiers, without paths or source text.")


def _check_similcode(pairs, language, label_view):
    if label_view not in SIMILCODE_LABEL_VIEWS:
        raise ValueError("Unsupported SimilCode label_view.")
    languages = sorted(pairs["language"].unique())
    if not languages or not set(languages) <= {"java", "csharp"} or (language and languages != [language]):
        raise ValueError("SimilCode pairs do not match the requested language.")
    for column in ("case_id", "reference_group"):
        _check_ids(pairs[column], column)
    category, clone = pairs["similarity_category"], pairs["clone_type"]
    if not category.isin(SIMILCODE_CATEGORIES).all() or not clone.isin(SIMILCODE_CLONE_TYPES).all():
        raise ValueError("Invalid SimilCode similarity category or clone type.")
    if label_view == "copies_vs_independent" and clone.eq("unrelated").any():
        raise ValueError("Unrelated cases cannot appear in this SimilCode label_view.")
    positives = category.ne("different") if label_view == "related" else clone.ne("type4")
    if not pairs["label"].eq(positives).all():
        raise ValueError("SimilCode labels do not match the requested label_view.")
    low = pd.to_numeric(pairs["expected_similarity_min"], errors="coerce")
    high = pd.to_numeric(pairs["expected_similarity_max"], errors="coerce")
    if not ((0 <= low) & (low <= high) & (high <= 100)).all():
        raise ValueError("Invalid SimilCode expected similarity band.")
    return languages


def _source_hashes(metadata, required, optional=()):
    # Even keys can expose paths. Publish only the adapter's known filenames or partitions.
    hashes = metadata.get("source_files_sha256")
    if not isinstance(hashes, dict) or not set(required) <= hashes.keys():
        raise ValueError("Missing source_files_sha256 for the requested benchmark scope.")
    selected = {key: hashes[key] for key in (*required, *optional) if key in hashes}
    if any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in selected.values()):
        raise ValueError("Invalid source_files_sha256 digest.")
    return selected


def _task_metadata(dataset, adapter, options, name):
    """Validate task rows and return the canonical name, source hashes and scope fields."""
    metadata = dataset.metadata
    split = options.get("split")
    if adapter == "similcode_pair":
        languages = _check_similcode(dataset.pairs, options["language"], options["label_view"])
        hashes = _source_hashes(metadata, ("metadata.csv", "tipos_clon.csv"))
        return name, hashes, {"label_view": options["label_view"], "languages": languages}
    if adapter == "codexglue_bcb_pair":
        if not dataset.pairs["split"].eq(split).all():
            raise ValueError("CodeXGLUE pairs do not match the requested split.")
        hashes = _source_hashes(metadata, ("data.jsonl", f"{_SPLITS[split]}.txt"),
                                [f"{part}.txt" for part in _SPLITS.values()])
        return f"{name}_{split}", hashes, {}
    if adapter == "poj104_retrieval":
        hashes = _source_hashes(metadata, (), _poj_filenames(split))
        if len(hashes) != 1:
            raise ValueError("Expected one POJ-104 source digest for the requested split.")
        return f"{name}_{split}", hashes, {"input_format": next(iter(hashes)).rsplit(".", 1)[1]}

    source, target = options["source_language"], options["target_language"]
    if {source, target} != {"java", "python"} or metadata.get("exclude_self_matches", False) is not False:
        raise ValueError("Invalid XLCoST direction or self-exclusion policy.")
    for frame, language in ((dataset.queries, source), (dataset.corpus, target)):
        if "language" not in frame or not frame["language"].eq(language).all():
            raise ValueError("XLCoST rows do not match the requested language direction.")
    hashes = _source_hashes(metadata, (split,), _SPLITS)
    return f"{name}_{source}_{target}_{split}", hashes, {
        "source_language": source, "target_language": target,
        "languages": [source, target], "direction": f"{source}_to_{target}",
    }


def _public_counts(metadata, adapter, split):
    counts = {}
    field = {"similcode_pair": "complete_source_case_count", "codexglue_bcb_pair": "duplicate_ordered_pairs",
             "poj104_retrieval": "problem_count"}.get(adapter)
    if field and type(metadata.get(field)) is int and metadata[field] >= 0:
        counts[field] = metadata[field]
    if adapter in {"codexglue_bcb_pair", "poj104_retrieval"} and isinstance(metadata.get("official_split_dimensions"), bool):
        counts["official_split_dimensions"] = metadata["official_split_dimensions"]
    overlap = {"codexglue_bcb_pair": "shared_methods_by_partition",
               "xlcost_retrieval": "problem_overlap_by_partition"}.get(adapter)
    if overlap and isinstance(metadata.get(overlap), dict):
        counts[overlap] = {key: count for key, count in metadata[overlap].items()
                           if key in _SPLITS and key != split and type(count) is int and count >= 0}
    return counts


def _public_dataset_metadata(dataset, adapter, options):
    """Check the selected task before scoring and explicitly project its publishable fields."""
    metadata = dataset.metadata
    entry = get_dataset_entry(adapter.rsplit("_", 1)[0])
    scope = {"adapter": adapter, "task_type": entry.task_type, "dataset_kind": entry.dataset_kind,
             "languages": list(entry.languages), **_TASK_FIELDS[adapter]}
    split = options.get("split")
    if adapter != "similcode_pair":
        scope["split"] = split
    if "source_revision" in options:
        scope["source_revision"] = str(options["source_revision"])
    if adapter in _PAIR_COLUMNS:
        if not set(_PAIR_COLUMNS[adapter]) <= set(dataset.pairs):
            raise ValueError(f"Missing required {adapter} pair fields.")
        _check_ids(dataset.files["file_id"], "file_id")
    else:
        _check_ids(dataset.queries["query_id"], "query_id")
        _check_ids(dataset.corpus["document_id"], "document_id")

    name, hashes, task_fields = _task_metadata(dataset, adapter, options, entry.name)
    scope.update(task_fields)
    for field, expected in scope.items():
        actual = metadata.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"Prepared dataset does not match the requested {field}.")
    revision = metadata.get("source_revision")
    _check_ids([revision], "source_revision")
    scope.update(source_revision=revision, source_files_sha256=hashes)
    for field, value in (("name", name), ("license", entry.license), ("source_url", entry.source_url)):
        if metadata.get(field) == value:
            scope[field] = value
    scope.update(_public_counts(metadata, adapter, split))
    return scope


def _prepare_similarity_dataset(adapter, source, destination, options, expected_dataset_sha256=None):
    # Copying a normalized dataset through pandas can change its manifest bytes.
    if adapter in _PAIR_COLUMNS:
        normalized, adapt, load, task = _is_pair_dataset_root, adapt_pair_dataset, load_pair_dataset, "pair"
    else:
        normalized, adapt, load, task = _is_retrieval_dataset_root, adapt_retrieval_dataset, load_retrieval_dataset, "retrieval"
    if not normalized(source):
        source = adapt(source, adapter=adapter, destination=destination, adapter_options=options)
    dataset = load(source)
    if dataset.metadata.get("adapter") != adapter:
        raise ValueError(f"Prepared dataset does not declare the {adapter!r} adapter.")
    metadata = _public_dataset_metadata(dataset, adapter, options)
    fingerprint = _normalized_content_sha256(dataset, task)
    if expected_dataset_sha256 is not None and fingerprint != str(expected_dataset_sha256).lower():
        raise ValueError("Prepared dataset fingerprint does not match expected_dataset_sha256.")
    return dataset, metadata, fingerprint


@contextmanager
def _gzip_csv(path):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            yield text


def _pair_results(dataset, output, threshold, batch_size, is_similcode):
    texts = load_code_texts(dataset)
    counts = [0, 0, 0, 0]
    columns = _PAIR_COLUMNS[dataset.metadata["adapter"]]
    names = ["method", *columns, "similarity_score"]
    score_path = output / "scores.csv.gz"
    results = []
    with _gzip_csv(score_path) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(names)
        for start in range(0, len(dataset.pairs), batch_size):
            part = dataset.pairs.iloc[start:start + batch_size]
            for left, right, label, *details in part[columns].itertuples(index=False, name=None):
                score = Levenshtein.normalized_similarity(texts[left], texts[right])
                # The threshold is inclusive. Retain source pair ordering and release labels.
                counts[(0 if label else 1) if score >= threshold else (3 if label else 2)] += 1
                writer.writerow(("levenshtein", left, right, label, *details, score))
        results.append({"name": "levenshtein", "configuration": {"preprocess_mode": "raw", "weights": [1, 1, 1]},
                        "metrics": _threshold_metrics(threshold, *counts)})
        if is_similcode:
            other = score_pair_dataset(dataset, similarity_options={
                "feature_weights": {"winnowing": 1.0}, "preprocess_mode": "trimmed",
            })
            for row in other[names[1:]].itertuples(index=False, name=None):
                writer.writerow(("winnowing", *row))
            labels = other["label"].astype(bool)
            match = other["similarity_score"].ge(threshold)
            counts = [int(mask.sum()) for mask in (match & labels, match & ~labels, ~match & ~labels, ~match & labels)]
            results.append({"name": "winnowing", "configuration": {"preprocess_mode": "trimmed", "kgram": 5, "window": 4},
                            "metrics": _threshold_metrics(threshold, *counts)})
    paths = [score_path]
    if is_similcode:
        lexical = pd.read_csv(score_path, dtype={"left_id": str, "right_id": str})
        slices = pd.concat([similcode_score_slices(group).assign(method=method)
                            for method, group in lexical.groupby("method")], ignore_index=True)
        slices_path = output / "slices.csv"
        slices.to_csv(slices_path, index=False)
        paths.append(slices_path)
    return results, paths


def _relevant_documents(dataset, query_rows, corpus_rows, grouped, exclude_self):
    query_lookup = {row.query_id: row for row in query_rows.itertuples(index=False)}
    positions = {row.document_id: pos for pos, row in enumerate(corpus_rows.itertuples(index=False))}
    if grouped:
        query_groups = query_rows.set_index("query_id")["problem_id"]
        corpus_groups = corpus_rows.set_index("document_id")["problem_id"]
        if set(query_lookup) != set(positions) or not query_groups.sort_index().equals(corpus_groups.sort_index()):
            raise ValueError("POJ-104 must use the same documents and problem IDs for queries and corpus.")
        groups = {group: np.asarray(indices) for group, indices in corpus_rows.groupby("problem_id").indices.items()}
        qrels = dataset.qrels
        positive_count = sum(len(indices) * (len(indices) - 1) for indices in groups.values())
        if (len(qrels) != positive_count or not qrels["relevance"].eq(1).all()
                or qrels["query_id"].eq(qrels["document_id"]).any()
                or not qrels["query_id"].map(query_groups).eq(qrels["document_id"].map(corpus_groups)).all()):
            raise ValueError("POJ-104 qrels must be complete same-problem, non-self judgments.")
        return {key: groups[row.problem_id][groups[row.problem_id] != positions[key]]
                for key, row in query_lookup.items()}
    qrels = defaultdict(list)
    document_files = corpus_rows.set_index("document_id")["file_id"].to_dict()
    for row in dataset.qrels.itertuples(index=False):
        if row.relevance <= 0:
            continue
        if exclude_self and document_files[row.document_id] == query_lookup[row.query_id].file_id:
            raise ValueError("Self-excluded retrieval cannot contain a relevant self match.")
        qrels[row.query_id].append(positions[row.document_id])
    return qrels


def _retrieval_results(dataset, output, batch_size, k):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise ValueError("Exact TF-IDF benchmark runs require the Matheel benchmark extra.") from exc

    grouped = dataset.metadata.get("adapter") == "poj104_retrieval"
    exclude_self = grouped or dataset.metadata.get("exclude_self_matches") is True
    texts = load_code_texts(dataset)
    queries = dataset.queries.sort_values("query_id", ignore_index=True)
    corpus = dataset.corpus.sort_values("document_id", ignore_index=True)
    relevant = _relevant_documents(dataset, queries, corpus, grouped, exclude_self)
    document_ids = corpus["document_id"].to_numpy()
    document_files = corpus["file_id"].to_numpy()
    query_ids = queries["query_id"].to_numpy()
    query_files = queries["file_id"].to_numpy()
    vectorizer = TfidfVectorizer(**_TFIDF_OPTIONS)
    documents = vectorizer.fit_transform(texts[file_id] for file_id in document_files)
    query_vectors = vectorizer.transform(texts[file_id] for file_id in query_files)
    document_matrix = documents.T.tocsr()
    score_path = output / "scores.csv.gz"
    per_query_path = output / "queries.csv"
    totals = defaultdict(float)
    comparisons, retained, relevant_total = 0, 0, 0
    with _gzip_csv(score_path) as handle, per_query_path.open("w", encoding="utf-8", newline="") as query_handle:
        writer = csv.writer(handle, lineterminator="\n")
        query_writer = csv.writer(query_handle, lineterminator="\n")
        writer.writerow(("query_id", "document_id", "rank", "similarity_score", "relevance"))
        query_writer.writerow(("query_id", "eligible_count", "r", "first_relevant_rank", "average_precision_at_r", "recall_at_k"))
        for start in range(0, len(queries), batch_size):
            similarities = (query_vectors[start:start + batch_size] @ document_matrix).toarray()
            for offset, scores in enumerate(similarities):
                position = start + offset
                query_id = query_ids[position]
                if exclude_self:
                    scores[document_files == query_files[position]] = -np.inf
                ranking = np.argsort(-scores, kind="stable")
                ranking = ranking[np.isfinite(scores[ranking])]
                eligible = len(ranking)
                comparisons += eligible
                relevant_indices = relevant.get(query_id, ())
                r = len(relevant_indices)
                relevant_total += r
                hits = np.isin(ranking, relevant_indices)
                hit_ranks = np.flatnonzero(hits) + 1
                first_hit = int(hit_ranks[0]) if len(hit_ranks) else None
                ranks_at_r = hit_ranks[hit_ranks <= r]
                average_precision = float(np.sum(np.arange(1, len(hit_ranks) + 1) / hit_ranks) / r) if r else 0.0
                ap_at_r = float(np.sum(np.arange(1, len(ranks_at_r) + 1) / ranks_at_r) / r) if r else 0.0
                recall = float(np.count_nonzero(hits[:k]) / r) if r else 0.0
                totals["mean_average_precision"] += average_precision
                totals["mean_average_precision_at_r"] += ap_at_r
                totals["mean_reciprocal_rank"] += 1.0 / first_hit if first_hit else 0.0
                totals["recall_at_k"] += recall
                query_writer.writerow((query_id, eligible, r, first_hit, ap_at_r, recall))
                limit = min(max(k, r), eligible) if grouped else min(k, eligible)
                retained += limit
                writer.writerows((query_id, document_ids[index], rank, float(scores[index]), int(hits[rank - 1]))
                                 for rank, index in enumerate(ranking[:limit], 1))
    metrics = {key: value / len(queries) for key, value in totals.items()}
    metrics.update(k=k, query_count=len(queries), relevant_count=relevant_total,
                   candidate_count=len(corpus), scored_comparisons=comparisons, retained_score_rows=retained)
    configuration = {**_TFIDF_OPTIONS, "preprocess_mode": "raw",
                     "fit_scope": "fixed unlabeled target corpus", "batch_size": batch_size,
                     "tie_break": "ascending document ID", "exclude_self_matches": exclude_self}
    return [{"name": "character_tfidf_cosine", "configuration": configuration, "metrics": metrics}], [score_path, per_query_path]


def _scope_options(adapter, split, source_revision, language, source_language, target_language, label_view):
    """Normalize the same selection for raw adapters and prepared dataset checks."""
    options = {"split": _split_name(split)}
    if source_revision is not None:
        options["source_revision"] = source_revision
    if adapter == "similcode_pair":
        if options["split"] != "test":
            raise ValueError("SimilCode does not have separate training or validation splits.")
        options.update(language=_similcode_language(language), label_view=label_view)
    elif language is not None and not (adapter == "codexglue_bcb_pair" and str(language).strip().lower() == "java"):
        raise ValueError(f"{adapter} does not support this language selection.")
    if adapter == "xlcost_retrieval":
        options.update(source_language=str(source_language).strip().lower(),
                       target_language=str(target_language).strip().lower())
    elif (source_language, target_language) != ("java", "python"):
        raise ValueError("Only XLCoST supports a source and target language direction.")
    if adapter != "similcode_pair" and label_view != "related":
        raise ValueError("Only SimilCode supports a label_view selection.")
    return options


def run_similarity_benchmark(adapter, source, output_dir, *, split="test", source_revision=None,
                             language=None, source_language="java", target_language="python", label_view="related",
                             threshold=0.5, batch_size=32, k=10, expected_dataset_sha256=None):
    """Prepare an adapter and write reproducible source-free scores and metrics.

    Retrieval scans every eligible candidate in bounded query blocks. For POJ-104
    the output includes at least R ranks per query. Per-query first-hit rank is
    retained even when this rank is below the score export cutoff.

    Normalized inputs are read in place. Supply expected_dataset_sha256 from a
    trusted run to require the same manifests and source bytes before scoring.
    """
    if adapter not in SIMILARITY_BENCHMARK_ADAPTERS:
        raise ValueError(f"Unsupported benchmark adapter: {adapter}.")
    for name, value in (("batch_size", batch_size), ("k", k)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    threshold = float(threshold)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0, 1].")
    is_pair = adapter in _PAIR_COLUMNS
    options = _scope_options(adapter, split, source_revision, language, source_language, target_language, label_view)
    output = Path(output_dir).resolve()
    dataset, metadata, fingerprint = _prepare_similarity_dataset(
        adapter, source, output / "dataset", options, expected_dataset_sha256,
    )
    if output == dataset.root:
        # The retrieval report and the input query manifest are both named queries.csv.
        raise ValueError("Use a separate output directory for a normalized benchmark dataset.")
    task = "pair" if is_pair else "retrieval"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".results-", dir=output) as temp:
        staged = Path(temp)
        if is_pair:
            results, paths = _pair_results(dataset, staged, threshold, max(1024, batch_size), adapter == "similcode_pair")
        else:
            results, paths = _retrieval_results(dataset, staged, batch_size, k)
        package_versions = ["numpy", "pandas", "rapidfuzz"] if is_pair else ["numpy", "pandas", "scikit-learn", "scipy"]
        if metadata.get("input_format") == "parquet":
            package_versions.append("pyarrow")
        report = {
            "benchmark_schema_version": 1,
            "task_family": task,
            "dataset": metadata,
            "dataset_sha256": fingerprint,
            "normalized_fingerprint_schema": "manifest-bytes-and-files-v1",
            "matheel_version": __version__,
            "runtime": {"python": platform.python_version(), **{name: version(name) for name in package_versions}},
            "implementation_sha256": {name: _hash(Path(__file__).with_name(name)) for name in (
                "similarity_benchmark.py", "similarity_datasets.py", "datasets.py", "evaluation.py", "similarity.py",
                "preprocessing.py",
            )},
            "results": results,
            "artifacts": {path.name: {"sha256": _hash(path), "bytes": path.stat().st_size} for path in paths},
        }
        report_path = staged / "results.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        for path in [*paths, report_path]:
            path.replace(output / path.name)
    return report
