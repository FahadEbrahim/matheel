"""Replay indexed predictions without executing a submitted method."""

import hashlib
import math
from collections import Counter
from io import BytesIO

import pandas as pd

from .calibration import calibrate_threshold
from .datasets import load_pair_dataset, load_retrieval_dataset
from .evaluation import _qrels_lookup, pair_classification_metrics, retrieval_ranking_metrics
from .leaderboard import _pair_leaderboard_metrics


def _read_scores(directory, item, entry):
    path = directory / item["filename"]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or invalid score artifact: {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Score artifact content fingerprint does not match.")
    # Preserve identifiers such as 'NA' and '001', and floats at decision boundaries.
    frame = pd.read_csv(BytesIO(data), dtype=str, keep_default_na=False)
    if (len(frame) != item.get("rows") or list(frame.columns) != item.get("columns")
            or len(frame) != entry["expected_result_count"]):
        raise ValueError("Score artifact shape or coverage does not match the frozen evaluation.")
    pair = entry["task_family"] == "pair"
    identifiers = ["left_id", "right_id"] if pair else [
        "query_id", "document_id", "query_file_id", "document_file_id",
    ]
    truth = "label" if pair else "relevance"
    if not {*identifiers, truth, "similarity_score"}.issubset(frame):
        raise ValueError("Score artifact is missing required prediction fields.")
    if any(frame[column].str.strip().eq("").any() for column in identifiers):
        raise ValueError("Score artifact identifiers must be nonempty.")
    for column in (truth, "similarity_score"):
        frame[column] = frame[column].map(float)
        if not frame[column].map(math.isfinite).all():
            raise ValueError(f"Score artifact {column} must be finite.")
    return frame


def _check_pairs(frame, path):
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Score artifact labels must be binary.")
    frame["label"] = frame["label"].astype(int)
    if path:
        def ledger(pairs):
            return Counter(pairs[["left_id", "right_id", "label"]].itertuples(index=False, name=None))

        if ledger(frame) != ledger(load_pair_dataset(path).pairs):
            raise ValueError("Pair IDs or labels differ from the frozen dataset.")


def _pair_metrics(frame, entry, threshold, trusted):
    _check_pairs(frame, entry["path"] if trusted else None)
    return _pair_leaderboard_metrics(frame, pair_classification_metrics(frame, threshold=threshold))


def _check_candidates(frame, entry, exclude_self):
    dataset = load_retrieval_dataset(entry["path"])
    queries = dataset.queries.set_index("query_id")["file_id"]
    documents = dataset.corpus.set_index("document_id")["file_id"]
    for role, mapping in (("query", queries), ("document", documents)):
        actual = frame[f"{role}_id"].map(mapping)
        if actual.isna().any() or not actual.eq(frame[f"{role}_file_id"]).all():
            raise ValueError(f"Score artifact {role} IDs differ from the frozen dataset.")
    excluded = queries.map(documents.value_counts()).sum() if exclude_self else 0
    # Uniqueness is checked by retrieval_ranking_metrics. Membership and the
    # remaining count prove coverage without building a second Cartesian product.
    if len(frame) != len(queries) * len(documents) - excluded:
        raise ValueError("Score artifact does not cover the frozen candidate pool.")
    qrels = _qrels_lookup(dataset.qrels)
    for query, document, relevance in frame[["query_id", "document_id", "relevance"]].itertuples(index=False):
        if qrels.get((query, document), 0.0) != relevance:
            raise ValueError("Score artifact judgments differ from the frozen dataset.")


def _retrieval_metrics(frame, entry, metrics, trusted):
    counts = entry["content"]["counts"]
    exclude_self = entry["selection"].get("candidate_policy") == "exclude_same_file"
    if exclude_self and frame["query_file_id"].eq(frame["document_file_id"]).any():
        raise ValueError("Score artifact includes a self-excluded candidate.")
    if frame["query_id"].nunique() > counts["queries"] or frame["document_id"].nunique() > counts["corpus"]:
        raise ValueError("Score artifact exceeds the frozen retrieval universe.")
    if trusted:
        _check_candidates(frame, entry, exclude_self)
    values = retrieval_ranking_metrics(
        frame, qrels=frame.loc[frame["relevance"] != 0, ["query_id", "document_id", "relevance"]],
        k=int(entry["k"]), include_map_at_r="mean_average_precision_at_r" in metrics,
    )
    # Under self-exclusion a query may have no candidates. Its contribution
    # is zero and it still counts in every macro average, even in portable CSVs.
    if values["query_count"] != counts["queries"]:
        if not exclude_self:
            raise ValueError("Score artifact is missing queries.")
        for metric in metrics:
            values[metric] *= values["query_count"] / counts["queries"]
    return values


def _threshold(group, policy, thresholds):
    key = (group.iloc[0]["dataset_name"], group.iloc[0]["algorithm_name"])
    if policy["mode"] == "fixed":
        value = policy["value"]
    else:
        if key not in thresholds or "selected_threshold" not in group:
            raise ValueError("Missing validation threshold for pair score replay.")
        value = thresholds.pop(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("Invalid pair threshold.")
    if "selected_threshold" in group and not group["selected_threshold"].eq(value).all():
        raise ValueError("Selected pair threshold differs from the recorded policy.")
    return value


def _artifact_index(items, filenames):
    index = {}
    for item in items:
        key = (item["algorithm_id"], item["dataset_name"])
        if key in index or item["filename"] in filenames:
            raise ValueError("Duplicate score artifact.")
        index[key] = item
        filenames.add(item["filename"])
    return index


def _verify_calibration(directory, artifact, entry, threshold, trusted):
    if not artifact:
        raise ValueError("Missing held-out predictions for validation threshold replay.")
    validation = {"task_family": "pair", "expected_result_count": entry["validation_content"]["counts"]["pairs"]}
    frame = _read_scores(directory, artifact, validation)
    _check_pairs(frame, entry["validation_path"] if trusted else None)
    if calibrate_threshold(frame, score_key="similarity_score")["threshold"] != threshold:
        raise ValueError("Selected threshold does not match the held-out validation predictions.")


def _requires_predictions(group, entry):
    unscored = group["status"].isin(["failed", "not_applicable"]) if "status" in group else None
    if group["sample_count"].eq(0).all():
        if unscored is None or not unscored.all():
            raise ValueError("Only failed or excluded tasks may omit predictions.")
        return False
    if unscored is not None and unscored.any():
        raise ValueError("Failed or excluded tasks cannot claim predictions.")
    if not group["sample_count"].eq(entry["expected_result_count"]).all():
        raise ValueError("Incomplete result coverage.")
    return True


def _verify_metrics(rows, group, entry, values):
    for index, metric, score in group[["metric", "score"]].itertuples():
        value = values.get(metric)
        if pd.isna(value) and pd.isna(score):
            continue
        if pd.isna(value) or pd.isna(score) or not math.isclose(value, score, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Score replay disagrees with {metric} for {entry['name']}.")
        rows.at[index, "score"] = value


def replay_scores(rows, metadata, protocol, directory, *, trusted):
    """Verify each completed run and use replayed values for downstream ranking."""
    entries = {entry["name"]: entry for entry in protocol["datasets"]}
    filenames = set()
    artifacts = _artifact_index(metadata.get("score_artifacts", []), filenames)
    validation = _artifact_index(metadata.get("validation_artifacts", []), filenames)
    thresholds = {}
    for item in metadata.get("thresholds", []):
        key = (item["dataset_name"], item["algorithm_name"])
        if key in thresholds or protocol["threshold_policy"]["mode"] != "validation_f1":
            raise ValueError("Unexpected or duplicate validation threshold.")
        thresholds[key] = item["threshold"]

    for key, group in rows.groupby(["algorithm_id", "dataset_name"], sort=False):
        entry = entries[key[1]]
        if not _requires_predictions(group, entry):
            continue
        if key not in artifacts:
            raise ValueError("Missing score artifact.")
        frame = _read_scores(directory, artifacts.pop(key), entry)
        if entry["task_family"] == "pair":
            threshold = _threshold(group, protocol["threshold_policy"], thresholds)
            if protocol["threshold_policy"]["mode"] == "validation_f1":
                _verify_calibration(directory, validation.pop(key, None), entry, threshold, trusted)
            values = _pair_metrics(frame, entry, threshold, trusted)
        else:
            values = _retrieval_metrics(frame, entry, protocol["retrieval_metrics"], trusted)
        _verify_metrics(rows, group, entry, values)
    if artifacts or validation or thresholds:
        raise ValueError("Unexpected score artifact or threshold for an unscored task.")
