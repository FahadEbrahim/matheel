"""Check imported scores against their artifacts and optional local frozen data."""

import hashlib

import pandas as pd
import pytest

from matheel.benchmark_protocol import (
    failed_benchmark_result,
    freeze_benchmark_protocol,
    merge_benchmark_results,
    run_benchmark_protocol,
    validate_benchmark_result,
)
from matheel.datasets import write_pair_dataset, write_retrieval_dataset
from matheel.leaderboard import available_leaderboard_metrics, leaderboard_payload


def _run(root, *, calibrate=False):
    # IDs must survive CSV import without NA inference or numeric coercion.
    files = pd.DataFrame(
        [("NA", "print(1)"), ("01", "print(2)"), ("1", "unrelated text")],
        columns=["file_id", "text"],
    )
    pairs = pd.DataFrame([("NA", "01", 1), ("NA", "1", 0)], columns=["left_id", "right_id", "label"])
    write_pair_dataset(root / "pairs", files=files, pairs=pairs)
    write_retrieval_dataset(
        root / "search",
        files=files,
        queries=pd.DataFrame([{"query_id": "NA", "file_id": "NA"}]),
        corpus=pd.DataFrame({"document_id": files.file_id, "file_id": files.file_id}),
        qrels=pd.DataFrame([{"query_id": "NA", "document_id": "01", "relevance": 1}]),
    )
    source = {"source_url": "https://example.org/data", "source_revision": "a" * 40, "split": "test"}
    pair = {**source, "name": "pairs", "task": "pair", "path": str(root / "pairs")}
    search = {
        **source, "name": "search", "task": "retrieval", "path": str(root / "search"),
        "k": 1, "selection": {"candidate_policy": "exclude_same_file"},
    }
    policy = {"mode": "fixed", "value": 0.95}
    if calibrate:
        validation = files.assign(text="# validation\n" + files.text)
        write_pair_dataset(root / "validation", files=validation, pairs=pairs)
        pair.update(validation_path=str(root / "validation"), validation_split="validation")
        policy = {"mode": "validation_f1"}
    protocol = freeze_benchmark_protocol({
        "domain": "plagiarism",
        "datasets": [pair, search],
        "pair_metrics": list(available_leaderboard_metrics("pair")),
        "retrieval_metrics": list(available_leaderboard_metrics("retrieval")),
        "threshold_policy": policy,
    })
    scores = root / "scores"
    methods = [{"name": "Levenshtein", "feature_weights": {"levenshtein": 1.0}}]
    report, _ = run_benchmark_protocol(protocol, methods, score_artifact_dir=scores)
    assert report["aggregate"]["eligible"].all(), report["per_dataset"].to_dict("records")
    return leaderboard_payload(report), scores, protocol


def _rewrite(payload, scores, task, transform):
    """Keep the file index consistent so checksums alone cannot catch the edit."""
    index = next(a for a in payload["metadata"]["score_artifacts"] if a["task_family"] == task)
    path = scores / index["filename"]
    frame = transform(pd.read_csv(path, dtype=str, keep_default_na=False))
    frame.to_csv(path, index=False)
    index.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), rows=len(frame))


def test_replay_uses_frozen_threshold_and_k_and_ignores_artifact_row_order(tmp_path):
    payload, scores, protocol = _run(tmp_path)
    metrics = {row["metric"]: row["score"] for row in payload["per_dataset"]}
    assert metrics["f1"] == 0  # The positive score is above 0.5 but below 0.95.
    assert metrics["precision_at_k"] == 1
    for task in ("pair", "retrieval"):
        _rewrite(payload, scores, task, lambda frame: frame.iloc[::-1])
    assert validate_benchmark_result(payload, score_artifact_dir=scores)["valid"]
    portable = payload["metadata"]["benchmark_protocol"]
    assert validate_benchmark_result(payload, protocol=portable, score_artifact_dir=scores)["valid"]
    assert validate_benchmark_result(payload, protocol=protocol, score_artifact_dir=scores)["valid"]


@pytest.mark.parametrize("metric", ["f1", "auroc", "mean_average_precision", "ndcg_at_k"])
def test_replay_rejects_forged_metric_even_with_consistent_aggregate(tmp_path, metric):
    payload, scores, _ = _run(tmp_path)
    next(row for row in payload["per_dataset"] if row["metric"] == metric)["score"] = 0.1
    aggregate = next(row for row in payload["aggregate"] if row["metric"] == metric)
    aggregate.update(mean_score=0.1, median_score=0.1)
    assert validate_benchmark_result(payload)["valid"]
    with pytest.raises(ValueError):
        validate_benchmark_result(payload, score_artifact_dir=scores)


@pytest.mark.parametrize("task", ["pair", "retrieval"])
@pytest.mark.parametrize("edit", ["missing", "duplicate", "truncated", "nonfinite"])
def test_replay_requires_one_complete_finite_artifact_per_task(tmp_path, task, edit):
    payload, scores, _ = _run(tmp_path)
    artifacts = payload["metadata"]["score_artifacts"]
    item = next(a for a in artifacts if a["task_family"] == task)
    if edit == "missing":
        artifacts.remove(item)
    elif edit == "duplicate":
        artifacts.append(item.copy())
    elif edit == "truncated":
        _rewrite(payload, scores, task, lambda frame: frame.head(1))
    else:
        _rewrite(payload, scores, task, lambda frame: frame.assign(similarity_score="inf"))
    with pytest.raises(ValueError):
        validate_benchmark_result(payload, score_artifact_dir=scores)


@pytest.mark.parametrize(("task", "column"), [
    ("pair", "right_id"), ("pair", "label"),
    ("retrieval", "document_id"), ("retrieval", "document_file_id"), ("retrieval", "relevance"),
])
def test_local_replay_rejects_substitutions_that_preserve_metrics(tmp_path, task, column):
    payload, scores, protocol = _run(tmp_path)

    def substitute(frame):
        # Exchange labels together with scores to leave all metrics unchanged.
        columns = [column, "similarity_score"] if column in {"label", "relevance"} else [column]
        frame[columns] = frame[columns].iloc[::-1].to_numpy()
        return frame

    _rewrite(payload, scores, task, substitute)
    assert validate_benchmark_result(payload, score_artifact_dir=scores)["valid"]
    with pytest.raises(ValueError):
        validate_benchmark_result(payload, protocol=protocol, score_artifact_dir=scores)


def test_local_replay_rechecks_frozen_content_before_trusting_labels(tmp_path):
    payload, scores, protocol = _run(tmp_path)
    root = tmp_path / "pairs"
    files = pd.read_csv(root / "files.csv", dtype=str, keep_default_na=False)
    (root / files.iloc[0]["file_path"]).write_text("changed source")
    with pytest.raises(ValueError, match="content changed"):
        validate_benchmark_result(payload, protocol=protocol, score_artifact_dir=scores)


@pytest.mark.parametrize("change_both", [False, True])
def test_replay_requires_consistent_held_out_threshold(tmp_path, change_both):
    payload, scores, protocol = _run(tmp_path, calibrate=True)
    assert validate_benchmark_result(payload, protocol=protocol, score_artifact_dir=scores)["valid"]
    assert next(row for row in payload["per_dataset"] if row["metric"] == "f1")["score"] == 0
    payload["metadata"]["thresholds"][0]["threshold"] = 0.5
    if change_both:
        for row in payload["per_dataset"]:
            if row["task_family"] == "pair":
                row["selected_threshold"] = 0.5
    with pytest.raises(ValueError):
        validate_benchmark_result(payload, score_artifact_dir=scores)


def test_replay_does_not_require_artifacts_for_failed_or_excluded_tasks(tmp_path):
    payload, scores, protocol = _run(tmp_path)
    method = {"name": "LCS", "feature_weights": {"lcs": 1}, "dataset_exclusions": {"search": "Pairs only"}}
    failed, _ = failed_benchmark_result(protocol, [method], elapsed_seconds=1800)
    merged, _ = merge_benchmark_results(protocol, [payload, failed])
    assert validate_benchmark_result(merged, protocol=protocol, score_artifact_dir=scores)["valid"]


def test_threshold_is_refitted_from_held_out_predictions_even_if_test_scores_still_match(tmp_path):
    payload, scores, protocol = _run(tmp_path, calibrate=True)
    assert len(payload["metadata"]["validation_artifacts"]) == 1
    assert validate_benchmark_result(payload, protocol=protocol, score_artifact_dir=scores)["valid"]
    # This threshold leaves every test prediction negative, just like the original.
    payload["metadata"]["thresholds"][0]["threshold"] = 1.0
    for row in payload["per_dataset"]:
        if row["task_family"] == "pair":
            row["selected_threshold"] = 1.0
    with pytest.raises(ValueError, match="held-out"):
        validate_benchmark_result(payload, score_artifact_dir=scores)


def test_calibration_failure_is_local_and_never_falls_back_to_test_scoring(tmp_path):
    _, _, protocol = _run(tmp_path, calibrate=True)
    method = tmp_path / "broken.py"
    method.write_text(
        'def score_pair(code_a, code_b):\n'
        '    if code_a.startswith("# validation"):\n'
        '        raise RuntimeError("private details")\n'
        '    return 0.5\n'
    )
    methods = [
        {"name": "broken", "algorithm_path": str(method)},
        {"name": "excluded", "algorithm_path": str(method), "dataset_exclusions": {"pairs": "Search only"}},
        {"name": "working", "feature_weights": {"levenshtein": 1.0}},
    ]
    scores = tmp_path / "mixed"
    report, _ = run_benchmark_protocol(protocol, methods, score_artifact_dir=scores)
    rows = report["per_dataset"]
    pairs = rows[rows.dataset_name.eq("pairs")]
    failed = pairs[pairs.algorithm_name.eq("broken")]
    assert len(failed) == len(protocol["pair_metrics"])
    assert failed.status.eq("failed").all() and not failed.eligible.any()
    assert failed.score.isna().all() and failed["rank"].isna().all()
    assert failed.sample_count.eq(0).all() and failed.selected_threshold.isna().all()
    assert failed.error.eq("Validation calibration failed (RuntimeError).").all()
    assert pairs[pairs.algorithm_name.eq("excluded")].status.eq("not_applicable").all()
    assert pairs[pairs.algorithm_name.eq("working")].eligible.all()
    assert rows[rows.dataset_name.eq("search")].eligible.all()
    assert [item["algorithm_name"] for item in report["metadata"]["thresholds"]] == ["working"]
    assert len(report["metadata"]["score_artifacts"]) == 4
    assert validate_benchmark_result(report, protocol=protocol, score_artifact_dir=scores)["valid"]


@pytest.mark.parametrize("section", ["aggregate", "per_dataset", "score_artifacts"])
def test_method_names_agree_across_result_and_predictions(tmp_path, section):
    payload, scores, _ = _run(tmp_path)
    records = payload["metadata"] if section == "score_artifacts" else payload
    records[section][0]["algorithm_name"] = "substitute"
    with pytest.raises(ValueError):
        validate_benchmark_result(payload, score_artifact_dir=scores)


def test_replay_ignores_local_paths_in_imported_reports(tmp_path):
    payload, scores, _ = _run(tmp_path)
    for entry in payload["metadata"]["benchmark_protocol"]["datasets"]:
        entry["path"] = str(tmp_path / "missing")
    result = validate_benchmark_result(payload, score_artifact_dir=scores)
    assert result["validation_level"] == "score_replay"


def test_query_with_no_eligible_candidates_is_included_in_replay(tmp_path):
    root = tmp_path / "search"
    write_retrieval_dataset(
        root,
        files=[{"file_id": "a", "text": "A"}, {"file_id": "b", "text": "B"}],
        queries=[{"query_id": "q1", "file_id": "a"}, {"query_id": "q2", "file_id": "b"}],
        corpus=[{"document_id": "d", "file_id": "a"}],
        qrels=[{"query_id": "q2", "document_id": "d", "relevance": 2}],
    )
    protocol = freeze_benchmark_protocol({"datasets": [{
        "name": "search", "task": "retrieval", "path": str(root), "k": 1, "split": "test",
        "source_url": "https://example.org/data", "source_revision": "a" * 40,
        "selection": {"candidate_policy": "exclude_same_file"},
    }]})
    scores = tmp_path / "scores"
    report, _ = run_benchmark_protocol(
        protocol, [{"name": "LCS", "feature_weights": {"lcs": 1}}], score_artifact_dir=scores,
    )
    assert report["per_dataset"].score.eq(0.5).all()
    for supplied in (None, protocol):
        assert validate_benchmark_result(report, protocol=supplied, score_artifact_dir=scores)["valid"]
