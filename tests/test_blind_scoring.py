import pandas as pd
import pytest

from matheel.algorithms import PairAlgorithm
from matheel.benchmark_protocol import freeze_benchmark_protocol, run_benchmark_protocol
from matheel.datasets import load_code_texts, write_pair_dataset, write_retrieval_dataset
from matheel.evaluation import evaluate_pair_dataset, evaluate_retrieval_dataset
from matheel.retrieval import evaluate_two_stage_retrieval_dataset


def _dataset(root, task, prefix=""):
    files = [
        {"file_id": f"secret-{key}", "text": prefix + text, "problem_family": "secret"}
        for key, text in (("query", "print(1)"), ("clone", "print(1)"), ("other", "print(2)"))
    ]
    metadata = {"language": "python", "name": "secret", "labels": [1, 0],
                "source_url": "secret", "languages": {"secret": "answers"}}
    if task == "pair":
        return write_pair_dataset(root, files=files, metadata=metadata, pairs=[
            {"left_id": "secret-query", "right_id": "secret-clone", "label": 1, "clone_type": "T1"},
            {"left_id": "secret-query", "right_id": "secret-other", "label": 0, "clone_type": "none"},
        ])
    return write_retrieval_dataset(
        root, files=files, metadata=metadata,
        queries=[{"query_id": "secret-q", "file_id": "secret-query", "group": "secret"}],
        corpus=[{"document_id": f"secret-{key}", "file_id": f"secret-{key}", "label": label}
                for key, label in (("clone", 1), ("other", 0))],
        qrels=[{"query_id": "secret-q", "document_id": f"secret-{key}", "relevance": label}
               for key, label in (("clone", 1), ("other", 0))],
    )


@pytest.mark.parametrize("task,evaluate", [
    ("pair", evaluate_pair_dataset),
    ("retrieval", evaluate_retrieval_dataset),
    ("two-stage", evaluate_two_stage_retrieval_dataset),
])
def test_only_source_inputs_reach_preparation_and_scoring(tmp_path, task, evaluate):
    original = _dataset(tmp_path / "secret", task)
    pair = task == "pair"
    judgments = original.pairs if pair else original.qrels
    target = "label" if pair else "relevance"
    original.files.attrs["answers"] = "secret"
    original.files.index = ["secret-1", "secret-2", "secret-3"]
    seen, roots = [], []

    def prepare(dataset, prepared_texts):
        roots.append(dataset.root)
        assert dataset.root != original.root
        assert dataset.metadata == {"language": "python"}
        assert list(dataset.files) == ["file_id", "file_path"]
        assert isinstance(dataset.files.index, pd.RangeIndex) and not dataset.files.attrs
        assert "secret" not in repr(dataset.files)
        assert set(dataset.root.iterdir()) == {dataset.root / path for path in dataset.files.file_path}
        assert load_code_texts(dataset) == prepared_texts
        if pair:
            assert dataset.pairs.empty
        else:
            assert dataset.qrels.empty
            assert list(dataset.queries) == ["query_id", "file_id"]
            assert list(dataset.corpus) == ["document_id", "file_id"]
            assert "secret" not in repr(dataset.queries) + repr(dataset.corpus)
        return dataset

    def score(code_a, code_b, row, dataset_context):
        assert "secret" not in repr(row)
        seen.append(dict(row))
        if pair:
            assert set(row) == {"left_id", "right_id"}
            left, right = row["left_id"], row["right_id"]
        else:
            allowed = {"query_id", "document_id", "query_file_id", "document_file_id"}
            if task == "two-stage":
                allowed.update({"candidate_rank", "candidate_score"})
            assert set(row) == allowed
            left, right = row["query_file_id"], row["document_file_id"]
            assert dataset_context.queries.set_index("query_id").at[row["query_id"], "file_id"] == left
            assert dataset_context.corpus.set_index("document_id").at[row["document_id"], "file_id"] == right
        texts = load_code_texts(dataset_context)
        assert (code_a, code_b) == (texts[left], texts[right])
        row.clear()
        return float(code_a == code_b)

    algorithm = PairAlgorithm("exact", score_pair=score, prepare_dataset=prepare)
    before, metrics = evaluate(original, algorithm=algorithm, opaque_ids=True)
    judgments[target] = 1 - judgments[target]
    after, changed = evaluate(original, algorithm=algorithm, opaque_ids=True)
    assert seen[:2] == seen[2:] and len(seen) == 4
    assert len(roots) == 2 and all(not path.exists() for path in roots)
    assert before.similarity_score.tolist() == after.similarity_score.tolist() == [1, 0]
    assert before[target].tolist() == [1, 0] and after[target].tolist() == [0, 1]
    assert before["right_id" if pair else "document_id"].tolist() == ["secret-clone", "secret-other"]
    metric = "f1" if pair else "mean_average_precision"
    assert metrics[metric] == 1 and changed[metric] < 1


@pytest.mark.parametrize("task,evaluate", [
    ("pair", evaluate_pair_dataset),
    ("retrieval", evaluate_retrieval_dataset),
    ("two-stage", evaluate_two_stage_retrieval_dataset),
])
def test_plain_scorers_cannot_observe_or_mutate_answers(tmp_path, task, evaluate):
    dataset = _dataset(tmp_path / "secret", task)
    calls = []

    def scorer(left, right, row):
        assert not {"label", "relevance", "clone_type", "group"}.intersection(row)
        assert "secret" not in repr(row)
        calls.append(row)
        row.clear()
        return float(left == right)

    options = {"candidate_scorer": scorer} if task == "two-stage" else {}
    scored, _ = evaluate(dataset, scorer=scorer, opaque_ids=True, **options)
    assert calls == [{}] * (4 if options else 2)
    assert scored["label" if task == "pair" else "relevance"].tolist() == [1, 0]
    assert scored.similarity_score.tolist() == [1, 0]


def test_failed_prepare_removes_the_temporary_sources(tmp_path):
    original = _dataset(tmp_path / "secret", "pair")
    roots = []

    def prepare(dataset):
        roots.append(dataset.root)
        raise RuntimeError("failed preparation")

    algorithm = PairAlgorithm("broken", score_pair=lambda: 1, prepare_dataset=prepare)
    with pytest.raises(RuntimeError, match="failed preparation"):
        evaluate_pair_dataset(original, algorithm=algorithm)
    assert not roots[0].exists() and original.root.exists()


@pytest.mark.parametrize("task,evaluate,column", [
    ("pair", evaluate_pair_dataset, "label"),
    ("pair", evaluate_pair_dataset, "right_id"),
    ("retrieval", evaluate_retrieval_dataset, "relevance"),
    ("retrieval", evaluate_retrieval_dataset, "document_id"),
    ("retrieval", evaluate_two_stage_retrieval_dataset, "candidate_rank"),
    ("retrieval", evaluate_two_stage_retrieval_dataset, "relevance"),
])
def test_scores_cannot_overwrite_identifiers_or_judgments(tmp_path, task, evaluate, column):
    dataset = _dataset(tmp_path / "secret", task)
    with pytest.raises(ValueError, match="score_column cannot overwrite"):
        evaluate(dataset, score_column=column, scorer=lambda *args: 1.0)


def test_frozen_ranking_rejects_answer_readers_and_masks_source_ids(tmp_path):
    tasks = []
    for task in ("pair", "retrieval"):
        dataset = _dataset(tmp_path / task, task)
        tasks.append({"name": task, "task": task, "path": str(dataset.root), "split": "test",
                      "source_url": "https://example.org/data", "source_revision": "a" * 40})
    protocol = freeze_benchmark_protocol({"datasets": tasks, "pair_metrics": ["f1", "auroc"],
                                          "retrieval_metrics": ["mean_average_precision"]})
    reader = tmp_path / "reader.py"
    reader.write_text(
        'def score_pair(row):\n'
        '    return row["label" if "left_id" in row else "relevance"]\n'
    )
    exact = tmp_path / "exact.py"
    exact.write_text(
        'def score_pair(code_a, code_b, row):\n'
        '    assert "secret" not in repr(row)\n'
        '    return float(code_a == code_b)\n'
    )
    report, _ = run_benchmark_protocol(protocol, [
        {"name": "reader", "algorithm_path": str(reader)},
        {"name": "exact", "algorithm_path": str(exact)},
    ])
    failed = report["per_dataset"].query('algorithm_name == "reader"')
    assert len(failed) == 3 and failed["score"].isna().all() and failed["rank"].isna().all()
    assert not report["aggregate"].query('algorithm_name == "reader"')["eligible"].any()
    assert report["per_dataset"].query('algorithm_name == "exact"')["score"].eq(1).all()

    validation = _dataset(tmp_path / "validation", "pair", prefix="# validation\n")
    tasks[0].update(validation_path=str(validation.root), validation_split="validation")
    calibrated = freeze_benchmark_protocol({
        "datasets": [tasks[0]], "threshold_policy": {"mode": "validation_f1"},
    })
    report, _ = run_benchmark_protocol(calibrated, [{"name": "exact", "algorithm_path": str(exact)}])
    assert report["per_dataset"]["selected_threshold"].notna().all()
    assert report["per_dataset"]["score"].eq(1).all()
