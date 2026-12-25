import json

import pandas as pd
import pytest
from click.testing import CliRunner

from matheel.benchmark_protocol import method_configuration_id
from matheel.cli import main
from matheel.datasets import write_pair_dataset, write_retrieval_dataset
from matheel.evaluation import evaluate_pair_dataset, evaluate_retrieval_dataset
from matheel.preprocessing import preprocess_code
from matheel.retrieval import evaluate_two_stage_retrieval_dataset
from matheel.similarity import calculate_similarity
from matheel.similarity_benchmark import run_similarity_benchmark


@pytest.mark.parametrize("source,raw,trimmed", [
    ("", "", ""),
    (" \t\r\n ", " \t\n ", ""),
    ("\tα  \r\n\r  β\t \r", "\tα  \n\n  β\t \n", "α\n\n  β"),
])
def test_explicit_modes_define_prepared_text(source, raw, trimmed):
    assert preprocess_code(source, "raw").encode() == raw.encode()
    assert preprocess_code(source, "trimmed").encode() == trimmed.encode()
    assert preprocess_code(source) == preprocess_code(source, "none") == trimmed


def test_explicit_mode_identity_preserves_legacy_default():
    legacy = method_configuration_id({})
    assert legacy == method_configuration_id({"similarity_options": {"preprocess_mode": "none"}})
    ids = {method_configuration_id({"similarity_options": {"preprocess_mode": mode}})
           for mode in ("raw", "trimmed")}
    assert len(ids) == 2 and legacy not in ids


@pytest.mark.parametrize("mode,prepared,expected", [
    ("raw", b"  abc   \n", 1 / 3),
    ("trimmed", b"abc", 1.0),
])
def test_preparation_and_scores_match_across_entry_points(tmp_path, monkeypatch, mode, prepared, expected):
    left, right = "  abc   \r\n", "abc"
    files = [{"file_id": "a", "text": left}, {"file_id": "b", "text": right}]
    pair = write_pair_dataset(tmp_path / "pairs", files=files,
                              pairs=[{"left_id": "a", "right_id": "b", "label": 1}])
    retrieval = write_retrieval_dataset(
        tmp_path / "retrieval", files=files, queries=[{"query_id": "q", "file_id": "a"}],
        corpus=[{"document_id": "d", "file_id": "b"}],
        qrels=[{"query_id": "q", "document_id": "d", "relevance": 1}],
    )
    options = {"feature_weights": {"levenshtein": 1}, "preprocess_mode": mode}
    assert calculate_similarity(left, right, **options) == pytest.approx(expected)

    def inspect_input(code_a, code_b, row):
        assert (code_a.encode(), code_b.encode()) == (prepared, b"abc")
        return expected

    for evaluate, dataset in [(evaluate_pair_dataset, pair), (evaluate_retrieval_dataset, retrieval),
                              (evaluate_two_stage_retrieval_dataset, retrieval)]:
        for callback in ({}, {"algorithm": inspect_input}, {"scorer": inspect_input}):
            scored, _ = evaluate(dataset, similarity_options=options, **callback)
            assert scored["similarity_score"].iloc[0] == pytest.approx(expected)

    # Mixed code metrics pass through calculate_similarity a second time.
    monkeypatch.setattr("matheel.similarity.score_code_metric_pair",
                        lambda a, b, **kw: inspect_input(a, b, None))
    scored, _ = evaluate_pair_dataset(pair, similarity_options={
        "preprocess_mode": mode, "feature_weights": {"code_metric": 1}, "code_metric": "codebleu",
    })
    assert scored.similarity_score.iloc[0] == pytest.approx(expected)

    seen = []

    def capture(*args, **kwargs):
        text = preprocess_code(*args, **kwargs)
        seen.append(text.encode())
        return text

    monkeypatch.setattr("matheel.evaluation.preprocess_code", capture)
    for command, dataset in [("evaluate-pairs", pair), ("evaluate-retrieval", retrieval)]:
        seen.clear()
        output = tmp_path / f"{command}.csv"
        result = CliRunner().invoke(main, [
            command, str(dataset.root), "--preprocess-mode", mode, "--scores-out", str(output),
            "--metrics-out", str(tmp_path / f"{command}.json"),
        ])
        assert result.exit_code == 0, result.output
        assert seen == [prepared, b"abc"]
        assert pd.read_csv(output)["similarity_score"].iloc[0] == pytest.approx(expected)


def test_research_levenshtein_replays_with_its_reported_mode(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    rows = [{"idx": 1, "func": "  abc   \r\n"}, {"idx": 2, "func": "abc"}]
    (source / "data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (source / "test.txt").write_text("1\t2\t1\n")
    output = tmp_path / "run"
    report = run_similarity_benchmark("codexglue_bcb_pair", source, output)
    result = report["results"][0]
    mode = result["configuration"]["preprocess_mode"]
    assert mode == "raw"
    scored, metrics = evaluate_pair_dataset(
        output / "dataset", similarity_options={"feature_weights": {"levenshtein": 1}, "preprocess_mode": mode},
    )
    research = pd.read_csv(output / "scores.csv.gz")
    assert scored.similarity_score.tolist() == pytest.approx(research.similarity_score.tolist())
    assert metrics["f1"] == result["metrics"]["f1"] == 0.0
