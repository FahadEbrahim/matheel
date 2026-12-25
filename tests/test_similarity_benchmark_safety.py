import gzip
import json

import pandas as pd
import pytest
from click.testing import CliRunner

from matheel.cli import main
from matheel.datasets import adapt_pair_dataset, adapt_retrieval_dataset
from matheel.similarity_benchmark import run_similarity_benchmark


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def bcb(tmp_path):
    raw = tmp_path / "raw"
    _jsonl(raw / "data.jsonl", [{"idx": idx, "func": f"int PRIVATE_SOURCE_{idx}() {{}}"} for idx in (1, 2)])
    for split in ("train", "valid", "test"):
        (raw / f"{split}.txt").write_text("1\t2\t1\n2\t1\t0\n", encoding="utf-8")
    return raw


@pytest.fixture
def similcode(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "a.cs").write_text("class PRIVATE_SOURCE {}", encoding="utf-8")
    (source / "b.cs").write_text("class Other {}", encoding="utf-8")
    (source / "metadata.csv").write_text(
        "case_id,language,reference_group,similarity_category,code_a_id,code_a_path,code_b_id,code_b_path,"
        "expected_similarity_min,expected_similarity_max\nA,C#,1,structural,a,a.cs,b,b.cs,20,60\n",
        encoding="utf-8",
    )
    (source / "tipos_clon.csv").write_text(
        "case_id,language,reference_group,category,clone_type\nA,C#,1,structural,type3\n", encoding="utf-8",
    )
    return adapt_pair_dataset(source, adapter="similcode_pair", destination=tmp_path / "prepared")


def _inject_private_fields(root, manifest):
    frame = pd.read_csv(root / manifest, dtype=str)
    frame["custom_detail"] = "PRIVATE_SENTINEL_72"
    frame["source_path"] = "/home/user/PRIVATE_PATH"
    frame.to_csv(root / manifest, index=False)
    metadata_path = root / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update(name="PRIVATE_NAME", notes={"nested": ["PRIVATE_NOTE"]}, source_url="file:///PRIVATE_URL")
    metadata["source_files_sha256"]["/home/user/PRIVATE_DIGEST"] = "a" * 64
    if "shared_methods_by_partition" in metadata:
        metadata["shared_methods_by_partition"]["train"] = {"PRIVATE_NOTE": "PRIVATE_INFO"}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")


def _assert_public_report(output, report):
    assert "PRIVATE" not in json.dumps(report)
    assert "PRIVATE" not in (output / "results.json").read_text()
    for name in report["artifacts"]:
        path = output / name
        if name.endswith(".gz"):
            with gzip.open(path, "rt") as stream:
                assert "PRIVATE" not in stream.read()
        else:
            assert "PRIVATE" not in path.read_text()


@pytest.mark.parametrize(("split", "revision", "reason"), [
    ("test", "rev2", "split"), ("train", "rev2", "source_revision"), ("test", "rev1", "split"),
])
def test_normalized_scope_mismatch_stops_before_scoring(tmp_path, bcb, split, revision, reason, monkeypatch):
    adapter = "codexglue_bcb_pair"
    prepared = adapt_pair_dataset(bcb, adapter=adapter, destination=tmp_path / "prepared",
                                  adapter_options={"split": "train", "source_revision": "rev1"})
    monkeypatch.setattr("matheel.similarity_benchmark._pair_results", lambda *args: pytest.fail("scored"))
    output = tmp_path / "run"
    with pytest.raises(ValueError, match=reason):
        run_similarity_benchmark(adapter, prepared, output, split=split, source_revision=revision)
    assert not output.exists()


def test_raw_and_normalized_aliases_match_and_cli_rejects_changed_bytes(tmp_path, bcb):
    adapter = "codexglue_bcb_pair"
    report = run_similarity_benchmark(adapter, bcb, tmp_path / "first", split="dev", source_revision="rev1")
    assert report["dataset"]["split"] == "validation"
    prepared = tmp_path / "first" / "dataset"
    command = ["benchmark-similarity", adapter, str(prepared), str(tmp_path / "replay"),
               "--split", "val", "--source-revision", "rev1", "--expected-dataset-sha256", report["dataset_sha256"]]
    replay = CliRunner().invoke(main, command)
    assert replay.exit_code == 0, replay.output
    assert json.loads((tmp_path / "replay" / "results.json").read_text()) == report
    assert not (tmp_path / "replay" / "dataset").exists()
    (prepared / "files" / "1.java").write_text("changed source", encoding="utf-8")
    command[3] = str(tmp_path / "rejected")
    rejected = CliRunner().invoke(main, command)
    assert rejected.exit_code == 1 and "fingerprint" in rejected.output
    assert not (tmp_path / "rejected").exists()


def test_codexglue_only_publishes_declared_pair_and_metadata_fields(tmp_path, bcb):
    adapter = "codexglue_bcb_pair"
    prepared = adapt_pair_dataset(bcb, adapter=adapter, destination=tmp_path / "prepared")
    _inject_private_fields(prepared, "pairs.csv")
    output = tmp_path / "run"
    report = run_similarity_benchmark(adapter, prepared, output)
    _assert_public_report(output, report)
    assert report["dataset"]["shared_methods_by_partition"] == {"validation": 2}
    assert set(report["dataset"]["source_files_sha256"]) == {"data.jsonl", "train.txt", "test.txt", "valid.txt"}
    assert list(pd.read_csv(output / "scores.csv.gz")) == [
        "method", "left_id", "right_id", "label", "split", "similarity_score",
    ]


@pytest.mark.parametrize(("field", "value"), [
    ("source_files_sha256", {"data.jsonl": "1" * 64, "test.txt": {"nested": "PRIVATE"}}),
    ("source_files_sha256", {"data.jsonl": "1" * 64, "train.txt": "2" * 64}),
    ("source_revision", "/home/PRIVATE_PATH"),
    ("languages", ["csharp"]),
])
def test_codexglue_rejects_missing_or_invalid_provenance(tmp_path, bcb, field, value):
    adapter = "codexglue_bcb_pair"
    prepared = adapt_pair_dataset(bcb, adapter=adapter, destination=tmp_path / "prepared")
    path = prepared / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        run_similarity_benchmark(adapter, prepared, tmp_path / "run")


def test_similcode_both_methods_keep_research_slices_and_hide_private_fields(tmp_path, similcode):
    _inject_private_fields(similcode, "pairs.csv")
    output = tmp_path / "run"
    report = run_similarity_benchmark("similcode_pair", similcode, output, language="CS")
    _assert_public_report(output, report)
    assert {item["name"]: item["configuration"]["preprocess_mode"] for item in report["results"]} == {
        "levenshtein": "raw", "winnowing": "trimmed",
    }
    assert report["dataset"]["languages"] == ["csharp"]
    scores = pd.read_csv(output / "scores.csv.gz")
    assert set(scores["method"]) == {"levenshtein", "winnowing"}
    assert set(scores["reference_group"]) == {"csharp_1"}
    assert set(scores["expected_similarity_min"]) == {20}
    assert set(scores["expected_similarity_max"]) == {60}
    slices = pd.read_csv(output / "slices.csv")
    assert set(slices.loc[slices["pair_count"] > 0, "slice"]) == {"structural", "type3"}


def test_similcode_native_script_uses_same_scope_and_publication_checks(tmp_path, similcode, monkeypatch):
    from scripts import run_similcode_detectors as script

    def stand_in_detector(dataset, **kwargs):
        scored = dataset.pairs.assign(similarity_score=0.8)
        scored.attrs["algorithm_options"] = {"language": "csharp"}
        return scored

    _inject_private_fields(similcode, "pairs.csv")
    output = tmp_path / "run"
    arguments = ["run_similcode_detectors.py", str(similcode), str(output),
                 "--jplag-jar", "PRIVATE_JAR", "--java-path", "PRIVATE_JAVA", "--language", "java"]
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr(script, "score_pair_dataset", stand_in_detector)
    with pytest.raises(ValueError, match="language"):
        script.main()
    arguments[-1] = "csharp"
    script.main()
    report = json.loads((output / "results.json").read_text())
    _assert_public_report(output, report)
    assert pd.read_csv(output / "scores.csv.gz")["case_id"].tolist() == ["A"]


@pytest.mark.parametrize("options", [{"language": "java"}, {"label_view": "copies_vs_independent"},
                                    {"split": "train"}])
def test_similcode_rejects_wrong_scope(tmp_path, similcode, options):
    with pytest.raises(ValueError, match="language|label_view|split"):
        run_similarity_benchmark("similcode_pair", similcode, tmp_path / "run", **options)


@pytest.mark.parametrize("field", ["reference_group", "clone_type", "language", "expected_similarity_min"])
def test_similcode_rejects_paths_in_slice_fields(tmp_path, similcode, field):
    path = similcode / "pairs.csv"
    pairs = pd.read_csv(path)
    pairs[field] = "/home/user/PRIVATE_SOURCE"
    pairs.to_csv(path, index=False)
    with pytest.raises(ValueError):
        run_similarity_benchmark("similcode_pair", similcode, tmp_path / "run")
    assert not (tmp_path / "run" / "scores.csv.gz").exists()


def test_xlcost_direction_and_public_retrieval_artifacts(tmp_path):
    source = tmp_path / "program_level"
    _jsonl(source / "Python" / "test.jsonl", [
        {"idx": "1-Python/1-Java", "docstring_tokens": ["PRIVATE_SOURCE"], "code_tokens": ["class", "Other"]},
    ])
    adapter = "xlcost_retrieval"
    direction = {"source_language": "Python", "target_language": "Java"}
    prepared = adapt_retrieval_dataset(source, adapter=adapter, destination=tmp_path / "prepared",
                                       adapter_options=direction)
    _inject_private_fields(prepared, "queries.csv")
    with pytest.raises(ValueError, match="direction"):
        run_similarity_benchmark(adapter, prepared, tmp_path / "wrong")
    pytest.importorskip("sklearn")
    output = tmp_path / "run"
    report = run_similarity_benchmark(adapter, prepared, output, **direction)
    _assert_public_report(output, report)
    assert report["dataset"]["direction"] == "python_to_java"
    assert report["results"][0]["metrics"]["mean_reciprocal_rank"] == 1


def test_poj104_fingerprint_preserves_normalized_manifest_bytes(tmp_path):
    pytest.importorskip("sklearn")
    source = tmp_path / "raw"
    _jsonl(source / "valid.jsonl", [{"index": idx, "code": "int main();", "label": 1} for idx in (1, 2)])
    adapter = "poj104_retrieval"
    first = run_similarity_benchmark(adapter, source, tmp_path / "first", split="valid")
    prepared = tmp_path / "first" / "dataset"
    manifest = (prepared / "queries.csv").read_bytes()
    with pytest.raises(ValueError, match="separate output"):
        run_similarity_benchmark(adapter, prepared, prepared, split="valid")
    assert (prepared / "queries.csv").read_bytes() == manifest
    with pytest.raises(ValueError, match="split"):
        run_similarity_benchmark(adapter, prepared, tmp_path / "wrong")
    replay = run_similarity_benchmark(adapter, prepared, tmp_path / "replay", split="validation",
                                      expected_dataset_sha256=first["dataset_sha256"])
    assert first == replay
