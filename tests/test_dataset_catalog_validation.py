import json

import pandas as pd
import pytest
from click.testing import CliRunner

from matheel import datasets
from matheel.cli import main
from matheel.dataset_validation import validate_dataset_report


PRESETS = {"conplag", "criminal_minds", "ipca", "irplag", "soco14", "student_code_similarity"}
MANUAL = {"aigcodeset", "bigclonebench_v2", "codexglue_bcb", "poj104", "similcode", "xlcost"}


def test_catalog_includes_all_builtin_sources_and_each_protocol_once():
    runner = CliRunner()
    result = runner.invoke(main, ["datasets", "catalog", "--format", "json"])
    assert result.exit_code == 0, result.output
    records = json.loads(result.output)
    entries = {record["name"]: record for record in records}
    assert len(records) == len(entries)
    assert PRESETS | MANUAL <= entries.keys()
    for name in PRESETS:
        assert entries[name]["access"] == "download"
        assert entries[name]["source_url"] == datasets.get_dataset_preset(name)["url"]
        assert entries[name]["task_families"] == list(datasets.dataset_preset_task_families(name))
    for name in MANUAL:
        assert entries[name]["access"] == "manual"
        assert entries[name]["task_families"]
    assert entries["bigclonebench_v2"]["pilot"] is True
    assert entries["irplag"]["task_families"] == ["pair", "retrieval"]
    for kind in ("retrieval", "pair_classification"):
        assert datasets.get_dataset_entry("irplag") in datasets.registered_datasets(dataset_kind=kind)
    result = runner.invoke(main, ["datasets", "catalog", "--task-type", "plagiarism"])
    assert result.exit_code == 0, result.output
    names = [row.split("\t")[0] for row in result.output.splitlines()]
    assert PRESETS <= set(names) and not MANUAL.intersection(names)
    assert names.count("irplag") == 1 and "pair,retrieval" in result.output


def test_catalog_reflects_preset_overrides_without_resolving_or_exposing_secrets(monkeypatch):
    monkeypatch.setattr(datasets, "_DATASET_PRESETS", {})
    preset = {"identifier": "/PRIVATE/input", "token": "PRIVATE", "adapter_options": {"note": "PRIVATE"}}
    datasets.register_dataset_preset("example", preset)
    assert datasets.get_dataset_entry("example").task_families == ("pair",)
    datasets.register_dataset_preset("example", {**preset, "task_family": "retrieval"}, overwrite=True)
    result = CliRunner().invoke(main, ["datasets", "catalog", "--format", "json"])
    assert result.exit_code == 0, result.output
    assert "PRIVATE" not in result.output
    entries = [row for row in json.loads(result.output) if row["name"] == "example"]
    assert len(entries) == 1 and entries[0]["task_families"] == ["retrieval"]


@pytest.fixture
def pair_root(tmp_path):
    return datasets.write_pair_dataset(
        tmp_path / "input",
        [{"file_id": name, "text": name} for name in ("a", "b", "c")],
        [{"left_id": "a", "right_id": "b", "label": 1}],
        metadata={"name": "sample"},
    ).root


@pytest.mark.parametrize(("labels", "valid", "invalid", "missing"), [
    (["1", "0", "2"], 2, 1, 0),
    (["yes", "no", "bad", " ", ""], 2, 1, 2),
    (["", "   "], 0, 0, 2),
    (["NA", "NaN", "inf", "1.1", "-1"], 0, 5, 0),
    (["plagiarised", "non_plagiarized", "0.0", "1.0"], 4, 0, 0),
    ([], 0, 0, 0),
])
def test_validation_labels_partition_every_row_like_the_loader(pair_root, labels, valid, invalid, missing):
    pd.DataFrame({"left_id": "a", "right_id": "b", "label": labels}).to_csv(pair_root / "pairs.csv", index=False)
    report = validate_dataset_report(pair_root)
    counts = report["counts"]
    assert counts["pairs"] == len(labels) == valid + invalid + missing
    assert counts["valid_pair_labels"] == valid == counts["positive_pairs"] + counts["negative_pairs"]
    assert counts["invalid_pair_labels"] == invalid
    assert counts["missing_pair_labels"] == missing
    issues = {row["code"]: row["count"] for row in report["issues"]}
    assert issues.get("missing_pair_labels", 0) == missing
    assert issues.get("invalid_pair_labels", 0) == invalid
    if invalid or missing:
        assert report["status"] == "error"
        with pytest.raises(ValueError, match="Binary labels"):
            datasets.load_pair_dataset(pair_root)
    else:
        assert report["error_count"] == 0
        assert len(datasets.load_pair_dataset(pair_root).pairs) == valid


@pytest.mark.parametrize(("rows", "code"), [
    ("left_id,right_id,label\na,b,1\na,c,0\nb,c,2\n", "invalid_pair_labels"),
    ("left_id,right_id,label\na,missing,1\n", "unknown_pair_file_ids"),
    ("left_id,right_id\na,b\n", "missing_columns"),
])
def test_cli_emits_complete_report_before_failure(tmp_path, pair_root, rows, code):
    (pair_root / "pairs.csv").write_text(rows, encoding="utf-8")
    output = tmp_path / "report"
    command = ["datasets", "validate", str(pair_root), "--format", "json"]
    assert CliRunner().invoke(main, command).exit_code == 1
    result = CliRunner().invoke(main, [*command, "--output-dir", str(output)])
    assert result.exit_code == 1
    summary = json.loads(result.output)
    assert summary["status"] == "error"
    assert len(list(output.iterdir())) == 4
    report = json.loads((output / "dataset_validation_report.json").read_text())
    assert code in {issue["code"] for issue in report["issues"]}
    counts = summary["counts"]
    assert sum(counts[f"{key}_pair_labels"] for key in ("valid", "invalid", "missing")) == counts["pairs"]


def test_report_mode_writes_artifacts_for_incomplete_manifests(tmp_path):
    source = tmp_path / "incomplete"
    source.mkdir()
    (source / "metadata.json").write_bytes(b"\xff")
    result = CliRunner().invoke(main, ["datasets", "validate", str(source), "--output-dir", str(tmp_path / "out")])
    assert result.exit_code == 1 and "status=error" in result.output
    report = json.loads((tmp_path / "out" / "dataset_validation_report.json").read_text())
    assert {issue["code"] for issue in report["issues"]} == {"invalid_metadata", "unknown_dataset_kind"}
