"""Regression tests for the model identity recorded by each leaderboard API."""

import json
import sys
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest

from matheel import similarity
from matheel.benchmark_protocol import freeze_benchmark_protocol, run_benchmark_protocol
from matheel.datasets import write_pair_dataset
from matheel.leaderboard import leaderboard_payload, run_leaderboard


MODEL = {"model_name": "owner/model", "vector_backend": "sentence_transformers"}


@pytest.fixture
def manifest(tmp_path):
    root = tmp_path / "pairs"
    write_pair_dataset(
        root,
        files=[{"file_id": "a", "text": "one"}, {"file_id": "b", "text": "two"}],
        pairs=[{"left_id": "a", "right_id": "b", "label": 1}],
    )
    return {"domain": "plagiarism", "datasets": [{
        "name": "pairs", "path": str(root), "task": "pair", "split": "test",
        "source_url": "https://example.org/data", "source_revision": "c" * 40,
    }]}


@pytest.mark.parametrize("weights", [None, {}, [], "", "semantic=1", [["semantic", 1]]])
def test_frozen_embedding_policy_uses_the_scorers_effective_weights(manifest, weights):
    protocol = freeze_benchmark_protocol(manifest)
    with pytest.raises(ValueError, match="immutable.*model_revision"):
        run_benchmark_protocol(protocol, [{**MODEL, "feature_weights": weights}])


@pytest.mark.parametrize("frozen", [False, True])
def test_loader_uses_declared_cached_or_downloaded_revision(manifest, tmp_path, monkeypatch, frozen):
    revisions = ["a" * 40, "b" * 40]
    snapshots = tmp_path / "cache"
    attempts = []

    def snapshot_download(*, repo_id, revision, local_files_only=False, **kwargs):
        attempts.append((repo_id, revision, local_files_only))
        if local_files_only and revision == revisions[1]:
            raise OSError("not cached")
        path = snapshots / revision
        path.mkdir(parents=True)
        return str(path)

    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    loader = Mock(return_value=None)
    monkeypatch.setattr(similarity, "load_backend_model", loader)
    monkeypatch.setattr(similarity, "build_document_embeddings", lambda model, texts, **kw: np.ones((len(texts), 2)))
    methods = [
        {**MODEL, "name": revision[0], "model_revision": revision, "feature_weights": {}}
        for revision in revisions
    ]
    if frozen:
        report, _ = run_benchmark_protocol(freeze_benchmark_protocol(manifest), methods)
    else:
        report, _ = run_leaderboard({**manifest, "algorithms": methods})
    assert attempts == [
        ("owner/model", revisions[0], True),
        ("owner/model", revisions[1], True),
        ("owner/model", revisions[1], False),
    ]
    assert [call.args[0] for call in loader.call_args_list] == [str(snapshots / rev) for rev in revisions]
    assert report["aggregate"]["eligible"].all()
    assert report["aggregate"]["algorithm_id"].nunique() == 2
    payload = leaderboard_payload(report)
    recorded = payload["manifest"]["algorithms"]
    assert [method["model_revision"] for method in recorded] == revisions
    assert all(method["similarity_options"]["model_name"] == MODEL["model_name"] for method in recorded)
    assert str(snapshots) not in json.dumps(payload)


@pytest.mark.parametrize("overrides", [
    {"model_revision": "main"},
    {"model_revision": ""},
    {"vector_backend": "auto"},
    {"feature_weights": {"levenshtein": 1}},
    {"vector_backend": "static_hash"},
])
def test_ordinary_leaderboard_rejects_unusable_revisions(manifest, overrides):
    method = {**MODEL, "model_revision": "a" * 40, **overrides}
    with pytest.raises(ValueError, match="model_revision|explicit vector_backend"):
        run_leaderboard({**manifest, "algorithms": [method]})


def test_frozen_local_methods_need_no_hub_revision(manifest, tmp_path):
    custom = tmp_path / "custom.py"
    custom.write_text("def score_pair(code_a, code_b): return 0.75\n")
    methods = [
        {"name": "custom", "algorithm_path": str(custom)},
        {"name": "static", "vector_backend": "static_hash", "feature_weights": {}},
        {"name": "lexical", "feature_weights": "levenshtein=1"},
    ]
    protocol = freeze_benchmark_protocol(manifest)
    report, _ = run_benchmark_protocol(protocol, methods)
    assert report["aggregate"]["eligible"].all()
    with pytest.raises(ValueError, match="model_revision"):
        run_benchmark_protocol(protocol, [{**methods[0], "model_revision": "a" * 40}])
