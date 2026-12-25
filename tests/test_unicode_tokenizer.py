import warnings

import pytest

from matheel import similarity
from matheel.benchmark_protocol import method_configuration_id
from matheel.datasets import write_pair_dataset
from matheel.evaluation import score_pair_dataset


def test_raw_v2_preserves_mixed_identifiers_and_every_nonspace_character():
    code = "int café_2 = 名Value3 + مرحبا + ١٢; e\u0301 🐍"
    tokens = similarity.tokenize_for_lexical_matching(code, "raw-v2")
    assert tokens[:9] == ["int", "café_2", "=", "名Value3", "+", "مرحبا", "+", "١٢", ";"]
    assert "".join(tokens) == "".join(code.split())
    ascii_code = "_foo123 = 12 + x;"
    assert similarity.tokenize_for_lexical_matching(ascii_code, "raw-v2") == (
        similarity.tokenize_for_lexical_matching(ascii_code, "raw")
    )


@pytest.mark.parametrize("feature", ["winnowing", "gst"])
def test_unicode_identifiers_survive_pairwise_and_prepared_scoring(tmp_path, feature):
    options = {"feature_weights": {feature: 1}, "lexical_tokenizer": "raw-v2"}
    assert similarity.calculate_similarity("返還", "مرحبا", **options) == 0
    assert similarity.calculate_similarity("返還", "返還", **options) == 1
    assert similarity.calculate_similarity("返還", "", **options) == 0
    dataset = write_pair_dataset(
        tmp_path / "pairs",
        files=[{"file_id": "a", "text": "返還"}, {"file_id": "b", "text": "مرحبا"}],
        pairs=[{"left_id": "a", "right_id": "b", "label": 0}],
    )
    assert score_pair_dataset(dataset, similarity_options=options)["similarity_score"].tolist() == [0]


def test_legacy_raw_warns_on_lost_text_and_preserves_default_scores_and_identity():
    with pytest.warns(RuntimeWarning, match="nonblank.*raw-v2"):
        assert similarity.calculate_similarity("返還", "مرحبا", feature_weights={"winnowing": 1}) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for mode in ("raw", "raw-v2"):
            assert similarity.calculate_similarity("", "  \n", lexical_tokenizer=mode, feature_weights={"winnowing": 1}) == 1
    assert method_configuration_id({}) == method_configuration_id({"similarity_options": {"lexical_tokenizer": "raw"}})
    assert method_configuration_id({}) != method_configuration_id({"similarity_options": {"lexical_tokenizer": "raw-v2"}})


def test_unavailable_parser_does_not_silently_change_tokenizer(monkeypatch):
    monkeypatch.setattr("matheel.code_metrics._resolve_tsed_parser", lambda language: None)
    with pytest.raises(ValueError, match="tokenization is unavailable"):
        similarity.tokenize_for_lexical_matching("返還", "parser", code_language="python")
    assert similarity.tokenize_for_lexical_matching("返還", "raw-v2") == ["返還"]
