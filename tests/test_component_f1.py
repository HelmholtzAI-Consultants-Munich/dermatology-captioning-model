import pytest

from dermcap.metrics.concept_match import precision_recall_f1

pytest.importorskip("sentence_transformers")

PERFECT = "<d>Multiple</d> <c>papules</c> on the <l>cheeks</l>."


def test_identical_caption_scores_one():
    out = precision_recall_f1(PERFECT, PERFECT)
    assert out["precision"] == pytest.approx(1.0)
    assert out["recall"] == pytest.approx(1.0)
    assert out["f1"] == pytest.approx(1.0)


def test_superfluous_component_lowers_precision_only():
    noisy = "<d>Multiple</d> <c>papules</c> <c>ulcer</c> on the <l>cheeks</l>."
    out = precision_recall_f1(noisy, PERFECT)
    assert out["precision"] < 1.0
    assert out["recall"] == pytest.approx(1.0)
    assert out["tagged"] == 4
    assert out["reference"] == 3


def test_missing_component_lowers_recall_only():
    sparse = "<d>Multiple</d> <c>papules</c>."
    out = precision_recall_f1(sparse, PERFECT)
    assert out["precision"] == pytest.approx(1.0)
    assert out["recall"] < 1.0


def test_untagged_caption_scores_zero_recall():
    out = precision_recall_f1("Multiple papules on the cheeks.", PERFECT)
    assert out["recall"] == pytest.approx(0.0)
    assert out["f1"] == pytest.approx(0.0)
