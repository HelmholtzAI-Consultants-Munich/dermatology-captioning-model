import pytest

from dermcap.metrics.baselines import (bleu1, edit_distance, levenshtein, plain,
                                       rouge1, score_batch)

TAGGED = "<d>Multiple</d> <c>papules</c> on the <l>cheeks</l>."
PLAIN = "Multiple papules on the cheeks."


def test_plain_strips_tags_and_collapses_space():
    assert plain(TAGGED) == PLAIN
    assert plain("  <c>a</c>   <c>b</c>  ") == "a b"


def test_edit_distance_known_values():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0


def test_levenshtein_ignores_tags():
    assert levenshtein(TAGGED, PLAIN) == pytest.approx(1.0)
    assert 0.0 <= levenshtein("a totally different sentence", PLAIN) < 1.0


def test_bleu_and_rouge_peak_on_identical_text():
    assert bleu1(TAGGED, PLAIN) == pytest.approx(1.0, abs=1e-6)
    assert rouge1(TAGGED, PLAIN) == pytest.approx(1.0)


def test_score_batch_dispatches_and_rejects_unknown():
    assert score_batch([TAGGED], [PLAIN], "levenshtein") == [pytest.approx(1.0)]
    with pytest.raises(KeyError):
        score_batch([TAGGED], [PLAIN], "nonesuch")
