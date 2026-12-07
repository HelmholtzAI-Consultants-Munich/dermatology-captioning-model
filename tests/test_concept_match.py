import pytest

from dermcap.metrics.concept_match import score, score_binary

REFERENCE = "<d>Multiple</d> <c>papules</c> on the <l>cheeks</l>."


def test_identical_captions_score_one():
    assert score_binary(REFERENCE, REFERENCE) == pytest.approx(1.0)


def test_empty_against_empty_agrees():
    assert score_binary("no dermatological findings", "nothing visible") == pytest.approx(1.0)


def test_surplus_component_lowers_the_score():
    longer = REFERENCE[:-1] + " and <c>scaling</c>."
    assert score_binary(longer, REFERENCE) < 1.0


def test_omitted_component_lowers_the_score():
    shorter = "<d>Multiple</d> <c>papules</c>."
    assert score_binary(shorter, REFERENCE) < 1.0


def test_components_match_only_within_their_type():
    swapped = "<d>cheeks</d> <c>papules</c> on the <l>Multiple</l>."
    assert score_binary(swapped, REFERENCE) < 1.0


def test_the_metric_does_not_bind_a_concept_to_a_location():
    reference = ("<d>Multiple</d> <c>papules</c> on the <l>cheeks</l> and a "
                 "<d>solitary</d> <c>ulcer</c> on the <l>chin</l>.")
    inverted = ("<d>Solitary</d> <c>papules</c> on the <l>chin</l> and "
                "<d>multiple</d> <c>ulcer</c> on the <l>cheeks</l>.")
    assert score_binary(inverted, reference) == pytest.approx(1.0)
