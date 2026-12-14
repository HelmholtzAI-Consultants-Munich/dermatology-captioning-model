import numpy as np
import pytest

from dermcap.analysis.clinical import retention
from dermcap.data.skin_tone import parse_tone
from dermcap.metrics.agreement import auc, component_roc, derived_f1
from dermcap.metrics.reference_points import two_level_bootstrap


def test_derived_f1_counts_verdicts():
    out = derived_f1(["keep", "keep", "remove"], ["missing one"])
    assert out["precision"] == pytest.approx(2 / 3)
    assert out["recall"] == pytest.approx(2 / 3)
    assert out["unchanged"] is False


def test_derived_f1_marks_untouched_caption():
    out = derived_f1(["keep", None], [])
    assert out["kept"] == 2
    assert out["unchanged"] is True
    assert out["f1"] == pytest.approx(1.0)


def test_auc_separates_and_handles_ties():
    assert auc([1.0, 0.9], [0.1, 0.2]) == pytest.approx(1.0)
    assert auc([0.5], [0.5]) == pytest.approx(0.5)
    assert np.isnan(auc([], [0.1]))


def test_component_roc_recovers_perfect_separation():
    out = component_roc([0.9, 0.8, 0.1, 0.2],
                        ["keep", "keep", "remove", "remove"],
                        ["a", "b", "a", "b"], replicates=200)
    assert out["auc"] == pytest.approx(1.0)
    assert out["n_kept"] == 2 and out["n_removed"] == 2


def test_two_level_bootstrap_signs_and_shape_check():
    first = np.full((5, 20), 0.5)
    second = np.full((5, 20), 0.4)
    out = two_level_bootstrap(first, second, replicates=200)
    assert out["estimate"] == pytest.approx(0.1)
    assert out["low"] == pytest.approx(0.1) and out["high"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        two_level_bootstrap(first, np.full((5, 19), 0.4), replicates=10)


def test_retention_accepts_text_and_component_lists():
    tagged = "<c>papules</c> on the <l>cheeks</l>"
    same = {"concepts": ["papules"], "locations": ["cheeks"], "distributions": []}
    out = retention([(tagged, same)])
    assert out["all"]["f1"] == pytest.approx(1.0)
    assert out["all"]["kept"] == 2


def test_parse_tone_reads_and_rejects():
    assert parse_tone('{"scale": 4, "valid_scale": true}') == {"scale": 4, "valid": True}
    assert parse_tone('```json\n{"scale": 2, "valid_scale": false}\n```')["scale"] == 2
    assert parse_tone('{"scale": 11, "valid_scale": true}') is None
    assert parse_tone("not json") is None
