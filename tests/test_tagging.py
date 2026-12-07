from dermcap.tagging import (components, is_balanced, normalise, preserves_text,
                             strip_tags)

CAPTION = ("On the <l>cheek</l>, <d>grouped</d> <c>erythematous</c> "
           "<c>papules</c> with scattered similar <c>papules</c>.")


def test_components_group_by_type():
    found = components(CAPTION)
    assert found["locations"] == ["cheek"]
    assert found["distributions"] == ["grouped"]
    assert found["concepts"] == ["erythematous", "papules"]


def test_repeated_component_counts_once():
    assert components(CAPTION)["concepts"].count("papules") == 1
    assert len(components(CAPTION, unique=False)["concepts"]) == 3


def test_strip_tags_leaves_the_prose():
    assert strip_tags(CAPTION) == (
        "On the cheek, grouped erythematous papules with scattered similar papules.")


def test_balance_detects_a_missing_closer():
    assert is_balanced(CAPTION)
    assert not is_balanced("a <c>papule")


def test_text_preservation_check():
    assert preserves_text("a <c>papule</c>", "a papule")
    assert not preserves_text("a <c>papule</c>!", "a papule")


def test_normalise_repairs_doubled_and_uppercase_tags():
    assert normalise("<c><c>erythema</c></c>") == "<c>erythema</c>"
    assert normalise("<c>erythema</C>") == "<c>erythema</c>"
