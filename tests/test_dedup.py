from dermcap.data.dedup import deduplicate, groups, hamming


def test_hamming_counts_differing_bits():
    assert hamming(0b1011, 0b1001) == 1
    assert hamming(0, 0) == 0


def test_groups_links_near_duplicates():
    hashes = {"a": 0b1111, "b": 0b1110, "c": 0b0000}
    assert groups(hashes, threshold=1) == [["a", "b"]]


def test_deduplicate_keeps_the_evaluation_copy():
    partitions = {"train": ["a"], "test": ["b"]}
    kept, dropped = deduplicate(partitions, {"a": 0b1111, "b": 0b1110}, threshold=1)
    assert kept["test"] == ["b"] and kept["train"] == [] and dropped == ["a"]
