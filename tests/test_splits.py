from dermcap.data.splits import pair_negative_captions, split_pool, stratified_candidates


def test_split_is_reproducible_and_complete():
    ids = [f"img{i}" for i in range(100)]
    a = split_pool(ids, seed=7)
    b = split_pool(ids, seed=7)
    assert a == b
    assert sum(len(v) for v in a.values()) == 100
    assert set().union(*a.values()) == set(ids)


def test_split_partitions_do_not_overlap():
    parts = split_pool([f"img{i}" for i in range(100)], seed=1)
    assert not set(parts["train"]) & set(parts["test"])


def test_negative_captions_cycle():
    assigned = pair_negative_captions(["a", "b", "c"], ["x", "y"])
    assert assigned == {"a": "x", "b": "y", "c": "x"}


def test_a_tone_with_too_few_candidates_is_left_out():
    pools = stratified_candidates({1: list("abcdef"), 2: ["a"]}, per_tone=3, seed=0)
    assert set(pools) == {1}
