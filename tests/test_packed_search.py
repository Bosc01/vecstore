"""pack() moves the search walk to C++. It has to find what the Python walk finds."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from vecstore import packed
from vecstore.hnsw import HNSWIndex


def build(n, dim, M=16, seed=0):
    rng = np.random.default_rng(seed)
    index = HNSWIndex(dim=dim, M=M, seed=seed)
    for doc_id, vector in enumerate(rng.standard_normal((n, dim))):
        index.add(doc_id, vector)
    return index, rng


def assert_same(a, b):
    assert [doc_id for doc_id, _ in a] == [doc_id for doc_id, _ in b]
    np.testing.assert_allclose([score for _, score in a], [score for _, score in b], atol=1e-6)


def exact_vectors(rng, n, dim, nonzero):
    """Rows with 4 or 16 entries of 1/2 or 1/4 (either sign) and zeros. Every distance is exact in
    float32, so rounding cannot make the two walks differ, and many distances are equal."""
    rows = np.zeros((n, dim), dtype=np.float32)
    for row in rows:
        row[rng.choice(dim, nonzero, replace=False)] = rng.choice([-1, 1], nonzero) / np.sqrt(nonzero)
    return rows


# a small M gives many layers, and the dims are below, at and above the 32 lanes of dot
@given(st.integers(1, 120), st.sampled_from([(5, 4), (32, 16), (33, 16), (100, 16)]), st.sampled_from([2, 4, 16]),
       st.sampled_from([1, 10, 50, 200]), st.integers(0, 2**31 - 1))
@settings(max_examples=100, deadline=None)
def test_finds_the_same_nodes_as_the_python_walk(n, shape, M, ef, seed):
    rng = np.random.default_rng(seed)
    index = HNSWIndex(dim=shape[0], M=M, seed=seed)
    for doc_id, vector in enumerate(exact_vectors(rng, n, *shape)):
        index.add(doc_id, vector)
    queries = exact_vectors(rng, 5, *shape)
    walks = [index._walk(q, ef) for q in queries]
    index.pack()
    for q, (nodes, distances) in zip(queries, walks):
        assert index._walk(q, ef)[1] == {node: distances[node] for node in nodes}


def test_equal_distances_keep_the_contract():
    index = HNSWIndex(dim=4)
    for doc_id in range(60):
        index.add(doc_id, [1.0, 0.0, 0.0, 0.0] if doc_id % 2 else [0.0, 0.0, 0.0, 0.0])
    index.pack()
    results = index.search([1.0, 0.0, 0.0, 0.0], top_k=40)
    assert len({doc_id for doc_id, _ in results}) == 40
    assert [score for _, score in results] == [1.0] * 30 + [0.0] * 10


def test_a_vector_replaced_after_pack_is_found():
    index, _ = build(50, 8)
    index.pack()
    index.add(3, np.ones(8))
    for _ in range(2):
        results = index.search(np.ones(8), top_k=50)
        assert results[0] == (3, pytest.approx(1.0))
        assert len({doc_id for doc_id, _ in results}) == 50
        index.pack()


def test_threads_can_search_two_indexes_at_once():
    large, rng = build(400, 16, seed=1)
    small, _ = build(40, 16, seed=2)
    jobs = [(index, q) for q in rng.standard_normal((200, 16)) for index in (large, small)]
    expected = [index.search(q) for index, q in jobs]
    large.pack()
    small.pack()
    with ThreadPoolExecutor(4) as pool:
        for got, want in zip(pool.map(lambda job: job[0].search(job[1]), jobs * 5), expected * 5):
            assert_same(got, want)


def test_an_empty_index_cannot_be_packed():
    with pytest.raises(ValueError):
        HNSWIndex(dim=4).pack()


def test_the_error_says_how_to_compile(monkeypatch, tmp_path):
    monkeypatch.setattr(packed, "LIBRARY", tmp_path / "walk.so")
    with pytest.raises(RuntimeError, match="run: make"):
        build(5, 4)[0].pack()
