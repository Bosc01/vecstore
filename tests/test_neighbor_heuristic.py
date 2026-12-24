"""The neighbor heuristic is written to be fast. This checks it against the
paper's Algorithm 4 written the slow, obvious way."""
import numpy as np
from hypothesis import given, settings, strategies as st

from vecstore.hnsw import HNSWIndex


def algorithm_4(vectors, d_query, M):
    order = sorted(range(len(vectors)), key=lambda i: d_query[i])
    if len(order) <= M:
        return order
    pairwise = 1.0 - vectors[order] @ vectors[order].T
    kept, pruned = [], []
    for i, node in enumerate(order):
        if len(kept) == M:
            break
        if all(pairwise[i, j] >= d_query[node] for j in kept):
            kept.append(i)
        else:
            pruned.append(i)
    return [order[i] for i in (kept + pruned)[:M]]


@given(st.integers(1, 40), st.integers(2, 12), st.integers(1, 5), st.integers(1, 16),
       st.integers(0, 2**31 - 1))
@settings(max_examples=200, deadline=None)
def test_matches_the_paper(n, dim, clusters, M, seed):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((clusters, dim))
    vectors = centers[rng.integers(clusters, size=n)] + 0.3 * rng.standard_normal((n, dim))
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
    query = vectors[0] + 0.1 * rng.standard_normal(dim).astype(np.float32)
    query = (query / np.linalg.norm(query)).astype(np.float32)

    index = HNSWIndex(dim=dim, M=M, heuristic_select=True)
    index._mat = vectors
    distances = dict(enumerate((1.0 - vectors @ query).tolist()))

    assert index._select_neighbors(query, list(range(n)), M, distances) == algorithm_4(vectors, distances, M)
