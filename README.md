# Vector Retrieval Engine

A vector search engine built from scratch in Python: brute force and HNSW, benchmarked
against FAISS with recall measured against exact ground truth.

## What this is

I implemented brute force vector search and HNSW (Hierarchical Navigable Small World) from
scratch to understand what production vector databases like FAISS, Pinecone, and Weaviate do
under the hood. The project came out of my published RAG paper (IEEE MIT URTC 2025) where I
used FAISS as a black box. This is the answer to the question: do I actually know what FAISS
is doing?

## Benchmark results

Apple M5 Air, 24GB RAM, Python 3.12, numpy 2.5.2, faiss-cpu 1.15.0 pinned to one thread.
dim=128, top_k=10, 2000 queries over an i.i.d. Gaussian corpus normalized to unit length.
Recall@10 is measured against exact inner-product ground truth (IndexFlatIP). Produced by
`python compare.py --n 10000` and `--n 100000`. Latencies on a working laptop drift by tens
of percent between runs; read the ratios, not the third decimal. Where a comparison is
load-bearing, this README cites interleaved best-of-3 runs from a single process and says so.

| Algorithm            | p50 @ 10k | recall@10 @ 10k | p50 @ 100k | recall@10 @ 100k |
|----------------------|-----------|-----------------|------------|------------------|
| BruteForce (Python)  | 0.09 ms   | 1.000           | 4.11 ms    | 1.000            |
| HNSW (Python, mine)  | 0.77 ms   | 0.601           | 1.52 ms    | 0.180            |
| FAISS Flat (C++)     | 0.11 ms   | 1.000           | 2.77 ms    | 1.000            |
| FAISS HNSW (C++)     | 0.05 ms   | 0.563           | 0.19 ms    | 0.164            |

An earlier version of this README headlined a 347x speedup of FAISS HNSW over Python brute
force at 1M vectors. That number compared two indexes I did not write, against a brute force
whose query path wasted time recomputing corpus norms on every call, and it came out of a
harness that called `.search()` twice per FAISS query (inflating every FAISS latency 1.67x)
and read percentiles one rank too high. All numbers above come from the fixed harness. The
table stops at n=100k: a 100k build takes 153 to 287 s in a Python loop depending on machine
load, which extrapolates to roughly an hour at 1M.

Two things in this table deserve attention. First, my brute force matches FAISS Flat at 10k
(0.09 versus 0.11 ms): a single matmul over a contiguous unit-norm numpy matrix runs on
Apple's Accelerate BLAS, and at a size that stays cache-friendly that is hard to beat from a
per-query C++ scan. FAISS Flat pulls ahead at 100k. Second, both HNSW implementations
collapse to under 0.19 recall at 100k. That is not a bug in either one, and most of it is
the test data: random vectors have no cluster structure for a graph to follow. With the same
settings and the same number of vectors, my index scores 0.756 on real word embeddings. The
numbers are in "Real embeddings change the result" below.

## My HNSW versus FAISS HNSW

At matched M=16, efConstruction=50, efSearch=50, n=10k: my index scores 0.601 recall@10 to
FAISS's 0.563, and FAISS answers about 15x faster (0.05 versus 0.77 ms p50). The speed gap
is C++ with SIMD and cache-friendly layout versus a Python interpreter loop; both walk the
same layered-graph algorithm. The recall gap is a deliberate wiring choice, measured in
"Two wiring decisions" below. At 100k the recall ordering holds (0.180 mine, 0.164 FAISS).

My recall lead exists on random vectors only. On 100,000 GloVe word vectors with the same
settings, FAISS finds 0.859 and my default finds 0.756, for about the same work (814 and 821
distance calculations per query). The next section has the full comparison.

## Real embeddings change the result

Four builds, each changing one more setting, on two kinds of data. `baseline` is the default
of `HNSWIndex`: M=16, ef_construction=50, nearest-M neighbor selection. Each row keeps the
changes of the rows above it. Cost is the number of distance calculations per query, which
does not depend on the machine or its load. FAISS reports the same count.

**gaussian, n=10,000**: recall@10 (distance calculations per query)

| Build | ef=50 | ef=100 | ef=200 | ef=400 | FAISS, same M and ef_construction, ef=50 |
|---|---|---|---|---|---|
| baseline | 0.601 (1,525) | 0.794 (2,574) | 0.934 (4,270) | 0.990 (6,471) | 0.563 (1,417) |
| + neighbor heuristic | 0.605 (1,560) | 0.801 (2,626) | 0.940 (4,343) | 0.990 (6,561) | 0.563 (1,417) |
| + ef_construction 200 | 0.646 (1,566) | 0.838 (2,644) | 0.961 (4,383) | 0.997 (6,625) | 0.610 (1,431) |
| + M 32 | 0.852 (2,699) | 0.968 (4,397) | 0.998 (6,585) | 1.000 (8,600) | 0.818 (2,504) |

**gaussian, n=100,000**: recall@10 (distance calculations per query)

| Build | ef=50 | ef=100 | ef=200 | ef=400 | FAISS, same M and ef_construction, ef=50 |
|---|---|---|---|---|---|
| baseline | 0.181 (1,882) | 0.299 (3,375) | 0.463 (6,057) | 0.653 (11,015) | 0.164 (1,717) |
| + neighbor heuristic | 0.186 (1,919) | 0.314 (3,451) | 0.478 (6,176) | 0.673 (11,247) | 0.164 (1,717) |
| + ef_construction 200 | 0.233 (1,938) | 0.379 (3,458) | 0.565 (6,212) | 0.769 (11,331) | 0.204 (1,752) |
| + M 32 | 0.430 (3,651) | 0.622 (6,415) | 0.818 (11,514) | 0.947 (20,664) | 0.391 (3,326) |

**glove, n=10,000**: recall@10 (distance calculations per query)

| Build | ef=50 | ef=100 | ef=200 | ef=400 | FAISS, same M and ef_construction, ef=50 |
|---|---|---|---|---|---|
| baseline | 0.889 (649) | 0.926 (1,008) | 0.950 (1,575) | 0.964 (2,448) | 0.928 (678) |
| + neighbor heuristic | 0.963 (893) | 0.988 (1,452) | 0.997 (2,330) | 0.999 (3,644) | 0.928 (678) |
| + ef_construction 200 | 0.974 (980) | 0.994 (1,606) | 0.999 (2,576) | 1.000 (3,983) | 0.958 (898) |
| + M 32 | 0.990 (1,454) | 0.998 (2,273) | 1.000 (3,454) | 1.000 (5,011) | 0.974 (1,150) |

**glove, n=100,000**: recall@10 (distance calculations per query)

| Build | ef=50 | ef=100 | ef=200 | ef=400 | FAISS, same M and ef_construction, ef=50 |
|---|---|---|---|---|---|
| baseline | 0.756 (821) | 0.808 (1,288) | 0.851 (2,096) | 0.881 (3,475) | 0.859 (814) |
| + neighbor heuristic | 0.905 (1,084) | 0.950 (1,827) | 0.975 (3,141) | 0.988 (5,436) | 0.859 (814) |
| + ef_construction 200 | 0.929 (1,186) | 0.968 (2,027) | 0.987 (3,520) | 0.995 (6,106) | 0.909 (1,062) |
| + M 32 | 0.964 (1,957) | 0.985 (3,305) | 0.996 (5,617) | 0.999 (9,442) | 0.939 (1,492) |

What the tables show:

- **The neighbor heuristic is the fix for real data.** On 100,000 GloVe vectors at ef=50 it
  moves recall from 0.756 to 0.905, for 1,084 distance calculations in place of 821. The fair
  comparison is at similar work: the default at ef=100 needs 1,288 calculations to reach
  0.808, and the heuristic at ef=50 needs 1,084 to reach 0.905.
- **My default loses to FAISS on real data.** FAISS uses the heuristic and my default does
  not. With the heuristic on, my index finds 0.905 to FAISS's 0.859 at ef=50, but it also does
  more work (1,084 calculations to 814), so that is not a like-for-like win.
- **The heuristic changes little on random vectors.** At 100,000 vectors and ef=50 it moves
  recall from 0.181 to 0.186.
- **The low recall at 100,000 comes mostly from the random data.** The same default build
  finds 0.181 on random vectors and 0.756 on GloVe. The main table above says 0.180 for the
  random case. That is a separate run on a different machine, and rounding can move the last
  digit.

The random vectors and queries are the ones `compare.py` uses (dim=128). The real data is
GloVe, `glove-wiki-gigaword-100`: 400,000 word vectors with dim=100, from the
[gensim-data release](https://github.com/piskvorky/gensim-data/releases/tag/glove-wiki-gigaword-100),
under the Public Domain Dedication and License (PDDL). Vectors are normalized to unit length,
and the 2,000 GloVe queries are words that are not in the index. Settings were picked on
separate tuning queries, 500 other GloVe words that appear in neither the index nor the
reported queries. The saved runs are in `benchmarks/results/`, and a test fails if these
tables stop matching them.

Not measured: query latency in milliseconds for the new settings. These tables count work,
so they do not support any claim about faster searches. The latency tables in this README all
use the default build on random vectors.

## ef_search is an operating point, not a constant

Sweep of ef_search over [10, 25, 50, 100, 200, 400] at n=10k, both implementations at
matched M=16 and efConstruction=50, ground truth from IndexFlatIP, 200 queries
(`python benchmarks/recall_curve.py`):

| ef_search | HNSW (Python) recall@10 | HNSW (Python) p50 | FAISS HNSW recall@10 | FAISS HNSW p50 |
|-----------|-------------------------|-------------------|----------------------|----------------|
| 10        | 0.239                   | 0.129 ms          | 0.215                | 0.008 ms       |
| 25        | 0.426                   | 0.253 ms          | 0.384                | 0.016 ms       |
| 50        | 0.623                   | 0.451 ms          | 0.562                | 0.028 ms       |
| 100       | 0.803                   | 0.761 ms          | 0.768                | 0.055 ms       |
| 200       | 0.933                   | 1.341 ms          | 0.928                | 0.115 ms       |
| 400       | 0.987                   | 2.302 ms          | 0.986                | 0.249 ms       |

![recall vs latency](benchmarks/recall_vs_latency.png)

Both curves climb the same shape; the horizontal offset is the constant-factor language gap.
My curve sits slightly above FAISS at every point on this random corpus. On GloVe, FAISS
leads my default build at every ef from 50 to 400. Quoting a recall number without its ef is
meaningless; pick the operating point the application needs.

A note on absolute recall: an i.i.d. Gaussian corpus in 128 dimensions makes nearest
neighbours nearly indistinguishable. The mean similarity margin between the true rank-1 and
rank-10 neighbour is 0.063 at n=10k and 0.053 at n=100k on this data, so recall@10 looks
pessimistic here for every method compared to real embedding corpora, which have cluster
structure. The GloVe tables above measure that difference.

## What happens at 100k, and where the crossover really sits

Measured in one process, interleaved, best of 3 passes, 200 queries:

| Operating point           | p50      | recall@10 |
|---------------------------|----------|-----------|
| BruteForce (exact)        | 1.98 ms  | 1.000     |
| HNSW ef=50                | 1.04 ms  | 0.186     |
| HNSW ef=100               | 1.78 ms  | 0.301     |
| HNSW ef=200               | 3.47 ms  | 0.464     |
| HNSW ef=400               | 7.01 ms  | 0.662     |

At 100k my HNSW is only faster than brute force at operating points that return garbage. At
equal latency (ef between 100 and 200) it finds under half of the true top-10. Matching the
recall of the 10k operating point, about 0.62, requires ef=400 and runs 3.5x slower than the
exact scan. The graph index has not usefully crossed over by 100k on this corpus at all.

That statement used to be very different, and the difference is the bug. Before this round
of fixes, `VectorStore.search` recomputed every corpus norm on every query, dragging its p50
from 0.53 to a measured 6.57 ms at 100k (paired best-of-3: fixed version 0.08 and 1.25 ms at
10k and 100k). Against that handicapped baseline, my HNSW at ef=50 broke even around n=13k,
interpolating the measured brute-force line, and the old README treated the approximate
index as the obvious winner from 10k up. The early crossover was a property of the bug, not
of the algorithms. The honest lesson: a correct exact scan over a contiguous matrix is hard
to beat until the corpus is far larger than the broken baseline suggested, and when the
graph does win on raw latency, check what recall it is winning at.

## Two wiring decisions, measured

Both measured at n=10k, ef=50, topology seed 42, paired best-of-3 runs.

**Layer-0 link count.** The paper's Algorithm 1 gives a newly inserted node M links at every
layer and uses M_max0=2M only as the pruning cap on existing nodes. My default gives the new
node M_max0=32 links at layer 0, which saturates the bottom layer: mean out-degree 32.0
versus 25.4 under the paper's rule. Measured: recall@10 0.623 versus 0.545, p50 0.73 versus
0.65 ms, build 6.9 versus 7.8 s. The saturated version ships as the default
(`layer0_full_links=True`) because it buys 0.078 recall for about 13% query latency; the
paper's behavior stays behind the flag. This one flag also explains most of my recall edge
over FAISS on random vectors: under the paper's rule my index lands at 0.545, within 0.02
of FAISS's 0.563.

**Neighbor selection heuristic.** The paper's Algorithm 4 keeps a candidate only if it is
closer to the query than to any already-selected neighbor, preserving long-range links
between clusters, and refills from the pruned pile up to M. Implemented behind
`heuristic_select=True`. Measured effect: recall@10 0.623 to 0.619 on topology seed 42, and
0.616 to 0.622 on seed 7. The delta is inside seed-to-seed noise because this corpus is
i.i.d. Gaussian: there are no clusters whose bridge links the heuristic could protect. On
real embeddings the result is different: 0.756 to 0.905 on 100,000 GloVe vectors at ef=50.
hnswlib and FAISS use the heuristic. Plain nearest-M is still the default here, and the
heuristic makes builds slower.

## Deletes do not exist in HNSW

Re-adding an existing doc_id tombstones the old node: it stays in the graph as a routing
waypoint and is filtered out of results, so a doc can never appear twice. This mirrors
production systems: HNSW has no clean delete, so real deployments tombstone and periodically
rebuild the index. `len(index)` counts live docs. `search` guarantees exactly
min(top_k, len(index)) results, brute-forcing the remainder in the rare case the graph walk
comes back short.

## The five questions I can answer cold

1. The brute force index is a numpy matrix, normalized once at insert. Search is one matrix
   multiply plus argpartition. O(n) per query, exact results.

2. HNSW builds a layered directed graph. It trades recall for roughly O(log n) query time.
   ef_search moves along the recall/latency curve at query time without rebuilding.

3. The harness times each query with time.perf_counter and reports p50/p95/p99 through
   np.percentile. Percentiles matter because tail latency is what users feel. The old
   index-based percentile read one rank high at every level, and at 100 queries reported
   the maximum as p99.

4. My HNSW beats FAISS HNSW on recall at matched parameters on random vectors only (0.601
   versus 0.563 at ef=50, n=10k), because it wires a new node with M_max0=32 links at layer
   0 where the paper assigns M=16. Flip that one flag and my recall drops to 0.545, next to
   FAISS. On 100,000 real word vectors my default loses, 0.756 to 0.859: FAISS picks
   neighbors with the paper's heuristic and my default does not. Turning the heuristic on
   takes mine to 0.905, with more distance calculations than FAISS. The 15x speed gap the
   other way is C++ versus interpreter, not algorithm.

5. FAISS wins on speed through vectorized C++ and cache-friendly layout. My implementation
   exists to prove the algorithm is understood, not to replace FAISS.

## Project structure

    vecstore/store.py            Brute force index, unit-norm matrix, doubling buffer
    vecstore/hnsw.py             HNSW index, tombstoned re-adds, two wiring flags
    benchmarks/harness.py        p50/p95/p99 latency measurement
    benchmarks/recall_curve.py   ef_search sweep, markdown table + plot
    benchmarks/recall_study.py   Four builds on random and GloVe vectors, prints the tables
    benchmarks/results/          One JSON file per finished recall study run
    evaluation/metrics.py        Precision@K, Recall@K, MRR
    compare.py                   Latency + recall runner for all four indexes
    tests/                       pytest suite
    .github/workflows/ci.yml     Runs the test suite on every pull request

## How to run

    python3 -m venv venv
    ./venv/bin/pip install numpy faiss-cpu==1.15.0 pytest hypothesis matplotlib
    ./venv/bin/python -m pytest
    ./venv/bin/python compare.py --n 100000
    ./venv/bin/python benchmarks/recall_curve.py

The recall study needs the GloVe file for its real-data half. Each run writes one JSON file
per build to `benchmarks/results/`, replacing the saved one, and `table` prints the tables
above from those files:

    curl -L -o glove.gz https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz
    OMP_NUM_THREADS=1 ./venv/bin/python benchmarks/recall_study.py run gaussian 100000
    OMP_NUM_THREADS=1 ./venv/bin/python benchmarks/recall_study.py run glove 100000 --glove glove.gz
    ./venv/bin/python benchmarks/recall_study.py table

The test suite covers an exactness check of brute-force search against a pure-Python cosine
reference over 200 queries, hypothesis property tests over the graph invariants (degree
caps, layer nesting, entry point placement, layer-0 BFS reachability) and the search
contract (arity, ordering, uniqueness, score bounds), a check of the neighbor heuristic
against the paper's Algorithm 4 written the slow way, a check that the recall study tables
in this README match the saved runs, edge cases (empty index, single
vector, top_k > n, zero vectors, duplicate vectors, duplicate doc_ids, dim mismatch), and a
recall@10 >= 0.55 regression gate at n=10k ef=50 so a refactor that quietly breaks the
graph fails the build.
