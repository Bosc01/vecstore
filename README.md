# Vector Retrieval Engine

A vector search engine built from scratch: brute force and HNSW in Python, with an optional C++
version of HNSW, benchmarked against FAISS with recall measured against exact ground truth.

## What this is

I implemented brute force vector search and HNSW (Hierarchical Navigable Small World) from
scratch to understand what production vector databases like FAISS, Pinecone, and Weaviate do
under the hood. The project came out of my published RAG paper (IEEE MIT URTC 2025) where I
used FAISS as a black box. This is the answer to the question: do I actually know what FAISS
is doing?

## Benchmark results

Apple M5, macOS 27.2.1, Python 3.12, numpy 2.5.2, faiss-cpu 1.15.0, one thread for every
index. M=16, ef_construction=50, top_k=10, 2,000 queries. "gaussian" is random vectors with
dim=128. "glove" is real word vectors with dim=100. Recall@10 is measured against the exact
answer from FAISS Flat.

<!-- BEGIN latency: main -->
**gaussian, n=10,000**, HNSW at ef_search=50

| Index | p50 | p95 | p99 | recall@10 |
|---|--:|--:|--:|--:|
| brute force | 0.084 ms | 0.107 ms | 0.112 ms | 1.000 |
| HNSW, heuristic off | 0.429 ms | 0.489 ms | 0.529 ms | 0.601 |
| HNSW, heuristic on | 0.435 ms | 0.494 ms | 0.522 ms | 0.605 |
| FAISS Flat | 0.061 ms | 0.062 ms | 0.068 ms | 1.000 |
| FAISS HNSW | 0.028 ms | 0.033 ms | 0.036 ms | 0.563 |

**gaussian, n=100,000**, HNSW at ef_search=50

| Index | p50 | p95 | p99 | recall@10 |
|---|--:|--:|--:|--:|
| brute force | 1.229 ms | 1.461 ms | 1.508 ms | 1.000 |
| HNSW, heuristic off | 0.616 ms | 0.759 ms | 0.827 ms | 0.180 |
| HNSW, heuristic on | 0.629 ms | 0.778 ms | 0.856 ms | 0.192 |
| FAISS Flat | 0.636 ms | 0.687 ms | 0.713 ms | 1.000 |
| FAISS HNSW | 0.066 ms | 0.084 ms | 0.094 ms | 0.164 |

**glove, n=10,000**, HNSW at ef_search=50

| Index | p50 | p95 | p99 | recall@10 |
|---|--:|--:|--:|--:|
| brute force | 0.079 ms | 0.110 ms | 0.118 ms | 1.000 |
| HNSW, heuristic off | 0.259 ms | 0.361 ms | 0.426 ms | 0.889 |
| HNSW, heuristic on | 0.305 ms | 0.353 ms | 0.383 ms | 0.963 |
| FAISS Flat | 0.053 ms | 0.055 ms | 0.059 ms | 1.000 |
| FAISS HNSW | 0.019 ms | 0.022 ms | 0.025 ms | 0.928 |

**glove, n=100,000**, HNSW at ef_search=50

| Index | p50 | p95 | p99 | recall@10 |
|---|--:|--:|--:|--:|
| brute force | 1.152 ms | 1.318 ms | 1.357 ms | 1.000 |
| HNSW, heuristic off | 0.331 ms | 0.531 ms | 0.661 ms | 0.756 |
| HNSW, heuristic on | 0.406 ms | 0.512 ms | 0.570 ms | 0.905 |
| FAISS Flat | 0.520 ms | 0.549 ms | 0.568 ms | 1.000 |
| FAISS HNSW | 0.031 ms | 0.043 ms | 0.053 ms | 0.859 |
<!-- END latency -->

Two things stand out:

- **On 100,000 real vectors, the graph beats my own exact scan.** At ef_search=50 it finds
  90.5% of the true top 10 in 0.406 ms, and brute force takes 1.152 ms. On 10,000 vectors,
  brute force is both faster and exact, so there is no reason to use the graph.
- **FAISS is still faster.** FAISS HNSW answers in 0.031 ms on the same data, about 13x
  faster than mine at the same ef_search. The next sections compare the two at similar
  recall.

How these were measured (`benchmarks/latency.py`): each run makes 5 passes over every index
in one process and reverses the order on every other pass. The tables show the pass with the
lowest p50. Every build and pass waited until the machine was at least 90% idle, on power,
with a load of 3 or less. One of the 20 passes, on 10,000 random vectors, was still
interrupted and ran about 1.5x slower on most indexes. The files in
`benchmarks/latency_results/` hold every pass, and a test fails if the tables stop matching
them.

An earlier version of this README claimed a 347x speedup of FAISS HNSW over Python brute
force at 1M vectors. That compared two indexes I did not write, against a brute force that
recomputed every corpus norm on every query, with a harness that searched FAISS twice per
query. All three are fixed.

## ef_search moves along the curve

ef_search is how many candidates a query keeps while it walks the graph. A higher value finds
more of the true neighbors and takes longer, with no rebuild. A recall number means little
without it.

<!-- BEGIN latency: sweep -->
**gaussian, n=10,000**: recall@10, p50. Brute force: 1.000, 0.084 ms

| ef_search | HNSW, heuristic off | HNSW, heuristic on | FAISS HNSW | mine, heuristic on / FAISS HNSW, p50 |
|--:|--:|--:|--:|--:|
| 10 | 0.227, 0.128 ms | 0.228, 0.129 ms | 0.209, 0.008 ms | 15.6x |
| 25 | 0.415, 0.244 ms | 0.421, 0.249 ms | 0.382, 0.016 ms | 15.6x |
| 50 | 0.601, 0.429 ms | 0.605, 0.435 ms | 0.563, 0.028 ms | 15.3x |
| 100 | 0.794, 0.735 ms | 0.801, 0.743 ms | 0.760, 0.055 ms | 13.6x |
| 200 | 0.934, 1.292 ms | 0.940, 1.300 ms | 0.918, 0.115 ms | 11.3x |
| 400 | 0.990, 2.229 ms | 0.990, 2.252 ms | 0.986, 0.250 ms | 9.0x |

**gaussian, n=100,000**: recall@10, p50. Brute force: 1.000, 1.229 ms

| ef_search | HNSW, heuristic off | HNSW, heuristic on | FAISS HNSW | mine, heuristic on / FAISS HNSW, p50 |
|--:|--:|--:|--:|--:|
| 10 | 0.047, 0.169 ms | 0.053, 0.171 ms | 0.043, 0.017 ms | 10.1x |
| 25 | 0.106, 0.343 ms | 0.111, 0.348 ms | 0.093, 0.035 ms | 9.8x |
| 50 | 0.180, 0.616 ms | 0.192, 0.629 ms | 0.164, 0.066 ms | 9.6x |
| 100 | 0.299, 1.109 ms | 0.309, 1.125 ms | 0.270, 0.127 ms | 8.9x |
| 200 | 0.463, 2.096 ms | 0.478, 2.136 ms | 0.426, 0.248 ms | 8.6x |
| 400 | 0.653, 3.932 ms | 0.673, 4.006 ms | 0.619, 0.501 ms | 8.0x |

**glove, n=10,000**: recall@10, p50. Brute force: 1.000, 0.079 ms

| ef_search | HNSW, heuristic off | HNSW, heuristic on | FAISS HNSW | mine, heuristic on / FAISS HNSW, p50 |
|--:|--:|--:|--:|--:|
| 10 | 0.710, 0.088 ms | 0.816, 0.099 ms | 0.733, 0.006 ms | 15.2x |
| 25 | 0.827, 0.158 ms | 0.919, 0.179 ms | 0.865, 0.011 ms | 16.3x |
| 50 | 0.889, 0.259 ms | 0.963, 0.305 ms | 0.928, 0.019 ms | 15.9x |
| 100 | 0.926, 0.441 ms | 0.988, 0.542 ms | 0.966, 0.037 ms | 14.5x |
| 200 | 0.950, 0.790 ms | 0.997, 0.940 ms | 0.986, 0.079 ms | 11.9x |
| 400 | 0.964, 1.381 ms | 0.999, 1.673 ms | 0.996, 0.182 ms | 9.2x |

**glove, n=100,000**: recall@10, p50. Brute force: 1.000, 1.152 ms

| ef_search | HNSW, heuristic off | HNSW, heuristic on | FAISS HNSW | mine, heuristic on / FAISS HNSW, p50 |
|--:|--:|--:|--:|--:|
| 10 | 0.548, 0.115 ms | 0.719, 0.137 ms | 0.640, 0.011 ms | 12.8x |
| 25 | 0.680, 0.202 ms | 0.841, 0.242 ms | 0.777, 0.018 ms | 13.2x |
| 50 | 0.756, 0.331 ms | 0.905, 0.406 ms | 0.859, 0.031 ms | 12.9x |
| 100 | 0.808, 0.578 ms | 0.950, 0.723 ms | 0.912, 0.060 ms | 12.0x |
| 200 | 0.851, 1.018 ms | 0.975, 1.305 ms | 0.946, 0.124 ms | 10.6x |
| 400 | 0.881, 1.850 ms | 0.988, 2.515 ms | 0.969, 0.272 ms | 9.3x |
<!-- END latency -->

![recall vs latency](benchmarks/recall_vs_latency.png)

On 100,000 GloVe vectors:

- **At similar recall, FAISS HNSW is about 7x faster.** Mine finds 0.905 at ef_search=50 in
  0.406 ms. FAISS needs ef_search=100 to find 0.912, and takes 0.060 ms.
- **My graph has a limit.** It beats my brute force up to ef_search=100 (0.950 recall in 0.723
  ms). At ef_search=200 it is slower than the exact answer. FAISS Flat, which is also exact,
  takes 0.520 ms, so mine beats that only up to ef_search=50.

On 100,000 random vectors, the graph is faster than brute force only where it misses most of
the true neighbors: 0.309 recall at ef_search=100. Random vectors have no clusters for a
graph to follow, which makes them a hard test for every graph index. FAISS HNSW finds 0.270
there.

## The neighbor heuristic is the default now

When a new vector joins the graph, the index has to pick its neighbors. The simple rule takes
the nearest ones. The paper's rule (Algorithm 4) skips a candidate that is closer to a
neighbor it already picked than to the new vector, which keeps some links between clusters.
FAISS and hnswlib use that rule.

This index used the simple rule by default until December 2026. On 100,000 GloVe vectors at
ef_search=50, the paper's rule moves recall from 0.756 to 0.905 and p50 from 0.331 to 0.406
ms. Raising ef_search on the old graph is a worse deal: at 100 it finds 0.808 and takes 0.578
ms. On random vectors the rule changes little: 0.180 to 0.192 at the same size.

The price is build time:

<!-- BEGIN latency: build -->
| Vectors | HNSW, heuristic off | HNSW, heuristic on |
|---|--:|--:|
| gaussian, n=10,000 | 6.3 s | 11.2 s |
| gaussian, n=100,000 | 82.0 s | 134.9 s |
| glove, n=10,000 | 4.2 s | 9.0 s |
| glove, n=100,000 | 49.4 s | 101.7 s |
<!-- END latency -->

Pass `heuristic_select=False` for the old rule.

## Recall for each build setting

Four builds, each changing one more setting. `baseline` is the old default: M=16,
ef_construction=50, and the simple neighbor rule. The second row is the default now. Each row
keeps the changes of the rows above it. Cost is the number of distance calculations per
query, which does not depend on the machine or its load. FAISS reports the same count.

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

- **The heuristic wins at similar work.** On 100,000 GloVe vectors, the baseline at ef=100
  needs 1,288 calculations to reach 0.808. The heuristic at ef=50 needs 1,084 to reach 0.905.
- **Higher recall than FAISS is not a like-for-like win.** At ef=50 mine finds 0.905 to
  FAISS's 0.859, but it does more work: 1,084 calculations to 814.
- **The low recall at 100,000 comes mostly from the random data.** The same baseline build
  finds 0.181 on random vectors and 0.756 on GloVe.

These runs were made on a different machine from the latency runs, so recall can differ a
little between the two sets of tables. The largest gap is on 100,000 random vectors with the
heuristic at ef=50: 0.186 here and 0.192 there.

The random vectors and queries are the ones `compare.py` uses. The real data is GloVe,
`glove-wiki-gigaword-100`: 400,000 word vectors from the
[gensim-data release](https://github.com/piskvorky/gensim-data/releases/tag/glove-wiki-gigaword-100),
under the Public Domain Dedication and License (PDDL). Vectors are normalized to unit length,
and the 2,000 GloVe queries are words that are not in the index. Settings were picked on
separate tuning queries, 500 other GloVe words that appear in neither the index nor the
reported queries. The saved runs are in `benchmarks/results/`, and a test fails if these
tables stop matching them.

## More links at layer 0 than the paper

The paper gives a new node M links on every layer. Mine gives it 2M on the bottom layer, where
every search ends. On 10,000 random vectors at ef_search=50:

<!-- BEGIN latency: layer0 -->
| Links for a new node at layer 0 | mean links | recall@10 | p50 | build |
|---|--:|--:|--:|--:|
| 2M (default) | 32.0 | 0.605 | 0.435 ms | 11.2 s |
| M (the paper) | 25.3 | 0.534 | 0.396 ms | 5.3 s |
<!-- END latency -->

The extra links raise recall by 0.070, for about 10% more query time and about twice the
build time. They also explain why my index leads FAISS on random vectors: with the paper's
rule it finds 0.534, and FAISS finds 0.563. Pass `layer0_full_links=False` for the paper's
rule.

## HNSW in C++

In Python, a query spends most of its time on heaps, sets and small NumPy calls, not on
distances. `vecstore/walk.cpp` has the same algorithm in C++:

    index = HNSWIndex(dim=100)
    index.build(ids, vectors)   # builds the graph in C++
    index.search(query)         # walks it in C++

- **It makes the same graph and finds the same nodes.** The C++ code breaks ties the way the
  Python heaps do. Property tests run both on vectors whose distances are exact in float32,
  and compare every link, node and distance. On other data a few links can differ, because
  NumPy and C++ add up a dot product in a different order.
- **Links are in flat arrays, not one list per node.** A node's links sit next to each other
  in memory.
- **It asks for vectors before it needs them.** The walk first prefetches every unseen
  neighbor, then computes the distances, so it waits less for memory.
- **It only reads.** Several threads can search one index at the same time.

`add` still works after a build, but it is Python, and it puts the search back in Python until
the next `pack()`. `pack()` also works on a graph that was built with `add`.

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

4. At the same settings my HNSW finds more of the true neighbors than FAISS HNSW: 0.905
   versus 0.859 on 100,000 real word vectors at ef=50. It is not a free win, because my graph
   has more links at layer 0 and computes more distances per query. FAISS is about 13x faster
   at the same ef, and about 7x faster when both find about 91%.

5. FAISS wins on speed through vectorized C++ and cache-friendly layout. My implementation
   exists to prove the algorithm is understood, not to replace FAISS.

## Project structure

    vecstore/store.py            Brute force index, unit-norm matrix, doubling buffer
    vecstore/hnsw.py             HNSW index, tombstoned re-adds, two wiring flags
    vecstore/packed.py           Calls the C++ code, keeps the graph as flat arrays
    vecstore/walk.cpp            HNSW build and search in C++
    benchmarks/harness.py        p50/p95/p99 latency measurement
    benchmarks/latency.py        Latency, recall and build time, writes the tables and the plot
    benchmarks/latency_results/  One JSON file per latency run, with every pass
    benchmarks/recall_study.py   Four builds on random and GloVe vectors, prints the tables
    benchmarks/results/          One JSON file per finished recall study run
    evaluation/metrics.py        Precision@K, Recall@K, MRR
    compare.py                   Latency + recall runner for all four indexes
    tests/                       pytest suite
    .github/workflows/ci.yml     Runs the test suite on every pull request

## How to run

    python3 -m venv venv
    ./venv/bin/pip install numpy faiss-cpu==1.15.0 pytest hypothesis matplotlib
    make                         # compiles the C++ code, needs a C++17 compiler
    ./venv/bin/python -m pytest
    ./venv/bin/python compare.py --n 100000

The recall study needs the GloVe file for its real-data half. Each run writes one JSON file
per build to `benchmarks/results/`, replacing the saved one, and `table` prints the tables
above from those files:

    curl -L -o glove.gz https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz
    OMP_NUM_THREADS=1 ./venv/bin/python benchmarks/recall_study.py run gaussian 100000
    OMP_NUM_THREADS=1 ./venv/bin/python benchmarks/recall_study.py run glove 100000 --glove glove.gz
    ./venv/bin/python benchmarks/recall_study.py table

The latency run uses the same file. On a Mac it waits until the machine is quiet. `readme`
rewrites the latency tables and the plot from the saved runs:

    ./venv/bin/python benchmarks/latency.py run gaussian 100000
    ./venv/bin/python benchmarks/latency.py run glove 100000 --glove glove.gz
    ./venv/bin/python benchmarks/latency.py readme

The test suite covers an exactness check of brute-force search against a pure-Python cosine
reference over 200 queries, hypothesis property tests over the graph invariants (degree
caps, layer nesting, entry point placement, layer-0 BFS reachability) and the search
contract (arity, ordering, uniqueness, score bounds), a check of the neighbor heuristic
against the paper's Algorithm 4 written the slow way, a check that the C++ code makes the
same graph and finds the same nodes as the Python code, a check that the tables in this
README match the saved runs, edge cases (empty index, single
vector, top_k > n, zero vectors, duplicate vectors, duplicate doc_ids, dim mismatch), and a
recall@10 >= 0.55 regression gate at n=10k ef=50 so a refactor that quietly breaks the
graph fails the build.
