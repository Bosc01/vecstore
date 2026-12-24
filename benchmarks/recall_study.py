"""What each build choice does to recall at 10k and 100k vectors, on random
vectors and on real word embeddings.

Cost is the number of distance calculations per query, not milliseconds, so the
results do not depend on the machine or on what else it is running. FAISS
reports the same count.

Settings were picked on separate tuning queries. The queries here were used
only for the final run.

    python benchmarks/recall_study.py run gaussian 100000
    python benchmarks/recall_study.py run glove 100000 --glove glove.gz
    python benchmarks/recall_study.py table

GloVe (glove-wiki-gigaword-100, 400,000 words, public domain, PDDL):
https://github.com/RaRe-Technologies/gensim-data/releases/tag/glove-wiki-gigaword-100
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import faiss
import numpy as np

from benchmarks.harness import generate_random_vectors
from vecstore.hnsw import HNSWIndex

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GLOVE_MD5 = "40ec481866001177b8cd4cb0df92924f"
SEED = 42
TOP_K = 10
NUM_QUERIES = 2000
EF_SWEEP = [50, 100, 200, 400]

# (label, M, ef_construction, heuristic_select); each step changes one thing
STEPS = [
    ("baseline", 16, 50, False),
    ("+ neighbor heuristic", 16, 50, True),
    ("+ ef_construction 200", 16, 200, True),
    ("+ M 32", 32, 200, True),
]


class CountingIndex(HNSWIndex):
    distances = 0

    def _batch_dist(self, query_vec, node_ids, dist_cache):
        before = len(dist_cache)
        super()._batch_dist(query_vec, node_ids, dist_cache)
        self.distances += len(dist_cache) - before


def load_glove(path):
    with open(path, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    if digest != GLOVE_MD5:
        raise SystemExit(f"unexpected GloVe file, md5 {digest}")
    with gzip.open(path, "rt", encoding="utf8") as f:
        n, dim = map(int, f.readline().split())
        vectors = np.empty((n, dim), dtype=np.float32)
        for i, line in enumerate(f):
            vectors[i] = np.array(line.rstrip().rsplit(" ", dim)[1:], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def load(dataset, n, glove_path):
    if dataset == "gaussian":
        # the corpus and queries of compare.py
        return generate_random_vectors(n, 128, SEED), generate_random_vectors(NUM_QUERIES, 128, SEED + 9999)
    vectors = load_glove(glove_path)
    order = np.random.default_rng(SEED).permutation(len(vectors))
    # rows 100,000 to 100,499 of this order were the tuning queries
    return vectors[order[:n]], vectors[order[101_000 : 101_000 + NUM_QUERIES]]


def recall(found, truth):
    return round(sum(len(set(f) & t) for f, t in zip(found, truth)) / (len(truth) * TOP_K), 4)


def run(dataset, n, glove_path, only):
    faiss.omp_set_num_threads(1)
    corpus, queries = load(dataset, n, glove_path)
    dim = corpus.shape[1]
    flat = faiss.IndexFlatIP(dim)
    flat.add(corpus)
    truth = [set(row) for row in flat.search(queries, TOP_K)[1].tolist()]

    os.makedirs(RESULTS, exist_ok=True)
    for i, (label, M, efc, heuristic) in enumerate(STEPS):
        if only is not None and i not in only:
            continue
        record = {
            "dataset": dataset, "n": n, "dim": dim, "queries": NUM_QUERIES, "top_k": TOP_K,
            "seed": SEED, "step": i, "label": label, "M": M, "ef_construction": efc,
            "heuristic_select": heuristic, "layer0_full_links": True,
            "faiss": faiss.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "machine": platform.machine(),
            "vecstore": [], "faiss_hnsw": [],
        }
        theirs = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
        theirs.hnsw.efConstruction = efc
        theirs.add(corpus)
        for ef in EF_SWEEP:
            theirs.hnsw.efSearch = ef
            faiss.cvar.hnsw_stats.reset()
            found = theirs.search(queries, TOP_K)[1].tolist()
            record["faiss_hnsw"].append({"ef_search": ef, "recall_at_10": recall(found, truth),
                                         "distances": round(faiss.cvar.hnsw_stats.ndis / len(queries))})

        mine = CountingIndex(dim=dim, M=M, ef_construction=efc, seed=SEED, heuristic_select=heuristic)
        for doc_id, vector in enumerate(corpus):
            mine.add(doc_id, vector)
        for ef in EF_SWEEP:
            mine.distances = 0
            found = [[d for d, _ in mine.search(q, TOP_K, ef_search=ef)] for q in queries]
            record["vecstore"].append({"ef_search": ef, "recall_at_10": recall(found, truth),
                                       "distances": round(mine.distances / len(queries))})
        path = os.path.join(RESULTS, f"{dataset}_{n}_step{i}.json")
        with open(path, "w") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        print(label, record["vecstore"], record["faiss_hnsw"], flush=True)


def table():
    records = [json.load(open(os.path.join(RESULTS, name))) for name in sorted(os.listdir(RESULTS))
               if name.endswith(".json")]
    lines = []
    for dataset, n in sorted({(r["dataset"], r["n"]) for r in records}):
        lines += [f"**{dataset}, n={n:,}**: recall@10 (distance calculations per query)", "",
                  "| Build | " + " | ".join(f"ef={ef}" for ef in EF_SWEEP) + " | FAISS, same M and ef_construction, ef=50 |",
                  "|---|" + "---|" * (len(EF_SWEEP) + 1)]
        for r in sorted((r for r in records if (r["dataset"], r["n"]) == (dataset, n)), key=lambda r: r["step"]):
            cells = [f"{p['recall_at_10']:.3f} ({p['distances']:,})" for p in r["vecstore"]]
            theirs = r["faiss_hnsw"][0]
            lines.append(f"| {r['label']} | " + " | ".join(cells) + f" | {theirs['recall_at_10']:.3f} ({theirs['distances']:,}) |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("dataset", choices=["gaussian", "glove"])
    runner.add_argument("n", type=int)
    runner.add_argument("--glove", help="path to glove-wiki-gigaword-100.gz")
    runner.add_argument("--steps", type=int, nargs="*")
    sub.add_parser("table")
    args = parser.parse_args()
    if args.command == "run":
        run(args.dataset, args.n, args.glove, args.steps)
    else:
        print(table())
