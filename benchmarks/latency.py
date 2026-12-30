"""Query latency, recall and build time of every index, saved to
benchmarks/latency_results/. The README's latency tables are generated from
those files.

    python benchmarks/latency.py run gaussian 10000
    python benchmarks/latency.py run glove 100000 --glove glove.gz
    python benchmarks/latency.py readme     rewrite the tables and the plot

A run builds each of my indexes 3 times, taking turns, and times each build.
Then it makes 5 passes in the same process. A pass times 2,000 queries, one at
a time, on every index at every ef_search, and the order reverses on every
other pass. All passes are saved. The tables show the pass with the lowest p50.

NumPy's BLAS and FAISS are held to one thread. On macOS every build and pass
waits until the machine is quiet, by the limits below. The state it started in
is saved with it.
"""
import os
import sys

# read when NumPy and FAISS load, so set before either is imported
THREADS = {name: "1" for name in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")}
os.environ.update(THREADS)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import platform
import re
import subprocess
import time
from datetime import datetime, timezone

import faiss
import numpy as np

from benchmarks.harness import BenchmarkResult, time_queries
from benchmarks.recall_study import NUM_QUERIES, SEED, TOP_K, load, recall
from vecstore.hnsw import HNSWIndex
from vecstore.store import VectorStore

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "latency_results")
M, EF_CONSTRUCTION = 16, 50
EF_SWEEP = [10, 25, 50, 100, 200, 400]
BUILDS, PASSES = 3, 5
MIN_IDLE_PCT, MAX_LOAD, MAX_WAIT_S = 90, 3, 2 * 3600

BRUTE, FLAT, FAISS_HNSW = "brute force", "FAISS Flat", "FAISS HNSW"
OFF, ON, PAPER = "HNSW, heuristic off", "HNSW, heuristic on", "HNSW, heuristic on, M links at layer 0"
CPP = "HNSW, C++"  # the settings of ON, built and searched in C++
FLAGS = {OFF: {"heuristic_select": False, "layer0_full_links": True},
         ON: {"heuristic_select": True, "layer0_full_links": True},
         PAPER: {"heuristic_select": True, "layer0_full_links": False}}
FLAGS[CPP] = FLAGS[ON]
COLORS = {OFF: "tab:gray", ON: "tab:blue", CPP: "tab:green", FAISS_HNSW: "tab:orange"}


def output(*command):
    return subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT).stdout


def machine_state():
    state = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "load_average_1m": round(os.getloadavg()[0], 2), "cpu_idle_pct": None, "power": None}
    if sys.platform == "darwin":
        # the first sample of top covers the time since boot, so read the second
        state["cpu_idle_pct"] = float(re.findall(r"([\d.]+)% idle", output("top", "-l", "2", "-n", "0"))[-1])
        state["power"] = re.search(r"'(.*)'", output("pmset", "-g", "batt")).group(1)
    return state


def wait_until_quiet():
    started = time.monotonic()
    while True:
        state = machine_state()
        if sys.platform != "darwin" or (state["cpu_idle_pct"] >= MIN_IDLE_PCT and state["power"] == "AC Power"
                                        and state["load_average_1m"] <= MAX_LOAD):
            return state | {"waited_s": round(time.monotonic() - started)}
        print("not quiet", state, flush=True)
        if time.monotonic() - started > MAX_WAIT_S:
            raise SystemExit("the machine is still busy, stopping")
        time.sleep(20)


def run(dataset, n, glove_path):
    faiss.omp_set_num_threads(1)
    record = {
        "dataset": dataset, "n": n, "queries": NUM_QUERIES, "top_k": TOP_K, "seed": SEED, "M": M,
        "ef_construction": EF_CONSTRUCTION, "commit": output("git", "rev-parse", "--short", "HEAD").strip(),
        "uncommitted_changes": bool(output("git", "status", "--porcelain", "--", "*.py", "*.cpp").strip()),
        "cpu": output("sysctl", "-n", "machdep.cpu.brand_string").strip() if sys.platform == "darwin" else platform.processor(),
        "os": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "faiss": faiss.__version__, "threads": THREADS | {"faiss": faiss.omp_get_max_threads()},
    }
    corpus, queries = load(dataset, n, glove_path)
    dim = record["dim"] = corpus.shape[1]

    record["builds"], mine = [], {}
    names = [OFF, ON, CPP, FAISS_HNSW] + ([PAPER] if (dataset, n) == ("gaussian", 10_000) else [])
    for i in range(BUILDS):
        for name in names[::-1] if i % 2 else names:
            state = wait_until_quiet()
            if name == FAISS_HNSW:
                index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = EF_CONSTRUCTION
            else:
                index = HNSWIndex(dim=dim, M=M, ef_construction=EF_CONSTRUCTION, seed=SEED, **FLAGS[name])
            start = time.perf_counter()
            if name == FAISS_HNSW:
                index.add(corpus)
            elif name == CPP:
                index.build(range(n), corpus)
            else:
                for doc_id, vector in enumerate(corpus):
                    index.add(doc_id, vector)
            seconds = round(time.perf_counter() - start, 3)
            record["builds"].append({"index": name, "seconds": seconds, "before": state})
            print("built", name, seconds, flush=True)
            mine[name] = index
    theirs = mine.pop(FAISS_HNSW)
    record["mean_layer0_links"] = {name: round(float(np.mean([len(links) for links in index._graph[0].values()])), 1)
                                   for name, index in mine.items()}

    brute = VectorStore(dim=dim)
    brute.add_batch(enumerate(corpus))
    flat = faiss.IndexFlatIP(dim)
    flat.add(corpus)

    def search_faiss(index):
        def search(query, top_k):
            scores, ids = index.search(query.reshape(1, -1), top_k)
            return list(zip(ids[0].tolist(), scores[0].tolist()))
        return search

    # (index, ef_search, search function); FAISS keeps its ef on the index
    points = [(BRUTE, None, brute.search), (FLAT, None, search_faiss(flat))]
    for ef in EF_SWEEP:
        points += [(name, ef, lambda q, k, index=index, ef=ef: index.search(q, k, ef_search=ef))
                   for name, index in mine.items()]
        points.append((FAISS_HNSW, ef, search_faiss(theirs)))

    truth = [set(row) for row in flat.search(queries, TOP_K)[1].tolist()]
    record["points"] = []
    for name, ef, search in points:
        theirs.hnsw.efSearch = ef or EF_CONSTRUCTION
        found = [[doc_id for doc_id, _ in search(q, TOP_K)] for q in queries]
        record["points"].append({"index": name, "ef_search": ef, "recall_at_10": recall(found, truth), "passes": []})

    record["passes"] = []
    for i in range(PASSES):
        before = wait_until_quiet()
        for point, (name, ef, search) in list(zip(record["points"], points))[::-1 if i % 2 else 1]:
            theirs.hnsw.efSearch = ef or EF_CONSTRUCTION
            for q in queries[:5]:
                search(q, TOP_K)
            cpu, wall = time.process_time(), time.perf_counter()
            timed = BenchmarkResult(name, n, len(queries), time_queries(search, queries, TOP_K)).compute()
            cpu, wall = time.process_time() - cpu, time.perf_counter() - wall
            point["passes"].append({"p50_ms": round(timed.p50_ms, 4), "p95_ms": round(timed.p95_ms, 4),
                                    "p99_ms": round(timed.p99_ms, 4), "cpu_per_wall": round(cpu / wall, 3)})
        record["passes"].append({"before": before, "after": machine_state()})
        print("pass", i + 1, record["passes"][-1], flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{dataset}_{n}.json"), "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")


def records():
    return {(r["dataset"], r["n"]): r for r in (json.load(open(os.path.join(RESULTS, name)))
            for name in sorted(os.listdir(RESULTS)) if name.endswith(".json"))}


def best(record, name, ef=None):
    """Recall and the pass with the lowest p50, for one index at one ef_search."""
    point = next(p for p in record["points"] if (p["index"], p["ef_search"]) == (name, ef))
    return point | min(point["passes"], key=lambda p: p["p50_ms"])


def build_seconds(record, name):
    return min(b["seconds"] for b in record["builds"] if b["index"] == name)


def graphs(record):
    """The graph indexes of a run. Runs from before the C++ code do not have it."""
    saved = {p["index"] for p in record["points"]}
    return [name for name in (OFF, ON, CPP, FAISS_HNSW) if name in saved]


def main_table():
    lines = []
    for (dataset, n), r in records().items():
        lines += [f"**{dataset}, n={n:,}**, HNSW at ef_search=50", "",
                  "| Index | p50 | p95 | p99 | recall@10 |", "|---|--:|--:|--:|--:|"]
        *mine, faiss_hnsw = graphs(r)
        for name in [BRUTE, *mine, FLAT, faiss_hnsw]:
            p = best(r, name, None if name in (BRUTE, FLAT) else 50)
            lines.append(f"| {name} | {p['p50_ms']:.3f} ms | {p['p95_ms']:.3f} ms | {p['p99_ms']:.3f} ms | {p['recall_at_10']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def sweep_table():
    lines = []
    for (dataset, n), r in records().items():
        names = graphs(r)
        mine = names[-2].removeprefix("HNSW, ")
        lines += [f"**{dataset}, n={n:,}**: recall@10, p50. Brute force: 1.000, {best(r, BRUTE)['p50_ms']:.3f} ms", "",
                  f"| ef_search | {' | '.join(names)} | mine, {mine} / FAISS HNSW, p50 |", "|--:" * (len(names) + 2) + "|"]
        for ef in EF_SWEEP:
            cells = [best(r, name, ef) for name in names]
            lines.append(f"| {ef} | " + " | ".join(f"{p['recall_at_10']:.3f}, {p['p50_ms']:.3f} ms" for p in cells)
                         + f" | {cells[-2]['p50_ms'] / cells[-1]['p50_ms']:.1f}x |")
        lines.append("")
    return "\n".join(lines)


def build_table():
    runs = records()
    # only the runs with the C++ code timed the build of FAISS
    names = [name for name in (OFF, ON, CPP, FAISS_HNSW) if all(name in {b["index"] for b in r["builds"]} for r in runs.values())]
    lines = [f"| Vectors | {' | '.join(names)} |", "|---" + "|--:" * len(names) + "|"]
    for (dataset, n), r in runs.items():
        lines.append(f"| {dataset}, n={n:,} | " + " | ".join(f"{build_seconds(r, name):.1f} s" for name in names) + " |")
    return "\n".join(lines) + "\n"


def layer0_table():
    r = records()["gaussian", 10_000]
    lines = ["| Links for a new node at layer 0 | mean links | recall@10 | p50 | build |", "|---|--:|--:|--:|--:|"]
    for label, name in [("2M (default)", ON), ("M (the paper)", PAPER)]:
        p = best(r, name, 50)
        lines.append(f"| {label} | {r['mean_layer0_links'][name]:.1f} | {p['recall_at_10']:.3f} | "
                     f"{p['p50_ms']:.3f} ms | {build_seconds(r, name):.1f} s |")
    return "\n".join(lines) + "\n"


BLOCK = re.compile(r"(<!-- BEGIN latency: (\w+) -->\n).*?(<!-- END latency -->)", re.S)


def fill(text):
    return BLOCK.sub(lambda m: m[1] + globals()[m[2] + "_table"]() + m[3], text)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharey=True)
    for ax, ((dataset, n), r) in zip(axes.flat, records().items()):
        for name in graphs(r):
            points = [best(r, name, ef) for ef in EF_SWEEP]
            ax.plot([p["p50_ms"] for p in points], [p["recall_at_10"] for p in points], marker="o", color=COLORS[name],
                    label=name)
        ax.axvline(best(r, BRUTE)["p50_ms"], color="black", linestyle="--", linewidth=1, label="brute force (recall 1.0)")
        ax.set(xscale="log", title=f"{dataset}, n={n:,}", xlabel="p50 query latency (ms, log scale)", ylabel="recall@10")
        ax.grid(True, which="both", alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"Recall vs latency, ef_search {EF_SWEEP[0]} to {EF_SWEEP[-1]}, M={M}, ef_construction={EF_CONSTRUCTION}")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "recall_vs_latency.png"), dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("dataset", choices=["gaussian", "glove"])
    runner.add_argument("n", type=int)
    runner.add_argument("--glove", help="path to glove-wiki-gigaword-100.gz")
    sub.add_parser("readme")
    args = parser.parse_args()
    if args.command == "run":
        run(args.dataset, args.n, args.glove)
    else:
        path = os.path.join(ROOT, "README.md")
        with open(path) as f:
            text = fill(f.read())
        with open(path, "w") as f:
            f.write(text)
        plot()
