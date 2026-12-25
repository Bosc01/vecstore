"""The tables in the README must be the ones the saved runs produce."""
import inspect
from pathlib import Path

import pytest

from benchmarks import latency
from benchmarks.recall_study import table
from vecstore.hnsw import HNSWIndex

README = Path(__file__).resolve().parent.parent / "README.md"


def test_recall_tables_match_the_saved_runs():
    assert table().strip() in README.read_text()


def test_latency_tables_match_the_saved_runs():
    text = README.read_text()
    assert [m[2] for m in latency.BLOCK.finditer(text)] == ["main", "sweep", "build", "layer0"]
    assert latency.fill(text) == text


@pytest.mark.parametrize("key", [("gaussian", 10_000), ("gaussian", 100_000), ("glove", 10_000), ("glove", 100_000)])
def test_every_build_and_pass_started_on_a_quiet_machine(key):
    run = latency.records()[key]
    assert not run["uncommitted_changes"]
    assert len(run["passes"]) == latency.PASSES
    for state in [step["before"] for step in run["builds"] + run["passes"]]:
        assert state["cpu_idle_pct"] >= latency.MIN_IDLE_PCT
        assert state["load_average_1m"] <= latency.MAX_LOAD
        assert state["power"] == "AC Power"


def test_the_index_defaults_are_the_ones_the_tables_call_default():
    defaults = {name: p.default for name, p in inspect.signature(HNSWIndex.__init__).parameters.items()}
    assert {name: defaults[name] for name in latency.FLAGS[latency.ON]} == latency.FLAGS[latency.ON]
    assert (defaults["M"], defaults["ef_construction"]) == (latency.M, latency.EF_CONSTRUCTION)
