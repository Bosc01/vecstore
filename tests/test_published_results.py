"""The recall tables in the README must be the ones the saved runs produce."""
from pathlib import Path

from benchmarks.recall_study import table

README = Path(__file__).resolve().parent.parent / "README.md"


def test_readme_tables_match_the_saved_runs():
    assert table().strip() in README.read_text()
