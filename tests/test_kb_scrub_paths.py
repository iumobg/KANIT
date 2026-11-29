#!/usr/bin/env python3
"""Making the recorded paths of the input files relative before a deposit (kb_scrub_paths.py)."""
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from lib.matrix_store import sha256_file  # noqa: E402

pytestmark = pytest.mark.unit

PREFIX = "/arf/scratch/u/amr"


def _module():
    spec = importlib.util.spec_from_file_location("amrtest_kb_scrub_paths",
                                                  PROJECT_ROOT / "scripts" / "kb_scrub_paths.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = _module()


def _kb(dirname: Path, paths: list[str]) -> Path:
    dirname.mkdir(parents=True, exist_ok=True)
    db = dirname / "kanit.sqlite"
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("CREATE TABLE source_file (path TEXT PRIMARY KEY, sha256 TEXT, bytes INTEGER)")
        conn.executemany("INSERT INTO source_file VALUES (?, ?, ?)",
                         [(p, f"{i:064d}", 10 + i) for i, p in enumerate(paths)])
    conn.close()
    (dirname / "kb_report.json").write_text(json.dumps({"kb_version": "1.0.0",
                                                        "sha256": sha256_file(db)}))
    return db


def _rows(db: Path) -> list[tuple]:
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT path, sha256, bytes FROM source_file ORDER BY path").fetchall()
    conn.close()
    return rows


def test_it_strips_the_prefix_and_keeps_every_checksum(tmp_path):
    db = _kb(tmp_path / "kb", [f"{PREFIX}/data/external/genomes.csv", f"{PREFIX}/results/kb.csv"])
    before = sha256_file(db)
    out = m.scrub(db, PREFIX)
    assert [r[0] for r in _rows(db)] == ["data/external/genomes.csv", "results/kb.csv"]
    assert [r[1:] for r in _rows(db)] == [("0" * 64, 10), (f"{1:064d}", 11)]
    report = json.loads((db.parent / "kb_report.json").read_text())
    assert report["sha256"] == sha256_file(db) != before
    assert out["paths"] == 2
    assert out["sha256"] == {"before": before, "after": report["sha256"]}


def test_it_leaves_paths_that_are_already_relative_untouched(tmp_path):
    db = _kb(tmp_path / "kb", ["data/external/genomes.csv", "results/kb.csv"])
    before, rows = sha256_file(db), _rows(db)
    report_before = (db.parent / "kb_report.json").read_text()
    out = m.scrub(db, PREFIX)
    assert out["paths"] == 0
    assert sha256_file(db) == before and _rows(db) == rows
    assert (db.parent / "kb_report.json").read_text() == report_before


def test_it_refuses_a_database_the_build_did_not_check(tmp_path):
    db = _kb(tmp_path / "kb", [f"{PREFIX}/results/kb.csv"])
    (db.parent / "kb_report.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="not the file the build checked"):
        m.scrub(db, PREFIX)


def test_it_refuses_a_path_that_is_outside_the_prefix(tmp_path):
    db = _kb(tmp_path / "kb", [f"{PREFIX}/results/kb.csv", "/arf/home/u/notes.txt"])
    before = sha256_file(db)
    with pytest.raises(ValueError, match="do not start with"):
        m.scrub(db, PREFIX)
    assert sha256_file(db) == before


def test_it_refuses_to_give_two_files_the_same_path(tmp_path):
    db = _kb(tmp_path / "kb", [f"{PREFIX}/results/kb.csv", "results/kb.csv"])
    with pytest.raises(ValueError, match="the same path"):
        m.scrub(db, PREFIX)
