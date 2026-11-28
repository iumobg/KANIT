#!/usr/bin/env python3
"""Stamping the licence and the DOI into a knowledge base that is already built
(kb_release.py)."""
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


def _module():
    spec = importlib.util.spec_from_file_location("amrtest_kb_release",
                                                  PROJECT_ROOT / "scripts" / "kb_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = _module()


def _kb(dirname: Path, license=None, doi=None, rows=1) -> Path:
    dirname.mkdir(parents=True, exist_ok=True)
    db = dirname / "kanit.sqlite"
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("CREATE TABLE release (kb_version TEXT, code_commit TEXT, "
                     "license TEXT, doi TEXT)")
        conn.executemany("INSERT INTO release VALUES ('1.0.0', 'abc123', ?, ?)",
                         [(license, doi)] * rows)
    conn.close()
    (dirname / "kb_report.json").write_text(json.dumps({"kb_version": "1.0.0",
                                                        "sha256": sha256_file(db)}))
    return db


def test_it_writes_the_two_fields_and_refreshes_the_checksum(tmp_path):
    db = _kb(tmp_path / "kb")
    before = sha256_file(db)
    out = m.stamp(db, "CC-BY-4.0", "10.5281/zenodo.1")
    conn = sqlite3.connect(db)
    row = conn.execute("SELECT kb_version, code_commit, license, doi FROM release").fetchone()
    conn.close()
    assert row == ("1.0.0", "abc123", "CC-BY-4.0", "10.5281/zenodo.1")
    report = json.loads((db.parent / "kb_report.json").read_text())
    assert report["sha256"] == sha256_file(db) != before
    assert out["sha256"] == {"before": before, "after": report["sha256"]}


def test_it_refuses_a_database_the_build_did_not_check(tmp_path):
    db = _kb(tmp_path / "kb")
    report = db.parent / "kb_report.json"
    report.write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="not the file the build checked"):
        m.stamp(db, "CC-BY-4.0", "10.5281/zenodo.1")


def test_it_refuses_to_replace_a_licence_already_recorded(tmp_path):
    db = _kb(tmp_path / "kb", license="CC0-1.0")
    with pytest.raises(ValueError, match="already records"):
        m.stamp(db, "CC-BY-4.0", "10.5281/zenodo.1")
    assert m.stamp(db, "CC-BY-4.0", "10.5281/zenodo.1", force=True)["license"] == "CC-BY-4.0"


def test_it_refuses_a_release_table_that_is_not_one_row(tmp_path):
    db = _kb(tmp_path / "kb", rows=2)
    with pytest.raises(ValueError, match="holds 2 rows"):
        m.stamp(db, "CC-BY-4.0", "10.5281/zenodo.1")
