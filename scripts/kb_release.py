#!/usr/bin/env python3
"""Writes the licence and the DOI of the release into a knowledge base already built.

``build_kb.py`` takes ``--license`` and ``--doi`` and writes them into the release record, so a
build that knows them packages as a release. A deposit reserves its DOI after the build, and the
build is not always repeatable, so this script writes the two fields into the database afterwards.

It touches nothing else: the database must be the file the build checked, the release table must
hold one row, and only its ``license`` and ``doi`` columns are written. The checksum in
``kb_report.json`` is refreshed afterwards, because ``kb_package.py`` compares the database
against it.

    python3 scripts/kb_release.py --db results/kb/kanit.sqlite \\
        --license CC-BY-4.0 --doi 10.5281/zenodo.1234567
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from lib.matrix_store import sha256_file  # noqa: E402

FIELDS = ("license", "doi")


def _release(conn: sqlite3.Connection) -> dict:
    cur = conn.execute("SELECT * FROM release")
    rows = cur.fetchall()
    if len(rows) != 1:
        raise ValueError(f"the release table holds {len(rows)} rows, not one")
    return dict(zip([c[0] for c in cur.description], rows[0], strict=True))


def stamp(db: Path, license: str, doi: str, *, force: bool = False) -> dict:
    db = Path(db)
    report_file = db.parent / "kb_report.json"
    report = json.loads(report_file.read_text())
    before_sha = sha256_file(db)
    if report.get("sha256") != before_sha:
        raise ValueError(f"{db} is not the file the build checked ({report_file})")

    conn = sqlite3.connect(db)
    try:
        was = _release(conn)
        pairs = zip(FIELDS, (license, doi), strict=True)
        kept = {k: v for k, v in pairs if was[k] not in (None, "", v)}
        if kept and not force:
            raise ValueError("the release already records " + ", ".join(
                f"{k} {was[k]!r}" for k in kept) + "; pass --force to replace it")
        with conn:
            conn.execute("UPDATE release SET license = ?, doi = ?", (license, doi))
        now = _release(conn)
    finally:
        conn.close()
    changed = {k: (was[k], now[k]) for k in now if was[k] != now[k]}
    if set(changed) - set(FIELDS):
        raise ValueError(f"the update changed more than {FIELDS}: {sorted(changed)}")

    report["sha256"] = sha256_file(db)
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    return {"database": str(db), "kb_version": now["kb_version"], "license": now["license"],
            "doi": now["doi"], "sha256": {"before": before_sha, "after": report["sha256"]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, required=True, help="the built knowledge base")
    ap.add_argument("--license", required=True,
                    help="data licence of the release, an SPDX identifier (e.g. CC-BY-4.0)")
    ap.add_argument("--doi", required=True, help="DOI reserved for the deposit of the release")
    ap.add_argument("--force", action="store_true", help="replace a licence or DOI already there")
    args = ap.parse_args()
    print(json.dumps(stamp(args.db, args.license, args.doi, force=args.force), indent=2))


if __name__ == "__main__":
    main()
