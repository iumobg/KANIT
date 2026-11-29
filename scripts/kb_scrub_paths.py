#!/usr/bin/env python3
"""Makes the recorded paths of the input files relative, before a knowledge base is deposited.

The build records every file it read with the absolute path that file had on the machine which ran
it (table ``source_file``). A deposit publishes that table, and the absolute path of a scratch
directory carries a login name and the layout of one cluster, neither of which a reader can use:
what matters is where each file sits inside the project. This script strips one prefix from those
paths and leaves everything else, the checksums included, as it was.

It touches nothing else: the database must be the file the build checked, every absolute path must
start with the prefix given, and what is left of each must be a relative path that no other row
already holds. The checksum in ``kb_report.json`` is refreshed afterwards, because
``kb_package.py`` compares the database against it. A database whose paths are already relative is
left untouched, so the script can be run twice.

    python3 scripts/kb_scrub_paths.py --db results/kb/kanit.sqlite --prefix /arf/scratch/u/amr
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

QUERY = "SELECT path, sha256, bytes FROM source_file"


def scrub(db: Path, prefix: str) -> dict:
    db = Path(db)
    report_file = db.parent / "kb_report.json"
    report = json.loads(report_file.read_text())
    before_sha = sha256_file(db)
    if report.get("sha256") != before_sha:
        raise ValueError(f"{db} is not the file the build checked ({report_file})")

    head = prefix.rstrip("/") + "/"
    out = {"database": str(db), "prefix": head[:-1]}
    conn = sqlite3.connect(db)
    try:
        was = conn.execute(QUERY).fetchall()
        absolute = [p for p, _, _ in was if p.startswith("/")]
        if not absolute:
            return out | {"paths": 0, "sha256": {"before": before_sha, "after": before_sha}}
        outside = sorted(p for p in absolute if not p.startswith(head))
        if outside:
            raise ValueError(f"{len(outside)} of the {len(absolute)} absolute paths do not start "
                             f"with {head[:-1]!r}, the first of them {outside[0]!r}")
        new = {p: p[len(head):] for p, _, _ in was if p.startswith(head)}
        short = sorted(p for p, q in new.items() if not q or q.startswith("/"))
        if short:
            raise ValueError(f"stripping {head[:-1]!r} leaves no relative path for {short[0]!r}")
        taken = {p for p, _, _ in was} - set(new)
        if len(set(new.values())) != len(new) or set(new.values()) & taken:
            raise ValueError(f"stripping {head[:-1]!r} would give two files the same path")
        with conn:
            conn.executemany("UPDATE source_file SET path = ? WHERE path = ?",
                             [(q, p) for p, q in new.items()])
        now = conn.execute(QUERY).fetchall()
    finally:
        conn.close()
    if sorted(now) != sorted((new.get(p, p), s, b) for p, s, b in was):
        raise ValueError("the update changed more than the paths of the source files")

    report["sha256"] = sha256_file(db)
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    return out | {"paths": len(new), "example": sorted(new.values())[0],
                  "sha256": {"before": before_sha, "after": report["sha256"]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, required=True, help="the built knowledge base")
    ap.add_argument("--prefix", required=True,
                    help="the leading directory to strip from every recorded path")
    args = ap.parse_args()
    print(json.dumps(scrub(args.db, args.prefix), indent=2))


if __name__ == "__main__":
    main()
