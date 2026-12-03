#!/usr/bin/env python3
"""Unit tests for 02d_genome_qc.py (CheckM2 + QUAST genome QC).

Exercise the pure logic without the tools: the CheckM2/QUAST TSV readers on
hand-written reports, and classify_row's threshold gating (a genome without
CheckM2 values fails; QUAST is advisory)."""

import pytest

THR = {"completeness_min": 95.0, "contamination_max": 5.0,
       "n50_min": 50000, "max_contigs": 500}


@pytest.fixture
def mod(load_script):
    return load_script("02d_genome_qc.py")


def test_classify_row_pass_and_fail(mod):
    ok = mod.classify_row("g1", 99.0, 1.0, 120000, 80, 5_000_000, THR)
    assert ok["pass_overall"] is True
    assert all(ok[k] for k in ("pass_completeness", "pass_contamination",
                               "pass_n50", "pass_contigs"))
    # low completeness + high contamination + fragmented -> fail, per-check flags set
    bad = mod.classify_row("g2", 80.0, 9.0, 12000, 900, 5_200_000, THR)
    assert bad["pass_overall"] is False
    assert bad["pass_completeness"] is False
    assert bad["pass_contamination"] is False
    assert bad["pass_n50"] is False
    assert bad["pass_contigs"] is False


def test_classify_row_boundaries_inclusive(mod):
    # thresholds are inclusive (>=, <=)
    r = mod.classify_row("g", 95.0, 5.0, 50000, 500, 5_000_000, THR)
    assert r["pass_overall"] is True


def test_classify_row_without_checkm2_fails_and_quast_is_advisory(mod):
    # CheckM2 is the quality gate: a genome it did not assess cannot be shown to
    # meet it, whatever QUAST says.
    r = mod.classify_row("g", None, None, 120000, 50, 5_000_000, THR)
    assert r["pass_completeness"] is None and r["pass_contamination"] is None
    assert r["pass_overall"] is False
    assert mod.classify_row("g", None, None, None, None, None, THR)["pass_overall"] is False
    # QUAST missing, CheckM2 within thresholds -> pass
    ok = mod.classify_row("g", 99.0, 1.0, None, None, None, THR)
    assert ok["pass_n50"] is None and ok["pass_overall"] is True


def test_read_checkm2_and_quast(mod, tmp_path):
    cm = tmp_path / "checkm2"
    cm.mkdir()
    (cm / "quality_report.tsv").write_text(
        "Name\tCompleteness\tContamination\n"
        "562.100\t99.1\t0.5\n562.200\t72.0\t8.3\n", encoding="utf-8")
    got = mod._read_checkm2(cm)
    assert got["562.100"] == (99.1, 0.5)
    assert got["562.200"] == (72.0, 8.3)

    q = tmp_path / "quast"
    q.mkdir()
    (q / "transposed_report.tsv").write_text(
        "Assembly\t# contigs\tTotal length\tN50\n"
        "562.100\t80\t5000000\t120000\n562.200\t900\t5200000\t12000\n", encoding="utf-8")
    gq = mod._read_quast(q)
    assert gq["562.100"] == (120000.0, 80, 5000000)
    assert gq["562.200"] == (12000.0, 900, 5200000)


def test_readers_return_none_when_absent(mod, tmp_path):
    assert mod._read_checkm2(tmp_path / "nope") is None
    assert mod._read_quast(tmp_path / "nope") is None


def test_post_records_the_tool_versions(mod, tmp_path):
    """The workflow writes each tool's version.txt next to its report; post gathers them
    into versions.json, which the knowledge base reads."""
    import json
    qc = tmp_path / "qc"
    (qc / "checkm2").mkdir(parents=True)
    (qc / "quast").mkdir()
    (qc / "checkm2" / "quality_report.tsv").write_text(
        "Name\tCompleteness\tContamination\n562.100\t99.1\t0.5\n", encoding="utf-8")
    (qc / "quast" / "transposed_report.tsv").write_text(
        "Assembly\t# contigs\tTotal length\tN50\n562.100\t80\t5000000\t120000\n",
        encoding="utf-8")
    (qc / "checkm2" / "version.txt").write_text("1.1.0\n")
    config = {"paths_organism": {"raw_genomes_dir": str(tmp_path / "genomes"),
                                 "genome_qc_dir": str(qc)}}
    mod.do_post("ecoli", config, THR)
    assert json.loads((qc / "versions.json").read_text()) == {"checkm2": "1.1.0", "quast": None}


def test_prep_links_only_the_snapshot_genomes(mod, tmp_path):
    """An assembly left in the genomes folder by an earlier download is not checked."""
    import pandas as pd
    from lib import panel
    genomes, qc = tmp_path / "genomes", tmp_path / "qc"
    genomes.mkdir()
    for g in ("562.1", "562.2", "562.9"):                     # 562.9: an earlier download
        (genomes / f"{g}.fna").write_text(">c\nACGT\n")
    pheno = tmp_path / "meta" / "amr_phenotypes.csv"
    pheno.parent.mkdir()
    pd.DataFrame({"Genome ID": ["562.2", "562.1"], "ampicillin": [1, 0]}).to_csv(pheno, index=False)
    config = {"paths_organism": {"raw_genomes_dir": str(genomes), "genome_qc_dir": str(qc),
                                 "metadata_file": str(pheno)}}
    assert panel.snapshot_genomes("ecoli", config) == ["562.1", "562.2"]
    mod.do_prep("ecoli", config)
    assert sorted(p.name for p in (qc / "inputs").iterdir()) == ["562.1.fna", "562.2.fna"]
    assert f'GENOMES_DIR="{qc / "inputs"}"' in (qc / "02d_qc_paths_ecoli.sh").read_text()
    (genomes / "562.2.fna").unlink()
    with pytest.raises(FileNotFoundError):
        panel.snapshot_genomes("ecoli", config)


def test_the_quast_version_is_not_its_locale_warning(mod, tmp_path):
    """QUAST prints a locale warning before its version (seen on TRUBA, 14.11.2026)."""
    (tmp_path / "version.txt").write_text(
        "WARNING: Python locale settings can't be changed\nQUAST v5.3.0\n")
    assert mod._version(tmp_path) == "QUAST v5.3.0"
