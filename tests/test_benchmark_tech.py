"""Tech benchmark (--physics tech): files, columns and the legacy-vs-tech layout."""

from __future__ import annotations

import csv

from kartbot.benchmark import TECH_CSV_COLUMNS, TECH_STATS_COLUMNS, run_tech


def _read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def test_tech_benchmark_writes_three_files_and_legacy_vs_tech_rows(tmp_path):
    out = tmp_path / "tech"
    res = run_tech(seeds=[0], out_dir=out, model_path=tmp_path / "none.npz",
                   options_model=tmp_path / "none_opt.npz", keys_model=tmp_path / "none_k.npz",
                   warmstart_model=tmp_path / "none_ws.npz", tracks=["oval"],
                   tech_stats=True, log=lambda *_: None)
    csv_rows = _read(out / "results_tech.csv")
    assert list(csv_rows[0].keys()) == TECH_CSV_COLUMNS
    keys = {(r["driver"], r["physics"]) for r in csv_rows}
    assert ("pure_pursuit", "legacy") in keys and ("pure_pursuit", "tech") in keys
    assert ("tech_rule", "tech") in keys
    assert ("tech_rule", "legacy") not in keys        # tech-only driver
    assert res["stat_rows"] is not None
    stats = _read(out / "tech_stats.csv")
    assert list(stats[0].keys()) == TECH_STATS_COLUMNS
    assert {r["driver"] for r in stats} <= {"pure_pursuit", "tech_rule"}
    md = (out / "results_tech.md").read_text()
    assert "Completion rate" in md and "tech_rule (tech)" in md


def test_tech_benchmark_without_stats_writes_no_stats_file(tmp_path):
    out = tmp_path / "tech2"
    run_tech(seeds=[0], out_dir=out, model_path=tmp_path / "none.npz",
             options_model=tmp_path / "none_opt.npz", keys_model=tmp_path / "none_k.npz",
             warmstart_model=tmp_path / "none_ws.npz", tracks=["oval"],
             tech_stats=False, log=lambda *_: None)
    assert (out / "results_tech.csv").exists() and (out / "results_tech.md").exists()
    assert not (out / "tech_stats.csv").exists()
