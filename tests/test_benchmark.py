import csv

from kartbot.benchmark import CSV_COLUMNS, run
from kartbot.drivers.pure_pursuit import PurePursuitDriver


def test_benchmark_one_track_pure_pursuit(tmp_path):
    out = tmp_path / "results"
    result = run(seeds=[0], out_dir=out, tracks=["oval"],
                 model_path=tmp_path / "missing.npz", log=lambda *_: None)

    # learned driver absent and not trained: only pure pursuit is benchmarked
    with open(out / "results.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 1
    assert rows[0]["driver"] == PurePursuitDriver.name
    assert rows[0]["track"] == "oval"
    assert rows[0]["split"] == "train"
    assert rows[0]["finished"] == "True"
    assert float(rows[0]["lap_time_s"]) > 0.0

    md = (out / "results.md").read_text()
    assert "pure_pursuit" in md and "oval" in md
    assert (out / "trajectories.png").stat().st_size > 0
    assert len(result["rows"]) == 1
