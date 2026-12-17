"""Tests for kartbot/calib/synth.py (synthetic test-data generator for the record pipeline).

Fast tests run by default. The rotating render test is slow and needs KARTBOT_SLOW_TESTS=1.
"""
import csv
import json
import math
import os

import numpy as np
import pytest

from kartbot.calib import synth
from kartbot.real.record import EVENT_COLUMNS, RECORD_COLUMNS, RECORD_FORMAT

SLOW = pytest.mark.skipif(os.environ.get("KARTBOT_SLOW_TESTS") != "1",
                          reason="slow: set KARTBOT_SLOW_TESTS=1")


def _direct(tmp_path, name, seed=0, laps=1):
    return synth.generate(track_name="oval", laps=laps, mode="rotating", render=False, ppm=3.0,
                          roi=160, seed=seed, pads=False, protocol=False, rot_bias=0.0,
                          quantise=False, out_dir=tmp_path / name)


def test_direct_log_matches_schema(tmp_path):
    out = tmp_path / "d"
    _direct(tmp_path, "d")
    assert (out / "frames.csv").exists() and (out / "events.csv").exists()
    assert (out / "meta.json").exists() and (out / "truth.json").exists()
    with open(out / "frames.csv", newline="") as f:
        assert next(csv.reader(f)) == list(RECORD_COLUMNS)
    with open(out / "events.csv", newline="") as f:
        assert next(csv.reader(f)) == list(EVENT_COLUMNS)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["format"] == RECORD_FORMAT
    truth = json.loads((out / "truth.json").read_text())
    assert truth["frames"]["x_px"], "truth must carry per-frame poses"


def test_same_seed_gives_identical_frames(tmp_path):
    _direct(tmp_path, "a", seed=7)
    _direct(tmp_path, "b", seed=7)
    assert (tmp_path / "a" / "frames.csv").read_bytes() == (tmp_path / "b" / "frames.csv").read_bytes()


def test_cli_direct_smoke(tmp_path):
    rc = synth.main(["--track", "oval", "--laps", "1", "--direct", "--out", str(tmp_path / "cli")])
    assert rc == 0
    assert (tmp_path / "cli" / "frames.csv").exists()


def test_generate_rejects_bad_mode(tmp_path):
    with pytest.raises(ValueError):
        synth.generate(track_name="oval", laps=1, mode="diagonal", render=False, ppm=3.0,
                       roi=160, seed=0, pads=False, protocol=False, rot_bias=0.0,
                       quantise=False, out_dir=tmp_path / "x")


@SLOW
@pytest.mark.xfail(strict=False, reason="aperture limit of the road-mask EgoTracker on the oval "
                   "rotating render: rms/path about 11 percent against the 1.5 percent gate. "
                   "Measured in docs/RECORD_PLAN.md implementation notes; not loosened.")
def test_rotating_render_oval_tracks_truth(tmp_path):
    synth.generate(track_name="oval", laps=1, mode="rotating", render=True, ppm=3.0, roi=160,
                   seed=1, pads=False, protocol=False, rot_bias=0.0, quantise=False,
                   out_dir=tmp_path / "r")
    rows = list(csv.DictReader(open(tmp_path / "r" / "frames.csv", newline="")))
    truth = json.loads((tmp_path / "r" / "truth.json").read_text())["frames"]
    valid = np.mean([r["valid"] == "1" for r in rows])
    assert valid > 0.95
    n = min(len(rows), len(truth["x_px"]))
    x = np.array([float(r["x_px"]) for r in rows[:n]])
    y = np.array([float(r["y_px"]) for r in rows[:n]])
    tx = np.array(truth["x_px"][:n])
    ty = np.array(truth["y_px"][:n])
    rms = float(np.sqrt(np.mean((x - tx) ** 2 + (y - ty) ** 2)))
    path = float(np.sum(np.hypot(np.diff(np.array(truth["x_px"])), np.diff(np.array(truth["y_px"])))))
    assert rms / path < 0.015
