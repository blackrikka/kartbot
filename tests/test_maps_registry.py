"""Registry, benchmark --tracks and train --tracks for imported maps (synthetic maps only)."""

from __future__ import annotations

import csv
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

import kartbot.tracks as tracks_mod
from kartbot import benchmark as B
from kartbot import mapimport as M
from kartbot.drivers.policy import DEFAULT_MODEL_PATH
from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.env import KartEnv, run_episode
from kartbot.tracks import (ALL_TRACKS, HELDOUT_TRACKS, TRAIN_TRACKS, get_track,
                            load_track_json, map_tracks, resolve_tracks)
from kartbot.train import train
from synth import ring_image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def maps_dir(tmp_path, monkeypatch):
    """A temp MAPS_DIR holding one synthetic imported map (ring, about 1 km) named 'ring_map'."""
    d = tmp_path / "maps"
    d.mkdir()
    img, _ = ring_image(tmp_path / "ring.png", ellipse=(130, 100, 90, 60), radius=4.0)
    tj, _ = M.import_map(img, "ring_map", 1000.0)
    tj["boost_pads_frac"] = [[0.1, 0.2]]
    (d / "ring_map.json").write_text(json.dumps(tj))
    monkeypatch.setattr(tracks_mod, "MAPS_DIR", d)
    return d


# ---------------------------------------------------------------- task 5: registry
def test_builtin_track_lists_are_unchanged():
    assert ALL_TRACKS == ["oval", "kidney", "chicane", "hairpin", "snake"]
    assert TRAIN_TRACKS == ["oval", "kidney", "chicane"]
    assert HELDOUT_TRACKS == ["hairpin", "snake"]
    assert ALL_TRACKS == TRAIN_TRACKS + HELDOUT_TRACKS


def test_get_track_loads_imported_json_from_maps_dir(maps_dir):
    assert map_tracks() == ["ring_map"]
    tr = get_track("ring_map")
    assert tr.name == "ring_map"
    assert tr.length == pytest.approx(1000.0, rel=0.02)
    assert tr.boost_pads and tr.boost_pads[0][0] == pytest.approx(0.1 * tr.length)
    assert load_track_json(maps_dir / "ring_map.json").width == pytest.approx(tr.width)


def test_unknown_name_lists_builtin_and_imported(maps_dir):
    with pytest.raises(KeyError) as exc:
        get_track("nope")
    text = str(exc.value)
    assert "oval" in text and "ring_map" in text


def test_builtin_names_win_over_json(maps_dir):
    (maps_dir / "oval.json").write_text((maps_dir / "ring_map.json").read_text())
    assert get_track("oval").width == pytest.approx(14.0)  # built-in width, not the JSON one


def test_resolve_tracks_specs(maps_dir):
    assert resolve_tracks("default") == ALL_TRACKS
    assert resolve_tracks("all5") == ALL_TRACKS
    assert resolve_tracks("train") == TRAIN_TRACKS
    assert resolve_tracks("heldout") == HELDOUT_TRACKS
    assert resolve_tracks("maps") == ["ring_map"]
    assert resolve_tracks("everything") == ALL_TRACKS + ["ring_map"]
    assert resolve_tracks("oval, ring_map,oval") == ["oval", "ring_map"]
    with pytest.raises(KeyError):
        resolve_tracks("oval,missing")


def test_resolve_maps_without_maps_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(tracks_mod, "MAPS_DIR", tmp_path / "absent")
    with pytest.raises(ValueError, match="no imported maps"):
        resolve_tracks("maps")


def test_pure_pursuit_completes_one_lap_on_imported_map(maps_dir):
    res = run_episode(KartEnv("ring_map", seed=0), PurePursuitDriver(), seed=0)
    assert res["finished"]


def test_package_data_ships_map_json():
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "maps/*.json" in cfg["tool"]["setuptools"]["package-data"]["kartbot"]


# ---------------------------------------------------------------- task 6: benchmark and train
def test_split_of_imported_map(maps_dir):
    assert B._split_of("oval") == "train"
    assert B._split_of("snake") == "heldout"
    assert B._split_of("ring_map") == "imported"


def test_benchmark_runs_an_imported_map(maps_dir, tmp_path):
    out = tmp_path / "bench"
    B.run(seeds=[0], out_dir=out, tracks=["ring_map"], model_path=tmp_path / "none.npz",
          log=lambda *_: None)
    with open(out / "results.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["track"] == "ring_map" and rows[0]["split"] == "imported"


def test_benchmark_cli_tracks_flag_resolves(maps_dir, tmp_path, monkeypatch):
    seen = {}

    def fake_run(seeds, out_dir, **kw):
        seen["tracks"] = kw["tracks"]

    monkeypatch.setattr(B, "run", fake_run)
    B.main(["--seeds", "0", "--out", str(tmp_path), "--tracks", "maps"])
    assert seen["tracks"] == ["ring_map"]


def test_train_on_imported_map_records_tracks(maps_dir, tmp_path):
    out = tmp_path / "policy_map.npz"
    res = train(generations=1, population=4, seed=0, workers=1, out=out,
                track_names=["ring_map"], normalize_by_length=True, log=lambda *_: None)
    meta = res["meta"]
    assert meta["tracks"] == ["ring_map"]
    assert meta["normalize_by_length"] is True
    assert [t["track"] for t in meta["best_eval_per_track"]] == ["ring_map"]
    assert out.exists()


def test_train_refuses_default_model_path_for_other_tracks(maps_dir):
    # raises before any training, so the committed model is never touched
    before = DEFAULT_MODEL_PATH.stat().st_mtime_ns
    with pytest.raises(ValueError, match="refusing to overwrite"):
        train(generations=1, population=4, workers=1, out=DEFAULT_MODEL_PATH,
              track_names=["ring_map"], log=lambda *_: None)
    assert DEFAULT_MODEL_PATH.stat().st_mtime_ns == before


def test_train_warm_start_uses_given_tracks(maps_dir, tmp_path):
    res = train(generations=1, population=4, seed=1, workers=1, warm_start=True,
                out=tmp_path / "warm.npz", track_names=["ring_map"], log=lambda *_: None)
    assert res["meta"]["warm_start"] is True and res["meta"]["tracks"] == ["ring_map"]


def test_default_train_tracks_are_unchanged_in_meta(tmp_path):
    res = train(generations=1, population=4, seed=0, workers=1, out=tmp_path / "d.npz",
                log=lambda *_: None)
    assert res["meta"]["tracks"] == TRAIN_TRACKS
    assert np.isfinite(res["meta"]["train_wall_s"])
