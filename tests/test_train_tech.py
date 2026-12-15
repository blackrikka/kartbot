"""Trainer smoke tests (tiny settings, tmp_path output) and the protected-file guard."""

from __future__ import annotations

import numpy as np
import pytest

from kartbot.drivers.tech_option import KEYS_OUT, OPTION_OUT, TechMLP
from kartbot.train_tech import PROTECTED, train

QUIET = dict(log=lambda *_: None, workers=1, population=4)


def test_refuses_to_overwrite_committed_policies(tmp_path):
    for path in PROTECTED:
        with pytest.raises(ValueError):
            train("options", generations=1, track_names=("oval",), out=path, **QUIET)


def test_rejects_odd_population_and_unknown_space(tmp_path):
    with pytest.raises(ValueError):
        train("options", generations=1, population=3, track_names=("oval",),
              out=tmp_path / "x.npz", log=lambda *_: None, workers=1)
    with pytest.raises(ValueError):
        train("bogus", generations=1, track_names=("oval",), out=tmp_path / "x.npz")


def test_quick_option_training_writes_a_loadable_policy(tmp_path):
    out = tmp_path / "opt.npz"
    res = train("options", generations=1, seed=0, track_names=("oval",), out=out, **QUIET)
    pol = TechMLP.load(out)
    assert pol.n_out == OPTION_OUT
    meta = res["meta"]
    assert meta["action_space"] == "options"
    assert meta["warm_start"]["samples"] > 0          # warm start ran on the rule's decisions
    assert meta["detail_per_track"][0]["track"] == "oval"
    assert meta["train_wall_s"] < 90


def test_quick_keys_training_writes_a_loadable_policy(tmp_path):
    out = tmp_path / "keys.npz"
    res = train("keys", generations=1, seed=0, track_names=("oval",), out=out, **QUIET)
    pol = TechMLP.load(out)
    assert pol.n_out == KEYS_OUT
    assert res["meta"]["warm_start"] is None
    assert res["meta"]["detail_option_counts"] == {}


def test_zero_generations_saves_the_warm_start(tmp_path):
    out = tmp_path / "ws.npz"
    res = train("options", generations=0, track_names=("oval",), out=out, **QUIET)
    assert res["meta"]["best_gen"] == -1
    assert np.isfinite(TechMLP.load(out).get_flat()).all()
