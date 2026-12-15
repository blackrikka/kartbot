"""Reward / recipe options of the technique trainer: label map v2, BC cross-entropy, shaped
fitness, reference laps, the protected-file guard, and --shape none reproducing the old fitness."""

from __future__ import annotations

import math

import numpy as np
import pytest

from kartbot.drivers.tech_option import OPTION_OUT, OPTIONS, N_OPTIONS, TechMLP
from kartbot.env import run_episode
from kartbot.drivers.tech_option import OptionDriver
from kartbot.tech.env import TechKartEnv
from kartbot.tech.shaping import DEFAULT_SHAPING
from kartbot.train_tech import (LABEL_MAPS, LABEL_TO_OPTION_V1, LABEL_TO_OPTION_V2, PROTECTED,
                                _eval_task, bc_cross_entropy, reference_laps, train)

QUIET = dict(log=lambda *_: None, workers=1, population=4)


# ------------------------------------------------------------------ label map v2

def test_v2_maps_the_rapid_family_to_optimise_and_leaves_the_rest_alone():
    for lab in ("drift_straight", "chain_drift", "drift_rapid"):
        assert LABEL_MAPS["v1"][lab] == "short"
        assert LABEL_MAPS["v2"][lab] == "optimise"
    diff = {k for k in LABEL_TO_OPTION_V1 if LABEL_TO_OPTION_V1[k] != LABEL_TO_OPTION_V2[k]}
    assert diff == {"drift_straight", "chain_drift", "drift_rapid"}
    assert set(LABEL_TO_OPTION_V2.values()) <= set(OPTIONS)
    assert "short" not in LABEL_TO_OPTION_V2.values()     # short is taught nowhere in v2


def test_v2_leaves_option_policy_width_and_option_list_unchanged():
    assert OPTION_OUT == 2 + N_OPTIONS
    assert OPTIONS[1] == "short"                          # the option still exists for play


# ------------------------------------------------------------ BC cross-entropy

def _policy_with_logits(logits_row: np.ndarray) -> TechMLP:
    """A policy whose option logits are the given constant row for any input."""
    pol = TechMLP(OPTION_OUT)
    pol.arrays["w3"][:] = 0.0
    pol.arrays["b3"][:] = 0.0
    pol.arrays["b3"][2:] = logits_row
    return pol


def test_bc_cross_entropy_is_log_of_the_legal_count_for_uniform_logits():
    feats = np.zeros((5, 38))
    legal = np.ones((5, N_OPTIONS), dtype=bool)
    legal[:, 3:] = False                                  # 3 legal options
    idx = np.array([0, 1, 2, 0, 1])
    ce = bc_cross_entropy(_policy_with_logits(np.zeros(N_OPTIONS)), feats, idx, legal)
    assert ce == pytest.approx(math.log(3.0))


def test_bc_cross_entropy_is_small_when_the_target_dominates_and_large_when_not():
    feats = np.zeros((4, 38))
    legal = np.ones((4, N_OPTIONS), dtype=bool)
    idx = np.full(4, 2)
    good = np.zeros(N_OPTIONS)
    good[2] = 10.0
    bad = np.zeros(N_OPTIONS)
    bad[5] = 10.0
    ce_good = bc_cross_entropy(_policy_with_logits(good), feats, idx, legal)
    ce_bad = bc_cross_entropy(_policy_with_logits(bad), feats, idx, legal)
    assert ce_good < 1e-3
    assert ce_bad > 5.0


def test_bc_cross_entropy_ignores_illegal_options_in_the_softmax():
    feats = np.zeros((1, 38))
    legal = np.zeros((1, N_OPTIONS), dtype=bool)
    legal[0, [0, 2]] = True                               # none and optimise legal
    logits = np.zeros(N_OPTIONS)
    logits[5] = 100.0                                     # huge but illegal: must not matter
    ce = bc_cross_entropy(_policy_with_logits(logits), feats, np.array([2]), legal)
    assert ce == pytest.approx(math.log(2.0))


def test_bc_cross_entropy_rejects_an_illegal_target():
    feats = np.zeros((1, 38))
    legal = np.zeros((1, N_OPTIONS), dtype=bool)
    legal[0, 0] = True
    with pytest.raises(ValueError):
        bc_cross_entropy(_policy_with_logits(np.zeros(N_OPTIONS)), feats, np.array([3]), legal)


# ---------------------------------------------------- shape none = the old fitness

def test_shape_none_fitness_is_the_old_normalised_return():
    """_eval_task with shape none returns exactly run_episode's return / km (the old fitness)."""
    flat = TechMLP(OPTION_OUT).get_flat() + 0.05
    tracks = ("oval",)
    out = _eval_task((flat, "options", tracks, 0, True, 1.0, "none", {}, DEFAULT_SHAPING))
    env = TechKartEnv("oval", seed=0, countdown_s=1.0)
    old = run_episode(env, OptionDriver(TechMLP(OPTION_OUT, flat)), seed=0, record=False)
    ret, fin, lap, pf, fit, sel = out[0]
    assert ret == old["return"]
    assert fit == old["return"] / (env.track.length / 1000.0)
    assert sel == old["return"]
    assert fin == old["finished"]


def test_shape_none_without_normalisation_returns_the_raw_return():
    flat = TechMLP(OPTION_OUT).get_flat() + 0.05
    out = _eval_task((flat, "options", ("oval",), 0, False, 1.0, "none", {}, DEFAULT_SHAPING))
    assert out[0][4] == out[0][0]


def test_shape_outcome_changes_the_fitness_but_not_the_return():
    # the warm-start reference drifts (short drifts give penalties), so S is not zero
    from kartbot.train_tech import ROOT
    flat = TechMLP.load(ROOT / "models" / "es_tech_options_warmstart.npz").get_flat()
    none = _eval_task((flat, "options", ("oval",), 0, False, 1.0, "none", {}, DEFAULT_SHAPING))
    shaped = _eval_task((flat, "options", ("oval",), 0, False, 1.0, "outcome", {"oval": 14.4},
                         DEFAULT_SHAPING))
    assert shaped[0][0] == none[0][0]                    # the environment return is unchanged
    assert shaped[0][4] != none[0][4]                    # the fitness is the shaped one


# ------------------------------------------------------------- reference and guard

def test_reference_laps_measures_the_committed_option_policy():
    ref = reference_laps(("oval",), countdown_s=1.0, seed=0)
    assert ref["oval"] == pytest.approx(14.4, abs=0.05)


def test_committed_option_policy_is_protected(tmp_path):
    from kartbot.train_tech import ROOT
    assert (ROOT / "models" / "es_tech_options.npz") in PROTECTED
    with pytest.raises(ValueError):
        train("options", generations=1, track_names=("oval",),
              out=ROOT / "models" / "es_tech_options.npz", **QUIET)


def test_bad_flag_values_are_rejected(tmp_path):
    out = tmp_path / "x.npz"
    with pytest.raises(ValueError):
        train("options", generations=1, track_names=("oval",), out=out, shape="bogus", **QUIET)
    with pytest.raises(ValueError):
        train("options", generations=1, track_names=("oval",), out=out, label_map="v9", **QUIET)
    with pytest.raises(ValueError):
        train("keys", generations=1, track_names=("oval",), out=out, bc_weight=1.0, **QUIET)


# ------------------------------------------------------------ smoke runs (tiny)

def test_shaped_training_run_writes_reward_meta(tmp_path):
    out = tmp_path / "shaped.npz"
    res = train("options", generations=1, seed=0, track_names=("oval",), out=out,
                shape="outcome", label_map="v2", **QUIET)
    meta = res["meta"]
    assert meta["shape"] == "outcome"
    assert meta["label_map"] == "v2"
    assert meta["shaping"]["lap_ref_tol"] == pytest.approx(0.10)
    assert meta["reference_laps"]["oval"] == pytest.approx(14.4, abs=0.05)
    assert meta["shaping_per_track"][0]["track"] == "oval"
    assert set(meta["shaping_per_track"][0]["parts"]) >= {"gauge", "coverage", "pen_short"}
    assert np.isfinite(TechMLP.load(out).get_flat()).all()


def test_bc_training_run_reports_dropped_samples(tmp_path):
    out = tmp_path / "bc.npz"
    res = train("options", generations=1, seed=0, track_names=("oval",), out=out,
                bc_weight=1.0, label_map="v2", **QUIET)
    bc = res["meta"]["bc"]
    assert bc["samples"] > 0
    assert bc["samples"] + bc["dropped_illegal"] == res["meta"]["warm_start"]["samples"]
    assert res["meta"]["bc_weight"] == 1.0


def test_default_run_meta_is_the_old_recipe(tmp_path):
    res = train("options", generations=1, seed=0, track_names=("oval",),
                out=tmp_path / "old.npz", **QUIET)
    meta = res["meta"]
    assert meta["shape"] == "none"
    assert meta["label_map"] == "v1"
    assert meta["bc_weight"] == 0.0 and meta["bc"] is None
    assert meta["shaping_per_track"] is None and meta["reference_laps"] is None
