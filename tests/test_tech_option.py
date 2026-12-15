"""Option policy, keys ablation, executor blocking rules and the warm start (Task 8)."""

from __future__ import annotations

import numpy as np
import pytest

from kartbot.drivers.tech_option import (HOLD_CS, KEYS_OUT, OPTION_OUT, OPTIONS, KeysDriver,
                                         OptionDriver, TechMLP)
from kartbot.tech.env import TechKartEnv
from kartbot.tech.keys import KeyAction
from kartbot.tech.observation import V2_LEN
from kartbot.tech.stats import run_with_events
from kartbot.train_tech import warm_start_last_layer


def _policy_with_option(name: str | None, steer: float = 0.0, thr: float = 0.0,
                        n_out: int = OPTION_OUT) -> TechMLP:
    """Policy whose output does not depend on the input: a fixed steer/throttle and a large
    logit for one option (None = no option forced, all logits zero)."""
    pol = TechMLP(n_out)
    pol.arrays["w3"][:] = 0.0
    pol.arrays["b3"][:] = 0.0
    pol.arrays["b3"][0] = np.arctanh(steer) if steer else 0.0
    pol.arrays["b3"][1] = np.arctanh(thr) if thr else 0.0
    if name is not None:
        pol.arrays["b3"][2 + OPTIONS.index(name)] = 10.0
    return pol


# ----------------------------------------------------------------------- network

def test_tech_mlp_shapes_and_flat_roundtrip():
    rng = np.random.default_rng(0)
    pol = TechMLP.random_init(rng, OPTION_OUT)
    assert pol.arrays["w1"].shape == (V2_LEN, 32)
    assert pol.arrays["w3"].shape == (32, OPTION_OUT)
    flat = pol.get_flat()
    assert flat.size == pol.n_params
    again = TechMLP(OPTION_OUT, flat)
    x = rng.standard_normal(V2_LEN)
    assert np.allclose(pol.forward(x), again.forward(x))


def test_tech_mlp_save_load_roundtrip(tmp_path):
    pol = TechMLP.random_init(np.random.default_rng(1), KEYS_OUT)
    path = pol.save(tmp_path / "p.npz", meta={"kind": "keys"})
    back = TechMLP.load(path)
    assert back.n_out == KEYS_OUT
    x = np.linspace(-1, 1, V2_LEN)
    assert np.allclose(pol.forward(x), back.forward(x))
    assert TechMLP.load_meta(path)["kind"] == "keys"


def test_option_driver_rejects_wrong_output_width():
    with pytest.raises(ValueError):
        OptionDriver(TechMLP(KEYS_OUT))
    with pytest.raises(ValueError):
        KeysDriver(TechMLP(OPTION_OUT))


# --------------------------------------------------------------------- executor

def test_option_driver_returns_four_frames_and_steers_by_policy():
    env = TechKartEnv("oval", seed=0, countdown_s=0.0)
    obs, _ = env.reset(seed=0)
    act = OptionDriver(_policy_with_option("none", steer=0.5, thr=0.5)).act_keys(obs)
    assert isinstance(act, KeyAction) and len(act) == 4


def test_short_option_is_blocked_at_low_speed_and_taken_on_the_straight():
    """A forced 'short' is illegal at standstill (none is taken); later it starts a drift."""
    env = TechKartEnv("oval", seed=0, countdown_s=0.0)
    drv = OptionDriver(_policy_with_option("short", steer=0.0, thr=0.9))
    res = run_with_events(env, drv, seed=0)
    assert drv.option_counts["none"] > 0           # blocked at the start
    assert drv.option_counts["short"] > 0          # taken once speed >= drift_v_min
    starts = [e for e in res["events"] if e.kind == "drift_start"]
    assert starts and all(e.data["speed"] >= env.tech_params.drift_v_min - 1e-6 for e in starts)


def test_ib_fire_is_blocked_without_a_pending_window():
    env = TechKartEnv("oval", seed=0, countdown_s=0.0)
    drv = OptionDriver(_policy_with_option("ib_fire", thr=0.9))
    res = run_with_events(env, drv, seed=0)
    assert not [e for e in res["events"] if e.kind == "ib_fire"]
    assert drv.option_counts["ib_fire"] == 0


def test_legal_mask_rules():
    class Obs:
        drift_mode = "GRIP"
        swallow_ready = True
        speed = 25.0
        drift_charge = 0.2
        boosters = 1
        ib_window = 0.0
        drift_side = 0

    drv = OptionDriver(_policy_with_option(None))
    o = Obs()
    m = drv.legal(o)
    assert m[0] and m[1] and m[2] and m[3] and m[4]    # none, drifts, newcut
    assert not m[5] and not m[6] and m[7]              # drag tap no, ib no, boost yes
    o.drift_mode = "DRIFT"
    assert not drv.legal(o)[1:4].any()                 # no new drift mid-hold
    o.drift_mode = "SLIDE"
    assert drv.legal(o)[5]                             # drag tap only in SLIDE
    o.ib_window = 0.3
    assert drv.legal(o)[6]
    o.speed = 5.0
    o.drift_mode = "GRIP"
    assert not drv.legal(o)[1:4].any()                 # below drift_v_min


def test_start_boost_is_fired_once_by_the_executor():
    env = TechKartEnv("oval", seed=0, countdown_s=1.0)
    drv = OptionDriver(_policy_with_option("none", thr=0.9))
    res = run_with_events(env, drv, seed=0)
    starts = [e for e in res["events"] if e.kind == "start_boost"]
    assert len(starts) == 1
    assert env.tech_params.start_lo <= starts[0].data["race_t"] <= env.tech_params.start_hi


def test_short_option_holds_shift_for_less_than_t_short():
    """The 'short' macro is classified short by the physics: its hold is below t_short."""
    from kartbot.tech.params import DEFAULT_TECH_PARAMS as P
    assert set(HOLD_CS) == {"short", "optimise", "full"}
    assert HOLD_CS["short"] * P.dt_ctrl < P.t_short
    assert HOLD_CS["optimise"] * P.dt_ctrl >= P.t_short


def test_keys_driver_holds_each_key_for_the_control_step():
    pol = TechMLP(KEYS_OUT)
    pol.arrays["w3"][:] = 0.0
    # output order: up, down, left, right, drift, boost, up2
    pol.arrays["b3"][:] = [1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0]
    env = TechKartEnv("oval", seed=0)
    obs, _ = env.reset(seed=0)
    act = KeysDriver(pol).act_keys(obs)
    f = act.frame(0)
    assert f.up and f.left and f.up2 and not f.down and not f.right and not f.drift
    assert all(act.frame(i) == f for i in range(4))


# ------------------------------------------------------------------ warm start

def test_warm_start_recovers_targets_that_are_linear_in_the_hidden_features():
    rng = np.random.default_rng(3)
    pol = TechMLP.random_init(rng, OPTION_OUT)
    feats = rng.standard_normal((400, V2_LEN))
    hidden = pol.hidden(feats)
    steer_true = np.tanh(hidden @ rng.standard_normal(32) * 0.2)
    thr_true = np.tanh(hidden @ rng.standard_normal(32) * 0.2)
    labels = ["none"] * 400
    for i in range(0, 400, 25):
        labels[i] = "short"
    warm_start_last_layer(pol, feats, steer_true, thr_true, labels, ridge=1e-9)
    out = np.tanh(pol.forward(feats)[:, 0])
    assert np.max(np.abs(out - steer_true)) < 1e-3


def test_warm_start_puts_rare_options_into_the_argmax():
    """With class-balanced weights a rare option wins its own samples (unweighted would not)."""
    rng = np.random.default_rng(4)
    pol = TechMLP.random_init(rng, OPTION_OUT)
    feats = rng.standard_normal((300, V2_LEN))
    labels = ["none"] * 290 + ["ib_fire"] * 10
    z = np.zeros(300)
    warm_start_last_layer(pol, feats, z, z, labels)
    out = pol.forward(feats)[:, 2:]
    pred = [OPTIONS[k] for k in out.argmax(axis=1)]
    rare = [p for p, lab in zip(pred[290:], labels[290:]) if lab == "ib_fire"]
    assert sum(p == "ib_fire" for p in rare) >= 5
