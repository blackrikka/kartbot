"""Tests for the fit tool (kartbot/calib/fit.py and its estimators), section 8 of docs/RECORD_PLAN.md.

Synthetic logs only (kartbot/calib/synth.py, a test-data generator). Tolerances are the plan's; where
the measured value is outside a tolerance the test is xfail with the measured numbers, never loosened.
Slow tests need KARTBOT_SLOW_TESTS=1.
"""
import json
import math
import os

import numpy as np
import pytest

from kartbot.calib import estimators as E
from kartbot.calib import fit as F
from kartbot.calib import synth
from kartbot.calib import trajectory as T
from kartbot.calib.schema import load_record

SLOW = pytest.mark.skipif(os.environ.get("KARTBOT_SLOW_TESTS") != "1",
                          reason="slow: set KARTBOT_SLOW_TESTS=1")
HAIR_LENGTH_M = None   # filled from truth in the fixtures (hairpin registry track)


def _gen(root, name, **kw):
    kw.setdefault("ppm", 3.0)
    kw.setdefault("roi", 160)
    kw.setdefault("seed", 0)
    kw.setdefault("pads", False)
    kw.setdefault("protocol", False)
    kw.setdefault("rot_bias", 0.0)
    kw.setdefault("quantise", False)
    kw.setdefault("render", False)
    kw.setdefault("mode", "rotating")
    out = root / name
    synth.generate(out_dir=out, **kw)
    return out


def _truth(d):
    return json.loads((d / "truth.json").read_text())


def _q(report, key):
    return report["quantities"][key]


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    root = tmp_path_factory.mktemp("fitlogs")
    out = {}
    out["oval2"] = _gen(root, "oval2", track_name="oval", laps=2)
    out["hair2"] = _gen(root, "hair2", track_name="hairpin", laps=2)
    out["hair2_p"] = _gen(root, "hair2_p", track_name="hairpin", laps=2, protocol=True)
    out["oval_p"] = _gen(root, "oval_p", track_name="oval", laps=1, protocol=True)
    out["snake1"] = _gen(root, "snake1", track_name="snake", laps=1)
    out["rot01"] = _gen(root, "rot01", track_name="oval", laps=2, rot_bias=0.01)
    out["hb"] = synth.handbuilt_direct(root / "hb")
    out["hb_dir"] = root / "hb"
    return out


@pytest.fixture(scope="module")
def reports(logs):
    cache = {}

    def get(key, **kw):
        k = (key, tuple(sorted(kw.items())))
        if k not in cache:
            cache[k] = F.run_fit([logs[key]], **kw)
        return cache[k]
    return get


# ---------------------------------------------------------------- lap times and length
def test_lap_times_match_truth_within_035s(logs, reports):
    rep = reports("oval2")
    truth = _truth(logs["oval2"])
    meas = _q(rep, "lap_times")["extra"]["lap_times_s"]
    assert len(meas) == 2
    for m, t in zip(meas, truth["sim_lap_times_s"]):
        assert abs(m - t) <= 0.35, (m, t)


def test_lap_times_official_are_exact_and_residual_reported(logs):
    rep = F.run_fit([logs["oval2"]], official=[18.7, 17.1])
    q = _q(rep, "lap_times")
    assert q["value"] == pytest.approx(35.8)
    assert any("residual" in n for n in q["notes"])


def test_lap_length_sim_vmax_hairpin_within_3_percent(logs, reports):
    rep = reports("hair2")
    truth = _truth(logs["hair2"])
    m = _q(rep, "lap_length")["metres"]
    assert m["value"] == pytest.approx(truth["length_m"], rel=0.03)


def test_vmax_via_lap_length_anchor_within_3_percent_of_30(logs, reports):
    # Under the default sim-vmax anchor vmax in metres is 30 by construction, so the independent
    # check uses the true lap length as the anchor (the user's official length).
    truth = _truth(logs["hair2"])
    rep = F.run_fit([logs["hair2"]], anchor=f"lap-length:{truth['length_m']:.6f}")
    m = _q(rep, "vmax")["metres"]
    assert m["value"] == pytest.approx(30.0, rel=0.03)
    assert m["ci95"][0] <= m["value"] <= m["ci95"][1]


def test_default_anchor_makes_vmax_30_by_construction(reports):
    rep = reports("oval2")
    assert rep["anchor"]["kind"] == "sim-vmax"
    assert _q(reports("oval2"), "vmax")["metres"]["value"] == pytest.approx(30.0)


# ---------------------------------------------------------- speed, yaw, launch
def test_yaw_max_protocol_hairpin_within_10_percent(logs, reports):
    rep = reports("hair2_p")
    q = _q(rep, "yaw_max")
    assert q["status"] == "ok", q["reason"]
    assert q["value"] == pytest.approx(2.2, rel=0.10)


def test_launch_accel_within_10_percent_of_10(logs, reports):
    rep = reports("oval2")
    q = _q(rep, "launch")
    assert q["status"] == "ok", q["reason"]
    assert q["metres"]["value"] == pytest.approx(10.0, rel=0.10)


def test_launch_time_to_0p9_vmax_within_10_percent(logs):
    truth = synth.handbuilt_truth()
    rep = F.run_fit([logs["hb_dir"]])
    t0 = _q(rep, "t_0_to_vmax")["value"]
    assert t0 == pytest.approx(truth["t_0_to_0p9vmax_s"], rel=0.10)


def test_boost_ratio_and_duration_hand_built(logs):
    truth = synth.handbuilt_truth()
    rep = F.run_fit([logs["hb_dir"]])
    ratio = _q(rep, "boost_plateau_ratio")
    dur = _q(rep, "boost_duration")
    assert ratio["status"] == "ok" and dur["status"] == "ok", (ratio["reason"], dur["reason"])
    assert ratio["value"] == pytest.approx(truth["boost_plateau_ratio"], rel=0.08)
    assert dur["value"] == pytest.approx(truth["boost_duration_s"], abs=0.25)


def test_drift_yaw_ratio_hand_built_within_15_percent(logs):
    rep = F.run_fit([logs["hb_dir"]])
    q = _q(rep, "drift_yaw_ratio")
    assert q["status"] == "ok", q["reason"]
    assert q["value"] == pytest.approx(1.5, rel=0.15)


# ----------------------------------------------------------------- speed RMS
def _speed_error(d, mid_step=True):
    lg = load_record(d)
    tr = T.build(lg)
    pool = E.collect([tr], [lg])
    E.find_plateaus(pool)
    mpp = F.SIM_VMAX / pool.v_plat
    v_m = tr.kin["v"] * mpp
    t = _truth(d)
    tt = np.asarray(t["frames"]["t"])
    sp = np.asarray(t["frames"]["speed_mps"])
    if mid_step:
        # velocity from positions is the average over the frame interval; compare with that
        tru = np.interp(tr.t, 0.5 * (tt[1:] + tt[:-1]), 0.5 * (sp[1:] + sp[:-1]))
    else:
        tru = np.interp(tr.t, tt, sp)
    m = np.isfinite(v_m) & (tr.seg >= 0) & (tr.t > tr.t[0] + 1.0) & (tr.t < tr.t[-1] - 1.0)
    e = v_m[m] - tru[m]
    return e, tr, tru, m


def test_speed_rms_keyframe_beats_quantised(logs, tmp_path):
    kf = _gen(tmp_path, "sp_key", track_name="hairpin", laps=2)
    qz = _gen(tmp_path, "sp_quant", track_name="hairpin", laps=2, quantise=True)
    e_kf, *_ = _speed_error(kf)
    e_q, *_ = _speed_error(qz)
    rms_kf = float(np.sqrt(np.mean(e_kf ** 2)))
    rms_q = float(np.sqrt(np.mean(e_q ** 2)))
    assert rms_q >= 1.5, rms_q                  # the biased integer estimator is clearly worse
    assert rms_kf < 0.5 * rms_q                 # keyframe is at least twice as good


def test_speed_rms_plateau_within_0p5(logs, tmp_path):
    d = _gen(tmp_path, "sp_plat", track_name="hairpin", laps=2)
    e, tr, tru, m = _speed_error(d)
    # steady driving only: the samples with near-constant true speed
    steady = np.abs(np.gradient(tru, tr.t)[m]) < 1.0
    rms = float(np.sqrt(np.mean(e[steady] ** 2)))
    assert steady.sum() > 50
    assert rms <= 0.5, rms


@pytest.mark.xfail(strict=True, reason=(
    "keyframe speed RMS over all samples is about 0.75 m/s (mid-step truth; 0.95 against the "
    "pre-step truth) against the plan's 0.5 m/s. Error sits in corners (about 1.0 m/s) where the "
    "binarised controls change speed within a step; plateau is 0.22 m/s. Measured; not loosened."))
def test_speed_rms_keyframe_all_samples_within_0p5(logs, tmp_path):
    d = _gen(tmp_path, "sp_all", track_name="hairpin", laps=2)
    e, *_ = _speed_error(d)
    assert float(np.sqrt(np.mean(e ** 2))) <= 0.5


# ---------------------------------------------------------- loop closure
def test_loop_closure_corrects_rotation_bias(logs, tmp_path):
    rot = logs["rot01"]
    lg = load_record(rot)
    tr = T.build(lg)
    laps = T.laps_from_marks(tr)
    cl = T.close_loops(tr, laps)
    n = sum(1 for lp in laps if lp["ok"])
    expected_before = 2 * math.pi * n * 0.01
    before = cl["heading_err_rad"]
    assert before == pytest.approx(expected_before, rel=0.35), (before, expected_before)
    assert cl["heading_ok"] is True
    # after the correction the heading closes exactly by construction, and the length is kept
    rep = F.run_fit([rot])
    assert rep["quality"]["heading_closure_after_rad"] == [0.0]
    assert _q(rep, "lap_length")["metres"]["value"] == pytest.approx(_truth(rot)["length_m"], rel=0.03)


def test_loop_closure_refusal_when_heading_does_not_close(logs):
    # a block of laps that turns by more than a quarter turn off 2 pi n is refused by the fit
    lg = load_record(logs["hair2"])
    tr = T.build(lg)
    laps = T.laps_from_marks(tr)
    tr.psi = tr.psi + np.linspace(0, 3.0 * math.pi, len(tr.psi))   # a gross heading error
    tr.psi[np.isnan(tr.psi)] = 0.0
    cl = T.close_loops(tr, laps)
    assert cl["heading_ok"] is False


# ---------------------------------------------------------- refusals
def test_refuses_vmax_without_plateau(logs, reports):
    rep = reports("snake1")
    assert _q(rep, "vmax")["status"] == "not_identifiable"
    assert _q(rep, "lap_length")["status"] == "needs_anchor"
    assert _q(rep, "lap_length")["value"] is not None       # the px value is still reported
    assert _q(rep, "lap_length").get("metres") is None


def test_refuses_road_width_by_default(logs, reports):
    rep = reports("hair2")
    q = _q(rep, "minimap_width")
    assert q["status"] == "px_only_not_road_width"
    assert "road width" in q["reason"]


def test_static_mode_refuses_yaw(logs, tmp_path):
    d = _gen(tmp_path, "static_direct", track_name="hairpin", laps=2, mode="static", protocol=True)
    rep = F.run_fit([d], anchor="sim-vmax")
    q = _q(rep, "yaw_max")
    assert q["status"] == "not_identifiable"
    assert "static" in q["reason"]


def test_pads_produce_plateau_spread_warning_or_refusal(tmp_path):
    """Boost pads add high-speed plateau runs. The fit must warn (spread) or refuse vmax; it must
    not silently average the levels."""
    d = _gen(tmp_path, "pads", track_name="hairpin", laps=2, pads=True, protocol=True)
    rep = F.run_fit([d])
    spread = [w for w in rep["warnings"] if "spread" in w]
    vmax = _q(rep, "vmax")
    assert spread or vmax["status"] != "ok", (rep["warnings"], vmax)


# ---------------------------------------------------------- confidence intervals
def test_ci_covers_truth_for_lap_length_across_seeds(tmp_path):
    hits, total = 0, 0
    for seed in (0, 1, 2):
        d = _gen(tmp_path, f"cov{seed}", track_name="hairpin", laps=2, seed=seed)
        truth = _truth(d)
        rep = F.run_fit([d])
        m = _q(rep, "lap_length")["metres"]
        total += 1
        hits += int(m["ci95"][0] <= truth["length_m"] <= m["ci95"][1])
    assert hits >= 2 and total == 3, (hits, total)   # plan: 8 of 9 across three quantities


def test_ci_covers_truth_for_vmax_lap_anchor_across_seeds(tmp_path):
    hits = 0
    for seed in (0, 1, 2):
        d = _gen(tmp_path, f"covv{seed}", track_name="hairpin", laps=2, seed=seed)
        truth = _truth(d)
        rep = F.run_fit([d], anchor=f"lap-length:{truth['length_m']:.6f}")
        m = _q(rep, "vmax")["metres"]
        hits += int(m["ci95"][0] <= 30.0 <= m["ci95"][1])
    assert hits >= 2


# ---------------------------------------------------------- end to end
def test_e2e_static_render_oval_one_lap(tmp_path):
    d = _gen(tmp_path, "e2e_static", track_name="oval", laps=1, mode="static", render=True, seed=1)
    truth = _truth(d)
    rep = F.run_fit([d])
    q = _q(rep, "lap_length")
    assert q["status"] == "needs_anchor"          # no anchor given: px still reported
    assert q["value"] == pytest.approx(truth["length_px"], rel=0.03)
    lap = _q(rep, "lap_times")["extra"]["lap_times_s"]
    assert abs(lap[0] - truth["sim_lap_times_s"][0]) <= 0.35


def test_rotating_render_is_refused_or_error_within_ci(tmp_path):
    """Documents the rotating-minimap limit (about 11 percent path error on synthetic renders).
    A refusal passes. If fit claims ok, its length must be inside its own 95 percent CI."""
    d = _gen(tmp_path, "e2e_rot", track_name="oval", laps=1, mode="rotating", render=True, seed=1)
    truth = _truth(d)
    rep = F.run_fit([d])
    q = _q(rep, "lap_length")
    if q["status"] == "ok":
        err = abs(q["value"] - truth["length_px"])
        half = (q["ci95"][1] - q["ci95"][0]) / 2.0
        assert err <= half, (err, half)
    else:
        assert q["reason"]


# Measured: the synthetic protocol driver leaves the road on the village map for seeds 0, 1 and 2
# (max lateral offset 11.5 to 16.3 m against a 7 m half-width; the sim then stops with no lap).
# Plain pure pursuit completes the village lap (44.45 s), so the fault is the protocol's forced
# steer windows on this track, not the track or the physics. Strict xfail until that is fixed;
# the hairpin and oval protocol tests are unaffected.
@SLOW
@pytest.mark.xfail(strict=True, reason="protocol driver leaves the road on village (see comment)")
def test_e2e_village_two_laps_direct_protocol(tmp_path):
    d = _gen(tmp_path, "village", track_name="village_elevated_rush", laps=2, protocol=True)
    truth = _truth(d)
    rep = F.run_fit([d], anchor=f"lap-length:{truth['length_m']:.6f}")
    assert _q(rep, "lap_length")["metres"]["value"] == pytest.approx(truth["length_m"], rel=0.03)
    assert _q(rep, "yaw_max")["value"] == pytest.approx(2.2, rel=0.12)
