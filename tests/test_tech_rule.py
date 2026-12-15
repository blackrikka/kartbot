"""TechRuleDriver, the macro library and the Task 6 acceptance checks (seed 0 on all six tracks)."""

from __future__ import annotations

import numpy as np
import pytest

from kartbot.drivers.tech_rule import TechRuleDriver
from kartbot.tech import macros as M
from kartbot.tech.env import TechKartEnv
from kartbot.tech.keys import KeyAction
from kartbot.tech.params import DEFAULT_TECH_PARAMS as P
from kartbot.tech.stats import CORE_LABELS, episode_stats, run_with_events
from kartbot.tracks import ALL_TRACKS

ACCEPT_TRACKS = ALL_TRACKS + ["village_elevated_rush"]


def _every_cs_is_four_templates(macro):
    return all(isinstance(cs, tuple) and len(cs) == M.SUB and all(isinstance(t, M.Tpl) for t in cs)
               for cs in macro)


# ------------------------------------------------------------------- macros

def test_all_macros_are_whole_control_steps():
    macros = [M.drift_hold(1, 4), M.drift_release(2), M.instant_boost_fire(), M.link_fire(),
              M.drag_taps(2, -1), M.start_boost(), M.wait(), M.booster_key(),
              M.newcut_straight(1)]
    for m in macros:
        assert _every_cs_is_four_templates(m)


def test_drift_hold_first_step_carries_the_side_arrow():
    m = M.drift_hold(-1, 3)
    assert all(t.arrow == "right" and t.drift for t in m[0])
    assert all(t.arrow == "pp" and t.drift for cs in m[1:] for t in cs)


def test_instant_boost_fire_releases_then_presses_up_within_one_step():
    (cs,) = M.instant_boost_fire()
    ups = [t.up for t in cs]
    assert ups[0] is False and ups[1] is True
    assert not any(t.drift for t in cs)          # never during a Shift hold (that would spin)


def test_link_fire_presses_up2_while_up_is_held():
    (cs,) = M.link_fire()
    assert all(t.up and t.up2 for t in cs)


def test_newcut_flips_are_spaced_past_t_swallow():
    flips = []
    last = None
    for i, cs in enumerate(M.newcut_straight(1)):
        arrow = cs[0].arrow
        if last is not None and arrow != last and arrow in ("left", "right"):
            flips.append(i)
        if arrow in ("left", "right"):
            last = arrow
    assert len(flips) >= 2
    gaps = np.diff(flips) * P.dt_ctrl
    assert np.all(gaps >= P.t_swallow)           # a closer flip would be swallowed


# ------------------------------------------------------------------- driver

def test_driver_returns_four_frame_key_action():
    env = TechKartEnv("oval", seed=0)
    obs, _ = env.reset()
    act = TechRuleDriver().act_keys(obs)
    assert isinstance(act, KeyAction)
    assert len(act) == P.n_sub


def test_driver_is_deterministic():
    lap = []
    for _ in range(2):
        res = episode_stats(TechKartEnv("snake", seed=0), TechRuleDriver(), seed=0)
        lap.append((res["finished"], res["lap_time"]))
    assert lap[0] == lap[1]


def test_start_boost_fires_inside_countdown_window():
    res = run_with_events(TechKartEnv("oval", seed=0), TechRuleDriver(), seed=0)
    starts = [e for e in res["events"] if e.kind == "start_boost"]
    assert len(starts) == 1
    assert P.start_lo <= starts[0].data["race_t"] <= P.start_hi


def test_no_start_boost_when_countdown_disabled():
    res = run_with_events(TechKartEnv("oval", seed=0, countdown_s=0.0), TechRuleDriver(), seed=0)
    assert not [e for e in res["events"] if e.kind == "start_boost"]


def test_straight_chains_wait_for_line_and_heading():
    drv = TechRuleDriver()

    class _Obs:
        lateral_offset = 0.5
        heading_error = 0.0

    assert drv._on_line(_Obs()) is False
    _Obs.lateral_offset = 0.1
    _Obs.heading_error = 0.02
    assert drv._on_line(_Obs()) is True


def test_no_accidental_drag_taps_with_the_default_driver():
    """Drag taps must come from macros, not from PWM pulses of the drift-side arrow in SLIDE."""
    for name in ACCEPT_TRACKS:
        res = run_with_events(TechKartEnv(name, seed=0), TechRuleDriver(), seed=0)
        taps = [e for e in res["events"] if e.kind == "drag_tap"]
        assert taps == [], name


# -------------------------------------------------------- Task 6 acceptance

@pytest.mark.parametrize("track", ACCEPT_TRACKS)
def test_tech_rule_finishes_every_track_at_seed_0(track):
    res = episode_stats(TechKartEnv(track, seed=0), TechRuleDriver(), seed=0)
    assert res["finished"], f"TechRuleDriver did not finish {track}"
    assert res["lap_time"] < 2.5 * TechKartEnv(track, seed=0).track.length / 15.0


def test_tech_rule_uses_at_least_four_technique_types():
    used = set()
    for name in ACCEPT_TRACKS:
        res = episode_stats(TechKartEnv(name, seed=0), TechRuleDriver(), seed=0)
        used |= {lab for lab in CORE_LABELS if res["totals"][lab]["count"] > 0}
    assert len(used) >= 4, sorted(used)
