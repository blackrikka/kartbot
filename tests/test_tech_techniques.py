"""Technique physics: scripted key scenarios on a straight (physics only, no track geometry).

All numeric values are GUESSES (kartbot/tech/params.py); the assertions check qualitative
ordering and margins, not the game's numbers.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from kartbot.physics import KartState, step_kart
from kartbot.tech.keys import KeyAction, KeyState
from kartbot.tech.params import TechParams
from kartbot.tech.physics import GRIP, SLIDE, TechState, step_control, step_tech
from kartbot.types import Action

P = TechParams()
DT = P.dt


def K(**kw) -> KeyState:
    return KeyState(**kw)


def M(sec: float) -> int:
    return max(1, round(sec / DT))


def timeline(st: TechState, segs, params: TechParams = P):
    """Run (seconds, KeyState) segments; returns (state, events)."""
    events = []
    for sec, keys in segs:
        for _ in range(M(sec)):
            st, ev = step_tech(st, keys, params)
            events.extend(ev)
    return st, events


def of_kind(events, kind):
    return [e for e in events if e.kind == kind]


# ------------------------------------------------------------------ base physics

def test_params_substep_is_12p5_ms():
    assert math.isclose(P.dt, 0.0125)
    assert P.n_sub == 4


def test_step_is_deterministic():
    segs = [(0.3, K(up=True, drift=True, left=True)), (0.2, K(up=True)), (0.05, K())]
    a, ea = timeline(TechState(speed=24.0), segs)
    b, eb = timeline(TechState(speed=24.0), segs)
    assert a == b
    assert ea == eb


def test_full_throttle_straight_exceeds_25_in_6s():
    st, _ = timeline(TechState(), [(6.0, K(up=True))])
    assert st.speed > 25.0
    assert st.speed <= P.vmax + 1e-9


def test_step_control_matches_substep_loop():
    action = KeyAction.hold(K(up=True))
    a, _ = step_control(TechState(speed=5.0), action)
    b = TechState(speed=5.0)
    for _ in range(P.n_sub):
        b, _ = step_tech(b, K(up=True))
    assert a == b


def test_legacy_step_kart_unchanged_snapshot():
    """Guard: legacy physics must not change when the tech package is added."""
    acts = ([Action(throttle=0.7, steer=0.3)] * 40
            + [Action(throttle=1.0, drift=True, steer=-0.5)] * 30
            + [Action(throttle=-0.4, boost=True)] * 10
            + [Action(steer=1.0)] * 20)
    st = KartState(speed=10.0)
    for a in acts:
        st = step_kart(st, a, offtrack=False)
    assert st.x == pytest.approx(80.31364795772366, rel=1e-12)
    assert st.y == pytest.approx(21.41805103705567, rel=1e-12)
    assert st.speed == pytest.approx(23.500009353062858, rel=1e-12)
    assert st.heading == pytest.approx(1.0449999999999946, rel=1e-12)

    st = KartState(speed=28.0, heading=0.3)
    for i in range(60):
        st = step_kart(st, Action(throttle=1.0, steer=0.2 * ((i // 10) % 2 * 2 - 1),
                                  drift=(i % 20 < 15)), offtrack=(i > 50))
    assert st.x == pytest.approx(80.22120471157454, rel=1e-12)
    assert st.speed == pytest.approx(10.0, rel=1e-12)


# --------------------------------------------------------- drift, instant boost

def _drift_then_fire(hold: float):
    """Drift for `hold` s with up held, release Shift, then release and re-press up."""
    st = TechState(speed=24.0)
    st, ev = timeline(st, [(hold, K(up=True, drift=True, left=True)), (0.1, K(up=True)),
                           (DT, K())])
    v_before = st.speed
    st, ev2 = timeline(st, [(0.4, K(up=True))])
    return v_before, st.speed, ev + ev2


def test_drift_classes_short_optimised_full():
    _, _, ev = _drift_then_fire(0.08)
    assert of_kind(ev, "drift_end")[0].data["cls"] == "short"
    _, _, ev = _drift_then_fire(0.25)
    assert of_kind(ev, "drift_end")[0].data["cls"] == "optimised"
    _, _, ev = _drift_then_fire(1.2)
    assert of_kind(ev, "drift_end")[0].data["cls"] == "full"


def test_instant_boost_fires_after_optimised_drift_not_after_short():
    v0, v1, ev = _drift_then_fire(0.25)
    fires = of_kind(ev, "ib_fire")
    assert len(fires) == 1
    assert fires[0].data == {"key": "up", "link": False}
    gain_opt = v1 - v0

    v0s, v1s, evs = _drift_then_fire(0.08)
    assert of_kind(evs, "ib_fire") == []
    gain_short = v1s - v0s

    # the optimised drift's instant boost adds clearly more speed than the same macro after a short
    assert gain_opt - gain_short > 2.0


def test_counter_drift_swallowed_at_0p15_and_starts_at_0p35():
    st = TechState(speed=26.0)
    st, ev = timeline(st, [
        (0.15, K(up=True, drift=True, left=True)),   # fresh start
        (DT, K(up=True)),                            # release Shift
        (DT, K(up=True, drift=True, right=True)),    # re-press with opposite arrow ~0.16 s later
        (0.1875, K(up=True)),                        # release Shift and arrows, slide decays
        (DT, K(up=True, drift=True, right=True)),    # re-press at ~0.35 s
        (0.2, K(up=True, drift=True, right=True)),
    ])
    fresh = [e for e in of_kind(ev, "drift_start") if e.data["kind"] == "fresh"]
    swallowed = of_kind(ev, "swallowed")
    cuts = [e for e in of_kind(ev, "drift_start") if e.data["kind"] == "cut"]
    assert len(fresh) == 1
    assert len(swallowed) == 1
    assert swallowed[0].data["attempt"] == "cut"
    assert swallowed[0].data["since_start"] == pytest.approx(0.15, abs=0.02)
    assert len(cuts) == 1
    assert 0.33 <= cuts[0].t <= 0.40   # re-press after the 0.25 s swallow window
    assert cuts[0].data["side"] == -1


@pytest.mark.parametrize("v0, gauge_above", [(25.1, True), (20.4, False)])
def test_new_cut_gauge_threshold_depends_on_speed(v0, gauge_above):
    """New cut (arrow switched while Shift held): gauge gained over the Shift hold vs speed.

    Macro: fresh drift left 0.3 s, new cut to the right 0.3 s, release. The new-cut bonus
    ramps in between 18 and 24 m/s. At about 24.5 m/s the hold gains >= 0.30 gauge; at about
    20 m/s it stays < 0.30.
    """
    st = TechState(speed=v0)
    st, ev = timeline(st, [(0.3, K(drift=True, left=True)),
                           (0.3, K(drift=True, right=True)),
                           (DT, K())])
    newcut = [e for e in of_kind(ev, "drift_start") if e.data["kind"] == "newcut"]
    assert len(newcut) == 1
    gauge = of_kind(ev, "drift_end")[-1].data["gauge"]
    if gauge_above:
        assert gauge >= 0.30 + 0.05
    else:
        assert gauge <= 0.30 - 0.05


def test_new_cut_is_at_the_expected_speeds():
    for v0 in (25.1, 20.4):
        st = TechState(speed=v0)
        _, ev = timeline(st, [(0.3, K(drift=True, left=True)),
                              (0.3, K(drift=True, right=True)), (DT, K())])
        newcut = next(e for e in of_kind(ev, "drift_start") if e.data["kind"] == "newcut")
        assert newcut.data["speed"] == pytest.approx(24.5 if v0 > 24 else 19.5, abs=0.6)


def test_rapid_fire_more_gauge_per_second_and_higher_end_speed_than_full_drift():
    v0 = 18.0
    # one full drift: 1.2 s, then up-only so both runs cover the same wall-clock time
    full, ev_full = timeline(TechState(speed=v0), [(1.2, K(up=True, drift=True, left=True)),
                                                   (0.1, K(up=True))])
    full_gauge_s = sum(e.data["gauge"] for e in of_kind(ev_full, "drift_end")) / 1.2

    # three 0.3 s drifts, alternating sides, each followed by an instant boost in a short gap
    st = TechState(speed=v0)
    side = 1
    events = []
    segs = []
    for i in range(3):
        arrow = {"left": side > 0, "right": side < 0}
        segs.append((0.3, K(up=True, drift=True, **arrow)))
        if i < 2:
            segs += [(0.025, K(up=True)), (DT, K()), (0.05, K(up=True))]
        side = -side
    st, events = timeline(st, segs)
    rapid_time = sum(sec for sec, _ in segs)
    rapid_gauge = sum(e.data["gauge"] for e in of_kind(events, "drift_end"))
    rapid_gauge_s = rapid_gauge / 0.9
    pad = 1.2 + 0.1 - rapid_time
    st, _ = timeline(st, [(pad, K(up=True))])
    assert len(of_kind(events, "ib_fire")) == 2

    assert rapid_gauge_s > 1.2 * full_gauge_s
    assert st.speed > full.speed + 1.0


def test_regrip_by_opposite_arrow_loses_4_to_8_m_s_more_than_chained_counter_drift():
    base = TechState(speed=20.0)
    base, _ = timeline(base, [(0.5, K(drift=True, left=True)), (0.1, K())])

    regrip, ev_r = timeline(base, [(DT, K(right=True)), (0.5, K(right=True))])
    chain, ev_c = timeline(base, [(DT, K(right=True, drift=True)),
                                  (0.5, K(right=True, drift=True))])
    assert len(of_kind(ev_r, "regrip")) == 1
    assert of_kind(ev_r, "regrip")[0].data["cause"] == "opposite"
    assert [e.data["kind"] for e in of_kind(ev_c, "drift_start")] == ["cut"]
    loss = chain.speed - regrip.speed
    assert 4.0 <= loss <= 8.0


def test_link_with_up2_gives_more_distance_than_single_key_double_fire():
    def scenario(link: bool):
        st = TechState(speed=14.0)
        st, ev = timeline(st, [
            (0.3, K(up=True, drift=True, left=True)),   # drift A, window A opens at release
            (0.1, K(up=True)),
            (0.3, K(up=True, drift=True, right=True)),  # cut: drift B, window B opens at release
            (DT, K(up=True)),
            (DT, K()),                                  # release up for fire A
            (DT, K(up=True)),                           # fire A
        ])
        x_fire = st.x
        if link:
            st, ev2 = timeline(st, [(DT, K(up=True, up2=True)), (DT, K(up=True))])
        else:
            st, ev2 = timeline(st, [(DT, K()), (DT, K(up=True))])
        st, ev3 = timeline(st, [(1.0, K(up=True))])
        return st.x - x_fire, of_kind(ev + ev2 + ev3, "ib_fire")

    dist_link, fires_link = scenario(True)
    dist_single, fires_single = scenario(False)
    assert [f.data["link"] for f in fires_link] == [False, True]
    assert [f.data["link"] for f in fires_single] == [False, False]
    assert dist_link - dist_single > 0.5  # measured ~1.3 m: the link keeps the boost running


def _slide_duration(taps: bool) -> tuple[float, str]:
    st = TechState(speed=24.0)
    st, _ = timeline(st, [(0.3, K(up=True, drift=True, left=True)), (DT, K(up=True))])
    t0 = st.t
    step = 0
    while st.mode == SLIDE and st.t - t0 < 3.0:
        tap = taps and step % 12 == 0
        keys = K(up=True, left=True) if tap else K(up=True)
        st, _ = step_tech(st, keys, P)
        step += 1
    return st.t - t0, st.mode


def test_drag_taps_keep_slide_alive_for_a_second():
    no_taps, mode_a = _slide_duration(taps=False)
    with_taps, _ = _slide_duration(taps=True)
    assert mode_a == GRIP
    assert no_taps < 0.4
    assert with_taps >= 1.0


def test_drag_tap_event_recorded_in_slide():
    st = TechState(speed=24.0)
    st, _ = timeline(st, [(0.3, K(up=True, drift=True, left=True)), (DT, K(up=True))])
    st, ev = timeline(st, [(0.1, K(up=True)), (DT, K(up=True, left=True))])
    taps = of_kind(ev, "drag_tap")
    assert len(taps) == 1
    assert taps[0].data["kkeul"] is True


def test_start_boost_only_inside_its_window():
    def press(race_t):
        st, ev = step_tech(TechState(race_t=race_t), K(up=True), P)
        return of_kind(ev, "start_boost"), st.boost_t

    inside, boost_in = press(-0.05)
    assert len(inside) == 1
    assert boost_in == pytest.approx(P.start_boost_duration, abs=1e-9)
    assert press(-0.30)[1] == 0.0
    assert press(0.20)[1] == 0.0
    # only once per race
    st, _ = step_tech(TechState(race_t=-0.05), K(up=True), P)
    st, ev = step_tech(replace(st, prev_keys=K()), K(up=True), P)  # release and re-press
    assert of_kind(ev, "start_boost") == []


def test_momentum_builds_in_drift_and_decays_after():
    st, _ = timeline(TechState(speed=24.0), [(1.0, K(up=True, drift=True, left=True))])
    built = st.tan
    assert built > 0.2
    st, _ = timeline(st, [(0.5, K(up=True))])
    assert st.tan < 0.5 * built


def test_spin_releasing_forward_in_drift_increases_slip():
    base = TechState(speed=20.0)
    base, _ = timeline(base, [(0.2, K(up=True, drift=True, left=True))])
    no_spin, _ = timeline(base, [(0.3, K(up=True, drift=True, left=True))])
    spin, ev = timeline(base, [(0.3, K(drift=True, left=True))])
    assert len(of_kind(ev, "spin")) == 1
    assert abs(spin.beta) > abs(no_spin.beta) + 0.05
    assert abs(spin.beta) <= P.beta_cap_spin + 1e-9
