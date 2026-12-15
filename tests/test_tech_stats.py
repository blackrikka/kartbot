"""Technique classifier on synthetic event streams (no physics involved)."""

from __future__ import annotations

import pytest

from kartbot.tech.params import DEFAULT_TECH_PARAMS as P
from kartbot.tech.physics import CLS_FULL, CLS_OPTIMISED, CLS_SHORT, TechEvent
from kartbot.tech.stats import (ALL_LABELS, CORE_LABELS, classify, summarise,
                                techniques_used)


def ev(name, t, /, **data):
    return TechEvent(name, t, data)


def start(t, kind="fresh", tan=0.0):
    return ev("drift_start", t, kind=kind, side=1, speed=24.0, beta=0.0, tan=tan)


def end(t, duration, cls, beta_max=0.2):
    return ev("drift_end", t, cls=cls, duration=duration, beta_max=beta_max, gauge=0.0)


def fire(t, link=False):
    return ev("ib_fire", t, key="up", link=link)


def names(occ):
    return [o.name for o in occ]


def count(occ, name):
    return sum(1 for o in occ if o.name == name)


def secs(occ, name):
    return sum(o.seconds for o in occ if o.name == name)


def test_optimised_drift_with_instant_boost_counts_seconds_and_boost():
    occ = classify([start(1.0), end(1.3, 0.3, CLS_OPTIMISED, beta_max=0.2), fire(1.4)])
    assert count(occ, "drift_optimised") == 1
    assert secs(occ, "drift_optimised") == pytest.approx(0.3)
    assert count(occ, "instant_boost") == 1
    assert secs(occ, "instant_boost") == pytest.approx(P.t_ib)
    assert count(occ, "link") == 0


def test_short_drift_opens_no_window_so_no_instant_boost_is_expected():
    # the physics only fires ib after a non-short drift; the classifier reports what happened
    occ = classify([start(1.0), end(1.08, 0.08, CLS_SHORT, beta_max=0.3)])
    assert count(occ, "drift_short") == 1
    assert count(occ, "rapid_fire") == 0
    assert count(occ, "drift_optimised") == 0


def test_full_drift_seconds_and_class():
    occ = classify([start(0.0), end(1.2, 1.2, CLS_FULL, beta_max=0.4)])
    assert count(occ, "drift_full") == 1
    assert secs(occ, "drift_full") == pytest.approx(1.2)


def test_link_is_separate_from_instant_boost():
    occ = classify([fire(0.0), fire(0.2, link=True)])
    assert count(occ, "instant_boost") == 1
    assert count(occ, "link") == 1


def test_rapid_fire_chain_of_three_drifts_with_windows():
    # three optimised drifts; each release opens a window and the next press comes 0.2 s later
    evs = [start(1.0), end(1.2, 0.2, CLS_OPTIMISED), fire(1.25),
           start(1.45), end(1.7, 0.25, CLS_OPTIMISED), fire(1.75),
           start(1.95), end(2.2, 0.25, CLS_OPTIMISED)]
    occ = classify(evs)
    assert count(occ, "rapid_fire") == 1
    rf = [o for o in occ if o.name == "rapid_fire"][0]
    assert rf.seconds == pytest.approx(2.2 - 1.0)
    assert count(occ, "double_drift") == 0          # chain of three, not two
    assert count(occ, "drift_optimised") == 3


def test_drift_start_after_window_expired_is_not_rapid_fire():
    evs = [start(1.0), end(1.2, 0.2, CLS_OPTIMISED), start(1.2 + P.w_ib + 0.1),
           end(1.2 + P.w_ib + 0.3, 0.2, CLS_OPTIMISED)]
    assert count(classify(evs), "rapid_fire") == 0


def test_release_without_window_breaks_chain():
    # short drift has no window, so the next drift does not join it
    evs = [start(1.0), end(1.1, 0.1, CLS_SHORT), start(1.2), end(1.4, 0.2, CLS_OPTIMISED)]
    assert count(classify(evs), "rapid_fire") == 0


def test_short_full_and_full_short_patterns():
    evs = [start(1.0), end(1.1, 0.1, CLS_SHORT, beta_max=0.3),   # short opens no window
           start(1.3), end(1.9, 0.6, CLS_FULL, beta_max=0.4)]
    occ = classify(evs)
    assert count(occ, "short_full") == 1                        # emergent: follow-up <= w_ib
    assert count(occ, "rapid_fire") == 0                        # no window, so not rapid fire

    evs = [start(1.0), end(1.3, 0.3, CLS_OPTIMISED, beta_max=0.2), fire(1.31),
           start(1.5), end(1.6, 0.1, CLS_SHORT, beta_max=0.2),
           ]
    occ = classify(evs)
    assert count(occ, "full_short") == 0                        # optimised, not full
    assert count(occ, "rapid_fire") == 1

    evs = [start(1.0), end(1.9, 0.9, CLS_FULL, beta_max=0.4), fire(1.95),
           start(2.05), end(2.15, 0.1, CLS_SHORT, beta_max=0.3)]
    occ = classify(evs)
    assert count(occ, "full_short") == 1
    assert secs(occ, "full_short") == pytest.approx(1.0)


def test_short_short_full_pattern_and_two_drift_three_ib():
    evs = [start(0.0), end(0.2, 0.2, CLS_OPTIMISED), fire(0.25),
           start(0.4), end(0.6, 0.2, CLS_OPTIMISED), fire(0.65), fire(0.7, link=True)]
    occ = classify(evs)
    assert count(occ, "double_drift") == 1
    assert count(occ, "two_drift_three_ib") == 1

    evs = [start(0.0), end(0.1, 0.1, CLS_SHORT, beta_max=0.3),
           start(0.2), end(0.3, 0.1, CLS_SHORT, beta_max=0.3)]
    assert count(classify(evs), "short_short_full") == 0

    evs = [start(0.0), end(0.3, 0.3, CLS_OPTIMISED, beta_max=0.2), fire(0.31),
           start(0.5), end(0.6, 0.1, CLS_SHORT, beta_max=0.3), fire(0.61),
           start(0.7), end(1.3, 0.6, CLS_FULL, beta_max=0.4)]
    occ = classify(evs)
    assert count(occ, "rapid_fire") == 1
    assert count(occ, "short_short_full") == 0


def test_short_short_full_matches_on_three_consecutive_chained_holds():
    evs = [start(0.0), end(0.1, 0.1, CLS_SHORT, beta_max=0.2), fire(0.11),
           start(0.25), end(0.35, 0.1, CLS_SHORT, beta_max=0.2), fire(0.36),
           start(0.5), end(1.1, 0.6, CLS_FULL, beta_max=0.4)]
    occ = classify(evs)
    assert count(occ, "short_short_full") == 1
    assert secs(occ, "short_short_full") == pytest.approx(0.1 + 0.1 + 0.6)


def test_cutting_and_new_cutting_counts_have_no_seconds():
    occ = classify([start(0.0), ev("drift_start", 0.5, kind="cut", side=-1, speed=20.0,
                                   beta=0.0, tan=0.0),
                    ev("drift_start", 0.8, kind="newcut", side=1, speed=24.5, beta=0.0,
                       tan=0.0)])
    assert count(occ, "cutting") == 1
    assert count(occ, "new_cutting") == 1
    assert secs(occ, "cutting") == 0.0 and secs(occ, "new_cutting") == 0.0


def test_momentum_from_counter_drift_with_carried_tan():
    occ = classify([start(0.0, tan=0.0), end(0.4, 0.4, CLS_OPTIMISED),
                    start(0.9, kind="cut", tan=0.5), end(1.3, 0.4, CLS_OPTIMISED)])
    assert count(occ, "momentum") == 1
    assert secs(occ, "momentum") == pytest.approx(0.4)


def test_drag_taps_make_a_drag_with_slide_duration_and_rapid_drag_needs_two_taps():
    evs = [start(0.0), end(1.0, 1.0, CLS_FULL, beta_max=0.4),
           ev("drag_tap", 1.2, beta=0.3, speed=20.0, kkeul=True),
           ev("regrip", 1.6, cause="slip", speed=19.0, beta=0.01, tan=0.0)]
    occ = classify(evs)
    assert count(occ, "drag") == 1
    assert secs(occ, "drag") == pytest.approx(0.6)
    assert count(occ, "rapid_drag") == 0

    evs = [start(0.0), end(1.0, 1.0, CLS_FULL, beta_max=0.4),
           ev("drag_tap", 1.1, beta=0.3, speed=20.0, kkeul=True),
           ev("drag_tap", 1.3, beta=0.3, speed=20.0, kkeul=True),
           ev("regrip", 1.8, cause="escape", speed=18.0, beta=0.0, tan=0.0)]
    occ = classify(evs)
    assert count(occ, "drag") == 1
    assert count(occ, "rapid_drag") == 1


def test_drag_tap_outside_a_slide_is_ignored():
    occ = classify([ev("drag_tap", 0.5, beta=0.3, speed=20.0, kkeul=False)])
    assert count(occ, "drag") == 0


def test_slide_ends_at_a_new_drift_start():
    evs = [start(0.0), end(1.0, 1.0, CLS_FULL, beta_max=0.4),
           ev("drag_tap", 1.1, beta=0.3, speed=20.0, kkeul=True),
           start(1.5, kind="cut", tan=0.0), end(2.0, 0.5, CLS_OPTIMISED)]
    occ = classify(evs)
    drag = [o for o in occ if o.name == "drag"]
    assert len(drag) == 1
    assert drag[0].t1 == pytest.approx(1.5)


def test_start_boost_and_spin_and_booster():
    evs = [ev("start_boost", 0.02, race_t=0.0, key="up"),
           ev("spin_end", 2.0, duration=0.35, reason="forward"),
           ev("boost_use", 3.0, boosters_left=0)]
    occ = classify(evs, countdown_s=1.0)
    assert count(occ, "start_boost") == 1
    assert secs(occ, "start_boost") == pytest.approx(P.start_boost_duration)
    assert count(occ, "spin") == 1
    assert secs(occ, "spin") == pytest.approx(0.35)
    assert count(occ, "booster") == 1
    # times are re-based to GO (countdown 1.0 s)
    assert [o.t0 for o in occ if o.name == "start_boost"][0] == pytest.approx(0.02 - 1.0)


def test_labels_are_all_listed_and_techniques_used_excludes_booster():
    occ = classify([ev("boost_use", 0.0, boosters_left=1)])
    totals = summarise(occ)["totals"]
    assert set(totals) == set(ALL_LABELS) | {"booster"}
    assert techniques_used(totals) == []
    assert set(CORE_LABELS) <= set(ALL_LABELS)


def test_lap_assignment_by_cumulative_lap_times():
    # lap 1 ends at 5.0 s after GO, lap 2 at 9.0 s; a drift at 4.0, one at 6.0, one at 10.0
    evs = [start(4.0), end(4.5, 0.5, CLS_OPTIMISED), start(6.0), end(6.5, 0.5, CLS_OPTIMISED),
           start(10.0), end(10.5, 0.5, CLS_OPTIMISED)]
    out = summarise(classify(evs), lap_times=[5.0, 4.0])
    assert out["laps"][0]["drift_optimised"]["count"] == 1
    assert out["laps"][1]["drift_optimised"]["count"] == 1
    assert out["totals"]["drift_optimised"]["count"] == 3     # the one after the last lap too


def test_techniques_used_lists_core_labels_with_occurrences():
    occ = classify([start(0.0), end(0.3, 0.3, CLS_OPTIMISED), fire(0.31),
                    ev("start_boost", 0.0, race_t=0.0, key="up")])
    used = techniques_used(summarise(occ)["totals"])
    assert used == ["drift_optimised", "instant_boost", "start_boost"]
