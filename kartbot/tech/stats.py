"""Technique classifier: TechEvent streams -> counts and seconds per technique (per lap).

Core labels (docs/TECH_PLAN.md scope):
    drift_short, drift_optimised, drift_full   one per Shift hold, seconds = hold duration
    instant_boost                              ib_fire without link, seconds = nominal t_ib
    link                                       ib_fire with link, seconds = nominal t_ib
    rapid_fire                                 chain of >= 2 holds; each next hold starts within
                                               w_ib after the previous release, and the previous
                                               hold opened an instant-boost window; seconds = span
    drag                                       slide (drift release to regrip / new hold) with
                                               >= 1 drag tap; seconds = slide duration
    cutting / new_cutting                      drift starts "cut" / "newcut" (seconds 0: instant)
    start_boost                                seconds = start_boost_duration
    spin                                       spin_end events, seconds = measured duration

Emergent labels (pattern labels; they may overlap with each other and with core labels):
    momentum             hold started by cut/newcut/resume with carried momentum T >= 0.3
    double_drift         chain of exactly 2 holds
    short_full, full_short, short_short_full
                         consecutive class patterns inside a chain (non-overlapping matches)
    two_drift_three_ib   chain of exactly 2 holds with 3 instant-boost fires (incl. link) in
                         the chain span plus one window
    rapid_drag           slide with >= 2 drag taps
Not recognised: twisting (비틀기) has no event pattern in this physics; it is never reported.

Booster use is reported separately as "booster" (game item, not a technique).

Seconds for instantaneous labels are nominal (t_ib, start_boost_duration), not measured
boost-speed gains. Time bases: TechEvent.t is seconds since env reset; occurrences are reported
in seconds since GO (t - countdown_s), and lap assignment uses the lap times (since GO).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from typing import Iterable, Sequence

from kartbot.tech.keys import KeyDriver
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams
from kartbot.tech.physics import CLS_FULL, CLS_OPTIMISED, CLS_SHORT, TechEvent

CORE_LABELS = ("drift_short", "drift_optimised", "drift_full", "instant_boost", "rapid_fire",
               "drag", "link", "cutting", "new_cutting", "start_boost", "spin")
EMERGENT_LABELS = ("momentum", "double_drift", "short_full", "full_short", "short_short_full",
                   "two_drift_three_ib", "rapid_drag")
ALL_LABELS = CORE_LABELS + EMERGENT_LABELS
BOOSTER_LABEL = "booster"
MOMENTUM_TAN = 0.3      # momentum T carried into a counter-drift that counts as "momentum"

_CLS_LABEL = {CLS_SHORT: "drift_short", CLS_OPTIMISED: "drift_optimised", CLS_FULL: "drift_full"}
_PATTERNS = (("short_full", (CLS_SHORT, CLS_FULL)),
             ("full_short", (CLS_FULL, CLS_SHORT)),
             ("short_short_full", (CLS_SHORT, CLS_SHORT, CLS_FULL)))


@dataclass(frozen=True)
class Occurrence:
    name: str
    t0: float        # s since GO
    t1: float        # s since GO
    seconds: float


@dataclass(frozen=True)
class _Hold:
    t0: float        # s since reset: Shift press (or the start of its chain of newcuts)
    t1: float        # s since reset: drift end (Shift released or speed too low)
    cls: str
    duration: float  # s Shift held
    start_kind: str  # kind of the drift_start that opened the hold
    tan: float       # momentum carried in
    window: bool     # opened an instant-boost window


@dataclass
class _Slide:
    t0: float
    t1: float = float("nan")
    taps: int = 0


def classify(events: Iterable[TechEvent], params: TechParams = DEFAULT_TECH_PARAMS,
             countdown_s: float = 0.0) -> list[Occurrence]:
    """Turn an event stream (in time order) into labelled occurrences, sorted by start time."""
    go = float(countdown_s)
    occ: list[Occurrence] = []

    def add(name: str, t0: float, t1: float, seconds: float) -> None:
        occ.append(Occurrence(name, t0 - go, t1 - go, float(seconds)))

    holds: list[_Hold] = []
    ib_times: list[float] = []
    slides: list[_Slide] = []
    open_hold: dict | None = None
    open_slide: _Slide | None = None
    last_t = go

    for e in events:
        last_t = max(last_t, e.t)
        k = e.kind
        if k == "drift_start":
            kind = e.data.get("kind")
            if kind == "cut":
                add("cutting", e.t, e.t, 0.0)
            elif kind == "newcut":
                add("new_cutting", e.t, e.t, 0.0)
            if open_hold is None:
                open_hold = {"t0": e.t, "kind": kind, "tan": float(e.data.get("tan", 0.0))}
            if open_slide is not None:
                open_slide.t1 = e.t
                slides.append(open_slide)
                open_slide = None
        elif k == "drift_end":
            d = e.data
            start = open_hold["t0"] if open_hold is not None else e.t - float(d["duration"])
            kind = open_hold["kind"] if open_hold is not None else None
            tan = open_hold["tan"] if open_hold is not None else 0.0
            cls = d["cls"]
            window = cls != CLS_SHORT and float(d["beta_max"]) >= params.beta_ib
            holds.append(_Hold(t0=start, t1=e.t, cls=cls, duration=float(d["duration"]),
                               start_kind=kind or "", tan=tan, window=window))
            open_hold = None
            open_slide = _Slide(t0=e.t)
        elif k == "regrip":
            if open_slide is not None:
                open_slide.t1 = e.t
                slides.append(open_slide)
                open_slide = None
        elif k == "drag_tap":
            if open_slide is not None:
                open_slide.taps += 1
        elif k == "ib_fire":
            link = bool(e.data.get("link", False))
            add("link" if link else "instant_boost", e.t, e.t + params.t_ib, params.t_ib)
            ib_times.append(e.t)
        elif k == "start_boost":
            add("start_boost", e.t, e.t + params.start_boost_duration,
                params.start_boost_duration)
        elif k == "spin_end":
            dur = float(e.data.get("duration", 0.0))
            add("spin", e.t - dur, e.t, dur)
        elif k == "boost_use":
            add(BOOSTER_LABEL, e.t, e.t + params.boost_duration, params.boost_duration)

    if open_slide is not None:
        open_slide.t1 = last_t
        slides.append(open_slide)

    for h in holds:
        add(_CLS_LABEL.get(h.cls, "drift_full"), h.t0, h.t1, h.duration)
        if h.start_kind in ("cut", "newcut", "resume") and h.tan >= MOMENTUM_TAN:
            add("momentum", h.t0, h.t1, h.duration)

    for s in slides:
        if s.taps >= 1:
            add("drag", s.t0, s.t1, s.t1 - s.t0)
        if s.taps >= 2:
            add("rapid_drag", s.t0, s.t1, s.t1 - s.t0)

    for chain in _chains(holds, params.w_ib, require_window=True):
        if len(chain) >= 2:
            add("rapid_fire", chain[0].t0, chain[-1].t1, chain[-1].t1 - chain[0].t0)

    for chain in _chains(holds, params.w_ib, require_window=False):
        if len(chain) < 2:
            continue
        span0, span1 = chain[0].t0, chain[-1].t1
        classes = [h.cls for h in chain]
        if len(chain) == 2:
            add("double_drift", span0, span1, span1 - span0)
            ibs = sum(1 for t in ib_times if span0 <= t <= span1 + params.w_ib)
            if ibs == 3:
                add("two_drift_three_ib", span0, span1, span1 - span0)
        for name, pat in _PATTERNS:
            i = 0
            while i + len(pat) <= len(classes):
                if tuple(classes[i:i + len(pat)]) == pat:
                    seg = chain[i:i + len(pat)]
                    add(name, seg[0].t0, seg[-1].t1, sum(h.duration for h in seg))
                    i += len(pat)
                else:
                    i += 1

    occ.sort(key=lambda o: (o.t0, o.name))
    return occ


def _chains(holds: Sequence[_Hold], w_ib: float, require_window: bool) -> list[list[_Hold]]:
    """Group holds into chains: the next hold starts within w_ib after the previous release.
    With require_window, that previous release must also have opened an instant-boost window
    (rapid fire); without it, any close follow-up joins (emergent patterns)."""
    chains: list[list[_Hold]] = []
    cur: list[_Hold] = []
    for h in holds:
        linked = 0.0 <= h.t0 - cur[-1].t1 <= w_ib if cur else False
        if cur and linked and (cur[-1].window or not require_window):
            cur.append(h)
        else:
            if cur:
                chains.append(cur)
            cur = [h]
    if cur:
        chains.append(cur)
    return chains


def summarise(occurrences: Sequence[Occurrence], lap_times: Sequence[float] = ()) -> dict:
    """Counts and seconds per label, in total and per completed lap.

    Lap k (1-based) covers GO-relative times in [end_{k-1}, end_k), with end_k the cumulative lap
    time. Occurrences after the last completed lap are counted in the totals only.
    """
    def empty() -> dict:
        return {name: {"count": 0, "seconds": 0.0} for name in ALL_LABELS + (BOOSTER_LABEL,)}

    ends = list(accumulate(float(x) for x in lap_times))
    totals = empty()
    laps = [empty() for _ in ends]
    for o in occurrences:
        totals[o.name]["count"] += 1
        totals[o.name]["seconds"] += o.seconds
        idx = bisect_right(ends, o.t0)
        if idx < len(ends):
            laps[idx][o.name]["count"] += 1
            laps[idx][o.name]["seconds"] += o.seconds
    return {"totals": totals, "laps": laps}


def run_with_events(env, driver, seed: int = 0) -> dict:
    """Run one episode on a TechKartEnv and collect every event. Legacy drivers get Actions,
    KeyDrivers get KeyActions (same dispatch as kartbot.env.run_episode)."""
    obs, info = env.reset(seed=seed)
    driver.reset()
    key_driver = isinstance(driver, KeyDriver)
    events: list[TechEvent] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action = driver.act_keys(obs) if key_driver else driver.act(obs)
        obs, _, terminated, truncated, info = env.step(action)
        events.extend(info["tech_events"])
    finished = bool(info["finished"])
    total_len = env.laps * env.track.length
    return {
        "finished": finished,
        "lap_time": float(info["t"]) if finished else None,
        "lap_times": list(info["lap_times"]),
        "progress_frac": float(min(1.0, max(0.0, info["progress_m"] / total_len))),
        "events": events,
        "countdown_s": float(env.countdown_s),
    }


def episode_stats(env, driver, seed: int = 0) -> dict:
    """run_with_events + classify + summarise, as one dict (what the reports print)."""
    res = run_with_events(env, driver, seed=seed)
    occ = classify(res["events"], env.tech_params, res["countdown_s"])
    summary = summarise(occ, res["lap_times"])
    return {
        "finished": res["finished"],
        "lap_time": res["lap_time"],
        "lap_times": res["lap_times"],
        "totals": summary["totals"],
        "laps": summary["laps"],
        "occurrences": occ,
    }


def techniques_used(totals: dict) -> list[str]:
    """Core labels with at least one occurrence (booster excluded)."""
    return [name for name in CORE_LABELS if totals.get(name, {}).get("count", 0) > 0]
