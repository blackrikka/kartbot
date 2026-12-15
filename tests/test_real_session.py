"""Tests for kartbot/real/session.py. UNTESTED against the real game: these use fake frames,
a fake clock and the dry_run key backend only. No screen, keyboard or game is touched."""

import csv
import json

import numpy as np
import pytest

from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.real import session as S
from kartbot.real.keys import KeyController
from kartbot.real.perception import PerceptionConfig
from kartbot.types import Action

ROAD = (120, 120, 120)
GRASS = (40, 160, 40)


def _perc():
    return PerceptionConfig(hsv_road_lo=(0.0, 0.0, 0.25), hsv_road_hi=(360.0, 0.2, 0.8),
                            kart_px=(60.0, 60.0), px_per_m=4.0, kart_heading_rad=np.pi / 2)


def _frame(rgb):
    return np.full((120, 120, 3), rgb, dtype=np.uint8)


def _run(grab, tmp_path=None, **kw):
    clock = S.ManualClock()
    keys = KeyController(backend="dry_run")
    logger = None
    if tmp_path is not None:
        logger = S.SessionLogger(tmp_path / "run", {"mode": "test"})
    summary = S.run_session(grab=grab, keys=keys, driver=PurePursuitDriver(), perc=_perc(),
                            logger=logger, clock=clock, sleep=clock.sleep,
                            timer=lambda: 0.0, out=lambda *_: None, **kw)
    return summary, keys


# ----------------------------------------------------------- action filter
def test_action_filter_steer_only_and_no_drift():
    a = Action(steer=0.5, throttle=1.0, drift=True, boost=True)
    assert S.ActionFilter(steer_only=True)(a) == Action(steer=0.5)
    assert S.ActionFilter(no_drift=True)(a) == Action(steer=0.5, throttle=1.0)
    assert S.ActionFilter(no_drift=False)(a) == a


# ---------------------------------------------------------------- watchdog
def test_watchdog_no_road_after_n_frames_and_reset():
    wd = S.Watchdog(no_road_frames=3)
    assert wd.update(0.0, True, 0.5, 5.0) is None
    assert wd.update(0.05, False, 0.0, 5.0) is None
    assert wd.update(0.10, False, 0.0, 5.0) is None
    assert wd.update(0.15, True, 0.5, 5.0) is None   # road again resets the count
    assert wd.update(0.20, False, 0.0, 5.0) is None
    assert wd.update(0.25, False, 0.0, 5.0) is None
    assert wd.update(0.30, False, 0.0, 5.0) == "no_road"


def test_watchdog_low_road_frac_counts_as_no_road():
    wd = S.Watchdog(no_road_frames=2, min_road_frac=0.1)
    assert wd.update(0.0, True, 0.01, 5.0) is None
    assert wd.update(0.05, True, 0.01, 5.0) == "no_road"


def test_watchdog_stuck_needs_grace_then_slow_time():
    wd = S.Watchdog(grace_s=1.0, stuck_after_s=0.5, stuck_speed_mps=0.5)
    t = 0.0
    reasons = []
    while t < 3.0:
        reasons.append(wd.update(t, True, 0.5, 0.0))
        t += 0.1
    first = next(i for i, r in enumerate(reasons) if r)
    assert reasons[first] == "stuck"
    assert first * 0.1 >= 1.0 + 0.5 - 1e-9        # not before grace plus slow time


# ------------------------------------------------------- session behaviour
def test_csv_header_matches_schema(tmp_path):
    frames = iter([_frame(ROAD)] * 5)
    summary, _ = _run(lambda: next(frames, None), tmp_path=tmp_path)
    assert summary["stopped_by"] == "source_end"
    with open(tmp_path / "run" / "frames.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == S.FRAME_COLUMNS
    assert rows[0][:4] == ["frame", "t", "dt", "loop_ms"]
    assert rows[0][-1] == "watchdog"
    assert len(rows) == 1 + 5
    meta = json.loads((tmp_path / "run" / "meta.json").read_text())
    assert meta["status"] == "finished" and meta["stop_reason"] == "source_end"


def test_fake_no_road_capture_stops_within_n_frames_with_keys_released(tmp_path):
    n = 10
    summary, keys = _run(lambda: _frame(GRASS), tmp_path=tmp_path,
                         watchdog=S.Watchdog(no_road_frames=n), max_seconds=60.0)
    assert summary["stopped_by"] == "watchdog_no_road"
    assert summary["steps"] <= n
    assert keys.held == frozenset()
    # replaying the events in order must leave nothing pressed

    held = set()
    for e in keys.events:
        held.add(e.key) if e.op == "down" else held.discard(e.key)
    assert held == set()
    rows = list(csv.DictReader(open(tmp_path / "run" / "frames.csv", newline="")))
    assert rows[-1]["watchdog"] == "no_road"
    assert all(r["on_road"] == "0" for r in rows)


def test_kill_switch_before_first_frame_sends_nothing():
    summary, keys = _run(lambda: _frame(ROAD), should_stop=lambda: True)
    assert summary["stopped_by"] == "kill_key" and summary["steps"] == 0
    assert keys.events == [] and keys.held == frozenset()


def test_dryrun_mode_logs_watchdog_but_keeps_going(tmp_path):
    frames = iter([_frame(GRASS)] * 15 + [None])
    summary, _ = _run(lambda: next(frames), tmp_path=tmp_path,
                      watchdog=S.Watchdog(no_road_frames=3), stop_on_watchdog=False)
    assert summary["stopped_by"] == "source_end" and summary["steps"] == 15
    rows = list(csv.DictReader(open(tmp_path / "run" / "frames.csv", newline="")))
    assert any(r["watchdog"] == "no_road" for r in rows)


def test_max_seconds_stops_on_clock():
    summary, _ = _run(lambda: _frame(ROAD), max_seconds=1.0)
    assert summary["stopped_by"] == "max_seconds"
    assert 15 <= summary["steps"] <= 21            # 20 Hz on the fake clock


def test_steer_only_filter_keeps_up_out_of_the_keys(tmp_path):
    keys = KeyController(backend="dry_run", roles=("left", "right"))
    clock = S.ManualClock()
    summary = S.run_session(grab=lambda: _frame(ROAD), keys=keys, driver=PurePursuitDriver(),
                            perc=_perc(), action_filter=S.ActionFilter(steer_only=True),
                            watchdog=S.Watchdog(), clock=clock, sleep=clock.sleep,
                            timer=lambda: 0.0, max_seconds=0.5, out=lambda *_: None)
    assert summary["steps"] > 0
    assert all(e.key not in ("up", "down", "shift", "ctrl") for e in keys.events)


def test_error_in_driver_still_releases_keys(tmp_path):
    class Boom(PurePursuitDriver):
        def act(self, obs):
            raise RuntimeError("boom")

    clock = S.ManualClock()
    keys = KeyController(backend="dry_run")
    with pytest.raises(RuntimeError, match="boom"):
        S.run_session(grab=lambda: _frame(ROAD), keys=keys, driver=Boom(), perc=_perc(),
                      clock=clock, sleep=clock.sleep, timer=lambda: 0.0, max_seconds=1.0,
                      out=lambda *_: None)
    assert keys.held == frozenset()


def test_png_dir_source_replays_frames_and_raw_subdir(tmp_path):
    from matplotlib.image import imsave
    raw = tmp_path / "sess" / "raw"
    raw.mkdir(parents=True)
    for i in range(5):
        imsave(raw / f"f_{i:06d}.png", _frame(ROAD))
    src = S.PngDirSource(tmp_path / "sess")          # session dir: uses raw/
    assert len(src) == 5
    frames = [src() for _ in range(5)]
    assert all(f is not None and f.shape == (120, 120, 3) and f.dtype == np.uint8 for f in frames)
    assert src() is None
    with pytest.raises(FileNotFoundError):
        S.PngDirSource(tmp_path / "empty_missing")


def test_kill_switch_without_pynput_reports_false(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "pynput", None)
    ks = S.KillSwitch("f12")
    assert ks.start() is False
    ks.trigger()
    assert ks.triggered
