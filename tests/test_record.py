"""Tests for kartbot.real.record (record mode). Synthetic frames and scripted keys only.

Nothing here opens a keyboard, a screen or pynput. The record loop is driven with ManualClock.
record mode must never build a key backend: the tests make that a hard failure.
"""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imread

import kartbot.real.keys as K
from kartbot.real import record as R
from kartbot.real.perception import PerceptionConfig
from kartbot.real.session import ManualClock
from test_egomotion import HALF_PI, KART, render_rotating

REPO = Path(__file__).resolve().parents[1]
RECORD_PY = REPO / "kartbot" / "real" / "record.py"
EGO_PY = REPO / "kartbot" / "real" / "egomotion.py"
KEYMAP = dict(K.DEFAULT_KEYMAP)


def _perc():
    return PerceptionConfig(hsv_road_lo=(0.0, 0.0, 0.25), hsv_road_hi=(360.0, 0.2, 0.8),
                            kart_px=KART, px_per_m=4.0, kart_heading_rad=HALF_PI)


def _rgb(mask):
    img = np.zeros(mask.shape + (3,), dtype=np.uint8)
    img[...] = (20, 20, 20)
    img[mask] = (150, 150, 150)
    return img


def _frames(n, speed=1.3):
    return [_rgb(render_rotating((speed * t, 0.0, HALF_PI))) for t in range(n)]


def _grab_from(frames):
    it = iter(frames)

    def grab():
        return next(it, None)
    return grab


def _run(tmp_path, frames, events=(), *, rec=None, laps=None, max_seconds=60.0, debug_frames=0,
         countdown_s=0.0, should_stop=lambda: None, monitor_clock=None):
    clock = monitor_clock or ManualClock()
    rec = rec or R.RecordConfig()
    meta = R.build_meta(rec=rec, perc=_perc(), cfg={}, keymap=KEYMAP, map_name="village_elevated_rush",
                        laps=laps, note="", debug_frames=debug_frames, argv=["test"])
    logger = R.RecordLogger(tmp_path, meta, debug_frames=debug_frames)
    summary = R.run_record(grab=_grab_from(frames), key_source=R.ScriptedKeySource(events),
                           perc=_perc(), rec=rec, logger=logger, clock=clock, sleep=clock.sleep,
                           should_stop=should_stop, max_seconds=max_seconds, laps=laps,
                           countdown_s=countdown_s, debug_frames=debug_frames, out=lambda *_: None)
    return summary


def _rows(path):
    with open(Path(path) / "frames.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _events(path):
    with open(Path(path) / "events.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class _FakeKey:
    def __init__(self, name=None, char=None):
        self._name = name
        if char is not None:
            self.char = char

    def __str__(self):
        return self._name or ""


# ----------------------------------------------------------- no key backend
def test_run_record_never_builds_a_key_controller(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("record mode must not build a key backend")
    monkeypatch.setattr(K.KeyController, "__init__", boom)
    monkeypatch.setattr(K, "_make_backend", boom)
    summary = _run(tmp_path / "rec", _frames(20), max_seconds=10.0)
    assert summary["n_frames"] == 20
    assert summary["stop_reason"] == "source_end"


def test_module_imports_are_passive():
    forbidden_names = {"KeyController", "_make_backend", "pydirectinput"}
    for path in (RECORD_PY, EGO_PY):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for alias in node.names:
                    assert alias.name not in forbidden_names, (path.name, alias.name)
                    assert mod != "pynput.keyboard" or alias.name != "Controller"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("pydirectinput", "mss", "pynput")), path.name
        # pynput and mss only inside functions (lazy), never at module level
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [getattr(node, "module", None) or ""] + [a.name for a in node.names]
                assert not any(n.startswith(("pynput", "mss", "pydirectinput")) for n in names), path.name


def test_record_py_has_no_key_output_calls():
    """Code only: docstrings may say these features are NOT implemented."""
    tree = ast.parse(RECORD_PY.read_text(encoding="utf-8"))
    forbidden_calls = {"press", "release", "keyDown", "keyUp", "Controller", "KeyController",
                       "_make_backend", "pydirectinput"}
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                assert f.attr not in forbidden_calls, f.attr
            if isinstance(f, ast.Name):
                assert f.id not in forbidden_calls, f.id
        if isinstance(node, ast.Name):
            names.add(node.id)
        if isinstance(node, ast.alias):
            names.add(node.name)
        if isinstance(node, ast.keyword) and node.arg == "suppress":
            assert not (isinstance(node.value, ast.Constant) and node.value.value is True)
    assert not names & {"KeyController", "_make_backend", "pydirectinput"}


# ------------------------------------------------------------- key mapping
def test_role_of_maps_only_game_keys():
    assert R.role_of("shift", KEYMAP) == "drift"
    assert R.role_of("shift_l", KEYMAP) == "drift"
    assert R.role_of("shift_r", KEYMAP) == "drift"
    assert R.role_of("ctrl_l", KEYMAP) == "boost"
    assert R.role_of("Key.left", KEYMAP) == "left"
    assert R.role_of("up", KEYMAP) == "up"
    for other in ("a", "enter", "space", "1", "9", "esc", "tab", "f9", "f12"):
        assert R.role_of(other, KEYMAP) is None, other


def test_unknown_keys_are_not_queued():
    src = R.PynputKeySource(KEYMAP, clock=lambda: 1.0)
    src._on_event(_FakeKey(char="a"), True)
    src._on_event(_FakeKey("Key.enter"), True)
    src._on_event(_FakeKey("Key.space"), False)
    src._on_event(_FakeKey("Key.shift"), True)
    assert len(src._queue) == 1
    assert src._queue[0][1:] == ("key", "drift", "down")


def test_pynput_source_start_returns_false_without_pynput(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "pynput", None)
    src = R.PynputKeySource(KEYMAP)
    assert src.start() is False


def test_autorepeat_press_logged_once(tmp_path):
    events = [(0.2, "key", "left", "down"), (0.25, "key", "left", "down"),
              (0.30, "key", "left", "down"), (0.50, "key", "left", "up")]
    _run(tmp_path, _frames(20), events, max_seconds=10.0)
    ev = [e for e in _events(tmp_path) if e["kind"] == "key"]
    assert [(e["name"], e["op"]) for e in ev] == [("left", "down"), ("left", "up")]


def test_scripted_keys_appear_in_frame_states(tmp_path):
    events = [(0.2, "key", "left", "down"), (0.5, "key", "left", "up"),
              (0.3, "key", "boost", "down"), (0.4, "key", "boost", "up")]
    _run(tmp_path, _frames(15), events, max_seconds=10.0)
    rows = _rows(tmp_path)
    by_t = {float(r["t"]): r for r in rows}
    assert by_t[0.15]["k_left"] == "0"
    assert by_t[0.2]["k_left"] == "1"                          # event with t <= frame t counts
    assert by_t[0.25]["k_left"] == "1"
    assert by_t[0.35]["k_boost"] == "1"
    assert by_t[0.45]["k_boost"] == "0"
    assert by_t[0.55]["k_left"] == "0"


def test_only_game_key_names_in_events(tmp_path):
    _run(tmp_path, _frames(5), [(0.1, "key", "left", "down"), (0.2, "key", "left", "up")],
         max_seconds=10.0)
    for e in _events(tmp_path):
        if e["kind"] == "key":
            assert e["name"] in R.KEY_ROLES


# ------------------------------------------------------- marks, stop, laps
def test_f9_marks_are_counted_and_stop_is_f12(tmp_path):
    events = [(0.0, "mark", "lap", ""), (0.5, "mark", "lap", ""), (0.72, "stop", "f12", "")]
    summary = _run(tmp_path, _frames(200), events, max_seconds=60.0)
    assert summary["stop_reason"] == "f12"
    assert summary["n_marks"] == 2
    rows = _rows(tmp_path)
    last_t = float(rows[-1]["t"])
    assert 0.72 <= last_t < 0.72 + 0.05 + 1e-6              # stops within one frame
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["stop_reason"] == "f12" and meta["status"] == "finished"
    assert any(e["kind"] == "stop" and e["name"] == "f12" for e in _events(tmp_path))


def test_laps_autostop_two_seconds_after_laps_plus_one_mark(tmp_path):
    events = [(0.0, "mark", "lap", ""), (5.0, "mark", "lap", ""), (10.0, "mark", "lap", "")]
    summary = _run(tmp_path, _frames(400), events, laps=2, max_seconds=60.0)
    assert summary["stop_reason"] == "laps"
    last_t = float(_rows(tmp_path)[-1]["t"])
    assert 12.0 <= last_t < 12.0 + 0.05 + 1e-6


def test_max_seconds_stops(tmp_path):
    summary = _run(tmp_path, _frames(400), max_seconds=1.0)
    assert summary["stop_reason"] == "max_seconds"


def test_should_stop_reason_must_be_known(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, _frames(5), should_stop=lambda: "bogus")


def test_keyboard_interrupt_is_recorded(tmp_path):
    frames = _frames(5)
    grab_calls = {"n": 0}

    def grab():
        grab_calls["n"] += 1
        if grab_calls["n"] == 3:
            raise KeyboardInterrupt
        return frames[grab_calls["n"] - 1]
    clock = ManualClock()
    logger = R.RecordLogger(tmp_path, {"format": R.RECORD_FORMAT, "config": {}})
    summary = R.run_record(grab=grab, key_source=R.ScriptedKeySource(), perc=_perc(),
                           rec=R.RecordConfig(), logger=logger, clock=clock, sleep=clock.sleep,
                           max_seconds=10.0, out=lambda *_: None)
    assert summary["stop_reason"] == "keyboard_interrupt"


# -------------------------------------------------------- files and meta
def test_frames_and_events_headers_and_meta_are_exact(tmp_path):
    _run(tmp_path, _frames(5), [(0.0, "mark", "lap", "")], max_seconds=10.0)
    head = (tmp_path / "frames.csv").read_text().splitlines()[0]
    assert head == ",".join(R.RECORD_COLUMNS)
    assert (tmp_path / "events.csv").read_text().splitlines()[0] == "t,kind,name,op"
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["format"] == "kartbot-record/1"
    assert meta["columns"] == list(R.RECORD_COLUMNS)
    assert meta["event_columns"] == ["t", "kind", "name", "op"]
    assert "sends no keys" in meta["disclaimer"]
    assert meta["n_frames"] == 5


def test_config_sha256_is_canonical_and_has_no_images(tmp_path):
    cfg = {"a": 1, "b": {"c": [1, 2]}, "_comment": "x"}
    meta = R.build_meta(rec=R.RecordConfig(), perc=_perc(), cfg=cfg, keymap=KEYMAP,
                        map_name="village_elevated_rush", laps=2, note="n", debug_frames=0,
                        argv=["x"])
    clean = {"a": 1, "b": {"c": [1, 2]}}
    expect = hashlib.sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert meta["config_sha256"] == expect
    _run(tmp_path, _frames(3), max_seconds=10.0)
    assert list(tmp_path.glob("*.png")) == []
    assert not (tmp_path / "debug").exists()


def test_argv_home_directory_is_redacted():
    home = str(Path.home())
    meta = R.build_meta(rec=R.RecordConfig(), perc=_perc(), cfg={}, keymap=KEYMAP,
                        map_name="m", laps=None, note="", debug_frames=0,
                        argv=[f"{home}/cfg.json", "record"])
    assert meta["argv"][0] == "~/cfg.json"
    assert home not in json.dumps(meta["argv"])


def test_debug_frames_are_opt_in_and_downscaled(tmp_path):
    _run(tmp_path, _frames(6), max_seconds=10.0, debug_frames=3)
    pngs = sorted((tmp_path / "debug").glob("*.png"))
    assert len(pngs) == 3
    for p in pngs:
        img = imread(p)
        assert max(img.shape[0], img.shape[1]) <= 160


def test_banner_has_the_warnings():
    text = R.record_banner(KEYMAP)
    assert "sends NO keys" in text
    assert "ToS" in text and "UNTESTED" in text
    assert "F9" in text and "F12" in text


# ---------------------------------------------------------- config checks
def test_static_mode_requires_icon_hsv():
    with pytest.raises(ValueError):
        R.RecordConfig.from_dict({"minimap_mode": "static"})
    cfg = R.RecordConfig.from_dict({"minimap_mode": "static", "icon_hsv_lo": [0, 0.5, 0.5],
                                    "icon_hsv_hi": [10, 1, 1]})
    assert cfg.minimap_mode == "static"


def test_record_config_ignores_comment_keys_and_rejects_same_mark_and_stop():
    cfg = R.RecordConfig.from_dict({"_comment": "x", "hz": 10})
    assert cfg.hz == 10.0
    with pytest.raises(ValueError):
        R.RecordConfig.from_dict({"mark_key": "f12", "stop_key": "f12"})


def test_static_mode_loop_runs_with_an_icon(tmp_path):
    rec = R.RecordConfig.from_dict({"minimap_mode": "static", "icon_hsv_lo": [100, 0.5, 0.5],
                                    "icon_hsv_hi": [140, 1.0, 1.0]})
    frames = []
    for t in range(6):
        img = _rgb(render_rotating((0.0, 0.0, HALF_PI)))
        rows, cols = np.mgrid[0:img.shape[0], 0:img.shape[1]]
        disk = (cols + 0.5 - (40.0 + t)) ** 2 + (rows + 0.5 - 60.0) ** 2 <= 9.0
        img[disk] = (0, 255, 0)
        frames.append(img)
    _run(tmp_path, frames, rec=rec, max_seconds=10.0)
    rows = _rows(tmp_path)
    assert all(r["valid"] == "1" for r in rows)
    assert abs(float(rows[0]["x_px"]) - 40.0) < 0.2         # edge convention: disk centre 40.0
    assert rows[0]["psi_rad"] == ""                       # static: heading is not measured
    assert rows[0]["kf"] == "-1"


def test_rotating_rows_have_pose_and_widths(tmp_path):
    _run(tmp_path, _frames(10), max_seconds=10.0)
    rows = _rows(tmp_path)
    assert all(r["valid"] == "1" for r in rows)
    assert float(rows[-1]["x_px"]) > float(rows[0]["x_px"])
    assert rows[0]["width_px"] != "" and math.isfinite(float(rows[0]["width_px"]))
    assert rows[0]["u_px"] == ""                          # rotating: raw centroid not written
