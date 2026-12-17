"""CLI smoke tests for kartbot/real. UNTESTED against the real game. Nothing here opens a
keyboard, a screen or a game: `run` is refused before any key is created, `dryrun` needs mss
(not installed in the test environment), and `replay` and `calibrate` use PNG files."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.image import imsave

from kartbot.real import cli
from kartbot.real import keys as K
from kartbot.real.perception import PerceptionConfig
from kartbot.real.session import FRAME_COLUMNS
from kartbot.tracks import get_track
from test_perception import PPM, _pose, rasterise, world_to_px

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "kartbot" / "real" / "config_example.json"
PY = sys.executable


def _upward_pose(track):
    ss = np.linspace(0.0, 1.0, 400, endpoint=False)
    s = max(ss, key=lambda x: track.tangent_at(x)[1])
    return _pose(track, s, 0.0, 0.0)


@pytest.fixture
def oval_setup(tmp_path):
    track = get_track("oval")
    img, x0, y1 = rasterise(track)
    pos, heading = _upward_pose(track)
    origin = world_to_px(pos, x0, y1)
    cfg = json.loads(CONFIG.read_text())
    cfg["perception"].update({"kart_px": [float(origin[0]), float(origin[1])],
                              "px_per_m": PPM, "kart_heading_rad": float(heading),
                              "hsv_road_lo": [0.0, 0.0, 0.25], "hsv_road_hi": [360.0, 0.2, 0.8]})
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg))
    return {"img": img, "origin": origin, "heading": heading, "cfg": cfg_path, "tmp": tmp_path}


def test_help_exits_zero_in_a_subprocess():
    res = subprocess.run([PY, "-m", "kartbot.real", "--help"], cwd=REPO, capture_output=True,
                         text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    for cmd in ("check", "calibrate", "dryrun", "run", "replay"):
        assert cmd in res.stdout


def test_check_does_not_crash_without_optional_deps(capsys):
    code = cli.main(["check", "--no-listener"])
    out = capsys.readouterr().out
    assert code in (0, 1)
    assert "Traceback" not in out
    assert "sends no keys" in out


def test_replay_five_synthetic_pngs(oval_setup, tmp_path, capsys):
    frames = tmp_path / "frames"
    frames.mkdir()
    for i in range(5):
        imsave(frames / f"f_{i:06d}.png", oval_setup["img"])
    out_dir = tmp_path / "runs"
    code = cli.main(["replay", str(frames), "--config", str(oval_setup["cfg"]),
                     "--driver", "pure_pursuit", "--out-dir", str(out_dir)])
    assert code == 0
    run_dirs = list(out_dir.glob("replay_*"))
    assert len(run_dirs) == 1
    rd = run_dirs[0]
    with open(rd / "frames.csv", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == FRAME_COLUMNS
    assert len(rows) == 1 + 5
    assert all(r[FRAME_COLUMNS.index("on_road")] == "1" for r in rows[1:])
    assert len(list((rd / "overlay").glob("*.png"))) == 5
    meta = json.loads((rd / "meta.json").read_text())
    assert meta["status"] == "finished" and meta["stop_reason"] == "source_end"
    assert "UNTESTED AGAINST THE REAL GAME" in capsys.readouterr().out


def test_calibrate_no_gui_from_cli_writes_overlay_and_config(oval_setup):
    img_path = oval_setup["tmp"] / "shot.png"
    imsave(img_path, oval_setup["img"])
    ox, oy = oval_setup["origin"]
    code = cli.main(["calibrate", "--image", str(img_path), "--no-gui",
                     "--kart", f"{ox},{oy}", "--width-px", str(14 * PPM),
                     "--track-width-m", "14", "--heading-rad", str(oval_setup["heading"]),
                     "--config", str(oval_setup["cfg"]), "--out-dir", str(oval_setup["tmp"] / "cal")])
    assert code == 0
    overlays = list((oval_setup["tmp"] / "cal").glob("*_overlay.png"))
    assert len(overlays) == 1
    merged = json.loads(oval_setup["cfg"].read_text())
    assert PerceptionConfig.from_dict(merged["perception"]).px_per_m == pytest.approx(PPM)


def test_calibrate_without_no_gui_and_without_kart_refuses(oval_setup, monkeypatch, capsys):
    img_path = oval_setup["tmp"] / "shot.png"
    imsave(img_path, oval_setup["img"])
    monkeypatch.setattr(cli.C, "pick_interactive",
                        lambda img: (_ for _ in ()).throw(cli.C.GuiUnavailable("no display")))
    assert cli.main(["calibrate", "--image", str(img_path), "--width-px", "56"]) == 2


def test_run_refuses_without_the_typed_yes(oval_setup, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_need_mss", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    monkeypatch.setattr(cli, "_keys_from_config", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("no key controller may be created before the warning is accepted")))
    code = cli.main(["run", "--config", str(oval_setup["cfg"]), "--max-seconds", "1"])
    assert code == 1
    assert "no keys were sent" in capsys.readouterr().out


def test_run_refuses_without_kill_switch(oval_setup, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "pynput", None)
    monkeypatch.setattr(cli, "_need_mss", lambda: True)
    monkeypatch.setattr(cli, "_keys_from_config", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("no key controller may be created without the kill switch")))
    code = cli.main(["run", "--config", str(oval_setup["cfg"]), "--i-understand"])
    assert code == 2
    assert "kill switch" in capsys.readouterr().out


def test_dryrun_needs_mss_and_sends_nothing(oval_setup, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "mss", None)
    code = cli.main(["dryrun", "--config", str(oval_setup["cfg"]), "--seconds", "1"])
    assert code == 2
    assert "needs mss" in capsys.readouterr().out


# ------------------------------------------------------------- task 6 guard
def test_guard_blocks_live_backends_in_process():
    for name in ("pydirectinput", "pynput"):
        with pytest.raises(K.LiveBackendBlocked):
            K._make_backend(name)
    assert isinstance(K._make_backend("dry_run"), K._DryRun)


def test_guard_blocks_live_backends_in_a_subprocess():
    code = ("from kartbot.real.keys import KeyController\n"
            "KeyController(backend='pynput')\n")
    res = subprocess.run([PY, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert res.returncode != 0
    assert "LiveBackendBlocked" in res.stderr


class _FixedSource:
    """Stands in for mss: returns the same synthetic frame every time."""

    def __init__(self, frame):
        self.frame = frame

    def __call__(self):
        return self.frame


def test_dryrun_builds_only_dry_key_controllers(oval_setup, monkeypatch, tmp_path):
    """Even when the config asks for a live backend, dryrun must build a dry_run controller."""
    cfg = json.loads(oval_setup["cfg"].read_text())
    cfg["keys"]["backend"] = "pydirectinput"
    live_cfg = tmp_path / "live_cfg.json"
    live_cfg.write_text(json.dumps(cfg))
    seen = []
    real = cli._keys_from_config

    def spy(cfg_, roles, *, dry=False):
        k = real(cfg_, roles, dry=dry)
        seen.append(k.backend)
        return k

    monkeypatch.setattr(cli, "_need_mss", lambda: True)
    monkeypatch.setattr(cli, "MssSource", lambda monitor: _FixedSource(oval_setup["img"]))
    monkeypatch.setattr(cli, "_keys_from_config", spy)
    code = cli.main(["dryrun", "--config", str(live_cfg), "--seconds", "0.3",
                     "--save-every", "0", "--out-dir", str(tmp_path / "runs")])
    assert code == 0
    assert seen == ["dry_run"]


# ------------------------------------------------------------ record mode
def test_record_help_lists_the_command():
    res = subprocess.run([PY, "-m", "kartbot.real", "record", "--help"], cwd=REPO,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "--laps" in res.stdout and "--debug-frames" in res.stdout


def test_record_refuses_without_mss_and_builds_no_key_controller(oval_setup, monkeypatch, capsys):
    def boom(*a, **k):
        raise AssertionError("record must not build a key controller")
    monkeypatch.setattr(K.KeyController, "__init__", boom)
    monkeypatch.setattr(K, "_make_backend", boom)
    out_dir = oval_setup["tmp"] / "runs"
    code = cli.main(["record", "--config", str(oval_setup["cfg"]), "--out-dir", str(out_dir)])
    out = capsys.readouterr().out
    assert code == 2
    assert "Nothing was started" in out
    assert not out_dir.exists()


def test_record_refuses_without_pynput(oval_setup, monkeypatch, capsys):
    from kartbot.real import checks
    monkeypatch.setattr(cli, "_need_mss", lambda: True)
    monkeypatch.setattr(checks, "_has", lambda mod: mod != "pynput")
    out_dir = oval_setup["tmp"] / "runs"
    code = cli.main(["record", "--config", str(oval_setup["cfg"]), "--out-dir", str(out_dir)])
    assert code == 2
    assert "pynput" in capsys.readouterr().out
    assert not out_dir.exists()


def test_record_refuses_static_mode_without_icon_hsv(oval_setup, monkeypatch, capsys):
    from kartbot.real import checks
    monkeypatch.setattr(cli, "_need_mss", lambda: True)
    monkeypatch.setattr(checks, "_has", lambda mod: True)
    cfg = json.loads(oval_setup["cfg"].read_text())
    cfg["record"] = {"minimap_mode": "static"}
    oval_setup["cfg"].write_text(json.dumps(cfg))
    out_dir = oval_setup["tmp"] / "runs"
    code = cli.main(["record", "--config", str(oval_setup["cfg"]), "--out-dir", str(out_dir)])
    assert code == 2
    assert "icon_hsv" in capsys.readouterr().out
    assert not out_dir.exists()


def test_record_rejects_bad_laps_and_long_note(oval_setup, monkeypatch, capsys):
    from kartbot.real import checks
    monkeypatch.setattr(cli, "_need_mss", lambda: True)
    monkeypatch.setattr(checks, "_has", lambda mod: True)
    code = cli.main(["record", "--config", str(oval_setup["cfg"]), "--laps", "0"])
    assert code == 2
    code = cli.main(["record", "--config", str(oval_setup["cfg"]), "--note", "x" * 201])
    assert code == 2


def test_calibrate_static_writes_icon_hsv_and_mode(oval_setup, monkeypatch):
    png = oval_setup["tmp"] / "shot.png"
    imsave(png, oval_setup["img"])
    ox, oy = float(oval_setup["origin"][0]), float(oval_setup["origin"][1])
    code = cli.main(["calibrate", "--image", str(png), "--kart", f"{ox},{oy}", "--width-px", "10",
                     "--no-gui", "--minimap-mode", "static", "--icon", f"{ox},{oy}",
                     "--config", str(oval_setup["cfg"]), "--out-dir", str(oval_setup["tmp"])])
    assert code == 0
    rec = json.loads(oval_setup["cfg"].read_text())["record"]
    assert rec["minimap_mode"] == "static"
    assert len(rec["icon_hsv_lo"]) == 3 and len(rec["icon_hsv_hi"]) == 3


def test_calibrate_static_without_icon_refuses(oval_setup, capsys):
    png = oval_setup["tmp"] / "shot.png"
    imsave(png, oval_setup["img"])
    code = cli.main(["calibrate", "--image", str(png), "--kart", "10,10", "--width-px", "10",
                     "--no-gui", "--minimap-mode", "static", "--out-dir", str(oval_setup["tmp"])])
    assert code == 2
    assert "--icon" in capsys.readouterr().out


def test_config_example_has_a_valid_record_section():
    cfg = json.loads(CONFIG.read_text())
    from kartbot.real.record import RecordConfig
    rec = RecordConfig.from_dict(cfg["record"])
    assert rec.minimap_mode == "rotating" and rec.mark_key == "f9" and rec.stop_key == "f12"


def test_record_help_lists_record_without_importing_input_libraries():
    res = subprocess.run([PY, "-m", "kartbot.real", "--help"], cwd=REPO, capture_output=True,
                         text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "record" in res.stdout and "fit" in res.stdout


def test_fit_subcommand_on_direct_log_writes_reports(tmp_path):
    from kartbot.calib import synth
    log = tmp_path / "direct"
    synth.handbuilt_direct(log, ppm=3.0)
    out = tmp_path / "fitruns"
    code = cli.main(["fit", str(log), "--anchor", "sim-vmax", "--out-dir", str(out)])
    assert code == 0
    run_dirs = list(out.glob("fit_*"))
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "calib_report.json").exists()
    assert (run_dirs[0] / "calib_report.md").exists()


def test_fit_is_forwarded_without_importing_mss_or_pynput():
    code = ("import sys; import kartbot.real.cli as c; "
            "sys.argv=['x']; "
            "print('mss' in sys.modules, 'pynput' in sys.modules)")
    res = subprocess.run([PY, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert res.stdout.split()[-2:] == ["False", "False"]
