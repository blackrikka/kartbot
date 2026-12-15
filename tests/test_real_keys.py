"""Tests for the real-game adapter. UNTESTED against the real game: these only cover the
keyboard controller, the env loop with a fake capture and clock, and import safety.
Nothing here touches a real keyboard, screen or game."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kartbot.real import game_env as GE
from kartbot.real.keys import KeyController
from kartbot.types import Action

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "kartbot" / "real" / "config_example.json"


@pytest.fixture(autouse=True)
def _no_optional_deps(monkeypatch):
    """Block the optional real-game modules so no test can start a listener or touch input."""
    for name in ("mss", "pynput", "pydirectinput"):
        monkeypatch.setitem(sys.modules, name, None)


def _held_after(kc, action):
    kc.apply(action)
    return set(kc.held)


def test_imports_work_without_optional_deps():
    code = (
        "import sys\n"
        "for m in ('mss', 'pynput', 'pydirectinput'):\n"
        "    sys.modules[m] = None  # make any import of these raise ImportError\n"
        "import kartbot.real.keys, kartbot.real.game_env, kartbot.real.perception\n"
        "print('ok')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"


def test_dry_run_scripted_sequence_records_events():
    kc = KeyController(backend="dry_run")
    script = [
        Action(throttle=1.0),                    # up held
        Action(throttle=1.0, steer=1.0),         # left PWM on; up held
        Action(throttle=1.0, steer=1.0),
        Action(throttle=1.0, steer=1.0),
        Action(throttle=1.0, steer=-1.0),        # sign flip: left released, right on
        Action(throttle=0.0, drift=True, boost=True),
        Action(),                                 # everything released
    ]
    held = [_held_after(kc, a) for a in script]
    assert held[0] == {"up"}
    assert held[1] == {"up", "left"}
    assert held[3] == {"up", "left"}
    assert held[4] == {"up", "right"}
    assert held[5] == {"shift", "ctrl"}
    assert held[6] == set()
    ops = [(e.frame, e.op, e.key) for e in kc.events]
    assert ops[0] == (0, "down", "up")
    assert (1, "down", "left") in ops
    assert (4, "up", "left") in ops and (4, "down", "right") in ops
    assert (6, "up", "shift") in ops and (6, "up", "ctrl") in ops
    kc.close()


def test_steer_pwm_pattern_matches_round_of_window():
    kc = KeyController(backend="dry_run", pwm_window=3)
    pattern = []
    for _ in range(6):
        pattern.append("left" in _held_after(kc, Action(steer=0.5)))
    # round(0.5 * 3) = 2 frames on out of every 3
    assert pattern == [True, True, False, True, True, False]
    kc.close()


def test_full_and_zero_steer():
    kc = KeyController(backend="dry_run")
    assert _held_after(kc, Action(steer=1.0)) == {"left"}
    assert _held_after(kc, Action(steer=1.0)) == {"left"}
    assert _held_after(kc, Action(steer=1.0)) == {"left"}
    assert _held_after(kc, Action(steer=0.0)) == set()
    kc.close()


def test_throttle_deadband():
    kc = KeyController(backend="dry_run", deadband=0.2)
    assert _held_after(kc, Action(throttle=0.19)) == set()
    assert _held_after(kc, Action(throttle=-0.5)) == {"down"}
    kc.close()


def test_release_all_on_context_exit_and_idempotent():
    with KeyController(backend="dry_run") as kc:
        kc.apply(Action(throttle=1.0, steer=1.0, drift=True))
        assert kc.held
    assert kc.held == frozenset()
    kc.release_all()   # second call must be harmless
    ups = [e for e in kc.events if e.op == "up"]
    assert {e.key for e in ups} >= {"up", "left", "shift"}


def test_unknown_backend_and_missing_pynput_raise(monkeypatch):
    with pytest.raises(ValueError):
        KeyController(backend="bogus")
    monkeypatch.setitem(sys.modules, "pynput", None)
    with pytest.raises(ImportError):
        KeyController(backend="pynput")


class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(0.0, s)


def _flat_frame(_=None):
    return np.full((120, 120, 3), 120, dtype=np.uint8)   # all road


def _env(tmp_path, clock, capture=_flat_frame):
    cfg = json.loads(CONFIG.read_text())
    cfg["perception"]["kart_px"] = [60.0, 60.0]
    out: list[str] = []
    env = GE.RealGameEnv(cfg, dry_run=True, capture=capture, clock=clock, sleep=clock.sleep,
                         out=out.append)
    return env, out


def test_env_loop_runs_with_fake_capture_and_clock(tmp_path):
    clock = _FakeClock()
    env, out = _env(tmp_path, clock)
    from kartbot.drivers.pure_pursuit import PurePursuitDriver
    summary = GE.run(None, PurePursuitDriver(), dry_run=True, max_seconds=1.0,
                     env=env, out=out.append)
    assert summary["stopped_by"] == "time"
    assert summary["steps"] >= 10
    assert env.keys.held == frozenset()
    assert any("WARNING" in line for line in out)


def test_kill_switch_stops_loop_and_releases_keys(tmp_path):
    clock = _FakeClock()
    env, out = _env(tmp_path, clock)
    from kartbot.drivers.pure_pursuit import PurePursuitDriver
    env.request_stop()
    summary = GE.run(None, PurePursuitDriver(), dry_run=True, max_seconds=10.0,
                     env=env, out=out.append)
    assert summary == {"steps": 0, "stopped_by": "kill_key"}
    assert env.keys.held == frozenset()


def test_live_mode_refuses_without_kill_switch(tmp_path):
    clock = _FakeClock()
    cfg = json.loads(CONFIG.read_text())
    cfg["keys"]["backend"] = "dry_run"    # no real keys sent, but live mode still needs the switch
    from kartbot.drivers.pure_pursuit import PurePursuitDriver
    env = GE.RealGameEnv(cfg, dry_run=False, capture=_flat_frame, clock=clock,
                         sleep=clock.sleep, out=lambda *_: None)
    with pytest.raises(RuntimeError, match="kill switch"):
        GE.run(None, PurePursuitDriver(), dry_run=False, max_seconds=1.0, env=env,
               out=lambda *_: None)


def test_lap_info_is_not_implemented(tmp_path):
    env, _ = _env(tmp_path, _FakeClock())
    with pytest.raises(NotImplementedError):
        env.lap_info()
    env.close()


def test_config_example_loads_and_has_required_sections():
    cfg = GE.load_config(CONFIG)
    for section in ("capture", "perception", "keys", "loop"):
        assert section in cfg
    assert "_warning" not in cfg
    assert cfg["keys"]["backend"] == "dry_run"


# ------------------------------------------------------------- key roles (task 2)
from kartbot.real import keys as K  # noqa: E402


def test_steer_only_never_presses_or_releases_up():
    kc = KeyController(backend="dry_run", roles=K.STEER_ONLY_ROLES)
    for a in [Action(throttle=1.0, steer=1.0), Action(throttle=1.0, steer=-1.0),
              Action(throttle=1.0, drift=True, boost=True)]:
        kc.apply(a)
        assert "up" not in kc.held and "shift" not in kc.held and "ctrl" not in kc.held
    kc.release_all()
    assert all(e.key not in ("up", "down", "shift", "ctrl") for e in kc.events)
    assert not any(e.key == "up" for e in kc.events)
    kc.close()


def test_roles_default_to_all_and_unknown_role_raises():
    assert set(KeyController(backend="dry_run").roles) == set(K.ROLES)
    with pytest.raises(ValueError, match="unknown roles"):
        KeyController(backend="dry_run", roles=("left", "jump"))


def test_release_all_only_touches_role_keys():
    kc = KeyController(backend="dry_run", roles=("drift",))
    kc.apply(Action(throttle=1.0, steer=1.0, drift=True))
    kc.release_all()
    released = {e.key for e in kc.events if e.op == "up"}
    assert released == {"shift"}


class _FakePyDirectInput:
    """Stand-in module that records settings. It is not a keyboard and sends nothing."""
    PAUSE = 0.1
    FAILSAFE = True

    def keyDown(self, key):  # pragma: no cover - not reached by these tests
        raise AssertionError("fake module must not receive key events in tests")

    keyUp = keyDown


def test_pydirectinput_pause_and_failsafe_are_set(monkeypatch):
    fake = _FakePyDirectInput()
    monkeypatch.setitem(sys.modules, "pydirectinput", fake)
    K._PyDirectInput()
    assert fake.PAUSE == 0
    assert fake.FAILSAFE is False


def test_live_backends_are_blocked_when_env_guard_is_set(monkeypatch):
    monkeypatch.setenv(K.BLOCK_LIVE_ENV, "1")
    assert isinstance(K._make_backend("dry_run"), K._DryRun)
    for name in ("pydirectinput", "pynput"):
        with pytest.raises(K.LiveBackendBlocked):
            K._make_backend(name)
    with pytest.raises(ValueError):
        K._make_backend("bogus")
