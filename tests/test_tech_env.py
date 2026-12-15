"""TechKartEnv, TechObservation, KeyDriver and the KartEnv._physics_step refactor."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from kartbot.drivers.policy import LearnedDriver
from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.env import KartEnv, run_episode
from kartbot.tech.env import TechKartEnv
from kartbot.tech.keys import KeyAction, KeyDriver, KeyState
from kartbot.tech.observation import V2_LEN, TechObservation
from kartbot.tech.physics import DRIFT, SLIDE
from kartbot.types import Action, Observation


def _legacy_obs(**kw) -> Observation:
    base = dict(rays=np.linspace(0.0, 1.0, 9, dtype=np.float32), speed=12.0,
                heading_error=0.1, lateral_offset=-0.2,
                centerline_ahead=np.arange(10, dtype=float).reshape(5, 2),
                drift_charge=0.4, boost_active=True)
    base.update(kw)
    return Observation(**base)


# ------------------------------------------------------------------ observation

def test_v2_vector_is_38_and_legacy_is_24():
    env = TechKartEnv("oval", seed=0)
    obs, _ = env.reset()
    assert isinstance(obs, TechObservation)
    assert obs.to_vector().shape == (24,)
    v2 = obs.to_vector_v2()
    assert v2.shape == (V2_LEN,) == (38,)
    assert v2.dtype == np.float32
    assert np.all(np.isfinite(v2))


def test_legacy_to_vector_unchanged_for_plain_observation():
    obs = _legacy_obs()
    vec = obs.to_vector()
    assert vec.shape == (24,)
    np.testing.assert_allclose(vec[9], 12.0 / 30.0)
    assert vec[22] == pytest.approx(0.4)
    assert vec[23] == 1.0


def test_tech_observation_legacy_prefix_matches_base_class():
    env = TechKartEnv("oval", seed=0)
    obs, _ = env.reset()
    np.testing.assert_array_equal(obs.to_vector(), Observation.to_vector(obs))
    np.testing.assert_array_equal(obs.to_vector_v2()[:24], obs.to_vector())


def test_one_hot_mode_and_v2_tail_after_scripted_drift():
    env = TechKartEnv("oval", seed=0, countdown_s=0.0)
    env.reset()
    env._state = replace(env._state, speed=24.0)
    # Hold Shift with up and left for 0.3 s, then release Shift and keep up.
    for _ in range(6):
        obs, *_ = env.step(KeyAction.hold(KeyState(up=True, drift=True, left=True)))
    assert obs.drift_mode == DRIFT
    v2 = obs.to_vector_v2()
    np.testing.assert_array_equal(v2[24:27], [0.0, 1.0, 0.0])
    assert v2[27] == 1.0                      # drift side left
    obs, *_ = env.step(KeyAction.hold(KeyState(up=True)))
    assert obs.drift_mode == SLIDE
    assert obs.ib_window > 0.0                # optimised or full drift opens the window
    assert obs.to_vector_v2()[24:27].tolist() == [0.0, 0.0, 1.0]


# ------------------------------------------------------------ step and physics

class _RecordingKartEnv(KartEnv):
    def __init__(self, *a, **kw):
        self.calls = 0
        super().__init__(*a, **kw)

    def _physics_step(self, action, offtrack, on_pad):
        self.calls += 1
        super()._physics_step(action, offtrack, on_pad)


def test_kartenv_step_goes_through_physics_step_hook():
    env = _RecordingKartEnv("oval", seed=0)
    env.reset()
    for _ in range(5):
        env.step(Action(throttle=0.5))
    assert env.calls == 5


def test_tech_env_accepts_action_and_key_action():
    env = TechKartEnv("oval", seed=0)
    env.reset()
    obs, _, _, _, info = env.step(Action(steer=0.3, throttle=1.0))
    assert info["adapter_input"] is True
    assert isinstance(info["tech_events"], list)
    obs, _, _, _, info = env.step(KeyAction.hold(KeyState(up=True, up2=True)))
    assert info["adapter_input"] is False
    assert info["accidental_tech_events"] == 0


def test_tech_env_rejects_other_input_types():
    env = TechKartEnv("oval", seed=0)
    env.reset()
    with pytest.raises(TypeError):
        env.step({"steer": 0.0})


def test_countdown_lap_time_counts_from_go():
    env = TechKartEnv("oval", seed=0, countdown_s=1.0)
    _, info = env.reset(seed=0)
    assert info["t"] == pytest.approx(-1.0)
    driver = PurePursuitDriver()
    obs = env._observe()
    n = 0
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, info = env.step(driver.act(obs))
        n += 1
    assert info["finished"]
    elapsed_since_reset = n * env.params.dt
    # the reported lap time excludes the one-second countdown
    assert info["t"] == pytest.approx(elapsed_since_reset - 1.0, abs=1e-9)
    assert info["lap_times"][0] == pytest.approx(info["t"], abs=1e-9)


def test_countdown_zero_gives_no_countdown_and_no_start_boost():
    env = TechKartEnv("oval", seed=0, countdown_s=0.0)
    _, info = env.reset(seed=0)
    assert info["t"] == 0.0
    # Press up exactly at reset; with the countdown disabled there is no start-boost window.
    seen = []
    for _ in range(8):
        _, _, _, _, info = env.step(KeyAction.hold(KeyState(up=True)))
        seen += [e.kind for e in info["tech_events"]]
    assert "start_boost" not in seen


def test_start_boost_from_countdown_fires_inside_window():
    env = TechKartEnv("oval", seed=0, countdown_s=1.0)
    env.reset(seed=0)
    kinds = []
    # 19 control steps of countdown (race time -1.0 .. -0.10), then press up at -0.05.
    for _ in range(19):
        _, _, _, _, info = env.step(KeyAction.hold(KeyState()))
    for _ in range(2):
        _, _, _, _, info = env.step(KeyAction.hold(KeyState(up=True)))
        kinds += [e.kind for e in info["tech_events"]]
    assert "start_boost" in kinds


def test_key_driver_runs_in_run_episode():
    class Hold(KeyDriver):
        name = "hold_up"

        def act_keys(self, obs):
            return KeyAction.hold(KeyState(up=True))

    env = TechKartEnv("oval", seed=0)
    res = run_episode(env, Hold(), seed=0, record=True)
    assert res["trajectory"].shape[0] > 1
    assert not res["finished"]          # full throttle with no steering leaves the track


def test_legacy_learned_driver_runs_on_tech_env():
    driver = LearnedDriver.from_npz()
    env = TechKartEnv("oval", seed=0)
    obs, _ = env.reset()
    a = driver.act(obs)
    assert -1.0 <= a.steer <= 1.0
    obs, reward, term, trunc, info = env.step(a)
    assert np.isfinite(reward)


def test_accidental_counter_only_for_adapter_input():
    """Legacy steer 0.5 after Shift is released: sigma-delta pulses the left arrow, and each rising
    edge in SLIDE is a drag tap the driver did not intend. The same intent as KeyAction has none."""
    def run(make_action):
        env = TechKartEnv("oval", seed=0, countdown_s=0.0)
        env.reset()
        for _ in range(40):                       # reach speed, then drift
            env.step(make_action(drift=False, steer=0.0, up=True))
        for _ in range(20):
            env.step(make_action(drift=True, steer=0.5, up=True))
        taps = 0
        for _ in range(20):
            _, _, _, _, info = env.step(make_action(drift=False, steer=0.5, up=True))
            taps += sum(1 for e in info["tech_events"] if e.kind == "drag_tap")
        return env, taps

    def legacy(drift, steer, up):
        return Action(steer=steer, throttle=1.0 if up else 0.0, drift=drift)

    def keys(drift, steer, up):
        return KeyAction.hold(KeyState(up=up, drift=drift, left=steer > 0))

    env_a, taps_a = run(legacy)
    env_k, taps_k = run(keys)
    assert taps_a > 0
    assert env_a.accidental_tech_count >= taps_a
    assert taps_k == 0
    assert env_k.accidental_tech_count == 0
