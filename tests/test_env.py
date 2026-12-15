import math
import time

import numpy as np

from kartbot.env import N_CHECKPOINTS, KartEnv, run_episode
from kartbot.physics import KartState
from kartbot.types import Action, Driver


class _Centre(Driver):
    """Simple test-only driver: steer toward the centreline 10 m ahead."""

    name = "centre_test"

    def act(self, obs):
        ax, ay = obs.centerline_ahead[1]
        alpha = math.atan2(ay, ax)
        steer = max(-1.0, min(1.0, 3.0 * alpha))
        throttle = max(-1.0, min(1.0, 0.3 * (15.0 - obs.speed)))
        return Action(steer=steer, throttle=throttle)


def _action_sequence(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(Action(steer=float(rng.uniform(-1, 1)), throttle=float(rng.uniform(-0.5, 1)),
                          drift=bool(rng.uniform() < 0.2), boost=bool(rng.uniform() < 0.05)))
    return out


def test_reset_returns_valid_observation():
    env = KartEnv("oval", seed=1)
    obs, info = env.reset()
    assert obs.rays.shape == (9,)
    assert obs.centerline_ahead.shape == (5, 2)
    assert obs.speed == 0.0
    assert abs(obs.lateral_offset) <= 0.5 / 7.0 + 1e-9
    assert info["lap"] == 0 and info["finished"] is False
    assert info["checkpoint"] == 1


def test_same_seed_and_actions_identical_trajectories():
    actions = _action_sequence(200, seed=42)
    runs = []
    for _ in range(2):
        env = KartEnv("kidney", seed=7)
        env.reset(seed=7)
        traj = []
        for a in actions:
            _, _, term, trunc, info = env.step(a)
            traj.append(info["pos"])
            if term or trunc:
                break
        runs.append(np.array(traj))
    np.testing.assert_array_equal(runs[0], runs[1])


def test_reset_noise_depends_on_seed():
    env = KartEnv("oval")
    obs_a, _ = env.reset(seed=1)
    obs_b, _ = env.reset(seed=2)
    assert obs_a.lateral_offset != obs_b.lateral_offset


def test_steering_into_wall_terminates_offtrack():
    env = KartEnv("oval", seed=0)
    env.reset()
    saw_offtrack = False
    terminated = False
    for _ in range(3000):
        _, _, terminated, truncated, info = env.step(Action(steer=1.0, throttle=1.0))
        saw_offtrack = saw_offtrack or info["off_track"]
        if terminated or truncated:
            break
    assert saw_offtrack
    assert terminated


def test_checkpoints_cannot_be_skipped():
    env = KartEnv("oval", seed=0)
    env.reset()
    # Teleport to the middle of checkpoint segment 6, skipping 1..5.
    env._place(6.5 * env._cp_len, speed=15.0)
    driver = _Centre()
    obs = env._observe()
    passed_start = False
    info = {}
    for _ in range(int(env.track.length / 10.0 / env.params.dt)):
        obs, _, term, trunc, info = env.step(driver.act(obs))
        if info["s"] < 0.1 * env.track.length:
            passed_start = True  # crossed the start line without checkpoints 1..5
        if passed_start and info["s"] >= 0.1 * env.track.length:
            break  # stop before segment 1, where a checkpoint would count
        if term or trunc:
            break
    assert passed_start
    assert info["checkpoint"] == 1
    assert info["lap"] == 0
    assert info["lap_times"] == []


def test_lap_completes_with_checkpoints_in_order():
    env = KartEnv("oval", seed=0)
    result = run_episode(env, _Centre(), seed=0)
    assert result["finished"] is True
    assert result["lap_time"] is not None
    assert result["lap_time"] < env.max_time
    assert result["progress_frac"] > 0.99
    assert N_CHECKPOINTS == 8


def test_run_episode_record_shape_and_return_type():
    env = KartEnv("hairpin", seed=0)
    res = run_episode(env, _Centre(), seed=0, record=True)
    assert res["trajectory"].ndim == 2 and res["trajectory"].shape[1] == 2
    assert res["trajectory"].shape[0] > 10
    assert isinstance(res["return"], float)
    res2 = run_episode(env, _Centre(), seed=0, record=False)
    assert res2["trajectory"].shape == (0, 2)


def test_step_time_microbenchmark():
    env = KartEnv("snake", seed=0, terminate_offtrack=False)
    env.reset()
    env._state = KartState(x=env._state.x, y=env._state.y, heading=env._state.heading,
                           speed=20.0, motion_heading=env._state.motion_heading)
    action = Action(steer=0.1, throttle=0.5)
    n = 3000
    t0 = time.perf_counter()
    for i in range(n):
        _, _, term, trunc, _ = env.step(action)
        if term or trunc:
            env.reset()
    us = (time.perf_counter() - t0) / n * 1e6
    print(f"\nKartEnv.step: {us:.1f} us/step (target < 150, assert < 1000)")
    assert us < 1000.0
