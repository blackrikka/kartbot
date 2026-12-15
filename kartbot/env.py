"""Kart environment: reset/step, observation building, reward, lap timing."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from kartbot.physics import DEFAULT_PARAMS, KartParams, KartState, step_kart, wrap_angle
from kartbot.track import Track
from kartbot.tech.keys import KeyDriver
from kartbot.tracks import get_track
from kartbot.types import N_RAYS, RAY_MAX, Action, Driver, Observation

N_CHECKPOINTS = 8
AHEAD_DISTS = (5.0, 10.0, 15.0, 25.0, 35.0)
RAY_ANGLES_REL = np.linspace(-np.pi / 2, np.pi / 2, N_RAYS)
OFFTRACK_TERM_TIME = 1.0      # s cumulative off-track before termination
OFFTRACK_TERM_BEYOND = 3.0    # m beyond the edge before termination
STALL_TIME = 3.0              # s without progress before truncation
PROGRESS_EPS = 0.5            # m of new progress that counts as progress


class KartEnv:
    def __init__(self, track: Track | str, params: KartParams = DEFAULT_PARAMS, laps: int = 1,
                 max_time: float | None = None, seed: int = 0, terminate_offtrack: bool = True):
        self.track = get_track(track) if isinstance(track, str) else track
        self.params = params
        self.laps = int(laps)
        if self.laps < 1:
            raise ValueError("laps must be >= 1")
        length = self.track.length
        self.max_time = float(max_time) if max_time is not None else 2.5 * self.laps * length / 15.0
        self.seed = seed
        self.terminate_offtrack = terminate_offtrack
        self._cp_len = length / N_CHECKPOINTS
        self.reset(seed)

    # ------------------------------------------------------------------ public
    def reset(self, seed: int | None = None) -> tuple[Observation, dict]:
        rng = np.random.default_rng(self.seed if seed is None else seed)
        lat0 = float(rng.uniform(-0.5, 0.5))
        dh0 = float(rng.uniform(-0.05, 0.05))
        self._place(0.0, speed=0.0, offset=lat0, dheading=dh0)
        self._t = 0.0
        self._progress = 0.0
        self._best_progress = 0.0
        self._last_improve_t = 0.0
        self._next_cp = 1
        self._lap_times: list[float] = []
        self._lap_start_t = 0.0
        self._offtrack_time = 0.0
        self._finished = False
        return self._observe(), self._info(off_track=abs(self._lat) > self.track.width / 2)

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict]:
        action = self._normalise_action(action)
        tr = self.track
        p = self.params
        dt = p.dt
        half_w = tr.width / 2.0
        length = tr.length

        offtrack_pre = abs(self._lat) > half_w
        on_pad = self._on_boost_pad(self._s)
        self._physics_step(action, offtrack_pre, on_pad)
        self._t += dt

        prev_s = self._s
        idx, s, lat = tr.project(self._state.pos, hint_idx=self._idx)
        self._idx, self._s, self._lat = idx, s, lat
        ds = ((s - prev_s + 0.5 * length) % length) - 0.5 * length
        self._progress += ds

        reward = 0.1 * ds - 0.02 * dt
        off = abs(lat) > half_w
        if off:
            self._offtrack_time += dt
            reward -= 0.5 * dt

        # ordered checkpoints: 1..7 then segment 0 completes the lap
        seg = min(N_CHECKPOINTS - 1, int(s / self._cp_len))
        if self._next_cp < N_CHECKPOINTS and seg == self._next_cp:
            self._next_cp += 1
        elif self._next_cp == N_CHECKPOINTS and seg == 0:
            lap_time = self._t - self._lap_start_t
            self._lap_start_t = self._t
            self._lap_times.append(lap_time)
            self._next_cp = 1
            reward += 20.0 + 0.5 * (self.max_time - lap_time)
            if len(self._lap_times) >= self.laps:
                self._finished = True

        if self._progress > self._best_progress + PROGRESS_EPS:
            self._best_progress = self._progress
            self._last_improve_t = self._t

        terminated = False
        truncated = False
        if self.terminate_offtrack and off and (
                self._offtrack_time > OFFTRACK_TERM_TIME
                or abs(lat) > half_w + OFFTRACK_TERM_BEYOND):
            terminated = True
            reward -= 5.0
        if self._finished:
            terminated = True
        if not terminated and (self._t - self._last_improve_t >= STALL_TIME
                               or self._t >= self.max_time):
            truncated = True

        obs = self._observe()
        info = self._info(off_track=off)
        return obs, float(reward), terminated, truncated, info

    # ----------------------------------------------------------------- helpers
    def _normalise_action(self, action: Action):
        """Input preparation for step(). Subclasses may accept other input types."""
        return action.clipped()

    def _physics_step(self, action, offtrack: bool, on_pad: bool) -> None:
        """Advance the kart state by one control step (legacy: step_kart)."""
        self._state = step_kart(self._state, action, self.params, offtrack, on_pad)

    def _place(self, s: float, speed: float, offset: float = 0.0, dheading: float = 0.0) -> None:
        tr = self.track
        t_vec = tr.tangent_at(s)
        normal = np.array([-t_vec[1], t_vec[0]])
        p = tr.point_at(s) + offset * normal
        heading = wrap_angle(math.atan2(t_vec[1], t_vec[0]) + dheading)
        self._state = KartState(x=float(p[0]), y=float(p[1]), heading=heading,
                                speed=float(speed), motion_heading=heading)
        if tr.crossings:
            # on an overpass a global nearest-point search could pick the other pass
            hint = int(round(s / tr.ds)) % tr.n_points
            self._idx, self._s, self._lat = tr.project(p, hint_idx=hint)
        else:
            self._idx, self._s, self._lat = tr.project(p)

    def _on_boost_pad(self, s: float) -> bool:
        return any(a <= s <= b for a, b in self.track.boost_pads)

    def _observe(self) -> Observation:
        st = self._state
        tr = self.track
        pos = st.pos
        h = st.heading
        dists = tr.raycast(pos, h + RAY_ANGLES_REL,
                           idx=self._idx if tr.crossings else None)
        rays = np.clip(dists / RAY_MAX, 0.0, 1.0).astype(np.float32)
        t_vec = tr.tangents[self._idx]
        heading_error = wrap_angle(h - math.atan2(t_vec[1], t_vec[0]))
        c, sn = math.cos(h), math.sin(h)
        ahead = np.empty((len(AHEAD_DISTS), 2))
        for i, d in enumerate(AHEAD_DISTS):
            q = tr.point_at(self._s + d)
            dx = q[0] - pos[0]
            dy = q[1] - pos[1]
            ahead[i, 0] = c * dx + sn * dy
            ahead[i, 1] = -sn * dx + c * dy
        return Observation(
            rays=rays,
            speed=float(st.speed),
            heading_error=float(heading_error),
            lateral_offset=float(self._lat / (tr.width / 2.0)),
            centerline_ahead=ahead,
            drift_charge=float(st.drift_charge),
            boost_active=st.boost_timer > 0.0,
        )

    def _info(self, off_track: bool) -> dict:
        return {
            "t": self._t,
            "s": self._s,
            "lap": len(self._lap_times),
            "lap_times": list(self._lap_times),
            "checkpoint": self._next_cp,
            "off_track": bool(off_track),
            "pos": (float(self._state.x), float(self._state.y)),
            "finished": self._finished,
            "progress_m": self._progress,
        }


def run_episode(env: KartEnv, driver: Driver, seed: int = 0, record: bool = False) -> dict:
    """Run one episode. trajectory is (T, 2) when record=True, else (0, 2)."""
    obs, info = env.reset(seed=seed)
    driver.reset()
    traj = [info["pos"]] if record else []
    total = 0.0
    terminated = truncated = False
    key_driver = isinstance(driver, KeyDriver)
    while not (terminated or truncated):
        action = driver.act_keys(obs) if key_driver else driver.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if record:
            traj.append(info["pos"])
    finished = bool(info["finished"])
    total_len = env.laps * env.track.length
    return {
        "finished": finished,
        "lap_time": float(info["t"]) if finished else None,
        "progress_frac": float(min(1.0, max(0.0, info["progress_m"] / total_len))),
        "trajectory": np.asarray(traj, dtype=float).reshape(-1, 2),
        "return": float(total),
    }
