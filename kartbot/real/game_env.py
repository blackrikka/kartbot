"""UNTESTED against the real game: screen-capture environment for the real-game adapter.

What this does: grabs a minimap region of the screen with mss, extracts an Observation with
kartbot.real.perception, runs a driver (pure pursuit or the learned ES policy) and sends
keyboard input through kartbot.real.keys. Nothing else.

FORBIDDEN, and not implemented here or anywhere in this package: reading game memory,
touching or attaching to the game process, injecting input into the game, randomising or
humanising input timing, or any feature meant to evade anti-cheat or detection. Automating
KartRider online likely violates the publisher's terms of service. Use only offline or
time-trial play, at your own risk. See README.md "Real game warning".

Safety: an F12 kill switch (pynput listener) stops the loop and releases all keys. Without a
working kill switch the live (non-dry-run) mode refuses to start. Keys are also released in
a finally block and at interpreter exit.

Usage:
    python -m kartbot.real.game_env --config kartbot/real/config_example.json --driver pure_pursuit
    python -m kartbot.real.game_env --config my_config.json --driver learned --dry-run
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from kartbot.real.keys import KeyController
from kartbot.real.perception import (
    PerceptionConfig,
    estimate_shift,
    frame_signals,
    mask_without_marker,
    obs_from_frame,
    road_mask_from_rgb,
)
from kartbot.types import Action, Driver, Observation

WARNING = (
    "WARNING: real-game adapter, UNTESTED against the real game.\n"
    "Automating KartRider online likely violates the publisher's ToS and can get accounts banned.\n"
    "Use offline / time-trial only, at your own risk. Screen capture and keyboard only.\n"
    "Press F12 at any time to stop and release all keys."
)


def load_config(path_or_dict) -> dict:
    if isinstance(path_or_dict, dict):
        cfg = path_or_dict
    else:
        cfg = json.loads(Path(path_or_dict).read_text())
    # drop documentation keys ("_comment", "_warning", ...)
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


class RealGameEnv:
    """Same reset/step shape as kartbot.env.KartEnv, but reward is always 0 and there is
    no lap information (the screen does not give it reliably)."""

    def __init__(self, config, *, dry_run: bool = False, capture=None,
                 clock=time.monotonic, sleep=time.sleep, out=print):
        self.cfg = load_config(config)
        self.perc = PerceptionConfig.from_dict(self.cfg["perception"])
        loop = self.cfg.get("loop", {})
        self.hz = float(loop.get("hz", 20.0))
        self.period = 1.0 / self.hz
        self.countdown_s = int(loop.get("countdown_s", 3))
        self.kill_key = str(loop.get("kill_key", "f12"))
        keys = self.cfg.get("keys", {})
        backend = "dry_run" if dry_run else keys.get("backend", "dry_run")
        self.dry_run = dry_run
        self.keys = KeyController(backend=backend, keymap=keys.get("keymap", {}),
                                  pwm_window=int(keys.get("pwm_window", 3)),
                                  deadband=float(keys.get("deadband", 0.2)),
                                  echo=out if dry_run else None)
        self._capture = capture if capture is not None else self._mss_capture
        self._clock = clock
        self._sleep = sleep
        self._out = out
        self._killed = threading.Event()
        self._listener = None
        self._sct = None
        self._prev_mask: np.ndarray | None = None
        self._last_t: float | None = None
        self._last_obs: Observation | None = None

    # ----------------------------------------------------------- capture
    def _mss_capture(self) -> np.ndarray:
        """RGB frame of cfg['capture']['monitor'] using mss (lazy import)."""
        if self._sct is None:
            import mss  # lazy: optional [real] extra
            self._sct = mss.mss()
        raw = np.asarray(self._sct.grab(self.cfg["capture"]["monitor"]))  # BGRA
        return np.ascontiguousarray(raw[:, :, 2::-1])

    def _grab(self) -> np.ndarray:
        return np.asarray(self._capture())

    # ------------------------------------------------------- kill switch
    def start_kill_switch(self) -> bool:
        """Start a pynput listener for the kill key. Returns False when pynput is missing."""
        try:
            from pynput import keyboard  # lazy: optional [real] extra
        except ImportError:
            return False
        target = getattr(keyboard.Key, self.kill_key, None)
        if target is None:
            raise ValueError(f"unknown kill key {self.kill_key!r}")

        def on_press(key):
            if key == target:
                self._killed.set()

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()
        return True

    @property
    def killed(self) -> bool:
        return self._killed.is_set()

    def request_stop(self) -> None:
        """Same effect as the kill key. Used by tests and by the CLI on Ctrl+C."""
        self._killed.set()

    def countdown(self) -> None:
        for i in range(self.countdown_s, 0, -1):
            self._out(f"starting in {i} ...")
            self._sleep(1.0)

    # ------------------------------------------------------------ env API
    def reset(self, seed: int | None = None) -> tuple[Observation, dict]:
        frame = self._grab()
        mask = road_mask_from_rgb(frame, self.perc.hsv_road_lo, self.perc.hsv_road_hi)
        self._prev_mask = mask_without_marker(mask, self.perc)
        self._last_t = self._clock()
        self._last_obs = obs_from_frame(frame, self.perc, speed=0.0, mask=mask)
        return self._last_obs, {"killed": self.killed}

    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict]:
        if self.killed:
            self.keys.release_all()
            return self._last_obs, 0.0, True, False, {"killed": True, "speed_approx": 0.0,
                                                      "on_road": False, "road_frac": 0.0,
                                                      "perc_ms": 0.0}
        self.keys.apply(action)
        # hold the frame rate; the sleep is the only timing control
        if self._last_t is not None:
            self._sleep(max(0.0, self._last_t + self.period - self._clock()))
        now = self._clock()
        dt = max(1e-3, now - (self._last_t if self._last_t is not None else now))
        self._last_t = now
        frame = self._grab()
        p0 = time.perf_counter()
        mask = road_mask_from_rgb(frame, self.perc.hsv_road_lo, self.perc.hsv_road_hi)
        on_road, road_frac = frame_signals(mask, self.perc)
        m_no_marker = mask_without_marker(mask, self.perc)
        dr, dc = estimate_shift(self._prev_mask, m_no_marker)
        self._prev_mask = m_no_marker
        # approximate: map translation in px / (px per m) / dt. Quantised to 1 px per frame.
        speed = float(np.hypot(dr, dc)) / self.perc.px_per_m / dt
        self._last_obs = obs_from_frame(frame, self.perc, speed=speed, mask=mask)
        perc_ms = (time.perf_counter() - p0) * 1e3
        return self._last_obs, 0.0, self.killed, False, {
            "killed": self.killed, "speed_approx": speed, "on_road": on_road,
            "road_frac": road_frac, "perc_ms": perc_ms}

    def lap_info(self):
        raise NotImplementedError("the real-game adapter does not observe lap information")

    # ----------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.keys.close()
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def __enter__(self) -> "RealGameEnv":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _make_driver(name: str) -> Driver:
    if name == "pure_pursuit":
        from kartbot.drivers.pure_pursuit import PurePursuitDriver
        return PurePursuitDriver()
    if name == "learned":
        from kartbot.drivers.policy import LearnedDriver
        return LearnedDriver.from_npz()
    raise ValueError(f"unknown driver {name!r}")


def run(config, driver: Driver, *, dry_run: bool = False, max_seconds: float = 120.0,
        env: RealGameEnv | None = None, out=print) -> dict:
    """Main loop. Stops on the kill key, on max_seconds, or on Ctrl+C. Returns a summary."""
    env = env or RealGameEnv(config, dry_run=dry_run, out=out)
    n_steps = 0
    stopped_by = "time"
    try:
        if not env.start_kill_switch() and not dry_run:
            raise RuntimeError("pynput is not installed: the F12 kill switch cannot run, "
                               "refusing to send keys. Install the [real] extra or use --dry-run.")
        out(WARNING)
        obs, _ = env.reset()
        env.countdown()
        clock = env._clock
        t_end = clock() + max_seconds
        while not env.killed and clock() < t_end:
            obs, _, _, _, _ = env.step(driver.act(obs))
            n_steps += 1
        if env.killed:
            stopped_by = "kill_key"
    except KeyboardInterrupt:
        stopped_by = "keyboard_interrupt"
    finally:
        env.close()
    out(f"stopped ({stopped_by}) after {n_steps} steps; all keys released")
    return {"steps": n_steps, "stopped_by": stopped_by}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="UNTESTED real-game adapter. Read the warning first.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--driver", choices=["pure_pursuit", "learned"], default="pure_pursuit")
    ap.add_argument("--dry-run", action="store_true",
                    help="capture the screen and print decisions, but send no keys")
    ap.add_argument("--max-seconds", type=float, default=120.0)
    args = ap.parse_args(argv)
    driver = _make_driver(args.driver)
    run(args.config, driver, dry_run=args.dry_run, max_seconds=args.max_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
