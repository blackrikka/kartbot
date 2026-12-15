"""UNTESTED against the real game: keyboard output for the real-game adapter.

Backends:
  dry_run       records key events in memory and prints nothing. Used by the tests and by
                --dry-run. Imports nothing optional.
  pydirectinput  Windows only. Lazy import inside the backend.
  pynput         lazy import inside the backend.

Steering is a time-sliced PWM over a window of `pwm_window` frames: with |steer| in [0, 1]
the left or right key is held for round(|steer| * pwm_window) of those frames. Throttle
above +deadband holds Up, below -deadband holds Down. drift and boost are held keys.

FORBIDDEN (and not implemented): reading game memory, touching the game process, injecting
input into the game process, randomising or humanising input timing, or anything meant to
evade anti-cheat or detection. Keys are sent only through the OS keyboard API selected in
the config, and every held key is released in a finally block and at interpreter exit.
"""

from __future__ import annotations

import atexit
import os
from dataclasses import dataclass, field

from kartbot.types import Action

DEFAULT_KEYMAP = {
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "drift": "shift",
    "boost": "ctrl",
}
BACKENDS = ("dry_run", "pydirectinput", "pynput")
ROLES = ("left", "right", "up", "down", "drift", "boost")
# Steer-only mode: the bot drives steering and the user holds Up (and drift/boost) by hand.
STEER_ONLY_ROLES = ("left", "right")
# Set this environment variable to make every non-dry backend raise LiveBackendBlocked.
# The test suite sets it, so subprocesses it starts cannot send keys either.
BLOCK_LIVE_ENV = "KARTBOT_BLOCK_LIVE_KEYS"


class LiveBackendBlocked(ImportError):
    """A live keyboard backend was requested while live keys are blocked (tests only).

    Subclasses ImportError so that code expecting a missing optional dependency sees the same
    kind of error.
    """


@dataclass
class KeyEvent:
    frame: int
    op: str     # "down" or "up"
    key: str


@dataclass
class KeyController:
    backend: str = "dry_run"
    keymap: dict = field(default_factory=lambda: dict(DEFAULT_KEYMAP))
    pwm_window: int = 3
    deadband: float = 0.2
    echo: object = None   # optional callable(str), e.g. print, to show each key event
    # Roles this controller may press and release. Keys of other roles are never touched,
    # so in steer-only mode a key the user holds by hand (Up) is never released here.
    roles: tuple = ROLES

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend {self.backend!r}; choose from {BACKENDS}")
        if self.pwm_window < 1:
            raise ValueError("pwm_window must be >= 1")
        self.keymap = {**DEFAULT_KEYMAP, **self.keymap}
        self.roles = tuple(self.roles)
        bad = [r for r in self.roles if r not in ROLES]
        if bad:
            raise ValueError(f"unknown roles {bad}; choose from {ROLES}")
        self.events: list[KeyEvent] = []
        self._held: set[str] = set()
        self._frame = 0
        self._impl = _make_backend(self.backend)
        atexit.register(self.release_all)

    # ------------------------------------------------------------ public
    def apply(self, action: Action) -> None:
        """Set the held keys for one frame to match action. Call once per frame."""
        a = action.clipped()
        phase = self._frame % self.pwm_window
        n_on = int(round(abs(a.steer) * self.pwm_window))
        steer_on = phase < n_on
        want: set[str] = set()
        if steer_on and a.steer > 0:
            want.add(self.keymap["left"])
        elif steer_on and a.steer < 0:
            want.add(self.keymap["right"])
        if a.throttle > self.deadband:
            want.add(self.keymap["up"])
        elif a.throttle < -self.deadband:
            want.add(self.keymap["down"])
        if a.drift:
            want.add(self.keymap["drift"])
        if a.boost:
            want.add(self.keymap["boost"])
        # keep only the keys of this controller's roles
        want = {k for k in want if k in self._role_keys()}
        self._set_held(want)
        self._frame += 1

    def _role_keys(self) -> set[str]:
        return {self.keymap[r] for r in self.roles}

    def release_all(self) -> None:
        """Release every key of this controller's roles. Safe to call repeatedly."""
        for key in sorted(self._role_keys()):
            if key in self._held:
                self._emit("up", key)
            else:
                # not tracked as held, but may have been left down elsewhere: release anyway
                self._impl_up(key)
        self._held.clear()

    def close(self) -> None:
        self.release_all()
        atexit.unregister(self.release_all)

    @property
    def held(self) -> frozenset[str]:
        return frozenset(self._held)

    def __enter__(self) -> "KeyController":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ----------------------------------------------------------- internal
    def _set_held(self, want: set[str]) -> None:
        for key in sorted(want - self._held):
            self._emit("down", key)
        for key in sorted(self._held - want):
            self._emit("up", key)
        self._held = set(want)

    def _emit(self, op: str, key: str) -> None:
        self.events.append(KeyEvent(self._frame, op, key))
        if self.echo is not None:
            self.echo(f"frame {self._frame:6d}  {op:4s}  {key}")
        if op == "down":
            self._impl_down(key)
        else:
            self._impl_up(key)

    def _impl_down(self, key: str) -> None:
        self._impl.key_down(key)

    def _impl_up(self, key: str) -> None:
        self._impl.key_up(key)


class _DryRun:
    def key_down(self, key: str) -> None:
        pass

    def key_up(self, key: str) -> None:
        pass


class _PyDirectInput:
    def __init__(self):
        import pydirectinput  # lazy: Windows only
        # pydirectinput sleeps PAUSE seconds (0.1 s by default) after every call, which alone
        # caps the loop well below 20 Hz. FAILSAFE is the corner-mouse abort; the F12 kill switch
        # is the stop mechanism here.
        pydirectinput.PAUSE = 0
        pydirectinput.FAILSAFE = False
        self._p = pydirectinput

    def key_down(self, key: str) -> None:
        self._p.keyDown(key)

    def key_up(self, key: str) -> None:
        self._p.keyUp(key)


class _Pynput:
    def __init__(self):
        from pynput.keyboard import Controller  # lazy
        self._ctl = Controller()

    @staticmethod
    def _key(name: str):
        from pynput.keyboard import Key  # lazy
        return getattr(Key, name) if hasattr(Key, name) else name

    def key_down(self, key: str) -> None:
        self._ctl.press(self._key(key))

    def key_up(self, key: str) -> None:
        self._ctl.release(self._key(key))


def _make_backend(name: str):
    if name == "dry_run":
        return _DryRun()
    if name not in BACKENDS:
        raise ValueError(name)
    if os.environ.get(BLOCK_LIVE_ENV):
        raise LiveBackendBlocked(f"live backend {name!r} is blocked by {BLOCK_LIVE_ENV} (tests)")
    if name == "pydirectinput":
        try:
            return _PyDirectInput()
        except ImportError as exc:
            raise ImportError("pydirectinput backend needs `pip install -e .[real]` on Windows") from exc
    if name == "pynput":
        try:
            return _Pynput()
        except ImportError as exc:
            raise ImportError("pynput backend needs `pip install -e .[real]`") from exc
    raise ValueError(name)
