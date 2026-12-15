"""Key-level input for the technique physics.

A control step (20 Hz) is turned into one KeyState per physics substep (4 per control step,
12.5 ms each). Timing techniques depend on rising and falling edges of individual keys, so the
physics works on keys, not on continuous steer/throttle.

Steering: the arrow keys are rolled over in press order. The most recently pressed arrow that is
still held wins; if it is released while the other is still held, the other takes over.
If both arrows are pressed in the same substep, right is treated as pressed last (documented
tie-break, deterministic).

Legacy drivers emit continuous `Action`s. `LegacyKeyAdapter` converts them to keys with a
three-level sigma-delta modulation across substeps, so the time-average steer over many
substeps equals the commanded steer. Its rapid left/right pulses on a steady steer can create
accidental arrow edges (and therefore accidental drift starts, instant boosts or drag taps);
that is a deliberate, realistic-looking artefact of driving binary keys, and the environment is
expected to count it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from kartbot.types import Action

ARROWS = ("left", "right")
FORWARD_KEYS = ("up", "up2")
THROTTLE_DEADBAND = 0.05


@dataclass(frozen=True)
class KeyState:
    up: bool = False      # forward
    down: bool = False    # brake / reverse
    left: bool = False
    right: bool = False
    drift: bool = False   # Shift
    boost: bool = False   # booster key
    up2: bool = False     # second forward key, used for link drifts

    @property
    def forward(self) -> bool:
        return self.up or self.up2


NEUTRAL = KeyState()


@dataclass(frozen=True)
class KeyAction:
    """Key frames for one control step: one frame per substep, or a single frame held for all."""

    frames: tuple[KeyState, ...]

    def __post_init__(self) -> None:
        if len(self.frames) == 0:
            raise ValueError("KeyAction needs at least one frame")
        if not all(isinstance(f, KeyState) for f in self.frames):
            raise TypeError("KeyAction frames must be KeyState")

    @classmethod
    def hold(cls, keys: KeyState) -> KeyAction:
        return cls(frames=(keys,))

    def frame(self, i: int) -> KeyState:
        """Frame for substep i. A single frame is held for every substep."""
        if len(self.frames) == 1:
            return self.frames[0]
        return self.frames[i]

    def __len__(self) -> int:
        return len(self.frames)


def rollover_step(order: tuple[str, ...], left: bool, right: bool) -> tuple[str, ...]:
    """Update the press-order tuple of held arrows (oldest first)."""
    held = {"left": left, "right": right}
    kept = [a for a in order if held[a]]
    for a in ARROWS:
        if held[a] and a not in kept:
            kept.append(a)
    return tuple(kept)


def steer_of(order: tuple[str, ...]) -> int:
    """Steer direction from a press-order tuple: +1 left, -1 right, 0 none."""
    if not order:
        return 0
    return 1 if order[-1] == "left" else -1


class Rollover:
    """Stateful wrapper around the press-order rule, for drivers and tests."""

    def __init__(self) -> None:
        self.order: tuple[str, ...] = ()

    def reset(self) -> None:
        self.order = ()

    def update(self, keys: KeyState) -> int:
        self.order = rollover_step(self.order, keys.left, keys.right)
        return steer_of(self.order)


class SigmaDelta:
    """Three-level sigma-delta modulator: a commanded steer in [-1, 1] becomes -1, 0 or +1 per
    substep (+1 = left, -1 = right). The running error stays within 0.5, so the average over N
    substeps is within 0.5 / N of the command. The error carries across calls until reset()."""

    def __init__(self) -> None:
        self._err = 0.0

    def reset(self) -> None:
        self._err = 0.0

    def step(self, steer: float) -> int:
        steer = min(1.0, max(-1.0, float(steer)))
        acc = self._err + steer
        out = max(-1, min(1, round(acc)))
        self._err = acc - out
        return out


class LegacyKeyAdapter:
    """Convert a continuous legacy `Action` into per-substep keys.

    Steer: SigmaDelta per substep (see above). Throttle > 0.05 holds `up`, < -0.05 holds
    `down`. `drift` holds Shift; `boost` holds the booster key. `up2` is never used by the
    adapter.
    """

    def __init__(self, n_sub: int = 4) -> None:
        if n_sub < 1:
            raise ValueError("n_sub must be >= 1")
        self.n_sub = int(n_sub)
        self._sd = SigmaDelta()

    def reset(self) -> None:
        self._sd.reset()

    def convert(self, action: Action) -> KeyAction:
        thr = float(action.throttle)
        up = thr > THROTTLE_DEADBAND
        down = thr < -THROTTLE_DEADBAND
        frames = []
        for _ in range(self.n_sub):
            out = self._sd.step(action.steer)
            frames.append(KeyState(
                up=up,
                down=down,
                left=out > 0,
                right=out < 0,
                drift=bool(action.drift),
                boost=bool(action.boost),
            ))
        return KeyAction(frames=tuple(frames))


class KeyDriver(ABC):
    """Driver that outputs key frames directly (one KeyAction per control step).

    kartbot.env.run_episode calls act_keys() for these and act() for legacy Drivers.
    """

    name: str = "key_driver"

    def reset(self) -> None:
        """Called before each episode. Default: no state to reset."""

    @abstractmethod
    def act_keys(self, obs) -> KeyAction:
        ...
