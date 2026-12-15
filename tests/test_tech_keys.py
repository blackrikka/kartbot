"""Key layer: rollover of arrow presses, KeyAction frames, legacy-to-keys adapter (PWM)."""

from __future__ import annotations

import dataclasses

import pytest

from kartbot.tech.keys import (
    NEUTRAL,
    KeyAction,
    KeyState,
    LegacyKeyAdapter,
    Rollover,
    rollover_step,
    steer_of,
)
from kartbot.types import Action


def _press(**kw) -> KeyState:
    return KeyState(**kw)


def test_keystate_is_frozen_and_neutral_by_default():
    k = KeyState()
    assert k == NEUTRAL
    assert not (k.up or k.down or k.left or k.right or k.drift or k.boost or k.up2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        k.up = True  # type: ignore[misc]


def test_forward_is_up_or_up2():
    assert KeyState(up=True).forward
    assert KeyState(up2=True).forward
    assert not KeyState(down=True, drift=True).forward


def test_rollover_last_pressed_arrow_wins():
    r = Rollover()
    assert r.update(_press(left=True)) == 1          # left
    assert r.update(_press(left=True, right=True)) == -1  # right pressed last
    assert r.update(_press(right=True)) == -1        # left released, right still held


def test_rollover_released_last_arrow_falls_back_to_still_held_one():
    r = Rollover()
    r.update(_press(left=True))
    r.update(_press(left=True, right=True))
    # right released while left still held: left takes over again
    assert r.update(_press(left=True)) == 1
    r.reset()
    assert r.update(_press(right=True)) == -1
    assert r.update(NEUTRAL) == 0


def test_rollover_same_substep_tie_is_right_and_deterministic():
    order = rollover_step((), True, True)
    assert order == ("left", "right")
    assert steer_of(order) == -1
    assert steer_of(rollover_step((), True, True)) == steer_of(order)


def test_steer_of_empty_is_zero():
    assert steer_of(()) == 0
    assert steer_of(("left",)) == 1
    assert steer_of(("right",)) == -1


def test_keyaction_validation_and_held_frame():
    with pytest.raises(ValueError):
        KeyAction(frames=())
    with pytest.raises(TypeError):
        KeyAction(frames=(Action(),))  # type: ignore[arg-type]
    k = KeyState(up=True)
    single = KeyAction.hold(k)
    assert all(single.frame(i) == k for i in range(4))
    assert len(single) == 1
    per = KeyAction(frames=(k, NEUTRAL, k, NEUTRAL))
    assert per.frame(1) == NEUTRAL and per.frame(2) == k


@pytest.mark.parametrize("steer", [0.3, -0.7, 0.123, 1.0, -1.0, 0.0])
def test_adapter_pwm_average_within_0p01_over_100_steps(steer):
    ad = LegacyKeyAdapter(n_sub=4)
    total = 0.0
    n = 0
    for _ in range(100):
        ka = ad.convert(Action(steer=steer, throttle=0.5))
        for i in range(4):
            f = ka.frame(i)
            total += (1.0 if f.left else 0.0) - (1.0 if f.right else 0.0)
            n += 1
    assert abs(total / n - steer) < 0.01


def test_adapter_zero_steer_emits_no_arrow_edges():
    ad = LegacyKeyAdapter()
    for _ in range(50):
        ka = ad.convert(Action(steer=0.0))
        assert all(not f.left and not f.right for f in ka.frames)


def test_adapter_maps_throttle_drift_and_boost():
    ad = LegacyKeyAdapter()
    ka = ad.convert(Action(throttle=0.5, drift=True, boost=True))
    for f in ka.frames:
        assert f.up and not f.down and not f.up2
        assert f.drift and f.boost
    ka = ad.convert(Action(throttle=-0.5))
    assert all(f.down and not f.up for f in ka.frames)
    ka = ad.convert(Action(throttle=0.03))  # inside the deadband
    assert all(not f.up and not f.down for f in ka.frames)
    assert all(not f.up2 for f in ka.frames)


def test_adapter_reset_clears_pwm_error():
    ad = LegacyKeyAdapter()
    ad.convert(Action(steer=0.3))
    ad.reset()
    first = ad.convert(Action(steer=0.0))
    assert all(not f.left and not f.right for f in first.frames)
