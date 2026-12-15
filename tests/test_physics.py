import math

from kartbot.physics import DEFAULT_PARAMS, KartState, step_kart
from kartbot.types import Action

DT = DEFAULT_PARAMS.dt


def _run(state, action, seconds, **kw):
    for _ in range(int(round(seconds / DT))):
        state = step_kart(state, action, **kw)
    return state


def test_full_throttle_straight_exceeds_25_in_6s():
    st = _run(KartState(), Action(throttle=1.0), 6.0)
    assert st.speed > 25.0
    assert st.speed <= DEFAULT_PARAMS.vmax + 1e-9


def test_steer_left_turns_counterclockwise():
    st = _run(KartState(speed=15.0), Action(throttle=0.0, steer=1.0), 1.0)
    assert st.heading > 0.0


def test_no_reverse_under_braking():
    st = _run(KartState(speed=5.0), Action(throttle=-1.0), 3.0)
    assert st.speed == 0.0


def test_offtrack_caps_speed():
    st = _run(KartState(speed=30.0), Action(throttle=0.0), 1.0, offtrack=True)
    assert st.speed <= DEFAULT_PARAMS.offtrack_speed_cap + 1e-9


def test_drift_then_boost_raises_speed_above_vmax():
    st = _run(KartState(), Action(throttle=1.0), 3.0)
    assert st.speed > 20.0
    st = _run(st, Action(throttle=1.0, drift=True), 2.0)
    assert st.drift_charge >= 1.0
    st = step_kart(st, Action(throttle=1.0, drift=True, boost=True))
    assert st.boost_timer > 0.0
    assert st.drift_charge == 0.0
    peak = st.speed
    for _ in range(int(1.0 / DT)):
        st = step_kart(st, Action(throttle=1.0))
        peak = max(peak, st.speed)
    assert peak > DEFAULT_PARAMS.vmax
    assert peak <= DEFAULT_PARAMS.boost_vmax + 1e-9


def test_boost_without_full_charge_does_nothing():
    st = _run(KartState(), Action(throttle=1.0), 3.0)
    st2 = step_kart(st, Action(throttle=1.0, boost=True))
    assert st2.boost_timer == 0.0


def test_boost_pad_gives_at_least_one_second():
    st = step_kart(KartState(), Action(), on_boost_pad=True)
    assert math.isclose(st.boost_timer, DEFAULT_PARAMS.boost_pad_duration - DT, abs_tol=1e-9)


def test_step_is_deterministic():
    a = _run(KartState(speed=10.0), Action(throttle=0.7, steer=0.3), 2.0)
    b = _run(KartState(speed=10.0), Action(throttle=0.7, steer=0.3), 2.0)
    assert a == b
