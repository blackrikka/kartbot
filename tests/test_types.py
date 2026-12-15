import numpy as np

from kartbot.types import N_RAYS, RAY_MAX, Action, Observation


def _obs(**kw):
    base = dict(
        rays=np.linspace(0.0, 1.0, N_RAYS),
        speed=15.0,
        heading_error=0.25,
        lateral_offset=-0.5,
        centerline_ahead=np.arange(10, dtype=float).reshape(5, 2),
        drift_charge=0.4,
        boost_active=True,
    )
    base.update(kw)
    return Observation(**base)


def test_to_vector_length_dtype_and_order():
    obs = _obs()
    vec = obs.to_vector()
    assert vec.shape == (24,)
    assert vec.dtype == np.float32
    np.testing.assert_allclose(vec[0:9], obs.rays, atol=1e-6)
    assert np.isclose(vec[9], 15.0 / 30.0)
    assert np.isclose(vec[10], 0.25)
    assert np.isclose(vec[11], -0.5)
    np.testing.assert_allclose(vec[12:22], np.arange(10) / 35.0, atol=1e-6)
    assert np.isclose(vec[22], 0.4)
    assert vec[23] == 1.0


def test_to_vector_boost_flag_zero():
    assert _obs(boost_active=False).to_vector()[23] == 0.0


def test_action_clipped_limits_and_keeps_flags():
    a = Action(steer=3.0, throttle=-7.0, drift=True, boost=True).clipped()
    assert a.steer == 1.0
    assert a.throttle == -1.0
    assert a.drift is True and a.boost is True
    b = Action(steer=-0.3, throttle=0.5).clipped()
    assert b.steer == -0.3 and b.throttle == 0.5


def test_ray_constants():
    assert N_RAYS == 9
    assert RAY_MAX == 50.0
