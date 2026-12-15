import numpy as np

from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.drivers.policy import LearnedDriver, MLPPolicy, N_PARAMS
from kartbot.env import KartEnv, run_episode
from kartbot.tracks import ALL_TRACKS, get_track
from kartbot.train import centered_ranks, train
from kartbot.types import Action


def test_pure_pursuit_completes_all():
    for name in ALL_TRACKS:
        track = get_track(name)
        env = KartEnv(track, seed=0)
        res = run_episode(env, PurePursuitDriver(), seed=0)
        assert res["finished"], f"pure pursuit did not finish {name}"
        assert res["lap_time"] < 2.5 * track.length / 15.0, name


def test_pure_pursuit_act_returns_valid_action():
    env = KartEnv("oval", seed=0)
    obs, _ = env.reset()
    a = PurePursuitDriver().act(obs)
    assert isinstance(a, Action)
    assert -1.0 <= a.steer <= 1.0 and -1.0 <= a.throttle <= 1.0


def test_mlp_param_count_and_roundtrip(tmp_path):
    pol = MLPPolicy.random_init(np.random.default_rng(3), throttle_bias=0.5)
    assert pol.get_flat().size == N_PARAMS == 1988
    path = pol.save(tmp_path / "p.npz", meta={"k": 1})
    loaded = MLPPolicy.load(path)
    np.testing.assert_array_equal(loaded.get_flat(), pol.get_flat())
    assert MLPPolicy.load_meta(path) == {"k": 1}


def test_centered_ranks_ties_have_zero_mean_gradient_signal():
    r = centered_ranks(np.array([-0.06, -0.06, -0.06, -0.06]))
    np.testing.assert_allclose(r, 0.0)
    r = centered_ranks(np.array([3.0, 1.0, 2.0]))
    np.testing.assert_allclose(r, [0.5, -0.5, 0.0])


def test_quick_training_writes_loadable_npz_and_driver_acts(tmp_path):
    out = tmp_path / "es_policy.npz"
    result = train(generations=3, population=8, seed=0, out=out, workers=2, log=lambda *_: None)
    assert out.exists()
    assert result["path"] == str(out)

    driver = LearnedDriver.from_npz(out)
    assert driver.name == "learned_es"
    env = KartEnv("oval", seed=0)
    obs, _ = env.reset()
    a = driver.act(obs)
    assert np.isfinite(a.steer) and np.isfinite(a.throttle)
    assert -1.0 <= a.steer <= 1.0 and -1.0 <= a.throttle <= 1.0
    obs2, reward, term, trunc, info = env.step(a)
    assert np.isfinite(reward)
