"""Video module: label timeline, HUD rendering smoke test (short episode), tech state in info."""

from __future__ import annotations

import shutil

import pytest

from kartbot.drivers.tech_rule import TechRuleDriver
from kartbot.tech import video as V
from kartbot.tech.env import TechKartEnv
from kartbot.tech.physics import TechEvent
from kartbot.tech.stats import classify, run_with_events


def test_info_carries_the_tech_state_each_step():
    env = TechKartEnv("oval", seed=0)
    obs, _ = env.reset(seed=0)
    _, _, _, _, info = env.step(TechRuleDriver().act_keys(obs))
    assert info["tech_state"].t > 0.0


def test_run_with_events_reports_progress_fraction():
    res = run_with_events(TechKartEnv("oval", seed=0), TechRuleDriver(), seed=0)
    assert 0.0 < res["progress_frac"] <= 1.0


def test_active_labels_follow_the_occurrence_timeline():
    events = [TechEvent("drift_start", 1.0, {"kind": "fresh", "tan": 0.0, "side": 1}),
              TechEvent("drift_end", 1.5, {"cls": "optimised", "duration": 0.5,
                                           "beta_max": 0.3, "gauge": 0.1}),
              TechEvent("ib_fire", 1.6, {"key": "up", "link": False})]
    from kartbot.tech.params import DEFAULT_TECH_PARAMS
    occ = classify(events, DEFAULT_TECH_PARAMS, countdown_s=0.0)
    assert "drift_optimised" in V.active_labels(occ, 1.2)
    assert "instant_boost" in V.active_labels(occ, 1.7)
    assert V.active_labels(occ, 3.0) == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_render_writes_an_mp4_for_a_short_episode(tmp_path, monkeypatch):
    real = V.record_episode

    def short(track, driver, seed=0, countdown_s=1.0):
        env, states, events, info = real(track, driver, seed=seed, countdown_s=countdown_s)
        return env, states[:30], events, info

    monkeypatch.setattr(V, "record_episode", short)
    out = tmp_path / "v.mp4"
    res = V.render("oval", TechRuleDriver(), out, seed=0, still=tmp_path / "f.png",
                   still_frame=10)
    assert res["frames"] == 30
    assert out.stat().st_size > 1000
    assert (tmp_path / "f.png").stat().st_size > 1000
