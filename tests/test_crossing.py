"""Overpass (self-crossing) tracks: Track, KartEnv and the importer. Synthetic data only."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from kartbot import mapimport as M
from kartbot import tracks as tracks_mod
from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.env import KartEnv, run_episode
from kartbot.import_map import main as cli_main
from kartbot.track import Track
from kartbot.tracks import get_track, load_track_json
from kartbot.types import Action
from synth import draw_polyline, figure8_control_points, lemniscate_pts, write_rgb

SHAPE = (200, 260)


@pytest.fixture(scope="module")
def fig8():
    return Track("fig8", figure8_control_points(), width=14.0, crossing="overpass")


def _cross_samples(tr):
    (u, b, _), = tr.crossings
    return u, b


# ---------------------------------------------------------------- task 1: detection and zones
def test_figure8_has_one_crossing_with_expected_angle(fig8):
    assert len(fig8.crossings) == 1
    u, b, ang = fig8.crossings[0]
    assert 65.0 < ang < 75.0
    assert u < b                       # under pass first; bridge = larger arc position by default


def test_layer_marks_only_the_bridge_zone(fig8):
    u, b = _cross_samples(fig8)
    k = fig8.n_points
    assert fig8.layer.sum() > 0
    layer_idx = np.nonzero(fig8.layer == 1)[0]
    d = np.minimum(np.abs(layer_idx - b), k - np.abs(layer_idx - b))
    assert d.max() <= 40               # all within the bridge zone radius
    assert np.all(fig8.zone_mask[layer_idx])
    under_zone = fig8.zone_mask & (fig8.layer == 0)
    assert under_zone.sum() > 0 and under_zone[u]
    assert not np.any(fig8.layer[u] == 1)


def test_plain_track_is_unchanged_by_the_new_fields():
    oval = get_track("oval")
    assert oval.crossing == "forbid" and oval.crossings == []
    assert not oval.zone_mask.any() and not oval.layer.any()
    assert not oval.zone_overlap(0.0, oval.length)


def test_bridges_argument_selects_the_bridge_pass():
    base = Track("fig8", figure8_control_points(), width=14.0, crossing="overpass")
    u, b = _cross_samples(base)
    frac_under = (u / base.n_points)     # ask for the under pass to be the bridge
    alt = Track("fig8b", figure8_control_points(), width=14.0, crossing="overpass",
                bridges=[frac_under])
    ua, ba = _cross_samples(alt)
    assert ba == u and ua == b


def test_forbid_with_bridges_is_refused():
    with pytest.raises(ValueError):
        Track("x", figure8_control_points(), width=14.0, bridges=[0.5])


def test_shallow_crossing_is_refused():
    shallow = figure8_control_points(A=200.0, B=40.0)   # passes nearly parallel
    with pytest.raises(ValueError, match="too shallow"):
        Track("shallow", shallow, width=14.0, crossing="overpass")


def test_crossing_too_close_to_start_is_refused():
    # start on the crossing itself: the zone contains sample 0
    t = np.linspace(0.0, 2.0 * np.pi, 100, endpoint=False)
    cp = np.column_stack([200.0 * np.sin(t), 286.0 * np.sin(t) * np.cos(t)])
    with pytest.raises(ValueError):
        Track("start_on_x", cp, width=14.0, crossing="overpass")


def test_ear_too_short_for_the_zones_is_refused():
    tiny = figure8_control_points(A=12.0, B=17.0)        # ~80 m loop: ear shorter than zones
    with pytest.raises(ValueError, match="apart"):
        Track("tiny", tiny, width=14.0, crossing="overpass")


# ---------------------------------------------------------------- task 2: projection and rays
def test_project_with_hint_stays_on_the_hinted_pass(fig8):
    u, b = _cross_samples(fig8)
    for idx in (u, b):
        got, s, _ = fig8.project(fig8.centerline[idx], hint_idx=idx)
        assert got == idx
        assert s == pytest.approx(fig8.s[idx], abs=1e-6)


def test_raycast_side_rays_at_crossing_see_own_edges_only(fig8):
    u, _ = _cross_samples(fig8)
    origin = fig8.centerline[u]
    t = fig8.tangents[u]
    normal = np.array([-t[1], t[0]])
    ang_left = math.atan2(normal[1], normal[0])
    angles = np.array([ang_left, ang_left + math.pi])
    hidden = fig8.raycast(origin, angles, idx=u)
    assert np.all(np.abs(hidden - fig8.width / 2.0) < 0.6)
    # side rays are not the issue at the exact centre; a ray straight ahead 15 m before the
    # junction is: without hiding it runs into the other pass, with hiding it sees nothing
    before = u - 15
    o2 = fig8.centerline[before]
    t2 = fig8.tangents[before]
    ahead = np.array([math.atan2(t2[1], t2[0])])
    assert fig8.raycast(o2, ahead)[0] < 12.0
    assert fig8.raycast(o2, ahead, idx=before)[0] > 40.0


def test_raycast_idx_matches_plain_raycast_on_oval():
    oval = get_track("oval")
    o = oval.centerline[10]
    ang = np.linspace(-np.pi, np.pi, 9)
    np.testing.assert_array_equal(oval.raycast(o, ang, idx=10), oval.raycast(o, ang))


# ---------------------------------------------------------------- task 3: environment
def test_pure_pursuit_finishes_two_laps_on_figure8(fig8):
    env = KartEnv(fig8, laps=2)
    res = run_episode(env, PurePursuitDriver(), seed=0, record=True)
    assert res["finished"]
    assert res["progress_frac"] == pytest.approx(1.0)
    assert res["lap_time"] is not None and len(res["trajectory"]) > 10


def test_checkpoints_monotone_and_no_large_s_jumps(fig8):
    env = KartEnv(fig8, laps=1)
    obs, info = env.reset(seed=0)
    drv = PurePursuitDriver()
    last_cp = info["checkpoint"]
    done = False
    prev_s = info["s"]
    while not done:
        obs, _, term, trunc, info = env.step(drv.act(obs))
        ds = ((info["s"] - prev_s + 0.5 * fig8.length) % fig8.length) - 0.5 * fig8.length
        assert abs(ds) < 3.0
        prev_s = info["s"]
        assert info["checkpoint"] >= last_cp or info["checkpoint"] == 1
        last_cp = info["checkpoint"]
        done = term or trunc


def test_teleport_onto_other_pass_keeps_old_pass(fig8):
    u, b = _cross_samples(fig8)
    env = KartEnv(fig8, laps=1, terminate_offtrack=False)
    env.reset(seed=0)
    # place on the under pass just before the crossing
    env._place(float(fig8.s[u] - 5.0), speed=5.0)
    assert abs(((env._idx - u + 0.5 * fig8.n_points) % fig8.n_points) - 0.5 * fig8.n_points) < 30
    cp_before = env._next_cp
    # teleport the kart onto the bridge pass, 40 m beyond the junction (outside the zone)
    x, y = fig8.centerline[b + 40]
    env._state = replace(env._state, x=float(x), y=float(y))
    _, _, _, _, info = env.step(Action())
    idx_after = env._idx
    circ = min((idx_after - u) % fig8.n_points, (u - idx_after) % fig8.n_points)
    assert circ <= 30                  # still on the under pass' window, not the bridge pass
    assert info["off_track"]           # the kart is well off the under pass
    assert info["checkpoint"] == cp_before


def test_observation_rays_are_finite_on_figure8(fig8):
    env = KartEnv(fig8, laps=1)
    obs, _ = env.reset(seed=0)
    assert np.all(np.isfinite(obs.rays))


# ---------------------------------------------------------------- task 4: JSON /2
def test_json_v2_roundtrip_and_v1_still_loads(tmp_path, monkeypatch):
    cp = figure8_control_points()
    tr = Track("fig8rt", cp, width=14.0, crossing="overpass")
    data = {
        "format": "kartbot-track/2", "name": "fig8rt", "width": 14.0,
        "crossing": "overpass",
        "bridges_frac": [round(b / tr.n_points, 6) for _, b, _ in tr.crossings],
        "crossings": [{"frac_a": round(a / tr.n_points, 6), "frac_b": round(b / tr.n_points, 6),
                       "angle_deg": round(ang, 2)} for a, b, ang in tr.crossings],
        "control_points": [[float(x), float(y)] for x, y in cp],
        "boost_pads_frac": [],
    }
    p = tmp_path / "fig8rt.json"
    p.write_text(json.dumps(data))
    back = load_track_json(p)
    assert back.crossing == "overpass"
    assert [c[:2] for c in back.crossings] == [c[:2] for c in tr.crossings]
    assert back.length == pytest.approx(tr.length, rel=1e-3)

    v1 = dict(data, format="kartbot-track/1")
    v1.pop("crossing"), v1.pop("bridges_frac"), v1.pop("crossings")
    (tmp_path / "v1.json").write_text(json.dumps(v1))
    assert load_track_json(tmp_path / "v1.json").crossings == []
    bad = dict(data, format="kartbot-track/9")
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        load_track_json(tmp_path / "bad.json")


# ---------------------------------------------------------------- tasks 5-6: importer
def _figure8_png(path, radius=4.0):
    road = draw_polyline(SHAPE, lemniscate_pts(130, 100, 100, 55), radius=radius)
    rgb = np.full(SHAPE + (3,), 0.1)
    rgb[road] = 1.0
    return write_rgb(path, rgb)


def test_figure8_imports_with_allow_crossing(tmp_path):
    p = _figure8_png(tmp_path / "fig8.png")
    tj, info = M.import_map(p, "fig8_img", 1000.0, allow_crossing=True)
    assert tj["format"] == "kartbot-track/2" and tj["crossing"] == "overpass"
    assert len(tj["crossings"]) == 1 and len(tj["bridges_frac"]) == 1
    tr = Track("check", np.asarray(tj["control_points"]), width=tj["width"], crossing="overpass",
               bridges=tj["bridges_frac"])
    assert tr.length == pytest.approx(1000.0, rel=0.02)
    assert info["n_crossings"] == 1
    assert len(info["track"].crossings) == 1


def test_figure8_still_refused_without_flag(tmp_path):
    p = _figure8_png(tmp_path / "fig8.png")
    with pytest.raises(M.MapImportError, match="crosses itself or branches") as exc:
        M.import_map(p, "fig8_img", 1000.0)
    assert "--allow-crossing" in str(exc.value)


def test_theta_branch_is_refused_even_with_flag(tmp_path):
    # a ring with a straight chord across it: two three-way junctions, not a crossing
    road = draw_polyline(SHAPE, np.array([[130 - 80, 100], [130 + 80, 100]], float),
                         radius=4.0, closed=False)
    from synth import ellipse_pts
    road |= draw_polyline(SHAPE, ellipse_pts(130, 100, 80, 50), radius=4.0)
    rgb = np.full(SHAPE + (3,), 0.1)
    rgb[road] = 1.0
    p = write_rgb(tmp_path / "theta.png", rgb)
    with pytest.raises(M.MapImportError, match="branches"):
        M.import_map(p, "theta", 1000.0, allow_crossing=True)


def test_boost_pad_on_the_junction_is_refused(tmp_path):
    p = _figure8_png(tmp_path / "fig8.png")
    with pytest.raises(M.MapImportError, match="overlaps an overpass crossing"):
        M.import_map(p, "fig8_boost", 1000.0, allow_crossing=True,
                     boosts=[(118, 96, 142, 104)])


def test_cli_allow_crossing_writes_v2_and_debug_marks(tmp_path):
    p = _figure8_png(tmp_path / "fig8.png")
    out = tmp_path / "fig8_cli.json"
    dbg = tmp_path / "fig8_cli.png"
    code = cli_main([str(p), "--name", "fig8_cli", "--length-m", "1000", "--allow-crossing",
                     "--out", str(out), "--debug-png", str(dbg)])
    assert code == 0
    assert json.loads(out.read_text())["format"] == "kartbot-track/2"
    assert dbg.stat().st_size > 0
    # the default refusal path still exits 2 and writes its overlay
    assert cli_main([str(p), "--name", "fig8_cli", "--length-m", "1000",
                     "--out", str(tmp_path / "no.json"),
                     "--debug-png", str(tmp_path / "no.png")]) == 2


def test_registry_loads_imported_v2_map(tmp_path, monkeypatch):
    p = _figure8_png(tmp_path / "fig8.png")
    tj, _ = M.import_map(p, "fig8_reg", 1000.0, allow_crossing=True)
    d = tmp_path / "maps"
    d.mkdir()
    (d / "fig8_reg.json").write_text(json.dumps(tj))
    monkeypatch.setattr(tracks_mod, "MAPS_DIR", d)
    tr = get_track("fig8_reg")
    assert tr.crossing == "overpass" and len(tr.crossings) == 1
    res = run_episode(KartEnv(tr, laps=1), PurePursuitDriver(), seed=0)
    assert res["progress_frac"] > 0.0
