"""Perception tests on synthetic top-down frames rasterised from simulated tracks.

These do not show anything about the real game: they only check the numpy pipeline.
"""

import math

import numpy as np
import pytest
from matplotlib.path import Path as MplPath

from kartbot import env as sim_env
from kartbot.real import perception as P
from kartbot.tracks import get_track
from kartbot.types import N_RAYS

PPM = 4.0
ROAD_RGB = (120, 120, 120)
GRASS_RGB = (40, 160, 40)
ROAD_LO = (0.0, 0.0, 0.25)
ROAD_HI = (360.0, 0.2, 0.8)
MARGIN_M = 60.0


def rasterise(track, ppm=PPM, margin=MARGIN_M):
    """RGB frame of the track (grey road on green). Returns (img, x0, y1) world origin of frame.

    The road is the set of points inside exactly one of the two edge loops (XOR). A single
    polygon through left edge then reversed right edge would leave a strip at the seam unfilled.
    """
    pts = np.vstack([track.left_edge, track.right_edge])
    x0 = pts[:, 0].min() - margin
    x1 = pts[:, 0].max() + margin
    y0 = pts[:, 1].min() - margin
    y1 = pts[:, 1].max() + margin
    W = int(round((x1 - x0) * ppm))
    H = int(round((y1 - y0) * ppm))
    cols, rows = np.meshgrid(np.arange(W), np.arange(H))
    centres = np.column_stack([
        x0 + (cols.ravel() + 0.5) / ppm,
        y1 - (rows.ravel() + 0.5) / ppm,
    ])
    in_left = MplPath(track.left_edge).contains_points(centres)
    in_right = MplPath(track.right_edge).contains_points(centres)
    inside = (in_left ^ in_right).reshape(H, W)
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[:] = GRASS_RGB
    img[inside] = ROAD_RGB
    return img, x0, y1


def world_to_px(xy, x0, y1, ppm=PPM):
    return ((xy[0] - x0) * ppm, (y1 - xy[1]) * ppm)


def _pose(track, s, offset, dheading):
    t = track.tangent_at(s)
    normal = np.array([-t[1], t[0]])
    pos = track.point_at(s) + offset * normal
    heading = math.atan2(t[1], t[0]) + dheading
    return pos, heading


@pytest.fixture(scope="module")
def oval_frame():
    track = get_track("oval")
    img, x0, y1 = rasterise(track)
    mask = P.road_mask_from_rgb(img, ROAD_LO, ROAD_HI)
    return track, img, mask, x0, y1


POSES = [
    (0.0, 0.0, 0.0),        # centre line on the straight, facing along the track
    (0.3, 3.0, 0.2),        # left of centre, slightly turned
    (0.6, -2.0, -0.4),      # right of centre on the far bend
]


def test_road_mask_separates_grey_road_from_green_grass(oval_frame):
    track, img, mask, _, _ = oval_frame
    # a point on the centreline is road, a point far off the track is grass
    assert mask.dtype == bool and mask.any() and not mask.all()
    road_px = world_to_px(track.point_at(0.0), *oval_frame[3:5])
    assert mask[int(road_px[1]), int(road_px[0])]
    assert not mask[0, 0]


def test_hsv_hue_wraps():
    red_wrap = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    m = P.road_mask_from_rgb(red_wrap, (340.0, 0.5, 0.2), (20.0, 1.0, 1.0))
    assert m.tolist() == [[True, False]]


@pytest.mark.parametrize("s,offset,dh", POSES)
def test_rays_match_track_raycast_within_1p5m(oval_frame, s, offset, dh):
    track, _, mask, x0, y1 = oval_frame
    pos, heading = _pose(track, s, offset, dh)
    sim = track.raycast(pos, heading + P.RAY_ANGLES_REL)
    assert sim.shape == (N_RAYS,)
    origin = world_to_px(pos, x0, y1)
    got = P.rays_from_mask(mask, origin, heading, PPM)
    assert got.shape == (N_RAYS,)
    assert np.max(np.abs(got - sim)) < 1.5, (got, sim)


def test_ahead_dists_and_ray_layout_match_sim():
    assert np.array_equal(P.AHEAD_DISTS, sim_env.AHEAD_DISTS)
    assert np.allclose(P.RAY_ANGLES_REL, sim_env.RAY_ANGLES_REL)


def test_centerline_ahead_on_straight_matches_sim(oval_frame):
    track, _, mask, x0, y1 = oval_frame
    e = sim_env.KartEnv(track, seed=0)
    obs, _ = e.reset(seed=0)
    pos = np.array(e._state.pos)
    heading = e._state.heading
    origin = world_to_px(pos, x0, y1)
    got = P.centerline_from_mask(mask, origin, heading, PPM)
    assert got.shape == (5, 2)
    # first 3 points (5, 10, 15 m) must sit within 1.5 m of the simulator's exact points
    assert np.max(np.linalg.norm(got[:3] - obs.centerline_ahead[:3], axis=1)) < 1.5


def test_lateral_offset_sign_and_scale(oval_frame):
    track, _, mask, x0, y1 = oval_frame
    pos, heading = _pose(track, 0.3, 3.0, 0.0)   # 3 m left of centre
    origin = world_to_px(pos, x0, y1)
    obs = P.obs_from_frame(np.zeros((1, 1, 3), np.uint8), P.PerceptionConfig(
        hsv_road_lo=ROAD_LO, hsv_road_hi=ROAD_HI, kart_px=origin, px_per_m=PPM,
        kart_heading_rad=heading), speed=0.0, mask=mask)
    # sim lateral offset = 3 / 7 (half-width 7 m); left is positive
    assert obs.lateral_offset == pytest.approx(3.0 / 7.0, abs=0.1)


def test_obs_from_frame_vector_and_fields(oval_frame):
    track, img, _, x0, y1 = oval_frame
    pos, heading = _pose(track, 0.0, 0.0, 0.0)
    cfg = P.PerceptionConfig(hsv_road_lo=ROAD_LO, hsv_road_hi=ROAD_HI,
                             kart_px=world_to_px(pos, x0, y1), px_per_m=PPM,
                             kart_heading_rad=math.pi / 2)
    obs = P.obs_from_frame(img, cfg, speed=12.0, drift_charge=2.0, boost_active=True)
    assert obs.rays.shape == (N_RAYS,) and obs.rays.dtype == np.float32
    assert obs.rays.min() >= 0.0 and obs.rays.max() <= 1.0
    assert obs.speed == 12.0
    assert obs.drift_charge == 1.0 and obs.boost_active is True
    assert obs.to_vector().shape == (24,)
    assert -math.pi <= obs.heading_error <= math.pi


def test_estimate_shift_recovers_roll():
    rng = np.random.default_rng(0)
    prev = rng.random((64, 80))
    cur = np.roll(prev, (2, -3), axis=(0, 1))
    assert P.estimate_shift(prev, cur) == (2.0, -3.0)


def test_off_road_origin_gives_zero_rays_and_centreline(oval_frame):
    _, _, mask, _, _ = oval_frame
    origin = (0.0, 0.0)  # corner of the frame, grass
    rays = P.rays_from_mask(mask, origin, math.pi / 2, PPM)
    assert np.all(rays == 0.0)
    assert np.all(P.centerline_from_mask(mask, origin, 0.0, PPM) == 0.0)


# ---------------------------------------------------- kart marker and signals
def _icon(img, origin, size=4):
    """Paint a red square icon (not road-coloured) centred on origin, like the kart marker."""
    out = img.copy()
    c0 = int(origin[0]) - size // 2
    r0 = int(origin[1]) - size // 2
    out[r0:r0 + size, c0:c0 + size] = (255, 0, 0)
    return out


def _cfg(origin, heading, radius=P.DEFAULT_MARKER_RADIUS_PX):
    return P.PerceptionConfig(hsv_road_lo=ROAD_LO, hsv_road_hi=ROAD_HI, kart_px=origin,
                              px_per_m=PPM, kart_heading_rad=heading,
                              kart_marker_radius_px=radius)


def test_marker_icon_does_not_blind_rays(oval_frame):
    track, img, _, x0, y1 = oval_frame
    pos, heading = _pose(track, 0.3, 3.0, 0.0)
    origin = world_to_px(pos, x0, y1)
    cfg = _cfg(origin, heading)
    clean = P.obs_from_frame(img, cfg, speed=0.0)
    with_icon = P.obs_from_frame(_icon(img, origin), cfg, speed=0.0)
    # without the marker fix the origin reads off-road and every ray comes back 0
    assert with_icon.rays.max() > 0.0
    assert np.max(np.abs(with_icon.rays - clean.rays)) * RAY_MAX_M < 1.5
    assert with_icon.lateral_offset == pytest.approx(clean.lateral_offset, abs=0.05)
    assert np.max(np.abs(with_icon.centerline_ahead - clean.centerline_ahead)) < 1.5


RAY_MAX_M = 50.0


def test_frame_signals_on_road_and_off_road(oval_frame):
    track, img, mask, x0, y1 = oval_frame
    pos, heading = _pose(track, 0.0, 0.0, 0.0)
    cfg = _cfg(world_to_px(pos, x0, y1), heading)
    on_road, frac = P.frame_signals(mask, cfg)
    assert on_road is True
    assert 0.0 < frac < 1.0
    off = _cfg((0.0, 0.0), heading)          # frame corner is grass
    on_road, frac = P.frame_signals(mask, off)
    assert on_road is False
    # off-road kart: lateral is 0 and the watchdog signal is False
    obs = P.obs_from_frame(img, off, speed=0.0, mask=mask)
    assert obs.lateral_offset == 0.0


def test_frame_signals_all_grass_has_zero_road_frac():
    mask = np.zeros((40, 40), dtype=bool)
    on_road, frac = P.frame_signals(mask, _cfg((20.0, 20.0), math.pi / 2))
    assert (on_road, frac) == (False, 0.0)


def test_marker_helpers_remove_disk_and_add_it_back():
    mask = np.zeros((30, 30), dtype=bool)
    cfg = _cfg((15.0, 15.0), math.pi / 2, radius=3.0)
    disk = P.marker_disk(mask.shape, cfg)
    assert disk[15, 15] and not disk[0, 0]
    assert P.with_marker_as_road(mask, cfg)[15, 15]
    full = np.ones_like(mask)
    stripped = P.mask_without_marker(full, cfg)
    assert not stripped[disk].any() and stripped[~disk].all()


def test_speed_estimate_ignores_static_marker():
    rng = np.random.default_rng(1)
    road = rng.random((64, 80)) > 0.5
    cfg = _cfg((40.0, 32.0), math.pi / 2, radius=6.0)
    # a big static icon sits on the marker in both frames; it is identical, so it adds a
    # peak at zero shift. Masking it out leaves the road translation
    prev = road.copy()
    cur = np.roll(road, (2, -3), axis=(0, 1))
    prev[P.marker_disk(prev.shape, cfg)] = True
    cur[P.marker_disk(cur.shape, cfg)] = True
    a = P.mask_without_marker(prev, cfg).astype(float)
    b = P.mask_without_marker(cur, cfg).astype(float)
    assert P.estimate_shift(a, b) == (2.0, -3.0)


def test_perception_config_round_trip():
    cfg = _cfg((12.5, 7.0), 1.2, radius=5.0)
    again = P.PerceptionConfig.from_dict(cfg.to_dict())
    assert again == cfg
    legacy = P.PerceptionConfig.from_dict({k: v for k, v in cfg.to_dict().items()
                                           if k != "kart_marker_radius_px"})
    assert legacy.kart_marker_radius_px == P.DEFAULT_MARKER_RADIUS_PX
