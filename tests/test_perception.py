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
from kartbot.types import N_RAYS, RAY_MAX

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
