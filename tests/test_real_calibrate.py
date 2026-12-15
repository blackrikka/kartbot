"""Tests for kartbot/real/calibrate.py and overlay.py on synthetic images. UNTESTED against the
real game: no screen, no GUI, no keyboard."""

import json
from pathlib import Path

import numpy as np
import pytest

from kartbot.real import calibrate as C
from kartbot.real.overlay import render_overlay
from kartbot.real.perception import (
    PerceptionConfig,
    frame_signals,
    obs_from_frame,
    road_mask_from_rgb,
)
from kartbot.tracks import get_track
from kartbot.types import Action
from test_perception import PPM, ROAD_RGB, _pose, rasterise, world_to_px


def _upward_pose(track):
    """A centreline point where the track points most nearly straight up the image."""
    ss = np.linspace(0.0, 1.0, 400, endpoint=False)
    s = max(ss, key=lambda x: track.tangent_at(x)[1])
    pos, heading = _pose(track, s, 0.0, 0.0)
    return pos, heading


def _iou(a, b):
    return float((a & b).sum()) / float((a | b).sum())


def test_suggest_hsv_gives_mask_iou_above_0p9_on_oval():
    track = get_track("oval")
    img, x0, y1 = rasterise(track)
    pos, heading = _upward_pose(track)
    origin = world_to_px(pos, x0, y1)
    lo, hi = C.suggest_hsv(img, origin, PPM, heading)
    truth = (img == np.array(ROAD_RGB, dtype=np.uint8)).all(axis=-1)
    mask = road_mask_from_rgb(img, lo, hi)
    assert _iou(mask, truth) > 0.9


def test_no_gui_calibration_writes_overlay_and_merges_config(tmp_path):
    track = get_track("oval")
    img, x0, y1 = rasterise(track)
    pos, heading = _upward_pose(track)
    origin = world_to_px(pos, x0, y1)
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "_comment": "keep me",
        "capture": {"monitor": {"left": 1, "top": 2, "width": 3, "height": 4}},
        "perception": {"hsv_road_lo": [0, 0, 0.1], "hsv_road_hi": [1, 1, 1],
                       "kart_px": [0, 0], "px_per_m": 1.0},
    }))
    # road is 14 m wide (edges at +-7 m), so the width across it is 14 * PPM pixels
    res = C.calibrate_no_gui(img, kart_px=origin, width_px=14 * PPM, track_width_m=14.0,
                             out_prefix=tmp_path / "cal", config_path=cfg_path,
                             heading_rad=heading, stamp="TEST")
    assert Path(res["overlay"]).exists() and Path(res["overlay"]).stat().st_size > 1000
    assert res["perception"]["px_per_m"] == pytest.approx(PPM)
    assert res["backup"] and Path(res["backup"]).exists()
    merged = json.loads(cfg_path.read_text())
    assert merged["_comment"] == "keep me"                     # comments survive
    assert merged["capture"]["monitor"]["width"] == 3          # other sections survive
    perc = PerceptionConfig.from_dict(merged["perception"])
    truth = (img == np.array(ROAD_RGB, dtype=np.uint8)).all(axis=-1)
    mask = road_mask_from_rgb(img, perc.hsv_road_lo, perc.hsv_road_hi)
    assert _iou(mask, truth) > 0.9
    obs = obs_from_frame(img, perc, speed=0.0)
    assert obs.rays.max() > 0.0                 # the kart marker does not blind the rays
    assert abs(obs.lateral_offset) < 0.2        # the kart sits near the centreline


def test_calibration_argument_checks(tmp_path):
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        C.calibrate_no_gui(img, kart_px=(10, 10), out_prefix=tmp_path / "x")
    with pytest.raises(ValueError):
        C.calibrate_no_gui(img, kart_px=(10, 10), width_px=10, known_length_px=10,
                           known_length_m=2, out_prefix=tmp_path / "x")
    with pytest.raises(ValueError):
        C.px_per_m_from_width(0)


def test_merge_config_creates_file_without_backup(tmp_path):
    p = tmp_path / "new.json"
    path, backup = C.merge_config(p, {"perception": {"px_per_m": 2.0}}, stamp="T")
    assert backup is None
    assert json.loads(path.read_text()) == {"perception": {"px_per_m": 2.0}}


def test_render_overlay_is_an_rgb_image_with_four_panels():
    track = get_track("oval")
    img, x0, y1 = rasterise(track)
    pos, heading = _upward_pose(track)
    cfg = PerceptionConfig(hsv_road_lo=(0.0, 0.0, 0.25), hsv_road_hi=(360.0, 0.2, 0.8),
                           kart_px=world_to_px(pos, x0, y1), px_per_m=PPM,
                           kart_heading_rad=heading)
    mask = road_mask_from_rgb(img, cfg.hsv_road_lo, cfg.hsv_road_hi)
    obs = obs_from_frame(img, cfg, speed=3.0, mask=mask)
    out = render_overlay(img, cfg, mask, obs, Action(steer=0.2, throttle=1.0), {"up", "left"})
    assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8
    assert out.shape[0] > 200 and out.shape[1] > 200
    on_road, frac = frame_signals(mask, cfg)
    assert on_road and 0 < frac < 1
