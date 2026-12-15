"""Map importer tests on SYNTHETIC images only (rings, figure-8s, a photo-like background)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from kartbot import mapimport as M
from kartbot.import_map import main as cli_main
from kartbot.track import Track
from synth import draw_polyline, ellipse_pts, lemniscate_pts, ring_image, write_rgb

ELLIPSE = (130.0, 100.0, 80.0, 50.0)   # cx, cy, a, b in px
SHAPE = (200, 260)


def ramanujan(a, b):
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


# ---------------------------------------------------------------- task 1: masks and topology
def test_ellipse_annulus_has_one_hole(ring_png):
    _, road = ring_png
    assert len(M.count_holes(road)) == 1


def test_c_shape_has_no_hole():
    h, w = SHAPE
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - 130) / 80.0, (yy - 100) / 50.0)
    ring = (r <= 1.0) & (r >= 0.9)
    ring[90:110, 130:] = False  # open the ring on the right: a C, not a loop
    assert M.count_holes(M.clean_mask(ring)) == []


def test_figure_eight_has_two_holes():
    fig8 = draw_polyline(SHAPE, lemniscate_pts(130, 100, 100, 55), radius=4.0)
    assert len(M.count_holes(M.clean_mask(fig8))) == 2


def test_tiny_hole_inside_road_is_filled_by_cleaning(ring_png):
    _, road = ring_png
    dirty = road.copy()
    dirty[99:102, 209:212] = False             # 3x3 dark speck inside the road stroke
    assert len(M.count_holes(dirty)) == 2      # the speck itself counts as a hole before cleaning
    cleaned = M.clean_mask(dirty, close_px=0, open_px=0)
    assert len(M.count_holes(cleaned)) == 1


def test_otsu_and_road_mask_modes(ring_png):
    path, road = ring_png
    img = M.load_image(path)
    got = M.road_mask(img, mode="brightness")
    assert (got & road).sum() / road.sum() > 0.98
    assert got.sum() <= road.sum() * 1.05
    white = M.road_mask(img, mode="color", road_color=(255, 255, 255), tol=0.2)
    assert (white == got).mean() > 0.99
    cropped = M.road_mask(img, mode="brightness", crop=(0, 0, 130, 200))
    assert not cropped[:, 130:].any()


def test_load_image_downscales_to_max_side(tmp_path):
    rgb = np.zeros((900, 1200, 3))
    p = write_rgb(tmp_path / "big.png", rgb)
    img = M.load_image(p, max_side=600)
    assert max(img.shape[:2]) <= 600
    assert img.min() >= 0.0 and img.max() <= 1.0


# ---------------------------------------------------------------- task 2: skeleton and loop
def test_ring_loop_perimeter_within_3_percent(ring_png):
    _, road = ring_png
    skel = M.prune_spurs(M.skeletonize(M.clean_mask(road)))
    pts = M.order_loop(skel)
    smooth = M.smooth_resample(pts, window=5, spacing=1.0)
    perim = np.hypot(*np.diff(np.vstack([smooth, smooth[:1]]), axis=0).T).sum()
    assert perim == pytest.approx(ramanujan(80.0, 50.0), rel=0.03)


def test_short_stub_is_pruned_and_loop_still_orders(tmp_path):
    cx, cy, a, b = ELLIPSE
    stub = np.array([[cx + a, cy], [cx + a + 14, cy]])
    pts = np.vstack([ellipse_pts(cx, cy, a, b), stub])
    road = draw_polyline(SHAPE, pts, radius=4.0, closed=False)
    road |= draw_polyline(SHAPE, ellipse_pts(cx, cy, a, b), radius=4.0)
    skel = M.skeletonize(M.clean_mask(road))
    pruned = M.prune_spurs(skel)
    assert pruned.sum() < skel.sum()
    loop = M.order_loop(pruned)
    assert len(loop) > 0.9 * pruned.sum()


def test_crossing_skeleton_raises_crosses_itself():
    skel = np.zeros(SHAPE, dtype=bool)
    cx, cy, a, b = ELLIPSE
    skel |= draw_polyline(SHAPE, ellipse_pts(cx, cy, a, b), 0.5)
    skel[int(cy), int(cx - a):int(cx + a)] = True  # a chord: a four-way junction
    with pytest.raises(M.MapImportError, match="crosses itself"):
        M.order_loop(skel)


def test_open_curve_is_refused():
    skel = np.zeros(SHAPE, dtype=bool)
    skel[100, 40:200] = True
    with pytest.raises(M.MapImportError, match="open|close"):
        M.order_loop(skel)


# ---------------------------------------------------------------- task 3: geometry and import
def test_import_ring_length_width_and_orientation(ring_png):
    path, _ = ring_png
    tj, _ = M.import_map(path, "ring_test", 1000.0)
    tr = Track(name="t", control_points=np.asarray(tj["control_points"]), width=tj["width"])
    assert tr.length == pytest.approx(1000.0, rel=0.02)
    # road half width is 4 px; expected full width in metres from the image's own scale
    px_len = ramanujan(80.0, 50.0)
    expected_width = 2 * 4.0 * 1000.0 / px_len
    assert tj["width"] == pytest.approx(expected_width, rel=0.15)
    # always counter-clockwise (positive signed area)
    cp = np.asarray(tj["control_points"])
    area = 0.5 * np.sum(cp[:, 0] * np.roll(cp[:, 1], -1) - np.roll(cp[:, 0], -1) * cp[:, 1])
    assert area > 0
    assert tj["format"] == "kartbot-track/1"
    assert tj["source"]["sha256"] and len(tj["source"]["sha256"]) == 64


def test_stroke_centreline_follows_outline_with_given_width(tmp_path):
    # thin 6 px stroke is the track centreline; --width-m must be used, not the stroke thickness
    path, _ = ring_image(tmp_path / "stroke.png", radius=3.0)
    tj, info = M.import_map(path, "stroke_test", 1000.0, width_m=14.0)
    assert tj["width"] == pytest.approx(14.0)
    m = info["m_per_px"]
    true_world = ellipse_pts(*ELLIPSE[:2], ELLIPSE[2], ELLIPSE[3])
    true_world = np.column_stack([true_world[:, 0] * m, -true_world[:, 1] * m])
    cen = info["track"].centerline
    d = np.sqrt(((cen[:, None, :] - true_world[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert d.max() < 2.5 * m          # within ~2.5 px of the drawn stroke
    assert np.median(d) < 1.0 * m


def test_kidney_shape_imports(tmp_path):
    th = np.linspace(0.0, 2 * np.pi, 400, endpoint=False)
    r = 90.0 + 20.0 * np.cos(th) - 25.0 * np.exp(-(((th - np.pi / 2) / 0.45) ** 2))
    pts = np.column_stack([130 + 0.9 * r * np.cos(th), 100 + 0.9 * r * np.sin(th)])
    road = draw_polyline((260, 300), pts, radius=4.0)
    rgb = np.full(road.shape + (3,), 0.1)
    rgb[road] = 1.0
    p = write_rgb(tmp_path / "kidney.png", rgb)
    tj, info = M.import_map(p, "kidney_img", 800.0)
    assert tj["width"] > 0 and info["length_m_actual"] == pytest.approx(800.0, rel=0.02)


def test_figure_eight_is_refused_with_two_regions(tmp_path):
    road = draw_polyline(SHAPE, lemniscate_pts(130, 100, 100, 55), radius=4.0)
    rgb = np.full(SHAPE + (3,), 0.1)
    rgb[road] = 1.0
    p = write_rgb(tmp_path / "fig8.png", rgb)
    with pytest.raises(M.MapImportError) as exc:
        M.import_map(p, "fig8", 1000.0)
    msg = str(exc.value)
    assert "crosses itself or branches" in msg and "2 enclosed regions" in msg
    assert exc.value.debug_info["img"] is not None  # partial results for the debug PNG


def test_blank_image_reports_no_road_pixels(tmp_path):
    p = write_rgb(tmp_path / "blank.png", np.zeros(SHAPE + (3,)))
    with pytest.raises(M.MapImportError, match="no road pixels"):
        M.import_map(p, "blank", 1000.0)


def test_self_intersecting_centreline_is_refused():
    fig8 = lemniscate_pts(130, 100, 100, 55, n=200) * 2.0
    with pytest.raises(M.MapImportError, match="crosses itself"):
        M.validate_centerline(fig8, width=5.0)


def test_photo_like_background_with_clouds_and_dashes(tmp_path):
    # Synthetic stand-in for a thumbnail: noisy coloured background, white clouds and dashes,
    # and a 7 px white outline that is the centreline. Clouds and dashes are not connected.
    rng = np.random.default_rng(3)
    h, w = 220, 300
    rgb = rng.uniform(0.0, 0.6, size=(h, w, 3))
    rgb[:, :, 2] += 0.3
    rgb[20:40, 30:90] = 0.97           # cloud
    rgb[180:184, 200:260] = 0.99       # road dash
    rgb[60:70, 230:250] = 0.99         # sign
    stroke = draw_polyline((h, w), ellipse_pts(150, 110, 90, 60), radius=3.5)
    rgb[stroke] = 1.0
    p = write_rgb(tmp_path / "photo.png", np.clip(rgb, 0, 1))
    _, info = M.import_map(p, "photo_like", 900.0, mode="white", threshold=0.85,
                            tol=0.15, width_m=12.0, close_px=2)
    assert info["holes"] and len(info["holes"]) == 1
    cen = info["track"].centerline
    m = info["m_per_px"]
    true_world = ellipse_pts(150, 110, 90, 60)
    true_world = np.column_stack([true_world[:, 0] * m, -true_world[:, 1] * m])
    d = np.sqrt(((cen[:, None, :] - true_world[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert np.median(d) < 1.5 * m


# ---------------------------------------------------------------- task 4: CLI
def test_cli_writes_json_and_debug_png(ring_png, tmp_path):
    path, _ = ring_png
    out = tmp_path / "ring_cli.json"
    dbg = tmp_path / "ring_cli.png"
    code = cli_main([str(path), "--name", "ring_cli", "--length-m", "1000",
                     "--out", str(out), "--debug-png", str(dbg)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["format"] == "kartbot-track/1" and data["name"] == "ring_cli"
    assert dbg.stat().st_size > 0
    assert cli_main([str(path), "--name", "ring_cli", "--length-m", "1000",
                     "--out", str(out)]) == 3  # exists without --force
    assert cli_main([str(path), "--name", "ring_cli", "--length-m", "1000",
                     "--out", str(out), "--force"]) == 0


def test_cli_refusal_exit_code_and_debug_png(tmp_path):
    road = draw_polyline(SHAPE, lemniscate_pts(130, 100, 100, 55), radius=4.0)
    rgb = np.full(SHAPE + (3,), 0.1)
    rgb[road] = 1.0
    p = write_rgb(tmp_path / "fig8_cli.png", rgb)
    out = tmp_path / "fig8.json"
    dbg = tmp_path / "fig8.png"
    assert cli_main([str(p), "--name", "fig8", "--length-m", "1000", "--out", str(out),
                     "--debug-png", str(dbg)]) == 2
    assert not out.exists() and dbg.exists()


def test_start_boost_and_clockwise_options(ring_png):
    path, _ = ring_png
    cx, cy, a, _ = ELLIPSE
    start = (int(cx + a), int(cy))              # rightmost point of the ring, image pixels
    box = (int(cx), int(cy - 50), int(cx + 40), int(cy - 50))  # top arc, shorter way round
    tj, info = M.import_map(path, "opts_test", 1000.0, start=start, boosts=[box],
                            clockwise=True)
    assert tj["source"]["clockwise_mirrored"] is True
    cp = np.asarray(tj["control_points"])
    area = 0.5 * np.sum(cp[:, 0] * np.roll(cp[:, 1], -1) - np.roll(cp[:, 0], -1) * cp[:, 1])
    assert area > 0                              # still counter-clockwise after mirroring
    # start: first control point sits at the requested start (mirrored x, flipped y)
    m = info["m_per_px"]
    assert cp[0, 0] == pytest.approx(-start[0] * m, abs=2.5 * m)
    assert cp[0, 1] == pytest.approx(-start[1] * m, abs=2.5 * m)
    (a0, b0), = tj["boost_pads_frac"]
    assert 0.0 <= a0 < b0 <= 1.0 and 0.0 < (b0 - a0) < 0.25
