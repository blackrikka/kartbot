import numpy as np
import pytest

from kartbot.track import Track
from kartbot.tracks import ALL_TRACKS, HELDOUT_TRACKS, TRAIN_TRACKS, get_track


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _count_crossings(P, Q=None):
    """Count proper intersections between polyline P (closed) and Q (closed).

    With Q=None, checks P against itself, ignoring adjacent segments.
    """
    same = Q is None
    if same:
        Q = P
    Pb = np.roll(P, -1, axis=0)
    Qa, Qb = Q, np.roll(Q, -1, axis=0)
    kq = len(Q)
    total = 0
    for i in range(len(P)):
        a, b = P[i], Pb[i]
        d1 = _cross2(b - a, Qa - a)
        d2 = _cross2(b - a, Qb - a)
        d3 = _cross2(Qb - Qa, a - Qa)
        d4 = _cross2(Qb - Qa, b - Qa)
        hit = (d1 * d2 < 0) & (d3 * d4 < 0)
        if same:
            hit[[(i - 1) % kq, i, (i + 1) % kq]] = False
        total += int(hit.sum())
    return total


@pytest.fixture(scope="module")
def oval():
    return get_track("oval")


def test_registry_lists():
    assert TRAIN_TRACKS == ["oval", "kidney", "chicane"]
    assert HELDOUT_TRACKS == ["hairpin", "snake"]
    assert ALL_TRACKS == TRAIN_TRACKS + HELDOUT_TRACKS


def test_unknown_track_raises():
    with pytest.raises(KeyError):
        get_track("nope")


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_registry_tracks_valid(name):
    tr = get_track(name)
    assert isinstance(tr, Track)
    assert 400.0 <= tr.length <= 1200.0
    assert 1 <= len(tr.boost_pads) <= 2
    for a, b in tr.boost_pads:
        assert 0.0 <= a < b <= tr.length


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_length_matches_control_polygon_perimeter(name):
    tr = get_track(name)
    cp = tr.control_points
    perim = np.hypot(*np.diff(np.vstack([cp, cp[:1]]), axis=0).T).sum()
    assert abs(tr.length - perim) / perim < 0.02


@pytest.mark.parametrize("name", ALL_TRACKS)
def test_no_self_intersection(name):
    tr = get_track(name)
    assert _count_crossings(tr.left_edge) == 0
    assert _count_crossings(tr.right_edge) == 0
    assert _count_crossings(tr.left_edge, tr.right_edge) == 0


def test_edges_at_half_width(oval):
    c = oval.centerline
    np.testing.assert_allclose(np.linalg.norm(oval.left_edge - c, axis=1), oval.width / 2, atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(oval.right_edge - c, axis=1), oval.width / 2, atol=1e-9)


def test_tangents_unit_and_left_normal(oval):
    np.testing.assert_allclose(np.linalg.norm(oval.tangents, axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(np.sum(oval.tangents * oval.normals, axis=1), 0.0, atol=1e-9)


def test_project_centreline_point_has_zero_lateral(oval):
    for i in range(0, oval.n_points, 37):
        idx, s, lat = oval.project(oval.centerline[i])
        assert idx == i
        assert abs(lat) < 1e-6
        assert abs(s - oval.s[i]) < 1e-6


def test_project_with_hint_matches_global(oval):
    p = oval.centerline[100] + 2.0 * oval.normals[100]
    idx_g, s_g, lat_g = oval.project(p)
    idx_h, s_h, lat_h = oval.project(p, hint_idx=95)
    assert idx_g == idx_h
    assert abs(lat_g - 2.0) < 1e-6 and abs(lat_h - 2.0) < 1e-6
    assert abs(s_g - s_h) < 1e-9


def test_project_signed_lateral_left_positive(oval):
    p = oval.point_at(50.0) + 3.0 * np.array([-oval.tangent_at(50.0)[1], oval.tangent_at(50.0)[0]])
    _, _, lat = oval.project(p)
    assert abs(lat - 3.0) < 0.05


def test_raycast_perpendicular_hits_edges(oval):
    for s in (30.0, 200.0, 350.0):
        origin = oval.point_at(s)
        t = oval.tangent_at(s)
        base = np.arctan2(t[1], t[0])
        d = oval.raycast(origin, np.array([base + np.pi / 2, base - np.pi / 2]))
        np.testing.assert_allclose(d, oval.width / 2, atol=0.5)


def test_raycast_capped_at_ray_max(oval):
    # Far outside the track no edge is in reach.
    d = oval.raycast(np.array([1e4, 1e4]), np.array([0.0, 1.0]))
    np.testing.assert_allclose(d, 50.0)


def test_point_and_tangent_at_wrap(oval):
    np.testing.assert_allclose(oval.point_at(oval.length + 5.0), oval.point_at(5.0), atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(oval.tangent_at(123.4)), 1.0, atol=1e-9)
