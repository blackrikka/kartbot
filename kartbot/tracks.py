"""Track registry. TRAIN_TRACKS are used for training; HELDOUT_TRACKS only for evaluation."""

from __future__ import annotations

import numpy as np

from kartbot.track import Track

TRAIN_TRACKS = ["oval", "kidney", "chicane"]
HELDOUT_TRACKS = ["hairpin", "snake"]
ALL_TRACKS = TRAIN_TRACKS + HELDOUT_TRACKS

_N_SAMPLES = 240


def _polar(r_of_theta) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * np.pi, _N_SAMPLES, endpoint=False)
    r = r_of_theta(th)
    return np.column_stack([r * np.cos(th), r * np.sin(th)])


def _oval_pts() -> np.ndarray:
    th = np.linspace(0.0, 2.0 * np.pi, _N_SAMPLES, endpoint=False)
    return np.column_stack([100.0 * np.cos(th), 50.0 * np.sin(th)])


def _kidney_pts() -> np.ndarray:
    # Bean shape: circle with an inward dent on the far side.
    return _polar(lambda th: 90.0 + 20.0 * np.cos(th)
                  - 25.0 * np.exp(-(((th - np.pi / 2) / 0.45) ** 2)))


def _chicane_pts() -> np.ndarray:
    # Ellipse with a 3-lobe radial ripple that forces left/right switches.
    a, b = 110.0, 60.0

    def r(th):
        base = 1.0 / np.sqrt((np.cos(th) / a) ** 2 + (np.sin(th) / b) ** 2)
        return base * (1.0 + 0.08 * np.sin(3.0 * th))

    return _polar(r)


def _hairpin_pts() -> np.ndarray:
    # Stadium: two 200 m straights 20 m apart joined by tight 10 m-radius U-turns.
    straight, R, n_arc = 200.0, 10.0, 60
    bottom = np.column_stack([np.linspace(0.0, straight, 120), np.zeros(120)])
    th1 = np.linspace(-np.pi / 2, np.pi / 2, n_arc)
    cap_r = np.column_stack([straight + R * np.cos(th1), R + R * np.sin(th1)])
    top = np.column_stack([np.linspace(straight, 0.0, 120), np.full(120, 2 * R)])
    th2 = np.linspace(np.pi / 2, 3 * np.pi / 2, n_arc)
    cap_l = np.column_stack([R * np.cos(th2), R + R * np.sin(th2)])
    return np.vstack([bottom[:-1], cap_r[:-1], top[:-1], cap_l[:-1]])


def _snake_pts() -> np.ndarray:
    # Four-lobed star-shaped loop; tightest radius of curvature ~17 m.
    return _polar(lambda th: 100.0 + 25.0 * np.sin(4.0 * th))


# name -> (point generator, boost pads as fractions of track length)
_SPECS = {
    "oval": (_oval_pts, [(0.12, 0.20), (0.62, 0.70)]),
    "kidney": (_kidney_pts, [(0.30, 0.38)]),
    "chicane": (_chicane_pts, [(0.20, 0.27), (0.70, 0.77)]),
    "hairpin": (_hairpin_pts, [(0.10, 0.17), (0.60, 0.67)]),
    "snake": (_snake_pts, [(0.40, 0.48)]),
}


def get_track(name: str) -> Track:
    if name not in _SPECS:
        raise KeyError(f"unknown track {name!r}; known: {ALL_TRACKS}")
    make_pts, pads = _SPECS[name]
    track = Track(name=name, control_points=make_pts())
    track.boost_pads = [(a * track.length, b * track.length) for a, b in pads]
    return track
