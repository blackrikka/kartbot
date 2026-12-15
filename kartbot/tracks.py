"""Track registry. TRAIN_TRACKS are used for training; HELDOUT_TRACKS only for evaluation.

Imported maps live as kartbot/maps/NAME.json (format "kartbot-track/1", written by
kartbot.import_map). get_track(name) checks the built-ins first, then MAPS_DIR.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from kartbot.track import Track

TRAIN_TRACKS = ["oval", "kidney", "chicane"]
HELDOUT_TRACKS = ["hairpin", "snake"]
ALL_TRACKS = TRAIN_TRACKS + HELDOUT_TRACKS

MAPS_DIR = Path(__file__).resolve().parent / "maps"
MAP_FORMAT = "kartbot-track/1"
MAP_FORMAT_CROSSING = "kartbot-track/2"   # adds crossing / bridges_frac / crossings keys
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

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


def map_tracks() -> list[str]:
    """Sorted names of imported maps (JSON stems in MAPS_DIR). Scanned on each call."""
    if not MAPS_DIR.is_dir():
        return []
    return sorted(p.stem for p in MAPS_DIR.glob("*.json") if _NAME_RE.match(p.stem))


def load_track_json(path) -> Track:
    """Build a Track from an imported map file. Boost pads are stored as arc fractions."""
    path = Path(path)
    data = json.loads(path.read_text())
    fmt = data.get("format")
    if fmt not in (MAP_FORMAT, MAP_FORMAT_CROSSING):
        raise ValueError(f"{path}: expected format {MAP_FORMAT!r} or "
                         f"{MAP_FORMAT_CROSSING!r}, got {fmt!r}")
    crossing = "forbid"
    bridges = None
    if fmt == MAP_FORMAT_CROSSING and data.get("crossing", "forbid") != "forbid":
        if data["crossing"] != "overpass":
            raise ValueError(f"{path}: unknown crossing mode {data['crossing']!r}")
        crossing = "overpass"
        bridges = [float(f) for f in data.get("bridges_frac", [])]
    cp = np.asarray(data["control_points"], dtype=float)
    track = Track(name=path.stem, control_points=cp, width=float(data["width"]),
                  crossing=crossing, bridges=bridges)
    track.boost_pads = [(float(a) * track.length, float(b) * track.length)
                        for a, b in data.get("boost_pads_frac", [])]
    return track


def get_track(name: str) -> Track:
    if name in _SPECS:
        make_pts, pads = _SPECS[name]
        track = Track(name=name, control_points=make_pts())
        track.boost_pads = [(a * track.length, b * track.length) for a, b in pads]
        return track
    if _NAME_RE.match(name) and (MAPS_DIR / f"{name}.json").is_file():
        return load_track_json(MAPS_DIR / f"{name}.json")
    raise KeyError(f"unknown track {name!r}; built-in: {ALL_TRACKS}; "
                   f"imported maps in {MAPS_DIR}: {map_tracks()}")


_SPEC_GROUPS = {
    "default": lambda: list(ALL_TRACKS),
    "all5": lambda: list(ALL_TRACKS),
    "train": lambda: list(TRAIN_TRACKS),
    "heldout": lambda: list(HELDOUT_TRACKS),
    "maps": lambda: _need_maps(),
    "everything": lambda: list(ALL_TRACKS) + [m for m in map_tracks() if m not in ALL_TRACKS],
}


def _need_maps() -> list[str]:
    names = map_tracks()
    if not names:
        raise ValueError(f"no imported maps found in {MAPS_DIR}")
    return names


def resolve_tracks(spec: str) -> list[str]:
    """Track names for a CLI spec: a group (default, all5, train, heldout, maps, everything)
    or a comma-separated list of built-in or imported names."""
    spec = (spec or "").strip()
    if spec in _SPEC_GROUPS:
        return _SPEC_GROUPS[spec]()
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names:
        raise ValueError("empty track spec")
    known = set(ALL_TRACKS) | set(map_tracks())
    unknown = [n for n in names if n not in known]
    if unknown:
        raise KeyError(f"unknown track(s) {unknown}; known: {sorted(known)}; groups: "
                       f"{sorted(_SPEC_GROUPS)}")
    out: list[str] = []
    for n in names:
        if n not in out:
            out.append(n)
    return out
