"""CLI: import a user-captured track outline image as kartbot/maps/NAME.json.

Only images the user captured themselves. No game files are read. Source images are not
committed; the JSON records the image sha256.

Example (white outline stroke over a photo):
    python -m kartbot.import_map shot.png --name village --length-m 1000 --mode white \
        --width-m 14 --debug-png out/village_debug.png --out out/village.json

Exit codes: 0 ok, 2 import refused (MapImportError), 3 output exists without --force.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kartbot.mapimport import MapImportError, import_map, save_debug_png
from kartbot.tracks import MAPS_DIR


def _ints(text: str, n: int, what: str) -> tuple:
    parts = [p for p in text.replace(" ", "").split(",") if p != ""]
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{what}: {exc}") from exc
    if len(vals) != n:
        raise argparse.ArgumentTypeError(f"{what} needs {n} comma-separated numbers")
    return vals


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Import a track outline image as a sim track.")
    ap.add_argument("image", type=Path, help="screenshot the user captured")
    ap.add_argument("--name", required=True, help="track name: letters, digits, _ and -")
    ap.add_argument("--length-m", type=float, required=True,
                    help="lap length in metres (user-supplied scale)")
    ap.add_argument("--mode", default="brightness", choices=["brightness", "color", "white"])
    ap.add_argument("--threshold", type=float, default=None,
                    help="brightness: 0-1 (Otsu if omitted); white: min channel (default 0.85)")
    ap.add_argument("--invert", action="store_true", help="road is the darker region")
    ap.add_argument("--road-color", type=lambda s: _ints(s, 3, "--road-color"), default=None,
                    help="R,G,B 0-255 for --mode color")
    ap.add_argument("--tol", type=float, default=0.15,
                    help="color: RGB distance (0-1 units); white: max channel spread")
    ap.add_argument("--crop", type=lambda s: _ints(s, 4, "--crop"), default=None,
                    help="x0,y0,x1,y1 in original image pixels (end exclusive)")
    ap.add_argument("--width-m", type=float, default=None,
                    help="road width in metres; required for a thin stroke centreline")
    ap.add_argument("--clockwise", action="store_true",
                    help="mirror x so a clockwise map runs counter-clockwise (left/right swap)")
    ap.add_argument("--start", type=lambda s: _ints(s, 2, "--start"), default=None,
                    help="x,y in original pixels of the start/finish line (default: topmost)")
    ap.add_argument("--boost", type=lambda s: _ints(s, 4, "--boost"), action="append",
                    default=None, help="x0,y0,x1,y1 boost pad (repeatable); shorter arc is used")
    ap.add_argument("--allow-crossing", action="store_true",
                    help="accept an overpass: the outline crosses itself at straight junctions "
                         "(one enclosed region per pass pair, plus one). Writes format /2.")
    ap.add_argument("--outline-csv", type=Path, default=None,
                    help="ordered x,y pixel CSV used instead of the mask (needs --width-m)")
    ap.add_argument("--max-side", type=int, default=600)
    ap.add_argument("--close-px", type=int, default=2)
    ap.add_argument("--open-px", type=int, default=1)
    ap.add_argument("--min-hole-frac", type=float, default=0.002)
    ap.add_argument("--out", type=Path, default=None,
                    help="output JSON (default kartbot/maps/NAME.json)")
    ap.add_argument("--debug-png", type=Path, default=None,
                    help="overlay PNG (default NAME_debug.png next to --out)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output JSON")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = args.out or (MAPS_DIR / f"{args.name}.json")
    debug_path = args.debug_png or out.with_name(f"{args.name}_debug.png")
    if out.exists() and not args.force:
        print(f"error: {out} exists; pass --force to overwrite", file=sys.stderr)
        return 3

    try:
        track_json, info = import_map(
            args.image, args.name, args.length_m,
            mode=args.mode, threshold=args.threshold, invert=args.invert,
            road_color=args.road_color, tol=args.tol, crop=args.crop,
            width_m=args.width_m, clockwise=args.clockwise, start=args.start,
            boosts=args.boost or (), outline_csv=args.outline_csv, max_side=args.max_side,
            close_px=args.close_px, open_px=args.open_px, min_hole_frac=args.min_hole_frac,
            allow_crossing=args.allow_crossing)
    except MapImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        partial = exc.debug_info or {}
        if partial.get("img") is not None:
            save_debug_png(partial["img"], partial, debug_path)
            print(f"debug overlay: {debug_path}", file=sys.stderr)
        return 2

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(track_json, indent=1) + "\n")
    save_debug_png(info["img"], info, debug_path)
    for w in track_json["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {out} ({len(track_json['control_points'])} control points, "
          f"length {info['length_m_actual']:.1f} m, width {track_json['width']:.2f} m "
          f"[{info['width_source']}])")
    print(f"debug overlay: {debug_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
