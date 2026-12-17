"""Writers for the calibration outputs: report JSON and Markdown, the calibrated track JSON, the
params override and its loader. Writes only where the caller points (plus --install into the maps
directory, guarded). Never edits kartbot/tech/params.py, kartbot/physics.py, the tracks registry,
kartbot/maps/village_elevated_rush.json, models/ or results/. See docs/RECORD_PLAN.md section 5.2.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CALIB_FORMAT = "kartbot-calib/1"
PARAMS_OVERRIDE_FORMAT = "kartbot-params-override/1"
TRACK_FORMAT = "kartbot-track/2"
ASSUMED_WIDTH_M = 14.0       # the source map width; still ASSUMED unless the user supplies it


class WriterError(ValueError):
    """An output was refused (existing file, source path, not identifiable quantity)."""


def _json_default(obj):
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def clean_json(obj):
    """Replace NaN and infinities with None so the output is strict JSON."""
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _dump(obj) -> str:
    return json.dumps(clean_json(obj), indent=2, default=_json_default, allow_nan=False) + "\n"


def write_report_json(report: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump(report), encoding="utf-8")
    return path


def report_sha256(report: dict) -> str:
    return hashlib.sha256(_dump(report).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ markdown
def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def write_report_md(report: dict, path) -> Path:
    """Table: quantity | value | +-1 sigma | 95 percent CI | n | status; then warnings and the
    UNVERIFIED list (plan section 5.1)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Calibration report ({report.get('format', CALIB_FORMAT)})", ""]
    anc = report.get("anchor", {})
    lines.append(f"Anchor: **{anc.get('kind')}** (value {_fmt(anc.get('value'))}, "
                 f"m/px {_fmt(anc.get('m_per_px'))}). {anc.get('note', '')}")
    lines.append("")
    lines.append("| quantity | value | +-1 sigma | 95 percent CI | n | status |")
    lines.append("|---|---|---|---|---|---|")
    for key, q in report.get("quantities", {}).items():
        metres = q.get("metres") or {}
        if metres.get("value") is not None:
            val = f"{_fmt(metres['value'])} {metres.get('unit', '')}"
            sig = _fmt(metres.get("sigma"))
            ci = _fmt(metres.get("ci95"))
        else:
            val = "-" if q.get("value") is None else f"{_fmt(q['value'])} {q.get('unit', '')}"
            sig = _fmt(q.get("sigma"))
            ci = _fmt(q.get("ci95"))
        status = q.get("status", "")
        if q.get("reason"):
            status += f" ({q['reason']})"
        lines.append(f"| {key} | {val} | {sig} | {ci} | {q.get('n', 0)} | {status} |")
    lines.append("")
    if report.get("warnings"):
        lines.append("## Warnings")
        lines.extend(f"- {w}" for w in report["warnings"])
        lines.append("")
    lines.append("## UNVERIFIED")
    lines.extend(f"- {u}" for u in report.get("unverified", []))
    lines.append("")
    ctx = report.get("context", {})
    if ctx:
        lines.append(f"Context (not used in fitting): {ctx.get('note', '')} "
                     f"leaderboard 2-lap {ctx.get('leaderboard_2lap_s')} s.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------ calibrated track
def _lap_length_m(report: dict) -> tuple[float, float]:
    q = report.get("quantities", {}).get("lap_length", {})
    m = q.get("metres") or {}
    if q.get("status") != "ok" or m.get("value") is None:
        raise WriterError("lap length in metres is not identified (status "
                          f"{q.get('status')}): cannot write a calibrated track")
    sigma = m.get("sigma") or 0.0
    return float(m["value"]), float(sigma)


def _track_length(data: dict, name: str) -> float:
    from kartbot.track import Track
    cp = np.asarray(data["control_points"], dtype=float)
    crossing = "overpass" if data.get("crossing", "forbid") == "overpass" else "forbid"
    bridges = [float(f) for f in data.get("bridges_frac", [])] if crossing == "overpass" else None
    return float(Track(name=name, control_points=cp, width=float(data["width"]),
                       crossing=crossing, bridges=bridges).length)


def write_calibrated_track(src_path, report: dict, out_path, *, width_m: float | None = None,
                           use_minimap_width: bool = False, force: bool = False) -> Path:
    """Rescale the source map's control points so its length equals the measured lap length.

    The source is read only. Refuses when the output resolves to the source, and when the output
    exists and force is False. The output keeps the screenshot geometry (only the scale changes),
    the crossing, bridges and boost pads (as arc fractions). Width: --width-m, else the minimap
    width times the anchor when requested, else the source width (ASSUMED, 14 m)."""
    src = Path(src_path)
    out = Path(out_path)
    if out.resolve() == src.resolve():
        raise WriterError(f"refusing to write onto the source map {src}")
    if out.exists() and not force:
        raise WriterError(f"{out} exists; pass --force to overwrite")
    target_m, sigma_m = _lap_length_m(report)
    data = json.loads(src.read_text(encoding="utf-8"))
    if data.get("format") not in ("kartbot-track/1", TRACK_FORMAT):
        raise WriterError(f"{src}: unsupported track format {data.get('format')!r}")
    name = src.stem
    L0 = _track_length(data, name)
    if L0 <= 0:
        raise WriterError("source track has zero length")
    k = target_m / L0
    cp = np.asarray(data["control_points"], dtype=float) * k
    data2 = dict(data)
    for _ in range(2):   # one correction pass: the track is rebuilt from the scaled points
        tmp = dict(data2)
        tmp["control_points"] = cp.tolist()
        L1 = _track_length(tmp, name)
        k2 = target_m / L1
        if abs(k2 - 1.0) < 1e-6:
            break
        cp = cp * k2
        k *= k2
    tmp["control_points"] = cp.tolist()
    L_final = _track_length(tmp, name)
    if abs(L_final / target_m - 1.0) > 1e-3:
        raise WriterError(f"could not match the target length (got {L_final:.3f} m, target {target_m:.3f} m)")

    anc = report.get("anchor", {})
    if width_m is not None:
        width, width_src = float(width_m), "argument (--width-m)"
    elif use_minimap_width:
        mw = report.get("quantities", {}).get("minimap_width", {})
        if mw.get("value") is not None and anc.get("m_per_px"):
            width, width_src = float(mw["value"]) * float(anc["m_per_px"]), "minimap width (px x m/px)"
        else:
            width, width_src = float(data["width"]), "source width (ASSUMED)"
    else:
        width, width_src = float(data["width"]), "source width (ASSUMED)"

    result = dict(data)
    result["name"] = f"{name}_calibrated"
    result["width"] = width
    result["control_points"] = cp.tolist()
    result["notes"] = (f"calibrated from {report.get('format', CALIB_FORMAT)}; length rescaled to "
                       f"{target_m:.2f} m (sigma {sigma_m:.2f} m); width ASSUMED unless stated")
    result["calibration"] = {
        "report_sha256": report_sha256(report),
        "scale_factor": float(k),
        "anchor": anc,
        "lap_length_m": target_m,
        "sigma_m": sigma_m,
        "width_source": width_src,
        "source_map": name,
        "length_check_rel": float(L_final / target_m - 1.0),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean_json(result), indent=1) + "\n", encoding="utf-8")
    return out


def install_calibrated_track(out_json, maps_dir, *, force: bool = False) -> Path:
    """Copy a calibrated track into kartbot/maps as NAME.json. Refuses if it exists (even with
    --force: a registry track is never silently replaced). The caller warns that the track joins
    the maps/everything groups."""
    src = Path(out_json)
    dst = Path(maps_dir) / src.name
    if dst.exists():
        raise WriterError(f"{dst} already exists; refusing to install over it")
    if src.resolve() == dst.resolve():
        raise WriterError("source and install target are the same file")
    dst.write_bytes(src.read_bytes())
    return dst


# ------------------------------------------------------------- params override
SHARED_FIELDS = ("vmax", "accel", "drag", "yaw_max", "boost_vmax", "boost_duration")


def write_params_override(report: dict, path) -> Path:
    """Only fields with status ok are written. Metre values come from the report's metres block
    where a speed or accel is involved. drift_yaw_mult goes to legacy_only (legacy 1.5 and tech
    0.35 mean different things). Nothing loads it by default."""
    q = report.get("quantities", {})
    fields, sigma, not_mapped = {}, {}, []

    def ok(key):
        return q.get(key, {}).get("status") == "ok"

    if ok("vmax") and q["vmax"].get("metres"):
        fields["vmax"] = q["vmax"]["metres"]["value"]
        sigma["vmax"] = q["vmax"]["metres"].get("sigma")
    if ok("launch") and q["launch"].get("metres"):
        fields["accel"] = q["launch"]["metres"]["value"]
        sigma["accel"] = q["launch"]["metres"].get("sigma")
    if ok("drag"):
        fields["drag"] = q["drag"]["value"]
        sigma["drag"] = q["drag"].get("sigma")
    if ok("yaw_max"):
        fields["yaw_max"] = q["yaw_max"]["value"]
        sigma["yaw_max"] = q["yaw_max"].get("sigma")
    if ok("boost_plateau_ratio") and "vmax" in fields:
        fields["boost_vmax"] = q["boost_plateau_ratio"]["value"] * fields["vmax"]
        sigma["boost_vmax"] = None
    if ok("boost_duration"):
        fields["boost_duration"] = q["boost_duration"]["value"]
        sigma["boost_duration"] = q["boost_duration"].get("sigma")
    legacy = {}
    if ok("drift_yaw_ratio"):
        legacy["drift_yaw_mult"] = q["drift_yaw_ratio"]["value"]
    for key in ("drift_dvdt", "key_lag_s", "minimap_width", "yaw_vs_speed", "lap_times"):
        not_mapped.append(key)
    out = {
        "format": PARAMS_OVERRIDE_FORMAT,
        "source_report_sha256": report_sha256(report),
        "fields": fields,
        "sigma": sigma,
        "legacy_only": legacy,
        "not_mapped": not_mapped,
        "note": ("Calibration override for the simulator. Not applied anywhere by default; only "
                 "kartbot.calib.simcheck reads it, with an explicit flag. Unvalidated against the "
                 "real game."),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump(out), encoding="utf-8")
    return path


def load_override(path, base):
    """Return dataclasses.replace(base, **fields). Field names are checked against base."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != PARAMS_OVERRIDE_FORMAT:
        raise WriterError(f"{path}: expected format {PARAMS_OVERRIDE_FORMAT!r}")
    names = {f.name for f in dataclasses.fields(base)}
    fields = data.get("fields", {})
    unknown = sorted(set(fields) - names)
    if unknown:
        raise WriterError(f"{path}: fields not in {type(base).__name__}: {unknown}")
    return dataclasses.replace(base, **{k: float(v) for k, v in fields.items()})
