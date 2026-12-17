"""Calibration fit: record logs in, calibration report out. Numbers only.

    python -m kartbot.real fit LOG_DIR [LOG_DIR ...] [--anchor sim-vmax|speedometer:KMH|lap-length:M]
           [--official-times 46.12,45.87] [--key-lag-s auto|FLOAT] [--out-dir runs]

Runs on Linux and Windows without mss or pynput. Never sends input, never touches a game, never
reads images and never falls back to the config's guessed px_per_m: a metre quantity without an
anchor is reported as needs_anchor. See docs/RECORD_PLAN.md sections 4-5.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kartbot.calib import estimators as E
from kartbot.calib import trajectory as T
from kartbot.calib.schema import load_record
from kartbot.calib.writers import (
    WriterError,
    install_calibrated_track,
    write_calibrated_track,
    write_params_override,
    write_report_json,
    write_report_md,
)

REPORT_FORMAT = "kartbot-calib/1"
SIM_VMAX = 30.0                      # the sim's vmax (m/s), used by the default anchor
SPEEDOMETER_M_PER_S_PER_KMH = 0.15   # plan 4.4: K = 0.15 m/s per game km/h
SPEEDOMETER_READING_REL = 0.05       # assumed reading error of the user's speedometer
LOOP_CLOSURE_REFUSE_PCT = T.CLOSURE_REFUSE_PCT

UNVERIFIED = [
    "Everything is UNVERIFIED against the real game. Synthetic logs only in the test suite.",
    "Rotating-minimap registration on synthetic renders had about 11 percent path error "
    "(one oval lap, rms over path length). Rotating mode results are therefore LOW-TRUST until "
    "verified on real screenshots.",
    "Static mode (icon centroid) is the robust path. Yaw and drift quantities from static logs are "
    "refused unless their confidence interval is narrow.",
    "The 5 percent loop-closure refusal is the safety net against a wrong rotating/static choice or "
    "a bad screenshot geometry.",
    "The absolute metre is not visible on screen. It comes only from the anchor you chose; the "
    "default (sim-vmax) matches the sim's 30 m/s top speed to your measured top speed.",
    "Road width is ASSUMED (14 m). The minimap stroke width is not the road width.",
    "F9 timing by hand is +-0.1 to 0.3 s. Use --official-times for exact lap times.",
    "Key-to-motion lag is estimated from the yaw response; the game's input latency is not measured.",
    "Drift quantities (yaw ratio, slip, speed change) are empirical; drift slip is not calibrated.",
    "The sim's 1:02.15 lap is not comparable with the 1:31.97 leaderboard time until simcheck runs "
    "with a calibrated track and override; even then it is a model estimate.",
]


@dataclass
class Anchor:
    kind: str                         # sim-vmax | speedometer | lap-length | none
    value: float | None
    m_per_px: float | None
    sigma_rel: float | None
    note: str

    def as_dict(self) -> dict:
        return {"kind": self.kind, "value": self.value, "m_per_px": self.m_per_px,
                "sigma_rel": self.sigma_rel, "note": self.note}


def parse_anchor(text: str) -> tuple[str, float | None]:
    text = (text or "sim-vmax").strip()
    if text == "sim-vmax":
        return "sim-vmax", None
    for prefix in ("speedometer:", "lap-length:"):
        if text.startswith(prefix):
            try:
                val = float(text[len(prefix):])
            except ValueError as exc:
                raise ValueError(f"--anchor {text!r}: the value must be a number") from exc
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"--anchor {text!r}: the value must be positive")
            return prefix[:-1], val
    raise ValueError("--anchor must be sim-vmax, speedometer:KMH or lap-length:M")


def make_anchor(kind: str, value: float | None, pool: E.Pool, lap_len_px: E.Estimate | None,
                vmax_est: E.Estimate | None) -> Anchor:
    if kind == "sim-vmax":
        if not np.isfinite(pool.v_plat):
            return Anchor("sim-vmax", SIM_VMAX, None, None,
                          "no plateau: metre quantities need an anchor")
        rel = None
        if vmax_est is not None and vmax_est.value:
            rel = (vmax_est.sigma or 0.0) / vmax_est.value
        return Anchor("sim-vmax", SIM_VMAX, SIM_VMAX / pool.v_plat, rel,
                      "sim vmax 30 m/s matched to the measured top-speed plateau. Tautological for "
                      "vmax in metres: the default anchor fixes vmax at 30 by construction.")
    if kind == "speedometer":
        if not np.isfinite(pool.v_plat):
            return Anchor("speedometer", None, None, None, "no plateau: needs_anchor")
        mps = value * SPEEDOMETER_M_PER_S_PER_KMH
        return Anchor("speedometer", value, mps / pool.v_plat, SPEEDOMETER_READING_REL,
                      f"speedometer reading {value:g} km/h taken as {mps:.2f} m/s at plateau, "
                      f"reading error assumed {100 * SPEEDOMETER_READING_REL:.0f} percent")
    if kind == "lap-length":
        if lap_len_px is None or lap_len_px.value is None or lap_len_px.status != "ok":
            return Anchor("lap-length", value, None, None, "no lap length: needs_anchor")
        return Anchor("lap-length", value, value / lap_len_px.value, E.LAP_SYS_REL,
                      f"lap length {value:g} m given by the user. The driven line is shorter than the "
                      "centreline by a racing-line term (2 percent sigma). Lap length in metres is "
                      "tautological; vmax in metres is the independent check.")
    return Anchor("none", None, None, None, "no anchor: metre quantities need_anchor")


METRE_KINDS = {"length": ("m", "m"), "speed": ("m/s", "m/s"), "accel": ("m/s2", "m/s^2")}


def apply_anchor(est: E.Estimate, anchor: Anchor) -> None:
    """Metre values for px-based quantities. Scale-free quantities are untouched."""
    if est.kind not in METRE_KINDS or est.status not in ("ok",):
        return
    if anchor.m_per_px is None:
        est.status = "needs_anchor"
        est.reason = est.reason or "metre value needs an anchor"
        est.metres = None
        return
    k = anchor.m_per_px
    unit_m = METRE_KINDS[est.kind][0]
    sig_rel_anchor = anchor.sigma_rel or 0.0
    sig_m = None
    if est.sigma is not None and est.value:
        rel_meas = est.sigma / est.value
        rel_tot = math.sqrt(rel_meas ** 2 + sig_rel_anchor ** 2)
        sig_m = rel_tot * est.value * k
    ci = None
    if sig_m is not None:
        ci = [est.value * k - E.Z95 * sig_m, est.value * k + E.Z95 * sig_m]
    est.metres = {"unit": unit_m, "value": E._f(est.value * k),
                  "sigma": E._f(sig_m),
                  "ci95": None if ci is None else [E._f(ci[0]), E._f(ci[1])]}


def _log_summary(log, traj) -> dict:
    return {"dir": log.name, "frames_sha256": log.frames_sha256,
            "config_sha256": log.config_sha256, "minimap_mode": log.minimap_mode,
            "n_frames": log.n, "n_marks": int(len(log.marks())),
            "key_lag_s": traj.key_lag_s, "key_lag_corr": traj.key_lag_corr,
            "valid_frac": traj.valid_frac}


def run_fit(log_dirs, *, anchor: str = "sim-vmax", official: list | None = None,
            key_lag_s="auto") -> dict:
    """Full pipeline. Returns the kartbot-calib/1 report dict."""
    warnings: list[str] = []
    logs = [load_record(d) for d in log_dirs]
    hashes = {lg.config_sha256 for lg in logs}
    if len(hashes) > 1:
        warnings.append("config_sha256 differs between logs: they were recorded with different configs")
    modes = {lg.minimap_mode for lg in logs}
    if len(modes) > 1:
        raise ValueError("logs mix rotating and static minimap modes; fit them separately")
    static = "static" in modes
    for lg in logs:
        warnings.extend(lg.warnings)

    trajs = []
    for lg in logs:
        tr = T.build(lg, key_lag_s=key_lag_s)
        trajs.append(tr)
        warnings.extend(f"{lg.name}: {w}" for w in tr.warnings)

    pool = E.collect(trajs, logs)
    closure_map = {}
    for ti, tr in enumerate(trajs):
        laps_t = [lp for lp in pool.laps if lp["ti"] == ti]
        if not static:
            cl = T.close_loops(tr, laps_t)
            tr.x, tr.y, tr.psi = cl["x"], cl["y"], cl["psi"]
            T.kinematics(tr)
            for lp, cb, ca in zip(laps_t, cl["closure_before_pct"], cl["closure_after_pct"]):
                lp["closure_before"], lp["closure_after"] = cb, ca
            closure_map[ti] = cl
        for lp in laps_t:
            lp["length_px"] = T.lap_arc_length(tr, lp) if lp["ok"] else None
            lp.setdefault("closure_before", None)
            lp.setdefault("closure_after", None)

    E.find_plateaus(pool)
    E.find_steering(pool)
    E.find_launches(pool)
    E.find_boosts(pool)
    warnings.extend(pool.warnings)

    official_list = official
    lap_t = E.est_lap_times(pool, official_list)
    heading_ok = all(cl.get("heading_ok", True) for cl in closure_map.values())
    lap_len = E.est_lap_length(pool, None if static else LOOP_CLOSURE_REFUSE_PCT,
                               heading_ok=heading_ok)
    lap_len.unit = "px"
    vmax = E.est_vmax(pool)
    anchor_kind, anchor_val = parse_anchor(anchor)
    anc = make_anchor(anchor_kind, anchor_val, pool, lap_len, vmax)
    launch = E.est_launch(pool)
    yaw = E.est_yaw_max(pool, static)
    yaw_bins = E.est_yaw_vs_speed(pool)
    if static:
        drift = E.refuse("drift_yaw_ratio", "scalefree", "ratio", "static minimap: drift yaw not identifiable")
        drift_dvdt = E.est_drift_dvdt(pool)
    else:
        drift = E.est_drift_ratio(pool)
        drift_dvdt = E.est_drift_dvdt(pool)
    b_ratio, b_dur = E.est_boost(pool)
    lag = E.est_key_lag(trajs)
    width = E.est_minimap_width(pool)

    quantities = [lap_t, lap_len, vmax, launch, yaw, yaw_bins, drift, drift_dvdt, b_ratio, b_dur,
                  lag, width]
    if launch.status == "ok":
        launch_t = E.Estimate(key="t_0_to_vmax", kind="time", unit="s", n=launch.n,
                              method="time from launch start to 0.9 vplateau (median over launches)")
        t0 = launch.extra.get("t_0_to_vmax")
        launch_t.status = "ok" if t0 is not None else "not_identifiable"
        launch_t.reason = "" if t0 is not None else "no launch reached 0.9 vplateau"
        launch_t.value = t0
        quantities.append(launch_t)
    else:
        quantities.append(E.refuse("t_0_to_vmax", "time", "s", launch.reason or "no launch"))
    drag_q = E.Estimate(key="drag", kind="scalefree", unit="1/s", n=launch.n,
                        method="slope of dv/dt against v in the launch fit")
    if launch.status == "ok":
        drag_q.value = launch.extra.get("drag")
        drag_q.status = "ok"
        drag_q.sigma = launch.extra.get("drag_sigma")
        drag_q.ci95 = E._ci(drag_q.value, drag_q.sigma or 0.0)
    else:
        drag_q.status = "not_identifiable"
        drag_q.reason = launch.reason
    quantities.append(drag_q)

    for q in (lap_len, vmax, launch):
        apply_anchor(q, anc)
    if anc.m_per_px is None:
        warnings.append("no anchor could be applied: metre quantities are needs_anchor")
    if static:
        warnings.append("static minimap: yaw and drift are refused unless their confidence is narrow")

    laps_out = []
    for lp in pool.laps:
        laps_out.append({"track": lp["ti"], "t0": lp["t0"], "t1": lp["t1"],
                         "coverage": lp["coverage"], "ok": lp["ok"],
                         "length_px": lp.get("length_px"),
                         "closure_before_pct": lp.get("closure_before"),
                         "closure_after_pct": lp.get("closure_after")})
    closures = [lp.get("closure_after") for lp in pool.laps if lp.get("closure_after") is not None]
    heading_before = [cl.get("heading_err_rad") for cl in closure_map.values()]
    quality = {
        "valid_frac": [float(tr.valid_frac) for tr in trajs],
        "heading_closure_before_rad": heading_before if closure_map else None,
        "heading_closure_after_rad": [0.0 if cl.get("heading_ok") else None
                                      for cl in closure_map.values()] if closure_map else None,
        "closure_err_before_pct": [lp.get("closure_before") for lp in pool.laps],
        "closure_err_after_pct": closures,
        "closure_note": ("position closure is measured between the two F9 marks of each lap; "
                         "F9 timing of +-0.3 s alone gives about 2 percent, so it is a diagnostic "
                         "and the heading closure is the rotation-bias measure"),
        "refuse_above_pct": None if static else LOOP_CLOSURE_REFUSE_PCT,
        "loop_hz": None,
        "procrustes_rms_frac": None,
    }
    report = {
        "format": REPORT_FORMAT,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "inputs": [_log_summary(lg, tr) for lg, tr in zip(logs, trajs)],
        "anchor": anc.as_dict(),
        "quantities": {q.key: q.as_dict() for q in quantities},
        "laps": laps_out,
        "quality": quality,
        "warnings": warnings,
        "unverified": UNVERIFIED,
        "context": {"leaderboard_2lap_s": 91.97, "note": "not used in fitting"},
    }
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kartbot.real fit",
                                 description="Calibration report from record logs. Numbers only; "
                                             "never sends input or touches a game.")
    ap.add_argument("logs", nargs="+", help="record session directories")
    ap.add_argument("--anchor", default="sim-vmax",
                    help="sim-vmax (default) | speedometer:KMH | lap-length:M")
    ap.add_argument("--official-times", default=None, help="comma-separated official lap times (s)")
    ap.add_argument("--key-lag-s", default="auto", help="auto (default) or a number of seconds")
    ap.add_argument("--write-track", metavar="NAME", default=None,
                    help="write NAME_calibrated.json (source kartbot/maps/NAME.json is read only)")
    ap.add_argument("--width-m", type=float, default=None, help="road width for the calibrated track")
    ap.add_argument("--use-minimap-width", action="store_true",
                    help="use the minimap stroke width x anchor as the track width (not the road)")
    ap.add_argument("--install", action="store_true",
                    help="also copy the calibrated track into kartbot/maps (refuses if it exists)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--write-override", action="store_true", help="write params_override.json")
    ap.add_argument("--out-dir", default="runs")
    args = ap.parse_args(argv)
    try:
        official = None
        if args.official_times:
            official = [float(x) for x in args.official_times.split(",") if x.strip()]
        key_lag = "auto" if args.key_lag_s in ("auto", "") else float(args.key_lag_s)
        report = run_fit(args.logs, anchor=args.anchor, official=official, key_lag_s=key_lag)
    except (ValueError, OSError) as exc:
        print(f"fit refused: {exc}")
        return 2
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out_dir) / f"fit_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    write_report_json(report, out / "calib_report.json")
    write_report_md(report, out / "calib_report.md")
    print(f"fit written: {out / 'calib_report.json'} and calib_report.md")
    for name, q in report["quantities"].items():
        val = q["value"]
        print(f"  {name:20s} {q['status']:18s} {'' if val is None else f'{val:.4g}'} {q['unit']}")
    if args.write_override:
        write_params_override(report, out / "params_override.json")
        print(f"params override written: {out / 'params_override.json'} (not applied anywhere)")
    if args.write_track:
        from kartbot.tracks import MAPS_DIR
        src = MAPS_DIR / f"{args.write_track}.json"
        dst = out / f"{args.write_track}_calibrated.json"
        try:
            write_calibrated_track(src, report, dst, width_m=args.width_m,
                                   use_minimap_width=args.use_minimap_width, force=args.force)
            print(f"calibrated track written: {dst}")
            if args.install:
                installed = install_calibrated_track(dst, MAPS_DIR)
                print(f"installed: {installed}. It joins the maps/everything groups; "
                      "ALL_TRACKS/TRAIN_TRACKS/HELDOUT_TRACKS are not touched.")
        except WriterError as exc:
            print(f"track not written: {exc}")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
