"""Benchmark CLI: every driver x every track x several seeds.

Writes <out>/results.csv, <out>/results.md and <out>/trajectories.png.

Usage:
    python -m kartbot.benchmark [--seeds 0 1 2] [--train-if-missing] [--out results]
                                [--tracks SPEC]
    python -m kartbot.benchmark --physics tech [--tech-stats] [--countdown-s 1.0]
                                [--seeds 0 1 2] [--out results] [--tracks SPEC]

SPEC is a group (default, all5, train, heldout, maps, everything) or comma-separated names.
The default SPEC is the five built-in tracks, so the default output does not change.

--physics tech runs the technique physics (kartbot.tech, GUESSED values, not the game's
physics) and writes results_tech.csv and results_tech.md. Every legacy driver runs on legacy
physics and on tech physics; tech-only drivers (tech_rule, tech_options, tech_keys) run on tech
physics only. --tech-stats also writes tech_stats.csv (technique counts and seconds per lap).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from kartbot.drivers.policy import DEFAULT_MODEL_PATH, LearnedDriver  # noqa: E402
from kartbot.drivers.pure_pursuit import PurePursuitDriver  # noqa: E402
from kartbot.drivers.tech_option import (DEFAULT_KEYS_MODEL,  # noqa: E402
                                         DEFAULT_OPTIONS_MODEL, KeysDriver, OptionDriver)
from kartbot.train_tech import DEFAULT_WARMSTART_MODEL  # noqa: E402
from kartbot.drivers.tech_rule import TechRuleDriver  # noqa: E402
from kartbot.env import KartEnv, run_episode  # noqa: E402
from kartbot.tech.env import TechKartEnv  # noqa: E402
from kartbot.tech.stats import (BOOSTER_LABEL, CORE_LABELS, classify,  # noqa: E402
                                run_with_events, summarise)
from kartbot.tracks import (ALL_TRACKS, HELDOUT_TRACKS, TRAIN_TRACKS, get_track,  # noqa: E402
                            map_tracks, resolve_tracks)
from kartbot.types import Driver  # noqa: E402

CSV_COLUMNS = ["driver", "track", "split", "seed", "finished", "lap_time_s", "progress_frac"]
RECORD_SEED = 0  # seed whose trajectory is drawn in trajectories.png


def _split_of(track: str) -> str:
    if track in TRAIN_TRACKS:
        return "train"
    if track in HELDOUT_TRACKS:
        return "heldout"
    if track not in ALL_TRACKS and track in map_tracks():
        return "imported"
    return "other"


def evaluate(drivers: dict[str, Driver], tracks: list[str], seeds: list[int]):
    """Run every driver on every track for every seed.

    Returns (rows, trajectories) where trajectories maps (driver, track) -> (T, 2) for RECORD_SEED.
    """
    rows: list[dict] = []
    trajs: dict[tuple[str, str], np.ndarray] = {}
    for dname, driver in drivers.items():
        for tname in tracks:
            track = get_track(tname)
            for seed in seeds:
                env = KartEnv(track, seed=seed)
                record = seed == RECORD_SEED
                res = run_episode(env, driver, seed=seed, record=record)
                rows.append({
                    "driver": dname,
                    "track": tname,
                    "split": _split_of(tname),
                    "seed": seed,
                    "finished": bool(res["finished"]),
                    "lap_time_s": "" if res["lap_time"] is None else round(res["lap_time"], 3),
                    "progress_frac": round(res["progress_frac"], 4),
                })
                if record:
                    trajs[(dname, tname)] = res["trajectory"]
    return rows, trajs


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def _cell(rows, dname, tname, seeds):
    sub = [r for r in rows if r["driver"] == dname and r["track"] == tname]
    n = len(sub)
    fin = [r for r in sub if r["finished"]]
    rate = f"{len(fin)}/{n}"
    laps = [float(r["lap_time_s"]) for r in fin]
    lap = f"{np.mean(laps):.1f}" if laps else "DNF"
    return rate, lap


def write_md(rows: list[dict], drivers: list[str], tracks: list[str], seeds: list[int],
             path: Path) -> Path:
    lines = ["# KartBot benchmark", "",
             f"Seeds: {', '.join(map(str, seeds))}. Train tracks: {', '.join(TRAIN_TRACKS)}. "
             f"Held-out tracks: {', '.join(HELDOUT_TRACKS)}.", "",
             "## Completion rate (finished laps / episodes)", ""]
    head = "| driver | " + " | ".join(f"{t} ({_split_of(t)})" for t in tracks) + " |"
    sep = "|---" * (len(tracks) + 1) + "|"
    lines += [head, sep]
    for d in drivers:
        lines.append(f"| {d} | " + " | ".join(_cell(rows, d, t, seeds)[0] for t in tracks) + " |")
    lines += ["", "## Mean lap time, s (finished episodes only; DNF = none finished)", "",
              head, sep]
    for d in drivers:
        lines.append(f"| {d} | " + " | ".join(_cell(rows, d, t, seeds)[1] for t in tracks) + " |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def plot_trajectories(trajs: dict, tracks: list[str], drivers: list[str], path: Path) -> Path:
    ncol = min(3, len(tracks))
    nrow = int(np.ceil(len(tracks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4.2 * nrow), squeeze=False)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax in axes.ravel()[len(tracks):]:
        ax.axis("off")
    for ax, tname in zip(axes.ravel(), tracks):
        tr = get_track(tname)
        ax.plot(tr.left_edge[:, 0], tr.left_edge[:, 1], color="0.6", lw=1.0)
        ax.plot(tr.right_edge[:, 0], tr.right_edge[:, 1], color="0.6", lw=1.0)
        for a, b in tr.boost_pads:
            s = np.linspace(a, b, 60)
            pts = np.array([tr.point_at(x) for x in s])
            ax.plot(pts[:, 0], pts[:, 1], color="orange", lw=5, alpha=0.5, solid_capstyle="butt")
        for i, dname in enumerate(drivers):
            t = trajs.get((dname, tname))
            if t is not None and len(t) > 1:
                ax.plot(t[:, 0], t[:, 1], color=colours[i % len(colours)], lw=1.3, label=dname)
        ax.set_title(f"{tname} ({_split_of(tname)})")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(drivers))
    fig.suptitle(f"Trajectories (seed {RECORD_SEED}); orange = boost pads")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def build_drivers(model_path: Path, train_if_missing: bool, log=print) -> dict[str, Driver]:
    drivers: dict[str, Driver] = {"pure_pursuit": PurePursuitDriver()}
    if not model_path.exists() and train_if_missing:
        from kartbot.train import train
        log(f"{model_path} missing; training with defaults (seed 0)")
        train(seed=0, out=model_path, log=log)
    if model_path.exists():
        drivers["learned_es"] = LearnedDriver.from_npz(model_path)
    else:
        log(f"warning: {model_path} not found; learned_es skipped (use --train-if-missing)")
    return drivers


def run(seeds: list[int], out_dir: Path, train_if_missing: bool = False,
        model_path: Path = DEFAULT_MODEL_PATH, tracks: list[str] | None = None,
        log=print) -> dict:
    tracks = list(tracks or ALL_TRACKS)
    drivers = build_drivers(Path(model_path), train_if_missing, log=log)
    rows, trajs = evaluate(drivers, tracks, seeds)
    csv_path = write_csv(rows, out_dir / "results.csv")
    md_path = write_md(rows, list(drivers), tracks, seeds, out_dir / "results.md")
    png_path = plot_trajectories(trajs, tracks, list(drivers), out_dir / "trajectories.png")
    log(f"wrote {csv_path}, {md_path}, {png_path}")
    return {"rows": rows, "csv": csv_path, "md": md_path, "png": png_path}


# ------------------------------------------------------------------ tech physics
TECH_CSV_COLUMNS = ["driver", "physics", "track", "split", "seed", "finished", "lap_time_s",
                    "progress_frac", "accidental_tech_events"]
TECH_STATS_COLUMNS = ["driver", "track", "seed", "scope", "technique", "count", "seconds"]
TECH_LABELS = CORE_LABELS + (BOOSTER_LABEL,)


def build_tech_entries(model_path: Path, options_model: Path, keys_model: Path,
                       warmstart_model: Path, log=print) -> list[tuple[str, str, Driver]]:
    """(driver name, physics, driver) for every driver the tech benchmark runs."""
    entries: list[tuple[str, str, Driver]] = [
        (PurePursuitDriver.name, "legacy", PurePursuitDriver()),
        (PurePursuitDriver.name, "tech", PurePursuitDriver()),
    ]
    if model_path.exists():
        entries.append((LearnedDriver.name, "legacy", LearnedDriver.from_npz(model_path)))
        entries.append((LearnedDriver.name, "tech", LearnedDriver.from_npz(model_path)))
    else:
        log(f"warning: {model_path} not found; learned_es skipped")
    entries.append((TechRuleDriver.name, "tech", TechRuleDriver()))
    if options_model.exists():
        entries.append((OptionDriver.name, "tech", OptionDriver.from_npz(options_model)))
    else:
        log(f"note: {options_model} not found; tech_options skipped")
    if warmstart_model.exists():
        entries.append(("tech_options_warmstart", "tech",
                        OptionDriver.from_npz(warmstart_model)))
    else:
        log(f"note: {warmstart_model} not found; tech_options_warmstart skipped")
    if keys_model.exists():
        entries.append((KeysDriver.name, "tech", KeysDriver.from_npz(keys_model)))
    else:
        log(f"note: {keys_model} not found; tech_keys skipped")
    return entries


def _stat_rows(dname: str, tname: str, seed: int, summ: dict) -> list[dict]:
    rows = []
    scopes = [("total", summ["totals"])] + [(f"lap{i + 1}", lap)
                                            for i, lap in enumerate(summ["laps"])]
    for scope, bucket in scopes:
        for name in TECH_LABELS:
            v = bucket[name]
            if v["count"]:
                rows.append({"driver": dname, "track": tname, "seed": seed, "scope": scope,
                             "technique": name, "count": v["count"],
                             "seconds": round(v["seconds"], 4)})
    return rows


def evaluate_tech(entries, tracks: list[str], seeds: list[int], countdown_s: float):
    """Run every (driver, physics) on every track and seed.

    Returns (rows, stat_rows, lap_agg). lap_agg[driver] collects per-completed-lap technique
    counts over the tech episodes of that driver: {"laps": n, "episodes": n, "counts": {...}}.
    """
    rows: list[dict] = []
    stat_rows: list[dict] = []
    lap_agg: dict[str, dict] = {}
    for dname, physics, driver in entries:
        for tname in tracks:
            for seed in seeds:
                if physics == "legacy":
                    env = KartEnv(get_track(tname), seed=seed)
                    res = run_episode(env, driver, seed=seed)
                    accidental = ""
                else:
                    env = TechKartEnv(get_track(tname), seed=seed, countdown_s=countdown_s)
                    res = run_with_events(env, driver, seed=seed)
                    accidental = env.accidental_tech_count
                    occ = classify(res["events"], env.tech_params, res["countdown_s"])
                    summ = summarise(occ, res["lap_times"])
                    stat_rows += _stat_rows(dname, tname, seed, summ)
                    agg = lap_agg.setdefault(dname, {"laps": 0, "episodes": 0,
                                                     "counts": {n: 0 for n in TECH_LABELS},
                                                     "accidental": 0})
                    agg["episodes"] += 1
                    agg["accidental"] += accidental
                    for lap in summ["laps"]:
                        agg["laps"] += 1
                        for n in TECH_LABELS:
                            agg["counts"][n] += lap[n]["count"]
                rows.append({
                    "driver": dname,
                    "physics": physics,
                    "track": tname,
                    "split": _split_of(tname),
                    "seed": seed,
                    "finished": bool(res["finished"]),
                    "lap_time_s": "" if res["lap_time"] is None else round(res["lap_time"], 3),
                    "progress_frac": round(res["progress_frac"], 4),
                    "accidental_tech_events": accidental,
                })
    return rows, stat_rows, lap_agg


def _write_rows(rows: list[dict], columns: list[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    return path


def _tech_cell(rows, dname, physics, tname, key):
    sub = [r for r in rows if r["driver"] == dname and r["physics"] == physics
           and r["track"] == tname]
    if not sub:
        return "-"
    if key == "rate":
        return f"{sum(r['finished'] for r in sub)}/{len(sub)}"
    laps = [float(r["lap_time_s"]) for r in sub if r["finished"]]
    return f"{np.mean(laps):.1f}" if laps else "DNF"


def write_tech_md(rows: list[dict], lap_agg: dict, entries, tracks: list[str], seeds: list[int],
                  countdown_s: float, path: Path) -> Path:
    labels = [(d, p) for d, p, _ in entries]
    seen = []
    for lab in labels:
        if lab not in seen:
            seen.append(lab)
    name = lambda d, p: f"{d} ({p})"  # noqa: E731
    head = "| driver (physics) | " + " | ".join(f"{t} ({_split_of(t)})" for t in tracks) + " |"
    sep = "|---" * (len(tracks) + 1) + "|"
    lines = [
        "# KartBot technique benchmark (tech physics: GUESSED values, not the game's physics)",
        "",
        f"Seeds: {', '.join(map(str, seeds))}. Countdown before GO: {countdown_s:g} s "
        f"(tech physics only; legacy episodes have none). Tracks: {', '.join(tracks)}.",
        "",
        "Legacy drivers run on both legacy and tech physics; tech-only drivers (tech_rule, "
        "tech_options, tech_keys) run on tech physics only. `accidental` = adapter-made arrow "
        "edges (drift starts, taps, boosts) per episode, counted only for legacy-action drivers "
        "on tech physics.",
        "",
        "## Completion rate (finished laps / episodes)", "",
        head, sep,
    ]
    for d, p in seen:
        lines.append(f"| {name(d, p)} | " + " | ".join(_tech_cell(rows, d, p, t, "rate")
                                                        for t in tracks) + " |")
    lines += ["", "## Mean lap time, s (finished episodes only; DNF = none finished)", "",
              head, sep]
    for d, p in seen:
        lines.append(f"| {name(d, p)} | " + " | ".join(_tech_cell(rows, d, p, t, "lap")
                                                        for t in tracks) + " |")
    lines += ["", "## Techniques per completed lap (tech physics, all tracks and seeds)", "",
              "| driver | episodes | laps | " + " | ".join(CORE_LABELS) + " | distinct core "
              f"(of {len(CORE_LABELS)}) | accidental / episode |",
              "|---" * (len(CORE_LABELS) + 5) + "|"]
    for d, agg in lap_agg.items():
        n_laps = agg["laps"]
        per = [agg["counts"][c] / n_laps if n_laps else 0.0 for c in CORE_LABELS]
        distinct = sum(1 for c in CORE_LABELS if agg["counts"][c] > 0)
        acc = agg["accidental"] / agg["episodes"] if agg["episodes"] else 0.0
        lines.append(f"| {d} | {agg['episodes']} | {n_laps} | "
                     + " | ".join(f"{x:.2f}" for x in per)
                     + f" | {distinct} | {acc:.1f} |")
    lines += ["", "Per-lap counts: occurrences inside each completed lap divided by the number of "
              "completed laps. Instant boost and link seconds are nominal (see "
              "kartbot/tech/stats.py). Full per-occurrence seconds are in tech_stats.csv.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def run_tech(seeds: list[int], out_dir: Path, model_path: Path = DEFAULT_MODEL_PATH,
             options_model: Path = DEFAULT_OPTIONS_MODEL, keys_model: Path = DEFAULT_KEYS_MODEL,
             warmstart_model: Path = DEFAULT_WARMSTART_MODEL,
             tracks: list[str] | None = None, countdown_s: float = 1.0,
             tech_stats: bool = False, log=print) -> dict:
    tracks = list(tracks or ALL_TRACKS)
    entries = build_tech_entries(Path(model_path), Path(options_model), Path(keys_model),
                                 Path(warmstart_model), log=log)
    rows, stat_rows, lap_agg = evaluate_tech(entries, tracks, seeds, countdown_s)
    out: dict[str, Path] = {}
    out["csv"] = _write_rows(rows, TECH_CSV_COLUMNS, out_dir / "results_tech.csv")
    out["md"] = write_tech_md(rows, lap_agg, entries, tracks, seeds, countdown_s,
                              out_dir / "results_tech.md")
    if tech_stats:
        out["stats"] = _write_rows(stat_rows, TECH_STATS_COLUMNS, out_dir / "tech_stats.csv")
    log("wrote " + ", ".join(str(p) for p in out.values()))
    return {"rows": rows, "stat_rows": stat_rows, "lap_agg": lap_agg, **out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark all drivers on all tracks.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train-if-missing", action="store_true",
                    help="train the learned driver if models/es_policy.npz is absent")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--tracks", default="default",
                    help="default | all5 | train | heldout | maps | everything | name,name,...")
    ap.add_argument("--physics", choices=["legacy", "tech"], default="legacy",
                    help="legacy (default, results.csv) or tech (results_tech.*)")
    ap.add_argument("--tech-stats", action="store_true",
                    help="with --physics tech: also write tech_stats.csv")
    ap.add_argument("--countdown-s", type=float, default=1.0,
                    help="with --physics tech: countdown before GO (0 disables it)")
    ap.add_argument("--options-model", type=Path, default=DEFAULT_OPTIONS_MODEL)
    ap.add_argument("--keys-model", type=Path, default=DEFAULT_KEYS_MODEL)
    ap.add_argument("--warmstart-model", type=Path, default=DEFAULT_WARMSTART_MODEL)
    args = ap.parse_args(argv)
    if args.physics == "tech":
        run_tech(args.seeds, args.out, model_path=args.model, options_model=args.options_model,
                 keys_model=args.keys_model, warmstart_model=args.warmstart_model,
                 tracks=resolve_tracks(args.tracks), countdown_s=args.countdown_s,
                 tech_stats=args.tech_stats)
        return 0
    if args.tech_stats:
        ap.error("--tech-stats needs --physics tech")
    run(args.seeds, args.out, train_if_missing=args.train_if_missing, model_path=args.model,
        tracks=resolve_tracks(args.tracks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
