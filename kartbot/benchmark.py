"""Benchmark CLI: every driver x every track x several seeds.

Writes <out>/results.csv, <out>/results.md and <out>/trajectories.png.

Usage:
    python -m kartbot.benchmark [--seeds 0 1 2] [--train-if-missing] [--out results]
                                [--tracks SPEC]

SPEC is a group (default, all5, train, heldout, maps, everything) or comma-separated names.
The default SPEC is the five built-in tracks, so the default output does not change.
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
from kartbot.env import KartEnv, run_episode  # noqa: E402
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark all drivers on all tracks.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--train-if-missing", action="store_true",
                    help="train the learned driver if models/es_policy.npz is absent")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--tracks", default="default",
                    help="default | all5 | train | heldout | maps | everything | name,name,...")
    args = ap.parse_args(argv)
    run(args.seeds, args.out, train_if_missing=args.train_if_missing, model_path=args.model,
        tracks=resolve_tracks(args.tracks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
