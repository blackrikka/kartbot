"""OpenAI-ES trainer for the technique physics (TechKartEnv): option policy or raw-key ablation.

Same ES recipe as kartbot.train (population 32 as 16 antithetic pairs, sigma 0.08 -> 0.03,
Adam lr 0.03, weight decay 0.005, centred-rank fitness, one fixed seed per generation,
multiprocessing Pool(4), mean-parameter evaluation every 5 generations, best kept). The fitness
is the unchanged environment return (optionally divided by track length in km).

--action-space options (default): TechMLP 38 -> 32 -> 32 -> 10 driving kartbot.drivers.tech_option.
    OptionDriver. Warm start (default on): the last layer is fitted by least squares to the
    decisions of TechRuleDriver on the training tracks (steer, throttle, option logits), then ES.
--action-space keys: TechMLP 38 -> 32 -> 32 -> 7 raw key levels per control step (ablation,
    no warm start by default). Keys are held for the whole control step.

Usage:
    python -m kartbot.train_tech [--action-space options|keys] [--tracks SPEC] [--seed S]
                                 [--generations G] [--population P] [--normalize-by-length]
                                 [--countdown-s 1.0] [--warm-start | --no-warm-start]
                                 [--quick] [--out PATH]

--tracks takes the same SPEC as the benchmark (default: train). Default --out:
models/es_tech_options.npz or models/es_tech_keys.npz. The committed policies
models/es_policy.npz and models/es_policy_village.npz are never written by this module.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import numpy as np

from kartbot.drivers.tech_option import (DEFAULT_KEYS_MODEL, DEFAULT_OPTIONS_MODEL,
                                         KEYS_OUT, OPTION_OUT, OPTIONS, KeysDriver,
                                         OptionDriver, TechMLP)
from kartbot.drivers.tech_rule import TechRuleDriver
from kartbot.env import run_episode
from kartbot.tech.env import TechKartEnv
from kartbot.tech.stats import classify, run_with_events, summarise
from kartbot.tracks import TRAIN_TRACKS, resolve_tracks
from kartbot.train import centered_ranks

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = (ROOT / "models" / "es_policy.npz", ROOT / "models" / "es_policy_village.npz")
ACTION_SPACES = ("options", "keys")
DEFAULT_OUT = {"options": DEFAULT_OPTIONS_MODEL, "keys": DEFAULT_KEYS_MODEL}
N_OUT = {"options": OPTION_OUT, "keys": KEYS_OUT}
THROTTLE_OUT = {"options": 1, "keys": 0}   # output index that gets the fallback bias
DEFAULT_WARMSTART_MODEL = ROOT / "models" / "es_tech_options_warmstart.npz"  # reference only

DEFAULTS = dict(
    population=32,
    generations=60,
    sigma_start=0.08,
    sigma_end=0.03,
    lr=0.03,
    weight_decay=0.005,
    eval_every=5,
    workers=4,
    bias_fallback_gen=20,
    throttle_bias_fallback=0.5,
)
QUICK = dict(generations=3, population=8)

# TechRuleDriver scheduler label -> option the warm start teaches
LABEL_TO_OPTION = {
    "cruise": "none", "wait": "none", "start_boost": "none",
    "drift_opt": "optimise", "drift_rapid": "short", "drift_straight": "short",
    "chain_drift": "short", "drift_full": "full", "newcut": "newcut",
    "drag_tap": "drag_tap", "instant_boost": "ib_fire", "link": "ib_fire",
    "booster": "boost",
}
SKIP_LABELS = ("hold", "release")   # mid-drift decisions of the rule, not option starts


def _make_driver(space: str, policy: TechMLP):
    return OptionDriver(policy) if space == "options" else KeysDriver(policy)


# ----------------------------------------------------------------- workers
def _eval_task(task):
    """Roll out one parameter vector on each named track (worker process).

    Returns one tuple per track: (return, finished, lap_time, progress_frac, fitness).
    """
    flat, space, track_names, seed, normalize, countdown_s = task
    policy = TechMLP(N_OUT[space], flat)
    driver = _make_driver(space, policy)
    out = []
    for name in track_names:
        env = TechKartEnv(name, seed=seed, countdown_s=countdown_s)
        r = run_episode(env, driver, seed=seed, record=False)
        fit = r["return"] / (env.track.length / 1000.0) if normalize else r["return"]
        out.append((r["return"], r["finished"], r["lap_time"], r["progress_frac"], fit))
    return out


# -------------------------------------------------------------- warm start
def collect_rule_data(track_names, seed: int, countdown_s: float):
    """Run TechRuleDriver and record (features, steer, throttle, option label) at every
    control step where the rule starts a new decision (skipping its mid-drift holds)."""
    feats, steers, throttles, labels = [], [], [], []
    for name in track_names:
        env = TechKartEnv(name, seed=seed, countdown_s=countdown_s)
        drv = TechRuleDriver()
        obs, _ = env.reset(seed=seed)
        drv.reset()
        done = False
        while not done:
            pp = drv._pursuit(obs)
            boundary = drv.at_boundary
            act = drv.act_keys(obs)
            if boundary and drv.last_label not in SKIP_LABELS:
                feats.append(obs.to_vector_v2().astype(np.float64))
                steers.append(pp["steer"])
                throttles.append(pp["throttle"])
                labels.append(LABEL_TO_OPTION.get(drv.last_label, "none"))
            obs, _, term, trunc, _ = env.step(act)
            done = term or trunc
    return np.asarray(feats), np.asarray(steers), np.asarray(throttles), labels


def warm_start_last_layer(policy: TechMLP, feats, steers, throttles, labels,
                          ridge: float = 1e-3) -> TechMLP:
    """Class-balanced least-squares fit of the output layer to the rule's steer, throttle and
    option logits. Targets are pre-activations: atanh of steer/throttle, +2 / -2 one-hot for
    the options. Samples are weighted by 1 / (count of their label), normalised to mean 1: the
    rule drifts rarely, and an unweighted fit learns "cruise" only (checked in the report).
    Only w3 and b3 change; hidden features come from the random init."""
    H = policy.hidden(feats)
    H = np.hstack([H, np.ones((H.shape[0], 1))])
    Y = np.zeros((len(labels), OPTION_OUT))
    Y[:, 0] = np.arctanh(np.clip(steers, -0.97, 0.97))
    Y[:, 1] = np.arctanh(np.clip(throttles, -0.97, 0.97))
    Y[:, 2:] = -2.0
    counts = Counter(labels)
    w = np.array([1.0 / counts[lab] for lab in labels])
    w *= len(w) / w.sum()
    for i, lab in enumerate(labels):
        Y[i, 2 + OPTIONS.index(lab)] = 2.0
    Hw = H * w[:, None]
    A = H.T @ Hw + ridge * np.eye(H.shape[1])
    W = np.linalg.solve(A, Hw.T @ Y)
    policy.arrays["w3"][:] = W[:-1]
    policy.arrays["b3"][:] = W[-1]
    return policy


def label_counts(labels) -> dict:
    return dict(Counter(labels))


# ----------------------------------------------------------------- utilities
def _detail_eval(policy: TechMLP, space: str, track_names, seed: int, countdown_s: float):
    """Per-track detail with techniques (events classified) for the saved policy."""
    per = []
    option_counts: Counter = Counter()
    for name in track_names:
        env = TechKartEnv(name, seed=seed, countdown_s=countdown_s)
        driver = _make_driver(space, policy)
        res = run_with_events(env, driver, seed=seed)
        occ = classify(res["events"], env.tech_params, res["countdown_s"])
        summ = summarise(occ, res["lap_times"])
        total = {k: v["count"] for k, v in summ["totals"].items() if v["count"]}
        per.append({
            "track": name,
            "finished": bool(res["finished"]),
            "lap_time": res["lap_time"],
            "progress_frac": round(res["progress_frac"], 4),
            "laps_done": len(res["lap_times"]),
            "techniques_total": total,
            "techniques_per_lap": [{k: v["count"] for k, v in lap.items() if v["count"]}
                                   for lap in summ["laps"]],
        })
        if space == "options":
            option_counts.update(driver.option_counts)
    return per, dict(option_counts)


def _write_guard(out: Path) -> None:
    if out.resolve() in [p.resolve() for p in PROTECTED]:
        raise ValueError(f"refusing to write the committed policy {out}")


# ----------------------------------------------------------------- training
def train(action_space: str = "options", generations: int = DEFAULTS["generations"],
          population: int = DEFAULTS["population"], seed: int = 0,
          warm_start: bool | None = None, throttle_bias: float = 0.0,
          out: str | Path | None = None, workers: int = DEFAULTS["workers"],
          eval_every: int = DEFAULTS["eval_every"], log=print, track_names=None,
          normalize_by_length: bool = False, countdown_s: float = 1.0,
          force: bool = False) -> dict:
    if action_space not in ACTION_SPACES:
        raise ValueError(f"action_space must be one of {ACTION_SPACES}")
    if warm_start is None:
        warm_start = action_space == "options"
    if warm_start and action_space != "options":
        raise ValueError("warm start is only defined for the option policy")
    track_names = tuple(track_names) if track_names is not None else tuple(TRAIN_TRACKS)
    out = Path(out) if out is not None else DEFAULT_OUT[action_space]
    _write_guard(out)
    if population % 2:
        raise ValueError("population must be even (antithetic pairs)")

    t_start = time.time()
    rng = np.random.default_rng(seed)
    n_out = N_OUT[action_space]
    policy = TechMLP.random_init(rng, n_out)
    warm_info = None
    if warm_start:
        feats, steers, throttles, labels = collect_rule_data(track_names, seed, countdown_s)
        policy = warm_start_last_layer(policy, feats, steers, throttles, labels)
        warm_info = {"samples": int(len(labels)), "labels": label_counts(labels)}
        log(f"warm start: {len(labels)} rule decisions fitted into the output layer")
    if throttle_bias:
        policy.arrays["b3"][THROTTLE_OUT[action_space]] += throttle_bias

    theta = policy.get_flat()
    n = theta.size
    m = np.zeros(n)
    v = np.zeros(n)
    adam_b1, adam_b2, adam_eps = 0.9, 0.999, 1e-8
    half = population // 2

    best = {"score": None, "theta": theta.copy(), "gen": -1, "eval": None}
    ever_finished = 0
    bias_fallback_applied = False
    history = []

    with mp.Pool(workers) as pool:
        # the starting point (warm start or random init) is a candidate for "best" too
        ev0 = pool.map(_eval_task, [(theta, action_space, track_names, 10**6 + seed,
                                     normalize_by_length, countdown_s)])[0]
        score0 = (sum(1 for t in ev0 if t[1]), float(np.mean([t[0] for t in ev0])))
        log(f"start point: finished={score0[0]}/{len(track_names)} mean_return={score0[1]:.2f}")
        best.update(score=score0, theta=theta.copy(), gen=-1, eval=ev0)
        for gen in range(generations):
            t0 = time.time()
            frac = gen / max(1, generations - 1)
            sigma = DEFAULTS["sigma_start"] + (DEFAULTS["sigma_end"] - DEFAULTS["sigma_start"]) * frac
            noise = rng.standard_normal((half, n))
            eps = np.vstack([noise, -noise])
            gen_seed = seed * 1000 + gen
            tasks = [(theta + sigma * e, action_space, track_names, gen_seed, normalize_by_length,
                      countdown_s) for e in eps]
            results = pool.map(_eval_task, tasks, chunksize=1)
            fitness = np.array([[t[4] for t in per] for per in results]).mean(axis=1)
            fin = np.array([[t[1] for t in per] for per in results]).sum(axis=1)
            ever_finished += int(fin.sum())

            u = centered_ranks(fitness)
            grad = (u @ eps) / (population * sigma)
            grad -= DEFAULTS["weight_decay"] * theta
            m = adam_b1 * m + (1 - adam_b1) * grad
            v = adam_b2 * v + (1 - adam_b2) * grad * grad
            mh = m / (1 - adam_b1 ** (gen + 1))
            vh = v / (1 - adam_b2 ** (gen + 1))
            theta = theta + DEFAULTS["lr"] * mh / (np.sqrt(vh) + adam_eps)

            if (not bias_fallback_applied and gen + 1 == DEFAULTS["bias_fallback_gen"]
                    and ever_finished == 0):
                p = TechMLP(n_out, theta)
                p.arrays["b3"][THROTTLE_OUT[action_space]] += DEFAULTS["throttle_bias_fallback"]
                theta = p.get_flat()
                bias_fallback_applied = True
                log(f"gen {gen + 1}: no lap finished yet; throttle output bias += "
                    f"{DEFAULTS['throttle_bias_fallback']}")

            rec = {"gen": gen, "sigma": sigma, "fit_mean": float(fitness.mean()),
                   "fit_max": float(fitness.max()), "finished_total": int(fin.sum()),
                   "secs": round(time.time() - t0, 2)}
            history.append(rec)
            log(f"gen {gen:3d} sigma={sigma:.4f} fit_mean={rec['fit_mean']:8.2f} "
                f"fit_max={rec['fit_max']:8.2f} laps={rec['finished_total']:3d} "
                f"({rec['secs']:.1f}s)")

            is_last = gen == generations - 1
            if (gen + 1) % eval_every == 0 or is_last:
                ev = pool.map(_eval_task, [(theta, action_space, track_names, 10**6 + seed,
                                            normalize_by_length, countdown_s)])[0]
                score = (sum(1 for t in ev if t[1]), float(np.mean([t[0] for t in ev])))
                log(f"  eval mean params: finished={score[0]}/{len(track_names)} "
                    f"mean_return={score[1]:.2f}")
                if score > best["score"]:
                    best.update(score=score, theta=theta.copy(), gen=gen, eval=ev)

    best_policy = TechMLP(n_out, best["theta"])
    per_track, option_counts = _detail_eval(best_policy, action_space, track_names, 0,
                                            countdown_s)
    meta = {
        "action_space": action_space,
        "seed": seed,
        "generations_run": generations,
        "population": population,
        "sigma": [DEFAULTS["sigma_start"], DEFAULTS["sigma_end"]],
        "lr": DEFAULTS["lr"],
        "weight_decay": DEFAULTS["weight_decay"],
        "fitness": "mean return over the training tracks (per km if normalised), centred ranks, "
                   "one seed per generation",
        "tracks": list(track_names),
        "countdown_s": countdown_s,
        "normalize_by_length": bool(normalize_by_length),
        "options": list(OPTIONS) if action_space == "options" else None,
        "warm_start": warm_info,
        "throttle_bias_init": throttle_bias,
        "throttle_bias_fallback_applied": bias_fallback_applied,
        "best_gen": best["gen"],
        "best_eval_finished": best["score"][0] if best["score"] else 0,
        "best_eval_mean_return": best["score"][1] if best["score"] else None,
        "detail_seed": 0,
        "detail_per_track": per_track,
        "detail_option_counts": option_counts,
        "train_wall_s": round(time.time() - t_start, 1),
        "history_last": history[-1] if history else None,
    }
    path = best_policy.save(out, meta=meta)
    log(f"saved best policy (gen {best['gen']}) to {path}")
    return {"path": str(path), "meta": meta}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ES trainer for the technique physics.")
    ap.add_argument("--action-space", choices=ACTION_SPACES, default="options")
    ap.add_argument("--tracks", default="train",
                    help="same SPEC as the benchmark (default: train)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--population", type=int, default=None)
    ap.add_argument("--normalize-by-length", action="store_true")
    ap.add_argument("--countdown-s", type=float, default=1.0)
    ws = ap.add_mutually_exclusive_group()
    ws.add_argument("--warm-start", dest="warm_start", action="store_true", default=None)
    ws.add_argument("--no-warm-start", dest="warm_start", action="store_false")
    ap.add_argument("--throttle-bias", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    ap.add_argument("--quick", action="store_true", help="3 generations, population 8")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: models/es_tech_options.npz or models/es_tech_keys.npz")
    args = ap.parse_args(argv)

    generations = args.generations if args.generations is not None else (
        QUICK["generations"] if args.quick else DEFAULTS["generations"])
    population = args.population if args.population is not None else (
        QUICK["population"] if args.quick else DEFAULTS["population"])
    train(action_space=args.action_space, generations=generations, population=population,
          seed=args.seed, warm_start=args.warm_start, throttle_bias=args.throttle_bias,
          out=args.out, workers=args.workers, track_names=resolve_tracks(args.tracks),
          normalize_by_length=args.normalize_by_length, countdown_s=args.countdown_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
