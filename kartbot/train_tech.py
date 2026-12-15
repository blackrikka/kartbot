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

Reward options (docs/REWARD_PLAN.md; off by default, so the default fitness is unchanged):
    --shape outcome   fitness = return + 0.52 * S (technique credits and penalties from
                      kartbot.tech.shaping), minus a lap-time penalty above the reference lap
                      (reference_laps(): the committed option policy on the same tracks).
                      Best model: (finished, mean shaped return).
    --label-map v2    rapid-family rule labels (drift_straight, chain_drift, drift_rapid) are
                      taught as option `optimise` (6 control steps) instead of `short`.
    --bc-weight w     fitness -= w * 0.52 * mean cross-entropy between the masked option logits
                      and the rule's labels on the fixed warm-start dataset (per-km scaled when
                      normalised). No extra rollouts.

Usage:
    python -m kartbot.train_tech [--action-space options|keys] [--tracks SPEC] [--seed S]
                                 [--generations G] [--population P] [--normalize-by-length]
                                 [--countdown-s 1.0] [--warm-start | --no-warm-start]
                                 [--shape none|outcome] [--lap-ref-tol 0.10] [--bc-weight 0.0]
                                 [--label-map v1|v2] [--quick] [--out PATH]

--tracks takes the same SPEC as the benchmark (default: train). Default --out:
models/es_tech_options.npz or models/es_tech_keys.npz. The committed policies
models/es_policy.npz, models/es_policy_village.npz and models/es_tech_options.npz are never
written by this module (an explicit --out is required for options: the default is refused).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from kartbot.drivers.tech_option import (DEFAULT_KEYS_MODEL, DEFAULT_OPTIONS_MODEL,
                                         KEYS_OUT, OPTION_OUT, OPTIONS, KeysDriver,
                                         OptionDriver, TechMLP)
from kartbot.drivers.tech_rule import TechRuleDriver
from kartbot.env import run_episode
from kartbot.tech.env import TechKartEnv
from kartbot.tech.shaping import (DEFAULT_SHAPING, RETURN_PER_S, rollout_shaped,
                                  shaped_fitness)
from kartbot.tech.stats import classify, run_with_events, summarise
from kartbot.tracks import TRAIN_TRACKS, get_track, resolve_tracks
from kartbot.train import centered_ranks

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = (ROOT / "models" / "es_policy.npz", ROOT / "models" / "es_policy_village.npz",
             ROOT / "models" / "es_tech_options.npz")
ACTION_SPACES = ("options", "keys")
SHAPES = ("none", "outcome")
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

# TechRuleDriver scheduler label -> option the warm start teaches (label map v1, the shipped one)
LABEL_TO_OPTION_V1 = {
    "cruise": "none", "wait": "none", "start_boost": "none",
    "drift_opt": "optimise", "drift_rapid": "short", "drift_straight": "short",
    "chain_drift": "short", "drift_full": "full", "newcut": "newcut",
    "drag_tap": "drag_tap", "instant_boost": "ib_fire", "link": "ib_fire",
    "booster": "boost",
}
RAPID_FAMILY = ("drift_straight", "chain_drift", "drift_rapid")
# v2: the rapid family is taught as `optimise` (6 control steps, see docs/REWARD_PLAN.md E2)
LABEL_TO_OPTION_V2 = {**LABEL_TO_OPTION_V1, **{lab: "optimise" for lab in RAPID_FAMILY}}
LABEL_MAPS = {"v1": LABEL_TO_OPTION_V1, "v2": LABEL_TO_OPTION_V2}
LABEL_TO_OPTION = LABEL_TO_OPTION_V1      # backwards-compatible name (v1)
SKIP_LABELS = ("hold", "release")         # mid-drift decisions of the rule, not option starts


def _make_driver(space: str, policy: TechMLP):
    return OptionDriver(policy) if space == "options" else KeysDriver(policy)


# ----------------------------------------------------------------- workers
def _eval_task(task):
    """Roll out one parameter vector on each named track (worker process).

    task = (flat, space, track_names, seed, normalize, countdown_s, shape, lap_refs, cfg).
    Returns one tuple per track:
        (return, finished, lap_time, progress_frac, fitness, selection_value)
    fitness is the ES fitness (per km when normalised). selection_value is the plain return for
    shape "none" and the un-normalised shaped return for shape "outcome" (best-model score).
    """
    flat, space, track_names, seed, normalize, countdown_s, shape, lap_refs, cfg = task
    policy = TechMLP(N_OUT[space], flat)
    driver = _make_driver(space, policy)
    out = []
    for name in track_names:
        env = TechKartEnv(name, seed=seed, countdown_s=countdown_s)
        km = env.track.length / 1000.0
        if shape == "none":
            r = run_episode(env, driver, seed=seed, record=False)
            fit = r["return"] / km if normalize else r["return"]
            out.append((r["return"], r["finished"], r["lap_time"], r["progress_frac"], fit,
                        r["return"]))
        else:
            r = rollout_shaped(env, driver, seed=seed, cfg=cfg)
            ref = lap_refs.get(name)
            raw = shaped_fitness(r, r["S"], cfg, ref)
            fit = shaped_fitness(r, r["S"], cfg, ref, km=km if normalize else None)
            out.append((r["return"], r["finished"], r["lap_time"], r["progress_frac"], fit, raw))
    return out


def _score(ev, shape: str) -> tuple:
    col = 0 if shape == "none" else 5
    return (sum(1 for t in ev if t[1]), float(np.mean([t[col] for t in ev])))


# -------------------------------------------------------------- warm start
def collect_rule_dataset(track_names, seed: int, countdown_s: float) -> dict:
    """Run TechRuleDriver and record, at every control step where the rule starts a new decision
    (skipping its mid-drift holds): features, steer, throttle, the rule's raw label and the
    option legal mask at that observation (used by the BC term)."""
    legal_helper = OptionDriver(TechMLP(OPTION_OUT))      # legal() only reads the parameters
    feats, steers, throttles, raw, legal = [], [], [], [], []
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
                raw.append(drv.last_label)
                legal.append(legal_helper.legal(obs))
            obs, _, term, trunc, _ = env.step(act)
            done = term or trunc
    return {
        "feats": np.asarray(feats), "steers": np.asarray(steers),
        "throttles": np.asarray(throttles), "raw": raw,
        "legal": np.asarray(legal, dtype=bool).reshape(len(raw), -1),
    }


def collect_rule_data(track_names, seed: int, countdown_s: float, label_map: str = "v1"):
    """(features, steers, throttles, option labels) for the warm start under a label map."""
    ds = collect_rule_dataset(track_names, seed, countdown_s)
    labels = [LABEL_MAPS[label_map].get(r, "none") for r in ds["raw"]]
    return ds["feats"], ds["steers"], ds["throttles"], labels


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


def bc_cross_entropy(policy: TechMLP, feats, option_idx, legal) -> float:
    """Mean cross-entropy of the softmax over the LEGAL option logits against the rule's option.

    feats (N, 38), option_idx (N,) indices into OPTIONS, legal (N, len(OPTIONS)) bool. Illegal
    options get zero probability. Every target must be legal (see train: other samples are
    dropped and counted in the meta)."""
    option_idx = np.asarray(option_idx, dtype=int)
    legal = np.asarray(legal, dtype=bool)
    rows = np.arange(len(option_idx))
    if not legal[rows, option_idx].all():
        raise ValueError("a target option is illegal under its mask")
    logits = policy.forward(np.asarray(feats, dtype=np.float64))[:, 2:2 + len(OPTIONS)]
    z = np.where(legal, logits, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[rows, option_idx].mean())


def reference_laps(track_names, countdown_s: float = 1.0, seed: int = 0,
                   ref_path=DEFAULT_OPTIONS_MODEL) -> dict:
    """Lap time (s since GO) of the reference option policy on each track; None if it does not
    finish. Measured once at train start (the committed models/es_tech_options.npz by default;
    read only)."""
    pol = TechMLP.load(ref_path)
    out = {}
    for name in track_names:
        env = TechKartEnv(name, seed=seed, countdown_s=countdown_s)
        r = run_episode(env, OptionDriver(pol), seed=seed)
        out[name] = float(r["lap_time"]) if r["finished"] else None
    return out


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


def _shaping_detail(policy: TechMLP, space: str, track_names, countdown_s: float, cfg,
                    lap_refs: dict) -> list:
    """Shaping score per track for the saved policy (detail seed 0)."""
    out = []
    for name in track_names:
        env = TechKartEnv(name, seed=0, countdown_s=countdown_s)
        r = rollout_shaped(env, _make_driver(space, policy), seed=0, cfg=cfg)
        ref = lap_refs.get(name)
        out.append({
            "track": name,
            "finished": bool(r["finished"]),
            "lap_time": r["lap_time"],
            "lap_ref": ref,
            "return": round(r["return"], 3),
            "S": round(r["S"], 3),
            "shaped_return": round(shaped_fitness(r, r["S"], cfg, ref), 3),
            "parts": {k: round(v, 3) for k, v in r["summary"]["parts"].items()},
            "ib_fires": r["summary"]["ib_fires"],
            "ib_gains": r["summary"]["ib_gains"],
        })
    return out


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
          force: bool = False, shape: str = "none", lap_ref_tol: float = 0.10,
          bc_weight: float = 0.0, label_map: str = "v1") -> dict:
    if action_space not in ACTION_SPACES:
        raise ValueError(f"action_space must be one of {ACTION_SPACES}")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    if label_map not in LABEL_MAPS:
        raise ValueError(f"label_map must be one of {tuple(LABEL_MAPS)}")
    if bc_weight < 0.0:
        raise ValueError("bc_weight must be >= 0")
    if bc_weight > 0.0 and action_space != "options":
        raise ValueError("the BC term is defined for the option policy only")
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
    cfg = replace(DEFAULT_SHAPING, lap_ref_tol=float(lap_ref_tol))
    lap_refs = reference_laps(track_names, countdown_s) if shape == "outcome" else {}
    if shape == "outcome":
        log("reference lap times: " + ", ".join(f"{k} {v if v is None else round(v, 2)}"
                                                 for k, v in lap_refs.items()))
    rng = np.random.default_rng(seed)
    n_out = N_OUT[action_space]
    policy = TechMLP.random_init(rng, n_out)

    ds = None
    labels = None
    if warm_start or bc_weight > 0.0:
        ds = collect_rule_dataset(track_names, seed, countdown_s)
        labels = [LABEL_MAPS[label_map].get(r, "none") for r in ds["raw"]]
    warm_info = None
    if warm_start:
        policy = warm_start_last_layer(policy, ds["feats"], ds["steers"], ds["throttles"], labels)
        warm_info = {"samples": int(len(labels)), "labels": label_counts(labels),
                     "label_map": label_map}
        log(f"warm start ({label_map}): {len(labels)} rule decisions fitted into the output layer")
    bc = None
    bc_info = None
    if bc_weight > 0.0:
        idx = np.array([OPTIONS.index(lab) for lab in labels], dtype=int)
        keep = ds["legal"][np.arange(len(idx)), idx]
        bc = {"feats": ds["feats"][keep], "idx": idx[keep], "legal": ds["legal"][keep]}
        bc_info = {"samples": int(keep.sum()), "dropped_illegal": int((~keep).sum())}
        log(f"BC term: {bc_info['samples']} decisions, weight {bc_weight}")
    inv_km = float(np.mean([1000.0 / get_track(n).length for n in track_names]))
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

    def task(params, seed_, eval_seed=None):
        return (params, action_space, track_names, seed_ if eval_seed is None else eval_seed,
                normalize_by_length, countdown_s, shape, lap_refs, cfg)

    with mp.Pool(workers) as pool:
        # the starting point (warm start or random init) is a candidate for "best" too
        ev0 = pool.map(_eval_task, [task(theta, 10**6 + seed)])[0]
        score0 = _score(ev0, shape)
        log(f"start point: finished={score0[0]}/{len(track_names)} mean_return={score0[1]:.2f}")
        best.update(score=score0, theta=theta.copy(), gen=-1, eval=ev0)
        for gen in range(generations):
            t0 = time.time()
            frac = gen / max(1, generations - 1)
            sigma = DEFAULTS["sigma_start"] + (DEFAULTS["sigma_end"] - DEFAULTS["sigma_start"]) * frac
            noise = rng.standard_normal((half, n))
            eps = np.vstack([noise, -noise])
            gen_seed = seed * 1000 + gen
            cands = [theta + sigma * e for e in eps]
            results = pool.map(_eval_task, [task(c, gen_seed) for c in cands], chunksize=1)
            fitness = np.array([[t[4] for t in per] for per in results]).mean(axis=1)
            if bc is not None:
                ce = np.array([bc_cross_entropy(TechMLP(n_out, c), bc["feats"], bc["idx"],
                                                bc["legal"]) for c in cands])
                fitness = fitness - bc_weight * RETURN_PER_S * ce * (inv_km if normalize_by_length else 1.0)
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
                ev = pool.map(_eval_task, [task(theta, 10**6 + seed)])[0]
                score = _score(ev, shape)
                log(f"  eval mean params: finished={score[0]}/{len(track_names)} "
                    f"mean_return={score[1]:.2f}")
                if score > best["score"]:
                    best.update(score=score, theta=theta.copy(), gen=gen, eval=ev)

    best_policy = TechMLP(n_out, best["theta"])
    per_track, option_counts = _detail_eval(best_policy, action_space, track_names, 0,
                                            countdown_s)
    shaping_per_track = (_shaping_detail(best_policy, action_space, track_names, countdown_s,
                                         cfg, lap_refs) if shape == "outcome" else None)
    meta = {
        "action_space": action_space,
        "seed": seed,
        "generations_run": generations,
        "population": population,
        "sigma": [DEFAULTS["sigma_start"], DEFAULTS["sigma_end"]],
        "lr": DEFAULTS["lr"],
        "weight_decay": DEFAULTS["weight_decay"],
        "fitness": ("mean shaped return over the training tracks (per km if normalised), "
                    "centred ranks, one seed per generation" if shape == "outcome" else
                    "mean return over the training tracks (per km if normalised), centred "
                    "ranks, one seed per generation"),
        "tracks": list(track_names),
        "countdown_s": countdown_s,
        "normalize_by_length": bool(normalize_by_length),
        "options": list(OPTIONS) if action_space == "options" else None,
        "warm_start": warm_info,
        "label_map": label_map,
        "shape": shape,
        "shaping": asdict(cfg) if shape == "outcome" else None,
        "lap_ref_tol": float(lap_ref_tol),
        "reference_laps": lap_refs if shape == "outcome" else None,
        "bc_weight": float(bc_weight),
        "bc": bc_info,
        "throttle_bias_init": throttle_bias,
        "throttle_bias_fallback_applied": bias_fallback_applied,
        "best_gen": best["gen"],
        "best_eval_finished": best["score"][0] if best["score"] else 0,
        "best_eval_mean_return": best["score"][1] if best["score"] else None,
        "detail_seed": 0,
        "detail_per_track": per_track,
        "detail_option_counts": option_counts,
        "shaping_per_track": shaping_per_track,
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
    ap.add_argument("--shape", choices=SHAPES, default="none",
                    help="none: fitness is the env return; outcome: return + shaping (see module doc)")
    ap.add_argument("--lap-ref-tol", type=float, default=0.10,
                    help="with --shape outcome: lap time may be this fraction over the reference")
    ap.add_argument("--bc-weight", type=float, default=0.0,
                    help="weight of the BC cross-entropy term (options only; 0 = off)")
    ap.add_argument("--label-map", choices=tuple(LABEL_MAPS), default="v1",
                    help="rule label -> option map for the warm start (v2: rapid family = optimise)")
    ap.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    ap.add_argument("--quick", action="store_true", help="3 generations, population 8")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: models/es_tech_options.npz or models/es_tech_keys.npz "
                         "(the options default is a committed file and is refused: pass --out)")
    args = ap.parse_args(argv)

    generations = args.generations if args.generations is not None else (
        QUICK["generations"] if args.quick else DEFAULTS["generations"])
    population = args.population if args.population is not None else (
        QUICK["population"] if args.quick else DEFAULTS["population"])
    train(action_space=args.action_space, generations=generations, population=population,
          seed=args.seed, warm_start=args.warm_start, throttle_bias=args.throttle_bias,
          out=args.out, workers=args.workers, track_names=resolve_tracks(args.tracks),
          normalize_by_length=args.normalize_by_length, countdown_s=args.countdown_s,
          shape=args.shape, lap_ref_tol=args.lap_ref_tol, bc_weight=args.bc_weight,
          label_map=args.label_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
