"""OpenAI-style evolution strategies (gradient-free) trainer for the learned driver.

This is black-box neuroevolution, related to RL but NOT PPO or policy-gradient RL.

Recipe (PLAN.md section 4):
  population 32 (16 antithetic pairs), sigma 0.08 -> 0.03 linear decay, Adam lr 0.03,
  weight decay 0.005, centered-rank fitness shaping, fitness = mean episode return over
  TRAIN_TRACKS with one fixed seed per generation, 60 generations, multiprocessing Pool(4),
  every 5 generations evaluate the mean parameters and keep the best.

Usage:
    python -m kartbot.train [--quick] [--seed S] [--generations G] [--warm-start]
                            [--throttle-bias B] [--tracks SPEC] [--normalize-by-length]
                            [--out PATH] [--force]

--tracks takes the same SPEC as the benchmark (default: train). Writing the committed
models/es_policy.npz with any other track set needs --force.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from kartbot.drivers.policy import DEFAULT_MODEL_PATH, LearnedDriver, MLPPolicy
from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.env import KartEnv, run_episode
from kartbot.tracks import TRAIN_TRACKS, resolve_tracks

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


# ----------------------------------------------------------------- workers
def _eval_task(task):
    """Roll out one parameter vector on each named track. Runs in a worker process.

    Returns one tuple per track: (return, finished, lap_time, progress_frac, fitness).
    fitness = return, or return / (track length / 1000 m) when normalize is set.
    """
    flat, track_names, seed, normalize = task
    driver = LearnedDriver(MLPPolicy(flat))
    out = []
    for name in track_names:
        env = KartEnv(name, seed=seed)
        r = run_episode(env, driver, seed=seed, record=False)
        fit = r["return"] / (env.track.length / 1000.0) if normalize else r["return"]
        out.append((r["return"], r["finished"], r["lap_time"], r["progress_frac"], fit))
    return out


# ------------------------------------------------------------ warm start
def behaviour_clone_last_layer(policy: MLPPolicy, track_names, seed: int,
                               ridge: float = 1e-3) -> MLPPolicy:
    """Least-squares fit of the output layer (w3, b3) to pure pursuit actions.

    Only the last layer is changed; hidden features come from the random init.
    Targets are pre-activations: atanh of steer/throttle, +-2 for drift/boost flags.
    """
    feats, targets = [], []
    pp = PurePursuitDriver()
    for name in track_names:
        env = KartEnv(name, seed=seed)
        obs, _ = env.reset(seed=seed)
        pp.reset()
        done = False
        while not done:
            x = obs.to_vector().astype(np.float64)
            a = pp.act(obs)
            feats.append(policy.hidden(x))
            targets.append([
                math.atanh(float(np.clip(a.steer, -0.97, 0.97))),
                math.atanh(float(np.clip(a.throttle, -0.97, 0.97))),
                2.0 if a.drift else -2.0,
                2.0 if a.boost else -2.0,
            ])
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
    H = np.hstack([np.asarray(feats), np.ones((len(feats), 1))])
    Y = np.asarray(targets)
    A = H.T @ H + ridge * np.eye(H.shape[1])
    W = np.linalg.solve(A, H.T @ Y)           # (HIDDEN+1, 4)
    flat = policy.get_flat()
    new = MLPPolicy(flat)
    new.arrays["w3"][:] = W[:-1]
    new.arrays["b3"][:] = W[-1]
    return new


# ---------------------------------------------------------------- utilities
def centered_ranks(x: np.ndarray) -> np.ndarray:
    """Map fitness to centred ranks in [-0.5, 0.5]. Tied fitnesses share their average rank,
    so an all-equal generation gives a zero gradient instead of an index-order bias."""
    x = np.asarray(x, dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    # rank of each unique value = mean of the positions it occupies in sorted order
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    avg_pos = starts + (counts - 1) / 2.0
    ranks = avg_pos[inv]
    return ranks / max(1, len(x) - 1) - 0.5


def _summarise(results):
    """results: list over candidates of list over tracks of tuples."""
    fitness = np.array([[t[4] for t in per] for per in results])   # (P, tracks)
    finished = np.array([[t[1] for t in per] for per in results])  # (P, tracks)
    return fitness.mean(axis=1), finished.sum(axis=1)


def train(generations: int = DEFAULTS["generations"], population: int = DEFAULTS["population"],
          seed: int = 0, warm_start: bool = False, throttle_bias: float = 0.0,
          out: str | Path = DEFAULT_MODEL_PATH, workers: int = DEFAULTS["workers"],
          eval_every: int = DEFAULTS["eval_every"], log=print, track_names=None,
          normalize_by_length: bool = False, force: bool = False) -> dict:
    track_names = tuple(track_names) if track_names is not None else tuple(TRAIN_TRACKS)
    if population % 2:
        raise ValueError("population must be even (antithetic pairs)")
    if (Path(out).resolve() == Path(DEFAULT_MODEL_PATH).resolve()
            and track_names != tuple(TRAIN_TRACKS) and not force):
        raise ValueError(
            f"refusing to overwrite {DEFAULT_MODEL_PATH} with a model trained on "
            f"{list(track_names)}; use a different --out, or --force")
    t_start = time.time()
    rng = np.random.default_rng(seed)
    policy = MLPPolicy.random_init(rng, throttle_bias=throttle_bias)
    if warm_start:
        policy = behaviour_clone_last_layer(policy, track_names, seed=seed)
        log("warm start: behaviour-cloned pure pursuit into output layer")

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
        for gen in range(generations):
            t0 = time.time()
            frac = gen / max(1, generations - 1)
            sigma = DEFAULTS["sigma_start"] + (DEFAULTS["sigma_end"] - DEFAULTS["sigma_start"]) * frac
            noise = rng.standard_normal((half, n))
            eps = np.vstack([noise, -noise])                      # antithetic pairs
            gen_seed = seed * 1000 + gen                          # one fixed seed per generation
            tasks = [(theta + sigma * e, track_names, gen_seed, normalize_by_length) for e in eps]
            results = pool.map(_eval_task, tasks, chunksize=1)
            fitness, fin = _summarise(results)
            ever_finished += int(fin.sum())

            # OpenAI-ES gradient estimate with centred ranks
            u = centered_ranks(fitness)
            grad = (u @ eps) / (population * sigma)
            grad -= DEFAULTS["weight_decay"] * theta              # weight decay term
            # Adam ascent step
            m = adam_b1 * m + (1 - adam_b1) * grad
            v = adam_b2 * v + (1 - adam_b2) * grad * grad
            mh = m / (1 - adam_b1 ** (gen + 1))
            vh = v / (1 - adam_b2 ** (gen + 1))
            theta = theta + DEFAULTS["lr"] * mh / (np.sqrt(vh) + adam_eps)

            # fallback: nobody completes a lap by the cut-off -> raise throttle output bias
            if (not bias_fallback_applied and gen + 1 == DEFAULTS["bias_fallback_gen"]
                    and ever_finished == 0):
                p = MLPPolicy(theta)
                p.arrays["b3"][1] += DEFAULTS["throttle_bias_fallback"]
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
                ev = pool.map(_eval_task,
                              [(theta, track_names, 10**6 + seed, normalize_by_length)])[0]
                score = (sum(1 for t in ev if t[1]), float(np.mean([t[0] for t in ev])))
                log(f"  eval mean params: finished={score[0]}/{len(TRAIN_TRACKS)} "
                    f"mean_return={score[1]:.2f}")
                if best["score"] is None or score > best["score"]:
                    best.update(score=score, theta=theta.copy(), gen=gen, eval=ev)

    best_policy = MLPPolicy(best["theta"])
    meta = {
        "seed": seed,
        "generations_run": generations,
        "population": population,
        "sigma": [DEFAULTS["sigma_start"], DEFAULTS["sigma_end"]],
        "lr": DEFAULTS["lr"],
        "weight_decay": DEFAULTS["weight_decay"],
        "fitness": "mean return over the training tracks, centred ranks, one seed per generation",
        "tracks": list(track_names),
        "normalize_by_length": bool(normalize_by_length),
        "warm_start": bool(warm_start),
        "throttle_bias_init": throttle_bias,
        "throttle_bias_fallback_applied": bias_fallback_applied,
        "best_gen": best["gen"],
        "best_eval_finished": best["score"][0] if best["score"] else 0,
        "best_eval_mean_return": best["score"][1] if best["score"] else None,
        "best_eval_per_track": [
            {"track": name, "finished": bool(t[1]), "lap_time": t[2], "return": t[0]}
            for name, t in zip(track_names, best["eval"] or [])
        ],
        "train_wall_s": round(time.time() - t_start, 1),
        "history_last": history[-1] if history else None,
    }
    path = best_policy.save(out, meta=meta)
    log(f"saved best policy (gen {best['gen']}) to {path}")
    return {"path": str(path), "meta": meta}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train the learned driver with OpenAI-ES.")
    ap.add_argument("--quick", action="store_true", help="3 generations, population 8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--population", type=int, default=None)
    ap.add_argument("--warm-start", action="store_true",
                    help="behaviour-clone pure pursuit into the output layer before ES")
    ap.add_argument("--throttle-bias", type=float, default=0.0,
                    help="initial bias on the throttle output")
    ap.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    ap.add_argument("--tracks", default="train",
                    help="same SPEC as the benchmark: train (default), maps, everything, names")
    ap.add_argument("--normalize-by-length", action="store_true",
                    help="divide each track's return by its length in km (default off)")
    ap.add_argument("--force", action="store_true",
                    help="allow writing the committed models/es_policy.npz with other tracks")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    args = ap.parse_args(argv)

    generations = args.generations or (3 if args.quick else DEFAULTS["generations"])
    population = args.population or (8 if args.quick else DEFAULTS["population"])
    train(generations=generations, population=population, seed=args.seed,
          warm_start=args.warm_start, throttle_bias=args.throttle_bias, out=args.out,
          workers=args.workers, track_names=resolve_tracks(args.tracks),
          normalize_by_length=args.normalize_by_length, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
