"""Run the legacy sim with pure pursuit on a track (optionally a calibrated one) and print its lap
times next to the user's. The sim has no gravity, no input latency and a linear drag; this is a
model estimate, NOT a validation of the physics.

    python -m kartbot.calib.simcheck --track NAME [--track-json PATH] [--params-override P]
           [--laps 2] [--user-times 46.12,45.87]

--track NAME resolves via kartbot.tracks.get_track (built-ins and imported maps). A calibrated
track written by `fit --write-track` is loaded with --track-json PATH; nothing is written into
kartbot/maps. The override is read only with --params-override and applies to DEFAULT_PARAMS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kartbot.calib.writers import load_override
from kartbot.drivers.pure_pursuit import PurePursuitDriver
from kartbot.env import KartEnv
from kartbot.physics import DEFAULT_PARAMS
from kartbot.tracks import get_track, load_track_json
from kartbot.types import Action

DISCLAIMER = ("sim estimate only: legacy physics with pure pursuit. Not a validation of the physics "
              "and not comparable with a human leaderboard time until the calibration is checked.")


def simulate_lap_times(track, params, laps: int, seed: int = 0, max_steps: int | None = None) -> dict:
    env = KartEnv(track, params, laps=laps, terminate_offtrack=False, seed=seed)
    obs, info = env.reset(seed=seed)
    drv = PurePursuitDriver()
    limit = max_steps or int(env.max_time / params.dt) + 20
    done = trunc = False
    for _ in range(limit):
        act = drv.act(obs)
        obs, _, done, trunc, info = env.step(Action(steer=act.steer, throttle=act.throttle,
                                                    drift=bool(act.drift), boost=bool(act.boost)))
        if done or trunc:
            break
    return {"lap_times_s": [float(x) for x in info["lap_times"]], "finished": bool(info["finished"]),
            "total_s": float(sum(info["lap_times"]))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kartbot.calib.simcheck", description=DISCLAIMER)
    ap.add_argument("--track", required=True, help="track name (built-in or imported map)")
    ap.add_argument("--track-json", help="load this kartbot-track JSON instead of the registry")
    ap.add_argument("--params-override", help="kartbot-params-override/1 file (read only)")
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--user-times", help="your lap times in seconds, comma separated, for comparison")
    args = ap.parse_args(argv)
    try:
        track = load_track_json(args.track_json) if args.track_json else get_track(args.track)
        params = DEFAULT_PARAMS
        if args.params_override:
            params = load_override(args.params_override, DEFAULT_PARAMS)
    except (KeyError, ValueError, OSError) as exc:
        print(f"simcheck refused: {exc}")
        return 2
    res = simulate_lap_times(track, params, args.laps)
    print(DISCLAIMER)
    print(f"track {track.name}: length {track.length:.2f} m, laps {args.laps}, "
          f"override {'yes' if args.params_override else 'no (DEFAULT_PARAMS)'}")
    print("sim lap times (s): " + ", ".join(f"{x:.2f}" for x in res["lap_times_s"])
          + f"; total {res['total_s']:.2f} s" + ("" if res["finished"] else " (did not finish)"))
    if args.user_times:
        user = [float(x) for x in args.user_times.split(",") if x.strip()]
        print("your lap times (s): " + ", ".join(f"{x:.2f}" for x in user)
              + f"; total {sum(user):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
