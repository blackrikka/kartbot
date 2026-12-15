# KartBot

A kart-racing simulator with two drivers: a rule-based pure-pursuit driver and a learned driver
trained by gradient-free neuroevolution. The real-game adapter is included but has **never been
run against the real game**.

> ## Real game warning
>
> - Automating KartRider online play very likely violates the publisher's terms of service and
>   can get accounts banned. Do not use this code on online play.
> - The real-game adapter (`kartbot/real/`) is intended for offline or time-trial use only, and
>   that is still at your own risk.
> - It is screen capture and keyboard output only. It reads no game memory, does not touch the
>   game process, does not inject input, does not randomise or humanise input timing, and
>   contains no anti-cheat or detection evasion. None of those features will be added.
> - The adapter is **UNTESTED against the real game**. Every file in `kartbot/real/` says so.
>   Its perception was only unit-tested on synthetic images rendered from simulated tracks.
> - The F12 kill switch and the key release on exit are safety features. Do not remove them.

## Install and quickstart

Requires Python 3.11 or newer. Tested with Python 3.13.

```bash
pip install -e ".[dev]"          # numpy, matplotlib, pytest
pytest -q                        # 74 tests, a few seconds
python -m kartbot.benchmark      # all drivers x all tracks -> results/ (about 3 s)
python -m kartbot.train --quick  # 3-generation smoke test of the learned driver (under 1 s)
python -m kartbot.train --seed 0 # full training run, about 80 s on 4 cores; writes models/es_policy.npz
```

The real-game extra is optional and only needed for live keyboard output and screen capture:
`pip install -e ".[real]"`. The sim, the tests and the benchmark do not need it.

`models/es_policy.npz` is committed, so `python -m kartbot.benchmark` works without training.

## Architecture

```
kartbot/tracks.py, track.py   geometry: centreline, edges, project(), raycast()
        |
kartbot/physics.py            step_kart()  (kart dynamics)
        |
kartbot/env.py                KartEnv.reset/step, reward, laps, run_episode()
        |  Observation (types.py)            ^  Action (types.py)
        v                                   |
Driver.act(obs) -----------------------------+
   drivers/pure_pursuit.py    rule-based
   drivers/policy.py          numpy MLP + LearnedDriver (weights: models/es_policy.npz)
        ^
kartbot/train.py              OpenAI-ES trainer -> models/es_policy.npz
kartbot/benchmark.py          all drivers x all tracks -> results/

Real-game adapter (UNTESTED against the real game):
  screen minimap (mss)
    -> real/perception.py     road mask -> rays, centreline, lateral -> Observation
    -> Driver.act(obs)        pure_pursuit or learned
    -> real/keys.py           dry_run | pydirectinput | pynput -> keyboard
  real/game_env.py            RealGameEnv: 3 s countdown, F12 kill switch, --dry-run
```

## The simulator

### Physics (`kartbot/physics.py`, `KartParams` defaults)

SI units, dt = 0.05 s (20 Hz), explicit Euler. Update order: throttle/brake, yaw, grip lerp,
drag and caps, position.

| Group | Parameters |
|---|---|
| Speed and drag | vmax 30 m/s; accel 10; brake 25; drag 0.04 x v; no reverse |
| Steering | yaw_max 2.2 rad/s, scaled by min(1, v/6) |
| Grip | grip 10 /s: rate at which velocity direction lerps toward heading |
| Drift | when drift is on and v > 12: grip 2.5 /s, yaw x1.5, speed loss 4 %/s, charge +0.7/s (cap 1) |
| Boost | a full charge gives 1.5 s of boost and resets the charge; a boost pad gives at least 1.0 s; during boost accel +15 and vmax 40 |
| Off-track | when abs(lateral) > width/2 (7 m): speed cap 10, drag x4 |

### Reward and termination (`kartbot/env.py`)

| Term | Value |
|---|---|
| progress | +0.1 per metre of forward progress |
| time | -0.02 per step |
| off-track | -0.5 x dt per step while off-track |
| off-track termination | -5 when off-track > 1 s cumulative or > 3 m beyond the edge |
| lap completed | +20 + 0.5 x (max_time - lap_time) |

Eight checkpoints at equal arc-length fractions must be crossed in order, so shortcuts do not
count. Truncation after 3 s with no progress, or at max_time (default 2.5 x length / 15 m/s).

### Tracks

Five tracks, each 400-1200 m with 1-2 boost pads. `TRAIN_TRACKS` = oval, kidney, chicane.
`HELDOUT_TRACKS` = hairpin, snake. The held-out tracks are used only for reporting.

### Observation

`Observation` (`kartbot/types.py`): 9 ray distances to the edge (-90 to +90 deg relative to
heading, capped at 50 m), speed, heading error, lateral offset, the centreline at 5, 10, 15, 25
and 35 m, drift charge and the boost flag. `to_vector()` gives a fixed 24-element float vector.

## Drivers

**Pure pursuit** (`kartbot/drivers/pure_pursuit.py`). Rule-based. It uses only `centerline_ahead`.
Lookahead = clip(0.5 v + 5, 6, 30) m. Steering = clip(2.0 x angle / 0.6, -1, 1). Target speed
from the Menger curvature of the three farthest points, with a 16 m/s^2 lateral limit. Drifts
when the angle exceeds 0.35 rad above 15 m/s, and boosts when charged and steering gently. The
gains are the PLAN values and were not tuned.

**Learned driver: OpenAI-ES neuroevolution, not PPO.** `kartbot/train.py` trains a 24-32-32-4
tanh MLP with a numpy-only, gradient-free black-box optimiser. It uses antithetic sampling,
centred-rank fitness, Adam, and population 32 over 60 generations, parallelised on 4 processes.
It is related to reinforcement learning but is **not** PPO or any policy-gradient method.
The committed model is the best checkpoint from generation 49 (checkpoints every 5 generations,
selected on training tracks only).

### Driver behaviour (measured here, seed 0)

The learned driver exploits the drift and boost mechanic. Its faster lap times therefore are
not like-for-like with pure pursuit, which drifts almost never.

| driver | track | drift (fraction of steps) | boost active (fraction of steps) | top speed (m/s) |
|---|---|---|---|---|
| pure_pursuit | oval | 0.00 | 0.24 | 29.8 |
| pure_pursuit | snake | 0.00 | 0.11 | 29.8 |
| learned_es | oval | 0.99 | 0.80 | 40.0 |
| learned_es | chicane | 1.00 | 0.82 | 40.0 |
| learned_es | snake | 0.97 | 0.85 | 40.0 |
| learned_es | hairpin | 0.96 | 0.62 | 40.0 |

Pure pursuit ranges from 0 to 2 % drift across all tracks. The learned driver ranges from 96 to
100 % drift and reaches 40 m/s, which is the boost cap.

## Results

Copied from `results/results.md` (seeds 0, 1, 2; the table is regenerated by `python -m kartbot.benchmark`).

Completion rate (finished laps / episodes):

| driver | oval (train) | kidney (train) | chicane (train) | hairpin (heldout) | snake (heldout) |
|---|---|---|---|---|---|
| pure_pursuit | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| learned_es | 3/3 | 3/3 | 3/3 | 0/3 | 3/3 |

Mean lap time, s (finished episodes only; DNF = none finished):

| driver | oval (train) | kidney (train) | chicane (train) | hairpin (heldout) | snake (heldout) |
|---|---|---|---|---|---|
| pure_pursuit | 18.7 | 20.7 | 20.6 | 19.6 | 30.1 |
| learned_es | 13.6 | 15.5 | 15.2 | DNF | 23.6 |

How to read these numbers:

1. **Learned driver lap times are not like-for-like.** It drifts and boosts almost all the time
   (see the table above). Pure pursuit does neither. The lap-time gap comes from that mechanic.
2. **Seeds are close to one sample per driver-track.** Only the start position changes between
   seeds (+-0.5 m lateral, +-0.05 rad heading); the physics is deterministic. Completion rates
   are therefore effectively one sample per driver-track. Lap times differ by at most a few
   tenths of a second (for example, learned_es on snake: 23.45 to 23.75 s).
3. **The learned driver fails the held-out hairpin track (0/3).** It stops at about half of the
   lap (progress 0.50). The reported cause is going off-track at the 10 m U-turn at about 40 m/s.
   That diagnosis was not re-checked for this README. Training used the three train tracks only,
   so this is a generalisation failure, not a bug in evaluation.
4. Learned-driver lap times on the training tracks are shorter than pure pursuit's, and this
   should not be read as learned driving being better.

## Real-game adapter (UNTESTED against the real game)

`kartbot/real/` has four modules:

- `perception.py`: pure numpy. `road_mask_from_rgb` (HSV threshold), `rays_from_mask`,
  `centerline_from_mask`, `lateral_from_mask`, `estimate_shift` (phase correlation, for speed) and
  `obs_from_frame`. Tested only on synthetic frames. On a simulated oval the rays match
  `Track.raycast` within 1.5 m at 3 poses (worst case 0.79 m). On the kidney track the worst case is
  1.30 m, which is close to the limit. The test does not cover kidney.
- `keys.py`: `KeyController` with backends `dry_run`, `pydirectinput` (Windows) and `pynput`.
  Steering is time-sliced PWM over a 3-frame window. Throttle above +0.2 holds Up and below -0.2
  holds Down. Drift is Shift and boost is Ctrl. Every held key is released in `finally` and at exit.
- `game_env.py`: `RealGameEnv`, which captures the minimap with mss, runs at about 20 Hz, has a
  3 s countdown and an F12 kill switch, and sends keys. It refuses to send live keys without a
  working kill switch. `--dry-run` captures and prints the key events without sending any.
- `config_example.json`: placeholder calibration. Keys starting with `_` are comments.

### Limitations of the real adapter

- **Sim-to-real gap is large.** Simulated observations are exact. Real ones come from noisy
  pixels, and the speed estimate is quantised to 1 px per frame and approximate.
- Drift charge and the boost flag are not visible on the minimap. The adapter passes 0 and False,
  so the learned driver, which takes those inputs, will behave differently than in simulation.
- Perception assumes a rotating minimap with the kart fixed pointing up. If the minimap does not
  rotate, the adapter will not work.

### Calibration steps for `config_example.json`

1. **Capture region.** Take a screenshot of the game. Set `capture.monitor` (left, top, width,
   height) to the minimap rectangle in screen pixels.
2. **Road colour.** Pick the road and background colours from the cropped image, convert them to
   HSV (hue in degrees, saturation and value in [0, 1]), and set `perception.hsv_road_lo` and
   `hsv_road_hi`. Check the threshold by saving `road_mask_from_rgb(frame, lo, hi)` as an image and
   inspecting it.
3. **Kart position.** Find the kart marker in the crop. Set `perception.kart_px` to its (column, row).
4. **Scale.** Set `perception.px_per_m`. Measure it from a known in-game distance, such as the
   track width, in minimap pixels.
5. **Heading.** Keep `kart_heading_rad` at pi/2 for a rotating minimap with the kart pointing up.
6. **Key map.** Set `keys.keymap` to the game's bindings. Drift and boost are Shift and Ctrl by default.
7. **Dry run.** Run `python -m kartbot.real.game_env --config <file> --driver pure_pursuit --dry-run`
   with the game visible. Check the key events it prints against what the driver should do, and
   check that the mask and centreline match the road. Stop with F12.
8. Only after steps 1 to 7 pass, consider a live run. Use offline or time-trial play only.

## Layout

```
kartbot/
  types.py  track.py  tracks.py  physics.py  env.py
  drivers/  pure_pursuit.py  policy.py
  train.py  benchmark.py
  real/     perception.py  keys.py  game_env.py  config_example.json   (UNTESTED)
models/es_policy.npz     committed trained weights
results/                 generated by the benchmark (gitignored)
tests/                   pytest suite
docs/PLAN.md             design notes
```
