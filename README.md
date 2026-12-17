# KartBot

A kart-racing simulator with two drivers: a rule-based pure-pursuit driver and a learned driver
trained by gradient-free neuroevolution. The real-game adapter is included but has **never been
run against the real game**.

> ## Real game warning
>
> - Automating KartRider online play very likely violates the publisher's terms of service (ToS)
>   and can get accounts banned. Do not use this code on online play.
> - The real-game adapter (`kartbot/real/`) is intended for offline or time-trial use only, and
>   that is still at your own risk. You run it on your own PC, on your own account, and you
>   carry the risk.
> - Only the legacy drivers (`pure_pursuit`, `learned`) can be used with it. The technique
>   physics in `kartbot/tech/` needs drift and boost state that the screen does not show.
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
pytest -q                        # 310 tests, under a minute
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
    -> real/session.py        watchdog, action filter, CSV/PNG logging, run_session
    -> real/keys.py           dry_run | pydirectinput | pynput -> keyboard
  real/cli.py                 python -m kartbot.real: check, calibrate, dryrun, run, replay
  real/game_env.py            RealGameEnv (legacy loop): 3 s countdown, F12, --dry-run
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

## Technique simulation (experimental)

Opt-in, separate physics in `kartbot/tech/` (used only through `TechKartEnv`). It models some
KartRider driving techniques (drift states, instant boost, cutting, drag taps, link, momentum,
start boost) on top of the legacy kart. **Every technique number in this section is a guess.**
The mechanics come from a community wiki page for the PC game, which says itself that it may
contain wrong statements. The model is a plausible sim of those mechanics, **not the real game's
physics**; real-game frame timing is unverified. `kartbot/real/`, the legacy physics, the committed
policies `models/es_policy.npz` and `models/es_policy_village.npz`, and the default benchmark
output are unchanged. Design and the full list of guessed values: `docs/TECH_PLAN.md`,
`kartbot/tech/params.py`.

### What is modelled

- Input is key-level: each 20 Hz control step has 4 physics substeps of 12.5 ms, and each substep
  has key states (up, down, left, right, Shift, booster, up2). Steering uses press order (the most
  recent arrow still held wins). Legacy `Action`s are turned into keys by sigma-delta PWM, which can
  create accidental arrow edges; the env counts them.
- States GRIP, DRIFT (Shift held) and SLIDE (Shift released). Drift class (short / optimised /
  full) comes from how long Shift was held and the maximum slip angle.
- Gauge (boosters at 1.0, max 2), momentum T, instant-boost windows opened at drift end, link,
  cutting and new cutting with the swallow window, drag taps, regrip speed loss, start boost in a
  countdown window before GO.

### Scope

| Technique | In scope? | Model |
|---|---|---|
| Full / short / optimised drift | yes | class by Shift time and max slip; speed loss grows with slip |
| Instant boost | yes | release and re-press a forward key inside a window after a non-short drift |
| Rapid-fire drifting | yes | gauge bonus per drift start, decaying with hold time; windows stay open |
| Drag / tapping, U-turn drag | yes | drift-side arrow taps in SLIDE add speed |
| Link drift | yes | second forward key `up2` extends a running instant boost |
| Cutting, new cutting | yes | counter-drift via Shift press or arrow flip; swallowed within 0.25 s |
| Momentum | yes | signed T builds in drifts, decays, lifts yaw and gauge gain |
| Double drift, short-full, full-short, twisting, rapid drag, 2 drifts + 3 instant boosts | emergent / stats only | no dedicated mechanic; the stats classifier recognises the first four patterns (twisting is never reported) |
| Spin turn | experimental | release forward while drifting: more yaw, less grip |
| Start boost | yes | window -0.10..+0.05 s around GO (countdown 1 s) |
| Fast start boost, fast rapid-fire | excluded / stats only | the wiki calls one luck-based, the other strictly worse |
| Defence, straight boost, deliberate crash, draft, distance keeping, dual boost | excluded | need several karts |
| Exceed, two-booster build, Neel build | excluded | engine-specific, build or page not provided |
| Jumps, flat-ground condition | n/a | 2D sim |

### Running it

```
pytest -q                                              # includes the tech tests
python -m kartbot.benchmark --physics tech --tech-stats --seeds 0 1 2 --tracks everything --out results
python -m kartbot.benchmark --physics tech --tech-stats --countdown-s 0 --seeds 0 1 2 \
       --tracks everything --out results/tech_countdown0            # countdown off
python -m kartbot.train_tech --action-space options --tracks oval,kidney,chicane,village_elevated_rush \
       --normalize-by-length --seed 0 --generations 60 --out models/es_tech_options.npz   # about 4 min, 4 cores
python -m kartbot.train_tech --action-space keys --tracks oval,kidney,chicane,village_elevated_rush \
       --normalize-by-length --seed 0 --generations 30 --out models/es_tech_keys.npz      # ablation
python -m kartbot.train_tech --quick                   # smoke test, a few seconds
python -m kartbot.tech.video --track village_elevated_rush --driver tech_rule --out media/tech_village_elevated_rush.mp4
python -m kartbot.tech.video --track hairpin --driver tech_rule --out media/tech_hairpin.mp4
```

The benchmark writes `results_tech.csv`, `results_tech.md` and, with `--tech-stats`,
`tech_stats.csv` (counts and seconds per technique, per completed lap). Those files live under
`results/`, which is gitignored; the tables below are copied from them. The option policy is
used if `models/es_tech_options.npz` exists; `tech_options_warmstart` uses
`models/es_tech_options_warmstart.npz`, the least-squares warm start alone, made with
`python -m kartbot.train_tech --action-space options --tracks oval,kidney,chicane,village_elevated_rush --normalize-by-length --generations 0 --out models/es_tech_options_warmstart.npz`.

The video shows the drift state, speed and slip, the drift gauge and boosters, signed momentum T,
the instant-boost window and running instant boost, the boost timer, and the technique label
active now. It is rendered at the 20 Hz control rate (real time).

### Option policy and the training recipe

`tech_options` is an MLP 38 -> 32 -> 32 -> 10. It outputs steer, throttle and eight option logits
(none, short, optimise, full, newcut, drag tap, instant-boost fire, booster). A macro executor
takes a decision only at a control-step boundary, masks illegal options from the observation (no
drift start when slow or swallowed, no drag tap outside SLIDE, no fire without an open window, no
booster without one), and runs the chosen macro with its sub-step timing. The countdown start boost
is run by the executor, not learned. Warm start: a class-balanced least-squares fit of the output
layer to TechRuleDriver's decisions, then the same OpenAI-ES recipe as `kartbot/train.py`
(population 32, sigma 0.08 to 0.03, Adam, centred ranks, Pool(4)). The fitness is the unchanged
environment return, divided by track length in km here (`--normalize-by-length`). The start point
(warm start or random init) is also a candidate for the saved "best" policy.

Warm-start weighting: the rule drifts rarely on the train tracks, so an unweighted fit learns
"cruise" only. Weighting each sample by the inverse frequency of its label fixed this.

### Results (seeds 0, 1, 2; countdown 1 s; every track)

Completion rate and mean lap time, from `results/results_tech.md`. Legacy drivers run on both
physics. `oval`, `kidney`, `chicane` are the train split; `hairpin` and `snake` are held out. The
village map is an imported map that was in the option policy's training set, so its column is not
a held-out result.

| driver (physics) | oval | kidney | chicane | hairpin (held out) | snake (held out) | village (in training) |
|---|---|---|---|---|---|---|
| pure_pursuit (legacy) | 3/3, 18.7 s | 3/3, 20.7 s | 3/3, 20.6 s | 3/3, 19.6 s | 3/3, 30.1 s | 3/3, 44.5 s |
| pure_pursuit (tech) | 3/3, 17.6 s | 3/3, 19.6 s | 3/3, 19.5 s | 0/3, DNF | 3/3, 28.7 s | 3/3, 43.0 s |
| learned_es (legacy) | 3/3, 13.6 s | 3/3, 15.5 s | 3/3, 15.2 s | 0/3, DNF | 3/3, 23.6 s | 0/3, DNF |
| learned_es (tech) | 3/3, 16.2 s | 0/3, DNF | 0/3, DNF | 0/3, DNF | 0/3, DNF | 0/3, DNF |
| tech_rule (tech) | 3/3, 17.4 s | 3/3, 19.5 s | 3/3, 19.3 s | 3/3, 17.2 s | 3/3, 28.1 s | 3/3, 40.6 s |
| **tech_options** (ES, tech) | 3/3, 14.4 s | 3/3, 17.4 s | 3/3, 16.6 s | 0/3, DNF | 3/3, 23.4 s | 3/3, 32.1 s |
| tech_options_warmstart (no ES) | 3/3, 16.9 s | 0/3, DNF | 2/3, 19.1 s | 0/3, DNF | 0/3, DNF | 1/3, 50.4 s |
| tech_keys (raw-key ablation) | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |

Techniques per completed lap (tech physics, all six tracks, seeds 0 to 2):

| driver | drift short | drift optimised | drift full | instant boost | rapid fire | drag | link | cutting | new cutting | start boost | distinct of 11 | accidental events / episode |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tech_rule | 0.00 | 11.44 | 0.39 | 7.67 | 2.28 | 0.00 | 0.17 | 1.28 | 0.44 | 1.00 | 8 | 0.0 |
| tech_options (ES) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1 | 0.0 |
| tech_options_warmstart | 19.67 | 4.67 | 0.00 | 4.67 | 3.17 | 0.17 | 0.00 | 0.50 | 0.00 | 1.00 | 7 | 0.0 |
| learned_es (legacy policy on tech) | 0.00 | 0.00 | 2.33 | 0.00 | 1.00 | 1.00 | 0.00 | 0.00 | 9.33 | 0.00 | 4 | 12.5 |

The learned_es row has only 3 completed laps in total, so its per-lap counts are not meaningful.

Countdown off (`--countdown-s 0`, no start boost, lap time from reset): completion is the same
except tech_options_warmstart, which finishes 9/18 episodes instead of 6/18. Lap times are about
1 to 2 s longer for the tech-physics drivers, which lose the start boost; the legacy drivers are
unchanged. Full table: `results/tech_countdown0/results_tech.md`.

### Caveats

- **The option policy is faster than the rule driver, but it does not use techniques.** Its best
  checkpoint (generation 59) takes no drift, instant boost or drag at all. In the seed 0 detail run
  it made 1611 `none` decisions, 76 waits and 4 start boosts, and no other option. The ES return
  favours the faster line it found, which uses no drifts. I did not isolate why drifts lose time
  on these tracks in this model. The lap-time gap is therefore a controller gap, not a technique
  gain. The rule driver with its straight-line
  techniques switched off (`TechRuleDriver(d_straight=-1.0)`, one-off check on seed 0, not saved)
  (start boost kept) takes 17.65 s on oval against 17.35 s with them: in this model the techniques
  are worth 0.3 s on oval and 2.7 s on the village map. The option policy's speed advantage is about 3 s on oval, and it
  does not come from techniques.
- **The warm-start policy shows the executor can use techniques, but ES does not keep them.**
  Without ES it uses short drifts, instant boosts, rapid fire and drag taps, but it only finishes
  6 of 18 episodes.
- **Keys ablation: nothing finished.** Raw key-level ES (30 generations, random init) learned
  almost no driving. This matches the plan: sub-step timing cannot be found by this search.
- **Legacy policies do not transfer to tech physics.** The legacy-trained `learned_es` finishes
  oval but not kidney, chicane or village on tech physics, with 12.5 accidental technique events
  per episode from PWM steering. The rule-based pure pursuit fails hairpin on tech physics (0/3).
- **Held-out generalisation:** `tech_options` fails on hairpin (0/3, the same as pure pursuit on
  tech physics); it completes snake.
- **Countdown comparability:** tech physics starts 1 s before GO and gives a start boost in a
  window around GO; lap time is counted from GO. Legacy episodes have no countdown and no start
  boost, and their lap time counts from reset, which is the race start in that physics. The table
  above uses the countdown; the countdown-off table is in `results/`.
- **Instant boost and link seconds in `tech_stats.csv` are nominal** (the window length), not a
  measured speed gain.
- All of these numbers depend on the guessed values in `kartbot/tech/params.py`. Changing a guess
  can change the ranking, and it has not been checked against the real game.

## Real-game adapter (UNTESTED against the real game)

**Nothing in this section has been run against the real game.** The adapter was written and
tested on a Linux machine with no game, no Windows, and no screen. Its perception was tested on
synthetic images rasterised from simulated tracks. Every number below is a guess until a
calibration on the user's own PC says otherwise.

What it does: capture a minimap region with `mss`, extract an Observation (road mask, rays,
centreline, lateral offset), run a driver, and send keyboard keys through the OS keyboard API.
It reads no game memory, does not touch the game process, injects no input, does not randomise
or humanise input timing, and contains no anti-cheat or detection evasion. None of those will be
added.

### Commands

`python -m kartbot.real <command>`

| Command | Sends keys? | What it does |
|---|---|---|
| `check` | never | OS, Python, imports (mss, pynput, pydirectinput), screen size, Windows DPI scale, 1 s F12 listener self-test, advice. Exit 0 or 1. |
| `calibrate --image shot.png [--roi x,y,w,h] --kart u,v --width-px N --config c.json` | never | Suggests the road HSV range from a patch just ahead of the kart, sets px_per_m from the road width, writes `calib/calib_<UTC>_overlay.png`, and merges the result into the config after writing a timestamped backup. If `--kart` or `--width-px` is missing, it opens an interactive picker; with no display it stops and asks for the values, so `--no-gui` with `--roi`, `--kart` and `--width-px` is the route without a GUI. `--grab --monitor L,T,W,H` grabs one frame instead of reading a file. |
| `dryrun --config c.json --driver pure_pursuit --seconds 60` | never (dry_run backend) | Live capture. Prints one line per frame: observation, action, and the keys it WOULD press. Writes `runs/real_<UTC>/`. Warns if the loop is under 18 Hz or p95 latency is over 75 ms. |
| `run --config c.json --driver pure_pursuit [--steer-only] [--no-drift] --max-seconds 60` | **yes, live** | Prints the warning and asks you to type `yes` (or `--i-understand`). Refuses to start without a working F12 kill switch. 3 s countdown. Stops on F12, on max seconds, on Ctrl+C, on the watchdog (no road, or stuck), and releases every key on every exit. |
| `replay <png_dir or session_dir> --config c.json --driver pure_pursuit` | never (dry_run backend) | Offline. Feeds saved PNG frames through the same loop with a fake clock at the config rate. Writes a new `runs/replay_<UTC>/`, with overlays. |

Flags worth knowing:

- `--no-drift` is the default: drift and boost are forced off. The adapter cannot see the drift
  charge, so the drift and boost decisions of the drivers are guesses. `--allow-drift` turns them on.
- `--steer-only` (for `run`) sends only the steering keys. You hold Up and drift yourself. Only
  the left and right keys are ever pressed or released by the adapter.
- `--save-every N` writes `raw/` and `overlay/` PNGs every N frames (default 5, 0 for none).

### Windows setup

Install Python 3.11 or newer from python.org, then, in the repository folder:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,real]"
python -m pytest -q
python -m kartbot.real check
```

`pydirectinput` is installed only on Windows by the `real` extra. `run_kartbot.bat` is a menu
over the same commands (check, calibrate, dryrun, run steer-only). It copies
`kartbot\real\config_example.json` to `kartbot\real\my_config.json` on first use. Edit that copy;
the example file stays as it is.

Before you start: set the Windows display scale to 100 %, run the game in windowed or borderless
mode at 1280x720, keep the minimap at a fixed size and position, and use offline or time-attack
play only.

### First-test checklist

Do these in order. Stop at the first failure and send back what you have (see "What to send back").

1. `python -m kartbot.real check`. Exit 0 expected. Press F12 during the listener test and confirm
   it is seen.
2. Take a screenshot of the game with the minimap visible. Run `calibrate` on it (the GUI asks
   for the ROI, the kart and the road edges). Open `calib\..._overlay.png`: the road mask must
   match the road, and the kart marker must sit on the kart. Then grab twice during a turn. If the
   minimap stays north-up, this adapter cannot work and the rest is moot.
3. `dryrun --seconds 60` while you drive by hand (no keys are sent). Check that `on_road` is 1,
   `rf` (road_frac) is sensible, the rays look right, and the loop rate is at least 18 Hz.
4. `replay` the dryrun session directory. The output should match step 3 frame for frame.
5. `run --steer-only --no-drift --max-seconds 20`, with you holding Up in the game. The bot should
   steer only, and F12 should stop it at once. Check that no key is stuck after the run.
6. Only then consider a full `run` (offline, time attack). Keep F12 in reach.

### Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| All rays 0, `on_road` 0 | kart_px is wrong, or the kart is not on the road in the frame | Check the kart magenta circle in overlay panel 1; rerun calibrate. |
| Road mask all white or all black | HSV range wrong | Compare the suggested range with panel 2; set `--hsv-lo/--hsv-hi` by hand. |
| Mask shifted from the road on screen | Windows scale is not 100 %, or the capture monitor is wrong | Set the display scale to 100 %, rerun `check`, recapture the monitor box. |
| Loop under 18 Hz, or p95 over 75 ms | Perception cost on this PC | Close other apps, shrink the crop, note the numbers in the report. |
| Keys ignored by the game | The game does not accept the events, or the game window is not focused | Focus the game window. Try one key on its own. For arrows, check NumLock. |
| Stops with `no_road` at once | The on-road ring is grass: marker radius too small, or wrong kart_px | Check the cyan ring in panel 1; raise `kart_marker_radius_px`. |
| Stops with `stuck` | Speed estimate is 0 (quantised or failed shift) | Check `speed` in the dryrun output. Do not drive blind; fix the scale first. |
| `run` refuses: kill switch | pynput missing, or the F12 listener did not start | `pip install -e ".[real]"`, then rerun `check`. |
| Steering always to one side | Steering sign or heading wrong | Check `heading_error` and `steer` in the dryrun output. Positive steer = left. |

### What to send back

For a test report, send these from `runs\real_<UTC>\` and `calib\`: `meta.json`, `frames.csv`,
about 10 `raw/` PNGs with their `overlay/` PNGs, the calibration overlay, the console output of
`check` and `dryrun`, and `kartbot\real\my_config.json` with its `.bak-` file.

### Unverified (the list to test first)

- Minimap colours, layout and transparency (it may be semi-transparent over the 3D scene).
- The rotation convention: a rotating minimap with the kart pointing up (`kart_heading_rad = pi/2`).
  A north-up minimap breaks the adapter.
- Speed. Phase correlation gives whole pixels per frame, and it does not model rotation. At 20 Hz
  and 4 px/m one pixel per frame is 5 m/s, so the speed estimate moves in steps of about 5 m/s.
- The kart marker radius (default 4 px is a guess) and the on-road ring.
- The watchdog thresholds (no_road 10 frames, stuck 4 s after a 5 s grace).
- Drift charge and boost are not visible on the minimap, and are off by default.
- Key timing and steering PWM at real frame rates, including whether the game sees
  pydirectinput events, arrow key scancodes and NumLock.
- DPI handling on the user's display, and whether the F12 listener works while the game has focus.
- Latency on the user's PC (the dryrun prints it; the number is not known).

### Limitations

- The sim-to-real gap is large. Simulated observations are exact; real ones come from noisy
  pixels and approximate speed.
- The driver policies were trained on simulated physics, with drift and boost in the observation.
  Here both are passed as 0 and False, so the learned driver behaves differently than in simulation.
- Calibration steps for the placeholder `config_example.json` are the `calibrate` command above.
  The manual route is to set `capture.monitor`, `perception.hsv_road_lo/hi`, `kart_px`,
  `px_per_m` and `keys.keymap` by hand, then check with `dryrun` and `replay`.

## Record mode: you drive, we calibrate (UNTESTED against the real game)

> **ToS WARNING.** Automating or observing online KartRider play likely violates the
> publisher's terms of service and can get accounts banned. Offline / time-trial only, at your
> own risk. This feature is UNTESTED against the real game: the test suite uses synthetic logs.

**Record mode sends NO keys.** It has no key backend, no `KeyController` and no `pynput`
listener that injects anything. It reads the minimap from the screen and notes when YOU press
keys. It never reads game memory, never touches the game process, and never randomises input.

**Which keys are observed:** only the game keys you configured (`up`, `down`, `left`, `right`,
`drift`, `boost`), plus F9 (lap mark) and F12 (stop), and only while recording. Each key is
stored as a role name (`k_up`, `k_left`, ...) in `frames.csv`. No other key is read.

### Install

```
pip install -e ".[real]"
```

`fit` needs only numpy. It does not need `mss` or `pynput`, and it runs on Linux.

### Choose the minimap mode (rotating or static)

Take two screenshots of the minimap in a corner of the screen and look at them. If the map
turns with the kart, use **rotating**. If the map stays put and only the kart icon moves, use
**static**. Then run `calibrate` with `--minimap-mode rotating` (default) or
`--minimap-mode static --icon u,v`. Static mode is the robust path. Rotating mode is
LOW-TRUST (see the unverified list below).

### The protocol

1. Start the game in time-trial, offline, on the village map.
2. Hold Up on the first straight until your speed plateaus (at least 2 s steady).
3. Do one or two clean laps. Take the corners at full steer. Drift a few times.
4. Press F9 each time you cross the start line. F12 stops.
5. Optionally note your official lap times and pass them to `fit --official-times`.

### Record

```
python -m kartbot.real record --config kartbot/real/my_config.json --laps 2 --note "village, 2 laps"
```

A countdown runs first. Logging starts after it. With `--laps N` it stops 2 s after the
(N+1)-th F9 mark; F12 or `--max-seconds` also stop it. Output goes to
`runs/record_<UTC>/`: `meta.json`, `frames.csv`, `events.csv`. A `debug/` folder holds a few downscaled PNGs only if you pass `--debug-frames N`.

**What to send back:** `meta.json`, `frames.csv`, `events.csv`. Do not send screenshots unless
you choose to. Do not send `debug/` unless you want to.

### Fit

```
python -m kartbot.real fit runs/record_<UTC> --anchor sim-vmax --official-times 36.5,36.2
```

`fit` writes `runs/fit_<UTC>/calib_report.json` and `calib_report.md`. Options:
`--write-track NAME` (calibrated track copy, refused if it would overwrite the source or an
existing file without `--force`), `--install` (copies it into `kartbot/maps` only when the name
is new), `--write-override` (writes `params_override.json` with OK fields only), `--width-m`,
`--key-lag-s`. `fit` never falls back to the config `px_per_m`.

### What each status means

| status | meaning |
|---|---|
| `ok` | identified, with a CI and a sample count |
| `not_identifiable` | the log does not contain what is needed (for example, no plateau) |
| `needs_anchor` | a metre quantity with no anchor chosen |
| `px_only_not_road_width` | a pixel width that is not the road width |

### Identifiability (short)

| quantity | needs |
|---|---|
| lap times | F9 marks (or `--official-times`) |
| lap length | a loop that closes within 5 percent, and an anchor |
| top speed | a steady plateau of at least 2 s, and an anchor |
| launch acceleration | a clean Up-only launch from standstill |
| max yaw rate | rotating mode with a confident yaw CI; refused in static mode |
| drift and boost | full-steer drifts and boost presses in the log; otherwise not_identifiable |

### The anchor

The absolute metre is not visible on screen. By default (`--anchor sim-vmax`), the sim's
30 m/s top speed is matched to your measured top speed. The other anchors are
`speedometer:KMH` (km/h reading, about 5 percent error assumed) and `lap-length:M` (a known
racing-line length, about 2 percent systematic). Every metre value is tied to the chosen
anchor and reports it.

### Troubleshooting

- No key events: run the terminal with the same privilege as the game, and check the keymap in
  the config.
- Low confidence (`conf` low): the HSV range is wrong, or the minimap is semi-transparent.
- Large closure error: the rotating/static choice is probably wrong.
- No plateau found: hold Up longer on the straight.
- Loop below 15 Hz: raise `ego_downsample` to 3.

### UNVERIFIED (the list to test first)

- Everything is UNVERIFIED against the real game. Synthetic logs only in the test suite.
- Rotating-minimap registration on synthetic renders had about 11 percent path error (one
  oval lap, rms over path length). Rotating mode results are therefore LOW-TRUST until verified
  on real screenshots.
- Static mode (icon centroid) is the robust path. Yaw and drift quantities from static logs are
  refused unless their confidence interval is narrow.
- The 5 percent loop-closure refusal is the safety net against a wrong rotating/static choice or
  a bad screenshot geometry.
- The absolute metre is not visible on screen. It comes only from the anchor you chose; the
  default (sim-vmax) matches the sim's 30 m/s top speed to your measured top speed.
- Road width is ASSUMED (14 m). The minimap stroke width is not the road width.
- F9 timing by hand is +-0.1 to 0.3 s. Use `--official-times` for exact lap times.
- Key-to-motion lag is estimated from the yaw response; the game's input latency is not measured.
- Drift quantities (yaw ratio, slip, speed change) are empirical; drift slip is not calibrated.
- The sim's 1:02.15 lap is not comparable with the 1:31.97 leaderboard time until simcheck runs
  with a calibrated track and override; even then it is a model estimate.

## Layout

```
kartbot/
  types.py  track.py  tracks.py  physics.py  env.py
  drivers/  pure_pursuit.py  policy.py
  train.py  benchmark.py
  tech/     keys.py  params.py  physics.py  env.py  observation.py  macros.py  stats.py  video.py
  drivers/  tech_rule.py  tech_option.py   (option policy and raw-key ablation)
  train_tech.py                   ES trainer for the tech physics (options or keys)
  real/     perception.py  keys.py  session.py  calibrate.py  overlay.py  checks.py
            cli.py  __main__.py  game_env.py  config_example.json          (UNTESTED)
run_kartbot.bat                   Windows menu for the real-game adapter (UNTESTED)
models/es_policy.npz     committed trained weights
models/es_tech_*.npz     tech-physics policies (options, keys, options warm start)
media/                   driving videos (tech_*.mp4 from kartbot.tech.video)
results/                 generated by the benchmark (gitignored)
tests/                   pytest suite
docs/PLAN.md             design notes
```
