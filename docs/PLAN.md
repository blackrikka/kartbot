# KartBot implementation plan

Repo: empty git repo at /home/user/kartbot. Python 3.13, 4 CPU cores, numpy installed. CPU only.

## 1. Tech stack
- Python 3.11+, `numpy`, `matplotlib`, `pytest`. No torch / stable-baselines3.
- Learned driver: numpy-only **neuroevolution** (OpenAI-ES style: antithetic sampling, centered-rank fitness, Adam), small MLP, `multiprocessing` over 4 cores. README must say honestly: gradient-free black-box optimiser, related to RL but NOT PPO / policy-gradient RL.
- Real-game adapter deps go in optional extra `[real]`: `mss`, `pynput`, `pydirectinput; sys_platform=="win32"`. Import lazily, only inside `kartbot/real/`.

## 2. Layout
```
pyproject.toml            # setuptools; deps numpy>=1.26, matplotlib; extras [dev]=pytest, [real]=mss,pynput,pydirectinput
README.md
kartbot/__init__.py
kartbot/types.py          # Observation, Action, Driver ABC
kartbot/track.py          # Track dataclass + geometry (resample, boundaries, projection, raycast)
kartbot/tracks.py         # registry of >=5 tracks, TRAIN_TRACKS / HELDOUT_TRACKS
kartbot/physics.py        # KartParams, KartState, step_kart()
kartbot/env.py            # KartEnv: reset/step, observation building, reward, lap timing
kartbot/drivers/__init__.py
kartbot/drivers/pure_pursuit.py  # rule-based lookahead driver
kartbot/drivers/policy.py        # MLPPolicy (numpy), LearnedDriver
kartbot/train.py          # ES trainer CLI -> models/es_policy.npz
kartbot/benchmark.py      # CLI: all drivers x all tracks -> results/{results.md,results.csv,trajectories.png}
kartbot/real/__init__.py  # "UNTESTED" banner
kartbot/real/perception.py # pure-numpy: road mask -> Observation (testable)
kartbot/real/game_env.py  # RealGameEnv: mss capture + key output (UNTESTED)
kartbot/real/keys.py      # KeyController: pydirectinput/pynput/dry-run backends
kartbot/real/config_example.json # ROI, HSV thresholds, key map, px_per_m
models/es_policy.npz      # committed trained weights
tests/test_types.py test_track.py test_physics.py test_env.py test_drivers.py test_perception.py test_benchmark.py test_real_keys.py
```

## 3. Public interfaces
```python
# types.py
@dataclass(frozen=True)
class Observation:
    rays: np.ndarray            # (N_RAYS=9,) float32, distance to track edge / RAY_MAX(=50 m), clipped [0,1]; angles linspace(-90,90) deg rel. to heading
    speed: float                # m/s (>=0)
    heading_error: float        # rad, wrapped [-pi,pi], kart heading minus centerline tangent
    lateral_offset: float       # signed offset / (width/2); |x|>1 means off-track
    centerline_ahead: np.ndarray # (5,2) centerline points at arc distances (5,10,15,25,35) m, in kart frame (x fwd, y left), metres
    drift_charge: float         # [0,1]
    boost_active: bool
    def to_vector(self) -> np.ndarray: ...  # fixed order, float32, len 9+1+1+1+10+1+1 = 24; speed/30, ahead/35

@dataclass(frozen=True)
class Action:
    steer: float = 0.0     # [-1,1], +1 = left
    throttle: float = 0.0  # [-1,1], negative = brake
    drift: bool = False
    boost: bool = False
    def clipped(self) -> "Action": ...

class Driver(ABC):
    name: str
    def reset(self) -> None: ...
    @abstractmethod
    def act(self, obs: Observation) -> Action: ...

# track.py
@dataclass
class Track:
    name: str
    control_points: np.ndarray        # (M,2) closed loop, metres, counter-clockwise
    width: float = 14.0
    boost_pads: list[tuple[float,float]] = ()  # (s_start, s_end) arc-length ranges
    # derived in __post_init__ (Catmull-Rom, resample at 1.0 m spacing):
    # centerline (K,2), tangents, normals, s (K,), length, left/right edges (K,2)
    def project(self, p, hint_idx=None) -> tuple[int, float, float]  # (idx, s, signed_lateral); windowed search +-30 idx when hint given
    def raycast(self, origin, angles) -> np.ndarray   # vectorised segment intersection vs both edges, returns distances (capped RAY_MAX)
    def point_at(self, s) -> np.ndarray; def tangent_at(self, s) -> np.ndarray

# tracks.py
def get_track(name: str) -> Track; ALL_TRACKS: list[str]
TRAIN_TRACKS = ["oval", "kidney", "chicane"]; HELDOUT_TRACKS = ["hairpin", "snake"]
# all non-self-intersecting, 400-1200 m long, each with 1-2 boost pads

# env.py
class KartEnv:
    def __init__(self, track: Track | str, params: KartParams = KartParams(), laps: int = 1,
                 max_time: float | None = None, seed: int = 0, terminate_offtrack: bool = True): ...
    def reset(self, seed: int | None = None) -> tuple[Observation, dict]: ...
    def step(self, action: Action) -> tuple[Observation, float, bool, bool, dict]:  # obs, reward, terminated, truncated, info
    # info keys: t, s, lap, lap_times(list), checkpoint, off_track(bool), pos(x,y), finished(bool), progress_m
def run_episode(env, driver, seed=0, record=False) -> dict  # {finished, lap_time, progress_frac, trajectory (T,2), return}
```
Seeding: `reset(seed)` adds small start noise from `np.random.default_rng(seed)`: +-0.5 m lateral, +-0.05 rad heading. Physics itself is deterministic. The real-game env has the same `reset`/`step` signatures; its reward is always 0 and it raises `NotImplementedError` for lap info.

## 4. Simulation, reward, training
**Physics** (`KartParams` defaults; SI units, dt = 0.05 s = 20 Hz):
| Group | Parameters |
|---|---|
| Speed and drag | vmax 30; accel 10; brake 25; drag 0.04*v; no reverse |
| Steering | yaw_max 2.2 rad/s, scaled by min(1, v/6) |
| Grip | grip 10 /s: rate at which velocity direction is lerped toward heading |
| Drift | when drift on and v > 12: grip 2.5 /s, yaw x1.5, speed loss 4%/s, charge +0.7/s (cap 1) |
| Boost | boost flag with charge >= 1 gives 1.5 s boost and resets charge to 0; boost pad gives max(timer, 1.0 s); during boost accel +15 and vmax 40 |
| Off-track | when abs(lateral) > width/2: speed cap 10, drag x4 |

Update order in `step_kart`: throttle/brake -> yaw -> grip lerp -> drag/caps -> position. Explicit Euler.

**Lap logic**: 8 checkpoints at equal arc-length fractions, crossed in order. A lap counts when s wraps past 0 after all checkpoints (blocks shortcuts). Progress uses unwrapped arc length from `project` with index hint.

**Termination**: terminated if off-track for >1.0 s cumulative, or >3 m beyond edge, or lap finished. Truncated if no progress for 3 s, or at `max_time` (default 2.5*length/15 s). With `terminate_offtrack=False` off-track just slows the kart.

**Reward per step**: +0.1*delta_progress_m, -0.02 (time), -0.5*dt while off-track, -5 on off-track termination, +20 + 0.5*(max_time - lap_time) on lap completion.

**Pure-pursuit driver**: lookahead L = clip(0.5*v + 5, 6, 30) m. Target = `centerline_ahead` interpolated at L. alpha = atan2(y, x); steer = clip(2.0*alpha/0.6, -1, 1). Target speed v_t = min(30, sqrt(16 / max(|kappa|, 1e-3))), kappa from the three farthest ahead points (Menger curvature). Throttle = clip(0.3*(v_t - v), -1, 1). Drift if |alpha| > 0.35 and v > 15. Boost when charge >= 1 and |steer| < 0.3. Constructor args expose the gains.

**Learned driver (ES)**: MLP 24 -> 32 (tanh) -> 32 (tanh) -> 4. steer = tanh(o0); throttle = tanh(o1); drift = o2 > 0; boost = o3 > 0. Fixed normalisation from `to_vector` only (no running stats).

**Training** (`python -m kartbot.train`): population 32 (16 antithetic pairs); sigma 0.08 decaying linearly to 0.03; Adam lr 0.03; weight decay 0.005; centered-rank fitness shaping; fitness = mean episode return over the 3 TRAIN_TRACKS, one fixed seed per generation; 60 generations; `multiprocessing.Pool(4)`; every 5 generations evaluate mean params and keep best; save `models/es_policy.npz` (weights + metadata). Target < 5 min. `--quick` = 3 generations, population 8. `--seed` for reproducibility. Fallback: if no candidate finishes a lap by gen 20, init throttle output bias to +0.5; optional `--warm-start` behaviour-cloning of pure pursuit (least squares on last layer). Document whichever is used.

## 5. Tasks
- **T1 Scaffold and types**: pyproject.toml, package skeleton, types.py, stub README, .gitignore (results/, __pycache__, *.egg-info). Verify: `pip install -e ".[dev]"`, `pytest -q tests/test_types.py` (vector length 24, clipping).
- **T2 Track geometry and registry**: track.py, tracks.py. Tests: length within 2% of polyline perimeter; edges at +-width/2; project of centerline point gives lateral ~0; raycast from centre perpendicular to tangent ~ width/2 (+-0.5 m); no self-intersection (segment-pair check on edges).
- **T3 Physics and env**: physics.py, env.py (incl. run_episode). Tests: full throttle straight reaches >25 m/s within 6 s; same seed and actions give identical trajectories; steering into wall terminates off-track; drift then boost raises speed above 30; checkpoint order cannot be skipped (teleport test). Print a micro-benchmark of step time (target < 150 us/step; vectorise raycast over a local +-60 m window).
- **T4 Pure-pursuit driver**: with seed 0 it must finish ALL 5 tracks, each lap time < 2.5*length/15. If it fails, tune only driver gains (not physics) and record the values.
- **T5 Policy and ES trainer**: policy.py, train.py. `python -m kartbot.train --quick` < 60 s and writes npz; test loads it and acts. Then `python -m kartbot.train --seed 0` < 6 min; commit models/es_policy.npz. Acceptance: learned driver finishes >= 2 of 3 train tracks. Report held-out results honestly even if DNF.
- **T6 Benchmark**: `python -m kartbot.benchmark [--seeds 0 1 2] [--train-if-missing]`. CSV columns: driver, track, split, seed, finished, lap_time_s, progress_frac. Markdown table of completion rate and mean lap time per driver x track. `trajectories.png`: subplot per track, edges grey, one line per driver, boost pads highlighted. `matplotlib.use("Agg")`. test_benchmark.py runs one track with pure pursuit only using tmp_path.
- **T7 Real-game perception (pure numpy, testable)**: `road_mask_from_rgb(img, hsv_lo, hsv_hi)`, `rays_from_mask(mask, origin_px, heading_rad, px_per_m)`, `centerline_from_mask(...)`, `obs_from_frame(...) -> Observation`. Test: rasterise a sim track to synthetic top-down RGB (road one colour on green); perception rays match `Track.raycast` within 1.5 m for 9 rays at 3 poses.
- **T8 Real-game env and keys (UNTESTED)**: keys.py `KeyController(backend="dry_run"|"pydirectinput"|"pynput", keymap)`; steer is time-sliced PWM over a 3-frame window (press left/right for round(|steer|*3) frames); throttle > 0.2 presses up, < -0.2 presses down; drift = Shift, boost = Ctrl (configurable); `release_all()` in `finally` and `atexit`. game_env.py `RealGameEnv(config_path)`: mss minimap ROI capture ~20 Hz, kart at fixed pixel heading "up" (rotating minimap), speed from phase correlation between frames (label approximate), 3 s countdown, F12 kill switch (pynput listener), `--dry-run` prints keys. CLI: `python -m kartbot.real.game_env --config ... --driver pure_pursuit|learned`. Test here: import without optional deps must not fail; dry-run backend records key events for a scripted Action sequence. Every file starts with "UNTESTED against the real game" docstring. FORBIDDEN: memory reading, process access, injection, input randomisation or any evasion. State in a code comment and README.
- **T9 README and final check**: install/quickstart, text architecture diagram, physics and reward tables, honest "neuroevolution (OpenAI-ES), not PPO" note, benchmark results table pasted from results/results.md, prominent **Real game warning** (automating KartRider online likely violates Nexon's ToS and can get accounts banned; offline/time-trial only; user's own risk; screen+keyboard only, no anti-cheat bypass), calibration steps for config_example.json. Verify `pytest -q` all green and benchmark < 2 min.

## 6. Risks
- ES never finishes a lap: dense progress reward, stall truncation, throttle bias init, optional BC warm start, keep elite, raise generations to 100 if budget allows. Acceptance is >= 2/3 train tracks.
- Too slow: vectorise raycast, windowed project, early termination, Pool(4).
- Pure pursuit only uses `centerline_ahead`, which real adapter estimates from the road mask. README notes sim values are exact, real ones noisy.
- Overfitting to train tracks: report held-out separately.
- Sim-to-real gap is large: say so plainly; perception unit-tested on synthetic images only.
- Windows-only deps: keep in `[real]`, lazy imports.
- Determinism: explicit `default_rng(seed)` per evaluation, no global RNG; workers get parameter vectors + noise seeds.
- ToS/safety: no evasion features; kill switch and key release mandatory; prominent README warning.
