"""Learned drivers for the technique physics (TechKartEnv): option policy and raw-key ablation.

Both drivers are KeyDrivers (they emit KeyAction) and read TechObservation.to_vector_v2() (38).

TechMLP: numpy MLP 38 -> 32 (tanh) -> 32 (tanh) -> n_out (linear), flat parameters, npz I/O.

OptionDriver ("tech_options", the main design of docs/TECH_PLAN.md, task 8):
    outputs: steer = tanh(o0), throttle = tanh(o1), option logits o2..o9 for OPTIONS
             none, short, optimise, full, newcut, drag_tap, ib_fire, boost.
    The policy is re-evaluated at every control step, so steer is always fresh. A decision (the
    option) is taken only at a control-step boundary when no macro is running. The macro
    executor:
      * masks illegal options from the observation (see _legal) and takes the argmax of the
        legal logits ("none" is always legal);
      * runs the chosen macro from kartbot.tech.macros to its end (sub-step timing is in the
        macro); arrows steer by sigma-delta PWM of the current policy steer;
      * drift sides come from the sign of the steer at the decision;
      * runs the countdown start boost itself (a fixed-timing rule, not an option), and
        waits during the countdown otherwise.
    Hold lengths are GUESSES chosen as design values: short 2 control steps (0.1 s, below
    t_short = 0.12 s), optimise 6 (0.3 s), full 12 (0.6 s); the class is still decided by the
    physics (kartbot.tech.physics), not by the option name.

KeysDriver ("tech_keys", ablation, `--action-space keys`):
    outputs 7 key levels (up, down, left, right, drift, boost, up2), each held for the whole
    control step (no sub-step timing). Raw key-level ES, reported as an ablation.

Model files: models/*.npz with w1, b1, w2, b2, w3, b3 and a JSON meta string. The output
width (10 for options, 7 for keys) is read from w3.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from kartbot.tech import macros as M
from kartbot.tech.keys import KeyAction, KeyDriver, KeyState, SigmaDelta
from kartbot.tech.observation import V2_LEN
from kartbot.tech.params import DEFAULT_TECH_PARAMS, TechParams
from kartbot.tech.physics import GRIP, SLIDE

HIDDEN = 32
OPTIONS = ("none", "short", "optimise", "full", "newcut", "drag_tap", "ib_fire", "boost")
N_OPTIONS = len(OPTIONS)
OPTION_OUT = 2 + N_OPTIONS            # steer, throttle, 8 option logits
KEY_NAMES = ("up", "down", "left", "right", "drift", "boost", "up2")
KEYS_OUT = len(KEY_NAMES)
HOLD_CS = {"short": 2, "optimise": 6, "full": 12}   # control steps of Shift hold (GUESS design)
NO_COUNTDOWN = 1e8                    # race_t above this means the countdown is disabled
START_LO = -0.07                      # s: start boost fires once race time reaches this
START_HI = 0.05
DEFAULT_OPTIONS_MODEL = Path(__file__).resolve().parents[2] / "models" / "es_tech_options.npz"
DEFAULT_KEYS_MODEL = Path(__file__).resolve().parents[2] / "models" / "es_tech_keys.npz"


# ---------------------------------------------------------------------- network
class TechMLP:
    """38 -> 32 -> 32 -> n_out MLP with tanh hidden layers, parameters in one flat vector."""

    def __init__(self, n_out: int, flat: np.ndarray | None = None, n_in: int = V2_LEN):
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.shapes = [("w1", (self.n_in, HIDDEN)), ("b1", (HIDDEN,)),
                       ("w2", (HIDDEN, HIDDEN)), ("b2", (HIDDEN,)),
                       ("w3", (HIDDEN, self.n_out)), ("b3", (self.n_out,))]
        self.n_params = sum(int(np.prod(s)) for _, s in self.shapes)
        self.set_flat(np.zeros(self.n_params) if flat is None else flat)

    def set_flat(self, flat: np.ndarray) -> None:
        flat = np.asarray(flat, dtype=np.float64).reshape(-1)
        if flat.size != self.n_params:
            raise ValueError(f"expected {self.n_params} parameters, got {flat.size}")
        self.flat = flat.copy()
        self.arrays: dict[str, np.ndarray] = {}
        off = 0
        for name, shape in self.shapes:
            n = int(np.prod(shape))
            self.arrays[name] = self.flat[off:off + n].reshape(shape)
            off += n

    def get_flat(self) -> np.ndarray:
        return self.flat.copy()

    @classmethod
    def random_init(cls, rng: np.random.Generator, n_out: int) -> "TechMLP":
        parts = []
        for name, shape in cls(n_out).shapes:
            if name.startswith("w"):
                parts.append((rng.standard_normal(shape) / np.sqrt(shape[0])).ravel())
            else:
                parts.append(np.zeros(shape).ravel())
        return cls(n_out, np.concatenate(parts))

    def forward(self, x: np.ndarray) -> np.ndarray:
        a = self.arrays
        h = np.tanh(x @ a["w1"] + a["b1"])
        h = np.tanh(h @ a["w2"] + a["b2"])
        return h @ a["w3"] + a["b3"]

    def hidden(self, x: np.ndarray) -> np.ndarray:
        """Activations of the last hidden layer (features for the last-layer warm start)."""
        a = self.arrays
        h = np.tanh(x @ a["w1"] + a["b1"])
        return np.tanh(h @ a["w2"] + a["b2"])

    def save(self, path: str | Path, meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.arrays)
        payload["meta"] = np.array(json.dumps(meta or {}))
        np.savez(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TechMLP":
        with np.load(Path(path), allow_pickle=False) as data:
            n_out = int(data["w3"].shape[1])
            n_in = int(data["w1"].shape[0])
            flat = np.concatenate([np.asarray(data[name], dtype=np.float64).reshape(-1)
                                   for name in ("w1", "b1", "w2", "b2", "w3", "b3")])
        return cls(n_out, flat, n_in=n_in)

    @staticmethod
    def load_meta(path: str | Path) -> dict:
        with np.load(Path(path), allow_pickle=False) as data:
            if "meta" not in data.files:
                return {}
            return json.loads(str(data["meta"]))


# --------------------------------------------------------------------- helpers
def _resolve(tpl: M.Tpl, steer: float, sd: SigmaDelta) -> KeyState:
    if tpl.arrow == "pp":
        out = sd.step(steer)
    elif tpl.arrow == "left":
        out = 1
    elif tpl.arrow == "right":
        out = -1
    else:
        out = 0
    return KeyState(up=tpl.up, up2=tpl.up2, down=tpl.down, left=out > 0, right=out < 0,
                    drift=tpl.drift, boost=tpl.boost)


# ------------------------------------------------------------------ option driver
class OptionDriver(KeyDriver):
    name = "tech_options"

    def __init__(self, policy: TechMLP, params: TechParams = DEFAULT_TECH_PARAMS):
        if policy.n_out != OPTION_OUT:
            raise ValueError(f"option policy needs {OPTION_OUT} outputs, got {policy.n_out}")
        self.policy = policy
        self.p = params
        self.option_counts: Counter = Counter()
        self.reset()

    @classmethod
    def from_npz(cls, path: str | Path | None = None) -> "OptionDriver":
        return cls(TechMLP.load(path or DEFAULT_OPTIONS_MODEL))

    def reset(self) -> None:
        self._sd = SigmaDelta()
        self._pending: list = []
        self._start_done = False

    # -------------------------------------------------------------- per step
    def act_keys(self, obs) -> KeyAction:
        out = self.policy.forward(obs.to_vector_v2().astype(np.float64))
        steer = float(np.tanh(out[0]))
        thr = float(np.tanh(out[1]))
        if not self._pending:
            macro, name = self._choose(obs, steer, thr, out[2:])
            self.option_counts[name] += 1
            self._pending = list(macro)
        cs = self._pending.pop(0)
        return KeyAction(frames=tuple(_resolve(t, steer, self._sd) for t in cs))

    def legal(self, obs) -> np.ndarray:
        """Boolean mask over OPTIONS for the observation (the executor's blocking rules)."""
        p = self.p
        grip_or_slide = obs.drift_mode in (GRIP, SLIDE)
        can_start = grip_or_slide and obs.swallow_ready and obs.speed >= p.drift_v_min
        mask = np.zeros(N_OPTIONS, dtype=bool)
        mask[0] = True                                            # none
        mask[1:4] = can_start                                     # short, optimise, full
        mask[4] = (obs.drift_mode == GRIP and obs.swallow_ready and obs.speed >= p.v_newcut
                   and obs.drift_charge < 1.0 and obs.boosters < p.max_boosters)  # newcut
        mask[5] = obs.drift_mode == SLIDE                         # drag tap
        mask[6] = obs.ib_window > 0.0                             # instant boost fire / link
        mask[7] = obs.boosters > 0                                # booster key
        return mask

    def _cruise(self, obs, steer: float, thr: float) -> M.Tpl:
        arrow = "pp"
        if obs.drift_mode == SLIDE and steer * obs.drift_side > 0.0:
            arrow = "none"        # an arrow toward the drift side in SLIDE yaws the kart
        return M.Tpl(up=thr > 0.05, down=thr < -0.05, arrow=arrow)

    def _choose(self, obs, steer: float, thr: float, logits: np.ndarray):
        """Return (macro, option name) for a new decision at a control-step boundary."""
        if not self._start_done:
            if obs.race_t > NO_COUNTDOWN:
                self._start_done = True
            elif obs.race_t < START_LO:
                return M.wait(up=False), "wait"
            else:
                self._start_done = True
                if obs.race_t <= START_HI:
                    return [(M.Tpl(up=True, arrow="pp"),) * M.SUB], "start_boost"

        legal = self.legal(obs)
        masked = np.where(legal, logits, -np.inf)
        name = OPTIONS[int(np.argmax(masked))]
        side = 1 if steer >= 0.0 else -1
        if name == "none":
            return [(self._cruise(obs, steer, thr),) * M.SUB], name
        if name in HOLD_CS:
            return M.drift_hold(side, HOLD_CS[name]) + M.drift_release(1), name
        if name == "newcut":
            return M.newcut_straight(side), name
        if name == "drag_tap":
            return M.drag_taps(1, int(obs.drift_side)), name
        if name == "ib_fire":
            return (M.link_fire() if obs.ib_t > 0.0 else M.instant_boost_fire()), name
        # boost: booster key on the first substep, cruise otherwise
        cr = self._cruise(obs, steer, thr)
        return [(M.Tpl(up=cr.up, down=cr.down, arrow=cr.arrow, boost=True),)
                + (cr,) * (M.SUB - 1)], name


# --------------------------------------------------------------------- keys driver
class KeysDriver(KeyDriver):
    """Raw key-level ablation: one KeyState per control step from a 7-output policy."""

    name = "tech_keys"

    def __init__(self, policy: TechMLP):
        if policy.n_out != KEYS_OUT:
            raise ValueError(f"keys policy needs {KEYS_OUT} outputs, got {policy.n_out}")
        self.policy = policy

    @classmethod
    def from_npz(cls, path: str | Path | None = None) -> "KeysDriver":
        return cls(TechMLP.load(path or DEFAULT_KEYS_MODEL))

    def reset(self) -> None:
        """Stateless: nothing to reset."""

    def act_keys(self, obs) -> KeyAction:
        out = self.policy.forward(obs.to_vector_v2().astype(np.float64))
        on = {name: bool(out[i] > 0.0) for i, name in enumerate(KEY_NAMES)}
        return KeyAction.hold(KeyState(**on))
