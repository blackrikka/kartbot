"""Numpy MLP policy and the learned driver (weights trained by kartbot.train).

Architecture: 24 -> 32 (tanh) -> 32 (tanh) -> 4 (linear).
Outputs: steer = tanh(o0), throttle = tanh(o1), drift = o2 > 0, boost = o3 > 0.
Input normalisation is fixed and comes only from Observation.to_vector().
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kartbot.types import VECTOR_LEN, Action, Driver, Observation

HIDDEN = 32
N_OUT = 4
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "es_policy.npz"

_SHAPES = [
    ("w1", (VECTOR_LEN, HIDDEN)),
    ("b1", (HIDDEN,)),
    ("w2", (HIDDEN, HIDDEN)),
    ("b2", (HIDDEN,)),
    ("w3", (HIDDEN, N_OUT)),
    ("b3", (N_OUT,)),
]
N_PARAMS = sum(int(np.prod(s)) for _, s in _SHAPES)


class MLPPolicy:
    """Small tanh MLP evaluated with numpy. Parameters live in one flat vector."""

    def __init__(self, flat: np.ndarray | None = None):
        if flat is None:
            flat = np.zeros(N_PARAMS)
        self.set_flat(flat)

    # ---------------------------------------------------------- parameters
    def set_flat(self, flat: np.ndarray) -> None:
        flat = np.asarray(flat, dtype=np.float64).reshape(-1)
        if flat.size != N_PARAMS:
            raise ValueError(f"expected {N_PARAMS} parameters, got {flat.size}")
        self.flat = flat.copy()
        self.arrays: dict[str, np.ndarray] = {}
        off = 0
        for name, shape in _SHAPES:
            n = int(np.prod(shape))
            self.arrays[name] = self.flat[off:off + n].reshape(shape)
            off += n

    def get_flat(self) -> np.ndarray:
        return self.flat.copy()

    @staticmethod
    def random_init(rng: np.random.Generator, throttle_bias: float = 0.0) -> "MLPPolicy":
        """Gaussian init scaled by 1/sqrt(fan_in); optional bias on the throttle output."""
        parts = []
        for name, shape in _SHAPES:
            if name.startswith("w"):
                parts.append((rng.standard_normal(shape) / np.sqrt(shape[0])).ravel())
            else:
                parts.append(np.zeros(shape).ravel())
        flat = np.concatenate(parts)
        pol = MLPPolicy(flat)
        pol.arrays["b3"][1] = throttle_bias
        return pol

    # -------------------------------------------------------------- forward
    def forward(self, x: np.ndarray) -> np.ndarray:
        a = self.arrays
        h = np.tanh(x @ a["w1"] + a["b1"])
        h = np.tanh(h @ a["w2"] + a["b2"])
        return h @ a["w3"] + a["b3"]

    def hidden(self, x: np.ndarray) -> np.ndarray:
        """Activations of the last hidden layer (used by behaviour-cloning warm start)."""
        a = self.arrays
        h = np.tanh(x @ a["w1"] + a["b1"])
        return np.tanh(h @ a["w2"] + a["b2"])

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path, meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: arr for name, arr in self.arrays.items()}
        payload["meta"] = np.array(json.dumps(meta or {}))
        np.savez(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "MLPPolicy":
        with np.load(Path(path), allow_pickle=False) as data:
            flat = np.concatenate([np.asarray(data[name], dtype=np.float64).reshape(-1)
                                   for name, _ in _SHAPES])
        return cls(flat)

    @staticmethod
    def load_meta(path: str | Path) -> dict:
        with np.load(Path(path), allow_pickle=False) as data:
            if "meta" not in data.files:
                return {}
            return json.loads(str(data["meta"]))


class LearnedDriver(Driver):
    name = "learned_es"

    def __init__(self, policy: MLPPolicy):
        self.policy = policy

    @classmethod
    def from_npz(cls, path: str | Path | None = None) -> "LearnedDriver":
        return cls(MLPPolicy.load(path or DEFAULT_MODEL_PATH))

    def act(self, obs: Observation) -> Action:
        out = self.policy.forward(obs.to_vector().astype(np.float64))
        return Action(
            steer=float(np.tanh(out[0])),
            throttle=float(np.tanh(out[1])),
            drift=bool(out[2] > 0.0),
            boost=bool(out[3] > 0.0),
        )
