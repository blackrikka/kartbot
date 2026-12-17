"""Load and validate a kartbot-record/1 session directory (meta.json, frames.csv, events.csv).

Numbers only: this module reads the three files a record session writes. It never reads images,
never touches the game and never sends input. Empty CSV fields become NaN.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kartbot.real.record import (
    EVENT_COLUMNS,
    KEY_ROLES,
    MINIMAP_MODES,
    RECORD_COLUMNS,
    RECORD_FORMAT,
    STOP_REASONS,
)

MIN_FRAMES = 10


class SchemaError(ValueError):
    """The session directory does not match kartbot-record/1."""


@dataclass
class RecordLog:
    name: str
    path: Path
    meta: dict
    frames: dict                      # column name -> float ndarray (NaN where empty)
    events: list                      # (t, kind, name, op) tuples, time order
    frames_sha256: str
    config_sha256: str | None
    warnings: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.frames["t"])

    @property
    def minimap_mode(self) -> str:
        return str(self.meta["minimap_mode"])

    def marks(self) -> np.ndarray:
        return np.array([e[0] for e in self.events if e[1] == "mark"], dtype=float)

    def key_intervals(self, role: str) -> list:
        """(t_down, t_up) intervals for one key role. A press still held at the end is closed
        at the last frame time. Repeated downs without an up are ignored."""
        t_end = float(self.frames["t"][-1])
        out, down = [], None
        for t, kind, name, op in self.events:
            if kind != "key" or name != role:
                continue
            if op == "down" and down is None:
                down = t
            elif op == "up" and down is not None:
                out.append((down, t))
                down = None
        if down is not None:
            out.append((down, t_end))
        return out


def _to_float(cell: str) -> float:
    if cell == "":
        return float("nan")
    return float(cell)


def _read_csv(path: Path, expected: tuple) -> tuple[list, list]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise SchemaError(f"{path.name} is empty") from exc
        if tuple(header) != tuple(expected):
            raise SchemaError(f"{path.name} header does not match kartbot-record/1: {header}")
        rows = [r for r in reader if r]
    for i, row in enumerate(rows):
        if len(row) != len(expected):
            raise SchemaError(f"{path.name} row {i + 2} has {len(row)} fields, expected {len(expected)}")
    return rows, list(expected)


def load_record(directory) -> RecordLog:
    """Read and validate one session directory. Raises SchemaError with a readable reason."""
    path = Path(directory)
    if not path.is_dir():
        raise SchemaError(f"{path} is not a directory")
    for name in ("meta.json", "frames.csv", "events.csv"):
        if not (path / name).is_file():
            raise SchemaError(f"{path.name}: missing {name}")
    raw_frames = (path / "frames.csv").read_bytes()
    try:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"{path.name}: meta.json is not JSON ({exc})") from exc
    if meta.get("format") != RECORD_FORMAT:
        raise SchemaError(f"{path.name}: format is {meta.get('format')!r}, expected {RECORD_FORMAT!r}")
    if meta.get("minimap_mode") not in MINIMAP_MODES:
        raise SchemaError(f"{path.name}: minimap_mode {meta.get('minimap_mode')!r} is not supported")
    if tuple(meta.get("columns", ())) != tuple(RECORD_COLUMNS):
        raise SchemaError(f"{path.name}: meta columns do not match kartbot-record/1")

    rows, _ = _read_csv(path / "frames.csv", RECORD_COLUMNS)
    if len(rows) < MIN_FRAMES:
        raise SchemaError(f"{path.name}: only {len(rows)} frames (need {MIN_FRAMES})")
    frames = {c: np.array([_to_float(r[i]) for r in rows], dtype=float)
              for i, c in enumerate(RECORD_COLUMNS)}
    t = frames["t"]
    if not np.all(np.isfinite(t)):
        raise SchemaError(f"{path.name}: non-finite t")
    if np.any(np.diff(t) < 0):
        raise SchemaError(f"{path.name}: t is not monotonic")

    ev_rows, _ = _read_csv(path / "events.csv", EVENT_COLUMNS)
    events = []
    for i, r in enumerate(ev_rows):
        te, kind, name, op = _to_float(r[0]), r[1], r[2], r[3]
        if not math.isfinite(te):
            raise SchemaError(f"{path.name}: event row {i + 2} has no time")
        if kind == "key":
            if name not in KEY_ROLES or op not in ("down", "up"):
                raise SchemaError(f"{path.name}: bad key event {name!r}/{op!r}")
        elif kind == "mark":
            if name != "lap":
                raise SchemaError(f"{path.name}: bad mark name {name!r}")
        elif kind == "stop":
            if name not in STOP_REASONS:
                raise SchemaError(f"{path.name}: bad stop reason {name!r}")
        else:
            raise SchemaError(f"{path.name}: bad event kind {kind!r}")
        events.append((te, kind, name, op))
    events.sort(key=lambda e: e[0])

    cfg_hash = meta.get("config_sha256")
    log = RecordLog(name=path.name, path=path, meta=meta, frames=frames, events=events,
                    frames_sha256=hashlib.sha256(raw_frames).hexdigest(),
                    config_sha256=cfg_hash if isinstance(cfg_hash, str) else None)
    if not log.marks().size:
        log.warnings.append(f"{path.name}: no F9 lap marks recorded")
    if not events or all(e[1] != "key" for e in events):
        log.warnings.append(f"{path.name}: no key events were recorded")
    return log
