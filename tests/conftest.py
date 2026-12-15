"""Fixtures for the synthetic map-import tests (helpers live in synth.py), and the live-key guard.

The guard: no test may start a live keyboard backend (pydirectinput or pynput). It works in two
layers, so that subprocesses started by a test are covered too:
  * an autouse fixture replaces kartbot.real.keys._make_backend for each test;
  * the environment variable KARTBOT_BLOCK_LIVE_KEYS is set here, and _make_backend checks it.
"""

from __future__ import annotations

import os

import pytest

from synth import ring_image

os.environ["KARTBOT_BLOCK_LIVE_KEYS"] = "1"   # inherited by every subprocess the suite starts


@pytest.fixture
def ring_png(tmp_path):
    """Synthetic ellipse ring PNG (dark background, white road). Returns (path, mask)."""
    return ring_image(tmp_path / "ring.png")


@pytest.fixture(autouse=True)
def _no_live_key_backends(monkeypatch):
    from kartbot.real import keys

    real_make_backend = keys._make_backend

    def guarded(name):
        if name not in keys.BACKENDS:
            raise ValueError(name)
        if name != "dry_run":
            raise keys.LiveBackendBlocked(f"test guard: live backend {name!r} is not allowed")
        return real_make_backend(name)

    monkeypatch.setattr(keys, "_make_backend", guarded)
