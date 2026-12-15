"""Fixtures for the synthetic map-import tests (helpers live in synth.py)."""

from __future__ import annotations

import pytest

from synth import ring_image


@pytest.fixture
def ring_png(tmp_path):
    """Synthetic ellipse ring PNG (dark background, white road). Returns (path, mask)."""
    return ring_image(tmp_path / "ring.png")
