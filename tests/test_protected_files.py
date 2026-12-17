"""Guards the files that the record/calibration work must never change.

Hashes were recorded at the start of the record-mode work (stage S0 of
docs/RECORD_PLAN.md). If one of these fails, a protected file changed:
investigate before updating the constant.
"""
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

PROTECTED_SHA256 = {
    "models/es_policy.npz": "20e1a2648b926e487d473ff9d18799abed2f744cb8511cff3e6c88c5278dab3f",
    "models/es_policy_village.npz": "72c83642ed277c230f9772992f688149d0c6f1d9186c9e728e644392a8e643ea",
    "models/es_tech_options.npz": "831e3f301895f4a57106b683fa0925017704415ba28aeae40d549c2b130d67cd",
    "kartbot/maps/village_elevated_rush.json": "893900bda489dcbebd4ed4fa417ca16cdb4225dc9bb1521b5ede9c4d2b6eb254",
    "kartbot/tech/params.py": "bc21596227c4fae440151eb6b53fbbea78eb7af3fb7493343a6153967e6422fe",
    "kartbot/physics.py": "2802e4b11e1c41511c754bf462020bf08738e3c7552341fe2cb3fad45a116d6b",
    "results/results.csv": "a077fb1f9ff8a319fde25add893716b2d0a13dd43c93a141d7e00d48fd750d24",
}


@pytest.mark.parametrize("rel", sorted(PROTECTED_SHA256))
def test_protected_file_unchanged(rel):
    path = ROOT / rel
    if not path.exists():
        pytest.skip(f"{rel} not present in this checkout")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == PROTECTED_SHA256[rel], f"{rel} changed"
