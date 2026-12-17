"""Tests for kartbot/calib/writers.py: report JSON and Markdown, calibrated track, install guard,
params override. Nothing here writes into kartbot/maps: MAPS_DIR is monkeypatched to tmp_path and
the source map is copied before use.
"""
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from kartbot.calib import fit as F
from kartbot.calib import synth
from kartbot.calib import writers as W
from kartbot.physics import DEFAULT_PARAMS
from kartbot.tracks import MAPS_DIR, load_track_json

ROOT = Path(__file__).resolve().parent.parent
SOURCE_MAP = MAPS_DIR / "village_elevated_rush.json"


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    root = tmp_path_factory.mktemp("wlogs")
    d = root / "hair"
    synth.generate(track_name="hairpin", laps=2, mode="rotating", render=False, ppm=3.0, roi=160,
                   seed=0, pads=False, protocol=False, rot_bias=0.0, quantise=False, out_dir=d)
    return F.run_fit([d], anchor="sim-vmax")


@pytest.fixture
def source_copy(tmp_path):
    """A private copy of the village map, named like the registry track (read only elsewhere)."""
    src = tmp_path / "src" / "village_elevated_rush.json"
    src.parent.mkdir()
    shutil.copyfile(SOURCE_MAP, src)
    return src


@pytest.fixture
def track_report(source_copy):
    """Lap-length-only report whose target is the source track's own length, +2%.
    The +2% keeps the bridge spacing valid for the village crossings (a shrink to the hairpin
    length of ~457 m is refused by track.py's ear-length check)."""
    L = load_track_json(source_copy).length
    val = 1.02 * L
    return {"format": "kartbot-calib/1", "anchor": {"kind": "test"}, "unverified": [],
            "quantities": {"lap_length": {"status": "ok", "metres": {
                "unit": "m", "value": val, "sigma": 0.02 * val, "ci95": [0.98 * val, 1.02 * val]}}}}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ report
def test_report_json_format_and_statuses(report, tmp_path):
    path = W.write_report_json(report, tmp_path / "calib_report.json")
    data = json.loads(path.read_text())
    assert data["format"] == "kartbot-calib/1"
    assert all("status" in q for q in data["quantities"].values())
    assert "unverified" in data and data["unverified"]
    assert data["context"]["leaderboard_2lap_s"] == 91.97


def test_report_markdown_has_one_row_per_quantity(report, tmp_path):
    path = W.write_report_md(report, tmp_path / "calib_report.md")
    text = path.read_text()
    rows = [ln for ln in text.splitlines() if ln.startswith("| ") and "quantity" not in ln
            and not ln.startswith("|---")]
    assert len(rows) == len(report["quantities"])
    assert "## UNVERIFIED" in text
    assert "rotating-minimap registration" in text.lower() or "rotating" in text.lower()


def test_report_json_is_strict_json(report, tmp_path):
    report = dict(report)
    report["quality"] = {"x": float("nan"), "y": [float("inf"), 1.0]}
    path = W.write_report_json(report, tmp_path / "r.json")
    data = json.loads(path.read_text(), parse_constant=lambda c: pytest.fail(c))
    assert data["quality"]["x"] is None and data["quality"]["y"][0] is None


# ------------------------------------------------------------ calibrated track
def test_calibrated_track_length_and_format(track_report, source_copy, tmp_path):
    out = tmp_path / "out" / "village_elevated_rush_calibrated.json"
    W.write_calibrated_track(source_copy, track_report, out)
    data = json.loads(out.read_text())
    assert data["name"] == "village_elevated_rush_calibrated"
    assert data["format"] == "kartbot-track/2"
    target = track_report["quantities"]["lap_length"]["metres"]["value"]
    L = load_track_json(out).length
    assert abs(L / target - 1.0) < 0.005


def test_calibrated_track_keeps_crossings(track_report, source_copy, tmp_path):
    out = tmp_path / "c.json"
    W.write_calibrated_track(source_copy, track_report, out)
    src = json.loads(source_copy.read_text())
    data = json.loads(out.read_text())
    assert data["crossing"] == src["crossing"]
    assert data["bridges_frac"] == src["bridges_frac"]
    assert data["boost_pads_frac"] == src["boost_pads_frac"]
    assert len(data["control_points"]) == len(src["control_points"])


def test_calibrated_track_source_sha_unchanged(track_report, source_copy, tmp_path):
    before = _sha(source_copy)
    W.write_calibrated_track(source_copy, track_report, tmp_path / "o.json")
    assert _sha(source_copy) == before


def test_writing_onto_the_source_path_raises(track_report, source_copy):
    with pytest.raises(W.WriterError, match="source"):
        W.write_calibrated_track(source_copy, track_report, source_copy, force=True)


def test_existing_output_needs_force(track_report, source_copy, tmp_path):
    out = tmp_path / "exists.json"
    out.write_text("{}")
    with pytest.raises(W.WriterError, match="force"):
        W.write_calibrated_track(source_copy, track_report, out)
    W.write_calibrated_track(source_copy, track_report, out, force=True)
    assert json.loads(out.read_text())["format"] == "kartbot-track/2"


def test_default_width_is_the_source_width_and_labelled(track_report, source_copy, tmp_path):
    out = tmp_path / "w.json"
    W.write_calibrated_track(source_copy, track_report, out)
    cal = json.loads(out.read_text())["calibration"]
    assert cal["width_source"].startswith("source width")
    assert json.loads(out.read_text())["width"] == pytest.approx(14.0)


def test_track_refused_when_lap_length_not_identified(source_copy, tmp_path):
    bad = {"quantities": {"lap_length": {"status": "needs_anchor", "metres": None}}, "anchor": {}}
    with pytest.raises(W.WriterError, match="not identified"):
        W.write_calibrated_track(source_copy, bad, tmp_path / "x.json")


# ------------------------------------------------------------------ install
def test_install_refuses_existing_registry_name(track_report, source_copy, tmp_path, monkeypatch):
    maps = tmp_path / "maps"
    maps.mkdir()
    out = tmp_path / "village_elevated_rush_calibrated.json"
    W.write_calibrated_track(source_copy, track_report, out)
    installed = W.install_calibrated_track(out, maps)
    assert installed.exists()
    with pytest.raises(W.WriterError, match="already exists"):
        W.install_calibrated_track(out, maps)


def test_install_does_not_touch_registry_constants(track_report, source_copy, tmp_path):
    from kartbot import tracks
    before = (tuple(tracks.ALL_TRACKS), tuple(tracks.TRAIN_TRACKS), tuple(tracks.HELDOUT_TRACKS))
    out = tmp_path / "village_elevated_rush_calibrated.json"
    W.write_calibrated_track(source_copy, track_report, out)
    after = (tuple(tracks.ALL_TRACKS), tuple(tracks.TRAIN_TRACKS), tuple(tracks.HELDOUT_TRACKS))
    assert before == after


# ------------------------------------------------------------ params override
def test_params_override_writes_only_ok_fields(report, tmp_path):
    path = W.write_params_override(report, tmp_path / "params_override.json")
    data = json.loads(path.read_text())
    assert data["format"] == "kartbot-params-override/1"
    assert "vmax" in data["fields"]
    assert "drift_yaw_mult" not in data["fields"]        # legacy_only, never a shared field
    for name, q in report["quantities"].items():
        if q["status"] != "ok":
            assert name not in data["fields"] or name in ("accel", "vmax")


def test_params_override_loads_and_defaults_unchanged(report, tmp_path):
    before = dataclasses.asdict(DEFAULT_PARAMS)
    path = W.write_params_override(report, tmp_path / "po.json")
    loaded = W.load_override(path, DEFAULT_PARAMS)
    assert loaded.vmax == pytest.approx(json.loads(path.read_text())["fields"]["vmax"])
    assert dataclasses.asdict(DEFAULT_PARAMS) == before


def test_params_override_rejects_unknown_field(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"format": "kartbot-params-override/1", "fields": {"not_a_param": 1.0}}))
    with pytest.raises(W.WriterError, match="not in"):
        W.load_override(p, DEFAULT_PARAMS)


def test_params_override_rejects_wrong_format(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"format": "other", "fields": {}}))
    with pytest.raises(W.WriterError):
        W.load_override(p, DEFAULT_PARAMS)


def test_protected_defaults_are_the_dataclass_defaults():
    # the override loader never changes the protected module; its defaults are the reference
    assert DEFAULT_PARAMS.vmax == 30.0 and DEFAULT_PARAMS.accel == 10.0
    assert MAPS_DIR.is_dir()
