import json

import numpy as np
import pytest

from half_pitch import camera_h, clicks, half_calibration
from pitch_replay.cli import main
from pitch_replay.extract.calibrate_ui import (
    CalibrationSession,
    _run_calibrate,
    resolve_pitch,
)
from pitch_replay.extract.calibration import (
    Calibration,
    Keyframe,
    load_calibration,
    save_calibration,
    validate_calibration,
)
from pitch_replay.extract.homography import CalibrationError, project
from pitch_replay.extract.video import VideoInfo, VideoReader
from pitch_replay.pitch import PitchLayout, preset
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast

HALF = preset("7v7-half")


def test_landmarks_recovered_from_known_homography():
    H = camera_h()
    rng = np.random.default_rng(0)
    points = {
        n: tuple(np.array(p) + rng.normal(0, 0.2, 2))
        for n, p in clicks(H, HALF).items()
    }
    c = Calibration(
        "x", 25, HALF.length, HALF.width, [Keyframe(0, points)], HALF.layout
    )
    fit = validate_calibration(c)[0]
    world = np.array(list(HALF.landmarks().values()))
    found = project(fit.H, list(clicks(H, HALF).values()))
    assert np.linalg.norm(found - world, axis=1).max() < 0.1


def test_calibration_round_trip_and_old_file(tmp_path):
    spec = preset("7v7-half", near_limit_y=23.5, goal_centre_y=-1, goal_width=4)
    c = half_calibration([camera_h()], 25, [0], spec)
    path = tmp_path / "c.json"
    save_calibration(c, path)
    assert load_calibration(path) == c and load_calibration(path).spec == spec
    old = Calibration("x", 25, 105, 68, [Keyframe(0, {"centre_spot": (1.0, 2.0)})])
    save_calibration(old, path)
    data = json.loads(path.read_text())
    del data["pitch"]
    path.write_text(json.dumps(data))
    assert load_calibration(path) == old
    assert load_calibration(path).pitch == PitchLayout()


def test_full_pitch_landmark_rejected_on_half_pitch(tmp_path):
    c = Calibration(
        "x", 25, 68, 52.5, [Keyframe(0, {"centre_spot": (1, 2)})], HALF.layout
    )
    save_calibration(c, tmp_path / "c.json")
    with pytest.raises(CalibrationError, match="centre_spot"):
        load_calibration(tmp_path / "c.json")


def test_near_limit_does_not_change_calibration():
    other = preset("7v7-half", near_limit_y=21, goal_centre_y=-3, goal_width=3)
    a = validate_calibration(half_calibration([camera_h()], 25, [0], HALF))[0]
    b = validate_calibration(half_calibration([camera_h()], 25, [0], other))[0]
    np.testing.assert_array_equal(a.H, b.H)
    assert a.residual_m == b.residual_m


def test_session_offers_half_landmarks_only(tmp_path):
    info = VideoInfo(tmp_path / "v.mp4", 25, 251, 960, 540)
    s = CalibrationSession(info, pitch=HALF)
    seen = []
    for _ in HALF.landmarks():
        seen.append(s.active_landmark)
        s.cycle_landmark()
    assert set(seen) == set(HALF.landmarks())
    with pytest.raises(ValueError, match="unknown landmark"):
        s.select_landmark("centre_spot")
    for name, pixel in clicks(camera_h(), HALF).items():
        s.select_landmark(name)
        s.place(*pixel)
    assert s.status()[0]["residual_m"] < 1e-6
    assert s.to_calibration().spec == HALF


def test_resolve_pitch_updates_only_requested_settings():
    spec = resolve_pitch(None, "7v7-half", full_length=100, near_limit=23)
    assert (spec.length, spec.width, spec.near_limit_y) == (68, 50, 23)
    c = half_calibration([camera_h()], 25, [0], HALF)
    assert resolve_pitch(c) == HALF
    assert resolve_pitch(c, near_limit=24) == preset("7v7-half", near_limit_y=24)
    with pytest.raises(ValueError, match="11v11"):
        resolve_pitch(c, "11v11")
    assert resolve_pitch(None) == preset()
    with pytest.raises(ValueError, match="7v7-half"):
        resolve_pitch(None, near_limit=3)


def test_cli_calibrate_half_then_near_limit_keeps_clicks(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    video, out = tmp_path / "v.mp4", tmp_path / "c.json"
    make_broadcast(synthetic_clip(0.4, 10), video)
    monkeypatch.setattr(
        "pitch_replay.extract.calibrate_ui._run_calibrate",
        lambda *a, **k: _run_calibrate(*a, max_frames=2, **k),
    )
    base = ["calibrate", str(video), "-o", str(out)]
    assert main([*base, "--pitch", "7v7-half"]) == 0
    c = load_calibration(out)
    assert c.spec == HALF
    c.keyframes[0].points = clicks(camera_h(), HALF)
    save_calibration(c, out)
    assert main([*base, "--near-limit", "24.5", "--goal-centre", "-1"]) == 0
    changed = load_calibration(out)
    assert changed.keyframes == c.keyframes
    assert changed.spec == preset("7v7-half", near_limit_y=24.5, goal_centre_y=-1)
    assert main([*base, "--pitch", "11v11"]) == 2
    assert load_calibration(out) == changed


def test_window_without_old_keyframes_keeps_the_pitch(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    video, out = tmp_path / "v.mp4", tmp_path / "c.json"
    make_broadcast(synthetic_clip(2, 10), video)
    save_calibration(half_calibration([camera_h()], 10, [0], HALF), out)
    with VideoReader(video, 1, 2) as r:
        _run_calibrate(r, out, max_frames=1)
    assert load_calibration(out).spec == HALF
