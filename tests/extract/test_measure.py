import numpy as np
import pytest

from half_pitch import camera_h, clicks, half_calibration
from pitch_replay.extract.calibrate_ui import (
    CalibrationSession,
    ImageViewport,
    _run_calibrate,
)
from pitch_replay.extract.calibration import load_calibration, save_calibration
from pitch_replay.extract.homography import CalibrationError, unproject
from pitch_replay.extract.video import VideoInfo, VideoReader
from pitch_replay.pitch import preset
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast

HALF = preset("7v7-half")


def session(tmp_path):
    info = VideoInfo(tmp_path / "v.mp4", 25, 251, 960, 540)
    s = CalibrationSession(info, pitch=HALF)
    s.calibration.keyframes[0].points = clicks(camera_h(), HALF)
    return s


def test_measure_recovers_known_point_without_editing(tmp_path):
    s = session(tmp_path)
    before = s.to_calibration()
    for point in [(-12.5, 23.4), (34, 2.5), (0, 0)]:
        pixel = np.round(unproject(camera_h(), [point])[0])  # a whole-pixel click
        exact = unproject(camera_h(), [point])[0]
        assert np.linalg.norm(np.subtract(s.measure(0, *exact), point)) < 0.1
        assert np.linalg.norm(np.subtract(s.measure(0, *pixel), point)) < 0.15
    assert s.to_calibration() == before


def test_measure_needs_a_calibrated_keyframe(tmp_path):
    s = session(tmp_path)
    with pytest.raises(CalibrationError, match="calibrated keyframe"):
        s.measure(100, 10, 10)
    with pytest.raises(CalibrationError, match="calibrated keyframe"):
        s.measure(7, 10, 10)


def test_measure_key_then_click_in_window(tmp_path, monkeypatch, capsys):
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    video, out = tmp_path / "v.mp4", tmp_path / "c.json"
    make_broadcast(synthetic_clip(0.4, 10), video)
    saved = half_calibration([camera_h()], 10, [0], HALF)
    save_calibration(saved, out)
    view = ImageViewport((960, 540), (12, 70, 990, 550))
    click = view.to_screen(unproject(camera_h(), [(-12.5, 23.4)])[0])
    events = [
        [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_m, mod=0)],
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=tuple(click))],
    ]
    monkeypatch.setattr(pygame.event, "get", lambda: events.pop(0) if events else [])
    with VideoReader(video) as r:
        _run_calibrate(r, out, max_frames=4)
    assert "x = -12.50 m, y = +23.40 m" in capsys.readouterr().out
    assert load_calibration(out) == saved
