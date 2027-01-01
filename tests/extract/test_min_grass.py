import cv2
import numpy as np
import pytest

from pitch_replay.cli import main
from pitch_replay.extract import pipeline
from pitch_replay.extract.video import VideoReader
from pitch_replay.extract.calibration import KeyframeFlowMapper, save_calibration
from pitch_replay.extract.detect import FakeDetector
from pitch_replay.extract.shots import find_segments
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast
from test_calibration import calibration


@pytest.fixture
def broadcast(tmp_path):
    path = tmp_path / "v.mp4"
    hs, boxes = make_broadcast(synthetic_clip(4.1, 10), path)
    return path, calibration(hs, 10, [0, 20, 40]), boxes


def test_night_frame_with_30_percent_grass(tmp_path):
    path = tmp_path / "night.mp4"
    image = np.full((540, 960, 3), 18, np.uint8)
    image[round(540 * (1 - 0.305)) :] = (30, 84, 28)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
    for _ in range(20):
        w.write(image)
    w.release()
    with VideoReader(path) as r:
        assert [s.usable for s in find_segments(r)] == [False]
        assert [s.usable for s in find_segments(r, min_grass=0.25)] == [True]


def test_threshold_reaches_both_segmentations(broadcast, tmp_path, monkeypatch):
    path, c, boxes = broadcast
    seen = []

    def spy(reader, **kwargs):
        seen.append(kwargs)
        return find_segments(reader, **kwargs)

    monkeypatch.setattr(pipeline, "find_segments", spy)
    boxes = boxes.loc[boxes.frame.between(10, 29)].assign(frame=lambda d: d.frame - 10)
    cfg = pipeline.ExtractConfig(
        1.0, 3.0, detector=FakeDetector(boxes), mapper=KeyframeFlowMapper(c)
    )
    assert cfg.min_grass == 0.35
    cfg.min_grass = 0.2
    pipeline.run_extract(path, tmp_path / "out", cfg)
    assert seen == [{"min_grass": 0.2}] * 2


def test_cli_min_grass(broadcast, tmp_path, monkeypatch, capsys):
    path, c, _ = broadcast
    save_calibration(c, tmp_path / "c.json")
    seen = []
    monkeypatch.setattr(pipeline, "run_extract", lambda v, o, cfg, p: seen.append(cfg))
    monkeypatch.setattr(
        "pitch_replay.extract.detect.RFDetrDetector", lambda *a, **k: None
    )
    base = ["extract", str(path), "-o", str(tmp_path / "o"), "--calibration"]
    base.append(str(tmp_path / "c.json"))
    assert main(base) == 0 and main([*base, "--min-grass", "0.25"]) == 0
    assert [cfg.min_grass for cfg in seen] == [0.35, 0.25]
    for bad in ("-0.1", "1.5", "nan"):
        assert main([*base, "--min-grass", bad]) == 2
        assert "min-grass" in capsys.readouterr().err
