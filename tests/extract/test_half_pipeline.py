import json

import cv2
import numpy as np
import pandas as pd
import pytest

from half_pitch import camera_h, half_calibration, unproject
from pitch_replay.extract.calibration import KeyframeFlowMapper
from pitch_replay.extract.detect import FakeDetector
from pitch_replay.extract.pipeline import ExtractConfig, run_extract
from pitch_replay.pitch import preset
from pitch_replay.stats import heatmap, summary
from pitch_replay.tracking import load_clip

SPEC = preset("7v7-half", near_limit_y=23.0)
N, FPS = 41, 10
BGR = {"yellow": (60, 225, 240), "white": (235, 235, 235), "orange": (0, 120, 255)}


def people(f):
    """(id, kit, x, y): two sevens, an orange referee, and non-players."""
    t = f / FPS
    for team, kit, s in ((0, "yellow", -1), (1, "white", 1)):
        spots = [(31, -1), (20, -14), (20, 12), (12, -5), (11, 8), (5, -16), (4, 15)]
        for i, (x, y) in enumerate(spots):
            move = 0.4 if i == 0 else 1.5
            yield (
                1 + 7 * team + i, kit,
                s * x + move * np.sin(t + i), y + move * np.cos(t + i),
            )  # fmt: skip
    yield 15, "orange", 1 + 2 * np.sin(t), 2.0
    yield 16, "yellow", -8, 25.5  # substitute beyond the cones
    yield 17, "white", 15, 25.8
    yield 18, "white", 37.0, -6  # spectator behind a small goal
    yield 19, "yellow", 16 + np.sin(t), 23.2  # eighth yellow player on the line


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("half") / "half.mp4"
    size = (960, 540)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    assert writer.isOpened()
    rows, hs = [], []
    rng = np.random.default_rng(0)
    texture = rng.uniform([-40, -30], [40, 30], (250, 2))
    for f in range(N):
        H = camera_h(12 * np.sin(f / FPS * 0.5))
        hs.append(H)
        image = np.full((540, 960, 3), (30, 84, 28), np.uint8)
        for u, v in unproject(H, texture).round().astype(int):
            cv2.circle(image, (int(u), int(v)), 1, (38, 100, 36), -1)
        for line in SPEC.markings():
            px = unproject(H, np.array(line)).round().astype("int32")
            cv2.polylines(image, [px], False, (225, 235, 225), 2, cv2.LINE_AA)
        # Blue lines of another pitch, which nothing may rely on.
        for y in (-3.0, 23.0):
            px = unproject(H, [(-34, y), (34, y)]).round().astype("int32")
            cv2.polylines(image, [px], False, (200, 90, 20), 2, cv2.LINE_AA)
        for tid, kit, x, y in people(f):
            u, v = unproject(H, [(x, y)])[0]
            box = (u - 5, v - 24, u + 5, v)
            rows.append((f, tid, "person", *box))
            a, b, c, d = map(round, box)
            cv2.rectangle(image, (a, b), (c, d), BGR[kit], -1)
        u, v = unproject(H, [(-10 + 0.5 * f, 4)])[0]
        rows.append((f, 0, "ball", u - 2, v - 2, u + 2, v + 2))
        writer.write(image)
    writer.release()
    columns = ["frame", "track_id", "role", "x1", "y1", "x2", "y2"]
    return path, hs, pd.DataFrame(rows, columns=columns)


def config(hs, boxes, spec=SPEC, frames=(0, 20, 40)):
    return ExtractConfig(
        detector=FakeDetector(boxes),
        mapper=KeyframeFlowMapper(half_calibration(hs, FPS, frames, spec)),
    )


def test_half_pitch_pipeline_end_to_end(video, tmp_path):
    path, hs, boxes = video
    run_extract(path, tmp_path, config(hs, boxes))
    clip = load_clip(tmp_path)
    assert clip.meta.spec == SPEC
    assert all(clip.usable(f) for f in range(N))
    for f in (5, 20, 35):
        measured = clip.at(f).query("observed and role != 'ball'")
        assert measured.role.value_counts().to_dict() == {
            "home": 8, "away": 7, "referee": 1,
        }  # fmt: skip
        xy = measured[["x", "y"]].to_numpy()
        kept = [p for p in people(f) if p[0] not in (16, 17, 18)]
        for tid, kit, x, y in kept:
            d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
            assert d.min() < 0.6, (f, tid, d.min())
            role = measured.role.iloc[int(np.argmin(d))]
            assert role == {"yellow": "home", "white": "away", "orange": "referee"}[kit]
    assert clip.frames.role.eq("ball").sum() > 0.9 * N
    assert max(p[1::2].max() for p in clip.view.polygon) <= 23.01
    assert heatmap(clip, "home").shape == (50, 68)
    assert summary(clip)["teams"]["home"]["space_frames"] > 0.9 * N


def test_changing_near_limit_reuses_mapping(video, tmp_path):
    path, hs, boxes = video
    run_extract(path, tmp_path, config(hs, boxes))
    wider = preset("7v7-half", near_limit_y=26.0)
    cfg = config(hs, boxes, wider)

    def fail(*a):
        raise AssertionError("mapping recomputed")

    cfg.mapper.map_frames = fail
    clip = run_extract(path, tmp_path, cfg)
    assert clip.meta.spec == wider
    # The substitutes now stand inside the play area.
    assert len(clip.at(20).query("observed and role != 'ball'")) == 18
    assert (
        json.loads((tmp_path / "match.json").read_text())["pitch"]["near_limit_y"] == 26
    )


def test_window_keeps_the_half_pitch(video, tmp_path):
    path, hs, boxes = video
    cfg = config(hs, boxes, frames=(0, 40))
    cfg.start_s, cfg.end_s = 1.0, 3.0
    boxes = boxes.loc[boxes.frame.between(10, 29)].copy()
    boxes["frame"] -= 10
    cfg.detector = FakeDetector(boxes)
    clip = run_extract(path, tmp_path, cfg)
    assert clip.meta.spec == SPEC and sum(clip.usable(f) for f in range(20)) >= 18
