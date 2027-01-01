import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from pitch_replay.pitch import PRESETS, PitchLayout, preset
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import TrackingFormatError, load_clip, save_clip


def test_pitch_module_needs_no_extraction_dependency():
    code = (
        "import sys, pitch_replay.pitch; "
        "assert not {'cv2','torch','sklearn','rfdetr','supervision'} & set(sys.modules)"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_presets_and_full_pitch_dimensions():
    assert set(PRESETS) == {"11v11", "7v7-half"}
    full, half = preset(), preset("7v7-half")
    assert (full.name, full.length, full.width) == ("11v11", 105, 68)
    assert (half.length, half.width) == (68, 52.5)
    custom = preset("7v7-half", full_length=100, full_width=64)
    assert (custom.length, custom.width) == (64, 50)
    assert (custom.full_length, custom.full_width) == (100, 64)


def test_half_landmarks():
    p = preset("7v7-half").landmarks()
    far, near = -26.25, 26.25
    expected = {
        (-34, far), (34, far), (-34, near), (34, near),
        (-20.16, far), (20.16, far), (-20.16, far + 16.5), (20.16, far + 16.5),
        (-9.16, far), (9.16, far), (-9.16, far + 5.5), (9.16, far + 5.5),
        (-3.66, far), (3.66, far), (0, far + 11),
        (-7.31, far + 16.5), (7.31, far + 16.5),
        (-9.15, near), (9.15, near), (0, near - 9.15),
    }  # fmt: skip
    assert len(p) == len(expected) == 20
    for point in expected:
        assert min(np.hypot(*np.subtract(q, point)) for q in p.values()) < 0.005


def test_play_area_is_separate_from_calibration_reference():
    a = preset("7v7-half")
    b = preset("7v7-half", near_limit_y=22.0)
    assert a.play_y == (-26.25, 26.25) and b.play_y == (-26.25, 22)
    assert a.goal_y == 0 and b.goal_y == pytest.approx(-2.125)
    assert a.landmarks() == b.landmarks()
    assert preset("7v7-half", near_limit_y=22.0, goal_centre_y=1).goal_y == 1
    assert b.extent_y == (-26.25, 26.25)  # the halfway line stays drawn
    assert preset("7v7-half", near_limit_y=28.0).extent_y == (-26.25, 28)


def test_contains_margin_and_goal_zone():
    p = preset("7v7-half", near_limit_y=22.0)
    assert p.contains([0, 0, 34.9, 35.1], [22.9, 23.1, 0, 0], 1).tolist() == [
        True, False, True, False,
    ]  # fmt: skip
    y = p.goal_y
    assert p.near_goal([-25, -23, 25], [y, y, y], -1).tolist() == [True, False, False]
    # The full-size penalty area is decoration, not a seven-a-side keeper zone.
    assert not p.near_goal(0, -20, -1) and not p.near_goal(0, -20, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"near_limit_y": float("nan")},
        {"near_limit_y": -26},
        {"near_limit_y": 80},
        {"goal_centre_y": 26},
        {"goal_width": 0},
        {"full_width": 30},
        {"full_length": 50},
    ],
)
def test_invalid_half_pitch_rejected(kwargs):
    with pytest.raises(ValueError):
        preset("7v7-half", **kwargs)


def test_invalid_layouts_rejected():
    with pytest.raises(ValueError, match="unknown pitch"):
        preset("5v5")
    with pytest.raises(ValueError, match="7v7-half"):
        preset("11v11", near_limit_y=20)


def test_match_json_round_trip_and_old_file(tmp_path):
    clip = synthetic_clip(0.3)
    assert clip.meta.pitch == PitchLayout()
    spec = preset("7v7-half", near_limit_y=24, goal_centre_y=-1, goal_width=4)
    clip.meta.pitch = spec.layout
    clip.meta.pitch_length, clip.meta.pitch_width = spec.length, spec.width
    save_clip(clip, tmp_path)
    assert json.loads((tmp_path / "match.json").read_text())["pitch"] == {
        "name": "7v7-half",
        "near_limit_y": 24,
        "goal_centre_y": -1,
        "goal_width": 4,
    }
    assert load_clip(tmp_path).meta.spec == spec
    data = json.loads((tmp_path / "match.json").read_text())
    del data["pitch"]
    (tmp_path / "match.json").write_text(json.dumps(data))
    assert load_clip(tmp_path).meta.spec.name == "11v11"
    data["pitch"] = {"name": "5v5"}
    (tmp_path / "match.json").write_text(json.dumps(data))
    with pytest.raises(TrackingFormatError, match="pitch"):
        load_clip(tmp_path)


def test_half_view_polygon_uses_play_area():
    import pandas as pd
    from pitch_replay.tracking import validate_view

    meta = synthetic_clip(0.3).meta
    spec = preset("7v7-half", near_limit_y=28)
    meta.pitch, meta.pitch_length, meta.pitch_width = spec.layout, 68, 52.5
    rect = [-34, -26.25, 34, -26.25, 34, 28, -34, 28]
    validate_view(pd.DataFrame({"frame": [0], "polygon": [rect]}), meta)
    rect[5] = rect[7] = 28.5
    with pytest.raises(TrackingFormatError, match="outside pitch"):
        validate_view(pd.DataFrame({"frame": [0], "polygon": [rect]}), meta)
