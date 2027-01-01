import numpy as np
import pandas as pd

from pitch_replay.cli import main
from pitch_replay.pitch import preset
from pitch_replay.stats import summary
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import load_clip


def test_offline_half_demo_is_seven_a_side(tmp_path):
    args = ["demo", "--offline", "--no-view", "--pitch", "7v7-half", "-o"]
    assert main([*args, str(tmp_path)]) == 0
    clip = load_clip(tmp_path)
    assert clip.meta.spec == preset("7v7-half")
    counts = clip.at(0).role.value_counts().to_dict()
    assert counts == {"home": 7, "away": 7, "referee": 1, "ball": 1}


def test_half_demo_stays_in_play_with_passes_and_keepers():
    for near in (None, 21.0):
        spec = preset("7v7-half", near_limit_y=near)
        clip = synthetic_clip(pitch=spec)
        assert spec.contains(clip.frames.x, clip.frames.y).all()
        totals = summary(clip)
        for role in ("home", "away"):
            assert totals["pass_count"][role] >= 2
            assert totals["teams"][role]["frames_measured"] == clip.meta.n_frames
        shown = clip.at(0)
        for role, sign in (("home", -1), ("away", 1)):
            team = shown.loc[shown.role == role]
            assert np.sum(spec.near_goal(team.x, team.y, sign)) == 1
    assert clip.frames.loc[~clip.frames.observed, "track_id"].nunique() == 2


def test_full_demo_default_unchanged():
    pd.testing.assert_frame_equal(
        synthetic_clip(1).frames, synthetic_clip(1, pitch=preset()).frames
    )


def test_half_demo_needs_offline(tmp_path, capsys):
    args = ["demo", "--no-view", "--pitch", "7v7-half", "-o", str(tmp_path)]
    assert main(args) == 2
    assert "--offline" in capsys.readouterr().err
