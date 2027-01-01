import numpy as np
import pandas as pd
import pytest
import skia

from legacy_pitch_layer import legacy_pitch_layer
from pitch_replay import stats
from pitch_replay.pitch import preset
from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, FRAME_COLUMNS, MatchMeta, TeamMeta


def half_clip(points, n=1, **spec):
    spec = preset("7v7-half", **spec)
    meta = MatchMeta(
        25,
        TeamMeta("Yellow", "#F0E13C"),
        TeamMeta("White", "#FFFFFF"),
        "test",
        n,
        [],
        spec.length,
        spec.width,
        home_attacks="right",
        pitch=spec.layout,
    )
    rows = [
        (f, f / 25, i + 1, role, x, y, True, 1.0)
        for f in range(n)
        for i, (role, x, y) in enumerate(points)
    ]
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))


def array(image):
    return image.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)


def pixel(r, image, x, y, opts):
    px, py = r.pitch_to_px(x, y, opts)
    return image[round(py), round(px)].astype(int)


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720)])
@pytest.mark.parametrize("hud", [True, False])
def test_full_pitch_drawing_is_pixel_identical(size, hud):
    r = Renderer(synthetic_clip(0.1))
    opts = RenderOptions(*size, hud=hud)
    cx, cy, scale, _ = r._geometry(opts)
    expected = legacy_pitch_layer(*size, cx, cy, scale, 105, 68)
    np.testing.assert_array_equal(array(r._pitch_layer(opts)), array(expected))


@pytest.mark.parametrize("near", [None, 22.0, 29.0])
def test_half_pitch_solid_limit_and_faint_markings(near):
    clip = half_clip([], near_limit_y=near)
    r, opts = Renderer(clip), RenderOptions(hud=False)
    image = r.frame_image(0, opts)
    limit = clip.meta.spec.play_y[1]
    ground = pixel(r, image, 25, 5, opts)
    boundary = np.abs(pixel(r, image, 25, limit, opts) - ground).sum()
    penalty = np.abs(pixel(r, image, 12, -26.25 + 16.5, opts) - ground).sum()
    assert boundary > 2 * penalty > 40
    goal = pixel(r, image, 34.8, clip.meta.spec.goal_y, opts)
    post = pixel(r, image, 34.8, clip.meta.spec.goal_y + 2.5, opts)
    assert np.abs(post - goal).sum() > 150
    for y in clip.meta.spec.extent_y:
        assert 0 < r.pitch_to_px(0, y, opts)[1] < opts.height


def test_heatmap_and_control_cover_the_play_area():
    players = [
        *(("home", x, y) for x, y in [(-20, -10), (-20, 10), (-10, 0)]),
        *(("away", x, y) for x, y in [(20, -10), (20, 10), (10, 0)]),
    ]
    clip = half_clip([*players, ("home", 0.5, 22.5)], near_limit_y=22.0)
    heat = stats.heatmap(clip, "home")
    assert heat.shape == (49, 68)
    assert heat.sum() == 4 and heat[-1].sum() == 1  # on the line, inside the margin
    grid, share = stats.space_control(clip, 0)
    assert grid.shape == (48, 68)
    assert grid[0, 0] == 0 and grid[0, -1] == 1
    assert share["home"] + share["away"] > 0.95
    # The cell centres are in metres from the far line to the cones.
    assert clip.visible_polygon(0)[:, 1].tolist() == [-26.25, -26.25, 22, 22]


def test_keeper_excluded_only_in_front_of_a_small_goal():
    team = [("home", -20.0, -10.0), ("home", -20, 10), ("home", -10, 0), ("home", 0, 5)]
    shape = stats.team_shape(half_clip([*team, ("home", -32, 0)]), 0, "home")
    assert shape["n"] == 4 and shape["length_m"] == 20
    # Deep but in the corner, far from the small goal: an outfield player.
    shape = stats.team_shape(half_clip([*team, ("home", -32, 20)]), 0, "home")
    assert shape["n"] == 5
    # x = -23 is inside a full-size penalty area depth but outside the 10 m zone.
    shape = stats.team_shape(half_clip([*team, ("home", -23.5, 0)]), 0, "home")
    assert shape["n"] == 5


def test_defensive_line_margin_follows_the_near_limit():
    team = [("home", x, y) for x, y in [(-20, -10), (-15, 10), (-10, 0), (0, 5)]]
    clip = half_clip(team, near_limit_y=20.0)
    clip.meta.source_video = "x"
    far, near = -26.25, 20
    clip = Clip(
        clip.meta,
        clip.frames,
        pd.DataFrame(
            {"frame": [0], "polygon": [[-34, far, 34, far, 34, near, -34, near]]}
        ),
    )
    assert stats.defensive_line(clip, 0, "home") == {"x": -20.0, "height_m": 14.0}
