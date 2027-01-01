import cv2
import numpy as np
import pandas as pd
import pytest

from half_pitch import camera_h
from pitch_replay.extract.auto_pitch import KeypointModelMapper
from pitch_replay.extract.ball import select_ball
from pitch_replay.extract.homography import CalibrationError, visible_polygon
from pitch_replay.extract.teams import assign_roles, track_colours
from pitch_replay.pitch import preset
from test_ball import dets, maps

HALF = preset("7v7-half", near_limit_y=22.0)
YELLOW, WHITE, ORANGE = (240, 225, 60), (235, 235, 235), (255, 120, 0)


def lab(rgb):
    return cv2.cvtColor(np.array([[rgb]], np.float32) / 255, cv2.COLOR_RGB2LAB)[0, 0]


def teams(*extra):
    """Seven yellow, seven white, then (rgb, x, y) tracks numbered from 15."""
    people = [
        *((YELLOW, -20 + 3 * i, -12 + 4 * i) for i in range(7)),
        *((WHITE, 20 - 3 * i, -12 + 4 * i) for i in range(7)),
        *extra,
    ]
    colours = pd.DataFrame(
        [(i, *lab(rgb)) for i, (rgb, _, _) in enumerate(people, 1)],
        columns=["track_id", "L", "a", "b"],
    )
    positions = pd.DataFrame(
        [(f, i, x, y) for f in range(5) for i, (_, x, y) in enumerate(people, 1)],
        columns=["frame", "track_id", "x", "y"],
    )
    roles, _ = assign_roles(colours, positions, spec=HALF)
    return roles.set_index("track_id").role


@pytest.mark.parametrize(
    ("x", "y", "role"),
    [
        (0, 0, "referee"),
        # Less than 25 m from a goal line, yet outside the keeper zones.
        (-15, 0, "referee"),
        (20, 5, "referee"),
        (-30, 18, "referee"),
        # In front of the full-size goal: decoration, so still the referee.
        (0, -24, "referee"),
        (-31, -2, "home"),
        (30, 0, "away"),
    ],
)
def test_orange_bib_is_keeper_only_near_a_small_goal(x, y, role):
    assert teams((ORANGE, x, y))[15] == role


def test_people_outside_the_play_area_are_dropped():
    roles = teams(
        (YELLOW, 5, 22.6),  # player on the cone line
        (WHITE, -34.6, 3),  # player on the goal line
        (YELLOW, 5, 24.5),  # substitute between the cones and the halfway line
        (WHITE, 37, 0),  # spectator behind a small goal
        (WHITE, 0, -28.5),  # spectator behind the full-size goal line
    )
    assert roles[15] == "home" and roles[16] == "away"
    assert not {17, 18, 19} & set(roles.index)


def sampled(rgb, grass=(39, 118, 42), **kwargs):
    image = np.full((80, 80, 3), grass[::-1], np.uint8)
    image[10:70, 28:52] = rgb[::-1]
    boxes = pd.DataFrame(
        [(0, 1, 24, 10, 56, 70)], columns=["frame", "track_id", "x1", "y1", "x2", "y2"]
    )
    return track_colours(boxes, [(0, image)], **kwargs)[["L", "a", "b"]].to_numpy()


@pytest.mark.parametrize(
    "rgb", [(255, 255, 0), (220, 255, 40), YELLOW, (170, 160, 50), WHITE, ORANGE]
)
def test_yellow_shirts_are_not_grass_on_half_pitch(rgb):
    colour = sampled(rgb, spec=HALF)
    assert len(colour) == 1 and np.linalg.norm(colour[0] - lab(rgb)) < 5


def test_full_pitch_colour_sampling_unchanged():
    assert len(sampled((255, 255, 0))) == 0


def ball(points, n):
    d = dets(points)
    d.attrs["pitch_spec"] = HALF
    return select_ball(d, maps(n), 25)


def test_ball_ignores_half_pitch_marks_and_outside():
    for x, y in [(0, -26.25 + 11), (0, 26.25)]:
        assert ball([(f, x, y, 0.9) for f in range(50)], 50).empty
    # The 11v11 spots mean nothing here: a lone detection there is kept.
    assert len(ball([(0, 0, 0, 0.9)], 1)) == 1
    assert len(ball([(0, 23, 0, 0.9)], 1)) == 1
    assert len(ball([(0, 5, 23.5, 0.9)], 1)) == 1
    assert ball([(0, 5, 24.5, 0.9)], 1).empty


def test_visible_polygon_stops_at_the_near_limit():
    polygon = visible_polygon(camera_h(), 960, 540, 68, 52.5, near_y=22.0)
    np.testing.assert_allclose(
        sorted(map(tuple, polygon)),
        sorted([(-34, -26.25), (34, -26.25), (34, 22), (-34, 22)]),
        atol=1e-6,
    )


def test_automatic_pitch_model_refuses_half_pitch():
    with pytest.raises(CalibrationError, match="11v11"):
        KeypointModelMapper("missing.pt", pitch=HALF)
