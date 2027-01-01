"""One description of the pitch, shared by calibration, extraction, stats and rendering.

Two notions are kept apart:

* the calibration reference: the painted white rectangle, ``length`` (x) by
  ``width`` (y), whose centre is the coordinate origin;
* the play area: where the match is played. In 11v11 they coincide. In
  ``7v7-half`` the near limit is a movable row of cones, so it can change without
  moving any calibration landmark.

Negative y is far from the camera. This module needs no extraction dependency.
"""

from dataclasses import dataclass
import math

import numpy as np

CIRCLE_RADIUS = 9.15
ARC_HALF = math.sqrt(CIRCLE_RADIUS**2 - 5.5**2)
PRESETS = ("11v11", "7v7-half")
# PROVISIONAL seven-a-side values: small-goal width and keeper zone radius.
SMALL_GOAL_WIDTH = 5.0
KEEPER_ZONE_M = 10.0
# How far past a play-area line a person may stand and still be a player.
PLAYER_MARGIN_M = 1.0


@dataclass(frozen=True)
class PitchLayout:
    """What a file records beside its pitch_length/pitch_width; None means default."""

    name: str = "11v11"
    near_limit_y: float | None = None
    goal_centre_y: float | None = None
    goal_width: float | None = None


@dataclass(frozen=True)
class PitchSpec(PitchLayout):
    """A layout with its reference rectangle: length along x, width along y."""

    length: float = 105.0
    width: float = 68.0

    def __post_init__(self):
        if self.name not in PRESETS:
            raise ValueError(
                f"unknown pitch {self.name!r}; choose " + " or ".join(PRESETS)
            )
        given = (self.near_limit_y, self.goal_centre_y, self.goal_width)
        if not self.is_half:
            if any(v is not None for v in given):
                raise ValueError("near limit and goal settings require pitch 7v7-half")
            return
        if not all(
            math.isfinite(v)
            for v in (self.length, self.width, *(v for v in given if v is not None))
        ):
            raise ValueError("pitch dimensions must be finite")
        if self.length < 41 or self.width < 30:
            raise ValueError("half pitch too small for regulation markings")
        far, near = self.play_y
        if near < far + 10 or near > self.width / 2 + 20:
            raise ValueError(
                f"near limit {near:g} m must be between {far + 10:g} and {self.width / 2 + 20:g} m"
            )
        half = self.goal_size / 2
        if half <= 0 or self.goal_y - half < far or self.goal_y + half > near:
            raise ValueError("small goals must lie within the play area")

    @property
    def is_half(self) -> bool:
        return self.name == "7v7-half"

    @property
    def layout(self) -> PitchLayout:
        return PitchLayout(
            self.name, self.near_limit_y, self.goal_centre_y, self.goal_width
        )

    @property
    def full_length(self) -> float:
        """Length of the painted full-size pitch."""
        return 2 * self.width if self.is_half else self.length

    @property
    def full_width(self) -> float:
        return self.length if self.is_half else self.width

    @property
    def play_y(self) -> tuple[float, float]:
        near = self.width / 2 if self.near_limit_y is None else self.near_limit_y
        return -self.width / 2, near

    @property
    def extent_y(self) -> tuple[float, float]:
        """Everything worth drawing: the play area and the painted rectangle."""
        return -self.width / 2, max(self.width / 2, self.play_y[1])

    @property
    def goal_y(self) -> float:
        return (
            sum(self.play_y) / 2 if self.goal_centre_y is None else self.goal_centre_y
        )

    @property
    def goal_size(self) -> float:
        if self.goal_width is not None:
            return self.goal_width
        return SMALL_GOAL_WIDTH if self.is_half else 7.32

    def contains(self, x, y, margin=0.0):
        far, near = self.play_y
        x, y = np.asarray(x), np.asarray(y)
        return (
            (np.abs(x) <= self.length / 2 + margin)
            & (y >= far - margin)
            & (y <= near + margin)
        )

    def near_goal(self, x, y, sign):
        """Within the keeper zone of the match goal at x = sign * length / 2."""
        across = np.maximum(np.abs(np.asarray(y) - self.goal_y) - self.goal_size / 2, 0)
        return np.hypot(np.asarray(x) - sign * self.length / 2, across) <= KEEPER_ZONE_M

    def fixed_spots(self) -> np.ndarray:
        """Painted spots a ball detector can mistake for the ball."""
        if self.is_half:
            return np.array([[0, -self.width / 2 + 11], [0, self.width / 2]])
        return np.array([[-self.length / 2 + 11, 0], [0, 0], [self.length / 2 - 11, 0]])

    def landmarks(self) -> dict[str, tuple[float, float]]:
        if self.is_half:
            return _half_landmarks(self.length, self.width)
        return _full_landmarks(self.length, self.width)

    def markings(self) -> list:
        """Painted white lines, as polylines in metres."""
        return (_half_markings if self.is_half else _full_markings)(
            self.length, self.width
        )

    def play_lines(self) -> list:
        """Match limit and goal mouths; never used to calibrate."""
        if not self.is_half:
            return []
        x, (far, near) = self.length / 2, self.play_y
        half = self.goal_size / 2
        return [
            [(-x, far), (x, far), (x, near), (-x, near), (-x, far)],
            *(
                [
                    (s * x, self.goal_y - half),
                    (s * (x + 1.5), self.goal_y - half),
                    (s * (x + 1.5), self.goal_y + half),
                    (s * x, self.goal_y + half),
                ]
                for s in (-1, 1)
            ),
        ]


def preset(
    name: str = "11v11",
    full_length: float = 105.0,
    full_width: float = 68.0,
    near_limit_y: float | None = None,
    goal_centre_y: float | None = None,
    goal_width: float | None = None,
) -> PitchSpec:
    """Build a pitch from the dimensions of the painted full-size pitch."""
    length, width = (
        (full_width, full_length / 2)
        if name == "7v7-half"
        else (full_length, full_width)
    )
    return PitchSpec(name, near_limit_y, goal_centre_y, goal_width, length, width)


def spec_for(layout: PitchLayout, length: float, width: float) -> PitchSpec:
    return PitchSpec(
        layout.name,
        layout.near_limit_y,
        layout.goal_centre_y,
        layout.goal_width,
        length,
        width,
    )


def read_layout(data) -> PitchLayout:
    """Files written before pitch layouts existed are 11v11."""
    return PitchLayout() if data is None else PitchLayout(**data)


def _half_landmarks(length, width):
    far, near = -width / 2, width / 2
    p = {}
    for side, s in (("left", -1), ("right", 1)):
        p[f"far_corner_{side}"] = (s * length / 2, far)
        p[f"halfway_corner_{side}"] = (s * length / 2, near)
        p[f"penalty_area_goal_line_{side}"] = (s * 20.16, far)
        p[f"penalty_area_front_{side}"] = (s * 20.16, far + 16.5)
        p[f"goal_area_goal_line_{side}"] = (s * 9.16, far)
        p[f"goal_area_front_{side}"] = (s * 9.16, far + 5.5)
        p[f"full_goal_post_{side}"] = (s * 3.66, far)
        p[f"penalty_arc_{side}"] = (s * ARC_HALF, far + 16.5)
        p[f"centre_circle_{side}"] = (s * CIRCLE_RADIUS, near)
    p["penalty_spot"] = (0.0, far + 11)
    p["centre_circle_top"] = (0.0, near - CIRCLE_RADIUS)
    return p


def _half_markings(length, width):
    far, near, x = -width / 2, width / 2, length / 2
    lines = [[(-x, far), (x, far), (x, near), (-x, near), (-x, far)]]
    for depth, half in ((16.5, 20.16), (5.5, 9.16)):
        lines.append(
            [(-half, far), (-half, far + depth), (half, far + depth), (half, far)]
        )
    edge = math.asin(5.5 / CIRCLE_RADIUS)
    for centre, angles in (
        (far + 11, np.linspace(edge, math.pi - edge, 40)),
        (near, np.linspace(-math.pi, 0, 50)),
    ):
        lines.append(
            np.column_stack(
                (
                    CIRCLE_RADIUS * np.cos(angles),
                    centre + CIRCLE_RADIUS * np.sin(angles),
                )
            )
        )
    return lines


def _full_landmarks(length: float, width: float) -> dict[str, tuple[float, float]]:
    if not math.isfinite(length + width) or length < 40 or width < 41:
        raise ValueError("pitch too small for regulation markings")
    p = {
        "centre_spot": (0.0, 0.0),
        "halfway_far": (0.0, -width / 2),
        "halfway_near": (0.0, width / 2),
        "halfway_top": (0.0, -width / 2),
        "halfway_bottom": (0.0, width / 2),
    }
    for name, pt in [
        ("top", (0.0, -9.15)),
        ("bottom", (0.0, 9.15)),
        ("left", (-9.15, 0.0)),
        ("right", (9.15, 0.0)),
    ]:
        p["centre_circle_" + name] = pt
    arc_y = math.sqrt(9.15**2 - 5.5**2)
    for side, sign in [("left", -1), ("right", 1)]:
        goal = sign * length / 2
        for name, y in [
            ("far", -width / 2),
            ("near", width / 2),
            ("top", -width / 2),
            ("bottom", width / 2),
        ]:
            p[f"{side}_corner_{name}"] = (goal, y)
        p[f"{side}_penalty_spot"] = (goal - sign * 11, 0.0)
        for area, depth, half in [
            ("penalty_area", 16.5, 20.16),
            ("goal_area", 5.5, 9.16),
        ]:
            x0, x1 = sorted((goal, goal - sign * depth))
            for horiz, x in [("left", x0), ("right", x1)]:
                for vert, y in [("top", -half), ("bottom", half)]:
                    p[f"{side}_{area}_{vert}_{horiz}"] = (x, y)
        for name, y in [("far", -arc_y), ("near", arc_y)]:
            p[f"{side}_penalty_arc_{name}"] = (goal - sign * 16.5, y)
    return p


def _full_markings(length, width):
    lines = [
        [
            (-length / 2, -width / 2),
            (length / 2, -width / 2),
            (length / 2, width / 2),
            (-length / 2, width / 2),
            (-length / 2, -width / 2),
        ],
        [(0, -width / 2), (0, width / 2)],
    ]
    angles = np.linspace(0, 2 * np.pi, 100)
    lines.append(np.column_stack((9.15 * np.cos(angles), 9.15 * np.sin(angles))))
    for s in (-1, 1):
        for d, w in ((16.5, 20.16), (5.5, 9.16)):
            lines.append(
                [
                    (s * length / 2, -w),
                    (s * (length / 2 - d), -w),
                    (s * (length / 2 - d), w),
                    (s * length / 2, w),
                ]
            )
    return lines
