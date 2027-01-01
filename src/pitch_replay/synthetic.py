"""Small deterministic offline demonstration with intentional visibility gaps."""

import numpy as np
import pandas as pd

from .pitch import PitchSpec
from .tracking import DEFAULT_TEAM_COLOURS, Clip, FRAME_COLUMNS, MatchMeta, TeamMeta


def _half_pitch_bases(spec):
    """Two 1-2-3-1 sevens playing across the half pitch, then a referee."""
    far, near = spec.play_y
    half, height, middle = spec.length / 2, near - far, (far + near) / 2
    shape = [(None, 0), (20, -0.2), (20, 0.2), (11, -0.33), (10, 0), (11, 0.33), (3, 0)]
    bases = [
        (
            sign * (half - 4 if x is None else x),
            spec.goal_y if x is None else middle + y * height + sign * 2,
        )
        for sign in (-1, 1)
        for x, y in shape
    ]
    return [*bases, (0, middle - 7)]


def synthetic_clip(
    seconds: float = 10.0,
    fps: float = 25.0,
    seed: int = 0,
    pitch: PitchSpec | None = None,
) -> Clip:
    if seconds < 0 or not np.isfinite(seconds) or fps <= 0 or not np.isfinite(fps):
        raise ValueError("seconds must be nonnegative and fps positive")
    pitch = pitch or PitchSpec()
    size = 7 if pitch.is_half else 11
    hidden = (3, 10) if pitch.is_half else (3, 15)
    n = round(seconds * fps)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, 2 * size + 1)
    bases = []
    for team in range(2):
        bases.extend(
            [
                (
                    sign * (42 if i == 0 else 28 - (i - 1) // 4 * 12),
                    0 if i == 0 else ((i - 1) % 4 - 1.5) * 15,
                )
                for i in range(11)
                for sign in [-1 if team == 0 else 1]
            ]
        )
    bases.append((0, -6))
    if pitch.is_half:
        bases = _half_pitch_bases(pitch)
    elapsed = np.zeros(2 * size + 1)
    rows = []
    for frame in range(n):
        positions = []
        for i, (bx, by) in enumerate(bases):
            observed = not (i in hidden and n // 3 <= frame < n // 2)
            if observed and frame:
                elapsed[i] += 1 / fps
            angle = elapsed[i] * 0.35 + phase[i]
            x, y = bx + 3 * np.sin(angle), by + 2 * np.cos(angle)
            positions.append((x, y))
            role = "home" if i < size else "away" if i < 2 * size else "referee"
            rows.append(
                (frame, frame / fps, i + 1, role, x, y, observed, float(observed))
            )
        # Script ownership transfers, including same-team passes and turnovers.
        # These holders stay observed throughout the intentional visibility gaps.
        holders = (1, 4, 5, 8, 11, 12) if pitch.is_half else (5, 6, 9, 16, 17, 20)
        holder = holders[int(frame / fps / 1.2) % len(holders)]
        x, y = positions[holder]
        rows.append((frame, frame / fps, 2 * size + 2, "ball", x + 0.6, y, True, 1.0))
    meta = MatchMeta(
        fps,
        TeamMeta("Home", DEFAULT_TEAM_COLOURS["home"]),
        TeamMeta("Away", DEFAULT_TEAM_COLOURS["away"]),
        f"Synthetic demonstration (seed {seed})",
        n,
        [],
        pitch.length,
        pitch.width,
        home_attacks="right",
        pitch=pitch.layout,
    )
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))
