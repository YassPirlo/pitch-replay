"""Metre landmarks: top = far side (negative y); bottom = near side (+y).

Left/right are diagram directions, never teams or camera-dependent attack directions.
Box corner suffixes describe the diagram, including the goal-line corners.
Regulation markings retain their dimensions when pitch length/width changes.
"""

from ..pitch import PitchSpec


def landmarks(
    length: float = 105.0, width: float = 68.0
) -> dict[str, tuple[float, float]]:
    """11v11 landmarks; other layouts come from PitchSpec.landmarks()."""
    return PitchSpec(length=length, width=width).landmarks()


LANDMARKS = landmarks()
