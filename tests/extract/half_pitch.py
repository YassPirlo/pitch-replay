"""Known camera over a half pitch, seen from beside the halfway line."""

import numpy as np
from pitch_replay.extract.homography import project, unproject
from pitch_replay.extract.calibration import Calibration, Keyframe


def camera_h(pan=0.0, size=(960, 540)):
    """Image -> pitch. Everything in the half pitch stays in frame."""
    w, h = size
    camera = np.array(
        [[w / 90, 0.1, w / 2 + pan], [0.0, h / 72, h / 2], [0.0, 0.0012, 1.0]]
    )
    return np.linalg.inv(camera)


def clicks(H, spec, names=None):
    table = spec.landmarks()
    names = list(table) if names is None else names
    return {n: tuple(map(float, unproject(H, [table[n]])[0])) for n in names}


def half_calibration(hs, fps, frames, spec):
    return Calibration(
        "synthetic",
        fps,
        spec.length,
        spec.width,
        [Keyframe(f, clicks(hs[f], spec)) for f in frames],
        spec.layout,
    )


__all__ = ["camera_h", "clicks", "half_calibration", "project", "unproject"]
