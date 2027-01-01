"""Torso CIELAB colours and conservative per-track team/role assignment."""

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from ..pitch import PLAYER_MARGIN_M, PitchSpec
from ..tracking import DEFAULT_TEAM_COLOURS
from .calibration import grass_mask
from .video import VideoReader


# Yellow shirts reach OpenCV hue 36, which the general grass mask also covers.
HALF_PITCH_GRASS_HUE = 40


def _torso_grass(crop, spec):
    grass = grass_mask(crop) > 0
    if spec is not None and spec.is_half:
        hue = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 0]
        grass &= hue >= HALF_PITCH_GRASS_HUE
    return grass


def track_colours(
    tracks: pd.DataFrame,
    reader: VideoReader,
    samples_per_track: int = 12,
    spec: PitchSpec | None = None,
) -> pd.DataFrame:
    requests = {}
    for tid, g in tracks.groupby("track_id"):
        for i in np.unique(
            np.linspace(0, len(g) - 1, min(samples_per_track, len(g))).astype(int)
        ):
            row = g.iloc[i]
            requests.setdefault(int(row.frame), []).append((int(tid), row))
    samples = {int(t): [] for t in tracks.track_id.unique()}
    for f, image in reader:
        rows = requests.get(f)
        if rows is None:
            continue
        h, w = image.shape[:2]
        for tid, r in rows:
            bw, bh = r.x2 - r.x1, r.y2 - r.y1
            x1, x2 = max(0, int(r.x1 + 0.2 * bw)), min(w, int(np.ceil(r.x2 - 0.2 * bw)))
            y1, y2 = (
                max(0, int(r.y1 + 0.18 * bh)),
                min(h, int(np.ceil(r.y1 + 0.55 * bh))),
            )
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            keep = ~_torso_grass(crop, spec)
            if keep.sum() < 2:
                continue
            lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            samples[tid].append(np.median(lab[keep], axis=0))
    return pd.DataFrame(
        [(t, *np.median(s, axis=0)) for t, s in samples.items() if s],
        columns=["track_id", "L", "a", "b"],
    )


def _hex(lab):
    rgb = cv2.cvtColor(np.array([[lab]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
    return "#" + "".join(
        f"{v:02X}" for v in np.clip(np.rint(rgb * 255), 0, 255).astype(int)
    )


def assign_roles(
    colours: pd.DataFrame,
    positions: pd.DataFrame,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    spec: PitchSpec | None = None,
) -> tuple[pd.DataFrame, dict]:
    defaults = {
        "home_colour": DEFAULT_TEAM_COLOURS["home"],
        "away_colour": DEFAULT_TEAM_COLOURS["away"],
    }
    med = positions.groupby("track_id")[["x", "y"]].median()
    spec = spec or PitchSpec(length=pitch_length, width=pitch_width)
    # Seven-a-side limits are close to substitutes: one margin for every test.
    row_margin, median_margin = (PLAYER_MARGIN_M,) * 2 if spec.is_half else (0, 0.5)
    outside = ~pd.Series(
        spec.contains(positions.x, positions.y, row_margin), index=positions.index
    )
    fraction = outside.groupby(positions.track_id).mean()
    allowed = med.index[spec.contains(med.x, med.y, median_margin) & (fraction <= 0.5)]
    c = (
        colours.loc[colours.track_id.isin(allowed)]
        .dropna(subset=["L", "a", "b"])
        .drop_duplicates("track_id")
    )
    result = pd.DataFrame({"track_id": allowed, "role": "unknown"})
    if len(allowed) < 6 or len(c) < 6:
        return result, defaults
    features = c[["L", "a", "b"]].to_numpy()
    # Avoid a convergence warning when both kits have the same colour.
    if len(np.unique(features, axis=0)) < 2:
        return result, defaults
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(features)
    centres = km.cluster_centers_
    # A referee/keeper kit is not evidence of a second player kit. Require
    # both clusters to be supported by several tracks and a substantial share.
    support = np.bincount(km.labels_, minlength=2)
    if (
        support.min() < max(3, 0.2 * len(c))
        or np.linalg.norm(centres[0] - centres[1]) < 10
    ):
        return result, defaults
    labels = pd.Series(km.labels_, index=c.track_id)
    dist = np.linalg.norm(features - centres[km.labels_], axis=1)
    # Robust spread per kit; no fixed quota of players becomes referees.
    spread = np.array([np.median(dist[km.labels_ == i]) for i in range(2)])
    threshold = np.maximum(15.0, 4 * spread)
    distances = np.linalg.norm(features[:, None, :] - centres[None, :, :], axis=2)
    outlier = pd.Series((distances > threshold[None, :]).all(axis=1), index=c.track_id)
    # Prefer explicit timestamps; the pipeline supplies t. Otherwise fps may be in attrs.
    if "t" in positions:
        early = positions.loc[positions.t < positions.t.min() + 1]
    elif "fps" in positions.attrs:
        early = positions.loc[
            positions.frame < positions.frame.min() + positions.attrs["fps"]
        ]
    else:
        early = positions.loc[positions.frame.eq(positions.frame.min())]
    early = early.loc[early.track_id.isin(labels.index)]
    team_x = (
        early.assign(cluster=early.track_id.map(labels)).groupby("cluster").x.mean()
    )
    if len(team_x) < 2:
        team_x = (
            positions.loc[positions.track_id.isin(labels.index)]
            .assign(cluster=lambda d: d.track_id.map(labels))
            .groupby("cluster")
            .x.mean()
        )
    home = int(team_x.idxmin())
    side_x = (
        positions.loc[
            positions.track_id.isin(labels.index)
            & ~positions.track_id.map(outlier).fillna(False).astype(bool)
        ]
        .assign(cluster=lambda d: d.track_id.map(labels))
        .groupby("cluster")
        .x.mean()
    )
    assigned = {
        int(t): "home" if label == home else "away" for t, label in labels.items()
    }
    classes = (
        positions.groupby("track_id").cls.agg(lambda v: v.mode().iloc[0])
        if "cls" in positions
        else pd.Series(dtype=str)
    )
    for tid in labels.index:
        cls = classes.get(tid, "person")
        if cls == "referee":
            assigned[tid] = "referee"
            continue
        if cls == "goalkeeper" or outlier[tid]:
            x, y = med.loc[tid, ["x", "y"]]
            away_from_goals = (
                not (spec.near_goal(x, y, -1) or spec.near_goal(x, y, 1))
                if spec.is_half
                else spec.length / 2 - abs(x) > 25
            )
            if cls != "goalkeeper" and away_from_goals:
                assigned[tid] = "referee"
            else:
                # Same side as the team's mean formation, regardless of kit colour.
                cluster = (
                    min(side_x.index, key=lambda k: abs(side_x[k] - x))
                    if len(side_x)
                    else labels[tid]
                )
                assigned[tid] = "home" if cluster == home else "away"
    result["role"] = result.track_id.map(assigned).fillna("unknown")
    return result, {
        "home_colour": _hex(centres[home]),
        "away_colour": _hex(centres[1 - home]),
    }
