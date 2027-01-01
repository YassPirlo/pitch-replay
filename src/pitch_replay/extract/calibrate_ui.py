"""Pygame click tool; all editing state is usable without a display."""

from copy import deepcopy
from pathlib import Path
import os
import cv2
import numpy as np
from ..pitch import PitchSpec, preset
from .video import VideoInfo, VideoReader
from .pitch_model import LANDMARKS
from .calibration import (
    Calibration,
    Keyframe,
    load_calibration,
    save_calibration,
    camera_motion,
)
from .homography import CalibrationError, fit_homography, unproject, project


def canonical_landmarks(table=LANDMARKS):
    unique = {}
    for name, point in table.items():
        unique.setdefault(point, name)
    return list(unique.values())


class ImageViewport:
    """Invertible letterboxed image transform; pan is expressed in screen pixels."""

    def __init__(self, image_size, rect):
        self.image_size = np.array(image_size, dtype=float)
        self.rect = tuple(rect)
        self.centre = self.image_size / 2
        self.zoom = 1.0

    @property
    def scale(self):
        return (
            min(self.rect[2] / self.image_size[0], self.rect[3] / self.image_size[1])
            * self.zoom
        )

    def to_screen(self, point):
        x, y, w, h = self.rect
        return (
            np.array([x + w / 2, y + h / 2])
            + (np.asarray(point) - self.centre) * self.scale
        )

    def to_image(self, point):
        x, y, w, h = self.rect
        if not (x <= point[0] < x + w and y <= point[1] < y + h):
            return None
        p = (np.asarray(point) - [x + w / 2, y + h / 2]) / self.scale + self.centre
        return tuple(p) if ((p >= 0) & (p < self.image_size)).all() else None

    def zoom_at(self, point, factor):
        before = self.to_image(point)
        if before is None:
            return
        self.zoom = float(np.clip(self.zoom * factor, 1, 8))
        after = self.to_image(point)
        if after is not None:
            self.centre += np.array(before) - after

    def pan(self, dx, dy):
        self.centre -= np.array([dx, dy]) / self.scale


class CalibrationSession:
    def __init__(
        self,
        info: VideoInfo,
        every_s: float = 4.0,
        existing: Calibration | None = None,
        pitch: PitchSpec | None = None,
    ):
        if not np.isfinite(every_s) or every_s <= 0:
            raise ValueError("every_s must be positive")
        self.info = info
        self.calibration = (
            deepcopy(existing)
            if existing
            else Calibration(str(info.path.resolve()), info.fps, 105.0, 68.0, [])
        )
        if pitch is not None:
            self.calibration.pitch = pitch.layout
            self.calibration.pitch_length = pitch.length
            self.calibration.pitch_width = pitch.width
        self.table = self.calibration.spec.landmarks()
        step = max(1, round(every_s * info.fps))
        frames = sorted(
            set(range(0, info.n_frames, step))
            | ({info.n_frames - 1} if info.n_frames else set())
        )
        if not existing:
            self.calibration.keyframes = [Keyframe(f, {}) for f in frames]
        self.keyframe_frames = sorted(k.frame for k in self.calibration.keyframes)
        self.calibration.keyframes.sort(key=lambda k: k.frame)
        self.current = 0
        self.active_landmark = next(iter(self.table))
        self._history = []
        self._status_cache = {}

    def select_landmark(self, name: str) -> None:
        if name not in self.table:
            raise ValueError(f"unknown landmark: {name}")
        self.active_landmark = next(
            n
            for n in canonical_landmarks(self.table)
            if self.table[n] == self.table[name]
        )

    def cycle_landmark(self):
        names = canonical_landmarks(self.table)
        self.active_landmark = names[
            (names.index(self.active_landmark) + 1) % len(names)
        ]

    def _remember(self):
        self._history.append(
            (
                self.current,
                deepcopy(self.calibration.keyframes[self.current]),
                self.active_landmark,
            )
        )

    def undo(self):
        if (
            self._history
            and self._history[-1][1].frame == self.keyframe_frames[self.current]
        ):
            _, k, active = self._history.pop()
            self.calibration.keyframes[self.current] = k
            self.active_landmark = active

    def accept_keyframe(self):
        k = self.calibration.keyframes[self.current]
        self._remember()
        k.confirmed = list(k.points)

    def nudge(self, dx, dy):
        k = self.calibration.keyframes[self.current]
        if self.active_landmark in k.points:
            active = self.active_landmark
            self.place(*(np.array(k.points[active]) + [dx, dy]))
            self.active_landmark = active

    def place(self, px: float, py: float) -> None:
        if not self.keyframe_frames or self.active_landmark is None:
            return
        if not np.isfinite([px, py]).all():
            raise ValueError("pixel position must be finite")
        self._remember()
        k = self.calibration.keyframes[self.current]
        points = k.points
        points[self.active_landmark] = (float(px), float(py))
        if k.confirmed is not None and self.active_landmark not in k.confirmed:
            k.confirmed.append(self.active_landmark)
        names = canonical_landmarks(self.table)
        start = names.index(self.active_landmark) + 1
        self.active_landmark = next(
            (n for n in names[start:] + names[:start] if n not in points),
            self.active_landmark,
        )

    def remove(self, name: str) -> None:
        if self.keyframe_frames:
            self._remember()
            k = self.calibration.keyframes[self.current]
            k.points.pop(name, None)
            if k.confirmed is not None and name in k.confirmed:
                k.confirmed.remove(name)
        self.active_landmark = name

    def next_keyframe(self) -> None:
        self.current = min(self.current + 1, max(0, len(self.keyframe_frames) - 1))

    def prev_keyframe(self) -> None:
        self.current = max(0, self.current - 1)

    def add_keyframe(self, frame: int) -> None:
        if not 0 <= frame < self.info.n_frames:
            raise ValueError("keyframe outside video")
        if frame not in self.keyframe_frames:
            self.calibration.keyframes.append(Keyframe(frame, {}))
            self.calibration.keyframes.sort(key=lambda k: k.frame)
            self.keyframe_frames = [k.frame for k in self.calibration.keyframes]
        self.current = self.keyframe_frames.index(frame)

    def remove_keyframe(self, frame: int) -> None:
        if frame not in self.keyframe_frames or len(self.keyframe_frames) <= 1:
            return
        self.calibration.keyframes = [
            k for k in self.calibration.keyframes if k.frame != frame
        ]
        self.keyframe_frames = [k.frame for k in self.calibration.keyframes]
        self.current = min(self.current, len(self.keyframe_frames) - 1)

    def place_on_frame(self, frame: int, px: float, py: float) -> None:
        # A preview click explicitly becomes an edit of the displayed frame.
        self.add_keyframe(frame)
        self.place(px, py)

    def remove_on_frame(self, frame: int, name: str) -> None:
        if self.keyframe_frames and frame == self.keyframe_frames[self.current]:
            self.remove(name)

    def measure(self, frame: int, px: float, py: float) -> tuple[float, float]:
        """Ground position in metres of an image point; never edits the calibration."""
        H = self.status().get(frame, {}).get("H")
        if H is None:
            raise CalibrationError("measuring needs a calibrated keyframe")
        x, y = project(H, [(px, py)])[0]
        if not np.isfinite([x, y]).all():
            raise CalibrationError("this point is not on the ground")
        return float(x), float(y)

    def status(self) -> dict:
        result = {}
        table = self.table
        for k in self.calibration.keyframes:
            stamp = (
                tuple(k.points.items()),
                None if k.confirmed is None else tuple(k.confirmed),
            )
            if stamp not in self._status_cache:
                points = k.confirmed_points()
                state = (
                    "empty"
                    if not k.points
                    else "pre-placed"
                    if not points
                    else "rejected"
                )
                try:
                    if len(points) < 4:
                        raise CalibrationError(
                            "at least four confirmed landmarks required"
                        )
                    fit = fit_homography(
                        list(points.values()), [table[n] for n in points]
                    )
                    if not np.isnan(fit.residual_m) and fit.residual_m > 3:
                        raise CalibrationError(
                            f"leave-one-out error {fit.residual_m:.2f} m exceeds 3 m"
                        )
                    value = {
                        "n_points": len(points),
                        "residual_m": fit.residual_m,
                        "error": None,
                        "state": "fitted",
                        "H": fit.H,
                    }
                except (CalibrationError, KeyError) as exc:
                    value = {
                        "n_points": len(points),
                        "residual_m": None,
                        "error": str(exc),
                        "state": state,
                        "H": None,
                    }
                self._status_cache[stamp] = value
            result[k.frame] = self._status_cache[stamp]
        return result

    def to_calibration(self) -> Calibration:
        return deepcopy(self.calibration)


def template_lines(length=105.0, width=68.0):
    return PitchSpec(length=length, width=width).markings()


def resolve_pitch(
    existing: Calibration | None,
    name: str | None = None,
    full_length: float | None = None,
    full_width: float | None = None,
    near_limit: float | None = None,
    goal_centre: float | None = None,
    goal_width: float | None = None,
) -> PitchSpec:
    """Apply explicit settings over a saved calibration, or over a preset."""
    old = preset(name or "11v11") if existing is None else existing.spec
    if name is not None and name != old.name:
        raise ValueError(
            f"calibration already uses pitch {old.name}; choose another output for {name}"
        )

    def pick(new, current):
        return current if new is None else new

    return preset(
        old.name,
        pick(full_length, old.full_length),
        pick(full_width, old.full_width),
        pick(near_limit, old.near_limit_y),
        pick(goal_centre, old.goal_centre_y),
        pick(goal_width, old.goal_width),
    )


def preplace(session, reader, previous):
    """Propagate clicks only into an empty next keyframe, with failed flow left empty."""
    old, new = (
        session.calibration.keyframes[previous],
        session.calibration.keyframes[session.current],
    )
    if new.points or len(old.points) < 4 or new.frame <= old.frame:
        return
    points = np.array(list(old.points.values()), dtype=float)
    image = reader.read(old.frame)
    for frame in range(old.frame + 1, new.frame + 1):
        current = reader.read(frame)
        A = camera_motion(image, current)
        if A is None:
            return
        points = project(A, points)
        image = current
    new.points = dict(zip(old.points, map(tuple, points)))
    new.confirmed = []


def run_calibrate(
    video: Path,
    out: Path,
    every_s: float = 4.0,
    max_frames: int | None = None,
    pitch: PitchSpec | None = None,
) -> None:
    with VideoReader(video) as reader:
        _run_calibrate(reader, out, every_s, max_frames, pitch)


def _run_calibrate(reader, out, every_s=4.0, max_frames=None, pitch=None):
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    existing = load_calibration(out) if Path(out).exists() else None
    # CLI windows use absolute source-frame coordinates in calibration files.
    info = reader.info
    if existing:
        pitch = pitch or existing.spec
        existing.keyframes = [
            Keyframe(k.frame - reader.first, k.points, k.confirmed)
            for k in existing.keyframes
            if reader.first <= k.frame < reader.first + info.n_frames
        ]
        if not existing.keyframes:
            existing = None
    session = CalibrationSession(info, every_s, existing, pitch)
    if not session.keyframe_frames:
        raise ValueError("nothing to calibrate")
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((1360, 820), pygame.RESIZABLE)
        pygame.display.set_caption("pitch-replay calibration — far/top is negative y")
        font = pygame.font.Font(None, 20)
        clock = pygame.time.Clock()
        spec, table = session.calibration.spec, session.table
        names = canonical_landmarks(table)
        drawn, running = 0, True
        # Measure mode: marks are (frame, image point, label) and stay unsaved.
        measuring, marks, measured = False, [], "click the base of an object"
        chosen = session.keyframe_frames[0]
        decoded_frame = None
        decoded = None
        view = ImageViewport((info.width, info.height), (12, 70, 978, 550))
        while running and (max_frames is None or drawn < max_frames):
            sw, sh = screen.get_size()
            view.rect = (12, 70, max(160, sw - 370), max(120, sh - 270))
            dc = (sw - 178, 290)
            ds = min(315 / spec.length if spec.is_half else 3.0, (sh - 270) / 80)
            diagram = {
                n: (round(dc[0] + table[n][0] * ds), round(dc[1] + table[n][1] * ds))
                for n in names
            }
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (max(800, event.w), max(600, event.h)), pygame.RESIZABLE
                    )
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key in (pygame.K_s, pygame.K_ESCAPE):
                        _save_session(session, reader, out)
                        if key == pygame.K_ESCAPE:
                            running = False
                    elif key == pygame.K_TAB:
                        session.cycle_landmark()
                    elif key == pygame.K_BACKSPACE:
                        if chosen == session.keyframe_frames[session.current]:
                            session.undo()
                    elif key == pygame.K_RETURN:
                        if chosen == session.keyframe_frames[session.current]:
                            session.accept_keyframe()
                    elif (
                        key
                        in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN)
                        and getattr(event, "mod", 0) & pygame.KMOD_SHIFT
                    ):
                        if chosen == session.keyframe_frames[session.current]:
                            session.nudge(
                                -1
                                if key == pygame.K_LEFT
                                else 1
                                if key == pygame.K_RIGHT
                                else 0,
                                -1
                                if key == pygame.K_UP
                                else 1
                                if key == pygame.K_DOWN
                                else 0,
                            )
                    elif key == pygame.K_DELETE:
                        session.remove_keyframe(chosen)
                        chosen = session.keyframe_frames[session.current]
                    elif key == pygame.K_LEFT:
                        session.prev_keyframe()
                        chosen = session.keyframe_frames[session.current]
                    elif key == pygame.K_RIGHT:
                        before = session.current
                        session.next_keyframe()
                        preplace(session, reader, before)
                        chosen = session.keyframe_frames[session.current]
                    elif key == pygame.K_LEFTBRACKET:
                        chosen = max(0, chosen - 1)
                    elif key == pygame.K_RIGHTBRACKET:
                        chosen = min(info.n_frames - 1, chosen + 1)
                    elif key == pygame.K_m:
                        measuring, marks = not measuring, []
                        measured = "click the base of an object"
                    elif key == pygame.K_a:
                        session.add_keyframe(chosen)
                elif event.type == pygame.MOUSEWHEEL:
                    view.zoom_at(pygame.mouse.get_pos(), 1.25**event.y)
                elif (
                    event.type == pygame.MOUSEMOTION
                    and getattr(event, "buttons", (0, 0, 0))[1]
                ):
                    view.pan(*event.rel)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button in (4, 5):
                        view.zoom_at(event.pos, 1.25 if event.button == 4 else 0.8)
                    elif event.button == 1:
                        point = view.to_image(event.pos)
                        if point is not None and measuring:
                            try:
                                mx, my = session.measure(chosen, *point)
                                measured = f"x = {mx:+.2f} m, y = {my:+.2f} m"
                                marks.append((chosen, point, f"{mx:+.2f}, {my:+.2f}"))
                                print(
                                    f"Frame {reader.first + chosen}: {measured}",
                                    flush=True,
                                )
                            except CalibrationError as exc:
                                measured = str(exc)
                        elif point is not None:
                            session.place_on_frame(chosen, *point)
                        elif event.pos[0] > sw - 350:
                            name = min(
                                diagram,
                                key=lambda n: np.linalg.norm(
                                    np.array(diagram[n]) - event.pos
                                ),
                            )
                            if np.linalg.norm(np.array(diagram[name]) - event.pos) < 20:
                                session.select_landmark(name)
            k = session.calibration.keyframes[session.current]
            if decoded_frame != chosen:
                decoded = reader.read(chosen).copy()
                decoded_frame = chosen
            statuses = session.status()
            status = statuses[k.frame]
            screen.fill((15, 25, 31))
            image = decoded.copy()
            if chosen == k.frame and status["H"] is not None:
                # White markings in yellow; the match limit, never a landmark, in blue.
                for line, colour in [
                    *((m, (0, 255, 255)) for m in spec.markings()),
                    *((m, (255, 170, 60)) for m in spec.play_lines()),
                ]:
                    pts = unproject(status["H"], line)
                    if np.isfinite(pts).all():
                        cv2.polylines(
                            image,
                            [np.clip(pts, -100000, 100000).astype("int32")],
                            False,
                            colour,
                            2,
                            cv2.LINE_AA,
                        )
            # Warp only the pane, so high zoom does not allocate a huge surface.
            x, y, w, h = view.rect
            origin = view.to_screen((0, 0)) - [x, y]
            affine = np.array([[view.scale, 0, origin[0]], [0, view.scale, origin[1]]])
            pane = cv2.warpAffine(image, affine, (int(w), int(h)))
            rgb = cv2.cvtColor(pane, cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(rgb, (int(w), int(h)), "RGB"), (x, y))
            if chosen == k.frame:
                screen.set_clip(pygame.Rect(*view.rect))
                for n, point in k.points.items():
                    pos = tuple(map(round, view.to_screen(point)))
                    confirmed = k.confirmed is None or n in k.confirmed
                    colour = (255, 220, 65) if confirmed else (100, 190, 245)
                    pygame.draw.circle(screen, colour, pos, 5, 0 if confirmed else 2)
                    short = (
                        n.replace("penalty_area", "PA")
                        .replace("centre_circle", "CC")
                        .replace("goal_area", "GA")
                    )
                    screen.blit(
                        font.render(short, True, colour), (pos[0] + 7, pos[1] - 10)
                    )
                screen.set_clip(None)
            if marks:
                screen.set_clip(pygame.Rect(*view.rect))
                for frame, point, text in marks:
                    if frame == chosen:
                        u, v = map(round, view.to_screen(point))
                        for a, b in (((-7, 0), (7, 0)), ((0, -7), (0, 7))):
                            pygame.draw.line(
                                screen,
                                (255, 120, 220),
                                (u + a[0], v + a[1]),
                                (u + b[0], v + b[1]),
                                2,
                            )
                        screen.blit(
                            font.render(text, True, (255, 120, 220)), (u + 9, v - 16)
                        )
                screen.set_clip(None)
            for line in spec.markings():
                pygame.draw.lines(
                    screen,
                    (170, 200, 185),
                    False,
                    [(dc[0] + xx * ds, dc[1] + yy * ds) for xx, yy in line],
                    2,
                )
            for n, xy in diagram.items():
                pygame.draw.circle(
                    screen,
                    (255, 210, 65) if n == session.active_landmark else (220, 230, 225),
                    xy,
                    7 if n == session.active_landmark else 4,
                )
            # Cursor loupe gives pixel-level feedback independently of pan/zoom.
            cursor = view.to_image(pygame.mouse.get_pos())
            if cursor is not None:
                xx, yy = map(round, cursor)
                crop = cv2.getRectSubPix(decoded, (50, 50), (float(xx), float(yy)))
                loupe = cv2.cvtColor(cv2.resize(crop, (150, 150)), cv2.COLOR_BGR2RGB)
                lp = (sw - 325, sh - 205)
                screen.blit(pygame.image.frombuffer(loupe, (150, 150), "RGB"), lp)
                pygame.draw.line(
                    screen,
                    (255, 210, 65),
                    (lp[0] + 75, lp[1]),
                    (lp[0] + 75, lp[1] + 150),
                )
                pygame.draw.line(
                    screen,
                    (255, 210, 65),
                    (lp[0], lp[1] + 75),
                    (lp[0] + 150, lp[1] + 75),
                )
            state = status["state"]
            detail = status["error"] or (
                "error unknown (four points)"
                if np.isnan(status["residual_m"])
                else f"error {status['residual_m']:.2f} m"
            )
            labels = [
                (
                    f"Frame {reader.first + chosen} | keyframe {session.current + 1} of {len(session.keyframe_frames)} | {state}: {detail}",
                    (12, 15),
                ),
                (
                    f"MEASURE (M to leave): {measured}"
                    if measuring
                    else f"Active: {session.active_landmark} | FAR/TOP = negative y",
                    (12, 40),
                ),
                (
                    "Tab landmark | click place/confirm | Shift+arrows nudge | Enter confirm keyframe | Backspace undo",
                    (12, sh - 100),
                ),
                (
                    "Left/Right keyframe | [ / ] preview | A add | Delete skip keyframe | S save | Esc save & quit",
                    (12, sh - 75),
                ),
                (
                    "Wheel zoom at cursor | middle-drag pan | M measure in metres | yellow filled = confirmed | blue hollow = pre-placed",
                    (12, sh - 50),
                ),
            ]
            # Strip includes every anchor and its validation state.
            cell = max(1, (sw - 30) / len(session.keyframe_frames))
            palette = {
                "empty": (80, 90, 100),
                "pre-placed": (75, 150, 210),
                "fitted": (70, 190, 120),
                "rejected": (220, 85, 75),
            }
            for i, anchor in enumerate(session.calibration.keyframes):
                st = statuses[anchor.frame]
                pygame.draw.rect(
                    screen,
                    palette[st["state"]],
                    pygame.Rect(12 + i * cell, sh - 155, max(1, cell - 3), 30),
                    0 if i != session.current else 3,
                )
                if cell > 55:
                    screen.blit(
                        font.render(
                            f"{reader.first + anchor.frame} {st['state']}",
                            True,
                            (240, 240, 240),
                        ),
                        (15 + i * cell, sh - 150),
                    )
            for text, xy in labels:
                screen.blit(font.render(text, True, (230, 238, 240)), xy)
            pygame.display.flip()
            drawn += 1
            clock.tick(30)
        _save_session(session, reader, out)
    finally:
        pygame.display.quit()
        pygame.font.quit()


def _save_session(session, reader, out):
    c = session.to_calibration()
    for k in c.keyframes:
        k.frame += reader.first
    if Path(out).exists():
        old = load_calibration(out)
        c.keyframes.extend(
            k
            for k in old.keyframes
            if not reader.first <= k.frame < reader.first + reader.info.n_frames
        )
        c.keyframes.sort(key=lambda k: k.frame)
    save_calibration(c, Path(out))
