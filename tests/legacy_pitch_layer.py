"""Frozen copy of the original 11v11 drawing: a pixel reference, not production code."""

import math

import skia

from pitch_replay.renderer import _colour, _paint


def legacy_pitch_layer(width_px, height_px, cx, cy, scale, length, width):
    surface = skia.Surface(width_px, height_px)
    canvas = surface.getCanvas()
    canvas.clear(_colour("#0C151C"))
    canvas.save()
    canvas.translate(cx, cy)
    canvas.scale(scale, scale)
    rect = skia.Rect.MakeLTRB(-length / 2, -width / 2, length / 2, width / 2)
    canvas.drawRect(rect, _paint(_colour("#183D35")))
    for i in range(10):
        if i % 2 == 0:
            canvas.drawRect(
                skia.Rect.MakeXYWH(
                    -length / 2 + i * length / 10, -width / 2, length / 10, width
                ),
                _paint(_colour("#1C443B")),
            )
    line = _paint(_colour("#A2BFB2", 0.85), max(0.13, 1.2 / scale))
    canvas.drawRect(rect, line)
    canvas.drawLine(0, -width / 2, 0, width / 2, line)
    canvas.drawCircle(0, 0, 9.15, line)
    canvas.drawCircle(0, 0, 0.22, _paint(_colour("#D2E1D8")))
    for sign in (-1, 1):
        goal_x = sign * length / 2
        for depth, box_width in [(16.5, 40.32), (5.5, 18.32)]:
            x0, x1 = sorted((goal_x, goal_x - sign * depth))
            canvas.drawRect(
                skia.Rect.MakeLTRB(x0, -box_width / 2, x1, box_width / 2), line
            )
        spot_x = goal_x - sign * 11
        canvas.drawCircle(spot_x, 0, 0.22, _paint(_colour("#D2E1D8")))
        arc = skia.Rect.MakeLTRB(spot_x - 9.15, -9.15, spot_x + 9.15, 9.15)
        angle = math.degrees(math.acos(5.5 / 9.15))
        canvas.drawArc(arc, -angle if sign < 0 else 180 - angle, 2 * angle, False, line)
        x0, x1 = sorted((goal_x, goal_x + sign * 2))
        canvas.drawRect(skia.Rect.MakeLTRB(x0, -3.66, x1, 3.66), line)
        for sy in (-1, 1):
            corner_y = sy * width / 2
            oval = skia.Rect.MakeLTRB(
                goal_x - 1, corner_y - 1, goal_x + 1, corner_y + 1
            )
            start = (
                0
                if sign < 0 and sy < 0
                else 90
                if sign > 0 and sy < 0
                else 180
                if sign > 0
                else 270
            )
            canvas.drawArc(oval, start, 90, False, line)
    canvas.restore()
    return surface.makeImageSnapshot()
