"""gfx.py - vector canvas (pycairo) in *world units*, plus colour / easing / noise helpers.

World units: 1 unit = 1 pixel of a 1280x720 frame at camera zoom 1.  y grows downwards.
Everything that draws (rig, sets, props) draws through `Canvas`, never straight through
cairo colours, so that the same code can be rendered as

  * a normal colour picture,
  * a flat silhouette (`Canvas.sil`) - used for wall shadows, shadow puppets, ghost shapes.

Colours are (r, g, b) or (r, g, b, a) with r/g/b 0-255 and a 0-1, or '#rrggbb'.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import cairo
import numpy as np

W, H, FPS = 1280, 720, 24
OUTLINE = (52, 32, 28)        # warm dark brown, the house outline colour
LW = 2.4                      # default outline width (world units)

# ------------------------------------------------------------------ colour helpers

def rgb(c):
    """Any colour spec -> (r, g, b, a) floats 0-1."""
    if isinstance(c, str):
        c = c.lstrip('#')
        return (int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255, 1.0)
    if len(c) == 4:
        return (c[0] / 255, c[1] / 255, c[2] / 255, float(c[3]))
    return (c[0] / 255, c[1] / 255, c[2] / 255, 1.0)


def mix(a, b, u):
    """Blend two (r, g, b) colours; u=0 -> a, u=1 -> b."""
    return tuple(a[i] + (b[i] - a[i]) * u for i in range(3))


def shade(c, k):
    """Darken (k<1) or lighten (k>1) an (r, g, b) colour."""
    if k <= 1:
        return tuple(max(0.0, v * k) for v in c[:3])
    return tuple(v + (255 - v) * min(1.0, k - 1) for v in c[:3])


def with_alpha(c, a):
    return (c[0], c[1], c[2], a)

# ------------------------------------------------------------------ easing / maths

def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def lerp(a, b, u):
    return a + (b - a) * u


def ease(u):
    """Smoothstep 0..1 (slow in, slow out)."""
    u = clamp(u)
    return u * u * (3 - 2 * u)


def ease_in(u):
    u = clamp(u)
    return u * u


def ease_out(u):
    u = clamp(u)
    return 1 - (1 - u) * (1 - u)


def ease_back(u, k=1.4):
    """Ease out with a small overshoot (overlapping action / settle)."""
    u = clamp(u) - 1
    return 1 + u * u * ((k + 1) * u + k)


def ease_elastic(u, freq=2.2, damp=5.0):
    """Goes 0 -> 1 with a decaying wobble."""
    u = clamp(u)
    return 1 - math.exp(-damp * u) * math.cos(freq * 2 * math.pi * u) * (1 - u)


EASES = {'linear': clamp, 'ease': ease, 'in': ease_in, 'out': ease_out, 'back': ease_back,
         'elastic': ease_elastic}


def pulse(t, t0, t1, fade_in=0.2, fade_out=0.2):
    """Smooth 0..1 window that is 1 between t0+fade_in and t1-fade_out."""
    if t <= t0 or t >= t1:
        return 0.0
    return min(ease((t - t0) / max(1e-6, fade_in)), ease((t1 - t) / max(1e-6, fade_out)))


def hash01(i, seed=0):
    """Deterministic pseudo-random float 0..1 from integers."""
    n = (int(i) * 374761393 + int(seed) * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0x1000000)


def vnoise(x, seed=0):
    """Smooth 1-D value noise in -1..1 (for flicker, tremble, sway)."""
    i = math.floor(x)
    f = x - i
    u = f * f * (3 - 2 * f)
    return (hash01(i, seed) * (1 - u) + hash01(i + 1, seed) * u) * 2 - 1


def flicker(t, seed=0, amount=1.0):
    """Lantern flame flicker multiplier around 1.0."""
    return 1 + amount * (0.045 * math.sin(t * 13.1 + seed) + 0.03 * math.sin(t * 29.7 + 1 + seed * 2)
                         + 0.03 * vnoise(t * 9.0, seed + 11))


def rot(x, y, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return (x * c - y * s, x * s + y * c)


def catmull(pts, closed=False, n=8):
    """Catmull-Rom spline through pts -> denser polyline (list of (x, y))."""
    P = list(pts)
    if len(P) < 3:
        return P
    out = []
    m = len(P)
    rng = range(m) if closed else range(m - 1)
    for i in rng:
        p0 = P[(i - 1) % m] if closed or i > 0 else P[0]
        p1 = P[i]
        p2 = P[(i + 1) % m]
        p3 = P[(i + 2) % m] if closed or i + 2 < m else P[-1]
        for k in range(n):
            u = k / n
            u2, u3 = u * u, u * u * u
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * u + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * u2
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * u3) for j in (0, 1)))
    if not closed:
        out.append(tuple(P[-1]))
    return out

# ------------------------------------------------------------------ canvas

_CAPS = {'round': cairo.LINE_CAP_ROUND, 'butt': cairo.LINE_CAP_BUTT, 'square': cairo.LINE_CAP_SQUARE}


class Canvas:
    """Thin drawing API over a cairo context whose user space is world units.

    Shape methods share the keywords
        fill   = colour or None
        stroke = colour, True (house outline colour) or None
        lw     = outline width in world units (default gfx.LW)
    """

    def __init__(self, surface, scale=1.0, sil=None):
        self.surface = surface
        self.ctx = cairo.Context(surface)
        self.ctx.scale(scale, scale)
        self.ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        self.ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        self.scale = scale
        self.sil = sil            # silhouette colour: when set, every shape is drawn in it
        self.outline = OUTLINE
        self.t = 0.0              # scene time, handy for animated sets/props

    # -- construction -------------------------------------------------------
    @classmethod
    def new(cls, w=W, h=H, scale=1.0, alpha=True, sil=None):
        """A fresh surface of w x h *world units* rendered at `scale` pixels per unit."""
        fmt = cairo.FORMAT_ARGB32 if alpha else cairo.FORMAT_RGB24
        surf = cairo.ImageSurface(fmt, int(round(w * scale)), int(round(h * scale)))
        return cls(surf, scale, sil)

    def array(self):
        """The pixels as a numpy uint8 array (h, w, 4) in B, G, R, A order (premultiplied)."""
        s = self.surface
        s.flush()
        return np.ndarray((s.get_height(), s.get_width(), 4), np.uint8, s.get_data(), strides=(s.get_stride(), 4, 1))

    def to_pil(self):
        from PIL import Image
        a = self.array()
        if self.surface.get_format() == cairo.FORMAT_RGB24:
            return Image.fromarray(np.ascontiguousarray(a[..., 2::-1]))
        f = a.astype(np.float32)
        al = np.maximum(f[..., 3:4], 1)
        rgb_ = np.clip(f[..., 2::-1] * 255 / al, 0, 255)
        return Image.fromarray(np.concatenate([rgb_, f[..., 3:4]], axis=2).astype(np.uint8), 'RGBA')

    def clear(self, col=None):
        c = self.ctx
        c.save()
        c.set_operator(cairo.OPERATOR_SOURCE)
        if col is None:
            c.set_source_rgba(0, 0, 0, 0)
        else:
            c.set_source_rgba(*rgb(col))
        c.paint()
        c.restore()

    # -- colour / state ---------------------------------------------------------
    def _src(self, col):
        """Set the source colour; returns False when the shape must be skipped."""
        if col is True:
            col = self.outline
        r, g, b, a = rgb(col)
        if self.sil is not None:
            if a < 0.5:
                return False
            r, g, b, a = rgb(self.sil)
        self.ctx.set_source_rgba(r, g, b, a)
        return True

    def _paint(self, fill, stroke, lw):
        c = self.ctx
        if fill is not None and self._src(fill):
            if stroke is not None:
                c.fill_preserve()
            else:
                c.fill()
        if stroke is not None:
            if self._src(stroke):
                c.set_line_width(LW if lw is None else lw)
                c.stroke()
            else:
                c.new_path()
        elif fill is None:
            c.new_path()
        c.new_path()

    @contextmanager
    def at(self, x=0.0, y=0.0, rot=0.0, sx=1.0, sy=None):
        """Local transform: translate, rotate (degrees, clockwise on screen), scale."""
        c = self.ctx
        c.save()
        c.translate(x, y)
        if rot:
            c.rotate(math.radians(rot))
        if sx != 1.0 or sy is not None:
            c.scale(sx, sx if sy is None else sy)
        try:
            yield self
        finally:
            c.restore()

    @contextmanager
    def clip(self, pts=None, rect=None, ellipse=None, smooth=False):
        """Clip to a polygon (pts), rect (x, y, w, h) or ellipse (x, y, rx, ry)."""
        c = self.ctx
        c.save()
        if pts is not None:
            self._poly_path(pts, True, smooth)
        elif rect is not None:
            c.rectangle(*rect)
        else:
            x, y, rx, ry = ellipse
            c.save(); c.translate(x, y); c.scale(rx, ry); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
        c.clip()
        try:
            yield self
        finally:
            c.restore()

    @contextmanager
    def group(self, alpha=1.0):
        """Draw a group of shapes and composite it with one overall alpha."""
        c = self.ctx
        c.push_group()
        try:
            yield self
        finally:
            c.pop_group_to_source()
            c.paint_with_alpha(clamp(alpha))

    # -- path helpers -------------------------------------------------------------
    def _poly_path(self, pts, closed, smooth):
        c = self.ctx
        c.new_path()
        n = len(pts)
        if n < 2:
            return
        if not smooth or n < 3:
            c.move_to(*pts[0])
            for p in pts[1:]:
                c.line_to(*p)
        else:
            c.move_to(*pts[0])
            segs = n if closed else n - 1
            for i in range(segs):
                p0 = pts[(i - 1) % n] if (closed or i > 0) else pts[0]
                p1 = pts[i]
                p2 = pts[(i + 1) % n]
                p3 = pts[(i + 2) % n] if (closed or i + 2 < n) else pts[-1]
                c.curve_to(p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6,
                           p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6, p2[0], p2[1])
        if closed:
            c.close_path()

    # -- shapes -------------------------------------------------------------------
    def poly(self, pts, fill=None, stroke=None, lw=None, closed=True, smooth=False):
        """Polygon (or smooth blob with smooth=True) through pts."""
        self._poly_path(pts, closed, smooth)
        self._paint(fill, stroke, lw)

    def blob(self, pts, fill=None, stroke=None, lw=None):
        """Closed smooth shape through pts (Catmull-Rom)."""
        self.poly(pts, fill, stroke, lw, True, True)

    def line(self, pts, col=True, lw=None, cap='round', smooth=False, dash=None):
        """Open polyline; smooth=True runs a spline through the points."""
        if not self._src(col):
            return
        c = self.ctx
        self._poly_path(pts, False, smooth)
        c.set_line_width(LW if lw is None else lw)
        c.set_line_cap(_CAPS[cap])
        if dash:
            c.set_dash(dash)
        c.stroke()
        if dash:
            c.set_dash([])
        c.set_line_cap(cairo.LINE_CAP_ROUND)

    def limb(self, pts, width, fill, stroke=True, lw=None, cap='round'):
        """A fat rounded stroke with an outline: arms, legs, ropes, handles, stems."""
        o = LW if lw is None else lw
        if stroke is not None:
            self.line(pts, stroke, width + 2 * o, cap)
        self.line(pts, fill, width, cap)

    def capsule(self, p0, p1, r0, r1=None, fill=None, stroke=None, lw=None):
        """Tapered capsule from p0 (radius r0) to p1 (radius r1)."""
        r1 = r0 if r1 is None else r1
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        c = self.ctx
        c.new_path()
        if d < 1e-6:
            c.arc(p0[0], p0[1], max(r0, r1), 0, 2 * math.pi)
        else:
            a = math.atan2(dy, dx)
            b = math.asin(clamp((r0 - r1) / d, -1, 1))
            c.arc(p0[0], p0[1], r0, a + math.pi / 2 - b, a - math.pi / 2 + b)
            c.arc(p1[0], p1[1], r1, a - math.pi / 2 + b, a + math.pi / 2 - b)
            c.close_path()
        self._paint(fill, stroke, lw)

    def ellipse(self, x, y, rx, ry=None, fill=None, stroke=None, lw=None, rot=0.0):
        ry = rx if ry is None else ry
        if rx <= 0 or ry <= 0:
            return
        c = self.ctx
        c.new_path()
        c.save()
        c.translate(x, y)
        if rot:
            c.rotate(math.radians(rot))
        c.scale(rx, ry)
        c.arc(0, 0, 1, 0, 2 * math.pi)
        c.restore()
        self._paint(fill, stroke, lw)

    circle = ellipse

    def pie(self, x, y, rx, ry, a0, a1, fill=None, stroke=None, lw=None, chord=False):
        """Pie slice (or chord) of an ellipse; angles in degrees, 0 = +x, clockwise on screen."""
        if rx <= 0 or ry <= 0:
            return
        c = self.ctx
        c.new_path()
        c.save()
        c.translate(x, y)
        c.scale(rx, ry)
        if not chord:
            c.move_to(0, 0)
        c.arc(0, 0, 1, math.radians(a0), math.radians(a1))
        c.close_path()
        c.restore()
        self._paint(fill, stroke, lw)

    def arc(self, x, y, rx, ry, a0, a1, col=True, lw=None, cap='round'):
        """Open elliptical arc stroke; angles in degrees, 0 = +x, clockwise on screen."""
        if rx <= 0 or ry <= 0 or not self._src(col):
            return
        c = self.ctx
        c.new_path()
        c.save()
        c.translate(x, y)
        c.scale(rx, ry)
        c.arc(0, 0, 1, math.radians(a0), math.radians(a1))
        c.restore()
        c.set_line_width(LW if lw is None else lw)
        c.set_line_cap(_CAPS[cap])
        c.stroke()
        c.set_line_cap(cairo.LINE_CAP_ROUND)

    def rect(self, x, y, w, h, fill=None, stroke=None, lw=None, r=0.0):
        """Rectangle with top-left (x, y); r = corner radius."""
        c = self.ctx
        c.new_path()
        if r <= 0:
            c.rectangle(x, y, w, h)
        else:
            r = min(r, abs(w) / 2, abs(h) / 2)
            c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
            c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
            c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
            c.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
            c.close_path()
        self._paint(fill, stroke, lw)

    def rect_grad(self, x, y, w, h, c_top, c_bot, horizontal=False):
        """Rectangle filled with a linear gradient (top->bottom, or left->right)."""
        if self.sil is not None:
            return self.rect(x, y, w, h, fill=c_top)
        g = cairo.LinearGradient(x, y, x + w if horizontal else x, y if horizontal else y + h)
        g.add_color_stop_rgba(0, *rgb(c_top))
        g.add_color_stop_rgba(1, *rgb(c_bot))
        c = self.ctx
        c.new_path()
        c.rectangle(x, y, w, h)
        c.set_source(g)
        c.fill()

    def glow(self, x, y, r, col, a=1.0, ry=None):
        """Soft radial blob fading to transparent (emissive layers, haze). Skipped in silhouettes."""
        if self.sil is not None or r <= 0 or a <= 0:
            return
        cr, cg, cb, ca = rgb(col)
        c = self.ctx
        c.save()
        c.translate(x, y)
        if ry is not None:
            c.scale(1, ry / r)
        g = cairo.RadialGradient(0, 0, 0, 0, 0, r)
        g.add_color_stop_rgba(0, cr, cg, cb, ca * a)
        g.add_color_stop_rgba(0.5, cr, cg, cb, ca * a * 0.35)
        g.add_color_stop_rgba(1, cr, cg, cb, 0)
        c.set_source(g)
        c.arc(0, 0, r, 0, 2 * math.pi)
        c.fill()
        c.restore()

    def image(self, surf, x, y, w=None, h=None, alpha=1.0, fast=False):
        """Paint a cairo ImageSurface with its top-left at (x, y), scaled to w x h world units."""
        if self.sil is not None:
            return
        c = self.ctx
        sw, sh = surf.get_width(), surf.get_height()
        w = sw if w is None else w
        h = sh if h is None else h
        c.save()
        c.translate(x, y)
        c.scale(w / sw, h / sh)
        c.set_source_surface(surf, 0, 0)
        c.get_source().set_filter(cairo.FILTER_BILINEAR if not fast else cairo.FILTER_FAST)
        if alpha >= 1:
            c.paint()
        else:
            c.paint_with_alpha(clamp(alpha))
        c.restore()

    # -- rounded convex hulls (torsos, skirts, laps, quilts) ---------------------------
    def _hull_path(self, pts, r):
        P = convex_hull(pts)
        c = self.ctx
        c.new_path()
        n = len(P)
        if n == 1:
            c.arc(P[0][0], P[0][1], r, 0, 2 * math.pi)
            return
        for i in range(n):
            p0, p1, p2 = P[i - 1], P[i], P[(i + 1) % n]
            a0 = math.atan2(-(p1[0] - p0[0]), p1[1] - p0[1])
            a1 = math.atan2(-(p2[0] - p1[0]), p2[1] - p1[1])
            c.arc(p1[0], p1[1], r, a0, a1)
        c.close_path()

    def hull(self, pts, r, fill=None, stroke=None, lw=None):
        """Convex hull of pts grown by radius r (rounded corners): pill torsos, skirts, laps."""
        self._hull_path(pts, r)
        self._paint(fill, stroke, lw)

    @contextmanager
    def clip_hull(self, pts, r):
        """Clip to the rounded hull of pts."""
        c = self.ctx
        c.save()
        self._hull_path(pts, r)
        c.clip()
        try:
            yield self
        finally:
            c.restore()


def convex_hull(pts):
    """Convex hull, returned clockwise on screen (y down), without duplicate points."""
    P = sorted(set((round(float(x), 3), round(float(y), 3)) for x, y in pts))
    if len(P) <= 2:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    H_ = lo[:-1] + up[:-1]
    area = sum(H_[i][0] * H_[(i + 1) % len(H_)][1] - H_[(i + 1) % len(H_)][0] * H_[i][1] for i in range(len(H_)))
    return H_ if area > 0 else H_[::-1]
