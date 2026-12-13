"""shadowplay.py - a long, readable cast shadow of a GROUP of actors / props laid on the ground.

The renderer's automatic moon / sun shadows darken the ambient light under each caster separately and
are soft and faint by design.  When the shadow IS the story beat (a third rider that only exists on the
road, a hand reaching out of a shadow), use a ShadowPlay instead: it stamps the silhouettes of the given
objects into one mask, lays it flat on the ground from a shared base line and paints it as a dark shape
under everything that stands on that ground.

    from house.shadowplay import ShadowPlay
    sp = ShadowPlay(s, [bike.p, abba, moyna, ghost], base=lambda t: (bike.x(t), 640),
                    dx=0.55, dz=0.83, length=2.2, alpha=0.82)
    sp.alpha.key(4.0, 0.95, 1.0)                    # Tracks: alpha, length, dx, dz
    sp.casters_off()                                 # stop the renderer's own soft shadows for these objects

Shadow geometry (same convention as Scene.sky_light): (dx, dz) = direction the shadow points on the ground
(x = screen right, z = toward the camera), length = shadow length / caster height.  `side` (0..1) keeps
some of the body's width when the light comes from the side.  `fade` = how much the far (head) end fades.
Objects may be actors (shadow_only ones too: they are never drawn but appear here), props or anything with
draw(cv, t).  `more` = extra silhouette painters fn(cv, t) in world space (e.g. an impossibly long arm).
An entry (obj, alpha) gives one caster its own opacity (a Track, t -> a or a number): the third rider's shadow fades
in while the others stay.  A Prop with `shadow_only = True` (like an actor's) is not drawn, only its shadow.

Readable layouts: light from BEHIND the action (dx ~ 0.2, dz ~ 0.97, length 2-2.4) throws an upside-down
figure toward the camera on the road below the casters - the clearest read in a side view.  For a top-down
insert plate (road_top) pass fore=1.0, dx=0, dz=-1: the profile silhouette is stretched across the road.
"""
from __future__ import annotations

import math

import cairo

from .actor import Track
from .gfx import Canvas, clamp
from .scene import FORE


class ShadowPlay:
    def __init__(self, s, objs, base, dx=0.55, dz=0.83, length=2.0, alpha=0.8, col=(4, 6, 14),
                 fade=0.35, side=0.85, z=None, more=(), res=0.6, fore=FORE):
        self.alphas = {}
        self.objs = []
        for o in objs:                                   # (obj, alpha Track | t -> a | number): one caster fades in alone
            if isinstance(o, tuple):
                o, a = o
                self.alphas[id(o)] = a
            self.objs.append(o)
        self.fore = fore
        self.base = base if callable(base) else (lambda t, b=tuple(base): b)
        self.alpha = Track(float(alpha))
        self.length = Track(float(length))
        self.dx = Track(float(dx))
        self.dz = Track(float(dz))
        self.col = col
        self.fade = fade
        self.side = side
        self.more = list(more)
        self.res = res
        self._z = z
        scn = getattr(s, 'scene', s)
        scn.extras.append(self)

    @property
    def z(self):
        return self._z

    def position(self, t):
        bx, by = self.base(t)
        return (bx, by - 60.0)               # under anything standing on the base line

    def casters_off(self):
        for o in self.objs:
            o.casts_shadow = False
        return self

    # -------------------------------------------------------------------------------------------------
    def _bounds(self, t):
        xs, ys = [], []
        for o in self.objs:
            x, y = o.position(t)
            if hasattr(o, '_skel'):
                h = o._skel(t).H
                xs += [x - 1.3 * h, x + 1.3 * h]
                ys += [y - (2.3 if self.more else 1.45) * h, y + 0.1 * h]
            else:
                d = getattr(o, 'd', None)
                k = o.scale.value(t) if hasattr(o, 'scale') else 1.0
                w_, h_ = ((d.w, d.h) if d is not None else (300, 300))
                xs += [x - w_ * k, x + w_ * k]
                ys += [y - 1.3 * h_ * k, y + 40]
        if not xs:
            return None
        return min(xs), min(ys), max(xs), max(ys)

    def draw(self, cv, t):
        al = self.alpha.value(t)
        if al < 0.01 or not self.objs:
            return
        b = self._bounds(t)
        if b is None:
            return
        x0, y0, x1, y1 = b
        # silhouette mask at about the canvas' pixel density (res = share of it: the shadow is soft anyway)
        m = cv.ctx.get_matrix()
        sc = max(0.15, abs(m.xx) * self.res)
        w_, h_ = x1 - x0, y1 - y0
        sc = min(sc, math.sqrt(2.5e6 / max(w_ * h_, 1.0)))
        surf = cairo.ImageSurface(cairo.FORMAT_A8, max(2, int(w_ * sc)), max(2, int(h_ * sc)))
        sil = Canvas(surf, sc, sil=(255, 255, 255))
        sil.t = t
        sil.ctx.translate(-x0, -y0)
        for o in self.objs:
            a = self.alphas.get(id(o))
            if a is None:
                o.draw(sil, t)
                continue
            a = a.value(t) if hasattr(a, 'value') else a(t) if callable(a) else float(a)
            if a > 0.004:
                sil.ctx.push_group()
                o.draw(sil, t)
                sil.ctx.pop_group_to_source()
                sil.ctx.paint_with_alpha(clamp(a))
        for fn in self.more:
            fn(sil, t)
        surf.flush()
        bx, by = self.base(t)
        dx, dz, L = self.dx.value(t), self.dz.value(t), self.length.value(t)
        c = cv.ctx
        c.save()
        c.translate(bx, by)
        c.transform(cairo.Matrix(max(abs(dz), 1.0 - self.side * abs(dx)), 0.0, -L * dx, -L * dz * self.fore, 0.0, 0.0))
        c.translate(-bx, -by)
        hgt = max(by - y0, 1.0)
        g = cairo.LinearGradient(bx, by, bx, by - hgt)
        r, gg, bb = (v / 255.0 for v in self.col)
        g.add_color_stop_rgba(0.0, r, gg, bb, clamp(al))
        g.add_color_stop_rgba(1.0, r, gg, bb, clamp(al * (1.0 - self.fade)))
        c.set_source(g)
        c.translate(x0, y0)
        c.scale(1 / sc, 1 / sc)
        pat = cairo.SurfacePattern(surf)
        pat.set_filter(cairo.FILTER_GOOD)
        c.mask(pat)
        c.restore()
