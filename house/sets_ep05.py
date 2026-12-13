"""sets_ep05.py - sets added for episode 5 «ঢেঁকিঘর», registered into house.sets.SETS (make_set finds them).

    dhenki_ghar   the husking shed: a low mud-walled, thatch-roofed shed; a low doorway at the left (an opening:
                  night or day outside), a small barred window high on the right wall (moonlight comes in here),
                  winnowing fans on pegs, paddy sacks, clay pots.  The dhenki itself is a prop
                  (`props_ep05.dhenki`) at anchor 'dhenki'.  A clean stretch of wall for handprints at 'prints'.
                  Options: door_open 0..1 (the bamboo-mat door leaf, static; animate the `jhap` prop instead with
                  door=False), win_glow (moonlight in the window at night, default 1).
                  Anchors: door (185, 500: doorway floor), door_in (300, 610), dhenki (760, 590: pivot on the
                  floor), hole (380, 590), prints (1150, 410), window (1315, 185), hook (600, 236: a nail for a
                  lantern), sacks (1480, 560), centre (800, 620).  Wall plane (-160..1760, 500, 30).  Feet 540-710.
    flat_kitchen  a present-day town flat's kitchen at night: tiled dado, a counter with a gas stove, a window on
                  the city, a doorway at the right onto a dim corridor (a child can stand in it).
                  Anchors: counter (520, 470: counter top), stove (300, 470), mixer (760, 470), door (1110, 520),
                  window (560, 230), centre (640, 640).  Feet 560-710.
    pithe_top     a top-down plate of a palm-leaf mat (মাদুর) on a mud floor, for hand inserts (pleating, flour).
                  Options: mat=True.  Anchors: centre (640, 360).

The bamboo-mat door leaf is a prop: `jhap` (state open 0..1, swings on its left edge; origin = bottom of the hinge).
"""
from __future__ import annotations

import math

from .gfx import clamp, hash01, mix, shade
from .sets import PAD, SETS, WOOD, WOOD_DARK, Y0, Y1, DRY_BAMBOO
from .stage import Layer, SetBase, prop
from .trees import rnd

MUDWALL = (186, 140, 98)
SHED_FLOOR = (150, 110, 78)
THATCH_IN = (120, 92, 56)


class DhenkiGhar(SetBase):
    name = 'dhenki_ghar'
    width = 1600
    indoor = True
    floor_y = 500
    walk = (540, 710)
    wall = (-160, 1760, 500, 30)
    DOOR = (110, 250, 150, 250)
    WIN = (1260, 150, 110, 70)
    openings = ((110, 250, 150, 250), (1260, 150, 110, 70))
    anchors = {'door': (185, 500), 'door_in': (300, 610), 'dhenki': (760, 590), 'hole': (380, 590),
               'prints': (1150, 410), 'window': (1315, 185), 'hook': (600, 236), 'sacks': (1480, 560),
               'centre': (800, 620)}

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _room(self, cv, t):
        s = self.seed
        f = self.floor_y
        cv.rect(self.x0, Y0, self.x1 - self.x0, f - Y0, fill=MUDWALL)
        for i in range(46):                                                   # plaster patches, hand-smoothed
            cv.ellipse(rnd(s, i, self.x0, self.x1), rnd(s, i + 50, 60, f - 20), rnd(s, i + 100, 40, 150), rnd(s, i + 150, 16, 60),
                       fill=(*shade(MUDWALL, rnd(s, i + 200, 0.84, 1.1)), 0.35))
        for i in range(14):                                                   # cracks
            x, y = rnd(s, i + 400, 0, 1600), rnd(s, i + 420, 120, 460)
            if 960 < x < 1300 and 340 < y < 470:
                continue
            cv.line([(x, y), (x + rnd(s, i + 440, -14, 14), y + 16), (x + rnd(s, i + 460, -18, 18), y + 34)], (*shade(MUDWALL, 0.6), 0.6), 1.2)
        cv.rect(self.x0, f - 40, self.x1 - self.x0, 40, fill=shade(MUDWALL, 0.86))          # the plinth band
        cv.line([(self.x0, f - 40), (self.x1, f - 40)], (*shade(MUDWALL, 0.7), 0.7), 2)
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=SHED_FLOOR)
        cv.line([(self.x0, f), (self.x1, f)], shade(MUDWALL, 0.55), 4)
        for i in range(16):
            cv.ellipse(rnd(s, i + 300, 0, 1600), rnd(s, i + 320, f + 30, 790), rnd(s, i + 340, 60, 200), 12,
                       fill=(*shade(SHED_FLOOR, rnd(s, i + 360, 0.86, 1.08)), 0.45))
        # thatch underside and bamboo rafters
        cv.rect(self.x0, Y0, self.x1 - self.x0, 56 - Y0, fill=THATCH_IN)
        for i in range(60):
            x = self.x0 + i * 34
            cv.line([(x, Y0), (x + 14, 56)], (*shade(THATCH_IN, 0.75), 0.8), 2)
        for x in range(-120, 1800, 240):
            cv.line([(x, 52), (x + 60, Y0)], DRY_BAMBOO, 8)
        cv.rect(self.x0, 48, self.x1 - self.x0, 12, fill=DRY_BAMBOO, stroke=True, lw=1.4)
        # the doorway (low, bamboo frame) and what is outside
        dx, dy, dw, dh = self.DOOR
        cv.rect(dx - 14, dy - 16, dw + 28, dh + 16, fill=DRY_BAMBOO, stroke=True, lw=2)
        night = self.mood.night
        out = (24, 30, 52) if night else (236, 206, 140)
        cv.rect(dx, dy, dw, dh, fill=out)
        cv.rect(dx, dy + dh - 60, dw, 60, fill=(36, 40, 56) if night else (206, 160, 104))          # the yard
        if not night:
            cv.rect(dx, dy + 40, dw, 70, fill=(120, 150, 96))                                     # far trees
        cv.rect(dx - 18, f - 6, dw + 36, 12, fill=WOOD_DARK)
        k = clamp(self.opts.get('door_open', 0.0))
        if self.opts.get('door', True) and k < 1:
            jhap(cv, t, open=k, w=dw, h=dh, x0=dx, y1=dy + dh)
        # the high window with bamboo bars
        wx, wy, ww, wh = self.WIN
        cv.rect(wx - 10, wy - 10, ww + 20, wh + 20, fill=DRY_BAMBOO, stroke=True, lw=1.6)
        cv.rect(wx, wy, ww, wh, fill=(20, 26, 46) if night else (230, 220, 180))
        for k2 in range(1, 5):
            cv.rect(wx + k2 * ww / 5 - 3, wy, 6, wh, fill=DRY_BAMBOO, stroke=True, lw=1)
        # pegs with two winnowing fans, a coil of rope; paddy sacks; clay pots
        for px, py in ((1420, 250), (1520, 262)):
            cv.rect(px - 4, py - 30, 8, 10, fill=WOOD_DARK)
        _kulo_wall(cv, 1420, 340)
        _kulo_wall(cv, 1525, 352, sc=0.86)
        cv.arc(300, 180, 34, 40, 0, 360, (150, 120, 80), 5)
        cv.arc(300, 186, 28, 32, 0, 360, (140, 110, 74), 4)
        for i, (x, w, h) in enumerate(((1450, 110, 120), (1560, 100, 104), (1500, 96, 80))):
            yb = f + 70 + i * 6
            cv.blob([(x - w / 2, yb), (x - w / 2 + 6, yb - h * 0.8), (x - w / 4, yb - h), (x + w / 4, yb - h), (x + w / 2 - 6, yb - h * 0.8), (x + w / 2, yb)],
                    fill=(186, 168, 124), stroke=True, lw=1.8)
            cv.line([(x - w / 3, yb - h * 0.9), (x + w / 3, yb - h * 0.9)], (150, 130, 92), 2)
        # a nail for the lantern
        hx, hy = self.anchors['hook']
        cv.line([(hx, hy - 8), (hx, hy + 6)], (60, 56, 56), 4)

    def _win_glow(self, cv, t):
        g = self.opts.get('win_glow', 1.0)
        if g > 0 and self.mood.night:
            wx, wy, ww, wh = self.WIN
            cv.glow(wx + ww / 2, wy + wh / 2, 90, (150, 180, 230), 0.4 * g)

    def layers(self):
        out = [Layer('room', 'bg', self._room, 1.0)]
        out.append(Layer('win_glow', 'glow', self._win_glow, 1.0))
        return out


def _kulo_wall(cv, x, y, sc=1.0):
    with cv.at(x, y, 0, sc):
        cv.blob([(-46, 0), (-54, -50), (-40, -86), (40, -86), (54, -50), (46, 0)], fill=DRY_BAMBOO, stroke=True, lw=2)
        for k in range(1, 7):
            cv.line([(-44 + k * 2, -k * 12), (44 - k * 2, -k * 12)], (*shade(DRY_BAMBOO, 0.78), 0.7), 1.1)
        cv.line([(-46, 0), (46, 0)], shade(DRY_BAMBOO, 0.6), 5)


@prop('jhap', w=150, h=250)
def jhap_prop(cv, t=0.0, open=0.0, w=150, h=250, **kw):
    """The bamboo-mat door leaf, origin = bottom of its hinge (left edge)."""
    jhap(cv, t, open=open, w=w, h=h, x0=0, y1=0)


def jhap(cv, t, open=0.0, w=150, h=250, x0=0.0, y1=0.0):
    k = clamp(open)
    ww = w * (1 - 0.86 * k)                                     # swinging inward: it narrows
    sk = 22 * k
    pts = [(x0, y1), (x0, y1 - h), (x0 + ww, y1 - h - sk * 0.3), (x0 + ww, y1 + sk * 0.3)]
    cv.poly(pts, fill=(176, 146, 92), stroke=True, lw=2)
    for i in range(1, 9):
        u = i / 9
        cv.line([(x0, y1 - h * u), (x0 + ww, y1 - h * u - sk * 0.3 * (2 * u - 1))], (*shade((176, 146, 92), 0.72), 0.8), 1.4)
    for i in range(1, 6):
        x = x0 + ww * i / 6
        cv.line([(x, y1 - h), (x, y1)], (*shade((176, 146, 92), 0.8), 0.6), 1.0)
    cv.line([(x0 + ww * 0.5, y1 - h), (x0 + ww * 0.5, y1)], (120, 90, 56), 4)


class FlatKitchen(SetBase):
    name = 'flat_kitchen'
    width = 1280
    indoor = True
    floor_y = 540
    walk = (560, 710)
    wall = (-200, 1480, 540, 40)
    DOOR = (1040, 190, 150, 350)
    openings = ((1040, 190, 150, 350), (420, 130, 280, 200))
    anchors = {'counter': (520, 470), 'stove': (300, 470), 'mixer': (760, 470), 'door': (1115, 540), 'window': (560, 230),
               'centre': (640, 640)}

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _room(self, cv, t):
        f = self.floor_y
        wall = (222, 214, 196)
        cv.rect(self.x0, Y0, self.x1 - self.x0, f - Y0, fill=wall)
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=(170, 150, 130))
        for x in range(int(self.x0), int(self.x1), 90):
            cv.line([(x, f), (x - (x - 640) * 0.5, Y1)], (150, 132, 114), 1.4)
        # tiles behind the counter
        for r in range(5):
            for c in range(-2, 22):
                cv.rect(c * 52 + (r % 2) * 26, 340 + r * 26, 50, 24, fill=(206, 224, 226), stroke=(170, 186, 190), lw=1)
        # window on the city
        wx, wy = self.anchors['window']
        cv.rect(wx - 150, wy - 110, 300, 220, fill=(236, 236, 230), stroke=True, lw=2)
        cv.rect(wx - 140, wy - 100, 280, 200, fill=(30, 36, 62) if self.mood.night else (190, 210, 226))
        for i in range(5):
            bx = wx - 140 + i * 58
            bh = rnd(self.seed, i, 70, 160)
            cv.rect(bx, wy + 100 - bh, 52, bh, fill=(44, 46, 62))
            for r in range(int(bh / 30)):
                if rnd(self.seed, i * 9 + r, 0, 1) < 0.5:
                    cv.rect(bx + 10, wy + 100 - bh + 10 + r * 30, 14, 12, fill=(255, 214, 140))
        for k in range(1, 4):
            cv.line([(wx - 140 + k * 70, wy - 100), (wx - 140 + k * 70, wy + 100)], (210, 210, 206), 3)
        # wall cabinet
        cv.rect(80, 60, 300, 120, fill=(150, 110, 80), stroke=True, lw=2)
        cv.line([(230, 60), (230, 180)], (110, 80, 60), 2)
        # doorway to the corridor
        dx, dy, dw, dh = self.DOOR
        cv.rect(dx - 12, dy - 12, dw + 24, dh + 12, fill=(196, 180, 150), stroke=True, lw=2)
        cv.rect(dx, dy, dw, dh, fill=(70, 62, 60))
        cv.rect(dx, dy + dh - 40, dw, 40, fill=(90, 80, 74))
        # counter
        y = self.anchors['counter'][1]
        cv.rect(self.x0, y, 980 - self.x0, f + 20 - y, fill=(150, 120, 96), stroke=True, lw=2)
        for x in range(0, 980, 160):
            cv.rect(x + 10, y + 20, 140, f - y - 10, fill=(166, 134, 106), stroke=True, lw=1.4)
            cv.ellipse(x + 80, y + 36, 8, 3, fill=(90, 80, 70))
        cv.rect(self.x0, y - 12, 1000 - self.x0, 14, fill=(64, 64, 70), stroke=True, lw=1.6)        # the granite top
        sx, sy = self.anchors['stove']
        cv.rect(sx - 90, sy - 30, 180, 22, fill=(40, 40, 44), stroke=True, lw=1.6, r=3)
        for bx in (sx - 45, sx + 45):
            cv.ellipse(bx, sy - 32, 26, 6, fill=(20, 20, 22), stroke=(90, 90, 96), lw=2)
        cv.rect(sx + 110, sy - 70, 36, 58, fill=(170, 40, 36), stroke=True, lw=1.6, r=6)          # the gas cylinder? a red tin

    def layers(self):
        return [Layer('room', 'bg', self._room, 1.0)]


class PitheTop(SetBase):
    name = 'pithe_top'
    width = 1280
    indoor = True
    floor_y = -100
    walk = (300, 700)
    wall = None
    anchors = {'centre': (640, 360)}

    def __init__(self, mood_='day', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _plate(self, cv, t):
        cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=SHED_FLOOR)
        for i in range(30):
            cv.ellipse(rnd(self.seed, i, self.x0, self.x1), rnd(self.seed, i + 40, Y0, Y1), rnd(self.seed, i + 80, 60, 200), 30,
                       fill=(*shade(SHED_FLOOR, rnd(self.seed, i + 120, 0.85, 1.1)), 0.4))
        if self.opts.get('mat', True):
            mx0, my0, mx1, my1 = 80, 40, 1200, 690
            cv.rect(mx0, my0, mx1 - mx0, my1 - my0, fill=(214, 186, 120), stroke=True, lw=3)
            for k in range(0, int((my1 - my0) / 18)):
                y = my0 + k * 18
                cv.line([(mx0, y), (mx1, y)], (*shade((214, 186, 120), 0.8), 0.8), 1.4)
            for k in range(0, int((mx1 - mx0) / 36)):
                x = mx0 + k * 36
                cv.line([(x, my0), (x, my1)], (*shade((214, 186, 120), 0.86), 0.5), 1.0)
            cv.rect(mx0, my0, mx1 - mx0, 16, fill=(170, 60, 50))
            cv.rect(mx0, my1 - 16, mx1 - mx0, 16, fill=(170, 60, 50))

    def layers(self):
        return [Layer('plate', 'bg', self._plate, 1.0)]


SETS.update({DhenkiGhar.name: DhenkiGhar, FlatKitchen.name: FlatKitchen, PitheTop.name: PitheTop})
