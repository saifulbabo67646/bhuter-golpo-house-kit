"""sets_more.py - more sets, registered into house.sets.SETS (make_set finds them by name).

    jatra_ground   যাত্রার আসর: an open-air jatra show at night seen from behind the audience -
                   bamboo stage with a cloth canopy, two hanging pressure lamps, two costumed
                   performers (animated silhouettes), rows of shawl-wrapped backs, a dark way out
    paved_road     পাকা রাস্তা: the paddy field of `paddy_field` today - asphalt instead of the
                   ridge path, dead electric poles, a far mobile tower with a red blink
    ground_top     a straight-down insert plate of the damp field ridge outside a bamboo gate
                   (footprints, counting fingers, things lying on the ground)

Same contract as sets.py: daylight albedo colours, the renderer applies the mood and the lamps.
"""
from __future__ import annotations

import math

from . import trees
from .gfx import clamp, mix, shade
from .sets import DRY_BAMBOO, EARTH, LAMP, PAD, SETS, WOOD, Y0, Y1, PaddyField, _Outdoor, far, ground
from .stage import Layer, SetBase
from .text import put_text
from .trees import rnd


def _smooth(u):
    u = clamp(u)
    return u * u * (3 - 2 * u)


def _lerp2(a, b, u):
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def _bamboo_pole(cv, p0, p1, w=9.0, col=DRY_BAMBOO, nodes=46.0):
    """A bamboo pole with node rings from p0 to p1."""
    cv.limb([p0, p1], w, col, lw=1.8)
    d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = int(d / nodes)
    nx, ny = (p1[1] - p0[1]) / max(d, 1e-6), -(p1[0] - p0[0]) / max(d, 1e-6)
    for i in range(1, n + 1):
        u = i / (n + 1)
        x, y = p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u
        cv.line([(x - nx * w * 0.5, y - ny * w * 0.5), (x + nx * w * 0.5, y + ny * w * 0.5)], shade(col, 0.62), 1.5, cap='butt')

# ====================================================================== JatraGround

class JatraGround(_Outdoor):
    """Jatrar asor: the open ground of a village jatra show at night, seen from behind the audience.

    A bamboo-pole stage (floor ~70 above the ground) with a striped cloth canopy, a red-and-gold back
    curtain, bunting and two hanging pressure lamps (hyajak); on it two costumed performers as dark
    silhouettes with a few bright accents - a king with a crown (left) and a soldier with a sword -
    animated: they sway, and at `sword_at` seconds the soldier raises the sword high (0.6 s) and holds
    it while the king recoils and the audience's heads lift.  In front of the stage four rows of the
    audience from behind (shawls, monkey caps, covered heads, children), bobbing a little, rim-lit from
    the stage.  The crowd ends at x ~ 1100; right of x ~ 1300 there is no stage and no crowd, only dark
    trees, bamboo and unlit ground: the way out into the field.

    Options: crowd=True, sword_at=2.0 (seconds on the shot clock; also the attribute `set.sword_at`,
             None = never), banner='নিউ তরুণ অপেরা' (board over the canopy, None = none),
             moon=None (default: no moon) | (dx, y), clouds.
    Anchors: stage (centre of the platform floor), king, soldier (where they stand), lamp_l, lamp_r
             (the lamp mantles - put Lights there, or call set.add_lamps(shot)), mat (where the heroes
             sit, at the right-hand end of the last row), exit (far right, in the dark), dark, centre.
    The lamps are emissive (glow layer) but light nothing by themselves: `add_lamps(shot)` adds two
    warm Lights at the anchors.  Feet: y 585-700 (the strip behind the last row).  1920 wide.
    """
    name = 'jatra_ground'
    width = 1920
    horizon = 452
    floor_y = 560
    walk = (585, 700)
    SX0, SX1, SFLOOR, SGROUND, STOP = 380, 1020, 400, 470, 128      # stage: left, right, floor y, ground y, canopy top
    FIG = 0.52                                                      # performer scale (far end of the ground)
    ROWS = ((480, 0.80, 1140), (510, 1.0, 1110), (544, 1.24, 1070), (580, 1.5, 1010))   # base y, scale, right end
    anchors = {'stage': (700, 400), 'king': (632, 399), 'soldier': (796, 399), 'lamp_l': (446, 236), 'lamp_r': (954, 236),
               'mat': (900, 640), 'exit': (1800, 640), 'dark': (1560, 640), 'centre': (960, 640)}
    TURF = (150, 130, 90)
    DARK = (24, 18, 28)
    GOLD = (236, 186, 72)
    _SHAWLS = ((118, 96, 74), (104, 110, 96), (140, 74, 62), (96, 92, 118), (150, 138, 116), (84, 104, 110), (128, 104, 60))
    _CAPS = ((112, 60, 52), (58, 110, 88), (70, 84, 130), (150, 120, 60))

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', None)
        super().__init__(mood_, seed, **opts)
        self.sword_at = opts.get('sword_at', 2.0)
        self._people = None

    def add_lamps(self, stage, level=1.0, radius=300.0, flicker=0.45):
        """Add the two pressure lamps as warm Lights to a Shot or a Scene; returns [left, right]."""
        from .scene import WARM
        col = tuple(c * 1.05 for c in WARM)
        return [stage.light(*self.anchors[k], color=col, radius=radius, flicker_=flicker, level=level, ground=self.SGROUND)
                for k in ('lamp_l', 'lamp_r')]

    # -- far and ground ------------------------------------------------------------------
    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 130, far(m, (60, 92, 72), 0.4), self.seed + 2, huts=True)

    def _ground(self, cv, t):
        s = self.seed
        ground(cv, self.x0, self.x1, self.horizon, self.TURF, s, patches=16)
        for i in range(26):                                         # trampled grass along the back of the ground
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), self.horizon + rnd(s, i + 330, 0, 14), 22, s + i,
                             sway=0, col=(116, 124, 78))
        for i in range(14):                                         # ... and scattered behind the crowd
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 400), 600 + rnd(s, i + 430, 0, 190), 26, s + i,
                             sway=0, col=(128, 126, 78))
        # the dark side: a wall of trees and bamboo, no lamp reaches it
        dk = (24, 36, 32)
        self._dark_tree(cv, 1400, 470, 440, s + 11, (30, 44, 36))
        trees.bamboo_clump(cv, 1560, 474, 520, s + 12, sway=0, col=(34, 46, 34), n=8)
        self._dark_tree(cv, 1740, 472, 560, s + 13, dk, wide=1.35)
        trees.bamboo_clump(cv, 1910, 476, 480, s + 14, sway=0, col=(30, 42, 32), n=7)
        self._dark_tree(cv, 2070, 474, 520, s + 15, dk)
        for i, (bx, by, bh) in enumerate(((1290, 496, 54), (1450, 520, 78), (1620, 508, 66), (1770, 536, 90), (1950, 512, 74))):
            trees.bush(cv, bx, by, bh, s + 20 + i, sway=0, col=(26, 40, 32))
        cv.rect_grad(1150, self.horizon - 2, 520, Y1 - self.horizon + 2, (6, 6, 14, 0.0), (6, 6, 14, 0.8), horizontal=True)
        cv.rect(1670, self.horizon - 2, self.x1 - 1670 + 4, Y1 - self.horizon + 2, fill=(6, 6, 14, 0.8))
        # a far tree and a banana at the left edge frame the stage
        trees.banana(cv, 60, 474, 250, s + 16, sway=0, col=(70, 104, 64))

    @staticmethod
    def _dark_tree(cv, x, y, h, seed, col, wide=1.0):
        """A big tree as a dark mass (trees.big_tree puts light clumps on its crown: too bright for this corner)."""
        tw = h * 0.07 * wide
        top = (x + rnd(seed, 1, -0.03, 0.03) * h, y - h * 0.48)
        trunk = shade(col, 0.6)
        cv.poly([(x - tw * 1.7, y), (x - tw * 0.9, y - h * 0.12), (top[0] - tw * 0.7, top[1]), (top[0] + tw * 0.7, top[1]),
                 (x + tw * 0.9, y - h * 0.12), (x + tw * 1.7, y)], fill=trunk)
        for bx, by in ((-0.26, -0.2), (0.02, -0.28), (0.28, -0.18)):
            cv.line([top, (top[0] + bx * h * wide, top[1] + by * h)], trunk, tw * 0.8)
        cx, cy, rx, ry = top[0], top[1] - h * 0.2, h * 0.44 * wide, h * 0.33
        for i in range(13):
            a = 2 * math.pi * i / 13 + rnd(seed, i, -0.3, 0.3)
            r = rnd(seed, i + 20, 0.40, 0.62)
            cv.ellipse(cx + math.cos(a) * rx * 0.55, cy + math.sin(a) * ry * 0.5, rx * r, ry * r, fill=shade(col, rnd(seed, i + 40, 0.72, 1.0)))
        cv.ellipse(cx, cy, rx * 0.7, ry * 0.66, fill=shade(col, 0.8))

    # -- the stage -----------------------------------------------------------------------
    def _stage(self, cv, t):
        s = self.seed
        x0, x1, fy, gy, top = self.SX0, self.SX1, self.SFLOOR, self.SGROUND, self.STOP
        cx = (x0 + x1) / 2
        red, yel, grn = (178, 44, 40), (222, 170, 58), (58, 120, 84)
        # bunting poles and strings at both sides
        for sg, px in ((-1, x0 - 190), (1, x1 + 190)):
            _bamboo_pole(cv, (px, gy + 4), (px + sg * 4, 300), 8)
            a, b = (x0 - 6 if sg < 0 else x1 + 6, top + 14), (px + sg * 4, 304)
            pts = [(a[0] + (b[0] - a[0]) * u / 10, a[1] + (b[1] - a[1]) * u / 10 + 26 * math.sin(math.pi * u / 10)) for u in range(11)]
            cv.line(pts, (60, 50, 46), 1.6)
            for i in range(1, 10):
                p = pts[i]
                col = (red, yel, grn, (236, 230, 214))[i % 4]
                cv.poly([(p[0] - 9, p[1]), (p[0] + 9, p[1]), (p[0] + rnd(s, i + 60, -3, 3), p[1] + 24)], fill=col, stroke=True, lw=1.2)
        # back poles + the back curtain
        for px in (x0 + 26, x1 - 26):
            _bamboo_pole(cv, (px, fy), (px, top + 20), 8, shade(DRY_BAMBOO, 0.8))
        bx0, bx1, by0 = x0 + 30, x1 - 30, top + 34
        cv.rect(bx0, by0, bx1 - bx0, fy - by0, fill=red, stroke=True, lw=2)
        n = 16
        for i in range(n):
            xa = bx0 + (bx1 - bx0) * i / n
            if i % 4 == 2:
                cv.rect(xa + 4, by0 + 1, (bx1 - bx0) / n - 8, fy - by0 - 2, fill=yel)
            cv.line([(xa, by0 + 2), (xa + rnd(s, i + 80, -3, 3), fy - 2)], shade(red, 0.72), 1.6)
        cv.rect(bx0, fy - 30, bx1 - bx0, 30, fill=shade(red, 0.8))
        cv.rect(bx0, fy - 34, bx1 - bx0, 6, fill=yel)
        cv.ellipse(cx, by0 + 92, 60, 60, fill=(226, 132, 44), stroke=shade(red, 0.6), lw=3)          # painted sun on the curtain
        for q in range(12):
            a = math.radians(q * 30)
            cv.line([(cx + math.cos(a) * 68, by0 + 92 + math.sin(a) * 68), (cx + math.cos(a) * 86, by0 + 92 + math.sin(a) * 86)], yel, 5)
        # platform: plank floor on a bamboo frame, dark underneath
        cv.rect(x0 + 8, fy + 12, x1 - x0 - 16, gy - fy - 8, fill=(46, 34, 32))
        for i in range(9):
            px = x0 + 14 + (x1 - x0 - 28) * i / 8
            _bamboo_pole(cv, (px, gy + 2), (px, fy + 8), 7, shade(DRY_BAMBOO, 0.9), nodes=30)
            if i < 8:
                nx_ = x0 + 14 + (x1 - x0 - 28) * (i + 1) / 8
                cv.line([(px, gy - 4), (nx_, fy + 16)], shade(DRY_BAMBOO, 0.78), 4.5)
                cv.line([(px, fy + 16), (nx_, gy - 4)], shade(DRY_BAMBOO, 0.7), 4.5)
        cv.poly([(x0 - 12, fy + 14), (x0 + 6, fy - 8), (x1 - 6, fy - 8), (x1 + 12, fy + 14)], fill=(176, 136, 90), stroke=True, lw=2)
        for i in range(1, 14):
            u = i / 14
            cv.line([(x0 + 6 + (x1 - x0 - 12) * u, fy - 7), (x0 - 12 + (x1 - x0 + 24) * u, fy + 13)], shade((176, 136, 90), 0.74), 1.3)
        cv.rect(x0 - 12, fy + 12, x1 - x0 + 24, 9, fill=shade(WOOD, 0.9), stroke=True, lw=1.8, r=2)
        # front poles, canopy with a scalloped valance
        for px in (x0, x1):
            _bamboo_pole(cv, (px, gy + 4), (px, top + 6), 10)
        roof = [(x0 - 34, top + 30), (x0 - 10, top - 4), (cx, top - 30), (x1 + 10, top - 4), (x1 + 34, top + 30)]
        cv.poly(roof, fill=yel, stroke=True, lw=2)
        with cv.clip(pts=roof):
            for i in range(-1, 13):
                xa = x0 - 40 + (x1 - x0 + 80) * i / 12
                if i % 2 == 0:
                    cv.poly([(xa, top + 34), (xa + (x1 - x0 + 80) / 12, top + 34), (cx + (xa + (x1 - x0 + 80) / 12 - cx) * 0.82, top - 40),
                             (cx + (xa - cx) * 0.82, top - 40)], fill=red)
        cv.poly(roof, stroke=True, lw=2)
        vy = top + 28
        nsc = 22
        wsc = (x1 - x0 + 68) / nsc
        for i in range(nsc):
            xa = x0 - 34 + wsc * i
            col = (grn, yel, red)[i % 3]
            cv.poly([(xa, vy), (xa + wsc, vy), (xa + wsc, vy + 14), (xa + wsc / 2, vy + 34), (xa, vy + 14)], fill=col, stroke=True, lw=1.4)
        cv.rect(x0 - 36, vy - 6, x1 - x0 + 72, 10, fill=shade(red, 0.8), stroke=True, lw=1.6, r=2)
        banner = self.opts.get('banner', 'নিউ তরুণ অপেরা')
        if banner:
            bw = 300
            cv.rect(cx - bw / 2, top - 96, bw, 52, fill=(238, 228, 200), stroke=True, lw=2, r=4)
            cv.rect(cx - bw / 2 + 5, top - 91, bw - 10, 42, stroke=red, lw=2.4, r=3)
            put_text(cv, banner, cx, top - 70, 30, fill=(150, 30, 30))
            for px in (cx - bw / 2 + 24, cx + bw / 2 - 24):
                cv.line([(px, top - 44), (px, top - 22)], shade(DRY_BAMBOO, 0.8), 5, cap='butt')
        # the two pressure lamps hanging inside the front poles
        for k in ('lamp_l', 'lamp_r'):
            lx, ly = self.anchors[k]
            cv.line([(lx, vy + 4), (lx, ly - 34)], (50, 44, 44), 1.8)
            cv.arc(lx, ly - 16, 13, 18, 180, 360, (70, 64, 62), 2.0)
            cv.rect(lx - 12, ly - 26, 24, 11, fill=(92, 96, 100), stroke=True, lw=1.6, r=3)        # hood
            cv.pie(lx, ly - 26, 7, 6, 180, 360, fill=(70, 72, 76), stroke=True, lw=1.4)
            cv.ellipse(lx, ly, 11, 14, fill=(236, 228, 200), stroke=True, lw=1.6)                  # glass
            cv.rect(lx - 14, ly + 13, 28, 13, fill=(160, 132, 70), stroke=True, lw=1.6, r=5)       # brass tank
            cv.line([(lx - 9, ly + 18), (lx + 9, ly + 18)], shade((160, 132, 70), 1.4), 1.4)

    # -- the performers --------------------------------------------------------------------
    def _raise(self, t):
        return 0.0 if self.sword_at is None else _smooth((t - self.sword_at) / 0.6)

    def _king(self, cv, x, y, k, t, u):
        D, G = self.DARK, self.GOLD
        sway = math.sin(t * 1.15)
        talk = 0.5 + 0.5 * math.sin(t * 3.1)
        with cv.at(x - 12 * u * k, y, -2.0 * sway - 8.0 * u, k):
            cv.poly([(-66, -2), (-52, -150), (-40, -204), (30, -204), (26, -120), (40, -2)], fill=(44, 22, 40))      # cape
            cv.poly([(-50, 0), (50, 0), (36, -118), (42, -200), (-42, -200), (-36, -118)], fill=D)                   # robe
            cv.line([(-40, -196), (30, -112)], G, 7, cap='butt')                                                     # sash
            cv.rect(-38, -122, 76, 9, fill=(150, 40, 44))
            cv.line([(-44, -6), (44, -6)], G, 5, cap='butt')
            # arms: declaiming with the right, the left on the hip -> both flung up
            el_r, ha_r = _lerp2((70, -166 + 5 * sway), (72, -214), u), _lerp2((106, -196 - 14 * talk), (92, -276), u)
            el_l, ha_l = _lerp2((-62, -152), (-70, -206), u), _lerp2((-40, -118), (-62, -270), u)
            for sh, el, ha in (((36, -192), el_r, ha_r), ((-36, -192), el_l, ha_l)):
                cv.line([sh, el, ha], D, 19)
                cv.ellipse(ha[0], ha[1], 11, 12, fill=D)
                cv.line([_lerp2(el, ha, 0.72), _lerp2(el, ha, 0.86)], G, 20, cap='butt')                             # cuff
            cv.rect(-9, -214, 18, 16, fill=D)
            cv.ellipse(0, -236, 26, 28, fill=D)
            cv.poly([(8, -226), (34, -212), (10, -200)], fill=D)                                                     # beard, in profile
            cv.poly([(-27, -252), (-33, -300), (-15, -276), (0, -310), (15, -276), (33, -300), (27, -252)], fill=G)  # crown
            cv.rect(-28, -258, 56, 10, fill=shade(G, 0.8))
            for jx in (-33, 0, 33):
                cv.ellipse(jx, -302 if jx else -312, 4.5, fill=(214, 60, 56))

    def _soldier(self, cv, x, y, k, t, u):
        D, G = self.DARK, self.GOLD
        sway = math.sin(t * 1.4 + 1.3)
        with cv.at(x - 16 * u * k, y, 1.5 * sway - 5.0 * u, k):
            fl = _lerp2((-30, 0), (-58, 0), u)                                                    # he steps in as he strikes
            cv.line([(-14, -118), _lerp2((-24, -60), (-44, -62), u), fl], D, 24)
            cv.line([(14, -118), (24, -58), (34, 0)], D, 24)
            for fx in (fl[0], 34):
                cv.ellipse(fx - 8, -5, 19, 8, fill=D)
            cv.poly([(-36, -108), (36, -108), (40, -200), (-40, -200)], fill=D)                   # tunic
            cv.poly([(-46, -84), (46, -84), (36, -124), (-36, -124)], fill=(40, 30, 52))
            cv.rect(-37, -128, 74, 9, fill=G)
            cv.line([(38, -196), (-34, -118)], (150, 40, 44), 7, cap='butt')
            # the back arm with a round shield
            cv.line([(36, -192), (58, -160), (50, -132)], D, 18)
            cv.ellipse(56, -146, 30, 32, fill=(52, 40, 44))
            cv.ellipse(56, -146, 30, 32, stroke=G, lw=4)
            cv.ellipse(56, -146, 7, fill=G)
            # the sword arm
            el = _lerp2((-60, -150), (-54, -232), u)
            ha = _lerp2((-88, -132 + 4 * sway), (-40, -292), u)
            ang = math.radians(198 + 6 * sway + (252 - 198) * u)                                  # from pointing at the king to overhead
            tip = (ha[0] + math.cos(ang) * 128, ha[1] + math.sin(ang) * 128)
            cv.line([ha, (tip[0] + math.cos(ang) * 12, tip[1] + math.sin(ang) * 12)], D, 13, cap='butt')
            cv.line([ha, tip], (236, 234, 222), 8, cap='butt')
            cv.poly([(tip[0] - math.sin(ang) * 4, tip[1] + math.cos(ang) * 4), (tip[0] + math.cos(ang) * 14, tip[1] + math.sin(ang) * 14),
                     (tip[0] + math.sin(ang) * 4, tip[1] - math.cos(ang) * 4)], fill=(236, 234, 222))
            gx, gy = ha[0] + math.cos(ang) * 10, ha[1] + math.sin(ang) * 10
            cv.line([(gx - math.sin(ang) * 15, gy + math.cos(ang) * 15), (gx + math.sin(ang) * 15, gy - math.cos(ang) * 15)], G, 7, cap='butt')
            cv.line([(-36, -192), el, ha], D, 19)
            cv.ellipse(ha[0], ha[1], 12, 12, fill=D)
            cv.rect(-9, -214, 18, 16, fill=D)
            cv.ellipse(0, -236, 24, 26, fill=D)
            cv.pie(0, -240, 29, 30, 180, 360, fill=(54, 44, 60))                                  # helmet
            cv.rect(-31, -244, 62, 8, fill=G)
            cv.line([(0, -270), (0, -292)], G, 5)
            cv.poly([(0, -292), (26, -300), (22, -278), (2, -276)], fill=(190, 50, 48))           # plume

    def _performers(self, cv, t):
        u = self._raise(t)
        cv.ellipse(self.anchors['king'][0], self.SFLOOR + 2, 40, 5, fill=(20, 14, 16, 0.35))
        cv.ellipse(self.anchors['soldier'][0], self.SFLOOR + 2, 40, 5, fill=(20, 14, 16, 0.35))
        self._king(cv, *self.anchors['king'], self.FIG, t, u)
        self._soldier(cv, *self.anchors['soldier'], self.FIG, t, u)

    # -- the audience ----------------------------------------------------------------------
    def _make_people(self):
        s = self.seed
        out = []
        for r, (by, sc, edge) in enumerate(self.ROWS):
            x = self.x0 - 30 + rnd(s, r * 7 + 1, 0, 50)
            i = 0
            while x < edge:
                k = r * 1000 + i
                thin = (x - (edge - 170)) / 170.0                       # the row thins out toward its right end
                if thin <= 0 or rnd(s, k + 5) > thin * 0.8:
                    q = rnd(s, k + 9)
                    kind = 'child' if q < 0.16 else 'cap' if q < 0.40 else 'veil' if q < 0.64 else 'hair'
                    out.append((r, x, by + rnd(s, k + 13, -3, 3), sc * rnd(s, k + 17, 0.92, 1.08), kind,
                                self._SHAWLS[int(rnd(s, k + 21) * len(self._SHAWLS))], self._CAPS[int(rnd(s, k + 25) * len(self._CAPS))],
                                rnd(s, k + 29), rnd(s, k + 33)))
                x += 62 * sc * rnd(s, k + 37, 0.86, 1.22)
                i += 1
        return out

    def _crowd(self, cv, t):
        if self._people is None:
            self._people = self._make_people()
        lift = self._raise(t)
        cxs = (self.SX0 + self.SX1) / 2
        rim = (255, 214, 150)
        last = len(self.ROWS) - 1
        for (r, x, by, sc, kind, shawl, cap, h1, h2) in self._people:
            if r == last:
                cv.glow(x, by + 2, 44 * sc, (10, 6, 12), 0.5, ry=9 * sc)
            ks = sc * (0.68 if kind == 'child' else 1.0)
            dy = 1.3 * math.sin(t * (0.6 + 0.6 * h1) + 6.28 * h2)
            dx = 1.6 * math.sin(t * (0.33 + 0.2 * h2) + 6.28 * h1)
            body = shade(shawl, 0.36)
            a0 = 205 if x < cxs else 155                                # the rim sits on the side that faces the stage lamps
            with cv.at(x + dx * ks, by + dy * ks, 0, ks):
                pts = [(-34, 4), (-36, -28), (-28, -50), (-11, -59), (11, -59), (28, -50), (36, -28), (34, 4)]
                cv.blob(pts, fill=body)
                hy = -72 - 2.5 * lift
                if kind == 'veil':
                    cv.blob([(-19, -48), (-20, -74), (-11, -92), (11, -92), (20, -74), (19, -48)], fill=body)
                    cv.arc(0, hy - 2, 18, 19, a0, a0 + 130, (*rim, 0.55), 2.4)
                    cv.line([(-4, -90), (-10, -56), (-6, -10)], (*shade(shawl, 0.3), 0.8), 1.6, smooth=True)
                else:
                    cv.rect(-7, -64, 14, 10, fill=(96, 70, 54))                                     # nape
                    if kind in ('cap', 'child') and h1 < 0.75:
                        cc = shade(cap, 0.5)
                        cv.ellipse(0, hy, 16, 18, fill=cc)
                        cv.line([(-14, hy + 11), (14, hy + 11)], shade(cc, 0.6), 3)
                        cv.ellipse(0, hy - 19, 4, fill=shade(cap, 0.9))
                    else:
                        cv.ellipse(-15, hy + 3, 4, 5.5, fill=(110, 80, 60))
                        cv.ellipse(15, hy + 3, 4, 5.5, fill=(110, 80, 60))
                        cv.ellipse(0, hy, 15, 17, fill=(22, 16, 20))
                    cv.arc(0, hy, 16, 18, a0, a0 + 130, (*rim, 0.6), 2.4)
                    cv.ellipse(0, -55, 16, 6, fill=shade(body, 0.8))                                # the shawl's roll round the neck
                cv.line(pts[3:7] if x < cxs else pts[1:5], (*rim, 0.42), 2.2, smooth=True)     # ... and on that shoulder

    # -- emissive ----------------------------------------------------------------------------
    def _glow(self, cv, t):
        s = self.seed
        for j, k in enumerate(('lamp_l', 'lamp_r')):
            lx, ly = self.anchors[k]
            fl = 1 + 0.04 * math.sin(t * 13.0 + j) + 0.03 * math.sin(t * 29.0 + 1 + 2 * j)
            cv.ellipse(lx, ly, 11, 14, fill=(255, 238, 190))
            cv.ellipse(lx, ly + 1, 6, 8, fill=(255, 252, 236))
            cv.glow(lx, ly, 54, (255, 226, 160), 0.9 * fl)
            cv.glow(lx, ly, 190, LAMP, 0.30 * fl)
            for i in range(6):                                          # moths
                sp = rnd(s, j * 50 + i, 1.6, 3.4) * (1 if i % 2 else -1)
                r = rnd(s, j * 50 + i + 10, 20, 58) * (1 + 0.25 * math.sin(t * 1.7 + i))
                a = t * sp + 6.28 * rnd(s, j * 50 + i + 20)
                mx, my = lx + math.cos(a) * r, ly - 4 + math.sin(a * 1.31 + i) * r * 0.62
                wing = 0.6 + 0.4 * abs(math.sin(t * 31.0 + i * 2.1))
                cv.ellipse(mx, my, 2.6 * wing, 1.5, fill=(255, 232, 176, 0.85))
        cx = (self.SX0 + self.SX1) / 2
        cv.glow(cx, 300, 440, (255, 170, 90), 0.085, ry=200)             # warm haze over the stage

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('ground', 'bg', self._ground, 1.0),
               Layer('stage', 'bg', self._stage, 1.0), Layer('performers', 'bg', self._performers, 1.0, static=False)]
        if self.opts.get('crowd', True):
            out.append(Layer('crowd', 'bg', self._crowd, 1.0, static=False))
        out.append(Layer('lamps', 'glow', self._glow, 1.0, static=False))
        return out

# ====================================================================== PavedRoad

class PavedRoad(PaddyField):
    """Paka rasta: the paddy field of `paddy_field` in the present day.  The main ridge path is now a
    paved road (asphalt band y 588-656, worn white edge lines, a faint dashed centre line, earth
    shoulders); concrete electric poles stand every 520 units along its far side with sagging wires
    and a street-lamp arm each - the lamps are dead, nothing glows; a mobile tower on the horizon
    blinks one small red light.  Field, stubble, far tree line and the lone date palm are the old ones.

    Options: poles=True, tower=True, foreground=True (stubble at the bottom edge), far_lamp=False,
             haystacks=False, scarecrow=False, moon=(dx, y) | None.
    Anchors: road_left, road_right (ends of the road's centre line), centre, pole1..pole5 (pole bases),
             pole_lamp1..5 (the dead lamp heads), tower_light, cross_aal, haystack, scarecrow, far_lamp.
    Feet: y 590-690 (on the road: y 600-650).  2560 wide.
    """
    name = 'paved_road'
    walk = (590, 690)
    ROAD = (588, 656)
    ASPHALT = (92, 94, 104)
    POLES = (200, 720, 1240, 1760, 2280)
    TOWER_X = 1200                    # in the far layer (parallax 0.3)
    anchors = dict(PaddyField.anchors, road_left=(0, 624), road_right=(2560, 624), centre=(1280, 624),
                   aal_left=(0, 624), aal_right=(2560, 624))

    def __init__(self, mood_='night', seed=0, **opts):
        for k in ('haystacks', 'scarecrow', 'far_lamp'):
            opts.setdefault(k, False)
        super().__init__(mood_, seed, **opts)
        for i, x in enumerate(self.POLES):
            self.anchors['pole%d' % (i + 1)] = (x, self.ROAD[0] - 2)
            self.anchors['pole_lamp%d' % (i + 1)] = (x + 70, 292)
        self.anchors['tower_light'] = (self.TOWER_X, self.horizon - 168)

    def _far(self, cv, t):
        super()._far(cv, t)
        if self.opts.get('tower', True):
            m = self.mood
            col = far(m, (86, 92, 108), 0.35)
            x, yb = self.TOWER_X, self.horizon + 6
            yt = self.horizon - 160
            for sg in (-1, 1):
                cv.line([(x + sg * 20, yb), (x + sg * 3, yt)], col, 2.6)
            for i in range(8):
                u0, u1 = i / 8, (i + 1) / 8
                w0, w1 = 20 - 17 * u0, 20 - 17 * u1
                y0_, y1_ = yb + (yt - yb) * u0, yb + (yt - yb) * u1
                cv.line([(x - w0, y0_), (x + w1, y1_)], col, 1.5)
                cv.line([(x + w0, y0_), (x - w1, y1_)], col, 1.5)
                cv.line([(x - w1, y1_), (x + w1, y1_)], col, 1.5)
            cv.line([(x, yt), (x, yt - 10)], col, 2)
            for dy, sg in ((24, -1), (34, 1), (48, -1)):                 # antenna panels and a dish
                cv.rect(x + sg * 5 - 2.5, yt + dy, 5, 14, fill=col)
            cv.ellipse(x + 9, yt + 68, 5, 5, fill=col)

    def _field(self, cv, t):
        s = self.seed
        f = self.floor_y
        r0, r1 = self.ROAD
        ground(cv, self.x0, self.x1, f, self.STUBBLE, s, patches=18)
        row, y = 0, f + 16
        while y < Y1:                                                    # the same stubble rows as paddy_field
            step = 24 + (y - f) * 0.11
            x = self.x0 + rnd(s, row, 0, step)
            hgt = 6 + (y - f) * 0.045
            i = 0
            while x < self.x1:
                d = rnd(s, row * 131 + i, -3, 3)
                cv.line([(x - 3, y - hgt), (x, y), (x + 3 + d, y - hgt * 0.9)], (156, 128, 70), 1.7)
                x += step
                i += 1
            y += 16 + (y - f) * 0.14
            row += 1
        cx, cy = self.anchors['cross_aal']
        cv.poly([(cx - 46, cy - 12), (cx + 46, cy - 12), (cx + 250, f - 4), (cx + 232, f - 4)], fill=shade(EARTH, 1.12))   # the old ridge to the horizon
        span = self.x1 - self.x0
        A = self.ASPHALT
        cv.rect(self.x0, r0 - 10, span, 12, fill=shade(EARTH, 1.1))                              # far shoulder
        cv.line([(self.x0, r0 - 10), (self.x1, r0 - 10)], shade(EARTH, 1.3), 2)
        cv.rect(self.x0, r0, span, r1 - r0, fill=A)
        cv.rect(self.x0, r0, span, 5, fill=shade(A, 1.12))
        for i in range(46):                                                                      # wear, tar patches
            px = self.x0 + span * rnd(s, i + 700)
            py = r0 + 8 + (r1 - r0 - 16) * rnd(s, i + 730)
            if i % 5 == 0:
                cv.rect(px, py - 7, rnd(s, i + 760, 50, 130), rnd(s, i + 790, 10, 18), fill=(*shade(A, 0.72), 0.75), r=4)
            else:
                cv.ellipse(px, py, rnd(s, i + 760, 40, 150), rnd(s, i + 790, 3, 8),
                           fill=(*(shade(A, 0.8) if i % 2 else shade(A, 1.14)), 0.4))
        for i in range(9):                                                                       # cracks
            px = self.x0 + span * rnd(s, i + 850)
            py = r0 + 10 + (r1 - r0 - 24) * rnd(s, i + 860)
            cv.line([(px, py), (px + 22, py + rnd(s, i + 870, -6, 6)), (px + 50, py + rnd(s, i + 880, -8, 8)), (px + 74, py + 2)],
                    (*shade(A, 0.55), 0.8), 1.3)
        white = (218, 216, 204)
        for ly, lw_, al in ((r0 + 9, 2.8, 0.9), (r1 - 9, 4.2, 0.95)):                            # worn edge lines
            x, i = self.x0, 0
            while x < self.x1:
                ln = rnd(s, i + int(ly) * 3, 50, 260)
                cv.line([(x, ly), (x + ln, ly)], (*white, al * rnd(s, i + int(ly) * 7, 0.55, 1.0)), lw_, cap='butt')
                x += ln + rnd(s, i + int(ly) * 11, 4, 46)
                i += 1
        my = (r0 + r1) / 2 - 1
        x, i = self.x0 + 20, 0
        while x < self.x1:                                                                       # faint dashed centre line
            cv.line([(x, my), (x + 52, my)], (*white, 0.62 * rnd(s, i + 990, 0.6, 1.0)), 3.2, cap='butt')
            x += 118
            i += 1
        cv.rect(self.x0, r1, span, 5, fill=shade(A, 0.55))                                       # edge of the tarmac
        cv.rect(self.x0, r1 + 5, span, 11, fill=shade(EARTH, 0.9))                               # near shoulder
        cv.line([(self.x0, r1 + 16), (self.x1, r1 + 16)], shade(EARTH, 0.7), 1.6)
        for i in range(34):
            trees.grass_tuft(cv, self.x0 + span * rnd(s, i + 300), (r0 - 4) if i % 2 else (r1 + 16), 20, s + i, sway=0, col=(140, 150, 84))
        if self.opts.get('poles', True):
            self._poles(cv)
        if self.opts.get('scarecrow', False):
            self._scarecrow(cv, *self.anchors['scarecrow'])

    def _poles(self, cv):
        con = (176, 174, 166)
        base = self.ROAD[0] - 2
        top = 232
        xs = [self.POLES[0] - 520] + list(self.POLES) + [self.POLES[-1] + 520]
        for wy, sag in ((top + 16, 40), (top + 16, 52), (top + 44, 46)):                          # wires behind the poles
            for a, b in zip(xs[:-1], xs[1:]):
                off = -30 if sag == 40 else 30 if sag == 52 else 0
                pts = [(a + off + (b - a) * u / 12, wy + sag * math.sin(math.pi * u / 12)) for u in range(13)]
                cv.line(pts, (38, 38, 44), 1.5)
        for x in self.POLES:
            cv.ellipse(x, base + 2, 18, 4, fill=(60, 50, 44, 0.4))
            cv.poly([(x - 8, base + 2), (x + 8, base + 2), (x + 5, top), (x - 5, top)], fill=con, stroke=True, lw=1.8)
            for q in range(5):
                yy = base - 40 - q * 62
                cv.line([(x - 6, yy), (x + 6, yy)], shade(con, 0.8), 1.2, cap='butt')
            cv.rect(x - 36, top + 10, 72, 7, fill=shade(con, 0.74), stroke=True, lw=1.5)          # crossarm + insulators
            for dx in (-30, 30):
                cv.rect(x + dx - 3.5, top - 2, 7, 13, fill=(226, 222, 210), stroke=True, lw=1.2)
            cv.rect(x - 3.5, top + 36, 7, 12, fill=(226, 222, 210), stroke=True, lw=1.2)
            cv.line([(x + 4, 322), (x + 34, 296), (x + 60, 290)], shade(con, 0.6), 4.2, smooth=True)   # lamp arm
            cv.poly([(x + 54, 286), (x + 86, 287), (x + 84, 297), (x + 56, 296)], fill=(104, 108, 114), stroke=True, lw=1.5)
            cv.ellipse(x + 71, 298, 10, 3.6, fill=(70, 74, 82), stroke=True, lw=1.2)              # dead glass

    def _tower_glow(self, cv, t):
        x, y = self.anchors['tower_light']
        b = max(0.0, math.sin(2 * math.pi * t / 2.6)) ** 8
        cv.ellipse(x, y, 1.7, fill=(255 * (0.3 + 0.7 * b), 40 * (0.3 + 0.7 * b), 34 * (0.3 + 0.7 * b)))
        cv.glow(x, y, 15, (255, 60, 48), 0.5 * b)

    def layers(self):
        out = super().layers()
        if self.opts.get('tower', True):
            out.append(Layer('tower_light', 'glow', self._tower_glow, 0.3, static=False))
        return out

# ====================================================================== GroundTop

class GroundTop(SetBase):
    """Top-down insert plate: the damp earthen field ridge just outside the bamboo gate, seen from
    straight above - for footprints, a counting finger, things lying on the ground.

    The packed wet path runs left -> right (band y ~ 220-520) between strips of dew-bent grass and
    stubble; at x 1400 the gate from above (two round post tops, the bamboo bar across the path, the
    fence running off up and down); right of it the swept mud of the courtyard, lighter and warmer.
    Nothing is printed on the path: add `footprint` props along the lanes.

    Options: gate_open=False (True: the bar is slid aside along the fence), dew=True.
    Anchors: path_left (0, 370), gate (1400, 370), yard (1520, 370), post_top, post_bottom,
             lane1..lane4 ((0, y): the y of four parallel footprint trails, top to bottom).
    There is no horizon and no sky: floor_y is above the frame, so the whole plate is "ground" and
    takes cast shadows.  Use mood 'day'.  walk = (230, 510).  1600 wide.
    """
    name = 'ground_top'
    width = 1600
    indoor = False
    floor_y = -100
    walk = (230, 510)
    PATH = (220, 520)
    GATE_X = 1400
    GRASS = (116, 132, 78)
    WET = (150, 110, 78)
    YARD = (206, 168, 122)
    anchors = {'path_left': (0, 370), 'gate': (1400, 370), 'yard': (1520, 370), 'post_top': (1400, 230), 'post_bottom': (1400, 510),
               'lane1': (0, 290), 'lane2': (0, 345), 'lane3': (0, 400), 'lane4': (0, 455), 'centre': (800, 370)}

    def __init__(self, mood_='day', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD
        self.moon_xy = None

    @staticmethod
    def _tuft(cv, x, y, r, seed, col, dew=True):
        """A grass tuft from above: blades fanned out from the root, all bent one way by the dew."""
        n = 8
        for i in range(n):
            a = 2 * math.pi * (i + rnd(seed, i, -0.3, 0.3)) / n
            ln = r * rnd(seed, i + 9, 0.5, 1.0)
            tip = (x + math.cos(a) * ln + 0.30 * r, y + math.sin(a) * ln * 0.85 + 0.12 * r)
            px, py = -math.sin(a) * 1.9, math.cos(a) * 1.9
            mid = ((x + tip[0]) / 2 + 0.08 * r, (y + tip[1]) / 2)
            cv.poly([(x + px, y + py), (mid[0] + px * 0.9, mid[1] + py * 0.9), tip, (mid[0] - px * 0.9, mid[1] - py * 0.9), (x - px, y - py)],
                    fill=shade(col, rnd(seed, i + 19, 0.78, 1.16)))
            if dew and rnd(seed, i + 29) < 0.3:
                cv.ellipse(tip[0] - math.cos(a) * 2, tip[1] - math.sin(a) * 2, 1.3, fill=(240, 246, 240, 0.85))
        cv.ellipse(x, y, 2.4, fill=shade(col, 0.6))

    def _edge(self, y, sgn, salt):
        """The ragged edge of the path as points from left to right."""
        s = self.seed
        pts = []
        x = self.x0 - 40
        i = 0
        while x < self.GATE_X + 60:
            pts.append((x, y + sgn * rnd(s, i + salt, -9, 12) + sgn * 7 * math.sin(x / 170.0 + salt)))
            x += 46
            i += 1
        return pts

    def _plate(self, cv, t):
        s = self.seed
        p0, p1 = self.PATH
        gx = self.GATE_X
        dew = self.opts.get('dew', True)
        cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=self.GRASS)
        for i in range(40):                                                    # mottled turf
            cv.ellipse(self.x0 + (gx + 200) * rnd(s, i + 40), Y0 + (Y1 - Y0) * rnd(s, i + 80), rnd(s, i + 120, 40, 130), rnd(s, i + 160, 20, 60),
                       fill=(*(shade(self.GRASS, 0.84) if i % 2 else mix(self.GRASS, (170, 160, 96), 0.5)), 0.35))
        # the path
        top, bot = self._edge(p0, -1, 500), self._edge(p1, 1, 900)
        cv.poly(top + bot[::-1], fill=shade(self.WET, 0.8), smooth=True)        # the darker, wetter verge
        inner = [(x, y + 9) for x, y in top] + [(x, y - 9) for x, y in bot[::-1]]
        cv.poly(inner, fill=self.WET, smooth=True)
        with cv.clip(pts=inner, smooth=True):
            for i in range(44):                                                # damp patches, drier crowns
                px = self.x0 + (gx + 120) * rnd(s, i + 200)
                py = p0 + (p1 - p0) * rnd(s, i + 240, 0.05, 0.95)
                tone = shade(self.WET, 0.78) if i % 3 else shade(self.WET, 1.16)
                cv.ellipse(px, py, rnd(s, i + 280, 36, 130), rnd(s, i + 320, 14, 44), fill=(*tone, 0.30), rot=rnd(s, i + 360, -12, 12))
            for i in range(12):                                                # a wet sheen here and there
                px = self.x0 + (gx + 120) * rnd(s, i + 400)
                py = p0 + (p1 - p0) * rnd(s, i + 420, 0.1, 0.9)
                cv.ellipse(px, py, rnd(s, i + 440, 14, 40), rnd(s, i + 460, 4, 10), fill=(214, 206, 196, 0.16), rot=rnd(s, i + 480, -8, 8))
            for i in range(70):                                                # grit
                px = self.x0 + (gx + 120) * rnd(s, i + 520)
                py = p0 + (p1 - p0) * rnd(s, i + 560, 0.03, 0.97)
                cv.ellipse(px, py, rnd(s, i + 600, 0.9, 2.0), fill=(*shade(self.WET, 0.6), 0.6))
        for i in range(26):                                                    # pebbles with a small shadow
            px = self.x0 + (gx + 100) * rnd(s, i + 640)
            py = p0 + (p1 - p0) * rnd(s, i + 660, 0.04, 0.96)
            r = rnd(s, i + 680, 2.6, 5.5)
            cv.ellipse(px - 2, py + 1.6, r, r * 0.8, fill=(40, 28, 24, 0.35))
            cv.ellipse(px, py, r, r * 0.8, fill=shade((170, 160, 150), rnd(s, i + 700, 0.7, 1.05)), stroke=True, lw=1.0, rot=rnd(s, i + 720, 0, 90))
        # stubble and grass in the two strips, thickest along the path's edges
        k = 0
        for (ya, yb, toward) in ((Y0, p0 + 14, 1), (p1 - 14, Y1, -1)):
            y = ya
            while y < yb:
                x = self.x0 + rnd(s, k + 1000, 0, 50)
                while x < gx - 12:
                    k += 1
                    edge = clamp(1 - (abs(y - (p0 if toward > 0 else p1)) / 150.0))
                    q = rnd(s, k + 2000)
                    xx, yy = x + rnd(s, k + 3000, -16, 16), y + rnd(s, k + 4000, -14, 14)
                    if q < 0.40 + 0.5 * edge:
                        self._tuft(cv, xx, yy, rnd(s, k + 5000, 12, 22) * (1 + 0.35 * edge), s + k,
                                   mix((120, 150, 80), (150, 156, 90), rnd(s, k + 6000)), dew)
                    elif q < 0.80:                                             # cut paddy stalks from above
                        for j in range(4):
                            sx, sy = xx + rnd(s, k * 7 + j, -6, 6), yy + rnd(s, k * 7 + j + 50, -6, 6)
                            cv.ellipse(sx, sy, 2.6, fill=(204, 180, 110))
                            cv.ellipse(sx, sy, 1.1, fill=(120, 96, 56))
                    x += 44
                y += 38
        # the courtyard beyond the gate
        cv.rect(gx + 6, Y0, self.x1 - gx - 6, Y1 - Y0, fill=self.YARD)
        cv.poly([(gx - 30, p0 + 14), (gx + 8, p0 - 6), (gx + 8, p1 + 6), (gx - 30, p1 - 14)], fill=mix(self.WET, self.YARD, 0.55))
        cv.rect_grad(gx - 2, p0 - 6, 70, p1 - p0 + 12, (*mix(self.WET, self.YARD, 0.55), 1.0), (*self.YARD, 0.0), horizontal=True)
        for i in range(9):                                                     # broom arcs
            cv.arc(gx + 380 + rnd(s, i + 70, -60, 60), 370 + rnd(s, i + 80, -420, 420), rnd(s, i + 90, 200, 330), rnd(s, i + 100, 110, 190),
                   120, 240, (*shade(self.YARD, 1.14), 0.55), 2.2)
        for i in range(8):
            cv.ellipse(gx + 40 + (self.x1 - gx - 40) * rnd(s, i + 130), Y0 + (Y1 - Y0) * rnd(s, i + 140), rnd(s, i + 150, 50, 120),
                       rnd(s, i + 160, 18, 40), fill=(*shade(self.YARD, 0.86), 0.25))
        # fence, posts and the bar, with short morning shadows falling to the lower left
        sh = (-12, 9)
        for (ya, yb) in ((Y0, p0 + 10), (p1 - 10, Y1)):
            cv.line([(gx + sh[0], ya), (gx + sh[0], yb)], (40, 28, 24, 0.28), 13, cap='butt')
            cv.line([(gx, ya), (gx, yb)], shade(DRY_BAMBOO, 0.8), 9, cap='butt')
            y = ya
            while y < yb:
                cv.ellipse(gx + rnd(s, int(y) + 7, -1.5, 1.5), y, 4.6, fill=shade(DRY_BAMBOO, rnd(s, int(y), 0.8, 1.08)), stroke=True, lw=1.0)
                y += 13
        (ax, ay), (bx, by) = self.anchors['post_top'], self.anchors['post_bottom']
        if self.opts.get('gate_open', False):
            bar = ((gx + 16, ay + 14), (gx + 22, ay - 268))
        else:
            bar = ((gx - 3, ay + 6), (gx - 3, by - 6))
        cv.line([(bar[0][0] + sh[0], bar[0][1] + sh[1]), (bar[1][0] + sh[0], bar[1][1] + sh[1])], (40, 28, 24, 0.30), 13)
        _bamboo_pole(cv, bar[0], bar[1], 11, shade(DRY_BAMBOO, 1.04), nodes=54)
        for (px, py) in ((ax, ay), (bx, by)):
            cv.ellipse(px + sh[0] * 1.6, py + sh[1] * 1.6, 20, 18, fill=(40, 28, 24, 0.30))
            cv.ellipse(px, py, 18, fill=shade(DRY_BAMBOO, 0.9), stroke=True)
            cv.ellipse(px, py, 11.5, stroke=shade(DRY_BAMBOO, 0.62), lw=2)
            cv.ellipse(px + 1, py + 1, 6.5, fill=(70, 52, 40))
            cv.line([(px - 22, py), (px + 22, py)], (120, 100, 70), 2.6)        # the coir tie
        cv.glow(self.x1 - 200, 120, 1500, (255, 226, 170), 0.10)                # low sun from the yard side

    def layers(self):
        return [Layer('plate', 'bg', self._plate, 1.0)]


SETS.update({cls.name: cls for cls in (JatraGround, PavedRoad, GroundTop)})
