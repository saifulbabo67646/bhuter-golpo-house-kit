"""ep08_kit.py - sets and props added for episode 8 «আট নম্বর খাতা» (registered on import into the shared
registries; nothing shared is rewritten).  `import house.ep08_kit` in the episode (it also imports sound_ep08).

SETS
    school_puja  the `school_veranda` set dressed for Saraswati Puja, with the school's old bel tree in the yard.
                 Options: decor (paper chains between the pillars + marigold strings, default True), bel (the bel
                 tree at anchor 'bel', default True), fruits (which of the tree's bel fruits still hang: None = all),
                 modern (present day: pale blue paint, a new name board, a tube light by door 2, default False),
                 school (False = no building at all: an open field with a far village - the flashback of sixty
                 years ago; the tree stays), name (board text).
                 Anchors (besides school_veranda's): bel (1560, 652: foot of the trunk), under (1500, 676: standing
                 under the tree), stool (1610, 668: the low pidi), pandal (960, 500: the idol on the veranda in front
                 of door 2), veranda_l (600, 500), veranda_r (1300, 500).
                 `BEL_FRUITS` / `bel_fruit_pos(i)` give the world positions of the fruits on the tree.
    classroom    a village classroom at night: lime-washed wall over a green dado, a big blackboard (anchor
                 'board', chalk area x 590-1010, y 170-330), an alphabet chart, a doorway at the left onto the
                 veranda (opening), a barred window at the right (moonlight when win_glow), benches stacked at the
                 right wall, cement floor.  Width 1600.  Wall plane x -160..1760, y 30..520.
                 Anchors: board (800, 250), door (190, 520), door_in (300, 600), window (1330, 250), mats (760, 640),
                 lamp (520, 600), centre (800, 640).  Feet 560-710.
    khata_top    a top-down insert plate: red puja cloth (or a mat: ground='mat') with marigold petals.

PROPS
    pandal       the Saraswati idol in her bamboo-and-cloth pandal, seen from the lotus at her feet and the veena up:
                 the canopy frill hangs low so her face is never shown (respectful framing).  Lotus pedestal, alta
                 feet, white sari with a gold border, the swan, the veena across her lap, marigold garlands, a low
                 red-cloth stand in front.  State: modern (fairy lights), garland.  Origin = floor under the idol.
                 Stand top (where notebooks go): (0, -24) .. width 130.  w 360 h 330.
    khata_pile   a pile of exercise books on the stand: n (bright covers), yellow 0..1 (the handmade yellow book
                 tied with red thread on top), shine (it shines a little), pencil 0..1 (a new pencil laid on top).
    khata        the handmade yellow notebook in a hand: open 0..1, thread 0..1 (tied), shine.  carry upright.
    khata_open   insert: the yellow notebook open flat, seen from above, ~760 x 470, origin = centre.  State:
                 lines = list of dicts {text, reveal 0..1, strike 0..1, col}; keyable overrides r0 r1 r2 (reveal of
                 lines 0-2) and k0 k1 k2 (strike); verdict (the red «সত্য। উত্তীর্ণ।»
                 0..1), thread (0..1 lying beside), shine, own=True draws Tusi's own ruled exercise book instead
                 (her neat lines `own_lines`, each with `leave` 0..1 = the letters leaving from the left; keyable `leave`
                 0..1 = all of them in order, page one first).
    inkpot       the founder's brass inkpot (দোয়াত).        reed_pen   a reed pen (খাগের কলম): broken 0..1, tilt.
    khorom       one wooden sandal (খড়ম) in side view, toe to the right (flip=True: left); origin = sole centre.
    bel          a ripe bel fruit (origin = bottom).         pidi       a low wooden seat (পিঁড়ি).
    brass_glass  a brass tumbler of water: level 0..1.       broom      a short grass broom (ঝাঁটা), carry rigid.
    pidim        a clay oil lamp (প্রদীপ): lit.  Light.        alpona     a rice-paste lotus on the floor: done 0..1.
    cow          a village cow in side view (flashback): head 0..1 (grazing down .. up).
HELPERS
    khorom_walk(shot, path, t0, step=0.62, lift=10, sfx=True, soft_from=None) -> t_end
                 two empty wooden sandals that walk by themselves along `path` [(x, y), ...] (with the sfx).
    chalk_writer(text, x, y, h, t0, dur, rub=None) -> fn(cv, t) painter: chalk writing itself on, rubbed off.
"""
from __future__ import annotations

import math

from .gfx import clamp, ease, hash01, lerp, mix, shade
from .sets import PAD, SETS, SchoolVeranda, Y0, Y1, GRASS, ground, far
from .stage import Layer, SetBase, prop, prop_glow
from .text import put_text
from .trees import rnd, _canopy, bush, grass_tuft, tree_line, palm
from . import sound_ep08  # noqa: F401  (registers the sounds)

GOLD = (222, 176, 72)
MARIGOLD = (246, 150, 30)
MARIGOLD_Y = (250, 196, 40)
RED_CLOTH = (176, 36, 40)
YELLOW_CLOTH = (240, 196, 70)
BAMBOO = (196, 168, 110)
PAPER_OLD = (232, 208, 150)
INK = (34, 30, 44)
CHALK = (236, 236, 228)
BEL_LEAF = (86, 122, 70)

# ------------------------------------------------------------------ the bel tree

BEL_X, BEL_Y, BEL_H = 1560, 652, 620


def _bel_fruits(x, y, h, seed=8):
    out = []
    cx, cy = x - h * 0.02, y - h * 0.70
    for i in range(14):
        a = rnd(seed, i + 500, 0, 6.283)
        r = math.sqrt(rnd(seed, i + 520, 0.15, 1.0))
        out.append((cx + math.cos(a) * r * h * 0.44, cy + math.sin(a) * r * h * 0.22 + h * 0.07))
    return out


BEL_FRUITS = _bel_fruits(BEL_X, BEL_Y, BEL_H)


def bel_fruit_pos(i):
    return BEL_FRUITS[i % len(BEL_FRUITS)]


def bel_tree(cv, x=BEL_X, y=BEL_Y, h=BEL_H, seed=8, fruits=None, leaf=BEL_LEAF):
    """An old bel (wood-apple) tree: a gnarled grey trunk leaning a little, low spreading limbs, a crown of small
    trifoliate leaves and round ripe fruits.  fruits = indices still hanging (None = all)."""
    bark = (118, 104, 88)
    tw = h * 0.055
    top = (x - h * 0.03, y - h * 0.46)
    cv.poly([(x - tw * 1.9, y + 4), (x - tw * 1.0, y - h * 0.14), (top[0] - tw * 0.8, top[1]), (top[0] + tw * 0.7, top[1]),
             (x + tw * 1.1, y - h * 0.16), (x + tw * 2.1, y + 4)], fill=bark, stroke=shade(bark, 0.5), lw=2.2)
    for k in range(5):                                                       # bark furrows
        u = k / 4
        cv.line([(x - tw * 0.8 + u * tw * 1.5, y - 4), (top[0] - tw * 0.5 + u * tw * 1.1, top[1] + h * 0.05)], shade(bark, 0.72), 1.6)
    cv.ellipse(x + tw * 0.2, y - h * 0.25, tw * 0.35, tw * 0.5, fill=shade(bark, 0.6))   # a knot hole
    limbs = [(-0.42, -0.12), (-0.18, -0.30), (0.12, -0.32), (0.40, -0.10)]
    for bx, by in limbs:
        cv.limb([top, (top[0] + bx * h * 0.5, top[1] + by * h * 0.6), (top[0] + bx * h, top[1] + by * h)], tw * 0.6, bark,
                stroke=shade(bark, 0.5), lw=1.8)
    cx, cy = top[0], top[1] - h * 0.22
    _canopy(cv, cx - h * 0.18, cy + h * 0.04, h * 0.30, h * 0.22, seed + 1, leaf, 9)
    _canopy(cv, cx + h * 0.20, cy + h * 0.06, h * 0.30, h * 0.20, seed + 2, leaf, 9)
    _canopy(cv, cx, cy - h * 0.06, h * 0.36, h * 0.24, seed, leaf, 11)
    for i in range(70):                                                      # trifoliate leaf flecks
        a, r = rnd(seed, i + 600, 0, 6.283), math.sqrt(rnd(seed, i + 700))
        lx, ly = cx + math.cos(a) * r * h * 0.5, cy + math.sin(a) * r * h * 0.25
        c = shade(leaf, rnd(seed, i + 800, 0.9, 1.3))
        for k in (-1, 0, 1):
            ang = -1.57 + k * 0.7 + rnd(seed, i + 900, -0.3, 0.3)
            cv.ellipse(lx + math.cos(ang) * 6, ly + math.sin(ang) * 6, 6, 3, fill=c, rot=math.degrees(ang))
    for i, (fx, fy) in enumerate(_bel_fruits(x, y, h, seed)):
        if fruits is not None and i not in fruits:
            continue
        bel(cv, at=(fx, fy + 12))


def bel(cv, t=0.0, at=(0, 0), r=11.0, ripe=1.0, **kw):
    x, y = at
    col = mix((150, 170, 70), (214, 190, 80), ripe)
    cv.line([(x, y - 2 * r), (x + 1, y - 2 * r - 6)], (90, 76, 50), 1.6)
    cv.ellipse(x, y - r, r, r * 0.96, fill=col, stroke=True, lw=1.4)
    cv.ellipse(x - r * 0.35, y - r * 1.35, r * 0.32, r * 0.22, fill=shade(col, 1.25))


@prop('bel', w=24, h=24)
def bel_prop(cv, t=0.0, r=11.0, ripe=1.0, **kw):
    bel(cv, at=(0, 0), r=r, ripe=ripe)


# ------------------------------------------------------------------ school_puja

class SchoolPuja(SchoolVeranda):
    """school_veranda dressed for the puja, with the bel tree (see module doc)."""
    name = 'school_puja'
    anchors = dict(SchoolVeranda.anchors, bel=(BEL_X, BEL_Y), under=(1500, 676), stool=(1610, 668), pandal=(960, 500),
                   veranda_l=(600, 500), veranda_r=(1300, 500))
    BLUE = (196, 214, 214)

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        if opts.get('modern'):
            self.LIME = self.BLUE
            opts.setdefault('name', 'রামনগর প্রাথমিক বিদ্যালয়')
        if opts.get('school', True) is False:
            self.wall = None
            self.openings = ()

    def _side(self, cv, t):
        palm(cv, 60, 530, 520, self.seed + 4, sway=0, lean=0.04)
        bush(cv, 1840, 548, 70, self.seed + 3, sway=0)

    def _field(self, cv, t):
        """No school yet: open fallow field, a far village line, a path."""
        s = self.seed
        m = self.mood
        cv.rect(self.x0, self.horizon - 10, self.x1 - self.x0, Y1 - self.horizon + 20, fill=(176, 160, 104))
        for i in range(30):
            cv.line([(self.x0, self.horizon + 10 + i * 10 + i * i * 0.4), (self.x1, self.horizon + 10 + i * 10 + i * i * 0.4)],
                    (*shade((176, 160, 104), 0.9), 0.5), 1.4)
        tree_line(cv, self.x0, self.x1, self.horizon + 4, 110, far(m, (80, 110, 80), 0.5), s + 5, huts=True)
        cv.poly([(700, Y1), (900, self.horizon + 30), (940, self.horizon + 30), (1100, Y1)], fill=(196, 176, 126))
        for i in range(24):
            grass_tuft(cv, rnd(s, i + 40, self.x0, self.x1), rnd(s, i + 60, 500, 720), 30, s + i, sway=0)

    def _decor(self, cv, t):
        o = self.opts
        pill = (230, 590, 850, 1070, 1330, 1690)
        cols = [(230, 60, 60), (250, 200, 60), (70, 150, 220), (90, 180, 90), (240, 120, 40), (200, 80, 170)]
        for a, b in zip(pill[:-1], pill[1:]):                                # paper chains, sagging
            n = int((b - a) / 16)
            for k in range(n):
                u = k / max(1, n - 1)
                x = lerp(a + 17, b - 17, u)
                y = 186 + 40 * math.sin(math.pi * u)
                cv.ellipse(x, y, 7, 5, stroke=cols[k % len(cols)], lw=3.0)
            n = int((b - a) / 11)                                            # marigold string lower
            for k in range(n):
                u = k / max(1, n - 1)
                x = lerp(a + 17, b - 17, u)
                y = 214 + 22 * math.sin(math.pi * u)
                cv.ellipse(x, y, 5.5, 5.5, fill=MARIGOLD if k % 3 else MARIGOLD_Y)
        for px in pill:                                                       # mango-leaf bunting knots at the pillars
            for k in range(5):
                cv.ellipse(px - 12 + k * 6, 200 + (k % 2) * 6, 3, 9, fill=(70, 120, 60), rot=20 * (k - 2))
        if o.get('modern'):                                                   # tube light by door 2
            cv.rect(1080, 300, 90, 10, fill=(240, 244, 246), stroke=True, lw=1.4, r=4)
            cv.rect(1074, 296, 6, 18, fill=(150, 150, 150))

    def _bel(self, cv, t):
        bel_tree(cv, fruits=self.opts.get('fruits'))

    def layers(self):
        o = self.opts
        if o.get('school', True) is False:
            out = [self._sky_layer(), Layer('field', 'bg', self._field, 1.0)]
        else:
            out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.35), Layer('side', 'bg', self._side, 0.85),
                   Layer('school', 'bg', self._school, 1.0), Layer('yard', 'bg', self._yard, 1.0)]
            if o.get('decor', True):
                out.append(Layer('decor', 'bg', self._decor, 1.0))
            if o.get('lit_window', False):
                out.append(Layer('window_glow', 'glow', self._glow, 1.0, static=False))
        if o.get('bel', True):
            out.append(Layer('bel', 'bg', self._bel, 1.0))
        return out


# ------------------------------------------------------------------ classroom

class Classroom(SetBase):
    name = 'classroom'
    width = 1600
    indoor = True
    floor_y = 520
    walk = (560, 710)
    wall = (-160, 1760, 520, 30)
    DOOR = (110, 250, 160, 270)
    WIN = (1260, 180, 140, 150)
    openings = ((110, 250, 160, 270), (1260, 180, 140, 150))
    anchors = {'board': (800, 250), 'door': (190, 520), 'door_in': (300, 600), 'window': (1330, 255), 'mats': (760, 640),
               'lamp': (520, 600), 'centre': (800, 640)}
    LIME = (226, 214, 176)
    DADO = (86, 128, 108)

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _room(self, cv, t):
        s = self.seed
        f = self.floor_y
        cv.rect(self.x0, Y0, self.x1 - self.x0, f - Y0, fill=self.LIME)
        for i in range(30):                                                    # damp, patchy whitewash
            cv.ellipse(rnd(s, i, self.x0, self.x1), rnd(s, i + 50, 40, f - 60), rnd(s, i + 100, 40, 140), rnd(s, i + 150, 16, 50),
                       fill=(*shade(self.LIME, rnd(s, i + 200, 0.86, 1.06)), 0.35))
        cv.rect(self.x0, 400, self.x1 - self.x0, f - 400, fill=self.DADO)
        cv.line([(self.x0, 400), (self.x1, 400)], shade(self.DADO, 0.7), 3)
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=(150, 120, 104))     # red-oxide cement floor
        for i in range(10):
            cv.line([(self.x0, f + 12 + i * i * 2.6), (self.x1, f + 12 + i * i * 2.6)], (*shade((150, 120, 104), 0.9), 0.5), 1.2)
        cv.line([(self.x0, f), (self.x1, f)], (60, 46, 40), 2.5)
        # door opening onto the veranda (night outside is drawn by the opening rules: dark blue)
        x, y, w, h = self.DOOR
        cv.rect(x - 12, y - 12, w + 24, h + 12, fill=(74, 110, 92), stroke=True, lw=2)
        cv.rect(x, y, w, h, fill=(30, 36, 58))
        cv.rect(x + 8, y + 150, w - 16, 6, fill=(60, 66, 90))                   # veranda edge outside
        cv.rect(x - 30, y, 22, h, fill=(74, 120, 98), stroke=True, lw=1.6)        # the leaf folded back
        # window
        x, y, w, h = self.WIN
        cv.rect(x - 10, y - 10, w + 20, h + 20, fill=(74, 110, 92), stroke=True, lw=2)
        cv.rect(x, y, w, h, fill=(26, 32, 56))
        for k in range(1, 5):
            cv.line([(x + w * k / 5, y), (x + w * k / 5, y + h)], (40, 40, 44), 4, cap='butt')
        # blackboard
        bx, by = self.anchors['board']
        cv.rect(bx - 236, by - 96, 472, 192, fill=(118, 80, 52), stroke=True, lw=2.4, r=3)
        cv.rect(bx - 222, by - 84, 444, 168, fill=(40, 52, 46))
        for i in range(9):                                                      # old chalk smudge
            cv.ellipse(bx + rnd(s, i + 300, -190, 190), by + rnd(s, i + 310, -60, 60), rnd(s, i + 320, 30, 80), rnd(s, i + 330, 10, 24),
                       fill=(200, 210, 200, 0.06))
        cv.rect(bx - 236, by + 96, 472, 10, fill=(96, 64, 42), stroke=True, lw=1.6)
        cv.rect(bx + 150, by + 88, 40, 10, fill=(170, 150, 120), stroke=True, lw=1.2)      # duster
        cv.rect(bx + 120, by + 92, 14, 5, fill=CHALK)
        put_text(cv, 'সরস্বতী পূজা', bx - 120, by - 62, 20, fill=(200, 206, 196), alpha=0.5)
        # alphabet chart
        cx = 300
        cv.rect(cx - 70, 110, 140, 170, fill=(240, 232, 200), stroke=True, lw=1.8)
        letters = ['অ', 'আ', 'ই', 'ঈ', 'উ', 'ঊ', 'ঋ', 'এ', 'ঐ', 'ও', 'ঔ', 'ক']
        for k, L in enumerate(letters):
            put_text(cv, L, cx - 44 + (k % 3) * 44, 136 + (k // 3) * 38, 26, fill=((180, 50, 40), (40, 80, 150), (40, 120, 60))[k % 3])
        # stacked benches at the right
        for k in range(3):
            y0 = f + 10 - k * 34
            cv.rect(1430 + k * 6, y0 - 22, 230, 18, fill=shade((128, 88, 56), 1 - 0.06 * k), stroke=True, lw=1.8)
            for lx in (1444, 1630):
                cv.rect(lx + k * 6, y0 - 4, 10, 30 if k == 0 else 14, fill=(96, 64, 42), stroke=True, lw=1.4)
        cv.rect(1000, 100, 120, 70, fill=(230, 222, 196), stroke=True, lw=1.6)   # a framed notice
        for k in range(4):
            cv.line([(1012, 116 + k * 13), (1100 - (k % 2) * 30, 116 + k * 13)], (90, 90, 100), 1.6)

    def _win_glow(self, cv, t):
        if not self.opts.get('win_glow', False):
            return
        x, y, w, h = self.WIN
        cv.glow(x + w / 2, y + h / 2, 120, (150, 180, 230), 0.25)

    def layers(self):
        return [Layer('room', 'bg', self._room, 1.0), Layer('win', 'glow', self._win_glow, 1.0)]


class KhataTop(SetBase):
    name = 'khata_top'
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
        s = self.seed
        if self.opts.get('ground', 'cloth') == 'mat':
            cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=(196, 166, 104))
            for i in range(60):
                cv.line([(self.x0, Y0 + i * 16), (self.x1, Y0 + i * 16)], (170, 140, 84), 2)
            return
        cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=RED_CLOTH)
        for i in range(16):                                                     # cloth folds
            cv.line([(self.x0 + i * 110 + 30, Y0), (self.x0 + i * 110 - 30, Y1)], (*shade(RED_CLOTH, 0.85), 0.5), 18)
        cv.rect(self.x0, Y1 - 70, self.x1 - self.x0, 16, fill=GOLD)
        for i in range(40):                                                     # petals
            x, y = rnd(s, i, self.x0, self.x1), rnd(s, i + 50, Y0, Y1)
            if 230 < x < 1050 and 90 < y < 630:
                continue
            cv.ellipse(x, y, 9, 6, fill=MARIGOLD if i % 2 else MARIGOLD_Y, rot=rnd(s, i + 90, 0, 180))

    def layers(self):
        return [Layer('plate', 'bg', self._plate, 1.0)]


SETS.update({SchoolPuja.name: SchoolPuja, Classroom.name: Classroom, KhataTop.name: KhataTop})

# ------------------------------------------------------------------ props: the pandal and the idol


def _garland(cv, pts, r=5.0, n=None):
    """A marigold garland along a polyline."""
    segs = list(zip(pts[:-1], pts[1:]))
    for (x0, y0), (x1, y1) in segs:
        L = math.hypot(x1 - x0, y1 - y0)
        k = max(2, int(L / (r * 1.6)))
        for i in range(k):
            u = i / k
            cv.ellipse(lerp(x0, x1, u), lerp(y0, y1, u), r, r, fill=MARIGOLD if i % 3 else MARIGOLD_Y)


@prop('pandal', w=360, h=330)
def pandal(cv, t=0.0, modern=0.0, garland=1.0, **kw):
    # bamboo frame and backdrop drape
    cv.rect(-170, -320, 340, 300, fill=YELLOW_CLOTH)
    for k in range(9):                                                        # pleats
        x = -170 + k * 42.5
        cv.line([(x, -318), (x + 6, -22)], shade(YELLOW_CLOTH, 0.82), 6)
    cv.rect(-170, -320, 340, 300, stroke=True, lw=2)
    for sx in (-178, 178):
        cv.limb([(sx, 0), (sx, -330)], 9, BAMBOO, lw=1.6)
        for ny in (-90, -190, -290):
            cv.line([(sx - 5, ny), (sx + 5, ny)], shade(BAMBOO, 0.7), 2)
    # dais
    cv.rect(-120, -46, 240, 26, fill=(214, 200, 176), stroke=True, lw=1.8)
    cv.rect(-112, -40, 224, 6, fill=GOLD)
    # pedestal lotus
    pink = (240, 160, 170)
    for k in range(9):
        a = math.radians(-160 + k * 17.5)
        px, py = math.cos(a) * 62, -48 + math.sin(a) * 10
        cv.ellipse(px, py - 10, 14, 22, fill=shade(pink, 0.95 + 0.06 * (k % 2)), stroke=True, lw=1.4, rot=math.degrees(a) + 90)
    cv.ellipse(0, -58, 64, 12, fill=(250, 210, 210), stroke=True, lw=1.4)
    # the goddess seated on the lotus: the folded leg across the seat, the right foot hanging down onto a small
    # lotus, the veena held across the body; the canopy frill hangs over her shoulders (her face is never shown)
    skin = (250, 238, 224)
    sari = (252, 250, 244)
    blouse = (196, 58, 52)
    ALTA = (204, 36, 48)
    # hanging leg (sari falls to the ankle) and the foot on a small lotus
    cv.ellipse(36, -60, 26, 7, fill=(246, 176, 186), stroke=True, lw=1.2)
    cv.poly([(4, -146), (74, -146), (62, -78), (16, -78)], fill=sari, stroke=True, lw=1.6)
    for k in range(4):
        cv.line([(20 + k * 14, -140), (24 + k * 11, -82)], shade(sari, 0.86), 1.6)
    cv.line([(16, -80), (62, -80)], GOLD, 5)
    cv.blob([(20, -64), (24, -76), (50, -76), (60, -66), (52, -60), (24, -60)], fill=skin, stroke=True, lw=1.3)
    cv.line([(22, -63), (58, -64)], ALTA, 2.2)
    cv.ellipse(54, -66, 3, 2.4, fill=ALTA)
    cv.line([(24, -78), (50, -78)], GOLD, 2.2)                                   # anklet
    # the folded leg / lap: a wide sari mass across the seat
    cv.blob([(-92, -96), (-98, -132), (-70, -160), (40, -164), (86, -150), (90, -120), (60, -100), (-40, -92)],
            fill=sari, stroke=True, lw=1.8)
    for k in range(6):
        cv.line([(-80 + k * 26, -100), (-66 + k * 22, -150)], shade(sari, 0.86), 1.6)
    cv.line([(-94, -100), (-40, -94), (60, -102), (88, -120)], GOLD, 5, smooth=True)
    cv.blob([(-96, -104), (-104, -112), (-84, -118), (-76, -108)], fill=skin, stroke=True, lw=1.2)   # folded foot
    cv.line([(-100, -106), (-80, -112)], ALTA, 1.8)
    # torso: waist to chest, the sari's pallu over the left shoulder
    cv.blob([(-44, -160), (-50, -214), (-54, -262), (54, -262), (50, -214), (44, -160)], fill=skin, stroke=True, lw=1.6)
    cv.blob([(-50, -214), (-54, -262), (54, -262), (50, -214)], fill=blouse, stroke=True, lw=1.4)
    cv.poly([(30, -160), (48, -166), (-30, -262), (-56, -262)], fill=sari, stroke=True, lw=1.4)
    cv.line([(-56, -262), (30, -160)], GOLD, 3)
    cv.arc(0, -262, 30, 20, 20, 160, GOLD, 3)                                    # necklace
    cv.ellipse(0, -243, 5, 6, fill=GOLD, stroke=True, lw=1.0)
    # the veena: big gourd by her right knee, the neck rising across her to the upper left under the frill
    wood = (150, 92, 52)
    cv.limb([(96, -140), (-136, -300)], 12, wood, lw=1.8)
    for k in range(8):
        u = 0.22 + k * 0.09
        x_, y_ = lerp(96, -136, u), lerp(-140, -300, u)
        cv.line([(x_ - 5, y_ + 7), (x_ + 5, y_ - 7)], GOLD, 1.8)
    for k in range(3):
        cv.line([(98, -137 + k * 3), (-136, -298 + k * 3)], (244, 236, 210), 0.7)
    cv.ellipse(100, -132, 36, 30, fill=wood, stroke=True, lw=1.8)
    cv.ellipse(100, -132, 25, 20, stroke=GOLD, lw=2)
    cv.ellipse(100, -132, 8, 6, fill=GOLD)
    # arms: right forearm down across the lap to pluck; left hand up on the neck
    cv.limb([(58, -250), (70, -200), (34, -164)], 13, skin, lw=1.4)
    cv.ellipse(30, -160, 11, 8, fill=skin, stroke=True, lw=1.2, rot=-20)
    cv.line([(62, -196), (74, -204)], GOLD, 4)                                   # bangle
    cv.limb([(-56, -250), (-80, -214), (-60, -232)], 13, skin, lw=1.4)
    cv.ellipse(-58, -234, 11, 8, fill=skin, stroke=True, lw=1.2, rot=-40)
    cv.line([(-78, -218), (-86, -230)], GOLD, 4)
    # garland from the shoulders over the chest
    if garland > 0:
        _garland(cv, [(-46, -262), (-30, -200), (0, -178), (30, -200), (46, -262)], r=5)
    # canopy frill: hangs low over her shoulders (her face is never shown)
    cv.rect(-182, -340, 364, 84, fill=RED_CLOTH, stroke=True, lw=2)
    for k in range(12):
        x = -182 + k * 30.3
        cv.blob([(x, -258), (x + 15, -232), (x + 30.3, -258)], fill=RED_CLOTH, stroke=True, lw=1.4)
        cv.ellipse(x + 15, -236, 3, 3, fill=GOLD)
    cv.rect(-182, -330, 364, 8, fill=GOLD)
    cv.rect(-182, -268, 364, 6, fill=GOLD)
    for k in range(6):
        cv.ellipse(-150 + k * 60, -298, 12, 12, stroke=GOLD, lw=2.4)
        cv.ellipse(-150 + k * 60, -298, 4, 4, fill=GOLD)
    if garland > 0:
        for sx in (-178, 178):
            _garland(cv, [(sx, -258), (sx * 0.95, -180), (sx, -110)], r=6)
    if modern > 0:
        for k in range(24):
            x = -182 + k * 15.8
            cv.ellipse(x, -344 + 6 * math.sin(k), 3, 3, fill=((255, 80, 80), (80, 200, 255), (255, 220, 80))[k % 3])
    # the low stand for the notebooks (red cloth)
    cv.rect(-80, -28, 160, 22, fill=RED_CLOTH, stroke=True, lw=1.6)
    cv.rect(-80, -10, 160, 6, fill=GOLD)
    for lx in (-72, 64):
        cv.rect(lx, -6, 8, 6, fill=(110, 70, 44))
    # fruit plate and a brass lamp on the floor
    cv.ellipse(-130, -6, 30, 7, fill=(196, 160, 80), stroke=True, lw=1.4)
    for k in range(5):
        cv.ellipse(-146 + k * 8, -12 - (k % 2) * 4, 5, 5, fill=(206, 120, 60) if k % 2 else (150, 170, 70), stroke=True, lw=1.0)


@prop_glow('pandal')
def pandal_glow(cv, t=0.0, modern=0.0, **kw):
    if modern > 0:
        for k in range(24):
            x = -182 + k * 15.8
            cv.glow(x, -344 + 6 * math.sin(k), 8, ((255, 80, 80), (80, 200, 255), (255, 220, 80))[k % 3], 0.5 * modern)


BOOK_COLS = [(60, 110, 170), (190, 60, 60), (70, 140, 80), (220, 150, 40), (120, 70, 150), (40, 150, 160), (200, 90, 130),
             (90, 90, 160), (160, 110, 60)]


@prop('khata_pile', w=120, h=70)
def khata_pile(cv, t=0.0, n=7, yellow=0.0, shine=0.0, pencil=0.0, seed=3, **kw):
    y = 0.0
    for i in range(int(n)):
        dx = (hash01(i, seed) - 0.5) * 16
        rot = (hash01(i, seed + 4) - 0.5) * 5
        c = BOOK_COLS[i % len(BOOK_COLS)]
        with cv.at(dx, y, rot):
            cv.rect(-50, -7, 100, 7, fill=(238, 232, 214), stroke=True, lw=1.0)
            cv.rect(-52, -8.5, 104, 2.5, fill=c)
            cv.rect(-52, -1.5, 104, 1.8, fill=shade(c, 0.8))
            cv.rect(-52, -8.5, 6, 8.5, fill=shade(c, 0.7))
        y -= 8.5
    if yellow > 0.01:
        with cv.group(clamp(yellow)):
            with cv.at(4, y, -3):
                cv.rect(-46, -10, 92, 10, fill=(220, 196, 130), stroke=True, lw=1.2)
                for k in range(4):
                    cv.line([(-44, -3 - k * 2), (44, -3 - k * 2)], (200, 176, 110), 0.8)
                cv.rect(-48, -12, 96, 3, fill=(208, 170, 90), stroke=True, lw=1.0)
                cv.line([(-10, -12), (-14, 0)], (200, 30, 40), 2.4)
                cv.line([(-48, -6), (48, -7)], (200, 30, 40), 2.0)
                cv.line([(-10, -12), (-24, -18), (-30, -14)], (200, 30, 40), 1.6)
        y -= 12
    if pencil > 0.01:
        with cv.group(clamp(pencil)):
            cv.limb([(-30, y - 2), (34, y - 4)], 4, (236, 196, 60), lw=1.0)
            cv.poly([(34, y - 6), (42, y - 4), (34, y - 2)], fill=(230, 200, 160), stroke=True, lw=0.8)


@prop_glow('khata_pile')
def khata_pile_glow(cv, t=0.0, n=7, yellow=0.0, shine=0.0, **kw):
    if shine > 0.01 and yellow > 0.01:
        y = -8.5 * int(n) - 6
        cv.glow(4, y, 70, (255, 226, 150), 0.45 * shine * yellow * (0.85 + 0.15 * math.sin(t * 2.3)))


@prop('khata', w=46, h=60, grip=(0, 0), carry='upright', arm='chest')
def khata(cv, t=0.0, open=0.0, thread=1.0, shine=0.0, **kw):
    """The handmade yellow notebook held in a hand (origin = middle of the lower edge)."""
    o = clamp(open)
    paper = PAPER_OLD
    cover = (206, 170, 92)
    if o < 0.15:
        cv.rect(-21, -55, 41, 54, fill=paper, stroke=True, lw=1.2)
        cv.rect(-22, -56, 42, 56, fill=cover, stroke=True, lw=1.6, r=2)
        for k in range(5):
            cv.line([(-18, -48 + k * 10), (16, -47 + k * 10)], shade(cover, 0.88), 1.0)
        if thread > 0.01:
            with cv.group(clamp(thread)):
                cv.line([(-22, -28), (20, -28)], (200, 30, 40), 2.2)
                cv.line([(0, -56), (0, 0)], (200, 30, 40), 2.2)
                cv.line([(0, -28), (8, -20), (14, -14)], (200, 30, 40), 1.6)
        return
    xs = lerp(-22, 0, o)
    wl = 40 * o
    cv.poly([(xs - wl, -55), (xs, -56), (xs + 40, -55), (xs + 40, 0), (xs, 1), (xs - wl, 0)], fill=cover, stroke=True, lw=1.4)
    for sg, wd in ((-1, wl), (1, 40)):
        cv.poly([(xs, -54), (xs + sg * (wd - 2), -53), (xs + sg * (wd - 2), -2), (xs, -1)], fill=paper, stroke=shade(paper, 0.6), lw=1.0)
        if wd > 10:
            for i in range(3):
                y = -46 + i * 9
                cv.line([(xs + sg * 5, y), (xs + sg * (wd - 8), y)], INK, 1.3, dash=[3, 1.8])


@prop_glow('khata')
def khata_glow(cv, t=0.0, shine=0.0, **kw):
    if shine > 0.01:
        cv.glow(0, -28, 60, (255, 226, 150), 0.5 * shine * (0.85 + 0.15 * math.sin(t * 2.3)))


@prop('khata_open', w=760, h=470)
def khata_open(cv, t=0.0, lines=(), verdict=0.0, thread=1.0, own=False, own_lines=(), shine=0.0, r0=None, r1=None, r2=None,
               k0=None, k1=None, k2=None, leave=None, **kw):
    """Top view of an open notebook, origin = centre of the spine.  See module doc."""
    W, H = 400, 236
    if own:
        paper = (244, 242, 232)
        cv.rect(-W - 8, -H - 6, 2 * W + 16, 2 * H + 12, fill=(60, 110, 170), stroke=True, lw=2, r=6)
        for sg in (-1, 1):
            cv.rect(min(0, sg * W), -H, W, 2 * H, fill=paper, stroke=shade(paper, 0.7), lw=1.4)
            for i in range(12):
                y = -H + 50 + i * 34
                cv.line([(min(0, sg * W) + 10, y), (min(0, sg * W) + W - 10, y)], (150, 176, 214), 1.2)
            cv.line([(min(0, sg * W) + 50, -H), (min(0, sg * W) + 50, H)], (220, 120, 130), 1.2)
        for i, ln in enumerate(own_lines):
            side = -1 if i < 6 else 1
            j = i % 6
            x0 = (-W if side < 0 else 0) + 62
            y = -H + 50 + j * 68 - 8
            text = ln.get('text', '')
            lv = clamp(ln.get('leave', 0.0)) if leave is None else clamp(leave * len(own_lines) - i)
            if lv >= 0.999:
                continue
            with cv.clip(rect=(x0 + (W - 80) * lv, y - 30, W, 44)):
                put_text(cv, text, x0, y - 8, 30, fill=(30, 40, 90), anchor='l', bold=False)
        cv.line([(0, -H), (0, H)], (150, 150, 150), 3)
        return
    paper = PAPER_OLD
    cv.rect(-W - 14, -H - 10, 2 * W + 28, 2 * H + 20, fill=(196, 160, 84), stroke=True, lw=2, r=4)
    for sg in (-1, 1):
        x0 = min(0, sg * W)
        cv.rect(x0, -H, W, 2 * H, fill=paper, stroke=shade(paper, 0.7), lw=1.4)
        for i in range(40):                                                    # hand-made paper fibres
            fx = x0 + hash01(i, 31 + sg) * W
            fy = -H + hash01(i, 57 + sg) * 2 * H
            cv.line([(fx, fy), (fx + 12, fy + 3)], (*shade(paper, 0.9), 0.6), 1.2)
    cv.rect(-W, -H, W, 2 * H, fill=(160, 120, 40, 0.06))
    cv.line([(0, -H), (0, H)], shade(paper, 0.6), 3)
    if thread > 0.01:
        with cv.group(clamp(thread)):
            cv.line([(0, -H - 10), (6, -H - 40), (40, -H - 52)], (200, 30, 40), 3, smooth=True)
    # the old hand on the right page: «টুসি:» heading lines, numbered
    for i, ln in enumerate(lines):
        rv = clamp(ln.get('reveal', 1.0) if (r0, r1, r2)[min(i, 2)] is None else (r0, r1, r2)[min(i, 2)])
        if rv <= 0.001:
            continue
        y = -H + 70 + i * 92
        x0 = 30
        col = ln.get('col', INK)
        with cv.clip(rect=(x0 - 10, y - 50, (W - 30) * rv + 10, 80)):
            put_text(cv, ln.get('text', ''), x0, y, 31, fill=col, anchor='l', bold=False, serif=True)
        st = clamp(ln.get('strike', 0.0) if (k0, k1, k2)[min(i, 2)] is None else (k0, k1, k2)[min(i, 2)])
        if st > 0.001:
            cv.line([(x0 - 6, y + 2), (x0 - 6 + (W - 50) * st, y - 2)], (200, 30, 40), 4)
    if verdict > 0.001:
        with cv.clip(rect=(20, -H + 330, (W - 30) * clamp(verdict), 100)):
            put_text(cv, 'সত্য। উত্তীর্ণ।', 40, -H + 372, 44, fill=(196, 30, 40), anchor='l', bold=True, serif=True)
    # the left page: a faded old register, many names in the same hand, all struck through
    for i in range(7):
        y = -H + 50 + i * 58
        cv.line([(-W + 30, y), (-W + 30 + 220 + 60 * hash01(i, 5), y)], (*INK, 0.35), 2.2, dash=[9, 4])
        cv.line([(-W + 26, y - 2), (-W + 40 + 220 + 60 * hash01(i, 5), y - 4)], (200, 60, 60, 0.45), 2)


@prop_glow('khata_open')
def khata_open_glow(cv, t=0.0, shine=0.0, **kw):
    if shine > 0.01:
        cv.glow(0, 0, 420, (255, 230, 170), 0.18 * shine)


@prop('inkpot', w=40, h=34)
def inkpot(cv, t=0.0, **kw):
    br = (206, 160, 70)
    cv.blob([(-18, 0), (-21, -14), (-12, -24), (12, -24), (21, -14), (18, 0)], fill=br, stroke=True, lw=1.6)
    cv.ellipse(0, -24, 10, 3.5, fill=shade(br, 0.7), stroke=True, lw=1.2)
    cv.ellipse(0, -25, 5, 2, fill=(20, 18, 30))
    cv.line([(-16, -12), (16, -12)], shade(br, 0.75), 1.4)
    cv.ellipse(-8, -17, 4, 2.5, fill=shade(br, 1.35))
    cv.ellipse(0, 0, 22, 4, fill=(*shade(br, 0.6), 0.5))


@prop('reed_pen', w=110, h=12, grip=(-10, 0), carry='rigid', hand='pinch')
def reed_pen(cv, t=0.0, broken=0.0, fresh=0.0, tilt=0.0, **kw):
    """A reed pen lying (origin = middle); broken: the two halves apart, splintered ends."""
    col = mix((196, 160, 96), (150, 176, 96), clamp(fresh))
    with cv.at(0, -3, tilt):
        if broken < 0.5:
            cv.limb([(-52, 0), (44, 0)], 4.5, col, lw=1.0)
            cv.poly([(44, -2.2), (56, 0), (44, 2.2)], fill=shade(col, 0.8), stroke=True, lw=0.8)
            cv.line([(48, 0), (55, 0)], (30, 30, 30), 0.8)
            for k in (-30, -2, 26):
                cv.line([(k, -2.2), (k, 2.2)], shade(col, 0.7), 1.2)
        else:
            d = 10 * broken
            cv.limb([(-52 - d, 2), (-4 - d, 0)], 4.5, col, lw=1.0)
            cv.poly([(-4 - d, -2.5), (0 - d, -1), (-3 - d, 0.5), (1 - d, 2.4)], fill=col, stroke=True, lw=0.8)
            cv.limb([(4 + d, 0), (44 + d, -3)], 4.5, col, lw=1.0)
            cv.poly([(44 + d, -5.2), (56 + d, -3), (44 + d, -0.8)], fill=shade(col, 0.8), stroke=True, lw=0.8)


@prop('khorom', w=40, h=14)
def khorom(cv, t=0.0, flip=False, **kw):
    sg = -1 if flip else 1
    wood = (150, 104, 62)
    cv.poly([(-18 * sg, 0), (-19 * sg, -6), (18 * sg, -7), (20 * sg, -2), (17 * sg, 0)], fill=wood, stroke=True, lw=1.4)
    cv.rect(-14 * sg - 3, -2, 6, 3, fill=shade(wood, 0.7)) if False else None
    cv.limb([(9 * sg, -7), (9 * sg, -16)], 3.5, shade(wood, 0.85), lw=1.0)       # the peg
    cv.ellipse(9 * sg, -17, 4, 3, fill=shade(wood, 1.15), stroke=True, lw=1.0)
    cv.line([(-16 * sg, -4), (16 * sg, -5)], shade(wood, 1.2), 1.0)


@prop('pidi', w=70, h=16)
def pidi(cv, t=0.0, **kw):
    wood = (156, 100, 56)
    cv.poly([(-36, -10), (36, -10), (32, -16), (-32, -16)], fill=shade(wood, 1.12), stroke=True, lw=1.4)
    cv.rect(-36, -10, 72, 6, fill=wood, stroke=True, lw=1.4)
    for x in (-30, 26):
        cv.rect(x, -4, 4, 4, fill=shade(wood, 0.7))
    for k in range(4):
        cv.ellipse(-24 + k * 16, -7, 3, 1.6, fill=shade(wood, 0.75))


@prop('brass_glass', w=16, h=22, grip=(0, -9), carry='upright', arm='chest')
def brass_glass(cv, t=0.0, level=0.85, **kw):
    br = (210, 166, 74)
    cv.poly([(-7.5, -21), (7.5, -21), (5.5, 0), (-5.5, 0)], fill=br, stroke=True, lw=1.4)
    cv.ellipse(0, -21, 7.5, 2.4, fill=(150, 176, 190) if level > 0.1 else shade(br, 0.6), stroke=True, lw=1.2)
    cv.line([(-5, -15), (-4, -3)], shade(br, 1.35), 1.6)


@prop('broom', w=16, h=90, grip=(0, -80), carry='rigid', arm='hang')
def broom(cv, t=0.0, **kw):
    straw = (206, 180, 110)
    cv.limb([(0, -88), (0, -50)], 5, (150, 110, 70), lw=1.0)
    for k in range(9):
        cv.line([(0, -52), (-12 + k * 3, 0)], shade(straw, 0.9 + 0.03 * k), 1.6)
    cv.line([(-3, -50), (3, -50)], (180, 40, 40), 3)


@prop('pidim', w=24, h=20, light={'dx': 0, 'dy': -18, 'color': (1.12, 0.70, 0.34), 'radius': 200, 'flicker': 1.6})
def pidim(cv, t=0.0, lit=1.0, seed=0, **kw):
    clay = (176, 104, 66)
    cv.blob([(-12, -6), (-10, 0), (10, 0), (14, -6), (18, -9), (12, -9)], fill=clay, stroke=True, lw=1.3)
    cv.ellipse(0, -7, 12, 3, fill=shade(clay, 0.7), stroke=True, lw=1.0)
    if lit > 0.05:
        from .props import _flame
        _flame(cv, 15, -10, 13 * clamp(lit), t, seed)


@prop_glow('pidim')
def pidim_glow(cv, t=0.0, lit=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    from .props import _flame, FLAME_CORE
    from .gfx import flicker
    _flame(cv, 15, -10, 14 * clamp(lit), t, seed, col=(255, 200, 110), core=FLAME_CORE)
    cv.glow(15, -18, 30, (255, 170, 80), 0.6 * clamp(lit) * flicker(t, seed, 1.6))


@prop('alpona', w=200, h=60)
def alpona(cv, t=0.0, done=1.0, petals=8, **kw):
    """A rice-paste lotus on the floor in shallow perspective (origin = its centre); petals drawn in one by one."""
    w = (248, 246, 236)
    n = int(petals)
    shown = done * (n + 1)
    with cv.at(0, 0, 0, 1.0, 0.32):
        for k in range(n):
            u = clamp(shown - k)
            if u <= 0:
                continue
            a = math.radians(k * 360 / n - 90)
            with cv.at(math.cos(a) * 50, math.sin(a) * 50, math.degrees(a) + 90):
                with cv.group(u):
                    cv.blob([(0, 22), (-16, 0), (0, -30), (16, 0)], stroke=w, lw=4)
                    cv.line([(0, 18), (0, -22)], w, 2)
        if shown > n:
            cv.ellipse(0, 0, 26, 26, stroke=w, lw=4)
            cv.ellipse(0, 0, 10, 10, fill=w)
            for k in range(24):
                a = math.radians(k * 15)
                cv.ellipse(math.cos(a) * 92, math.sin(a) * 92, 3.2, 3.2, fill=w)


@prop('cow', w=150, h=100)
def cow(cv, t=0.0, head=0.0, col=(226, 216, 196), **kw):
    """A village cow, side view facing right."""
    leg = shade(col, 0.85)
    for x in (-50, -36, 34, 48):
        cv.limb([(x, -44), (x + 2, -2)], 7, leg, lw=1.3)
        cv.rect(x - 3, -4, 9, 4, fill=(60, 50, 44))
    cv.blob([(-64, -44), (-66, -76), (-40, -90), (40, -92), (60, -76), (58, -44), (0, -40)], fill=col, stroke=True, lw=1.6)
    cv.line([(-66, -74), (-78, -50), (-76, -30)], col, 4)
    hy = lerp(-60, -96, clamp(head))
    hx = 82
    cv.limb([(52, -78), (hx - 6, hy)], 20, col, lw=1.4)
    cv.blob([(hx - 12, hy - 12), (hx + 22, hy - 6), (hx + 24, hy + 8), (hx - 8, hy + 10)], fill=col, stroke=True, lw=1.4)
    cv.line([(hx - 6, hy - 12), (hx - 2, hy - 24)], (220, 210, 180), 3)
    cv.line([(hx + 4, hy - 12), (hx + 10, hy - 24)], (220, 210, 180), 3)
    cv.ellipse(hx + 6, hy - 2, 2, 2, fill=(20, 20, 20))
    cv.blob([(-10, -88), (10, -98), (20, -88)], fill=shade(col, 1.05))


# ------------------------------------------------------------------ helpers

def khorom_walk(shot, path, t0, step=0.62, lift=10.0, sfx=True, soft_from=None, gain_db=-4, scale=1.0, alpha=1.0):
    """Two empty wooden sandals walking along `path` (a list of world points; the sandals alternate).  Each step:
    the moving sandal rises `lift` px, travels and lands on the beat (khorom sfx on every landing; soft (earth)
    from step index soft_from on).  Returns (props, t_end)."""
    pts = []
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(L / 34))
        for k in range(n):
            pts.append((lerp(x0, x1, k / n), lerp(y0, y1, k / n)))
    pts.append(path[-1])
    dirx = 1 if path[-1][0] >= path[0][0] else -1
    off = 7
    left = shot.prop('khorom', pts[0][0], pts[0][1] - off, flip=dirx < 0, s=scale)
    right = shot.prop('khorom', pts[0][0] + 14 * dirx, pts[0][1] + off, flip=dirx < 0, s=scale)
    feet = [left, right]
    t = t0
    for i, (x, y) in enumerate(pts[1:]):
        f = feet[i % 2]
        dy = -off if i % 2 == 0 else off
        tx, ty = x + (14 * dirx if i % 2 else 0), y + dy
        f.move_to(tx, ty - lift, at=t, dur=step * 0.45)
        f.move_to(tx, ty, at=t + step * 0.45, dur=step * 0.25)
        if sfx:
            soft = 1.0 if (soft_from is not None and i >= soft_from) else 0.0
            shot.sfx('khorom', at=t + step * 0.7, n=1, soft=soft, gain_db=gain_db + (-4 if soft else 0))
        t += step
    return feet, t


def chalk_writer(text, x, y, h, t0, dur, rub=None, col=CHALK):
    """A painter fn(cv, t): `text` written on in chalk from left to right over [t0, t0+dur]; rub=(t, dur) wipes it."""
    def paint(cv, t):
        u = clamp((t - t0) / dur)
        if u <= 0:
            return
        a = 1.0
        if rub is not None:
            a = 1.0 - clamp((t - rub[0]) / rub[1])
            if a <= 0:
                return
        w = h * 1.2
        with cv.clip(rect=(x - w / 2, y - h, w * u, 2 * h)):
            put_text(cv, text, x, y, h, fill=col, alpha=0.92 * a, bold=False)
    return paint


@prop('jhola', w=50, h=60, grip=(0, -60), carry='hang', arm='hang')
def jhola(cv, t=0.0, col=(70, 110, 140), **kw):
    """A cloth school bag (ঝোলা) with a long strap; origin = bottom middle, grip = top of the strap."""
    cv.line([(-16, -34), (0, -60), (16, -34)], shade(col, 0.8), 3)
    cv.blob([(-20, -34), (20, -34), (22, -4), (16, 0), (-16, 0), (-22, -4)], fill=col, stroke=True, lw=1.5)
    cv.rect(-20, -34, 40, 12, fill=shade(col, 0.85), stroke=True, lw=1.2)
    cv.line([(-14, -14), (14, -14)], (230, 200, 90), 2)
