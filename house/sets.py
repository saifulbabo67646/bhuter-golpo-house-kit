"""sets.py - parametric sets (locations) for 1990s rural West Bengal, as parallax layers.

    from house.sets import make_set, TinRoom
    room = make_set('tin_room', mood='night', door='left')
    room.anchor('mat')            # -> (x, y) where the mat goes
    for layer in room.layers(): ...   # the renderer does this

Every set is a `stage.SetBase`: it is painted in daylight colours and the renderer applies the
mood (see stage.py).  Sets expose

    width, indoor, floor_y, walk (y range for feet), wall (x0, x1, y_base, y_top) or None,
    openings (windows / open doorways of the wall: no shadow is painted in them), optionally
    walls ([stage.Wall]) and ground (where ground shadows may fall),
    anchors {name: (x, y)}  - named spots for props, entrances, lamps, ghosts ...

Sets:  tin_room, mud_house, courtyard, pond_ghat, bamboo_grove, village_lane, paddy_field,
       railway_platform, school_veranda   (registry: SETS, factory: make_set)

Building blocks that episodes may reuse for their own sets: paint_sky, ground,
hut, hut_geom, haystack, fence, lit, far (plus everything in trees.py).
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import cairo

from . import trees
from .gfx import mix, shade, W
from .stage import Layer, SetBase, Wall
from .text import put_text
from .trees import rnd

PAD = 160                    # horizontal overdraw beyond [0, width]
Y0, Y1 = -90, 810            # vertical overdraw

MUD = (196, 150, 104)
MUD_DARK = (164, 120, 84)
THATCH = (196, 160, 92)
THATCH_DARK = (150, 116, 62)
EARTH = (176, 130, 90)
FLOOR = (152, 94, 64)
WOOD = (126, 86, 54)
WOOD_DARK = (96, 60, 40)
TIN = (170, 150, 128)
BRICK = (178, 98, 72)
GRASS = (112, 146, 84)
WATER = (92, 128, 156)
DRY_BAMBOO = (192, 170, 112)
LAMP = (255, 196, 110)       # emissive lamp / window colour

# ------------------------------------------------------------------ mood helpers

def lit(m, col):
    """A daylight colour as it looks under the mood's outdoor ambient - for things painted into
    unlit 'sky' layers (distant tree lines, the view through a window)."""
    return tuple(min(255.0, col[i] * m.ambient[i]) for i in range(3))


def far(m, col, k=0.5):
    """Like lit(), faded towards the mood's haze colour by k (aerial perspective)."""
    return mix(lit(m, col), m.haze, k)


def paint_sky(cv, m, x0, x1, horizon, seed=0, moon=None, clouds=True):
    """Unlit sky: gradient down to `horizon`, stars, a few clouds and the moon disc at `moon` (x, y)."""
    cv.rect_grad(x0, Y0, x1 - x0, horizon - Y0, m.sky_top, m.sky_bot)
    cv.rect(x0, horizon - 1, x1 - x0, Y1 - horizon + 1, fill=m.sky_bot)
    span = x1 - x0
    for i in range(int(m.stars * span * 0.085)):
        u = rnd(seed, i + 7000)
        sy = Y0 + (horizon - Y0) * rnd(seed, i + 9000) ** 1.4 * 0.92
        base = mix(m.sky_top, m.sky_bot, (sy - Y0) / (horizon - Y0))
        b = rnd(seed, i + 11000, 0.25, 0.9) * m.stars
        cv.ellipse(x0 + span * u, sy, rnd(seed, i + 13000, 0.8, 1.9), fill=mix(base, (236, 236, 255), b))
    if clouds:
        tone = mix(m.sky_bot, (255, 255, 255), 0.55) if not m.night else mix(m.sky_top, m.sky_bot, 0.8)
        for i in range(max(2, int(span / 520))):
            cx = x0 + span * rnd(seed, i + 500)
            cy = Y0 + (horizon - Y0) * rnd(seed, i + 520, 0.25, 0.7)
            s = rnd(seed, i + 540, 0.7, 1.3)
            for k in range(4):
                cv.ellipse(cx + (k - 1.5) * 70 * s, cy + (k % 2) * 10 * s, 90 * s, 20 * s, fill=(*tone, 0.34 if m.night else 0.5))
    if moon is not None and m.moon > 0:
        mx, my = moon
        if m.night:                                   # halo painted into the (unlit) sky, so trees occlude it
            cv.glow(mx, my, 200, (150, 162, 212), 0.42 * m.moon)
            cv.glow(mx, my, 70, (236, 232, 214), 0.5 * m.moon)
        disc = mix(m.sky_top, (238, 234, 212), 0.55 + 0.45 * m.moon)
        cv.ellipse(mx, my, 34, fill=disc)
        for dx, dy, r in ((-10, -8, 7), (9, 6, 9), (4, -14, 4)):
            cv.ellipse(mx + dx, my + dy, r, fill=shade(disc, 0.9))


# ------------------------------------------------------------------ shared painters

def ground(cv, x0, x1, y0, col, seed=0, y1=Y1, patches=12):
    """Flat ground from y0 down with soft lighter/darker patches."""
    cv.rect(x0, y0, x1 - x0, y1 - y0, fill=col)
    span = x1 - x0
    for i in range(int(patches * span / 1600) + 1):
        px = x0 + span * rnd(seed, i + 60)
        py = y0 + (y1 - y0) * rnd(seed, i + 90, 0.08, 0.95)
        tone = shade(col, 0.8) if rnd(seed, i + 120) < 0.6 else shade(col, 1.25)
        cv.ellipse(px, py, rnd(seed, i + 150, 70, 220), rnd(seed, i + 180, 7, 20), fill=(*tone, 0.22))


def hut_geom(w=700, h=350):
    """Local geometry of hut() (origin = base centre on the ground, y up = negative):
    {'door': (x, y, w, h), 'window': (x, y, w, h), 'plinth': P, 'eave_y': y, 'ridge_y': y, 'step': (x, y)}."""
    P = 36
    dh = min(310, h * 0.9)
    return {'plinth': P, 'door': (-0.16 * w - 75, -P - dh, 150, dh),
            'window': (0.24 * w - 60, -P - h * 0.66, 120, 100),
            'eave_y': -P - h + 46, 'ridge_y': -P - h - 150, 'step': (-0.16 * w, 0)}


def hut(cv, w=700, h=350, roof='thatch', seed=0, door_open=False, window=True, posts=True, wall=MUD):
    """A mud house front with a raised dawa (plinth), plank door, barred window and a thatch or
    tin roof.  Origin = base centre on the ground; wrap in cv.at(x, y, sx=k) to place / scale."""
    g = hut_geom(w, h)
    P = g['plinth']
    top = -P - h
    cv.rect(-w / 2 - 46, -P, w + 92, P + 6, fill=MUD_DARK, stroke=True, r=10)
    cv.line([(-w / 2 - 38, -P + 10), (w / 2 + 38, -P + 10)], shade(MUD_DARK, 0.8), 1.6)
    cv.rect(-w / 2, top, w, h, fill=wall, stroke=True)
    cv.rect(-w / 2 + 1.2, -P - 48, w - 2.4, 47, fill=shade(wall, 0.84))
    for i in range(5):                                                   # hairline cracks
        cx = rnd(seed, i + 3, -0.45, 0.45) * w
        cy = top + h * rnd(seed, i + 13, 0.3, 0.8)
        cv.line([(cx, cy), (cx + rnd(seed, i + 23, -18, 18), cy + 26), (cx + rnd(seed, i + 33, -24, 24), cy + 50)],
                shade(wall, 0.8), 1.3)
    dx, dy, dw, dh = g['door']
    cv.rect(dx - 10, dy - 10, dw + 20, dh + 10, fill=WOOD_DARK, stroke=True)
    if door_open:
        cv.rect(dx, dy, dw, dh, fill=(36, 26, 24))
        cv.poly([(dx, dy), (dx + 34, dy + 14), (dx + 34, dy + dh), (dx, dy + dh)], fill=WOOD, stroke=True, lw=1.8)
    else:
        for k in range(2):
            lx = dx + k * dw / 2
            cv.rect(lx, dy, dw / 2, dh, fill=WOOD, stroke=True, lw=1.8)
            for q in (1, 2):
                cv.line([(lx + q * dw / 6, dy + 6), (lx + q * dw / 6, dy + dh - 4)], shade(WOOD, 0.8), 1.4)
            for by in (0.2, 0.75):
                cv.rect(lx + 3, dy + dh * by, dw / 2 - 6, 12, fill=shade(WOOD, 0.86))
        cv.ellipse(dx + dw / 2, dy + dh * 0.48, 6, fill=(70, 60, 56))
    if window:
        wx, wy, ww, wh = g['window']
        cv.rect(wx - 8, wy - 8, ww + 16, wh + 16, fill=WOOD_DARK, stroke=True)
        cv.rect(wx, wy, ww, wh, fill=(50, 36, 32))
        for k in range(1, 5):
            cv.line([(wx + ww * k / 5, wy), (wx + ww * k / 5, wy + wh)], (120, 90, 62), 5, cap='butt')
    eave, ridge = g['eave_y'], g['ridge_y']
    cv.rect(-w / 2 + 1.2, top + 1.2, w - 2.4, eave - top + 16, fill=(40, 24, 20, 0.22))   # shade under the eave
    we, wr = w / 2 + 74, w / 2 - 60
    if roof == 'tin':
        shape = [(-we, eave), (-wr, ridge + 30), (wr, ridge + 30), (we, eave)]
        cv.poly(shape, fill=(158, 162, 164), stroke=True)
        with cv.clip(pts=shape):
            for k in range(int(2 * we / 22) + 1):
                u = k / (2 * we / 22)
                cv.line([(-wr + 2 * wr * u, ridge + 30), (-we + 2 * we * u, eave)], (128, 132, 136), 1.8)
            for k in range(6):
                cv.ellipse(rnd(seed, k + 70, -0.8, 0.8) * we, eave - rnd(seed, k + 80, 10, 90), 46, 14, fill=(160, 104, 70, 0.4))
        cv.line([(-we, eave), (we, eave)], True, 3)
    else:
        shape = [(-we, eave), (-we + 26, eave - 44), (-wr - 10, ridge + 26), (-wr + 50, ridge), (wr - 50, ridge),
                 (wr + 10, ridge + 26), (we - 26, eave - 44), (we, eave)]
        cv.poly(shape, fill=THATCH, stroke=True, smooth=True)
        with cv.clip(pts=shape, smooth=True):
            for k in range(27):
                u = k / 26
                cv.line([(-wr + 2 * wr * u + rnd(seed, k + 40, -8, 8), ridge), (-we + 2 * we * u, eave + 10)], THATCH_DARK, 1.6)
            for v in (0.34, 0.68):
                yy = ridge + (eave - ridge) * v
                cv.line([(-we, yy), (we, yy)], shade(THATCH_DARK, 0.9), 3.4)
            cv.rect(-we, eave - 16, 2 * we, 30, fill=(*THATCH_DARK, 0.55))
        n = int(2 * we / 16)
        fringe = [(-we + 6, eave - 6)]
        for k in range(n + 1):                                             # ragged straw fringe
            fringe.append((-we + 6 + (2 * we - 12) * k / n, eave + (11 if k % 2 else 2) + rnd(seed, k + 50, -3, 3)))
        fringe.append((we - 6, eave - 6))
        cv.poly(fringe, fill=THATCH_DARK)
    if posts:
        for px in (-w / 2 - 28, w / 2 + 28):
            cv.limb([(px, -P + 4), (px, eave - 4)], 9, DRY_BAMBOO, lw=1.8)


def haystack(cv, x, y, h=150, seed=0):
    """Khorer gada: a domed straw stack around a pole."""
    w = h * 0.62
    cv.line([(x, y - h * 0.9), (x, y - h * 1.14)], WOOD_DARK, 5)
    shape = [(x - w, y), (x - w * 0.96, y - h * 0.45), (x - w * 0.5, y - h * 0.9), (x, y - h),
             (x + w * 0.5, y - h * 0.9), (x + w * 0.96, y - h * 0.45), (x + w, y)]
    cv.poly(shape, fill=(214, 180, 98), stroke=True, smooth=True)
    with cv.clip(pts=shape, smooth=True):
        for k in range(13):
            u = k / 12 - 0.5
            cv.line([(x + u * w * 0.4, y - h), (x + u * w * 2.2, y)], (170, 136, 66), 1.6)
        for v in (0.3, 0.6):
            cv.arc(x, y - h * v, w * (1.05 - v * 0.35), h * 0.16, 0, 180, (170, 136, 66), 2.0)


def fence(cv, x0, x1, y, h=74, seed=0):
    """Bamboo-slat fence (bera) standing on y."""
    n = max(2, int((x1 - x0) / 15))
    for k in range(n + 1):
        px = x0 + (x1 - x0) * k / n
        hh = h * rnd(seed, k, 0.86, 1.06)
        cv.line([(px, y), (px + rnd(seed, k + 99, -2, 2), y - hh)], shade(DRY_BAMBOO, rnd(seed, k + 199, 0.72, 1.0)), 5.5, cap='butt')
    for v in (0.3, 0.72):
        cv.line([(x0 - 4, y - h * v), (x1 + 4, y - h * v)], shade(DRY_BAMBOO, 0.62), 4, cap='butt')


@contextmanager
def _clip_with_holes(cv, outer, holes):
    """Clip to the rect `outer` minus the rects in `holes` (each (x, y, w, h))."""
    c = cv.ctx
    c.save()
    c.new_path()
    c.rectangle(*outer)
    for hrect in holes:
        c.rectangle(*hrect)
    c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    c.clip()
    c.set_fill_rule(cairo.FILL_RULE_WINDING)
    try:
        yield
    finally:
        c.restore()


def _barred_window(cv, x, y, w, h, bars=5, shutters=True, frame=WOOD_DARK, shutter=WOOD, interior=None):
    """Window frame + iron bars over the opening (x, y, w, h); interior=None leaves it see-through."""
    if interior is not None:
        cv.rect(x, y, w, h, fill=interior)
    for k in range(1, bars + 1):
        bx = x + w * k / (bars + 1)
        cv.line([(bx, y), (bx, y + h)], (62, 52, 50), 5, cap='butt')
    cv.line([(x, y + h / 2), (x + w, y + h / 2)], (62, 52, 50), 4, cap='butt')
    cv.rect(x - 5, y - 5, w + 10, h + 10, stroke=frame, lw=10)
    cv.rect(x - 10, y - 10, w + 20, h + 20, stroke=True, lw=2)
    cv.rect(x - 16, y + h + 8, w + 32, 9, fill=frame, stroke=True, lw=1.8)
    if shutters:
        for sx in (x - 10 - 46, x + w + 10):
            cv.rect(sx, y - 8, 46, h + 16, fill=shutter, stroke=True, lw=2)
            cv.line([(sx + 23, y - 4), (sx + 23, y + h + 4)], shade(shutter, 0.78), 1.6)
            for v in (0.22, 0.78):
                cv.rect(sx + 3, y - 8 + (h + 16) * v - 5, 40, 10, fill=shade(shutter, 0.86))


def _plank_door(cv, x, y, w, h, col=WOOD, frame=WOOD_DARK, hasp=True, leaves=2):
    """Closed wooden plank door with its frame; (x, y) = top-left of the leaf area."""
    cv.rect(x - 12, y - 12, w + 24, h + 12, fill=frame, stroke=True)
    lw_ = w / leaves
    for k in range(leaves):
        lx = x + k * lw_
        cv.rect(lx, y, lw_, h, fill=col, stroke=True, lw=1.8)
        for q in range(1, 3):
            cv.line([(lx + q * lw_ / 3, y + 6), (lx + q * lw_ / 3, y + h - 4)], shade(col, 0.8), 1.5)
        for v in (0.16, 0.5, 0.84):
            cv.rect(lx + 3, y + h * v - 8, lw_ - 6, 16, fill=shade(col, 0.87), stroke=shade(col, 0.6), lw=1.2)
    if hasp:
        hx, hy = x + w / 2, y + h * 0.5
        cv.rect(hx - 20, hy - 6, 40, 12, fill=(84, 78, 76), stroke=True, lw=1.6, r=3)
        cv.ellipse(hx + 13, hy, 5.5, stroke=(52, 46, 46), lw=3)


class _Outdoor(SetBase):
    """Shared behaviour of exterior sets: sky, moon, overdraw range.

    Common options: moon=(dx, y) position of the moon relative to the set centre (None = no moon),
    clouds=True."""
    horizon = 470
    sky_parallax = 0.08

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD
        moon = opts.get('moon', (-360, 104))
        self.moon_xy = None if moon is None else (self.width / 2 + moon[0], moon[1])

    def _sky(self, cv, t):
        paint_sky(cv, self.mood, self.x0, self.x1, self.horizon, self.seed, self.moon_xy, self.opts.get('clouds', True))

    def _sky_layer(self):
        return Layer('sky', 'sky', self._sky, self.sky_parallax)

    def _near_range(self, parallax):
        """x range a near (parallax > 1) layer can show: (lo, hi) at the ends of the camera travel.
        With the camera centred, the frame edges sit at width/2 -+ 640 in every layer."""
        extra = max(0.0, (self.width / 2 - W / 2) * (parallax - 1))
        return self.x0 - extra, self.x1 + extra

# ====================================================================== TinRoom

class TinRoom(SetBase):
    """Corrugated-tin-walled room interior, the family's main room at night.

    Options: door='left' | 'right' | None, door_open=False (True shows the night outside),
             door_view='night' | 'kitchen' (what an open door shows: the yard at night, or the
             kitchen next door with its stove glowing),
             window=True (barred, sky visible), window_x=775 (left edge of the 170x140 opening in
             layout coordinates - move it to free a stretch of bare wall for shadows),
             shutters=True (False: no painted shutters - place the animated 'shutters' prop at
             anchor 'window' instead), niche=True (kulungi for a lamp), shelf=True,
             width=1280 (wider rooms keep the furniture layout centred).
    Anchors: mat, bed, trunk (floor spots);  door (threshold on the floor), door_out (just outside),
             hasp (door latch, for a padlock);  window (centre);  niche (ledge centre, lamp base);
             shelf (top surface centre);  clock, calendar, photo (wall centres);  hook_l, hook_r (nails);
             bulb (ceiling point).
    wall = full back wall (receives cast shadows).  Feet: y 520-700.
    """
    name = 'tin_room'
    indoor = True
    floor_y = 470
    walk = (520, 700)
    ceiling_y = 62

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.width = int(opts.get('width', W))
        self.door = opts.get('door', 'left')
        self.flip = self.door == 'right'
        self.ox = (self.width - W) / 2                       # layout offset for wider rooms
        self.wall = (0, self.width, self.floor_y, self.ceiling_y)
        self.win_x = float(opts.get('window_x', 775))
        f = self.floor_y
        local = {'mat': (640, 610), 'bed': (1010, 560), 'trunk': (420, 505), 'door': (170, f + 14), 'door_out': (170, f - 6),
                 'hasp': (170, f - 165), 'window': (self.win_x + 85, 215), 'sill': (self.win_x + 85, 285),
                 'niche': (1062, 300), 'shelf': (1172, 356),
                 'clock': (680, 142), 'calendar': (400, 178), 'photo': (540, 172), 'hook_l': (300, 196),
                 'hook_r': (1235, 196), 'bulb': (640, self.ceiling_y)}
        self.anchors = {k: (self._x(x), y) for k, (x, y) in local.items()}

    def _x(self, x):
        """Layout x (door-left room, 1280 wide) -> world x."""
        x = x + self.ox
        return self.width - x if self.flip else x

    @contextmanager
    def _layout(self, cv):
        if self.flip:
            with cv.at(self.width, 0, 0, -1, 1):
                with cv.at(self.ox, 0):
                    yield
        else:
            with cv.at(self.ox, 0):
                yield

    def _holes(self):
        holes = []
        if self.opts.get('window', True):
            holes.append((self.win_x, 145, 170, 140))
        if self.door and self.opts.get('door_open', False):
            holes.append((95, self.floor_y - 322, 150, 322))
        return holes

    @property
    def openings(self):
        """The window and the open doorway in world units (wall shadows skip them)."""
        out = []
        for (x, y, w, h) in self._holes():
            x0, x1 = self._x(x), self._x(x + w)
            out.append((min(x0, x1), y, w, h))
        return out

    def _outside(self, cv, t):
        """What shows through the window / open door: night sky, a far tree line, the yard."""
        m = self.mood
        lo, hi = -PAD - self.ox - 200, W + PAD + self.ox + 200
        with self._layout(cv):
            paint_sky(cv, m, lo, hi, 330, self.seed, None, clouds=False)
            trees.tree_line(cv, lo, hi, 318, 80, far(m, (70, 104, 80), 0.35), self.seed + 4)
            cv.rect(lo, 316, hi - lo, 500, fill=far(m, EARTH, 0.2))
            if self.door and self.opts.get('door_open', False) and self.opts.get('door_view', 'night') == 'kitchen':
                self._kitchen(cv)

    def _kitchen(self, cv):
        """The kitchen seen through the open doorway (painted unlit, in its own firelight colours)."""
        f = self.floor_y
        dim = 1.0 if not self.mood.night else 0.62
        k = lambda c: tuple(v * dim for v in c)
        cv.rect(20, 60, 330, f - 60 + 60, fill=k((74, 44, 30)))                # soot-dark mud wall
        cv.rect(20, f - 62, 330, 130, fill=k((92, 54, 34)))                    # floor
        cv.rect(60, 250, 220, 8, fill=k((54, 34, 26)))                         # shelf with pots
        for i, (px, pw, ph) in enumerate(((92, 30, 26), (140, 38, 34), (196, 26, 22), (238, 30, 28))):
            cv.ellipse(px, 250 - ph * 0.5, pw * 0.5, ph * 0.5, fill=k((112, 70, 44) if i % 2 else (126, 96, 60)))
        cv.blob([(92, f - 2), (98, f - 44), (126, f - 62), (170, f - 62), (198, f - 44), (204, f - 2)], fill=k((120, 70, 44)))   # clay unun
        cv.pie(148, f - 2, 24, 30, 180, 360, fill=(250, 150, 60))
        cv.ellipse(148, f - 66, 40, 9, fill=k((40, 30, 28)))                    # the pan on it
        cv.glow(148, f - 30, 150, (255, 140, 60), 0.45)

    def _kitchen_glow(self, cv, t):
        f = self.floor_y
        fl = 1 + 0.16 * math.sin(t * 9.0) + 0.10 * math.sin(t * 21.0 + 1.3)
        with self._layout(cv):
            with cv.clip(rect=(95, f - 322, 150, 322)):
                cv.pie(148, f - 2, 22, 26 * fl, 180, 360, fill=(255, 170, 70))
                cv.glow(148, f - 24, 120, (255, 150, 60), 0.5 * fl)

    def _room(self, cv, t):
        f, c, s = self.floor_y, self.ceiling_y, self.seed
        lo, hi = -PAD - self.ox, W + PAD + self.ox
        with self._layout(cv):
            with _clip_with_holes(cv, (lo, Y0, hi - lo, Y1 - Y0), self._holes()):
                cv.rect(lo, Y0, hi - lo, f - Y0, fill=TIN)
                k = math.floor(lo / 30)
                while k * 30 < hi:                                         # corrugation
                    x = k * 30
                    cv.rect(x, c, 11, f - c, fill=(150, 131, 110))
                    cv.line([(x + 12.4, c), (x + 12.4, f)], (126, 108, 90), 1.8, cap='butt')
                    cv.line([(x + 22, c), (x + 22, f)], (186, 167, 144), 1.6, cap='butt')
                    k += 1
                for i in range(9):                                         # rust blooms
                    cv.ellipse(lo + (hi - lo) * rnd(s, i + 5), c + (f - c) * rnd(s, i + 25, 0.1, 0.98),
                               rnd(s, i + 45, 30, 90), rnd(s, i + 65, 14, 40), fill=(150, 92, 58, 0.16))
                cv.line([(lo, 256), (hi, 256)], (120, 102, 86), 2.6, cap='butt')   # sheet seam
                k = math.floor(lo / 90)
                while k * 90 < hi:
                    cv.ellipse(k * 90 + 17, 250, 2.6, fill=(104, 88, 76))
                    k += 1
                cv.rect(lo, f - 14, hi - lo, 14, fill=(40, 26, 22, 0.25))  # grime at the foot of the wall
                cv.rect(lo, f, hi - lo, Y1 - f, fill=FLOOR)
            cv.rect(lo, Y0, hi - lo, 40 - Y0, fill=(58, 42, 36))            # dark under the roof
            cv.rect(lo, 36, hi - lo, c - 36, fill=(100, 64, 42))            # roof beam
            cv.line([(lo, c), (hi, c)], True, 2.4)
            cv.line([(lo, 36), (hi, 36)], (70, 46, 34), 1.6)
            for i in range(14):                                            # beaten-earth floor
                cv.ellipse(lo + (hi - lo) * rnd(s, i + 105), f + 30 + (Y1 - f - 40) * rnd(s, i + 125),
                           rnd(s, i + 145, 60, 190), rnd(s, i + 165, 6, 16),
                           fill=(*(shade(FLOOR, 0.84) if i % 2 else shade(FLOOR, 1.16)), 0.3))
            cv.rect(lo, f, hi - lo, 8, fill=(108, 64, 46))
            if self.opts.get('window', True):
                _barred_window(cv, self.win_x, 145, 170, 140, shutters=self.opts.get('shutters', True))
            if self.door:
                self._door(cv)
            if self.opts.get('niche', True):
                x, y = 1062, 300
                cv.rect(x - 44, y - 96, 88, 104, fill=WOOD_DARK, stroke=True, r=6)
                cv.rect(x - 35, y - 88, 70, 88, fill=(70, 46, 36), r=34)
                cv.rect(x - 35, y - 44, 70, 44, fill=(70, 46, 36))
                cv.rect(x - 50, y, 100, 10, fill=WOOD, stroke=True, lw=1.8)
            if self.opts.get('shelf', True):
                x, y = 1172, 356
                for bx in (x - 64, x + 64):
                    cv.poly([(bx - 6, y + 8), (bx + 6, y + 8), (bx, y + 40)], fill=(80, 50, 34), stroke=True, lw=1.6)
                cv.rect(x - 92, y, 184, 10, fill=WOOD_DARK, stroke=True, lw=2)
            for hx in (300, 1235):                                         # nails
                cv.ellipse(hx, 196, 3.4, fill=(60, 50, 48))
                cv.line([(hx, 196), (hx + 1, 203)], (60, 50, 48), 2)

    def _door(self, cv):
        f = self.floor_y
        x, y, w, h = 95, f - 322, 150, 322
        if self.opts.get('door_open', False):
            cv.rect(x - 6, y - 6, w + 12, h + 6, stroke=WOOD_DARK, lw=12)
            cv.rect(x - 12, y - 12, w + 24, h + 12, stroke=True, lw=2)
            cv.poly([(x - 12, y - 6), (x - 62, y + 12), (x - 62, f + 22), (x - 12, f)], fill=WOOD, stroke=True, lw=2)
            for v in (0.2, 0.52, 0.84):
                cv.line([(x - 14, y + h * v), (x - 60, y + h * v + 16)], shade(WOOD, 0.75), 6, cap='butt')
        else:
            _plank_door(cv, x, y, w, h)
        cv.rect(x - 20, f - 4, w + 40, 12, fill=shade(WOOD_DARK, 0.9), stroke=True, lw=1.8, r=3)   # threshold

    def layers(self):
        out = []
        if self._holes():
            out.append(Layer('outside', 'sky', self._outside, 0.9))
        out.append(Layer('room', 'bg', self._room, 1.0))
        if self.door and self.opts.get('door_open', False) and self.opts.get('door_view', 'night') == 'kitchen':
            out.append(Layer('kitchen_glow', 'glow', self._kitchen_glow, 1.0, static=False))
        return out

# ====================================================================== MudHouse

class MudHouse(_Outdoor):
    """Mud house with a thatch roof seen from its yard - establishing shots and arrivals.

    Options: roof='thatch' | 'tin', house_scale=0.8 (1.0 = people at the doorstep, 0.55 = far
             establishing shot), house_x (default centre), lit_window=None (None = lit at night),
             door_open=False, haystack=True, foreground=True (banana leaves at the frame edge),
             moon=(dx, y) | None.
    Anchors: door (threshold on the dawa), step (ground in front of the door), window (centre),
             yard (open ground, centre), haystack, path (where the path leaves the frame bottom).
    wall = the house front (shadows of people in the yard; the window and an open door are
    masked).  Feet: y 560-700.
    """
    name = 'mud_house'
    width = 1600
    horizon = 470
    floor_y = 520
    walk = (560, 700)

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.k = opts.get('house_scale', 0.8)
        self.hx = opts.get('house_x', self.width / 2)
        self.base = self.floor_y
        self.g = hut_geom()
        lw = opts.get('lit_window')
        self.lit_window = self.mood.night if lw is None else bool(lw)
        dx, dy, dw, dh = self.g['door']
        wx, wy, ww, wh = self.g['window']
        k = self.k
        holes = [(self.hx + wx * k, self.base + wy * k, ww * k, wh * k)]
        if opts.get('door_open', False):
            holes.append((self.hx + dx * k, self.base + dy * k, dw * k, dh * k))
        self.wall = (self.hx - 350 * k, self.hx + 350 * k, self.base - self.g['plinth'] * k, self.base + (self.g['eave_y'] + 12) * k)
        self.walls = [Wall(*self.wall, ground_y=self.base, openings=tuple(holes))]
        self.anchors = {'door': (self.hx + (dx + dw / 2) * k, self.base - self.g['plinth'] * k),
                        'step': (self.hx + (dx + dw / 2) * k, self.base + 30),
                        'window': (self.hx + (wx + ww / 2) * k, self.base + (wy + wh / 2) * k),
                        'yard': (self.width / 2, 630), 'haystack': (self.hx + 620 * k + 90, self.base + 4),
                        'path': (self.hx - 120, 720)}

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 4, 120, far(m, (70, 104, 80), 0.5), self.seed + 2, huts=True)
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 60, fill=far(m, GRASS, 0.45))

    def _grove(self, cv, t):
        s, y = self.seed, self.horizon + 26
        dark = (72, 110, 70)
        trees.bamboo_clump(cv, self.hx - 560 * self.k - 150, y, 520, s + 1, col=(104, 132, 78), sway=0)
        trees.big_tree(cv, self.hx + 330 * self.k, y, 560, s + 2, col=dark, sway=0)
        trees.palm(cv, self.hx - 700 * self.k - 320, y, 560, s + 3, sway=0)
        trees.date_palm(cv, self.hx + 700 * self.k + 300, y, 400, s + 4, sway=0)
        trees.banana(cv, self.hx - 430 * self.k - 40, y + 8, 300, s + 5, sway=0)
        trees.bamboo_clump(cv, self.width + 60, y, 560, s + 6, col=(104, 132, 78), sway=0)
        trees.banana(cv, 40, y + 10, 280, s + 7, sway=0)

    def _yard(self, cv, t):
        s = self.seed
        cv.rect(self.x0, self.horizon + 20, self.x1 - self.x0, 40, fill=GRASS)
        ground(cv, self.x0, self.x1, self.horizon + 44, EARTH, s)
        k = self.k
        px = self.anchors['step'][0]
        cv.poly([(px - 60 * k, self.base), (px + 60 * k, self.base), (px + 190, Y1), (px - 260, Y1)],
                fill=(*shade(EARTH, 1.16), 0.75))                                       # trodden path
        fence(cv, self.x0, self.hx - 500 * k, self.base - 4, 70, s + 30)
        fence(cv, self.hx + 720 * k + 200, self.x1, self.base - 4, 70, s + 31)
        if self.opts.get('haystack', True):
            hx_, hy_ = self.anchors['haystack']
            haystack(cv, hx_, hy_, 190 * max(0.7, k), s)
        with cv.at(self.hx, self.base, 0, k):
            hut(cv, roof=self.opts.get('roof', 'thatch'), seed=s, door_open=self.opts.get('door_open', False))
        for i in range(10):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), self.horizon + 46 + rnd(s, i + 320, 0, 26), 26, s + i, sway=0)

    def _front(self, cv, t):
        lo, hi = self._near_range(1.3)
        c = self.width / 2
        trees.banana(cv, c - 690, 850, 360, self.seed + 40, sway=0, col=(84, 124, 70))
        trees.bush(cv, c + 650, 770, 120, self.seed + 41, sway=0, col=(80, 118, 70))
        trees.bush(cv, lo + 80, 770, 130, self.seed + 42, sway=0, col=(80, 118, 70))
        trees.banana(cv, hi - 60, 850, 380, self.seed + 43, sway=0, col=(84, 124, 70))

    def _glow(self, cv, t):
        k = self.k
        with cv.at(self.hx, self.base, 0, k):
            wx, wy, ww, wh = self.g['window']
            cv.rect(wx, wy, ww, wh, fill=LAMP)
            for q in range(1, 5):
                cv.line([(wx + ww * q / 5, wy), (wx + ww * q / 5, wy + wh)], (0, 0, 0), 5, cap='butt')
            cv.glow(wx + ww / 2, wy + wh / 2, 150, LAMP, 0.35)
            dx, dy, dw, dh = self.g['door']
            if self.opts.get('door_open', False):
                cv.rect(dx + 34, dy, dw - 34, dh, fill=(120, 80, 40))
            else:
                cv.line([(dx + 3, dy + dh - 2), (dx + dw - 3, dy + dh - 2)], (200, 140, 70), 2.4)

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('grove', 'bg', self._grove, 0.72),
               Layer('yard', 'bg', self._yard, 1.0)]
        if self.opts.get('foreground', True):
            out.append(Layer('front', 'front', self._front, 1.3))
        if self.lit_window:
            out.append(Layer('window_glow', 'glow', self._glow, 1.0))
        return out

# ====================================================================== Courtyard

def fence_persp(cv, p0, p1, h0=80.0, h1=None, seed=0, gap=None):
    """Bamboo-slat fence running in depth from p0 (far) to p1 (near): the slats get taller and wider
    apart toward the camera.  gap = (u0, u1): leave this part of the run open (a gate)."""
    h1 = h0 * 1.5 if h1 is None else h1
    ln = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    pts, u = [], 0.0
    while u <= 1.0:
        pts.append(u)
        u += (11 + 9 * u) / max(ln, 1.0)
    runs, cur = [], []
    for k, u in enumerate(pts):
        if gap and gap[0] < u < gap[1]:
            if cur:
                runs.append(cur)
                cur = []
            continue
        x, y = p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u
        hh = (h0 + (h1 - h0) * u) * rnd(seed, k, 0.88, 1.06)
        cv.line([(x, y), (x + rnd(seed, k + 99, -2, 2), y - hh)], shade(DRY_BAMBOO, rnd(seed, k + 199, 0.72, 1.0)), 4.5 + 3 * u, cap='butt')
        cur.append((x, y, h0 + (h1 - h0) * u))
    if cur:
        runs.append(cur)
    for run in runs:
        if len(run) > 1:
            for v in (0.3, 0.72):
                cv.line([(run[0][0], run[0][1] - run[0][2] * v), (run[-1][0], run[-1][1] - run[-1][2] * v)], shade(DRY_BAMBOO, 0.62), 4, cap='butt')


class Courtyard(_Outdoor):
    """Uthon: the swept mud courtyard in front of the house veranda, with the tulsi mancha.

    Options: oven=True (clay unun corner, left), clothesline=False, alpona=False (rice-paste
             tulsi=True (False: a water pitcher on a stand instead of the tulsi mancha),
             pattern by the steps), lit_window=None (None = lit at night), tulsi_lamp=False
             (evening lamp at the tulsi), moon=(dx, y) | None,
             field=False | True | width: the paddy field begins at the LEFT of the yard (the set grows
             by 800 units, or by `field`): a bamboo fence runs in depth between yard and field with a
             gate opening on the walking band, the field's aal (ridge path, y ~ 596-644, the same as
             in `paddy_field`) ends at the gate.  The gate itself is two props so that people can walk
             between its posts: 'bamboo_gate' at anchor gate_far (give it dx/dy = gate_near - gate_far)
             and 'gate_post' at anchor gate_near.
    Anchors: tulsi (base), tulsi_lamp (lamp ledge), oven (base), door (threshold on the dawa),
             veranda (standing spot on the dawa), steps (foot of the steps), window, centre,
             line_l / line_r (clothesline pole tops), window_l / sill_l (the small left window: centre,
             sill - with field=True this is the window that looks out on the field; cover it with the
             'shutters' prop, w=110 h=110), bulb (under the eave by the door);
             with field: gate (middle of the opening on the path), gate_far, gate_near (post bases),
             field_edge (on the ridge just outside the gate), field_far (far end of the ridge).
    wall = the veranda's back wall (shadows of people on the dawa).  Feet: y 520-700 in the
    yard, y ~ 486 on the dawa.  Sky, fence and trees show at both sides of the house.
    """
    name = 'courtyard'
    width = 1600
    horizon = 430
    floor_y = 490
    walk = (520, 700)
    wall = (360, 1240, 440, 128)
    openings = ((1050, 195, 130, 110), (440, 195, 110, 110))     # the two barred windows
    anchors = {'tulsi': (1330, 572), 'tulsi_lamp': (1330, 506), 'oven': (240, 556), 'door': (800, 444),
               'veranda': (620, 486), 'steps': (800, 530), 'window': (1115, 250), 'centre': (800, 620),
               'line_l': (420, 235), 'line_r': (700, 235), 'window_l': (495, 250), 'sill_l': (495, 305),
               'bulb': (905, 150)}
    STUBBLE = (206, 182, 110)

    def __init__(self, mood_='night', seed=0, **opts):
        fld = opts.get('field', False)
        self.ox = 0.0 if not fld else (800.0 if fld is True else float(fld))
        if self.ox:
            self.width = int(1600 + self.ox)
            opts.setdefault('moon', (-575 - self.ox / 2 + 110, 84))          # low over the field
        else:
            opts.setdefault('moon', (-575, 78))
        super().__init__(mood_, seed, **opts)
        lw = opts.get('lit_window')
        self.lit_window = self.mood.night if lw is None else bool(lw)
        if self.ox:
            ox = self.ox
            self.anchors = {k: (x + ox, y) for k, (x, y) in type(self).anchors.items()}
            x0, x1, yb, yt = type(self).wall
            self.wall = (x0 + ox, x1 + ox, yb, yt)
            self.openings = tuple((x + ox, y, w, h) for (x, y, w, h) in type(self).openings)
            # the fence line between yard and field: far end at the grass, running down-right toward the camera
            self.fence_far, self.fence_near = (ox + 10.0, 492.0), (ox + 340.0, 822.0)
            self.anchors.update(gate_far=(ox + 106.0, 588.0), gate_near=(ox + 186.0, 668.0), gate=(ox + 146.0, 628.0),
                                field_edge=(ox + 30.0, 622.0), field_far=(120.0, 622.0))

    def _far(self, cv, t):
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 150 if not self.ox else 110, far(self.mood, (70, 104, 80), 0.45),
                        self.seed + 2, huts=bool(self.ox))
        if self.ox:
            cv.rect(self.x0, self.horizon, self.x1 - self.x0, 80, fill=far(self.mood, self.STUBBLE, 0.5))

    def _side(self, cv, t):
        s = self.seed
        ox = self.ox
        if not ox:
            trees.bamboo_clump(cv, 10, 480, 600, s + 2, col=(104, 132, 78), sway=0)
        trees.banana(cv, ox + 200, 480, 330, s + 1, sway=0)
        trees.date_palm(cv, ox + 1420, 480, 440, s + 3, sway=0)
        trees.big_tree(cv, ox + 1640, 480, 560, s + 4, sway=0)
        cv.rect(self.x0 if not ox else ox - 60, 470, self.x1 - self.x0, 30, fill=GRASS)

    def _house(self, cv, t):
        s = self.seed
        if self.ox:
            self._field(cv)
        with cv.at(self.ox, 0):
            if self.ox:
                fence(cv, 24, 312, 492, 96, s + 10)
            else:
                fence(cv, self.x0, 312, 492, 96, s + 10)
            fence(cv, 1288, self.x1 - self.ox, 492, 96, s + 11)
            cv.rect(360, 100, 880, 340, fill=MUD, stroke=True)                       # veranda back wall
            cv.rect(361, 380, 878, 60, fill=shade(MUD, 0.84))
            _plank_door(cv, 725, 150, 150, 290, hasp=False)
            _barred_window(cv, 1050, 195, 130, 110, bars=4, shutters=False, interior=(50, 36, 32))
            _barred_window(cv, 440, 195, 110, 110, bars=3, shutters=False, interior=(50, 36, 32))
            cv.rect(361, 101, 878, 62, fill=(40, 24, 20, 0.24))                      # shade under the eave
            roof = [(286, 128), (300, 96), (430, Y0), (1170, Y0), (1300, 96), (1314, 128)]
            cv.poly(roof, fill=THATCH, stroke=True)
            with cv.clip(pts=roof):
                for k in range(44):
                    u = k / 43
                    cv.line([(430 + 740 * u + rnd(s, k, -6, 6), Y0), (290 + 1020 * u, 130)], THATCH_DARK, 1.6)
                cv.line([(280, 36), (1320, 36)], shade(THATCH_DARK, 0.9), 3.4)
                cv.rect(286, 112, 1028, 20, fill=(*THATCH_DARK, 0.55))
            fringe = [(290, 120)]
            for k in range(66):
                fringe.append((290 + 1020 * k / 65, 128 + (12 if k % 2 else 2) + rnd(s, k + 50, -3, 3)))
            fringe.append((1310, 120))
            cv.poly(fringe, fill=THATCH_DARK)
            cv.rect(300, 440, 1000, 50, fill=MUD_DARK, stroke=True, r=10)            # dawa
            cv.rect(302, 441, 996, 18, fill=shade(MUD, 1.06), r=8)
            cv.line([(306, 460), (1294, 460)], shade(MUD_DARK, 0.8), 1.6)
            for px in (330, 640, 960, 1270):
                cv.limb([(px, 452), (px, 134)], 11, DRY_BAMBOO, lw=1.8)
            cv.rect(730, 462, 140, 28, fill=MUD_DARK, stroke=True, r=5)              # steps
            cv.rect(712, 488, 176, 26, fill=shade(MUD_DARK, 0.94), stroke=True, r=5)

    def _field(self, cv):
        """The far part of the paddy field at the left of the yard (above the yard's ground line)."""
        s = self.seed
        fx = self.fence_far[0]
        cv.rect(self.x0, self.horizon + 30, fx + 40 - self.x0, 70, fill=shade(self.STUBBLE, 0.96))
        for y in (self.horizon + 44, self.horizon + 58):
            cv.line([(self.x0, y), (fx + 30, y)], (*shade(EARTH, 1.05), 0.7), 2.5)
        haystack(cv, 250, self.horizon + 62, 84, s + 1)
        trees.date_palm(cv, 520, self.horizon + 62, 170, s + 3, sway=0)

    def _yard(self, cv, t):
        s = self.seed
        ground(cv, self.x0, self.x1, self.floor_y, (190, 150, 108), s)
        if self.ox:
            self._field_ground(cv)
        with cv.at(self.ox, 0):
            for i in range(7):                                                       # broom arcs
                bx = 800 + rnd(s, i + 70, -520, 520)
                if self.ox and bx < 420:
                    continue
                cv.arc(bx, 780, rnd(s, i + 80, 260, 520), rnd(s, i + 90, 120, 220), 200, 340,
                       (*shade((190, 150, 108), 1.14), 0.5), 2.0)
            if self.opts.get('alpona', False):
                ax, ay = 800, 560
                for r in (74, 52, 30):
                    cv.ellipse(ax, ay, r, r * 0.3, stroke=(246, 240, 226), lw=3)
                for q in range(10):
                    a = 2 * math.pi * q / 10
                    cv.ellipse(ax + math.cos(a) * 92, ay + math.sin(a) * 28, 7, 3.4, fill=(246, 240, 226))
            if self.opts.get('oven', True):
                self._oven(cv, *type(self).anchors['oven'])
            if self.opts.get('clothesline', False):
                (lx, ly), (rx, ry) = type(self).anchors['line_l'], type(self).anchors['line_r']
                for px, py in ((lx, ly), (rx, ry)):
                    cv.limb([(px, 520), (px, py - 10)], 9, DRY_BAMBOO, lw=1.8)
                rope = [(lx, ly), ((lx + rx) / 2, ly + 22), (rx, ry)]
                cv.line(rope, (120, 100, 80), 2.2, smooth=True)
                cv.poly([(lx + 30, ly + 8), (lx + 150, ly + 21), (lx + 150, ly + 190), (lx + 30, ly + 180)], fill=(240, 236, 226), stroke=True, lw=1.8)
                cv.rect(lx + 30, ly + 160, 120, 16, fill=(186, 50, 46))
                cv.poly([(rx - 120, ly + 20), (rx - 40, ly + 12), (rx - 40, ly + 120), (rx - 120, ly + 128)], fill=(196, 66, 56), stroke=True, lw=1.8)
                for q in range(1, 4):
                    cv.line([(rx - 120 + q * 20, ly + 20), (rx - 120 + q * 20, ly + 126)], (236, 220, 200), 2)
            if self.opts.get('tulsi', True):
                self._tulsi(cv, *type(self).anchors['tulsi'])
            else:                                                          # tulsi=False: a water pitcher on a low stand
                x, y = type(self).anchors['tulsi']
                cv.rect(x - 46, y - 34, 92, 12, fill=WOOD, stroke=True, lw=1.6)
                for dx in (-38, 34):
                    cv.rect(x + dx, y - 22, 6, 22, fill=WOOD_DARK)
                cv.ellipse(x, y - 70, 34, 34, fill=(176, 96, 60), stroke=True, lw=1.8)
                cv.rect(x - 12, y - 112, 24, 12, fill=(176, 96, 60), stroke=True, lw=1.6)
                cv.ellipse(x, y - 113, 16, 5, fill=(140, 74, 48), stroke=True, lw=1.4)
                trees.bush(cv, x + 110, y + 4, 60, self.seed + 77, sway=0)

    def _field_ground(self, cv):
        """Stubble field, the aal that ends at the gate, and the far run of the fence (the near run is a
        'front' layer)."""
        s = self.seed
        f = self.floor_y
        (fx0, fy0), (fx1, fy1) = self.fence_far, self.fence_near
        edge = lambda y: fx0 + (fx1 - fx0) * (y - fy0) / (fy1 - fy0)          # x of the fence line at screen y
        shape = [(self.x0, f), (edge(f), f), (edge(Y1), Y1), (self.x0, Y1)]
        cv.poly(shape, fill=self.STUBBLE)
        with cv.clip(pts=shape):
            for i in range(12):
                px = self.x0 + (fx1 - self.x0) * rnd(s, i + 60)
                py = f + (Y1 - f) * rnd(s, i + 90, 0.08, 0.95)
                tone = shade(self.STUBBLE, 0.8) if rnd(s, i + 120) < 0.6 else shade(self.STUBBLE, 1.2)
                cv.ellipse(px, py, rnd(s, i + 150, 70, 220), rnd(s, i + 180, 7, 20), fill=(*tone, 0.22))
            row, y = 0, f + 16
            while y < Y1:                                                         # stubble rows, bigger when nearer
                step = 24 + (y - f) * 0.11
                x = self.x0 + rnd(s, row, 0, step)
                hgt = 6 + (y - f) * 0.045
                i = 0
                while x < edge(y) - 8:
                    d = rnd(s, row * 131 + i, -3, 3)
                    cv.line([(x - 3, y - hgt), (x, y), (x + 3 + d, y - hgt * 0.9)], (156, 128, 70), 1.7)
                    x += step
                    i += 1
                y += 16 + (y - f) * 0.14
                row += 1
            cv.rect(self.x0, 596, fx1 - self.x0, 48, fill=shade(EARTH, 1.12))     # the aal
            cv.rect(self.x0, 640, fx1 - self.x0, 9, fill=shade(EARTH, 0.82))
            cv.line([(self.x0, 596), (edge(596), 596)], shade(EARTH, 1.3), 2)
            for i in range(12):
                gx = self.x0 + (edge(600) - self.x0) * rnd(s, i + 300)
                trees.grass_tuft(cv, gx, 598 + (i % 2) * 48, 20, s + i, sway=0, col=(140, 150, 84))
        # trodden earth where the path passes through the gate
        gx, gy = self.anchors['gate']
        cv.ellipse(gx + 30, gy - 4, 120, 30, fill=(*shade(EARTH, 1.08), 0.8))
        u0 = (self.anchors['gate_far'][1] - fy0) / (fy1 - fy0)
        fence_persp(cv, (fx0, fy0), (edge(self.anchors['gate_far'][1] - 6), self.anchors['gate_far'][1] - 6), 92, 92 + 60 * u0, s + 30)

    def _front_fence(self, cv, t):
        (fx0, fy0), (fx1, fy1) = self.fence_far, self.fence_near
        ny = self.anchors['gate_near'][1] + 10
        u = (ny - fy0) / (fy1 - fy0)
        fence_persp(cv, (fx0 + (fx1 - fx0) * u, ny), (fx1, fy1), 92 + 60 * u, 152, self.seed + 31)

    @staticmethod
    def _oven(cv, x, y):
        """Double-mouthed clay unun with soot, a stack of firewood beside it."""
        cv.blob([(x - 92, y), (x - 84, y - 44), (x - 40, y - 64), (x + 40, y - 64), (x + 84, y - 44), (x + 92, y)],
                fill=(170, 112, 78), stroke=True)
        cv.ellipse(x - 34, y - 60, 26, 9, fill=(40, 28, 26), stroke=True, lw=1.8)
        cv.ellipse(x + 34, y - 60, 26, 9, fill=(40, 28, 26), stroke=True, lw=1.8)
        cv.pie(x, y, 26, 34, 180, 360, fill=(36, 24, 22), stroke=True, lw=1.8)
        cv.ellipse(x, y - 40, 30, 8, fill=(60, 44, 40, 0.5))
        for q in range(4):
            cv.limb([(x + 110, y - 4 - q * 9), (x + 200, y - 10 - q * 9 + (q % 2) * 5)], 8, (140, 100, 70), lw=1.6)

    @staticmethod
    def _tulsi(cv, x, y):
        """Tulsi mancha: stepped pedestal with a lamp niche and the tulsi plant on top."""
        cv.rect(x - 62, y - 22, 124, 24, fill=(206, 110, 82), stroke=True, r=3)
        cv.rect(x - 46, y - 96, 92, 76, fill=(214, 120, 90), stroke=True)
        cv.rect(x - 58, y - 110, 116, 16, fill=(206, 110, 82), stroke=True, r=3)
        cv.rect(x - 16, y - 78, 32, 34, fill=(96, 50, 40), stroke=True, lw=1.8, r=14)
        cv.rect(x - 16, y - 60, 32, 16, fill=(96, 50, 40))
        cv.rect(x - 60, y - 22, 120, 5, fill=(244, 238, 226))
        cv.rect(x - 56, y - 110, 112, 4, fill=(244, 238, 226))
        for q in range(7):
            a = math.radians(-150 + 20 * q)
            tip = (x + math.cos(a) * 56, y - 112 + math.sin(a) * 78)
            cv.line([(x, y - 110), ((x + tip[0]) / 2 + 3, (y - 110 + tip[1]) / 2), tip], (92, 110, 66), 2.4, smooth=True)
            for u in (0.5, 0.75, 1.0):
                px, py = x + (tip[0] - x) * u, y - 110 + (tip[1] - y + 110) * u
                cv.ellipse(px - 6, py, 8, 4.4, fill=(84, 136, 80), rot=-30)
                cv.ellipse(px + 6, py, 8, 4.4, fill=(100, 150, 88), rot=30)

    def _glow(self, cv, t):
        with cv.at(self.ox, 0):
            if self.lit_window:
                cv.rect(1050, 195, 130, 110, fill=LAMP)
                for q in range(1, 5):
                    cv.line([(1050 + 26 * q, 195), (1050 + 26 * q, 305)], (0, 0, 0), 5, cap='butt')
                cv.line([(1050, 250), (1180, 250)], (0, 0, 0), 4, cap='butt')
                cv.glow(1115, 250, 170, LAMP, 0.3)
            if self.opts.get('tulsi_lamp', False):
                x, y = type(self).anchors['tulsi_lamp']
                fl = 1 + 0.12 * math.sin(t * 11.0) + 0.08 * math.sin(t * 23.0 + 1)
                cv.ellipse(x, y - 5 * fl, 3.4, 7 * fl, fill=(255, 226, 150))
                cv.glow(x, y - 4, 90, LAMP, 0.5 * fl)

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.35), Layer('side', 'bg', self._side, 0.85),
               Layer('house', 'bg', self._house, 1.0), Layer('yard', 'bg', self._yard, 1.0)]
        if self.ox:
            out.append(Layer('front_fence', 'front', self._front_fence, 1.0))
        if self.lit_window or self.opts.get('tulsi_lamp', False):
            out.append(Layer('glow', 'glow', self._glow, 1.0, static=not self.opts.get('tulsi_lamp', False)))
        return out

# ====================================================================== PondGhat

class PondGhat(_Outdoor):
    """Pond with a brick bathing ghat: steps go down into the water, far bank tree line,
    a palm leaning over the water, ripples and the moon's reflection.

    Options: far_hut=True (a hut with a lit window on the far bank at night), reeds=True
             (foreground reeds at the frame edges), moon=(dx, y) | None.
    Anchors: ghat_top (stand on the landing), step (lowest dry step), water_near (just off the
             last step - where something surfaces), water_mid (middle of the pond),
             far_bank, tree (foot of the leaning palm), bank_left, bank_right.
    Feet: y 590-700 on the near bank.  Water spans y 300-565.
    """
    name = 'pond_ghat'
    width = 1920
    horizon = 300
    floor_y = 565
    walk = (590, 700)
    anchors = {'ghat_top': (1100, 600), 'step': (1100, 548), 'water_near': (1100, 470), 'water_mid': (900, 400),
               'far_bank': (1000, 300), 'tree': (430, 590), 'bank_left': (220, 630), 'bank_right': (1650, 630)}

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (-250, 96))
        super().__init__(mood_, seed, **opts)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon, 110, far(m, (70, 104, 80), 0.42), self.seed + 2,
                        huts=self.opts.get('far_hut', True))
        cv.rect(self.x0, self.horizon - 4, self.x1 - self.x0, 12, fill=far(m, EARTH, 0.4))

    def _water(self, cv, t):
        s = self.seed
        cv.rect_grad(self.x0, self.horizon + 6, self.x1 - self.x0, 280, (128, 158, 178), (72, 106, 138))
        for i in range(26):                                                      # dark reflections of the far bank
            cx = self.x0 + (self.x1 - self.x0) * rnd(s, i + 10)
            cv.ellipse(cx, self.horizon + 10 + rnd(s, i + 40, 0, 50), rnd(s, i + 70, 60, 200), rnd(s, i + 100, 4, 12),
                       fill=(46, 76, 84, 0.34))
        for i in range(9):                                                       # lily pads
            cx = self.x0 + (self.x1 - self.x0) * rnd(s, i + 200)
            cy = 430 + rnd(s, i + 230, 0, 110)
            cv.pie(cx, cy, 22, 7, 20, 340, fill=(96, 140, 96))

    def _ripples(self, cv, t):
        s = self.seed
        for i in range(16):
            cx = rnd(s, i + 300) * self.width + 22 * math.sin(t * 0.35 + i * 1.9)
            cy = 330 + rnd(s, i + 330) * 215
            a = 0.25 + 0.2 * math.sin(t * 0.9 + i * 2.3)
            w = rnd(s, i + 360, 30, 90) * (0.6 + (cy - 300) / 400)
            cv.line([(cx - w, cy), (cx + w, cy)], (206, 222, 234, a), 2.0)
        wx, wy = self.anchors['water_near']
        for k in range(2):                                                       # slow rings off the last step
            u = (t * 0.22 + k * 0.5) % 1.0
            cv.ellipse(wx, wy + 14, 30 + 130 * u, 5 + 20 * u, stroke=(206, 222, 234, 0.4 * (1 - u)), lw=2.0)

    def _bank(self, cv, t):
        s = self.seed
        f = self.floor_y
        edge = [(self.x0, Y1), (self.x0, f + 4)]
        n = 16
        for k in range(n + 1):
            edge.append((self.x0 + (self.x1 - self.x0) * k / n, f + rnd(s, k + 400, -8, 10)))
        edge += [(self.x1, f + 4), (self.x1, Y1)]
        cv.poly(edge, fill=shade(GRASS, 0.92))
        ground(cv, self.x0, self.x1, f + 34, EARTH, s)
        cv.line([(self.x0, f + 34), (self.x1, f + 34)], (*shade(GRASS, 0.8), 0.6), 5)
        tx, ty = self.anchors['tree']
        trees.palm(cv, tx, ty, 640, s + 5, sway=0, lean=0.42)
        for i in range(12):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 500), f + rnd(s, i + 520, 2, 20), 44, s + i,
                             sway=0, col=(104, 140, 80))
        self._ghat(cv)

    def _ghat(self, cv):
        """Brick landing on the bank and four steps stepping away into the water."""
        gx = self.anchors['ghat_top'][0]
        f = self.floor_y
        for k in range(3, -1, -1):                                               # far (submerged) steps first
            hw = 150 - k * 12
            y = f - 4 - k * 20
            wet = k >= 2
            col = mix(BRICK, WATER, 0.55) if wet else BRICK
            cv.rect(gx - hw, y - 20, 2 * hw, 22, fill=shade(col, 1.08), stroke=None if wet else True, lw=2)
            cv.rect(gx - hw, y - 6, 2 * hw, 8, fill=shade(col, 0.78))
            if not wet:
                for q in range(1, 8):
                    cv.line([(gx - hw + 2 * hw * q / 8, y - 20), (gx - hw + 2 * hw * q / 8, y - 6)], shade(col, 0.8), 1.3)
        cv.line([(gx - 132, f - 46), (gx + 132, f - 46)], (214, 228, 238, 0.7), 2.4)   # waterline on the steps
        cv.poly([(gx - 168, f - 4), (gx + 168, f - 4), (gx + 200, f + 78), (gx - 200, f + 78)], fill=shade(BRICK, 1.1), stroke=True)
        for q in range(1, 4):
            y = f - 4 + 82 * q / 4
            cv.line([(gx - 168 - 32 * q / 4, y), (gx + 168 + 32 * q / 4, y)], shade(BRICK, 0.78), 1.5)
        for q in range(-3, 4):
            cv.line([(gx + q * 46, f - 4), (gx + q * 54, f + 78)], shade(BRICK, 0.78), 1.3)
        for sx in (-1, 1):                                                       # end posts
            px = gx + sx * 178
            cv.rect(px - 20, f - 70, 40, 84, fill=shade(BRICK, 0.94), stroke=True, r=4)
            cv.rect(px - 25, f - 80, 50, 14, fill=(214, 200, 184), stroke=True, r=4)

    def _reeds(self, cv, t):
        lo, hi = self._near_range(1.3)
        c = self.width / 2
        for j, x in enumerate((lo + 60, c - 650, c + 640, hi - 60)):                # clumps at the frame edges
            for i in range(4):
                trees.grass_tuft(cv, x + (i - 1.5) * 52, 806, 170 + 70 * rnd(self.seed, j * 9 + i), self.seed + j * 9 + i, t,
                                 col=(70, 104, 62), n=6)

    def _moon(self, cv, t):
        m = self.mood
        mx = self.moon_xy[0]
        for i in range(8):                                                       # broken reflection on the water
            y = 322 + i * 24
            w = (16 + i * 7) * (0.75 + 0.25 * math.sin(t * 1.3 + i * 1.7))
            cv.ellipse(mx + 7 * math.sin(t * 0.7 + i), y, w, 3.2, fill=(214, 216, 200, 0.42 * m.moon * (1 - i / 11)))

    def _hut_glow(self, cv, t):
        hx = self.width * 0.62
        cv.ellipse(hx, self.horizon - 26, 3.4, fill=LAMP)
        cv.glow(hx, self.horizon - 26, 34, LAMP, 0.5)
        cv.ellipse(hx, self.horizon + 24, 2.6, 9, fill=(*LAMP, 0.35))

    def layers(self):
        m = self.mood
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.35), Layer('water', 'bg', self._water, 1.0),
               Layer('ripples', 'bg', self._ripples, 1.0, static=False), Layer('bank', 'bg', self._bank, 1.0)]
        if self.opts.get('reeds', True):
            out.append(Layer('reeds', 'front', self._reeds, 1.3))
        if m.night and self.opts.get('far_hut', True):
            out.append(Layer('hut_glow', 'glow', self._hut_glow, 0.35))
        if self.moon_xy is not None and m.night and m.moon > 0:
            out.append(Layer('moon_reflection', 'glow', self._moon, self.sky_parallax, static=False))
        return out

# ====================================================================== BambooGrove

class BambooGrove(_Outdoor):
    """Dense bamboo grove (bansh-bagan) with an earth path through it - the classic haunted
    stretch.  Dark hollows between the clumps are left for eyes / figures.

    Options: banana=True (banana clump on the right), foreground=True (big dark culms crossing
             the frame edges, swaying), moon=(dx, y) | None (seen through the culms, above the thicket).
    Anchors: gap1, gap2, gap3 (dark hollows at head height, behind the action plane),
             path_left, path_right (path ends), centre, banana.
    Feet: y 570-700.
    """
    name = 'bamboo_grove'
    width = 1920
    horizon = 500
    floor_y = 530
    walk = (570, 700)
    anchors = {'gap1': (470, 400), 'gap2': (1010, 410), 'gap3': (1560, 395), 'path_left': (0, 630),
               'path_right': (1920, 630), 'centre': (960, 630), 'banana': (1740, 560)}

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (150, 70))
        super().__init__(mood_, seed, **opts)

    def _thicket(self, cv, t):
        """Far wall of the grove: near-black hollows with faint culms, sky showing at the top."""
        m, s = self.mood, self.seed
        dark = far(m, (40, 62, 50), 0.18)
        span = self.x1 - self.x0
        cv.rect(self.x0, 170, span, Y1 - 170, fill=dark)
        moon_x = self.moon_xy[0] if self.moon_xy else -9999
        for i in range(int(span / 16)):                                           # feathery canopy edge, sky in the gaps
            ex, ey = self.x0 + span * rnd(s, i + 20), rnd(s, i + 400, 30, 190)
            if abs(ex - moon_x) < 170 and ey < 150:                               # a window for the moon
                continue
            cv.ellipse(ex, ey, rnd(s, i + 800, 40, 120), rnd(s, i + 1200, 16, 46), fill=dark, rot=rnd(s, i + 1600, -25, 25))
        pole = far(m, (96, 120, 80), 0.3)
        for i in range(60):
            x = self.x0 + (self.x1 - self.x0) * rnd(s, i + 60)
            lean = rnd(s, i + 130, -70, 70)
            cv.line([(x, 540), (x + lean * 0.3, 300), (x + lean, 70)], pole, rnd(s, i + 200, 2.5, 5), smooth=True)

    def _mid(self, cv, t):
        s = self.seed
        stem, gaps = (116, 132, 76), [a[0] for k, a in self.anchors.items() if k.startswith('gap')]
        moon_x = self.moon_xy[0] if self.moon_xy else -9999                      # keep a window open for the moon
        x, i = self.x0, 0
        while x < self.x1:
            if all(abs(x - g) > 105 for g in gaps) and abs(x - moon_x) > 150:
                trees.bamboo_clump(cv, x, 548, rnd(s, i + 5, 600, 760), s + i, col=shade(stem, rnd(s, i + 9, 0.8, 1.0)), sway=0,
                                   n=6, spread=0.7, leaves=0.8)
            x += rnd(s, i + 15, 95, 150)
            i += 1
        cv.rect(self.x0, 520, self.x1 - self.x0, 40, fill=(70, 84, 60))

    def _path(self, cv, t):
        s = self.seed
        ground(cv, self.x0, self.x1, self.floor_y, (150, 116, 84), s)
        cv.rect(self.x0, self.floor_y, self.x1 - self.x0, 16, fill=(*shade((70, 84, 60), 0.9), 0.8))
        band = [(self.x0, 592)]
        for k in range(13):
            band.append((self.x0 + (self.x1 - self.x0) * k / 12, 588 + rnd(s, k + 30, -10, 10)))
        for k in range(12, -1, -1):
            band.append((self.x0 + (self.x1 - self.x0) * k / 12, 690 + rnd(s, k + 60, -10, 10)))
        cv.poly(band, fill=(*shade((150, 116, 84), 1.18), 0.7), smooth=True)                     # worn path
        for i in range(90):                                                                      # leaf litter
            lx = self.x0 + (self.x1 - self.x0) * rnd(s, i + 100)
            ly = self.floor_y + 14 + rnd(s, i + 200) * 250
            cv.ellipse(lx, ly, 9, 2.6, fill=(196, 170, 96) if i % 3 else (150, 120, 70), rot=rnd(s, i + 300, -40, 40))
        trees.bamboo_clump(cv, 120, 566, 760, s + 70, sway=0, n=8)
        trees.bamboo_clump(cv, 1300, 560, 740, s + 71, sway=0, n=6, spread=0.6)
        if self.opts.get('banana', True):
            bx, by = self.anchors['banana']
            trees.banana(cv, bx, by, 330, s + 72, sway=0)
            trees.banana(cv, bx + 90, by + 10, 250, s + 73, sway=0)
        for i in range(12):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 400), self.floor_y + rnd(s, i + 420, 6, 30), 30, s + i, sway=0)

    def _front(self, cv, t):
        lo, hi = self._near_range(1.35)
        dark = (60, 78, 52)
        c = self.width / 2
        for i, (x, lean) in enumerate(((lo + 70, 120), (c - 640, 110), (c - 520, -60), (c + 650, -150), (c + 540, 40), (hi - 80, -150))):
            sway = 10 * math.sin(t * 0.6 + i * 1.3)
            pts = [(x, Y1), (x + lean * 0.3, 420), (x + lean + sway, Y0)]
            cv.line(pts, shade(dark, 0.6), 34, smooth=True)
            cv.line(pts, dark, 28, smooth=True)
            for k in range(4):
                y = 700 - k * 190
                cv.line([(x + lean * (Y1 - y) / 900 - 16, y), (x + lean * (Y1 - y) / 900 + 16, y)], shade(dark, 0.6), 3)

    def layers(self):
        out = [self._sky_layer(), Layer('thicket', 'sky', self._thicket, 0.5), Layer('mid', 'bg', self._mid, 0.8),
               Layer('path', 'bg', self._path, 1.0)]
        if self.opts.get('foreground', True):
            out.append(Layer('front', 'front', self._front, 1.35, static=False))
        return out

# ====================================================================== VillageLane

class VillageLane(_Outdoor):
    """Long mud lane through the village (2560 wide, made for walking pans): huts behind
    bamboo fences, a shiuli tree, a tapped date palm with its rasa pot, taal palms, an
    electric pole with sagging wires.

    Options: pole_lamp=False (a bulb on the pole, lit at night), lit_windows=None (None = at
             night), foreground=True (bushes / banana at the frame edges), moon=(dx, y) | None.
    Anchors: pole (base), pole_lamp, shiuli (base), khejur (base), ras_pot, hut1_door,
             hut2_door, hut3_door, lane_left, lane_right, centre.
    Feet: y 570-700.
    """
    name = 'village_lane'
    width = 2560
    horizon = 440
    floor_y = 545
    walk = (570, 700)
    HUTS = ((430, 0.52, 'thatch'), (1290, 0.6, 'tin'), (2140, 0.5, 'thatch'))   # x, scale, roof
    anchors = {'pole': (1640, 548), 'pole_lamp': (1608, 168), 'shiuli': (860, 540), 'khejur': (1960, 540),
               'ras_pot': (1975, 322), 'lane_left': (0, 640), 'lane_right': (2560, 640), 'centre': (1280, 640)}

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (170, 84))
        super().__init__(mood_, seed, **opts)
        lw = opts.get('lit_windows')
        self.lit_windows = self.mood.night if lw is None else bool(lw)
        g = hut_geom()
        for i, (hx, k, _) in enumerate(self.HUTS):
            # door position as seen with the camera centred on it (the hut layer has parallax 0.8)
            self.anchors['hut%d_door' % (i + 1)] = (hx + (g['door'][0] + 75) * k, 500)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 100, far(m, (70, 104, 80), 0.5), self.seed + 2, huts=True)
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 80, fill=far(m, (150, 150, 96), 0.4))

    def _huts(self, cv, t):
        s = self.seed
        y = 500
        cv.rect(self.x0, y - 30, self.x1 - self.x0, 80, fill=shade(GRASS, 0.9))
        trees.palm(cv, 150, y, 600, s + 1, sway=0)
        trees.big_tree(cv, 850, y, 560, s + 2, sway=0)
        trees.bamboo_clump(cv, 1700, y, 560, s + 3, sway=0, col=(110, 136, 80))
        trees.palm(cv, 1820, y, 520, s + 4, sway=0, lean=0.08)
        trees.banana(cv, 2420, y + 6, 300, s + 5, sway=0)
        trees.big_tree(cv, 2620, y, 520, s + 6, sway=0, kind='banyan')
        for i, (hx, k, roof) in enumerate(self.HUTS):
            fence(cv, hx - 420 * k - 150, hx - 420 * k, y + 6, 66, s + 20 + i)
            with cv.at(hx, y + 8, 0, k):
                hut(cv, roof=roof, seed=s + i, posts=False)
            if roof == 'thatch':
                haystack(cv, hx + 460 * k + 70, y + 10, 120, s + i)

    def _lane(self, cv, t):
        s = self.seed
        f = self.floor_y
        cv.rect(self.x0, f - 30, self.x1 - self.x0, 40, fill=GRASS)
        ground(cv, self.x0, self.x1, f, EARTH, s)
        for v, a in ((40, 0.5), (112, 0.4)):                                      # cart ruts
            ys = [f + v + rnd(s, k + 10 * v, -7, 7) for k in range(18)]
            cv.line([(self.x0 + (self.x1 - self.x0) * k / 17, ys[k]) for k in range(18)], (*shade(EARTH, 0.78), a), 5, smooth=True)
        for i in range(22):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), f + rnd(s, i + 320, -12, 8), 30, s + i, sway=0)
        sx, sy = self.anchors['shiuli']
        trees.shiuli(cv, sx, sy, 300, s + 40, sway=0)
        kx, ky = self.anchors['khejur']
        trees.date_palm(cv, kx, ky, 420, s + 3, sway=0, pot=True, lean=0.03)
        trees.bush(cv, 1180, f - 4, 60, s + 42, sway=0)
        trees.bush(cv, 2300, f - 2, 70, s + 43, sway=0)
        fence(cv, 250, 560, f - 6, 60, s + 44)
        self._pole(cv)

    def _pole(self, cv):
        px, py = self.anchors['pole']
        top = py - 440
        cv.limb([(px, py), (px, top)], 13, (112, 96, 84), lw=2)
        cv.limb([(px - 52, top + 36), (px + 52, top + 36)], 8, (112, 96, 84), lw=1.8)
        for dx in (-44, 44):
            cv.rect(px + dx - 4, top + 18, 8, 14, fill=(226, 222, 210), stroke=True, lw=1.4)
        for dx, end, sag in ((-44, self.x0 - 200, 120), (44, self.x1 + 200, 120), (-44, self.x0 - 200, 150), (44, self.x1 + 200, 150)):
            x0_, y0_ = px + dx, top + 18
            pts = [(x0_ + (end - x0_) * u / 14, y0_ + (60 - y0_) * (u / 14) + sag * math.sin(math.pi * u / 14) * 0.5)
                   for u in range(15)]
            cv.line(pts, (44, 40, 44), 1.6)
        lx, ly = self.anchors['pole_lamp']
        cv.line([(px, top + 60), (lx, top + 60), (lx, ly - 14)], (112, 96, 84), 4)
        cv.pie(lx, ly - 4, 18, 12, 180, 360, fill=(90, 96, 100), stroke=True, lw=1.6)
        cv.ellipse(lx, ly, 6, 7, fill=(226, 222, 200), stroke=True, lw=1.4)

    def _front(self, cv, t):
        lo, hi = self._near_range(1.3)
        s = self.seed
        c = self.width / 2
        trees.banana(cv, lo + 60, 850, 380, s + 50, sway=0, col=(84, 124, 70))
        trees.bush(cv, c - 700, 780, 120, s + 51, sway=0, col=(80, 118, 70))
        trees.bush(cv, c + 660, 780, 130, s + 52, sway=0, col=(80, 118, 70))
        trees.banana(cv, hi - 60, 850, 360, s + 55, sway=0, col=(84, 124, 70))

    def _hut_glow(self, cv, t):
        g = hut_geom()
        wx, wy, ww, wh = g['window']
        for hx, k, _ in self.HUTS:
            with cv.at(hx, 508, 0, k):
                cv.rect(wx, wy, ww, wh, fill=LAMP)
                for q in range(1, 5):
                    cv.line([(wx + ww * q / 5, wy), (wx + ww * q / 5, wy + wh)], (0, 0, 0), 5, cap='butt')
                cv.glow(wx + ww / 2, wy + wh / 2, 170, LAMP, 0.32)

    def _lamp_glow(self, cv, t):
        lx, ly = self.anchors['pole_lamp']
        cv.ellipse(lx, ly, 6, 7, fill=(255, 232, 170))
        cv.glow(lx, ly, 120, LAMP, 0.6)

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('huts', 'bg', self._huts, 0.8),
               Layer('lane', 'bg', self._lane, 1.0)]
        if self.opts.get('foreground', True):
            out.append(Layer('front', 'front', self._front, 1.3))
        if self.lit_windows:
            out.append(Layer('hut_glow', 'glow', self._hut_glow, 0.8))
        if self.opts.get('pole_lamp', False) and self.mood.night:
            out.append(Layer('lamp_glow', 'glow', self._lamp_glow, 1.0))
        return out

# ====================================================================== PaddyField

class PaddyField(_Outdoor):
    """Harvested winter paddy fields: stubble rows, raised aal (ridge) paths, haystacks,
    a far village tree line on a low, fog-friendly horizon.  2560 wide.

    Options: scarecrow=True, haystacks=True, foreground=True (stubble at the bottom edge),
             far_lamp=True (one distant lamp at night), moon=(dx, y) | None.
    Anchors: aal_left, aal_right (ends of the main ridge path), centre, scarecrow (base),
             haystack, far_lamp, cross_aal (where a second ridge runs off to the horizon).
    Feet: y 585-700; the main aal runs at y ~ 600-640.
    """
    name = 'paddy_field'
    width = 2560
    horizon = 380
    floor_y = 470
    walk = (585, 700)
    anchors = {'aal_left': (0, 620), 'aal_right': (2560, 620), 'centre': (1280, 620), 'scarecrow': (1760, 566),
               'haystack': (560, 470), 'far_lamp': (1500, 368), 'cross_aal': (1080, 600)}
    STUBBLE = (206, 182, 110)

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (380, 104))
        super().__init__(mood_, seed, **opts)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 4, 74, far(m, (70, 104, 80), 0.6), self.seed + 2, huts=True)
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 110, fill=far(m, self.STUBBLE, 0.5))

    def _midfield(self, cv, t):
        s = self.seed
        cv.rect(self.x0, self.horizon + 30, self.x1 - self.x0, 110, fill=shade(self.STUBBLE, 0.96))
        for y in (self.horizon + 46, self.horizon + 74):
            cv.line([(self.x0, y), (self.x1, y)], (*shade(EARTH, 1.05), 0.7), 3)
        if self.opts.get('haystacks', True):
            hx, hy = self.anchors['haystack']
            haystack(cv, hx, hy, 110, s)
            haystack(cv, hx + 130, hy + 4, 84, s + 1)
            haystack(cv, 2100, hy - 6, 90, s + 2)
        trees.date_palm(cv, 1280, self.horizon + 70, 190, s + 3, sway=0)

    def _field(self, cv, t):
        s = self.seed
        f = self.floor_y
        ground(cv, self.x0, self.x1, f, self.STUBBLE, s, patches=18)
        row, y = 0, f + 16
        while y < Y1:                                                             # stubble rows, bigger when nearer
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
        cv.poly([(cx - 46, cy), (cx + 46, cy), (cx + 250, f - 4), (cx + 232, f - 4)], fill=shade(EARTH, 1.12))   # ridge to the horizon
        cv.rect(self.x0, 596, self.x1 - self.x0, 48, fill=shade(EARTH, 1.12))                                     # main aal
        cv.rect(self.x0, 640, self.x1 - self.x0, 9, fill=shade(EARTH, 0.82))
        cv.line([(self.x0, 596), (self.x1, 596)], shade(EARTH, 1.3), 2)
        for i in range(30):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), 598 + (i % 2) * 48, 20, s + i, sway=0,
                             col=(140, 150, 84))
        if self.opts.get('scarecrow', True):
            self._scarecrow(cv, *self.anchors['scarecrow'])

    @staticmethod
    def _scarecrow(cv, x, y):
        """Kaktarua: crossed bamboo, torn shirt, an upturned clay pot with a painted face."""
        cv.limb([(x, y), (x, y - 250)], 8, DRY_BAMBOO, lw=1.8)
        cv.limb([(x - 100, y - 190), (x + 100, y - 196)], 7, DRY_BAMBOO, lw=1.8)
        cv.poly([(x - 96, y - 204), (x + 96, y - 210), (x + 92, y - 176), (x + 40, y - 172), (x + 46, y - 80), (x + 20, y - 92),
                 (x, y - 76), (x - 22, y - 94), (x - 44, y - 78), (x - 40, y - 170), (x - 94, y - 172)],
                fill=(214, 206, 190), stroke=True, lw=2)
        cv.ellipse(x, y - 248, 34, 30, fill=(70, 50, 44), stroke=True)
        cv.ellipse(x - 12, y - 252, 6, 7, fill=(236, 230, 214))
        cv.ellipse(x + 12, y - 252, 6, 7, fill=(236, 230, 214))
        cv.arc(x, y - 242, 14, 9, 20, 160, (236, 230, 214), 3)

    def _front(self, cv, t):
        lo, hi = self._near_range(1.3)
        n = int((hi - lo) / 120)
        for i in range(n):
            x = lo + (hi - lo) * (i + rnd(self.seed, i + 600)) / n
            trees.grass_tuft(cv, x, 806, rnd(self.seed, i + 630, 70, 140), self.seed + i, sway=0, col=(170, 148, 84), n=6)

    def _glow(self, cv, t):
        lx, ly = self.anchors['far_lamp']
        fl = 1 + 0.15 * math.sin(t * 7.0) + 0.1 * math.sin(t * 17.0 + 2)
        cv.ellipse(lx, ly, 2.6, fill=LAMP)
        cv.glow(lx, ly, 30 * fl, LAMP, 0.6)

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('midfield', 'bg', self._midfield, 0.6),
               Layer('field', 'bg', self._field, 1.0)]
        if self.opts.get('foreground', True):
            out.append(Layer('front', 'front', self._front, 1.3))
        if self.mood.night and self.opts.get('far_lamp', True):
            out.append(Layer('far_lamp', 'glow', self._glow, 0.3, static=False))
        return out

# ====================================================================== RailwayPlatform

class RailwayPlatform(_Outdoor):
    """Small rural railway station seen from across the tracks: station house with a tin
    shed, yellow name board, bench, lamp post, picket fence, semaphore signal; the rails run
    along the bottom of the frame.  2560 wide.

    Options: name='শ্রীরামপুর' (station name, Bengali), name_en='SRIRAMPUR', signal='red' | 'green',
             lamps=None (None = lit at night), moon=(dx, y) | None.
    Anchors: board (centre of the name board), bench (seat top centre), bench_floor (feet of
             someone seated), lamp (lamp head), lamp_base, signal (light), door (station door
             threshold), ticket (ticket window centre), edge (platform edge centre),
             track (between the rails), platform_left, platform_right (ends of the platform top).
    wall = the station house front (shadows of people on the platform); ground shadows stay on
    the platform top.  Feet: y 488-540 on the platform (people stand above the tracks).
    """
    name = 'railway_platform'
    width = 2560
    horizon = 340
    floor_y = 470
    walk = (488, 540)
    wall = (700, 1460, 470, 232)                                  # station house front, under the shed
    openings = ((985, 286, 110, 84), (1285, 250, 100, 100))      # ticket window, office window
    ground = ((-4000, 470, 6300, 80),)                           # the platform top only (not the track bed)
    anchors = {'board': (1930, 300), 'bench': (1330, 424), 'bench_floor': (1330, 492), 'lamp': (520, 196),
               'lamp_base': (520, 478), 'signal': (2440, 150), 'door': (840, 474), 'ticket': (1040, 322),
               'edge': (1280, 548), 'track': (1280, 668), 'platform_left': (60, 510), 'platform_right': (2300, 510)}
    WALL = (218, 176, 104)

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (-380, 96))
        super().__init__(mood_, seed, **opts)
        lamps = opts.get('lamps')
        self.lamps = self.mood.night if lamps is None else bool(lamps)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 96, far(m, (70, 104, 80), 0.55), self.seed + 2)
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 160, fill=far(m, GRASS, 0.45))

    def _trees(self, cv, t):
        s = self.seed
        trees.big_tree(cv, 330, 470, 520, s + 1, sway=0, kind='banyan')
        trees.palm(cv, 1680, 470, 560, s + 2, sway=0)
        trees.date_palm(cv, 2240, 470, 380, s + 3, sway=0)
        trees.big_tree(cv, 2700, 470, 480, s + 4, sway=0)
        trees.bamboo_clump(cv, -40, 470, 520, s + 5, sway=0, col=(110, 136, 80))

    def _station(self, cv, t):
        s = self.seed
        f = self.floor_y
        o = self.opts
        for x in range(int(self.x0), 2330, 34):                                   # picket fence behind the platform
            cv.rect(x, f - 84, 12, 86, fill=(226, 220, 204), stroke=(120, 110, 100), lw=1.2)
        cv.rect(self.x0, f - 60, 2330 - self.x0, 8, fill=(206, 200, 186))
        # station house
        cv.rect(700, 196, 760, f - 196, fill=self.WALL, stroke=True)
        cv.rect(701, f - 70, 758, 70, fill=(160, 78, 60))
        _plank_door(cv, 770, f - 290, 140, 290, col=(74, 110, 96), frame=(58, 80, 72))
        _barred_window(cv, 985, 286, 110, 84, bars=3, shutters=False, interior=(52, 40, 36), frame=(58, 80, 72))
        cv.rect(975, 384, 130, 12, fill=(58, 80, 72), stroke=True, lw=1.8)
        cv.rect(990, 242, 100, 28, fill=(40, 60, 110), stroke=True, lw=1.6, r=3)
        put_text(cv, 'টিকিট', 1040, 256, 24, fill=(244, 240, 226))
        _barred_window(cv, 1285, 250, 100, 100, bars=3, shutters=False, interior=(52, 40, 36), frame=(58, 80, 72))
        # tin shed over the platform
        shed = [(640, 130), (1520, 130), (1570, 206), (590, 206)]
        cv.poly(shed, fill=(150, 96, 80), stroke=True)
        for k in range(46):
            u = k / 45
            cv.line([(640 + 880 * u, 132), (590 + 980 * u, 204)], (120, 74, 62), 1.6)
        cv.rect(590, 204, 980, 12, fill=(96, 60, 46), stroke=True, lw=1.8)
        for q in range(49):                                                       # valance
            x = 592 + q * 20
            cv.poly([(x, 216), (x + 20, 216), (x + 10, 232)], fill=(110, 70, 54))
        for px in (616, 1160, 1544):
            cv.limb([(px, f + 4), (px, 216)], 11, (78, 84, 90), lw=2)
        cv.rect(1166, 178, 170, 50, fill=(246, 206, 70), stroke=True, lw=2, r=3)   # hanging board
        put_text(cv, o.get('name', 'শ্রীরামপুর'), 1251, 203, 34, fill=(24, 22, 22))
        # platform
        ground(cv, 2280, self.x1, f - 6, shade(GRASS, 0.94), s + 7, y1=f + 140)
        cv.rect(self.x0, f, 2300 - self.x0, 80, fill=(176, 166, 152))
        cv.poly([(2300, f), (2420, f + 132), (2300, f + 132)], fill=(176, 166, 152))   # end ramp
        for i in range(16):
            cv.ellipse(self.x0 + 2400 * rnd(s, i + 80), f + 14 + 60 * rnd(s, i + 90), rnd(s, i + 100, 50, 150), 7,
                       fill=(*shade((176, 166, 152), 0.86), 0.4))
        cv.rect(self.x0, f + 78, 2300 - self.x0, 10, fill=(236, 226, 190))        # edge line
        cv.rect(self.x0, f + 88, 2300 - self.x0, 46, fill=shade(BRICK, 0.8))
        for x in range(int(self.x0), 2300, 46):
            cv.line([(x, f + 88), (x, f + 134)], shade(BRICK, 0.6), 1.3)
        cv.line([(self.x0, f + 111), (2300, f + 111)], shade(BRICK, 0.6), 1.3)
        self._bench(cv, *self.anchors['bench'])
        self._lamp_post(cv)
        self._board(cv)
        # track bed
        cv.rect(self.x0, f + 132, self.x1 - self.x0, Y1 - f - 132, fill=(124, 112, 104))
        for i in range(150):
            cv.ellipse(self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), f + 140 + rnd(s, i + 500) * 180, 5, 3,
                       fill=shade((124, 112, 104), 0.8 if i % 2 else 1.2))
        for x in range(int(self.x0), int(self.x1), 64):                           # sleepers
            cv.poly([(x, 636), (x + 22, 636), (x + 14, 704), (x - 12, 704)], fill=(84, 66, 56))
        for y in (640, 698):
            cv.rect(self.x0, y, self.x1 - self.x0, 7, fill=(170, 172, 180))
            cv.rect(self.x0, y + 7, self.x1 - self.x0, 5, fill=(70, 62, 62))
        self._signal(cv)

    @staticmethod
    def _bench(cv, x, y):
        for sx in (-78, 78):
            cv.rect(x + sx - 5, y, 10, 50, fill=(70, 74, 80), stroke=True, lw=1.6)
        cv.rect(x - 96, y - 58, 192, 14, fill=(96, 120, 96), stroke=True, lw=1.8, r=3)
        cv.rect(x - 96, y - 36, 192, 14, fill=(96, 120, 96), stroke=True, lw=1.8, r=3)
        cv.rect(x - 100, y - 6, 200, 14, fill=(110, 136, 108), stroke=True, lw=1.8, r=3)

    def _lamp_post(self, cv):
        lx, ly = self.anchors['lamp']
        bx, by = self.anchors['lamp_base']
        cv.limb([(bx, by), (bx, ly + 30)], 9, (70, 78, 84), lw=2)
        cv.rect(bx - 10, by - 20, 20, 22, fill=(70, 78, 84), stroke=True, lw=1.8, r=3)
        cv.poly([(lx - 16, ly + 30), (lx + 16, ly + 30), (lx + 22, ly - 12), (lx - 22, ly - 12)], fill=(214, 214, 200), stroke=True, lw=2)
        cv.poly([(lx - 28, ly - 12), (lx + 28, ly - 12), (lx, ly - 36)], fill=(70, 78, 84), stroke=True, lw=2)

    def _board(self, cv):
        bx, by = self.anchors['board']
        o = self.opts
        for sx in (-150, 150):
            cv.rect(bx + sx - 8, by - 70, 16, self.floor_y + 10 - by + 70, fill=(236, 232, 220), stroke=True, lw=1.8)
        cv.rect(bx - 190, by - 64, 380, 128, fill=(246, 206, 70), stroke=True, lw=2.4, r=4)
        cv.rect(bx - 180, by - 54, 360, 108, stroke=(24, 22, 22), lw=3, r=2)
        put_text(cv, o.get('name', 'শ্রীরামপুর'), bx, by - 14, 62, fill=(24, 22, 22))
        put_text(cv, o.get('name_en', 'SRIRAMPUR'), bx, by + 32, 26, fill=(24, 22, 22))

    def _signal(self, cv):
        sx, sy = self.anchors['signal']
        cv.limb([(sx, 640), (sx, sy - 30)], 10, (226, 222, 210), lw=2)
        for k in range(5):
            cv.rect(sx - 5, 600 - k * 90, 10, 40, fill=(40, 40, 44))
        up = self.opts.get('signal', 'red') == 'green'
        arm = [(sx, sy - 14), (sx + 96, sy - 14 - (40 if up else 0)), (sx + 96, sy + 6 - (40 if up else 0)), (sx, sy + 6)]
        cv.poly(arm, fill=(200, 52, 44), stroke=True, lw=2)
        cv.line([(sx + 70, sy - 12 - (29 if up else 0)), (sx + 70, sy + 4 - (29 if up else 0))], (240, 236, 226), 8, cap='butt')
        cv.rect(sx - 26, sy - 6, 22, 30, fill=(40, 40, 44), stroke=True, lw=1.6, r=4)
        cv.ellipse(sx - 15, sy + 8, 7, fill=(60, 30, 30))

    def _glow(self, cv, t):
        lx, ly = self.anchors['lamp']
        fl = 1 + 0.04 * math.sin(t * 9.0) + 0.03 * math.sin(t * 21.0 + 1)
        cv.poly([(lx - 14, ly + 28), (lx + 14, ly + 28), (lx + 19, ly - 10), (lx - 19, ly - 10)], fill=(255, 226, 160))
        cv.glow(lx, ly + 8, 150 * fl, LAMP, 0.55)
        cv.rect(985, 286, 110, 84, fill=(214, 160, 84))
        for q in range(1, 4):
            cv.line([(985 + 110 * q / 4, 286), (985 + 110 * q / 4, 370)], (0, 0, 0), 5, cap='butt')
        cv.line([(985, 328), (1095, 328)], (0, 0, 0), 4, cap='butt')
        cv.glow(1040, 328, 120, LAMP, 0.25)
        sx, sy = self.anchors['signal']
        col = (90, 255, 140) if self.opts.get('signal', 'red') == 'green' else (255, 70, 50)
        cv.ellipse(sx - 15, sy + 8, 6, fill=col)
        cv.glow(sx - 15, sy + 8, 46, col, 0.6)

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('trees', 'bg', self._trees, 0.75),
               Layer('station', 'bg', self._station, 1.0)]
        if self.lamps:
            out.append(Layer('lamps', 'glow', self._glow, 1.0, static=False))
        return out

# ====================================================================== SchoolVeranda

class SchoolVeranda(_Outdoor):
    """Village primary school: long lime-washed building with a pillared veranda, green
    classroom doors, barred windows, the hanging bell, a flag pole in the yard.  1920 wide.

    Options: name='রামনগর প্রাথমিক বিদ্যালয়' (board text), lit_window=False (one classroom
             window glowing - somebody is in there at night), flag=False, tree=True,
             moon=(dx, y) | None.
    Anchors: door1, door2, door3 (thresholds on the veranda), window1, window2 (centres),
             bell, steps (foot of the steps), veranda (standing spot), flagpole (base),
             yard (centre of the playground), board.
    wall = the classroom wall (shadows of people on the veranda).  Feet: y 570-700 in the
    yard, y ~ 500 on the veranda.
    """
    name = 'school_veranda'
    width = 1920
    horizon = 420
    floor_y = 540
    walk = (570, 700)
    wall = (160, 1760, 470, 156)
    openings = ((655, 210, 130, 120), (1135, 210, 130, 120))     # the two barred windows
    anchors = {'door1': (480, 474), 'door2': (960, 474), 'door3': (1440, 474), 'window1': (720, 270),
               'window2': (1200, 270), 'bell': (312, 262), 'steps': (960, 566), 'veranda': (720, 500),
               'flagpole': (1830, 572), 'yard': (960, 640), 'board': (960, 96)}
    LIME = (228, 210, 162)

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (-700, 90))
        super().__init__(mood_, seed, **opts)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 130, far(m, (70, 104, 80), 0.5), self.seed + 2)
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 140, fill=far(m, GRASS, 0.45))

    def _side(self, cv, t):
        s = self.seed
        if self.opts.get('tree', True):
            trees.big_tree(cv, 20, 540, 640, s + 1, sway=0)
        trees.palm(cv, 1900, 530, 560, s + 2, sway=0, lean=-0.05)
        trees.bush(cv, 1840, 548, 70, s + 3, sway=0)

    def _school(self, cv, t):
        s = self.seed
        o = self.opts
        cv.rect(160, 150, 1600, 320, fill=self.LIME, stroke=True)
        cv.rect(161, 400, 1598, 70, fill=(156, 74, 58))
        for i in range(8):                                                        # damp stains
            cv.ellipse(200 + 1500 * rnd(s, i + 5), 190 + 180 * rnd(s, i + 15), rnd(s, i + 25, 30, 80), rnd(s, i + 35, 20, 60),
                       fill=(170, 160, 120, 0.2))
        for dx in (480, 960, 1440):
            _plank_door(cv, dx - 75, 172, 150, 298, col=(74, 120, 98), frame=(52, 84, 70), hasp=True)
        for wx in (720, 1200):
            _barred_window(cv, wx - 65, 210, 130, 120, bars=4, shutters=False, interior=(48, 40, 38), frame=(52, 84, 70))
        cv.rect(161, 151, 1598, 60, fill=(40, 24, 20, 0.2))
        roof = [(96, 156), (150, 36), (1770, 36), (1824, 156)]
        cv.poly(roof, fill=(172, 88, 66), stroke=True)
        for k in range(82):
            u = k / 81
            cv.line([(150 + 1620 * u, 38), (96 + 1728 * u, 154)], (136, 64, 50), 1.6)
        cv.rect(96, 152, 1728, 14, fill=(96, 60, 46), stroke=True, lw=1.8)
        bx, by = self.anchors['board']
        cv.rect(bx - 300, by - 36, 600, 72, fill=(40, 70, 120), stroke=True, lw=2.4, r=4)
        cv.rect(bx - 292, by - 28, 584, 56, stroke=(236, 232, 220), lw=2, r=2)
        put_text(cv, o.get('name', 'রামনগর প্রাথমিক বিদ্যালয়'), bx, by, 44, fill=(244, 240, 228))
        # veranda plinth, steps, pillars
        cv.rect(120, 470, 1680, 44, fill=(196, 186, 170), stroke=True)
        cv.rect(121, 506, 1678, 34, fill=(150, 72, 58), stroke=True, lw=2)
        cv.rect(876, 514, 168, 28, fill=(186, 176, 162), stroke=True, lw=2)
        cv.rect(856, 540, 208, 24, fill=(176, 166, 152), stroke=True, lw=2)
        for px in (230, 590, 850, 1070, 1330, 1690):
            cv.rect(px - 17, 166, 34, 344, fill=(236, 222, 184), stroke=True, lw=2)
            cv.rect(px - 22, 166, 44, 14, fill=(214, 198, 160), stroke=True, lw=1.8)
            cv.rect(px - 22, 492, 44, 18, fill=(160, 80, 62), stroke=True, lw=1.8)
        blx, bly = self.anchors['bell']
        cv.line([(blx, 166), (blx, bly - 26)], (90, 70, 50), 2.2)
        cv.ellipse(blx, bly, 28, fill=(206, 164, 72), stroke=True)
        cv.ellipse(blx, bly, 17, stroke=(160, 120, 50), lw=2)
        cv.line([(blx + 40, 166), (blx + 44, bly + 6)], (90, 70, 50), 1.6)
        cv.limb([(blx + 44, bly + 4), (blx + 46, bly + 44)], 7, WOOD, lw=1.6)

    def _yard(self, cv, t):
        s = self.seed
        ground(cv, self.x0, self.x1, self.floor_y, (202, 172, 128), s)
        cv.rect(self.x0, self.floor_y - 24, 130 - self.x0, 30, fill=GRASS)
        cv.rect(1800, self.floor_y - 24, self.x1 - 1800, 30, fill=GRASS)
        cv.poly([(880, 564), (1040, 564), (1180, Y1), (760, Y1)], fill=(*shade((202, 172, 128), 1.12), 0.7))
        for i in range(14):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), self.floor_y + rnd(s, i + 320, 0, 22), 26, s + i, sway=0)
        fx, fy = self.anchors['flagpole']
        cv.rect(fx - 30, fy - 16, 60, 18, fill=(196, 186, 170), stroke=True, lw=1.8, r=3)
        cv.limb([(fx, fy - 14), (fx, fy - 440)], 7, (226, 222, 210), lw=1.8)
        cv.ellipse(fx, fy - 444, 6, fill=(206, 164, 72), stroke=True, lw=1.6)
        if self.opts.get('flag', False):
            cv.poly([(fx + 4, fy - 432), (fx + 96, fy - 424), (fx + 92, fy - 372), (fx + 4, fy - 380)], fill=(236, 232, 220), stroke=True, lw=1.8)
            cv.poly([(fx + 4, fy - 432), (fx + 96, fy - 424), (fx + 95, fy - 407), (fx + 4, fy - 415)], fill=(232, 140, 60))
            cv.poly([(fx + 4, fy - 397), (fx + 93, fy - 389), (fx + 92, fy - 372), (fx + 4, fy - 380)], fill=(80, 140, 84))

    def _glow(self, cv, t):
        wx, wy = self.anchors['window2']
        fl = 1 + 0.05 * math.sin(t * 8.0) + 0.04 * math.sin(t * 19.0 + 1)
        cv.rect(wx - 65, wy - 60, 130, 120, fill=tuple(min(255, c * fl) for c in (226, 170, 90)))
        for q in range(1, 5):
            cv.line([(wx - 65 + 26 * q, wy - 60), (wx - 65 + 26 * q, wy + 60)], (0, 0, 0), 5, cap='butt')
        cv.line([(wx - 65, wy), (wx + 65, wy)], (0, 0, 0), 4, cap='butt')
        cv.glow(wx, wy, 190 * fl, LAMP, 0.3)

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.35), Layer('side', 'bg', self._side, 0.85),
               Layer('school', 'bg', self._school, 1.0), Layer('yard', 'bg', self._yard, 1.0)]
        if self.opts.get('lit_window', False):
            out.append(Layer('window_glow', 'glow', self._glow, 1.0, static=False))
        return out

# ------------------------------------------------------------------ registry

SETS = {cls.name: cls for cls in (TinRoom, MudHouse, Courtyard, PondGhat, BambooGrove, VillageLane, PaddyField,
                                  RailwayPlatform, SchoolVeranda)}


def make_set(name, mood='night', seed=0, **opts) -> SetBase:
    """Build a set by registry name, e.g. make_set('pond_ghat', 'fog_night', far_hut=False)."""
    return SETS[name](mood, seed, **opts)
