"""sets_extra.py - sets added for episode 2 «ভাগ», registered into house.sets.SETS (make_set finds them).

    bamboo_lane   কাঁচা রাস্তা by the বাঁশঝাড়: a long earth road for bicycle rides (3200 wide), open fields at
                  both ends, a dense bamboo grove in the middle whose culms arch over the road; the road is the
                  ground (moon shadows fall on it), `road` = (y_top, y_bottom) of the band
    road_top      a straight-down insert plate of that road: dust, two ruts, leaves, grass verges, optional
                  bamboo-shade stripes - for long shadows, footprints, a dropped thing
    haat          হাট at dusk: a row of stalls under tarp / thatch awnings, crowd silhouettes, কুপি lamps
                  (glow + add_lamps), the fish seller's spot with baskets in front
    kitchen       রান্নাঘর: soot-dark mud room, clay chula at the left, pot shelf, a hook on the wall, a dark
                  doorway to the yard at the right (a wall for shadows, the doorway is an opening)
    town_street   a small-town street today: shop shutters and lit signs-without-words, flats above, sodium
                  street lamps, a footpath; `lamps` anchors for add_lamps
    town_flat     a flat in town at night: painted wall, a window on lit buildings, a table, a sofa arm

Same contract as sets.py: daylight albedo colours, the renderer applies the mood and the lamps.
"""
from __future__ import annotations

import math

from . import trees
from .gfx import clamp, mix, shade
from .sets import (DRY_BAMBOO, EARTH, GRASS, LAMP, MUD, MUD_DARK, PAD, SETS, WOOD, WOOD_DARK, Y0, Y1, _Outdoor, far,
                   ground, paint_sky)
from .stage import Layer, SetBase
from .trees import rnd

DUST = (198, 170, 128)


def _culm(cv, p0, p1, p2, w, col, nodes=60.0):
    """One curved bamboo culm through three points with node rings and a few leaf sprays at the top."""
    cv.line([p0, p1, p2], shade(col, 0.62), w + 3, smooth=True)
    cv.line([p0, p1, p2], col, w, smooth=True)
    for u in (0.2, 0.36, 0.52, 0.66, 0.8):
        x = (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0]
        y = (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]
        cv.line([(x - w * 0.7, y), (x + w * 0.7, y)], shade(col, 0.6), 2)


def _leaf_spray(cv, x, y, r, seed, col, droop=1.0):
    for i in range(9):
        a = math.radians(rnd(seed, i, 200, 340)) if droop < 0 else math.radians(rnd(seed, i, 20, 160))
        ln = r * rnd(seed, i + 30, 0.5, 1.0)
        tip = (x + math.cos(a) * ln, y + math.sin(a) * ln * 0.6 + r * 0.25)
        mid = ((x + tip[0]) / 2, (y + tip[1]) / 2 - 4)
        cv.poly([(x, y), (mid[0] + 3, mid[1] - 3), tip, (mid[0] - 3, mid[1] + 3)], fill=shade(col, rnd(seed, i + 60, 0.8, 1.15)),
                smooth=True)

# ====================================================================== BambooLane


class BambooLane(_Outdoor):
    """A long earth road beside a bamboo grove, made for bicycle rides (pan with the bike).

    x 0-1100: open fields behind the road (the হাট side); x 1100-2500: the grove - clumps right behind the road,
    culms arching over it from both sides (the front layer), the road striped with bamboo shade when
    stripes=True; x 2500-3200: fields again, home side (a far lamp of the village).

    Options: moon=(dx, y) (default high left: shadows fall right and toward the camera), stripes=True,
             foreground=True, far_lamp=True.
    Anchors: road_left (0, 580), road_right (3200, 580), grove_in (1180, 580), grove_mid (1800, 580),
             grove_out (2480, 580), hollow (1800, 350: dark gap above the road in the grove), home_lamp.
    road = (522, 676): the earth band (the ground for shadows); feet / wheels at y 550-620.
    """
    name = 'bamboo_lane'
    width = 3200
    horizon = 380
    floor_y = 450
    walk = (550, 620)
    road = (522, 676)
    GROVE = (1100, 2500)
    anchors = {'road_left': (0, 580), 'road_right': (3200, 580), 'grove_in': (1180, 580), 'grove_mid': (1800, 580),
               'grove_out': (2480, 580), 'hollow': (1800, 350), 'home_lamp': (2950, 342), 'centre': (1600, 580)}

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', (-1150, 96))
        super().__init__(mood_, seed, **opts)
        self.ground = [(-4000.0, float(self.road[0]) - 6, 8000.0 + self.width, float(self.road[1] - self.road[0]) + 100)]

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 4, 80, far(m, (64, 96, 76), 0.55), self.seed + 2, huts=True)
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 100, fill=far(m, (190, 170, 104), 0.45))

    def _mid(self, cv, t):
        """Field strip behind the road, the grove's clumps and a dark hollow."""
        s = self.seed
        g0, g1 = self.GROVE
        cv.rect(self.x0, self.horizon + 40, self.x1 - self.x0, self.floor_y - self.horizon + 120, fill=(170, 156, 96))
        for y in (self.horizon + 60, self.horizon + 92):
            cv.line([(self.x0, y), (self.x1, y)], (*shade(EARTH, 1.05), 0.6), 3)
        dark = (36, 52, 40)
        prof = lambda u: 490 - (490 - Y0) * clamp(min(u, 1 - u) / 0.22) ** 0.7    # canopy top: full height inside
        cv.poly([(g0 + (g1 - g0) * k / 40, prof(k / 40)) for k in range(41)] + [(g1, 500), (g0, 500)], fill=dark)
        for i in range(60):                                                      # feathery edge on the two slopes
            u = rnd(s, i + 900, 0.0, 0.24)
            u = u if i % 2 else 1 - u
            ex = g0 + (g1 - g0) * u
            cv.ellipse(ex, prof(u) + rnd(s, i + 940, -10, 50), rnd(s, i + 980, 40, 100), rnd(s, i + 1020, 24, 60), fill=dark,
                       rot=rnd(s, i + 1060, -35, 35))
        x, i = g0 - 40, 0
        hx = self.anchors['hollow'][0]
        while x < g1 + 40:
            if abs(x - hx) > 120:
                trees.bamboo_clump(cv, x, 496, rnd(s, i + 5, 560, 720), s + i, col=shade((112, 132, 74), rnd(s, i + 9, 0.8, 1.0)),
                                   sway=0, n=7, spread=0.75, leaves=0.9)
            x += rnd(s, i + 15, 90, 140)
            i += 1
        cv.ellipse(hx, 360, 90, 120, fill=shade(dark, 0.55))                    # the hollow in the grove
        for k, bx in enumerate((g0 - 500, g0 - 300, g1 + 260, g1 + 520)):        # odd clumps in the open stretch
            trees.bamboo_clump(cv, bx, 490, 460, s + 40 + k, sway=0, n=5, spread=0.6, col=(118, 138, 80))
        trees.palm(cv, 420, 478, 520, s + 50, sway=0)
        trees.banana(cv, 2700, 496, 280, s + 51, sway=0)
        trees.banana(cv, 2780, 500, 220, s + 52, sway=0)

    def _road(self, cv, t):
        s = self.seed
        r0, r1 = self.road
        cv.rect(self.x0, self.floor_y + 30, self.x1 - self.x0, r0 - self.floor_y - 30 + 10, fill=GRASS)
        ground(cv, self.x0, self.x1, r0, DUST, s, patches=26)
        cv.rect(self.x0, r1, self.x1 - self.x0, Y1 - r1, fill=shade(GRASS, 0.92))
        top = [(self.x0 + (self.x1 - self.x0) * k / 30, r0 + rnd(s, k + 10, -5, 5)) for k in range(31)]
        cv.line(top, shade(GRASS, 0.8), 6, smooth=True)
        bot = [(self.x0 + (self.x1 - self.x0) * k / 30, r1 + rnd(s, k + 40, -6, 6)) for k in range(31)]
        cv.poly(bot + [(self.x1, Y1), (self.x0, Y1)], fill=shade(GRASS, 0.92), smooth=False)
        for v, a in ((28, 0.45), (92, 0.40)):                                    # two cart ruts
            ys = [r0 + v + rnd(s, k + 10 * v, -5, 5) for k in range(30)]
            cv.line([(self.x0 + (self.x1 - self.x0) * k / 29, ys[k]) for k in range(30)], (*shade(DUST, 0.8), a), 7, smooth=True)
        for i in range(140):                                                     # pebbles and dry bamboo leaves
            lx = self.x0 + (self.x1 - self.x0) * rnd(s, i + 100)
            ly = r0 + 6 + rnd(s, i + 200) * (r1 - r0 - 10)
            if self.GROVE[0] - 200 < lx < self.GROVE[1] + 200 or i % 4 == 0:
                cv.ellipse(lx, ly, 8, 2.2, fill=(186, 160, 96) if i % 3 else (150, 124, 72), rot=rnd(s, i + 300, -40, 40))
        for i in range(60):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 400), r0 - rnd(s, i + 420, 0, 8), 24, s + i, sway=0,
                             col=(110, 140, 80))
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 500), r1 + rnd(s, i + 520, 2, 40), 30, s + i + 7, sway=0,
                             col=(104, 134, 76))
        if self.opts.get('stripes', True):                                       # moon-shade of the culms on the road
            g0, g1 = self.GROVE
            for i in range(26):
                x = g0 + (g1 - g0) * (i + rnd(s, i + 700, -0.3, 0.3)) / 26
                w_ = rnd(s, i + 740, 26, 70)
                cv.poly([(x, r0), (x + w_, r0), (x + w_ + 60, r1), (x + 60, r1)], fill=(20, 26, 30, 0.30))

    def _front(self, cv, t):
        """Culms leaning in over the road in the grove stretch + verge grass along the bottom."""
        lo, hi = self._near_range(1.25)
        s = self.seed
        g0, g1 = self.GROVE
        col = (92, 112, 66)
        k = 1.25
        c = self.width / 2
        for i in range(6):
            bx = c + ((g0 + (g1 - g0) * (i + 0.5) / 6) - c) * k
            sway = 8 * math.sin(t * 0.7 + i * 1.1)
            lean = 380 * (1 if i % 2 else -1) * rnd(s, i + 50, 0.6, 1.0)
            _culm(cv, (bx, Y1 + 20), (bx + lean * 0.2, 300), (bx + lean + sway, -40), rnd(s, i + 60, 14, 22), shade(col, rnd(s, i + 70, 0.75, 1.0)))
            _leaf_spray(cv, bx + lean + sway, -20, 160, s + i, shade(col, 0.9))
        n = int((hi - lo) / 110)
        for i in range(n):
            x = lo + (hi - lo) * (i + rnd(s, i + 600)) / n
            trees.grass_tuft(cv, x, 790, rnd(s, i + 630, 60, 120), s + i, sway=0, col=(96, 122, 70), n=6)

    def _glow(self, cv, t):
        lx, ly = self.anchors['home_lamp']
        fl = 1 + 0.15 * math.sin(t * 7.0) + 0.1 * math.sin(t * 17.0 + 2)
        cv.ellipse(lx, ly, 2.6, fill=LAMP)
        cv.glow(lx, ly, 30 * fl, LAMP, 0.6)

    def road_pool(self, cv, t):
        """Shape of the moonlit road (for s.pool(set_.road_pool, moon=True))."""
        r0, r1 = self.road
        cv.rect(self.x0 - 400, r0, self.x1 - self.x0 + 800, Y1 - r0 + 100, fill=(255, 255, 255))

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('mid', 'bg', self._mid, 0.85),
               Layer('road', 'bg', self._road, 1.0)]
        if self.opts.get('foreground', True):
            out.append(Layer('front', 'front', self._front, 1.25, static=False))
        if self.mood.night and self.opts.get('far_lamp', True):
            out.append(Layer('far_lamp', 'glow', self._glow, 0.3, static=False))
        return out

# ====================================================================== RoadTop


class RoadTop(SetBase):
    """Top-down insert plate of the earth road (as in bamboo_lane), running left -> right (band y 200-560):
    dust, two ruts, pebbles and dry bamboo leaves, grass verges.  For long shadows (ShadowPlay with dz=0
    lays a figure flat along the road), wheel tracks, wet footprints.

    Options: stripes=False (bamboo-shade stripes across the road), wet=False (darker damp dust).
    Anchors: left (0, 380), centre (800, 380), right (1600, 380), rut1 (0, 300), rut2 (0, 460).
    No horizon and no sky: the whole plate is ground and takes shadows.  1600 wide; walk = (220, 540).
    """
    name = 'road_top'
    width = 1600
    indoor = False
    floor_y = -100
    walk = (220, 540)
    ROAD = (200, 560)
    anchors = {'left': (0, 380), 'centre': (800, 380), 'right': (1600, 380), 'rut1': (0, 300), 'rut2': (0, 460)}

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD
        self.moon_xy = None

    def _plate(self, cv, t):
        s = self.seed
        r0, r1 = self.ROAD
        col = shade(DUST, 0.82) if self.opts.get('wet') else DUST
        cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=shade(GRASS, 0.9))
        top = [(self.x0 + (self.x1 - self.x0) * k / 24, r0 + rnd(s, k + 10, -10, 10)) for k in range(25)]
        bot = [(self.x0 + (self.x1 - self.x0) * k / 24, r1 + rnd(s, k + 40, -10, 10)) for k in range(25)]
        cv.poly(top + bot[::-1], fill=col, smooth=True)
        with cv.clip(pts=top + bot[::-1], smooth=True):
            for i in range(50):
                px, py = self.x0 + (self.x1 - self.x0) * rnd(s, i + 200), r0 + (r1 - r0) * rnd(s, i + 240)
                cv.ellipse(px, py, rnd(s, i + 280, 40, 140), rnd(s, i + 320, 14, 40),
                           fill=(*(shade(col, 0.86) if i % 2 else shade(col, 1.1)), 0.35), rot=rnd(s, i + 360, -10, 10))
            for v in (300, 460):
                ys = [v + rnd(s, k + v, -4, 4) for k in range(20)]
                cv.line([(self.x0 + (self.x1 - self.x0) * k / 19, ys[k]) for k in range(20)], (*shade(col, 0.74), 0.6), 16, smooth=True)
            for i in range(160):
                lx, ly = self.x0 + (self.x1 - self.x0) * rnd(s, i + 400), r0 + (r1 - r0) * rnd(s, i + 440)
                if i % 3:
                    cv.ellipse(lx, ly, rnd(s, i + 480, 1.5, 4), fill=shade(col, rnd(s, i + 500, 0.6, 1.2)))
                else:
                    cv.ellipse(lx, ly, 13, 3, fill=(186, 158, 94), rot=rnd(s, i + 520, -60, 60))
            if self.opts.get('stripes'):
                for i in range(12):
                    x = self.x0 + (self.x1 - self.x0) * (i + rnd(s, i + 700, -0.3, 0.3)) / 12
                    cv.poly([(x, Y0), (x + 50, Y0), (x + 110, Y1), (x + 60, Y1)], fill=(20, 26, 30, 0.28))
        for i in range(70):
            y = (r0 - rnd(s, i + 600, 10, 160)) if i % 2 else (r1 + rnd(s, i + 600, 10, 220))
            x = self.x0 + (self.x1 - self.x0) * rnd(s, i + 640)
            r = rnd(s, i + 680, 16, 34)
            for j in range(7):
                a = 2 * math.pi * j / 7 + rnd(s, i, 0, 1)
                cv.line([(x, y), (x + math.cos(a) * r, y + math.sin(a) * r * 0.9)], shade((104, 134, 76), rnd(s, i + j, 0.8, 1.2)), 3.2)

    def road_pool(self, cv, t):
        cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=(255, 255, 255))

    def layers(self):
        return [Layer('plate', 'bg', self._plate, 1.0)]

# ====================================================================== Haat


class Haat(_Outdoor):
    """The weekly হাট at dusk: a row of stalls under tarp / thatch awnings on bamboo poles, piles of greens and
    pots, a crowd of shawled silhouettes in the back (they sway a little), কুপি lamps flickering at every
    stall, and in front the fish seller's spot - a mat, a big flat basket and two round ones.

    Options: crowd=True, lamps=True (the kupi glows; add real light with add_lamps(shot)), moon=None.
    Anchors: seller (where the fish seller squats, 930, 600), basket (1010, 640), buyer (1180, 650),
             kupi_seller (900, 520), kupi1..kupi4 (the other stalls' lamps), exit_right (1920, 660), centre.
    Feet: y 600-700.  1920 wide.  Use mood 'dusk' (or 'night').
    """
    name = 'haat'
    width = 1920
    horizon = 400
    floor_y = 500
    walk = (600, 700)
    STALLS = ((180, (120, 60, 50)), (560, (70, 96, 120)), (1400, (150, 120, 60)), (1760, (96, 70, 110)))
    anchors = {'seller': (930, 600), 'basket': (1010, 640), 'buyer': (1180, 650), 'kupi_seller': (880, 548),
               'kupi1': (180, 438), 'kupi2': (560, 432), 'kupi3': (1400, 436), 'kupi4': (1760, 440),
               'exit_right': (1920, 660), 'centre': (960, 650)}
    SGROUND = None

    def __init__(self, mood_='dusk', seed=0, **opts):
        opts.setdefault('moon', None)
        super().__init__(mood_, seed, **opts)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 110, far(m, (64, 92, 72), 0.5), self.seed + 2, huts=True)
        trees.big_tree(cv, 960, self.horizon + 30, 420, self.seed + 3, sway=0, kind='banyan')

    def _stall(self, cv, x, col, seed):
        """Bamboo poles, a sagging tarp, a raised plank with produce."""
        y = 520
        for dx in (-150, 150):
            cv.limb([(x + dx, y), (x + dx, y - 150)], 7, DRY_BAMBOO, lw=1.6)
        cv.poly([(x - 190, y - 140), (x + 190, y - 152), (x + 176, y - 112), (x + 60, y - 104), (x - 60, y - 108), (x - 180, y - 100)],
                fill=col, stroke=True, lw=2, smooth=True)
        cv.rect(x - 140, y - 46, 280, 12, fill=WOOD, stroke=True, lw=1.4)
        for i in range(7):                                                       # heaps of greens / gourds / onions
            px = x - 120 + i * 40
            kind = int(rnd(seed, i, 0, 3))
            c = ((96, 140, 70), (190, 120, 70), (200, 170, 110))[kind]
            cv.ellipse(px, y - 56, 20, 13, fill=c, stroke=True, lw=1.2)
        cv.ellipse(x + 160, y - 18, 22, 18, fill=(160, 96, 60), stroke=True, lw=1.4)    # a clay pot

    def _crowd(self, cv, t):
        s = self.seed
        for i in range(26):
            x = self.x0 + (self.x1 - self.x0) * (i + rnd(s, i, -0.3, 0.3)) / 26
            if 820 < x < 1100:
                continue
            y = 540 + rnd(s, i + 40, 0, 26)
            h = rnd(s, i + 80, 150, 190)
            bob = math.sin(t * rnd(s, i + 120, 0.6, 1.3) + i) * 3
            col = mix((40, 40, 52), (70, 60, 60), rnd(s, i + 160))
            cv.blob([(x - h * 0.17, y), (x - h * 0.2, y - h * 0.55 + bob), (x - h * 0.1, y - h * 0.78 + bob), (x + h * 0.1, y - h * 0.78 + bob),
                     (x + h * 0.2, y - h * 0.55 + bob), (x + h * 0.17, y)], fill=col)
            cv.ellipse(x + rnd(s, i + 200, -4, 4), y - h * 0.86 + bob, h * 0.085, h * 0.1, fill=col)
            if i % 3 == 0:                                                     # a fez cap / a ghomta / a bag
                cv.pie(x, y - h * 0.9 + bob, h * 0.08, h * 0.05, 180, 360, fill=(220, 214, 200))

    def _bg(self, cv, t):
        s = self.seed
        ground(cv, self.x0, self.x1, self.floor_y, (168, 132, 96), s, patches=20)
        for x, col in self.STALLS:
            self._stall(cv, x, col, s + int(x))
        x = 930                                                                  # the fish seller's awning (low, plain sack)
        for dx in (-150, 150):
            cv.limb([(x + dx, 600), (x + dx, 380)], 6, DRY_BAMBOO, lw=1.6)
        cv.poly([(x - 180, 380), (x + 180, 374), (x + 168, 410), (x + 40, 418), (x - 60, 414), (x - 170, 418)], fill=(196, 178, 140),
                stroke=True, lw=2, smooth=True)

    def _ground(self, cv, t):
        s = self.seed
        for i in range(60):                                                      # trodden leaves, scales, straw
            lx, ly = self.x0 + (self.x1 - self.x0) * rnd(s, i + 300), 560 + rnd(s, i + 340) * 240
            cv.ellipse(lx, ly, 7, 2, fill=(206, 186, 120) if i % 2 else (140, 150, 90), rot=rnd(s, i + 380, -50, 50))
        for i in range(5):
            px, py = rnd(s, i + 420, 100, 1800), rnd(s, i + 440, 680, 780)
            cv.ellipse(px, py, rnd(s, i + 460, 40, 90), 10, fill=(110, 110, 120, 0.5))
        bx, by = 930, 616                                                       # the seller's mat
        cv.poly([(bx - 110, by - 20), (bx + 120, by - 20), (bx + 140, by + 24), (bx - 130, by + 24)], fill=(196, 170, 110), stroke=True, lw=1.6)
        for k in range(1, 8):
            cv.line([(bx - 110 + k * 30, by - 20), (bx - 130 + k * 34, by + 24)], (*shade((196, 170, 110), 0.8), 0.7), 1.2)

    def _glow(self, cv, t):
        for i, k in enumerate(('kupi1', 'kupi2', 'kupi3', 'kupi4', 'kupi_seller')):
            lx, ly = self.anchors[k]
            fl = 1 + 0.18 * math.sin(t * 8.0 + i * 1.7) + 0.1 * math.sin(t * 19.0 + i)
            cv.pie(lx, ly - 4, 3.2, 9 * fl, 180, 360, fill=(255, 200, 110))
            cv.glow(lx, ly - 6, 48 * fl, LAMP, 0.55)

    def _kupis(self, cv, t):
        for k in ('kupi1', 'kupi2', 'kupi3', 'kupi4', 'kupi_seller'):
            lx, ly = self.anchors[k]
            cv.poly([(lx - 7, ly + 14), (lx + 7, ly + 14), (lx + 4, ly), (lx - 4, ly)], fill=(120, 110, 100), stroke=True, lw=1.2)
            cv.line([(lx, ly - 1), (lx, ly - 4)], (40, 30, 20), 1.6)

    def add_lamps(self, stage, level=1.0, radius=240.0, flicker=0.6, keys=None):
        """The kupis as warm Lights on a Shot / Scene (keys: subset of the kupi anchors)."""
        from .scene import WARM
        keys = keys or ('kupi1', 'kupi2', 'kupi3', 'kupi4', 'kupi_seller')
        return [stage.light(*self.anchors[k], color=WARM, radius=radius * (1.25 if k == 'kupi_seller' else 1.0), flicker_=flicker,
                            level=level) for k in keys]

    def layers(self):
        out = [self._sky_layer(), Layer('far', 'sky', self._far, 0.3)]
        if self.opts.get('crowd', True):
            out.append(Layer('crowd', 'bg', self._crowd, 0.9, static=False))
        out += [Layer('stalls', 'bg', self._bg, 1.0), Layer('ground', 'bg', self._ground, 1.0), Layer('kupis', 'bg', self._kupis, 1.0)]
        if self.opts.get('lamps', True):
            out.append(Layer('kupi_glow', 'glow', self._glow, 1.0, static=False))
        return out

# ====================================================================== Kitchen


class Kitchen(SetBase):
    """রান্নাঘর: a soot-dark mud kitchen.  Clay chula (two mouths) at the left on the floor, a pot shelf, a
    bamboo rack with a winnowing tray, an iron hook on the wall (where a string of fish hangs: prop at 'hook'),
    a low doorway at the right that opens on the dark yard (an opening of the wall: shadows skip it, a pale
    numeral can stand in it).

    Options: door_glow=0 (0..1 pale blue haze in the doorway), chula=True.
    Anchors: chula (230, 560), hook (720, 300), door (1050, 520: middle of the doorway), door_floor (1050, 600),
             shelf (420, 250), centre (640, 620).
    Wall plane (0, 1280, 520, 60).  Feet: y 560-700.
    """
    name = 'kitchen'
    width = 1280
    indoor = True
    floor_y = 520
    walk = (560, 700)
    wall = (-200, 1480, 520, 40)
    DOOR = (980, 250, 140, 270)
    openings = ((980, 250, 140, 270),)
    anchors = {'chula': (230, 560), 'hook': (720, 300), 'door': (1050, 400), 'door_floor': (1050, 600), 'shelf': (420, 250),
               'centre': (640, 620)}

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _room(self, cv, t):
        s = self.seed
        f = self.floor_y
        wall = (120, 80, 56)
        cv.rect(self.x0, Y0, self.x1 - self.x0, f - Y0, fill=wall)
        for i in range(40):                                                      # soot and patches
            cv.ellipse(rnd(s, i, self.x0, self.x1), rnd(s, i + 50, 40, f - 30), rnd(s, i + 100, 40, 140), rnd(s, i + 150, 20, 70),
                       fill=(*shade(wall, rnd(s, i + 200, 0.72, 1.12)), 0.35))
        cx = self.anchors['chula'][0]
        for k in range(6):                                                       # soot above the chula, darkest low
            cv.ellipse(cx, f - 120 - k * 50, 150 - k * 14, 120, fill=(*shade(wall, 0.45), 0.16))
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=(140, 96, 66))
        cv.line([(self.x0, f), (self.x1, f)], shade(wall, 0.6), 4)
        for i in range(10):
            cv.ellipse(rnd(s, i + 300, 0, 1280), rnd(s, i + 320, f + 30, 790), rnd(s, i + 340, 60, 160), 14,
                       fill=(*shade((140, 96, 66), 0.88), 0.4))
        # roof beams and the tin edge
        cv.rect(self.x0, Y0, self.x1 - self.x0, 70 - Y0, fill=(70, 60, 56))
        for x in range(-100, 1400, 210):
            cv.rect(x, 50, 18, 30, fill=WOOD_DARK)
        cv.rect(self.x0, 66, self.x1 - self.x0, 14, fill=WOOD, stroke=True, lw=1.4)
        # shelf with pots
        sx, sy = self.anchors['shelf']
        cv.rect(sx - 150, sy, 300, 10, fill=WOOD, stroke=True, lw=1.4)
        for i, (px, pw, ph, c) in enumerate(((-110, 34, 30, (150, 90, 56)), (-60, 44, 40, (126, 80, 50)), (-4, 30, 26, (170, 170, 176)),
                                             (40, 40, 34, (150, 90, 56)), (96, 34, 46, (110, 74, 50)))):
            cv.ellipse(sx + px, sy - ph * 0.5, pw * 0.5, ph * 0.5, fill=c, stroke=True, lw=1.4)
        # rack with a kula
        cv.rect(560, 150, 6, 200, fill=DRY_BAMBOO)
        cv.rect(860, 150, 6, 200, fill=DRY_BAMBOO)
        cv.rect(556, 200, 316, 6, fill=DRY_BAMBOO)
        cv.ellipse(800, 260, 60, 50, fill=(204, 176, 112), stroke=True, lw=1.6)
        # the hook
        hx, hy = self.anchors['hook']
        cv.line([(hx, hy - 30), (hx, hy - 6)], (60, 56, 56), 4)
        cv.arc(hx + 6, hy - 6, 6, 6, 0, 180, (60, 56, 56), 4)
        # doorway
        dx, dy, dw, dh = self.DOOR
        cv.rect(dx - 12, dy - 14, dw + 24, dh + 14, fill=WOOD, stroke=True, lw=2)
        cv.rect(dx, dy, dw, dh, fill=(14, 18, 30))
        cv.rect(dx, dy + dh - 50, dw, 50, fill=(30, 34, 44))
        cv.rect(dx - 16, f - 4, dw + 32, 12, fill=WOOD_DARK)
        if self.opts.get('chula', True):
            cx, cy = self.anchors['chula']
            cv.blob([(cx - 120, cy), (cx - 112, cy - 56), (cx - 60, cy - 80), (cx + 60, cy - 80), (cx + 112, cy - 56), (cx + 120, cy)],
                    fill=(150, 92, 60), stroke=True, lw=2)
            for mx in (cx - 54, cx + 54):
                cv.ellipse(mx, cy - 80, 40, 9, fill=(40, 28, 24))
                cv.pie(mx, cy - 2, 22, 30, 180, 360, fill=(30, 20, 18))
            cv.ellipse(cx - 54, cy - 92, 44, 16, fill=(56, 50, 50), stroke=True, lw=1.6)    # the iron kodai

    def _door_glow(self, cv, t):
        g = self.opts.get('door_glow', 0.0)
        if g > 0:
            dx, dy, dw, dh = self.DOOR
            cv.glow(dx + dw / 2, dy + dh * 0.45, 120, (120, 160, 210), 0.35 * g)

    def layers(self):
        out = [Layer('room', 'bg', self._room, 1.0)]
        if self.opts.get('door_glow', 0.0) > 0:
            out.append(Layer('door_glow', 'glow', self._door_glow, 1.0))
        return out

# ====================================================================== TownStreet


def _building(cv, x, y, w, h, col, seed, night, lit_k=0.45):
    """A flat-roofed small-town building: rows of windows (lit at night at random), a water tank, a balcony line."""
    cv.rect(x, y - h, w, h, fill=col, stroke=True, lw=2)
    cv.rect(x - 6, y - h - 10, w + 12, 12, fill=shade(col, 0.85), stroke=True, lw=1.6)
    cv.rect(x + w * 0.65, y - h - 44, 36, 34, fill=(70, 74, 84), stroke=True, lw=1.4)
    rows = int((h - 90) / 70)
    cols = max(1, int(w / 70))
    for r in range(rows):
        for c in range(cols):
            wx, wy = x + 16 + c * (w - 32) / cols, y - h + 26 + r * 70
            lit = night and rnd(seed, r * 17 + c) < lit_k
            cv.rect(wx, wy, (w - 32) / cols - 16, 40, fill=(255, 214, 140) if lit else (60, 70, 84), stroke=True, lw=1.4)
            if lit and rnd(seed, r * 31 + c) < 0.4:
                cv.rect(wx, wy, ((w - 32) / cols - 16) * 0.4, 40, fill=(210, 150, 110))      # a curtain
        cv.line([(x, y - h + 76 + r * 70), (x + w, y - h + 76 + r * 70)], shade(col, 0.8), 2)


class TownStreet(_Outdoor):
    """A small-town street today, at dusk or night: shops with rolled-up shutters and lit counters (no
    readable signs), two- to five-storey flats above, a tangle of cables, sodium street lamps on a footpath,
    the asphalt road in front.

    Options: lamps=None (lit at night/dusk), moon=None.
    Anchors: path_left (0, 610), path_right (2560, 610), lamp1..lamp3 (the lamp heads), shop (1180, 560: a lit counter),
             flat_window (1700, 250: a lit window on the 2nd floor), centre (1280, 620).
    Footpath feet y 590-640, road 650-760.  2560 wide.
    """
    name = 'town_street'
    width = 2560
    horizon = 520
    floor_y = 560
    walk = (590, 700)
    anchors = {'path_left': (0, 615), 'path_right': (2560, 615), 'lamp1': (520, 300), 'lamp2': (1400, 300), 'lamp3': (2280, 300),
               'shop': (1180, 520), 'flat_window': (1700, 250), 'centre': (1280, 615)}

    def __init__(self, mood_='night', seed=0, **opts):
        opts.setdefault('moon', None)
        super().__init__(mood_, seed, **opts)

    def _blocks(self, cv, t):
        s = self.seed
        night = self.mood.night or self.mood.name == 'dusk'
        x, i = self.x0, 0
        cols = ((200, 186, 160), (170, 190, 186), (206, 170, 150), (186, 180, 196), (214, 200, 150))
        while x < self.x1:
            w = rnd(s, i, 260, 420)
            h = rnd(s, i + 30, 300, 470)
            _building(cv, x, 560, w, h, cols[i % len(cols)], s + i * 7, night)
            cv.rect(x + 10, 470, w - 20, 90, fill=(70, 70, 76), stroke=True, lw=1.6)              # shop front
            if i % 2 == 0:
                cv.rect(x + 24, 486, w - 48, 74, fill=(240, 220, 170) if night else (90, 80, 70))
                for k in range(4):
                    cv.rect(x + 34 + k * (w - 68) / 4, 500, (w - 68) / 4 - 12, 18, fill=mix(cols[(i + k) % 5], (90, 60, 50), 0.5))
            else:
                for k in range(12):                                                         # a pulled-down shutter
                    cv.line([(x + 14, 476 + k * 7), (x + w - 14, 476 + k * 7)], (110, 110, 116), 2)
            x += w + rnd(s, i + 60, 4, 30)
            i += 1
        for k in range(3):                                                                      # cables
            y0 = 200 + k * 22
            pts = [(self.x0 + (self.x1 - self.x0) * u / 20, y0 + 30 * math.sin(math.pi * ((u * 3) % 20) / 20)) for u in range(21)]
            cv.line(pts, (40, 40, 46), 1.6, smooth=True)

    def _street(self, cv, t):
        s = self.seed
        cv.rect(self.x0, 560, self.x1 - self.x0, 84, fill=(176, 170, 160))
        for x in range(int(self.x0), int(self.x1), 90):
            cv.line([(x, 560), (x - 20, 644)], (150, 146, 138), 1.6)
        cv.rect(self.x0, 640, self.x1 - self.x0, 10, fill=(206, 200, 190), stroke=True, lw=1.4)
        cv.rect(self.x0, 650, self.x1 - self.x0, Y1 - 650, fill=(86, 88, 94))
        for x in range(int(self.x0), int(self.x1), 220):
            cv.rect(x, 730, 110, 6, fill=(220, 214, 190))
        for k in (1, 2, 3):
            lx, ly = self.anchors['lamp%d' % k]
            cv.limb([(lx + 40, 600), (lx + 40, ly + 10)], 8, (90, 96, 100), lw=1.6)
            cv.line([(lx + 40, ly + 12), (lx + 30, ly - 6), (lx, ly - 6)], (90, 96, 100), 5)
            cv.pie(lx, ly, 22, 10, 180, 360, fill=(90, 96, 100), stroke=True, lw=1.4)
            cv.ellipse(lx, ly + 2, 14, 4, fill=(250, 200, 120))

    def _glow(self, cv, t):
        for k in (1, 2, 3):
            lx, ly = self.anchors['lamp%d' % k]
            cv.glow(lx, ly + 4, 90, (255, 180, 100), 0.6)

    def add_lamps(self, stage, level=1.0, radius=420.0):
        from .scene import WARM
        return [stage.light(*self.anchors['lamp%d' % k], color=(1.15, 0.78, 0.45), radius=radius, flicker_=0.05, level=level)
                for k in (1, 2, 3)]

    def layers(self):
        out = [self._sky_layer(), Layer('blocks', 'bg', self._blocks, 0.9), Layer('street', 'bg', self._street, 1.0)]
        lamps = self.opts.get('lamps')
        if lamps or (lamps is None and (self.mood.night or self.mood.name == 'dusk')):
            out.append(Layer('lamp_glow', 'glow', self._glow, 1.0))
        return out

# ====================================================================== TownFlat


class TownFlat(SetBase):
    """A small flat in town at night: a painted wall with a switchboard, a window (grille, curtain) on lit
    buildings, a table under the window, the arm of a sofa at the right, a ceiling-light glow.

    Options: window_x=420, curtain=True, city_glow=True.
    Anchors: window (420, 260: centre of the window), table (420, 560: the table top centre, for props at y 540),
             sofa (1080, 600), sill (420, 380), centre (640, 640).
    Wall plane (0, 1280, 500, 40).  Feet: y 560-700.
    """
    name = 'town_flat'
    width = 1280
    indoor = True
    floor_y = 500
    walk = (560, 700)
    wall = (-200, 1480, 500, 40)
    anchors = {'window': (420, 260), 'table': (420, 540), 'sofa': (1080, 600), 'sill': (420, 380), 'centre': (640, 640)}

    def __init__(self, mood_='night', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD
        wx = opts.get('window_x', 420)
        self.anchors = dict(self.anchors, window=(wx, 260), table=(wx, 540), sill=(wx, 380))
        self.openings = ((wx - 170, 140, 340, 240),)

    def _room(self, cv, t):
        s = self.seed
        f = self.floor_y
        wall = (196, 206, 196)
        cv.rect(self.x0, Y0, self.x1 - self.x0, f - Y0, fill=wall)
        cv.rect(self.x0, f - 26, self.x1 - self.x0, 26, fill=shade(wall, 0.82))
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=(176, 160, 140))
        for x in range(int(self.x0), int(self.x1), 120):
            cv.line([(x, f), (x - (x - 640) * 0.6, Y1)], (156, 142, 124), 1.6)
        wx, wy = self.anchors['window']
        cv.rect(wx - 182, wy - 132, 364, 264, fill=(236, 236, 230), stroke=True, lw=2)
        cv.rect(wx - 170, wy - 120, 340, 240, fill=(30, 36, 62))
        night = self.mood.night
        for i in range(6):                                                   # far buildings with lit windows
            bx = wx - 170 + i * 62
            bh = rnd(s, i, 100, 200)
            cv.rect(bx, wy + 120 - bh, 54, bh, fill=(44, 46, 62))
            for r in range(int(bh / 30)):
                for c in range(2):
                    if night and rnd(s, i * 31 + r * 7 + c) < 0.45:
                        cv.rect(bx + 8 + c * 24, wy + 120 - bh + 10 + r * 30, 14, 14, fill=(255, 214, 140))
        for k in range(1, 8):
            cv.line([(wx - 170 + k * 42.5, wy - 120), (wx - 170 + k * 42.5, wy + 120)], (120, 120, 126), 2.4)
        if self.opts.get('curtain', True):
            cv.poly([(wx - 200, wy - 150), (wx - 120, wy - 150), (wx - 140, wy + 140), (wx - 214, wy + 140)], fill=(150, 76, 70), stroke=True, lw=1.6)
            cv.poly([(wx + 200, wy - 150), (wx + 130, wy - 150), (wx + 150, wy + 140), (wx + 214, wy + 140)], fill=(150, 76, 70), stroke=True, lw=1.6)
        tx, ty = self.anchors['table']
        cv.rect(tx - 170, ty, 340, 14, fill=(120, 82, 54), stroke=True, lw=1.8)
        for dx in (-150, 140):
            cv.rect(tx + dx, ty + 14, 10, 130, fill=(100, 68, 46), stroke=True, lw=1.4)
        cv.rect(920, 180, 30, 46, fill=(240, 240, 236), stroke=True, lw=1.4)                  # switchboard
        sx, sy = self.anchors['sofa']
        cv.blob([(sx - 140, sy + 40), (sx - 140, sy - 80), (sx - 100, sy - 110), (sx + 300, sy - 110), (sx + 300, sy + 40)],
                fill=(90, 100, 130), stroke=True, lw=2)
        cv.blob([(sx - 150, sy - 60), (sx - 150, sy - 150), (sx - 110, sy - 170), (sx - 80, sy - 150), (sx - 80, sy - 60)],
                fill=(80, 90, 120), stroke=True, lw=2)

    def _glow(self, cv, t):
        wx, wy = self.anchors['window']
        cv.glow(wx, wy, 200, (120, 150, 220), 0.18)

    def layers(self):
        out = [Layer('room', 'bg', self._room, 1.0)]
        if self.opts.get('city_glow', True) and self.mood.night:
            out.append(Layer('city_glow', 'glow', self._glow, 1.0))
        return out


SETS.update({cls.name: cls for cls in (BambooLane, RoadTop, Haat, Kitchen, TownStreet, TownFlat)})
