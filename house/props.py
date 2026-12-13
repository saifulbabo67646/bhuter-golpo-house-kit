"""props.py - the props kit: lamps, furniture, wall things, kitchen and yard objects.

Every prop is a painter registered with `@prop(name, w=, h=, light=, hang=)` and drawn with
`stage.draw_prop(cv, name, x, y, s=1, rot=0, t=0, glow=False, anchor='base', **state)`.

Conventions
  * origin (0, 0) = base centre resting on the ground, y up is negative.  Exceptions are named in
    the docstrings: wall things (clock, calendar, photo) and hand-held things (matchbox) use their
    centre, `mat` uses the centre of the mat, `match` its held end, `school_bell` its hook.
  * the body painter draws the object in daylight colours; the renderer lights it.
  * `@prop_glow(name)` painters draw only what emits light (flames, lit glass, TV screen) on black.
  * `light=` describes the point light a prop gives off; its strength follows the state key named
    by light['state'] (default 'lit').
  * things a character can carry say how they sit in a hand: `grip=(dx, dy)` (the point of the prop
    that goes into the hand), `carry=` 'hang' (swings under the hand: lantern, bucket, pot, radio),
    'rigid' (turns with the hand: match, matchbox) or 'upright' (stays vertical: cup, glass, kupi,
    plate, notebook, umbrella), `hand=` (hand pose), `arm=` (arm style of the 'hold' gesture) and
    `held=` (state while carried).  `hang=(dx, dy)` is short for grip + carry='hang'.  A prop whose
    grip is off-centre (a cup's ear, the kupi's ring) is mirrored so the handle faces the wrist.
  * painters are pure functions of (t, state): no global randomness.
"""
from __future__ import annotations

import math

from .gfx import catmull, clamp, flicker, hash01, lerp, mix, shade, vnoise
from .stage import PROPS, prop, prop_glow
from .text import put_text

# ------------------------------------------------------------------ palette

WOOD = (128, 80, 48)
WOOD_D = (94, 58, 38)
WOOD_L = (166, 112, 70)
TIN = (64, 104, 124)
TIN_D = (44, 72, 90)
IRON = (62, 64, 72)
STEEL = (188, 194, 198)
BRASS = (202, 162, 78)
CLAY = (178, 104, 66)
CLAY_D = (132, 74, 48)
STRAW = (212, 182, 112)
CREAM = (236, 226, 204)
DARK = (34, 26, 28)
GLASS = (198, 212, 208, 0.72)
FLAME = (255, 224, 150)
FLAME_BODY = (255, 226, 160, 0.49)   # flame as painted on the body: translucent, so it casts no shadow
FLAME_CORE = (255, 246, 214)
WARM = (1.22, 0.80, 0.42)          # lantern light multiplier
RUST = (132, 82, 50)
RUST_D = (104, 58, 36)
RUST_L = (170, 104, 56)
MUD_WET = (96, 66, 44)
MUD_DRY = (134, 98, 66)
BAMBOO = (192, 170, 112)           # dry bamboo (the same tone as sets.DRY_BAMBOO)

# ------------------------------------------------------------------ helpers

def _flame(cv, x, y, h, t, seed=0, col=FLAME_BODY, core=None, w=None):
    """Teardrop flame standing on (x, y), h tall; the tip wanders with t."""
    if h <= 0.5:
        return
    w = h * 0.44 if w is None else w
    sway = vnoise(t * 7.0, seed) * w * 0.4
    hh = h * (1 + 0.14 * vnoise(t * 11.0, seed + 3))

    def shape(k):
        return [(x, y), (x + w * 0.5 * k, y - hh * 0.26 * k), (x + (w * 0.26 + sway * 0.5) * k, y - hh * 0.68 * k),
                (x + sway * k, y - hh * k), (x + (-w * 0.26 + sway * 0.5) * k, y - hh * 0.68 * k),
                (x - w * 0.5 * k, y - hh * 0.26 * k)]
    cv.blob(shape(1.0), fill=col)
    if core is not None:
        cv.blob(shape(0.55), fill=core)


def _steam(cv, x, y, h, t, amount=1.0, seed=0, n=3, spread=9.0):
    """Thin wisps of steam rising from (x, y)."""
    if amount <= 0:
        return
    for i in range(n):
        ox = (i - (n - 1) / 2) * spread
        ph = t * 1.6 + i * 2.1 + seed
        pts = [(x + ox + 3.5 * math.sin(ph + k * 1.3) * (0.4 + k * 0.25), y - h * k / 4) for k in range(5)]
        cv.line(pts, (255, 255, 255, 0.34 * clamp(amount)), 2.2, smooth=True)


def _rrect(x, y, w, h, r, n=4):
    """Rounded rectangle as polygon points (for clipping)."""
    pts = []
    for cx, cy, a0 in ((x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _padlock(cv, x, y, s=1.0):
    """Padlock hanging from (x, y) (top of the shackle)."""
    cv.arc(x, y + 7 * s, 5 * s, 7 * s, 180, 360, STEEL, 2.6 * s)
    cv.rect(x - 8.5 * s, y + 7 * s, 17 * s, 14 * s, fill=BRASS, stroke=True, lw=1.5, r=2.5 * s)
    cv.ellipse(x, y + 12.5 * s, 1.8 * s, fill=DARK)
    cv.line([(x, y + 13 * s), (x, y + 17 * s)], DARK, 1.4 * s)


def _chain(cv, p0, p1, link=6.0):
    """A short iron chain from p0 to p1."""
    d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(2, int(d / link))
    ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    for i in range(n):
        u = (i + 0.5) / n
        cv.ellipse(lerp(p0[0], p1[0], u), lerp(p0[1], p1[1], u), link * 0.62, link * 0.34,
                   stroke=IRON, lw=1.5, rot=ang + (0 if i % 2 else 12))


def _dome(x0, x1, y, h, n=14, flat=0.0):
    """Points of a dome from (x0, y) over the top (height h) to (x1, y); flat>0 squares the shoulders."""
    pts = []
    for k in range(n + 1):
        a = math.pi * k / n
        c, s = math.cos(a), math.sin(a)
        c = math.copysign(abs(c) ** (1 - flat * 0.6), c)
        pts.append((lerp(x0, x1, 0.5 - 0.5 * c), y - h * s ** (1 - flat * 0.4)))
    return pts

# ------------------------------------------------------------------ lamps and fire

@prop('lantern', w=46, h=86, hang=(0, -86),
      light={'dx': 0, 'dy': -40, 'color': WARM, 'radius': 330, 'flicker': 1.0})
def lantern(cv, t=0.0, lit=1.0, handle_up=True, col=TIN, seed=0, old=0.0, **kw):
    """Hurricane lantern (হ্যারিকেন).  State: lit 0..1, handle_up (bail raised for carrying / hanging;
    False = folded down), col (tank colour), seed (flicker phase), old 0..1 (an old, rusted lantern:
    rust-brown tank and frame, sooty clouded glass, a dent in the tank)."""
    o = clamp(old)
    iron = IRON
    if o > 0:
        col = mix(col, RUST, 0.82 * o)
        iron = mix(IRON, (92, 60, 44), 0.75 * o)
    dk = shade(col, 0.7)
    if handle_up:
        cv.arc(0, -55, 20.5, 31, 180, 360, iron, 2.2)
    else:
        cv.arc(0, -55, 20.5, 10, 0, 180, iron, 2.2)
    for sg in (-1, 1):                                  # side tubes of the frame
        cv.line([(sg * 18, -14), (sg * 20.5, -38), (sg * 18, -58), (sg * 8, -65)], dk, 3.4, smooth=True)
    glass = [(-8, -24), (-14.5, -38), (-12, -52), (-6, -59), (6, -59), (12, -52), (14.5, -38), (8, -24)]
    cv.blob(glass, fill=GLASS if lit < 0.05 else (232, 214, 170, 0.8), stroke=True, lw=1.6)
    if o > 0:                                           # clouded glass, soot under the hood
        with cv.clip(pts=glass, smooth=True):
            cv.rect(-16, -60, 32, 38, fill=(150, 132, 100, 0.40 * o))
            cv.ellipse(-2, -58, 13, 9, fill=(44, 34, 30, 0.46 * o))
            cv.ellipse(8, -47, 5, 9, fill=(60, 46, 38, 0.30 * o))
    if lit > 0.05:
        _flame(cv, 0, -27, 13 * clamp(lit), t, seed)
    cv.line([(-14, -37), (14, -37)], iron, 1.2)         # wire guard
    cv.line([(-12.5, -48), (12.5, -48)], iron, 1.2)
    cv.rect(-9, -69, 18, 11, fill=col, stroke=True, lw=1.8, r=2.5)
    cv.pie(0, -69, 6.5, 6, 180, 360, fill=dk, stroke=True, lw=1.6)
    cv.rect(-10, -27, 20, 9, fill=dk, stroke=True, lw=1.6, r=2)
    cv.line([(9, -22), (17, -22)], iron, 1.6)           # wick knob
    cv.ellipse(18, -22, 2.8, fill=BRASS if o <= 0 else mix(BRASS, (120, 84, 50), 0.7 * o), stroke=True, lw=1.2)
    cv.rect(-20, -18, 40, 18, fill=col, stroke=True, r=6)
    cv.line([(-15, -12), (15, -12)], shade(col, 1.35), 1.6)
    cv.rect(-17, -24, 7, 6, fill=dk, stroke=True, lw=1.4, r=1.5)
    if o > 0:                                           # rust blooms, flaked paint, a dent
        with cv.clip(pts=_rrect(-20, -18, 40, 18, 6)):
            for (x, y, rx, ry, c_) in ((-12, -5, 7, 4.5, RUST_D), (9, -14, 8, 3.5, RUST_L), (15, -3, 5, 4, RUST_D),
                                       (-3, -1, 6, 2.2, RUST_L), (-17, -15, 4, 3, (70, 92, 100))):
                cv.ellipse(x, y, rx, ry, fill=(*c_, 0.85 * o))
            cv.ellipse(6, -8, 6.5, 4.2, fill=(*shade(RUST_D, 0.72), 0.75 * o))       # the dent
            cv.arc(6, -8, 6.5, 4.2, 20, 170, (*shade(RUST_L, 1.25), 0.8 * o), 1.1)
        cv.rect(-20, -18, 40, 18, stroke=True, r=6)
        cv.ellipse(-5, -64, 3.2, 2.4, fill=(*RUST_D, 0.8 * o))
        cv.ellipse(-19.5, -40, 1.8, 5, fill=(*RUST_L, 0.8 * o))
        cv.ellipse(19.5, -30, 1.8, 4, fill=(*RUST_D, 0.8 * o))


@prop_glow('lantern')
def lantern_glow(cv, t=0.0, lit=1.0, seed=0, old=0.0, **kw):
    if lit <= 0.02:
        return
    v = clamp(lit) * flicker(t, seed)
    o = clamp(old)
    cv.blob([(-8, -24), (-14.5, -38), (-12, -52), (-6, -59), (6, -59), (12, -52), (14.5, -38), (8, -24)],
            fill=(215 * min(1, v) * (1 - 0.12 * o), 140 * min(1, v) * (1 - 0.22 * o), 52 * min(1, v) * (1 - 0.3 * o)))
    if o > 0:                                           # the soot under the hood stays dark
        cv.ellipse(-2, -57, 10, 5, fill=(0, 0, 0, 0.5 * o))
    _flame(cv, 0, -27, 15 * clamp(lit), t, seed, col=FLAME_CORE)
    cv.glow(0, -40, 52, (255, 186, 96), 0.55 * min(1.2, v))


@prop('kupi', w=30, h=52, grip=(13, -9), carry='upright', arm='side',
      light={'dx': 0, 'dy': -40, 'color': (1.08, 0.66, 0.30), 'radius': 220, 'flicker': 1.8})
def kupi(cv, t=0.0, lit=1.0, seed=0, **kw):
    """Small tin kerosene lamp (কুপি) with a naked flame.  State: lit 0..1, seed."""
    tin = (176, 156, 112)
    cv.arc(12, -9, 5.5, 5.5, -100, 100, IRON, 2.2)
    cv.rect(-2.6, -34, 5.2, 10, fill=IRON, stroke=True, lw=1.3)
    cv.poly([(-11, -15), (11, -15), (4.5, -26), (-4.5, -26)], fill=shade(tin, 0.84), stroke=True, lw=1.6)
    cv.rect(-11.5, -17, 23, 17, fill=tin, stroke=True, r=3)
    cv.line([(-7, -12), (-7, -4)], shade(tin, 1.3), 1.8)
    cv.line([(-11, -3.5), (11, -3.5)], shade(tin, 0.7), 1.3, cap='butt')
    if lit > 0.05:
        _flame(cv, 0, -34, 17 * clamp(lit), t, seed)


@prop_glow('kupi')
def kupi_glow(cv, t=0.0, lit=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    _flame(cv, 0, -34, 18 * clamp(lit), t, seed, col=(255, 200, 110), core=FLAME_CORE)
    cv.glow(0, -42, 36, (255, 170, 80), 0.6 * clamp(lit) * flicker(t, seed, 1.8))


MATCH_LEN = 25.0                    # held end -> head of a matchstick (the 'strike_match' clip aims the head)


@prop('match', w=8, h=30, grip=(0, 0), carry='rigid', hand='pinch',
      light={'dx': 0, 'dy': -26, 'rise': 5, 'color': (1.0, 0.68, 0.34), 'radius': 170, 'flicker': 2.2})
def match(cv, t=0.0, lit=0.0, flare=0.0, burnt=0.0, seed=0, world_rot=0.0, **kw):
    """Matchstick; origin = the held end, the head points up.  State: lit 0..1, flare 0..1 (extra
    burst at the strike), burnt 0..1 (how much of the stick is charred).  The flame always rises
    straight up, however the stick is held (world_rot is filled in by the hand that holds it)."""
    cv.limb([(0, 0), (0, -24)], 2.6, (228, 204, 152), lw=1.0)
    if burnt > 0:
        cv.line([(0, -24 + 16 * clamp(burnt)), (0, -24)], (50, 36, 32), 2.6)
    cv.ellipse(0, -25, 2.8, 3.6, fill=(50, 36, 32) if burnt > 0.3 else (156, 44, 34), stroke=True, lw=1.0)
    if lit > 0.05:
        with cv.at(0, -25, -world_rot):
            _flame(cv, 0, -1, 13 * clamp(lit) * (1 + 0.8 * flare), t, seed)


@prop_glow('match')
def match_glow(cv, t=0.0, lit=0.0, flare=0.0, seed=0, world_rot=0.0, **kw):
    if lit <= 0.02:
        return
    k = clamp(lit) * (1 + 0.9 * flare)
    with cv.at(0, -25, -world_rot):
        _flame(cv, 0, -1, 14 * k, t, seed, col=(255, 206, 120), core=FLAME_CORE)
        cv.glow(0, -7, 20 + 34 * flare, (255, 190, 100), 0.7 * clamp(lit) * flicker(t, seed, 2.0))


@prop('matchbox', w=20, h=13, grip=(0, 0), carry='rigid')
def matchbox(cv, t=0.0, open=0.0, **kw):
    """Matchbox; origin = its centre (it lives in a hand).  State: open 0..1 (tray slid out)."""
    if open > 0.02:
        cv.rect(-10 + 12 * open, -5, 20, 10, fill=(214, 196, 160), stroke=True, lw=1.3)
        for i in range(3):
            cv.ellipse(14 * open + 3 + i * 2.6, -2 + i * 1.6, 1.4, fill=(156, 44, 34))
    cv.rect(-10, -6.5, 20, 13, fill=(238, 198, 66), stroke=True, lw=1.5, r=1)
    cv.rect(-10, 3.2, 20, 3.3, fill=(92, 56, 44))
    cv.ellipse(0, -1.8, 4.2, 3.4, fill=(190, 52, 40))
    cv.rect(-10, -6.5, 20, 13, stroke=True, lw=1.5, r=1)


@prop('oven', w=124, h=68, light={'dx': 0, 'dy': -22, 'color': (1.2, 0.62, 0.24), 'radius': 280, 'flicker': 2.2})
def oven(cv, t=0.0, lit=0.0, pot=False, seed=0, **kw):
    """Clay oven (উনুন) with firewood.  State: lit 0..1 (fire), pot (a sooty hari sits on top)."""
    cv.poly(_dome(-60, 60, 0, 64, 16, flat=0.55), fill=CLAY, stroke=True)
    cv.line([(-44, -40), (-30, -55), (-8, -60)], shade(CLAY, 1.25), 2.0, smooth=True)
    cv.ellipse(0, -63, 23, 5.5, fill=(44, 28, 24), stroke=True, lw=1.8)
    cv.pie(0, 0, 23, 33, 180, 360, fill=(44, 26, 22), stroke=True, lw=2.0)
    if lit > 0.05:
        for i, ox in enumerate((-9, 3, 11)):
            _flame(cv, ox, -3, (22 - 4 * abs(i - 1)) * clamp(lit), t, seed + i * 5, col=(240, 150, 60, 0.49))
        if not pot:
            _flame(cv, -5, -62, 12 * clamp(lit), t, seed + 21, col=(240, 150, 60, 0.49))
            _flame(cv, 7, -62, 9 * clamp(lit), t, seed + 27, col=(240, 150, 60, 0.49))
    for (x0, y0, x1, y1) in ((-4, -8, -42, 9), (4, -7, 36, 11), (0, -5, -6, 14)):
        cv.limb([(x0, y0), (x1, y1)], 7, WOOD_L, lw=1.6)
    if pot:
        cv.ellipse(0, -80, 28, 20, fill=(66, 56, 54), stroke=True)
        cv.ellipse(0, -97, 17, 4.5, fill=(48, 40, 40), stroke=True, lw=1.8)


@prop_glow('oven')
def oven_glow(cv, t=0.0, lit=0.0, pot=False, seed=0, **kw):
    if lit <= 0.02:
        return
    v = clamp(lit)
    f = flicker(t, seed, 2.2)
    with cv.clip(ellipse=(0, 0, 21.5, 31.5)):
        cv.rect(-24, -34, 48, 34, fill=(200 * v, 78 * v, 22 * v))
        for i, ox in enumerate((-9, 3, 11)):
            _flame(cv, ox, -2, (24 - 4 * abs(i - 1)) * v, t, seed + i * 5, col=(255, 176, 70), core=FLAME)
    if not pot:
        _flame(cv, -5, -62, 13 * v, t, seed + 21, col=(255, 170, 70), core=FLAME)
        _flame(cv, 7, -62, 10 * v, t, seed + 27, col=(255, 170, 70))
    cv.glow(0, -12, 62, (255, 130, 50), 0.6 * v * f)


@prop('tulsi', w=72, h=156, light={'dx': 0, 'dy': -34, 'color': (1.0, 0.64, 0.30), 'radius': 170, 'flicker': 1.6})
def tulsi(cv, t=0.0, lit=0.0, seed=0, **kw):
    """Tulsi mancha (তুলসী মঞ্চ): whitewashed pedestal with a lamp niche and the plant.
    State: lit 0..1 (pradip in the niche)."""
    white, ochre = (228, 220, 202), (172, 72, 50)
    sway = 2.5 * math.sin(t * 0.9 + seed)
    for i in range(7):                                           # the plant
        a = (i - 3) * 0.2 + 0.05 * hash01(i, seed + 3)
        ln = 42 + 16 * hash01(i, seed + 5)
        tip = (math.sin(a) * ln + sway * (0.5 + 0.1 * i), -96 - math.cos(a) * ln)
        mid = (tip[0] * 0.45, -96 + (tip[1] + 96) * 0.55)
        cv.line([(0, -92), mid, tip], (86, 96, 54), 1.8, smooth=True)
        for k in (0.45, 0.7, 0.95):
            px, py = lerp(0, tip[0], k) * (0.9 + 0.1 * k), lerp(-92, tip[1], k)
            for sg in (-1, 1):
                cv.ellipse(px + sg * 5, py + 1, 5.6, 3.0, fill=(72, 124, 70) if (i + sg) % 2 else (92, 144, 78),
                           rot=sg * 28 + a * 40)
        cv.line([tip, (tip[0] + math.sin(a) * 6, tip[1] - 8)], (128, 92, 130), 2.2)
    cv.poly([(-17, -76), (17, -76), (21, -96), (-21, -96)], fill=ochre, stroke=True)
    cv.rect(-31, -80, 62, 9, fill=white, stroke=True, r=2)
    cv.rect(-25, -71, 50, 56, fill=white, stroke=True)
    cv.rect(-25, -71, 50, 6, fill=ochre)
    cv.rect(-25, -21, 50, 6, fill=ochre)
    cv.pie(0, -26, 10.5, 19, 180, 360, fill=(58, 38, 34), stroke=True, lw=1.8)
    cv.pie(0, -30, 6, 4, 0, 180, fill=CLAY, stroke=True, lw=1.2)
    if lit > 0.05:
        _flame(cv, 0, -30, 9 * clamp(lit), t, seed)
    cv.rect(-35, -15, 70, 15, fill=white, stroke=True, r=2)
    cv.line([(-35, -4), (35, -4)], ochre, 2.4, cap='butt')


@prop_glow('tulsi')
def tulsi_glow(cv, t=0.0, lit=0.0, seed=0, **kw):
    if lit <= 0.02:
        return
    v = clamp(lit)
    cv.pie(0, -26, 10, 18.5, 180, 360, fill=(150 * v, 78 * v, 26 * v))
    _flame(cv, 0, -30, 10 * v, t, seed, col=(255, 210, 120), core=FLAME_CORE)
    cv.glow(0, -34, 30, (255, 176, 84), 0.6 * v * flicker(t, seed, 1.6))

# ------------------------------------------------------------------ floor, bed, seats

@prop('mat', w=560, h=70)
def mat(cv, t=0.0, w=560, depth=70, col=STRAW, border=(150, 62, 50), **kw):
    """Reed mat (মাদুর) lying on the floor in shallow perspective; origin = centre of the mat.
    State: w, depth, col, border (stripe colour)."""
    inset = depth * 0.32

    def P(u, v):                         # u -1..1 across, v 0 (back) .. 1 (front)
        return (u * (w / 2 - inset * (1 - v)), -depth / 2 + depth * v)
    cv.poly([P(-1, 0), P(1, 0), P(1, 1), P(-1, 1)], fill=col, stroke=True)
    n = max(4, int(w / 26))
    for i in range(1, n):
        u = -1 + 2 * i / n
        cv.line([P(u, 0.04), P(u, 0.96)], shade(col, 0.86), 1.0, cap='butt')
    for v in (0.13, 0.87):
        cv.line([P(-0.985, v), P(0.985, v)], border, 3.4, cap='butt')
    for u in (-0.955, 0.955):
        cv.line([P(u, 0.13), P(u, 0.87)], border, 3.0, cap='butt')
    cv.line([P(-0.93, 0.26), P(0.93, 0.26)], shade(border, 1.3), 1.3, cap='butt')
    cv.line([P(-0.93, 0.74), P(0.93, 0.74)], shade(border, 1.3), 1.3, cap='butt')


@prop('quilt', w=520, h=150)
def quilt(cv, t=0.0, w=520, h=150, bumps=(), bump_h=16, bump_w=52, fold=24, col=(152, 42, 48),
          lining=(234, 224, 204), **kw):
    """Winter quilt (লেপ) seen from the foot of the bed: a wide cloth from its top edge (y = -h)
    down to the base.  State: w, h, bumps (x offsets of bodies under it - the top edge rises over
    each), bump_h, bump_w, fold (height of the folded-back lining band), col, lining."""
    def top(x):
        return -h - sum(bump_h * math.exp(-((x - b) / bump_w) ** 2) for b in bumps)
    n = 36
    xs = [-w / 2 + w * i / n for i in range(n + 1)]
    edge = [(x, top(x) + (6 if i in (0, n) else 0)) for i, x in enumerate(xs)]
    outline = edge + [(w / 2 + 4, -10), (w / 2 - 4, 0), (-w / 2 + 4, 0), (-w / 2 - 4, -10)]
    cv.poly(outline, fill=col, stroke=True)
    dark, gold = shade(col, 0.74), (226, 170, 76)
    with cv.clip(pts=outline):
        span = h + bump_h + 10
        sp = 48.0
        k0, k1 = int((-w / 2 - span) / sp) - 1, int(w / 2 / sp) + 2
        for k in range(k0, k1):
            x = k * sp
            cv.line([(x, -span), (x + span, 0)], dark, 1.5, cap='butt')
            cv.line([(x + span, -span), (x, 0)], dark, 1.5, cap='butt')
        for k in range(k0, k1):                       # a stitched dot in every other diamond
            for r in range(int(span / sp) + 2):
                x, y = k * sp + (sp / 2 if r % 2 else 0) + span % sp, -r * sp / 2 - sp / 4
                if (k + r) % 2 == 0 and -w / 2 < x < w / 2:
                    cv.ellipse(x, y, 2.6, fill=gold)
        bs = sorted(bumps)
        for a, b in zip(bs, bs[1:]):                  # soft valleys between sleepers
            m = (a + b) / 2
            cv.line([(m, top(m) + fold), (m + 5, top(m) + fold + h * 0.32), (m - 3, top(m) + fold + h * 0.55)],
                    dark, 2.0, smooth=True)
        band = edge + [(x, y + fold) for x, y in reversed(edge)]
        cv.poly(band, fill=lining)
        cv.line([(x, y + fold) for x, y in edge], True, 1.6)
        cv.line([(x, y + fold - 6) for x, y in edge], shade(lining, 0.86), 1.2)
    cv.poly(outline, stroke=True)


@prop('pillow', w=92, h=42, grip=(0, -20), carry='upright', arm='chest')
def pillow(cv, t=0.0, w=92, h=42, col=(238, 232, 216), **kw):
    """Pillow (বালিশ) with pinched corners.  State: w, h, col."""
    a, b = w / 2, h
    cv.blob([(-a, -1), (-a * 0.86, -b * 0.5), (-a, -b + 1), (-a * 0.5, -b * 0.9), (0, -b * 0.96), (a * 0.5, -b * 0.9),
             (a, -b + 1), (a * 0.86, -b * 0.5), (a, -1), (a * 0.5, -b * 0.08), (0, -b * 0.03), (-a * 0.5, -b * 0.08)],
            fill=col, stroke=True)
    for sg in (-1, 1):
        cv.line([(sg * a * 0.74, -b * 0.82), (sg * a * 0.66, -b * 0.5), (sg * a * 0.74, -b * 0.16)],
                shade(col, 0.82), 1.4, smooth=True)
    cv.line([(-a * 0.3, -b * 0.3), (0, -b * 0.24), (a * 0.3, -b * 0.3)], shade(col, 0.86), 1.3, smooth=True)


@prop('bed', w=520, h=96)
def bed(cv, t=0.0, w=520, h=96, depth=46, headboard=0, sheet=(206, 196, 170), col=WOOD, **kw):
    """Wooden plank bed (চৌকি) seen from the front.  The mattress front edge is at y = -h and the
    lying surface recedes `depth` further up (to y = -h - depth), where pillows and sleepers go.
    State: w, h, depth, headboard (height of a back board above the surface, 0 = none), sheet, col."""
    inset = depth * 0.5
    dk = shade(col, 0.72)
    for sg in (-1, 1):                                             # back legs
        cv.rect(sg * (w / 2 - 54) - 7, -h + 30, 14, h - 40, fill=dk, stroke=True, lw=1.8)
    if headboard > 0:
        bw = w - 2 * inset
        cv.rect(-bw / 2 - 8, -h - depth - headboard, bw + 16, headboard + 14, fill=dk, stroke=True, r=6)
        cv.rect(-bw / 2 + 12, -h - depth - headboard + 12, bw - 24, max(4, headboard - 22), stroke=shade(col, 0.56),
                lw=1.6, r=4)
    cv.poly([(-w / 2 + inset, -h - depth), (w / 2 - inset, -h - depth), (w / 2, -h), (-w / 2, -h)],
            fill=sheet, stroke=True)
    cv.rect(-w / 2, -h, w, 20, fill=shade(sheet, 0.88), stroke=True, r=4)
    for i in range(int(w / 22)):
        x = -w / 2 + 14 + i * 22
        cv.line([(x, -h + 3), (x, -h + 17)], (112, 128, 158), 1.6, cap='butt')
    cv.rect(-w / 2 + 4, -h + 20, w - 8, 16, fill=col, stroke=True)
    cv.line([(-w / 2 + 10, -h + 28), (w / 2 - 10, -h + 28)], shade(col, 1.25), 1.4)
    for sg in (-1, 1):                                             # front legs
        x = sg * (w / 2 - 24)
        cv.rect(x - 10, -h + 36, 20, h - 36, fill=col, stroke=True)
        cv.line([(x - 4, -h + 42), (x - 4, -6)], shade(col, 1.25), 1.4)


@prop('chair', w=64, h=150)
def chair(cv, t=0.0, view='front', seat=62, col=WOOD, **kw):
    """Plain wooden chair.  State: view 'front' (facing the camera) or 'side' (facing right; draw
    with flip=True to face left), seat (seat height, default 62), col."""
    lt, dk = shade(col, 1.22), shade(col, 0.72)
    top = -seat - 88
    if view == 'side':
        cv.limb([(-22, 0), (-24, -seat), (-30, top)], 7, col)
        cv.limb([(-28.5, top + 20), (-30, top + 2)], 10, col)
        cv.limb([(22, 0), (22, -seat)], 7, col)
        cv.line([(-21, -seat * 0.4), (21, -seat * 0.4)], dk, 4, cap='butt')
        cv.rect(-27, -seat - 7, 54, 9, fill=lt, stroke=True, r=2)
        return
    for sg in (-1, 1):                                             # back legs + posts
        cv.limb([(sg * 23, -8), (sg * 23, top)], 7, dk)
    for x in (-10, 0, 10):
        cv.limb([(x, -seat - 16), (x, top + 16)], 4.5, col, lw=1.6)
    cv.rect(-27, top + 2, 54, 15, fill=col, stroke=True, r=4)
    cv.poly([(-24, -seat - 16), (24, -seat - 16), (31, -seat), (-31, -seat)], fill=lt, stroke=True)
    cv.rect(-31, -seat, 62, 7, fill=col, stroke=True, r=2)
    for sg in (-1, 1):
        cv.limb([(sg * 27, -seat + 9), (sg * 27, 0)], 7, col)
    cv.line([(-23, -seat * 0.42), (23, -seat * 0.42)], dk, 4, cap='butt')


@prop('mora', w=58, h=48)
def mora(cv, t=0.0, col=(204, 164, 98), **kw):
    """Cane stool (মোড়া), hourglass shaped.  State: col."""
    dk = shade(col, 0.7)
    body = catmull([(-27, -44), (-17, -24), (-28, -3)], n=6) + catmull([(28, -3), (17, -24), (27, -44)], n=6)
    cv.poly(body, fill=col, stroke=True)
    with cv.clip(pts=body):
        for i in range(-4, 9):
            cv.line([(-30 + i * 9, -46), (-48 + i * 9, 0)], dk, 1.3, cap='butt')
            cv.line([(-30 + i * 9, -46), (-12 + i * 9, 0)], dk, 1.3, cap='butt')
    cv.line([(-18, -24), (18, -24)], dk, 3.2, cap='butt')
    cv.rect(-29, -6, 58, 6, fill=dk, stroke=True, lw=1.6, r=3)
    cv.ellipse(0, -44, 28, 7.5, fill=shade(col, 1.15), stroke=True)
    cv.ellipse(0, -44, 17, 4, stroke=dk, lw=1.2)

# ------------------------------------------------------------------ radio, TV, wall things

@prop('radio', w=104, h=110, hang=(0, -66))
def radio(cv, t=0.0, on=0.0, tune=0.62, col=(126, 78, 48), antenna=True, **kw):
    """1990s transistor radio.  State: on 0..1 (dial lamp), tune 0..1 (needle), antenna, col."""
    if antenna:
        cv.line([(38, -56), (70, -106)], STEEL, 2.0)
        cv.ellipse(70.5, -107, 2.4, fill=STEEL, stroke=True, lw=1.0)
    cv.line([(-30, -55), (-30, -66), (30, -66), (30, -55)], DARK, 3.4)
    cv.rect(-50, -57, 100, 57, fill=col, stroke=True, r=7)
    cv.rect(-50, -57, 100, 7, fill=(214, 204, 186), r=3)
    cv.rect(-44, -45, 52, 38, fill=(70, 46, 34), r=4)
    for i in range(7):
        cv.line([(-39 + i * 7, -41), (-39 + i * 7, -11)], (156, 114, 72), 1.7, cap='butt')
    cv.rect(14, -45, 30, 14, fill=(234, 218, 178), stroke=True, lw=1.3, r=2)
    for i in range(6):
        cv.line([(18 + i * 4.4, -43), (18 + i * 4.4, -39)], (120, 100, 80), 0.9, cap='butt')
    nx = 17 + 24 * clamp(tune)
    cv.line([(nx, -44), (nx, -32)], (190, 48, 40), 1.5, cap='butt')
    for x, r in ((21, 6.5), (37, 6.5)):
        cv.ellipse(x, -17, r, fill=(44, 34, 30), stroke=True, lw=1.3)
        cv.line([(x, -17), (x + 3, -21)], (214, 204, 186), 1.4)
    cv.rect(-50, -57, 100, 57, stroke=True, r=7)


@prop_glow('radio')
def radio_glow(cv, t=0.0, on=0.0, **kw):
    if on <= 0.02:
        return
    v = clamp(on)
    cv.rect(14, -45, 30, 14, fill=(200 * v, 150 * v, 70 * v), r=2)
    cv.glow(29, -38, 22, (255, 190, 100), 0.35 * v)


def _tv_panel_w(shutter):
    return 80 * (1 - 0.87 * clamp(shutter))


def _tv_ghost(cv, a, dark):
    """Head and shoulders standing in the glass (the one-too-many)."""
    body = (10, 14, 22, a) if dark else (150, 164, 164, a)
    cv.pie(-22, -42, 26, 30, 180, 360, fill=body)
    cv.ellipse(-22, -86, 14, 17, fill=body)
    if dark:
        for sg in (-1, 1):
            cv.ellipse(-22 + sg * 5.5, -86, 2.2, 2.6, fill=(236, 244, 255, min(1.0, a * 1.4)))


@prop('tv', w=180, h=190,
      light={'dx': -22, 'dy': -98, 'color': (0.42, 0.52, 0.80), 'radius': 280, 'flicker': 2.5, 'state': 'on'})
def tv(cv, t=0.0, shutter=1.0, on=0.0, ghost=0.0, cover=True, antenna=True, col=WOOD, **kw):
    """Black-and-white TV in a wooden cabinet with sliding slatted shutters.
    State: shutter 0 (closed) .. 1 (open), on 0..1 (screen lit: bluish static that changes with t),
    ghost 0..1 (a faint figure in the glass - a reflection when off, a dark shape when on),
    cover (lace cloth on top), antenna (rabbit ears), col."""
    lt, dk = shade(col, 1.22), shade(col, 0.7)
    if antenna:
        cv.line([(-6, -168), (-52, -214)], STEEL, 1.8)
        cv.line([(6, -168), (50, -218)], STEEL, 1.8)
        cv.pie(0, -166, 10, 7, 180, 360, fill=IRON, stroke=True, lw=1.4)
    for sg in (-1, 1):
        cv.limb([(sg * 64, -24), (sg * 72, 0)], 8, dk)
    cv.rect(-88, -168, 176, 146, fill=col, stroke=True, r=7)
    cv.rect(-80, -160, 160, 130, fill=(46, 38, 36), stroke=True, lw=1.6)
    cv.rect(-75, -155, 106, 120, fill=(74, 70, 72), r=12)                     # bezel
    glass = _rrect(-69, -149, 94, 108, 18)
    cv.poly(glass, fill=(50, 60, 62), stroke=True, lw=1.6)
    if on < 0.5 and ghost > 0.02:
        with cv.clip(pts=glass):
            _tv_ghost(cv, 0.42 * clamp(ghost), False)
    cv.arc(-22, -95, 40, 46, 200, 250, (120, 134, 134, 0.45), 2.4)
    cv.rect(36, -155, 40, 120, fill=(92, 86, 84), r=4)                        # control panel
    for i in range(6):
        cv.line([(42, -148 + i * 5), (70, -148 + i * 5)], (40, 36, 36), 1.8, cap='butt')
    cv.ellipse(56, -96, 12, fill=(206, 200, 188), stroke=True, lw=1.5)
    cv.line([(56, -96), (62, -104)], DARK, 2.0)
    cv.ellipse(56, -66, 8, fill=(44, 40, 40), stroke=True, lw=1.4)
    cv.rect(44, -50, 24, 7, fill=BRASS, r=1.5)
    pw = _tv_panel_w(shutter)
    for x0 in (-80, 80 - pw):                                                 # the two shutters
        cv.rect(x0, -160, pw, 130, fill=lt, stroke=True, lw=1.8)
        for i in range(1, int(pw / 8) + 1):
            if i * 8 < pw - 2:
                cv.line([(x0 + i * 8, -158), (x0 + i * 8, -32)], shade(col, 0.9), 1.2, cap='butt')
    for xk in (-80 + pw - 5, 80 - pw + 5):
        cv.ellipse(xk, -95, 3.2, fill=BRASS, stroke=True, lw=1.1)
    if cover:
        scallops = [(-92, -168)]
        for i in range(11):
            x = -92 + i * 184 / 11
            scallops += [(x + 4, -155), (x + 184 / 22, -150), (x + 184 / 11 - 4, -155)]
        scallops += [(92, -168), (88, -174), (-88, -174)]
        cv.blob(scallops, fill=(240, 236, 224), stroke=True, lw=1.6)
        cv.line([(-84, -164), (84, -164)], (208, 150, 150), 1.4, dash=[4, 4])


@prop_glow('tv')
def tv_glow(cv, t=0.0, shutter=1.0, on=0.0, ghost=0.0, **kw):
    pw = _tv_panel_w(shutter)
    if on <= 0.02 or pw > 78:
        return
    v = clamp(on)
    f = int(t * 24)
    with cv.clip(pts=_rrect(-69, -149, 94, 108, 18)):
        with cv.clip(rect=(-80 + pw, -160, 160 - 2 * pw, 130)):
            base = 0.8 + 0.2 * hash01(f, 3)
            cv.rect(-70, -150, 96, 110, fill=(64 * v * base, 78 * v * base, 106 * v * base))
            for i in range(14):
                a = hash01(i * 31 + f * 7, 5)
                cv.rect(-70, -150 + i * 8, 96, 8, fill=(220, 230, 255, 0.2 * a * v))
            for i in range(46):
                cv.rect(-69 + 92 * hash01(i, f * 3 + 1), -149 + 106 * hash01(i, f * 3 + 2), 3.5, 1.6,
                        fill=(255, 255, 255, 0.55 * v))
            yb = -150 + ((t * 38) % 130)
            cv.rect(-70, yb, 96, 12, fill=(255, 255, 255, 0.16 * v))
            if ghost > 0.02:
                _tv_ghost(cv, 0.75 * clamp(ghost), True)
    cv.glow(-22, -95, 80, (120, 150, 220), 0.14 * v)


@prop('clock', w=70, h=136)
def clock(cv, t=0.0, time=(1, 50), stopped=False, col=WOOD, **kw):
    """Pendulum wall clock; origin = centre of the dial (hang it by that point).
    State: time (hour, minute), stopped (pendulum hangs still), col."""
    dk = shade(col, 0.7)
    cv.poly([(-9, 98), (9, 98), (0, 108)], fill=dk, stroke=True, lw=1.6)
    cv.rect(-21, 22, 42, 78, fill=col, stroke=True, r=4)
    cv.rect(-14, 34, 28, 56, fill=(46, 38, 38), stroke=True, lw=1.5, r=2)
    ang = 0.0 if stopped else 10.0 * math.sin(math.pi * t)
    bx, by = math.sin(math.radians(ang)) * 44, 36 + math.cos(math.radians(ang)) * 44
    with cv.clip(rect=(-14, 34, 28, 56)):
        cv.line([(0, 30), (bx, by)], BRASS, 1.8)
        cv.ellipse(bx, by, 7, fill=BRASS, stroke=True, lw=1.3)
    cv.ellipse(0, 0, 35, fill=col, stroke=True)
    cv.ellipse(0, 0, 30, stroke=dk, lw=1.6)
    cv.ellipse(0, 0, 26, fill=(238, 228, 204), stroke=True, lw=1.5)
    for i in range(12):
        a = math.radians(i * 30)
        r0 = 19.5 if i % 3 == 0 else 21.5
        cv.line([(math.sin(a) * r0, -math.cos(a) * r0), (math.sin(a) * 23.5, -math.cos(a) * 23.5)], DARK,
                2.0 if i % 3 == 0 else 1.1, cap='butt')
    hh, mm = time
    for a, ln, lw in (((hh % 12 + mm / 60.0) * 30, 13, 3.0), (mm * 6, 20, 2.0)):
        a = math.radians(a)
        cv.line([(0, 0), (math.sin(a) * ln, -math.cos(a) * ln)], DARK, lw)
    cv.ellipse(0, 0, 2.6, fill=BRASS, stroke=True, lw=1.0)


@prop('calendar', w=74, h=118)
def calendar(cv, t=0.0, month='মাঘ', year='১৪০২', flutter=0.0, **kw):
    """Wall calendar with a picture, the Bengali month and a date grid; origin = centre of the page.
    State: month, year (texts), flutter 0..1 (bottom edge lifts in a draught)."""
    w, h = 72, 104
    lift = flutter * (4 + 3 * math.sin(t * 5.0))
    cv.line([(-22, -h / 2), (0, -h / 2 - 10), (22, -h / 2)], DARK, 1.2)
    cv.ellipse(0, -h / 2 - 10, 2.2, fill=IRON)
    page = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2 + lift * 0.4, h / 2 - lift), (-w / 2 + lift * 0.2, h / 2 - lift * 0.3)]
    cv.poly(page, fill=(236, 228, 206), stroke=True)
    with cv.clip(pts=page):
        cv.rect_grad(-w / 2, -h / 2, w, 44, (240, 150, 84), (250, 214, 140))
        cv.ellipse(8, -h / 2 + 30, 11, fill=(252, 236, 170))
        cv.rect(-w / 2, -h / 2 + 34, w, 10, fill=(84, 128, 132))
        cv.line([(-22, -h / 2 + 40), (-20, -h / 2 + 12)], (60, 50, 40), 2.4)
        for a in (-150, -110, -70, -30):
            r = math.radians(a)
            cv.line([(-20, -h / 2 + 12), (-20 + math.cos(r) * 13, -h / 2 + 12 + math.sin(r) * 9 + 4)],
                    (60, 80, 50), 2.2)
        cv.rect(-w / 2, -h / 2 + 44, w, 17, fill=(180, 52, 44))
        put_text(cv, f'{month} {year}'.strip(), 0, -h / 2 + 52.5, 15, fill=(255, 244, 220))
        for r_ in range(5):
            for c_ in range(7):
                cv.rect(-w / 2 + 7 + c_ * 8.6, -h / 2 + 67 + r_ * 7, 5, 3.4,
                        fill=(192, 62, 52) if c_ == 0 else (112, 102, 98))
    cv.rect(-w / 2 - 1, -h / 2 - 2, w + 2, 5, fill=IRON, r=1.5)
    cv.poly(page, stroke=True)


@prop('photo', w=90, h=74, grip=(0, 32), carry='upright', arm='chest')
def photo(cv, t=0.0, w=86, h=68, people=3, ghost=None, garland=False, tilt=0.0, seed=0, col=WOOD_D, **kw):
    """Framed sepia family photograph; origin = centre of the frame.
    State: w, h, people (number of busts), ghost (index of a bust drawn pale and faceless, or None),
    garland (marigold garland of remembrance), tilt (degrees), seed."""
    with cv.at(0, 0, tilt):
        cv.line([(-w * 0.3, -h / 2), (0, -h / 2 - 12), (w * 0.3, -h / 2)], DARK, 1.2)
        cv.ellipse(0, -h / 2 - 12, 2.2, fill=IRON)
        cv.rect(-w / 2, -h / 2, w, h, fill=col, stroke=True, r=2)
        cv.rect(-w / 2 + 6, -h / 2 + 6, w - 12, h - 12, fill=(226, 212, 180), stroke=True, lw=1.3)
        pw, ph = w - 22, h - 22
        cv.rect(-pw / 2, -ph / 2, pw, ph, fill=(198, 162, 114))
        with cv.clip(rect=(-pw / 2, -ph / 2, pw, ph)):
            n = max(1, int(people))
            r = min(8.0, pw / n * 0.3)
            for i in range(n):
                x = -pw / 2 + pw * (i + 0.5) / n
                tall = 0.72 + 0.28 * hash01(i, seed + 7)
                hy = ph / 2 - ph * 0.62 * tall
                pale = ghost is not None and i == ghost
                body = (232, 218, 190, 0.6) if pale else (122, 90, 58)
                face = (238, 226, 200, 0.6) if pale else (216, 182, 136)
                cv.pie(x, ph / 2 + 2, r * 1.7, ph / 2 + 2 - hy - r * 0.6, 180, 360, fill=body)
                cv.ellipse(x, hy, r, r * 1.08, fill=face)
                if not pale:
                    cv.pie(x, hy, r, r * 1.08, 190, 350, fill=(70, 50, 36), chord=True)
                    for sg in (-1, 1):
                        cv.ellipse(x + sg * r * 0.38, hy + r * 0.12, r * 0.13, fill=(60, 42, 30))
        if garland:
            for i in range(25):
                a = math.pi * i / 24
                gx, gy = -math.cos(a) * (w / 2 + 2), -h / 2 + 3 + math.sin(a) * (h + 9)
                cv.ellipse(gx, gy, 3.8, fill=(240, 150, 40) if i % 2 else (246, 190, 60), stroke=True, lw=0.9)

# ------------------------------------------------------------------ doors, storage, vehicles

@prop('door', w=194, h=342)
def door(cv, t=0.0, w=170, h=330, open=0.0, padlock=False, chain=True, col=(134, 86, 54),
         inside=(22, 18, 28), **kw):
    """Wooden double door in its frame.  State: w, h (opening size), open 0..1 (leaves swing
    inwards), padlock (hasp and padlock across the leaves - only when shut), chain (শিকল at the
    top), col, inside (colour of the dark room behind)."""
    frame = shade(col, 0.68)
    cv.rect(-w / 2 - 12, -h - 12, w + 24, h + 12, fill=frame, stroke=True, r=3)
    cv.rect(-w / 2, -h, w, h, fill=inside, stroke=True, lw=1.6)
    o = clamp(open)
    lw_ = (w / 2) * math.cos(math.radians(o * 78))
    leaf = mix(col, (40, 28, 24), o * 0.35)
    for sg in (-1, 1):
        x0 = -w / 2 if sg < 0 else w / 2 - lw_
        cv.rect(x0, -h, lw_, h, fill=leaf, stroke=True, lw=2.0)
        cv.line([(x0 + lw_ / 2, -h + 3), (x0 + lw_ / 2, -3)], shade(leaf, 0.78), 1.4, cap='butt')
        for fy in (0.1, 0.5, 0.88):
            cv.rect(x0 + 2, -h + h * fy - 9, lw_ - 4, 18, fill=shade(leaf, 0.86), stroke=shade(leaf, 0.62), lw=1.2)
            for fx in (0.22, 0.78):
                cv.ellipse(x0 + lw_ * fx, -h + h * fy, 2.0, fill=IRON)
        xi = x0 + lw_ - 9 if sg < 0 else x0 + 9                    # ring handle near the meeting edge
        if lw_ > 22:
            cv.ellipse(xi, -h * 0.47, 2.6, fill=IRON)
            cv.ellipse(xi, -h * 0.47 + 7, 5.5, 6.5, stroke=IRON, lw=1.8)
    if chain:
        x_at = -w / 2 + lw_ - 6
        if o < 0.08:
            _chain(cv, (x_at, -h + 30), (4, -h - 2))
            cv.arc(4, -h - 5, 4, 4, 180, 360, IRON, 2.2)
        else:
            _chain(cv, (x_at, -h + 30), (x_at, -h + 64))
    if padlock and o < 0.08:
        cv.rect(-17, -h * 0.47 - 30, 34, 9, fill=IRON, stroke=True, lw=1.3, r=2)
        cv.ellipse(8, -h * 0.47 - 25.5, 3.6, stroke=STEEL, lw=1.6)
        _padlock(cv, 8, -h * 0.47 - 25, 1.15)
    cv.rect(-w / 2 - 20, -7, w + 40, 7, fill=shade(frame, 0.9), stroke=True, r=2)


@prop('trunk', w=140, h=78)
def trunk(cv, t=0.0, open=0.0, padlock=True, col=(60, 112, 108), **kw):
    """Painted tin trunk (ট্রাঙ্ক).  State: open 0..1 (lid lifted), padlock, col."""
    dk, lt = shade(col, 0.72), shade(col, 1.25)
    o = clamp(open)
    for sg in (-1, 1):
        cv.arc(sg * 66, -30, 6, 9, -90 if sg > 0 else 90, 90 if sg > 0 else 270, IRON, 2.4)
    if o > 0.05:
        cv.rect(-66, -54 - 62 * o, 132, 62 * o + 6, fill=dk, stroke=True, r=4)
        cv.rect(-58, -48 - 62 * o, 116, max(2, 62 * o - 8), stroke=shade(col, 0.5), lw=1.3, r=3)
        cv.rect(-62, -56, 124, 8, fill=(34, 28, 30))
    cv.rect(-64, -52, 128, 52, fill=col, stroke=True, r=3)
    cv.line([(-60, -27), (60, -27)], dk, 1.6)
    cv.line([(-60, -23), (60, -23)], lt, 1.2)
    for sg in (-1, 1):                                             # painted flower sprigs
        cx = sg * 34
        cv.line([(cx - 12, -8), (cx, -14), (cx + 12, -8)], (226, 190, 80), 1.6, smooth=True)
        for a in range(0, 360, 72):
            r = math.radians(a)
            cv.ellipse(cx + math.cos(r) * 5, -38 + math.sin(r) * 5, 3.4, fill=(206, 70, 60))
        cv.ellipse(cx, -38, 2.6, fill=(240, 204, 90))
    for sg in (-1, 1):
        cv.rect(sg * 64 - (0 if sg < 0 else 9), -52, 9, 52, fill=shade(STEEL, 0.8), stroke=True, lw=1.2)
    if o <= 0.05:
        cv.rect(-67, -74, 134, 24, fill=lt, stroke=True, r=6)
        cv.line([(-60, -62), (60, -62)], col, 1.6)
        for sg in (-1, 1):
            cv.rect(sg * 42 - 4, -56, 8, 14, fill=STEEL, stroke=True, lw=1.1, r=1.5)
        cv.rect(-6, -58, 12, 18, fill=STEEL, stroke=True, lw=1.2, r=2)
        if padlock:
            _padlock(cv, 0, -44, 0.9)


@prop('bicycle', w=200, h=126)
def bicycle(cv, t=0.0, roll=0.0, col=(36, 38, 44), **kw):
    """1990s roadster bicycle in side view, facing right; origin = midway between the tyre contact
    points.  State: roll (distance travelled in world units - turns wheels and pedals), col."""
    R = 40.0
    rear, front, bb = (-56, -R), (56, -R), (-6, -36)
    seat, head_t, head_b = (-22, -94), (38, -100), (42, -82)
    spin = roll / R
    cv.line([(-50, -40), (-62, -3)], IRON, 3.0)                    # stand
    for hub in (rear, front):
        cv.ellipse(hub[0], hub[1], R - 2.5, stroke=(40, 36, 36), lw=5.5)
        cv.ellipse(hub[0], hub[1], R - 6.5, stroke=STEEL, lw=1.4)
        for i in range(10):
            a = spin + i * math.pi / 5
            cv.line([hub, (hub[0] + math.cos(a) * (R - 7), hub[1] + math.sin(a) * (R - 7))], (150, 154, 160), 0.9)
        cv.ellipse(hub[0], hub[1], 4, fill=STEEL, stroke=True, lw=1.0)
    cv.arc(rear[0], rear[1], R + 5, R + 5, 185, 330, col, 4.0)
    cv.arc(front[0], front[1], R + 5, R + 5, 215, 320, col, 4.0)
    cv.line([(-30, -88), (-88, -88)], IRON, 3.2)                   # carrier
    cv.line([(-84, -88), rear], IRON, 2.2)
    cv.line([(-60, -88), (-60, -84)], IRON, 2.2)
    for a, b in ((rear, bb), (rear, seat), (bb, seat), (seat, head_t), (bb, head_b), (head_t, head_b)):
        cv.line([a, b], col, 5.2)
    cv.line([head_b, (49, -60), front], col, 4.6, smooth=True)
    cv.capsule(bb, (-44, -40), 9, 5, fill=shade(col, 1.5), stroke=True, lw=1.4)
    ca = spin * 0.5
    px, py = math.cos(ca) * 15, math.sin(ca) * 15
    cv.line([(bb[0] - px, bb[1] - py), (bb[0] + px, bb[1] + py)], STEEL, 2.6)
    for sg in (-1, 1):
        cv.rect(bb[0] + sg * px - 6, bb[1] + sg * py - 2, 12, 4, fill=DARK, r=1)
    cv.line([seat, (-24, -101)], STEEL, 3.0)
    cv.blob([(-42, -103), (-30, -108), (-12, -105), (-8, -101), (-24, -99)], fill=(96, 60, 40), stroke=True, lw=1.6)
    cv.line([head_t, (35, -114)], STEEL, 3.0)
    cv.line([(35, -114), (26, -121), (10, -117)], STEEL, 3.0, smooth=True)
    cv.line([(18, -119.5), (10, -117)], DARK, 5.0)
    cv.ellipse(30, -122, 4.4, fill=STEEL, stroke=True, lw=1.1)     # bell
    cv.ellipse(48, -92, 5.5, 6.5, fill=STEEL, stroke=True, lw=1.3)  # dynamo lamp
    cv.ellipse(50.5, -92, 2.6, 4.5, fill=(240, 226, 170))

# ------------------------------------------------------------------ kitchen, food, yard

@prop('pitha_plate', w=76, h=26, grip=(30, -4), carry='upright', hand='flat', arm='chest')
def pitha_plate(cv, t=0.0, steam=0.0, n=None, big=False, **kw):
    """Steel plate of winter pithe (পাটিসাপটা rolls and পুলি).  State: steam 0..1; n (None = the usual
    mixed plate; an int = exactly n patishapta rolls lying side by side, well apart, to be counted);
    big (True = a plate 1.6 times as large, set on the floor between people)."""
    if n is None and not big:
        cv.ellipse(0, -5, 37, 9.5, fill=STEEL, stroke=True)
        cv.ellipse(0, -6, 29, 6.5, fill=shade(STEEL, 1.3), stroke=shade(STEEL, 0.78), lw=1.2)
        for x, y, a in ((-13, -10, -8), (-6, -14, 6), (-15, -17, -4)):
            with cv.at(x, y, a):
                cv.rect(-13, -4, 26, 8, fill=(242, 224, 182), stroke=True, lw=1.3, r=4)
                cv.ellipse(-12, 0, 2.2, 3, fill=(150, 96, 56))
                cv.line([(-6, -3.5), (-2, 3.5)], (206, 176, 124), 1.0)
        for x, y in ((14, -9), (20, -14)):
            cv.pie(x, y, 10, 7.5, 180, 360, fill=(250, 244, 230), stroke=True, lw=1.3)
            cv.arc(x, y, 7.5, 5, 200, 340, (206, 196, 176), 1.0)
        _steam(cv, 0, -22, 34, t, steam)
        return
    k = 1.6 if big else 1.0
    with cv.at(0, 0, 0, k):
        cv.ellipse(0, -5, 37, 9.5, fill=STEEL, stroke=True, lw=2.4 / k ** 0.5)
        cv.ellipse(0, -6, 29, 6.5, fill=shade(STEEL, 1.3), stroke=shade(STEEL, 0.78), lw=1.2)
        m = 3 if n is None else max(0, int(n))
        step = min(19.0, 52.0 / max(m - 1, 1))
        for i in range(m):                                  # rolls in a row, each one clear of its neighbours
            x = (i - (m - 1) / 2) * step
            with cv.at(x, -9.5, -62):
                cv.rect(-9.5, -4.2, 19, 8.4, fill=(244, 226, 184), stroke=True, lw=1.2, r=4.2)
                cv.line([(-5.5, -3.6), (-2.5, 3.6)], (208, 178, 126), 0.9)
                cv.line([(1.5, -3.6), (4.5, 3.6)], (208, 178, 126), 0.9)
                cv.ellipse(-8.2, 0, 2.0, 2.9, fill=(150, 96, 56))          # the kheer filling at the near end
    _steam(cv, 0, -22 * k, 34 * k, t, steam)


@prop('ras_pot', w=52, h=82, hang=(0, -82))
def ras_pot(cv, t=0.0, rope=True, froth=False, col=(172, 98, 62), **kw):
    """Clay pot of date-palm sap (খেজুর রসের হাঁড়ি) with its hanging rope.
    State: rope (sling up to the hang point), froth (foam at the mouth), col."""
    if rope:
        cv.line([(-12, -47), (0, -76), (12, -47)], (196, 170, 120), 2.0)
        cv.ellipse(0, -79, 3.2, 3.6, stroke=(196, 170, 120), lw=2.0)
    cv.ellipse(0, -22, 25, 22, fill=col, stroke=True)
    cv.arc(0, -22, 19, 16, 200, 280, shade(col, 1.3), 2.0)
    cv.arc(0, -25, 24.5, 10, 20, 160, (236, 226, 204), 1.6)
    cv.rect(-11, -48, 22, 8, fill=shade(col, 0.82), stroke=True, lw=1.6)
    cv.ellipse(0, -49, 14.5, 4.5, fill=(250, 246, 236) if froth else (52, 34, 28), stroke=True, lw=1.8)


@prop('glass', w=16, h=22, grip=(0, -9), carry='upright', arm='chest')
def glass(cv, t=0.0, steam=0.0, **kw):
    """Steel tumbler.  State: steam 0..1 (hot tea / milk)."""
    cv.poly([(-7.5, -21), (7.5, -21), (5.5, 0), (-5.5, 0)], fill=STEEL, stroke=True, lw=1.6)
    cv.ellipse(0, -21, 7.5, 2.2, fill=shade(STEEL, 0.7), stroke=True, lw=1.2)
    cv.line([(-3.5, -16), (-2.8, -4)], (236, 240, 242), 1.6)
    _steam(cv, 0, -24, 22, t, steam, n=2, spread=5)


@prop('cup', w=30, h=20, grip=(11, -9), carry='upright', arm='chest')
def cup(cv, t=0.0, steam=0.0, col=(238, 232, 214), kind='cup', saucer=False, tea=(150, 92, 52), **kw):
    """Tea cup.  State: steam 0..1, col, kind 'cup' (china cup with an ear and a blue band) or 'bhar'
    (clay cup, ভাঁড়, no handle), saucer, tea (colour of what is in it, None = empty)."""
    if kind == 'bhar':
        col = CLAY if col == (238, 232, 214) else col
        cv.poly([(-8.5, -17), (8.5, -17), (5, 0), (-5, 0)], fill=col, stroke=True, lw=1.6)
        cv.line([(-6.8, -9), (6.8, -9)], shade(col, 0.78), 1.2, cap='butt')
        cv.ellipse(0, -17, 8.5, 2.4, fill=tea or shade(col, 0.6), stroke=True, lw=1.3)
        _steam(cv, 0, -20, 20, t, steam, n=2, spread=5)
        return
    if saucer:
        cv.ellipse(0, -1.5, 16, 3.6, fill=col, stroke=True, lw=1.5)
    cv.arc(10, -10, 5.2, 5.2, -90, 90, True, 5.0)                       # the ear
    cv.arc(10, -10, 5.2, 5.2, -90, 90, col, 2.2)
    cv.blob([(-10, -18), (-9.5, -9), (-6, -1.5), (0, -0.5), (6, -1.5), (9.5, -9), (10, -18), (0, -18.6)],
            fill=col, stroke=True, lw=1.6)
    cv.line([(-9.6, -13), (9.6, -13)], (62, 96, 150), 1.8, cap='butt')
    cv.ellipse(0, -18, 10, 2.6, fill=tea or shade(col, 0.82), stroke=True, lw=1.3)
    _steam(cv, 0, -21, 22, t, steam, n=2, spread=5)


@prop('notebook', w=34, h=44, grip=(0, 0), carry='upright', arm='chest')
def notebook(cv, t=0.0, open=0.0, col=(74, 110, 150), lines=True, label=True, seed=0, **kw):
    """School exercise book (খাতা); origin = middle of its lower edge (where a hand holds it).
    State: open 0 (closed, cover towards us) .. 1 (open spread, pages towards us), col (cover),
    lines (ruled, with some handwriting), label (name label on the cover), seed."""
    o = clamp(open)
    paper = (238, 230, 206)
    if o < 0.15:
        cv.rect(-13.5, -41, 28.5, 40, fill=paper, stroke=True, lw=1.2, r=1)          # page block peeking out
        cv.rect(-15, -42, 29, 42, fill=col, stroke=True, lw=1.6, r=2)
        cv.rect(-15, -42, 5, 42, fill=shade(col, 0.7), r=2)                           # spine tape
        if label:
            cv.rect(-5.5, -34, 16, 11, fill=(244, 238, 222), stroke=shade(col, 0.5), lw=1.0, r=1)
            cv.line([(-3, -30.5), (8, -30.5)], (96, 96, 110), 0.9, cap='butt')
            cv.line([(-3, -27), (5, -27)], (96, 96, 110), 0.9, cap='butt')
        return
    xs = lerp(-15, 0, o)                                                              # the spine
    wl, wr = 29 * o, 29
    dip = 3.0 * o                                                                     # pages sag towards the spine
    cv.poly([(xs - wl - 1.5, -41.5), (xs, -42 + dip), (xs + wr + 1.5, -41.5), (xs + wr + 1.5, 0.5), (xs, 1.5 + dip * 0.3),
             (xs - wl - 1.5, 0.5)], fill=col, stroke=True, lw=1.5)
    for sg, wd in ((-1, wl), (1, wr)):
        page = [(xs, -40.5 + dip), (xs + sg * wd, -40), (xs + sg * wd, -1), (xs, 0 + dip * 0.3)]
        cv.poly(page, fill=paper, stroke=shade(paper, 0.6), lw=1.0)
        if lines and wd > 8:
            for i in range(6):
                y = -35 + i * 6.0
                u = hash01(i + (7 if sg > 0 else 0), seed + 11)
                cv.line([(xs + sg * 3, y + dip * 0.6), (xs + sg * (wd - 3), y)], (150, 170, 200), 0.7, cap='butt')
                if u > 0.25:                                                          # handwriting
                    cv.line([(xs + sg * 3.5, y - 1.6 + dip * 0.6), (xs + sg * lerp(3.5, wd - 4, 0.45 + 0.55 * u), y - 1.6)],
                            (58, 62, 96), 1.1, cap='butt', dash=[3.2, 1.6])
    cv.line([(xs, -41 + dip), (xs, 0.5 + dip * 0.3)], shade(paper, 0.55), 1.3, cap='butt')


@prop('bucket', w=48, h=66, hang=(0, -66), held=dict(handle_up=True))
def bucket(cv, t=0.0, water=False, handle_up=False, **kw):
    """Tin bucket.  State: water (filled), handle_up (bail raised for carrying)."""
    col = (156, 166, 172)
    if handle_up:
        cv.arc(0, -39, 22, 27, 180, 360, IRON, 2.2)
    cv.poly([(-23, -40), (23, -40), (17, 0), (-17, 0)], fill=col, stroke=True)
    for fy in (-28, -10):
        k = 17 + 6 * (-fy / 40)
        cv.line([(-k, fy), (k, fy)], shade(col, 0.78), 1.4, cap='butt')
    cv.ellipse(0, -40, 23, 5.5, fill=(92, 132, 160) if water else shade(col, 0.6), stroke=True, lw=1.8)
    if not handle_up:
        cv.arc(0, -39, 22, 12, 0, 180, IRON, 2.2)


@prop('slippers', w=46, h=16, hang=(0, -12))
def slippers(cv, t=0.0, n=2, gap=11.0, splay=8.0, col=(58, 92, 156), mud=0.0, **kw):
    """Hawai chappals left on the ground, toes towards the camera.
    State: n (1 or 2), gap (half distance between them), splay (degrees), col (strap/sole colour),
    mud 0..1 (field mud caked on the soles and straps)."""
    for i in range(int(n)):
        sg = -1 if i == 0 else 1
        with cv.at(sg * gap if n > 1 else 0, -6, -sg * splay):
            cv.ellipse(0, 1.2, 9.5, 6.2, fill=col, stroke=True, lw=1.4)
            cv.ellipse(0, 0, 8.6, 5.2, fill=(240, 238, 230))
            cv.line([(-7, -1.5), (0, 3.2), (7, -1.5)], col, 2.2)
            if mud > 0.02:
                m = clamp(mud)
                for j, (x, y, rx, ry) in enumerate(((-5.5, 3.6, 5.0, 3.0), (4.5, 4.4, 5.6, 2.6), (7.5, 0.5, 3.0, 3.4),
                                                    (-8.0, -0.5, 2.6, 3.0), (0.5, -2.6, 3.4, 1.8), (-1.5, 6.6, 5.0, 2.0))):
                    if j < 2 + 4 * m:
                        cv.ellipse(x, y, rx, ry, fill=(*(MUD_WET if j % 2 else MUD_DRY), 0.55 + 0.4 * m))
                cv.ellipse(3, 8.6, 2.2, 1.6, fill=(*MUD_WET, 0.9 * m))                  # a clod hanging off the edge


@prop('haystack', w=156, h=140)
def haystack(cv, t=0.0, w=150, h=118, seed=0, **kw):
    """Dome of paddy straw (খড়ের গাদা) around a bamboo pole.  State: w, h, seed."""
    cv.line([(0, -h + 6), (3, -h - 20)], WOOD_D, 4.0)
    shape = _dome(-w / 2, w / 2, 0, h, 18, flat=0.35)
    col = (216, 182, 98)
    cv.poly(shape, fill=col, stroke=True)
    with cv.clip(pts=shape):
        for i in range(34):
            x = (hash01(i, seed + 1) - 0.5) * w * 0.92
            y = -hash01(i, seed + 2) * h * 0.9
            ln = 12 + 16 * hash01(i, seed + 3)
            cv.line([(x, y), (x + x / w * 12, y + ln)], shade(col, 0.76) if i % 3 else shade(col, 1.25), 1.5)
        cv.arc(0, -h * 0.02, w * 0.56, h * 0.36, 190, 350, shade(col, 0.7), 1.6)
    for i in range(9):
        x = -w / 2 + w * (i + 0.5) / 9
        cv.line([(x, -2), (x + (hash01(i, seed + 9) - 0.5) * 10, 5)], shade(col, 0.8), 1.8)


@prop('umbrella', w=152, h=132, grip=(0, -13), carry='upright', arm='up')
def umbrella(cv, t=0.0, open=0.0, col=(36, 36, 44), **kw):
    """Black umbrella standing on its crook handle (origin = bottom of the handle).  In a hand it stays
    upright (open over the head); hold('umbrella', rot=180, style='hang', height=0) carries it furled,
    hanging by the crook like a walking stick.  State: open 0 (furled) .. 1 (open), col."""
    o = clamp(open)
    top = -124.0
    cv.arc(-6, -10, 6, 6.5, 0, 180, WOOD, 4.4)
    cv.line([(0, -10), (0, top - 9)], IRON, 2.6)
    hw, drop, sc = lerp(7, 74, o), lerp(86, 40, o), lerp(0, 6, o)
    ye = top + drop
    canopy = [(-hw * math.cos(math.pi * k / 16), ye - drop * math.sin(math.pi * k / 16)) for k in range(17)]
    ribs = 4
    for i in range(ribs):                                           # scalloped hem, right to left
        xa, xb = hw - 2 * hw * i / ribs, hw - 2 * hw * (i + 1) / ribs
        canopy += [(lerp(xa, xb, u), ye - sc * math.sin(math.pi * u)) for u in (0.25, 0.5, 0.75, 1.0)]
    cv.poly(canopy, fill=col, stroke=True)
    for i in range(1, ribs):
        x = hw - 2 * hw * i / ribs
        cv.line([(0, top + 2), (x * 0.6, lerp(top, ye, 0.55)), (x, ye)], shade(col, 1.9), 1.2, smooth=True)
    if o < 0.2:
        cv.line([(-hw - 0.5, top + drop * 0.62), (hw + 0.5, top + drop * 0.62)], shade(col, 2.0), 2.4, cap='butt')
    cv.rect(-1.6, top - 9, 3.2, 9, fill=IRON)


@prop('school_bell', w=44, h=70, hang=(0, 0))
def school_bell(cv, t=0.0, swing=0.0, **kw):
    """School bell: a brass gong plate on a rope with its wooden mallet; origin = the hook it
    hangs from.  State: swing (degrees)."""
    with cv.at(0, 0, swing):
        cv.line([(0, 0), (0, 24)], (196, 170, 120), 2.0)
        cv.ellipse(0, 44, 20, fill=BRASS, stroke=True)
        cv.ellipse(0, 44, 13, stroke=shade(BRASS, 0.72), lw=1.4)
        cv.ellipse(0, 27, 2.4, fill=DARK)
    cv.line([(22, 4), (22, 30)], (196, 170, 120), 1.4)
    cv.limb([(22, 30), (22, 58)], 4.5, WOOD_L, lw=1.4)
    cv.ellipse(22, 61, 6, 5, fill=WOOD, stroke=True, lw=1.4)


# ------------------------------------------------------------------ episode 1 additions: yard, gate, window, things in hands

def _bamboo(cv, p0, p1, w, col=BAMBOO, nodes=4, lw=1.6):
    """A bamboo pole from p0 to p1: outlined stroke, a highlight along it and node rings."""
    cv.limb([p0, p1], w, col, lw=lw, cap='butt')
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    d = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / d, dx / d
    cv.line([(p0[0] + nx * w * 0.2 + dx * 0.04, p0[1] + ny * w * 0.2 + dy * 0.04),
             (p1[0] + nx * w * 0.2 - dx * 0.04, p1[1] + ny * w * 0.2 - dy * 0.04)], shade(col, 1.22), max(1.0, w * 0.16), cap='butt')
    for k in range(1, nodes + 1):
        u = (k - 0.35) / nodes
        cx, cy = p0[0] + dx * u, p0[1] + dy * u
        cv.line([(cx - nx * w / 2, cy - ny * w / 2), (cx + nx * w / 2, cy + ny * w / 2)], shade(col, 0.66), 1.5, cap='butt')


@prop('ghoti', w=34, h=41, grip=(0, -31), carry='upright', arm='hang')
def ghoti(cv, t=0.0, tip=0.0, col=BRASS, **kw):
    """Brass water pot (ঘটি): round belly, narrow neck, flared rim.  A hand holds it by the neck.
    State: tip 0 (standing) .. 1 (fallen on its side, mouth to screen right - flip the Prop for left), col."""
    k = clamp(tip)
    dk = shade(col, 0.72)
    with cv.at(12 * k, lerp(-15.0, -17.0, k), 90 * k):                 # drawn about the middle of the belly
        cv.ellipse(0, 13.2, 8.5, 2.6, fill=dk, stroke=True, lw=1.6)
        cv.blob([(-8, 13), (-15, 7.5), (-17, 0), (-14, -8), (-8, -12.5), (8, -12.5), (14, -8), (17, 0), (15, 7.5), (8, 13)],
                fill=col, stroke=True)
        cv.poly([(-7.5, -11.5), (7.5, -11.5), (6.5, -18), (-6.5, -18)], fill=dk, stroke=True, lw=1.6)
        cv.poly([(-6.5, -18), (6.5, -18), (12.5, -23.5), (-12.5, -23.5)], fill=col, stroke=True, lw=1.6)
        cv.ellipse(0, -23.5, 12.5, 3.0, fill=(58, 42, 30), stroke=True, lw=1.6)
        cv.arc(0, 0, 12.5, 9.5, 195, 262, shade(col, 1.45), 2.2)
        cv.line([(-13.2, 5), (13.2, 5)], shade(col, 0.8), 1.1, cap='butt')
        cv.line([(-6.8, -14.5), (6.8, -14.5)], shade(col, 1.3), 1.1, cap='butt')


@prop('puddle', w=120, h=26)
def puddle(cv, t=0.0, size=1.0, w=120, seed=0, **kw):
    """Spilled water soaking into the ground: a flat dark wet patch with a few highlights; origin = where
    the water lands.  State: size 0..1 (it spreads from the origin), w (full width), seed (outline)."""
    k = clamp(size)
    if k <= 0.02:
        return
    rx, ry = w / 2 * k, w * 0.115 * k
    n = 13

    def ring(f):
        return [(math.cos(2 * math.pi * i / n) * rx * f * (0.78 + 0.34 * hash01(i, seed + 3)),
                 math.sin(2 * math.pi * i / n) * ry * f * (0.78 + 0.34 * hash01(i, seed + 4))) for i in range(n)]
    cv.blob(ring(1.0), fill=(74, 52, 42, 0.46))                      # translucent: throws no shadow
    cv.blob(ring(0.72), fill=(52, 40, 38, 0.44))
    if k > 0.25:
        a = clamp((k - 0.25) * 3)
        cv.arc(-rx * 0.18, -ry * 0.12, rx * 0.42, ry * 0.40, 200, 290, (214, 228, 236, 0.46 * a), 1.6)
        cv.arc(rx * 0.25, ry * 0.10, rx * 0.26, ry * 0.26, 20, 110, (214, 228, 236, 0.38 * a), 1.3)
        cv.ellipse(rx * 0.34, -ry * 0.28, rx * 0.07, ry * 0.10, fill=(226, 236, 242, 0.42 * a))


@prop('khunti', w=20, h=62, grip=(0, -7), carry='rigid', arm='up')
def khunti(cv, t=0.0, col=IRON, **kw):
    """Iron cooking spatula (খুন্তি); origin = the end of its handle, the blade points up.  Carried
    'rigid': the blade points where the fingers point (arm style 'up' = blade up beside the shoulder;
    hold(..., style='hang') lets it point at the floor, rot= turns it in the fist).  State: col."""
    cv.limb([(0, 0), (0, -44)], 3.2, col, lw=1.2)
    cv.ellipse(0, -1.6, 2.9, 2.9, stroke=True, lw=3.2)
    cv.ellipse(0, -1.6, 2.9, 2.9, stroke=col, lw=1.4)
    cv.poly([(-2.6, -42), (2.6, -42), (9.5, -60), (-9.5, -60)], fill=shade(col, 1.38), stroke=True, lw=1.5)
    cv.line([(-6.5, -56.5), (6.5, -56.5)], shade(col, 1.7), 1.1, cap='butt')
    cv.line([(0, -43), (0, -50)], shade(col, 0.8), 1.0)


@prop('stick', w=14, h=112, grip=(0, -108), carry='upright', arm='hang')
def stick(cv, t=0.0, len=112, col=(120, 82, 50), **kw):
    """An old woman's walking stick (লাঠি) standing on its tip (origin), a worn knob at the top.  In a
    hand it stays vertical, the fist round the top, the tip on the ground beside the foot: the default
    length fits CAST['thakuma'] with the default 'hang' arm (hand 108 above the ground at scale 1).  The
    grip point is fixed at (0, -108): for another length pass hold('stick', len=L, grip=(0, 4 - L)).
    State: len, col."""
    cv.limb([(0, 0), (0.6, -len * 0.5), (0, 4 - len)], 4.6, col, lw=1.5)
    cv.line([(0.9, -len * 0.2), (1.2, -len * 0.8)], shade(col, 1.3), 1.0)
    cv.ellipse(0, 3 - len, 4.2, 4.0, fill=shade(col, 0.85), stroke=True, lw=1.4)
    cv.line([(-2.2, -5), (2.2, -5)], shade(col, 0.6), 1.4, cap='butt')
    cv.line([(-2.0, -len * 0.62), (1.8, -len * 0.60)], shade(col, 0.66), 1.2, cap='butt')    # a knot


@prop('twig', w=6, h=46, grip=(0, -5), carry='rigid', hand='fist', arm='up')
def twig(cv, t=0.0, len=46, col=(124, 104, 62), **kw):
    """A thin stick; origin = the held end, the tip points up.  A neem twig for the teeth (hold(...,
    style='chest', height=1)), a little boy's pretend sword (len=70 and the arm free: pose=False).
    Carried 'rigid': it points where the fingers point.  State: len, col."""
    pts = [(0, 0), (0.9, -len * 0.34), (-0.7, -len * 0.68), (0.5, -len)]
    cv.line(pts, True, 5.0, smooth=True)
    cv.line(pts, col, 3.0, smooth=True)
    cv.line([(0.4, -len * 0.45), (3.2, -len * 0.56)], col, 1.6)                               # a stub of a side shoot
    cv.ellipse(0.5, -len, 1.7, 2.1, fill=shade(col, 1.45))                                   # the chewed / cut end


@prop('phone', w=16, h=32, grip=(0, -9), carry='upright', arm='chest',
      light={'dx': 3, 'dy': -27, 'color': (0.75, 0.82, 1.0), 'radius': 240, 'flicker': 0.15})
def phone(cv, t=0.0, lit=1.0, col=(30, 32, 42), **kw):
    """A present-day smartphone held upright, its back (camera and torch LED) to us.  State: lit 0..1
    (the torch: a cool white point light at the LED), col (case)."""
    cv.rect(-7.5, -31, 15, 31, fill=col, stroke=True, lw=1.4, r=3.2)
    cv.line([(-5.6, -3.4), (-5.6, -17)], shade(col, 1.5), 1.0)
    cv.rect(-5.8, -29.2, 11.6, 8.4, fill=shade(col, 1.32), stroke=shade(col, 0.5), lw=0.9, r=2.4)
    cv.ellipse(-2.6, -25, 2.3, fill=(12, 12, 18), stroke=(70, 74, 86), lw=0.8)
    cv.ellipse(-3.1, -25.6, 0.7, fill=(120, 140, 170))
    cv.ellipse(3, -27, 1.5, fill=(244, 246, 236) if lit > 0.05 else (158, 156, 140), stroke=(70, 74, 86), lw=0.6)


@prop_glow('phone')
def phone_glow(cv, t=0.0, lit=1.0, **kw):
    if lit <= 0.02:
        return
    v = clamp(lit)
    cv.glow(3, -27, 56, (130, 160, 235), 0.16 * v, ry=36)                   # the beam's bloom in the fog
    cv.glow(3, -27, 15, (200, 220, 255), 0.7 * v)
    cv.ellipse(3, -27, 2.3, fill=(236 * v, 244 * v, 255 * v))
    cv.line([(-8.8, -27), (-8.8, -6)], (46 * v, 70 * v, 112 * v), 1.5)        # the screen's light spilling round the edge


@prop('pinwheel', w=46, h=94, grip=(0, -9), carry='upright', arm='side')
def pinwheel(cv, t=0.0, spin=1.0, r=22.0, stick=70.0, seed=0, **kw):
    """Paper pinwheel from the fair (চরকি) on a thin stick; origin = the bottom of the stick.
    State: spin (turns per second, 0 = still; set it from the walking speed or a gust), r (vane
    radius), stick (length), seed (phase)."""
    cv.limb([(0, 0), (0, -stick)], 2.6, (216, 192, 144), lw=1.0)
    cols = ((214, 58, 52), (244, 196, 60), (56, 128, 190), (84, 170, 96))
    with cv.at(0, -stick, 360.0 * spin * t + 23.0 * seed):
        for i in range(4):
            with cv.at(0, 0, 90 * i):
                cv.poly([(0, 0), (r * 0.5, r * 0.5), (0, r * 0.52)], fill=shade(cols[i], 1.55), stroke=True, lw=1.0)   # the paper's back
                cv.poly([(0, 0), (r, 0), (r * 0.5, r * 0.5)], fill=cols[i], stroke=True, lw=1.2)                      # the folded sail
        cv.ellipse(0, 0, 2.8, fill=(244, 240, 224), stroke=True, lw=1.1)


@prop('hen', w=50, h=44)
def hen(cv, t=0.0, peck=1.0, walk=0.0, col=(190, 112, 62), seed=0, **kw):
    """A village hen facing screen right (flip the Prop for left).  It lives from t alone: every couple
    of seconds it pecks twice at the ground, then looks about.
    State: peck 0..1 (how much it pecks), walk 0..1 (legs stepping and the body bobbing: key it to 1
    while you move the Prop), col, seed (phase, so two hens are out of step)."""
    u = (t * 0.55 + hash01(seed, 5)) % 1.0
    p = 0.0
    for c0 in (0.12, 0.31):                                               # two quick dips, then head up
        d = (u - c0) / 0.085
        if abs(d) < 1.0:
            p = max(p, 0.5 + 0.5 * math.cos(d * math.pi))
    p *= clamp(peck)
    w = clamp(walk)
    st = math.sin(t * 10.0) * w
    bob = abs(math.cos(t * 10.0)) * 1.8 * w
    hy = -15.0 - bob                                                      # hips
    leg = (216, 164, 72)
    dark, light = shade(col, 0.68), shade(col, 1.22)

    def legs(sg):
        x0, sw = 2.5 * sg - 1, sg * st * 6.0
        lift = max(0.0, -sg * math.cos(t * 10.0)) * 3.0 * w
        cv.line([(x0, hy + 6), (x0 + sw * 0.3 - 1.2, -6 - lift), (x0 + sw, -lift)], leg, 2.0)
        cv.line([(x0 + sw - 3, -lift), (x0 + sw + 5.5, -lift)], leg, 1.9)
    legs(-1)
    a = math.radians(20.0 * p)
    ca, sa = math.cos(a), math.sin(a)
    with cv.at(0, hy, 20.0 * p):                                          # the body tips forward on the hips
        cv.blob([(-11, -9), (-22, -24), (-18, -26), (-15, -19), (-14, -29), (-10, -27), (-9, -16)], fill=dark, stroke=True, lw=1.5)
        cv.blob([(-16, -6), (-12, 3), (0, 6), (11, 2), (15, -7), (10, -15), (-3, -17), (-13, -13)], fill=col, stroke=True)
        cv.blob([(-10, -9), (-6, -1), (4, 1), (8, -5), (1, -10)], fill=dark, stroke=shade(col, 0.5), lw=1.1)
        cv.line([(-6, -5), (2, -3.5)], shade(col, 0.5), 1.0)
    legs(1)
    sx, sy = 10 * ca + 11 * sa, hy + 10 * sa - 11 * ca                    # where the neck leaves the body
    look = 1.4 * vnoise(t * 1.3, seed + 2) * (1 - p)
    hx, hyy = lerp(17.0 + look, 24.0, p), lerp(-39.0 - bob, -5.5, p)
    mid = ((sx + hx) / 2 + 3.0 * (1 - p), (sy + hyy) / 2 + 1.0)
    cv.line([(sx, sy), mid, (hx, hyy)], True, 9.6, smooth=True)
    cv.line([(sx, sy), mid, (hx, hyy)], light, 7.0, smooth=True)
    with cv.at(hx, hyy, 68.0 * p):
        cv.blob([(-3.2, -4), (-2.4, -8.6), (-0.4, -5.8), (1.2, -9.2), (2.6, -5.6), (4.4, -7), (4.2, -3)], fill=(204, 44, 40), stroke=True, lw=1.1)
        cv.poly([(4.4, -1.8), (10.5, 0.6), (4.4, 2.6)], fill=(236, 176, 64), stroke=True, lw=1.1)
        cv.ellipse(3.4, 5.2, 1.8, 2.7, fill=(204, 44, 40), stroke=True, lw=1.0)
        cv.ellipse(0, 0, 5.6, 5.2, fill=light, stroke=True, lw=1.5)
        cv.ellipse(2.0, -1.2, 1.15, fill=(24, 18, 18))


@prop('bamboo_gate', w=110, h=210)
def bamboo_gate(cv, t=0.0, open=0.0, h=118, bars=2, dx=90, dy=90, col=BAMBOO, **kw):
    """The bamboo bar gate (আগল) of a courtyard, seen nearly edge-on in a side view; origin = the foot of
    the FAR post.  Draws that post and `bars` bamboo poles running to where the near post stands, at
    (dx, dy) from the origin - on screen they slant down toward the camera.  Put a 'gate_post' prop at
    (x + dx, y + dy): actors between the two ground lines are then sorted between the posts.
    State: open 0 (barred) .. 1 (the poles lifted out by their near ends and stood against the far
    post, the gap free); h (far post height), bars, dx, dy, col."""
    e = clamp(open)
    lift = e * e * (3 - 2 * e)
    slide = clamp((e - 0.35) / 0.65)
    slide = slide * slide * (3 - 2 * slide)
    _bamboo(cv, (0, 5), (0, -h), 10.5, col, nodes=4)
    cv.ellipse(0, -h, 5.2, 1.8, fill=shade(col, 0.6), stroke=True, lw=1.2)
    n = max(1, int(bars))
    for i in range(n):
        f = (i + 1) / (n + 0.6)
        a0 = (0.0, -f * h)                                                 # lashed to the far post
        b0 = (dx, dy - f * h * 1.085)                                      # resting in the near post
        th0 = math.atan2(b0[1] - a0[1], b0[0] - a0[0])
        l0 = math.hypot(b0[0] - a0[0], b0[1] - a0[1])
        lean = math.radians(-5.0 + 11.0 * i / max(n - 1, 1)) if n > 1 else math.radians(4.0)
        th = lerp(th0, -math.pi / 2 + lean, lift)
        ln = lerp(l0, 1.22 * h, lift)
        a1 = (5.0 + 8.0 * i, 3.0 - 2.0 * i)                                # foot of the pole once it stands on the ground
        ax, ay = lerp(a0[0], a1[0], slide), lerp(a0[1], a1[1], slide)
        _bamboo(cv, (ax, ay), (ax + math.cos(th) * ln, ay + math.sin(th) * ln), 7.0, shade(col, 0.94 + 0.08 * (i % 2)), nodes=5, lw=1.5)
        if slide < 0.5:                                                   # the coir lashing on the post
            for q in (-2.2, 1.2):
                cv.line([(-5.6, a0[1] + q - 2), (5.6, a0[1] + q + 2)], (134, 104, 66, 1 - 2 * slide), 1.7, cap='butt')


@prop('gate_post', w=24, h=128)
def gate_post(cv, t=0.0, h=128, col=BAMBOO, hook=True, **kw):
    """The near post of the 'bamboo_gate' (same bamboo), with a small iron hook near its top for hanging
    a lantern: the hook's seat is at (12, 19 - h) from the origin, so a 'lantern' prop hangs there with
    its base at (x + 12, y + 19 - h + 86).  State: h, col, hook."""
    _bamboo(cv, (0, 6), (0, -h), 12.5, col, nodes=4)
    cv.ellipse(0, -h, 6.2, 2.1, fill=shade(col, 0.6), stroke=True, lw=1.2)
    for f in (0.385, 0.77):                                               # notches the bars rest in
        cv.ellipse(-1.5, -f * 118 * 1.085 * h / 128, 3.6, 3.0, fill=shade(col, 0.5))
    if hook:
        cv.line([(5, 16.5 - h), (13, 18.5 - h), (19, 19.5 - h), (20, 13.5 - h)], IRON, 2.2, smooth=True)


@prop('shutters', w=290, h=160)
def shutters(cv, t=0.0, w=170, h=140, open=1.0, leak=0.0, col=(126, 86, 54), **kw):
    """The two plank leaves of a window seen from inside the room; origin = the CENTRE of the opening
    (w x h).  State: open 1 (both leaves folded back flat on the wall beside the opening, like the ones
    painted in the sets) .. 0 (shut: the leaves fill the opening and a wooden bar drops across them);
    leak 0..1 (shut only: lamp light from outside leaking between the planks and round the edges - the
    glow painter draws the bright lines; the key cannot be called `glow`, draw_prop() owns that word); col."""
    e = clamp(open)
    ang = e * math.pi
    c, sn = math.cos(ang), math.sin(ang)
    y0, hh = lerp(-h / 2, -h / 2 - 8, e) - 3.0 * sn, lerp(h, h + 16, e) + 6.0 * sn      # mid-swing the leaf comes toward us
    face = shade(col, 1.0 - 0.20 * sn)
    line_c, bat_c = shade(face, 0.78), shade(face, 0.86)
    for sg in (-1, 1):
        hinge = sg * (w / 2 + 10 * e)
        if c >= 0:
            wd = max((w / 2 + 10 * e) * c, 5.0)
            x0 = hinge - wd if sg > 0 else hinge
            parts = 3
        else:
            wd = max(46.0 * -c, 5.0)
            x0 = hinge if sg > 0 else hinge - wd
            parts = 2
        cv.rect(x0, y0, wd, hh, fill=face, stroke=True, lw=2)
        for q in range(1, parts):
            cv.line([(x0 + wd * q / parts, y0 + 4), (x0 + wd * q / parts, y0 + hh - 4)], line_c, 1.6)
        if wd > 12:
            for v in (0.22, 0.78):
                cv.rect(x0 + 3, y0 + hh * v - 5, wd - 6, 10, fill=bat_c)
        if c >= 0 and e > 0.02:                                           # the leaf's free edge, seen as it swings in
            ex = x0 if sg > 0 else x0 + wd
            cv.line([(ex, y0), (ex, y0 + hh)], shade(col, 0.55), 2.6, cap='butt')
    if e < 0.2:                                                           # the bar: lifted while the leaves move, down when shut
        up = clamp(e / 0.10)
        bar = shade(col, 0.66)
        for bx in (-w * 0.25, w * 0.25):
            cv.rect(bx - 4, -9, 8, 18, fill=IRON, stroke=True, lw=1.2, r=1.5)
        with cv.at(-w * 0.31, 0, -78.0 * up * up * (3 - 2 * up)):
            cv.rect(0, -5, w * 0.62, 10, fill=bar, stroke=True, lw=1.8, r=2)
            cv.line([(6, -1.5), (w * 0.62 - 6, -1.5)], shade(bar, 1.3), 1.1, cap='butt')
            cv.ellipse(3.5, 0, 1.8, fill=IRON)


@prop_glow('shutters')
def shutters_glow(cv, t=0.0, w=170, h=140, open=1.0, leak=0.0, seed=0, **kw):
    g = clamp(leak) * clamp(1.0 - clamp(open) / 0.25)
    if g <= 0.01:
        return
    g *= 0.9 + 0.1 * flicker(t, seed, 0.6)
    amber = lambda k: (255 * min(1.0, g * k), 190 * min(1.0, g * k), 100 * min(1.0, g * k))

    def vline(x, lw, k):
        ys = [-h / 2 + 2.5, -h / 2 + h * 0.22 - 6, -h / 2 + h * 0.22 + 6, -9.0, 9.0, -h / 2 + h * 0.78 - 6, -h / 2 + h * 0.78 + 6, h / 2 - 2.5]
        for j in range(0, 8, 2):                                          # broken where the battens and the bar cover the gap
            if ys[j + 1] > ys[j]:
                cv.line([(x, ys[j]), (x, ys[j + 1])], amber(k), lw, cap='butt')
    vline(0.0, 2.4, 1.0)
    for q in (1, 2):
        for sg in (-1, 1):
            vline(sg * w * q / 6, 1.3, 0.72)
    for sg in (-1, 1):
        cv.line([(sg * (w / 2 - 1.2), -h / 2 + 3), (sg * (w / 2 - 1.2), h / 2 - 3)], amber(0.6), 1.4, cap='butt')
        cv.line([(-w / 2 + 3, sg * (h / 2 - 1.4)), (w / 2 - 3, sg * (h / 2 - 1.4))], amber(0.8), 1.8, cap='butt')
    cv.glow(0, 0, w * 0.75, (255, 170, 80), 0.16 * g, ry=h * 0.7)


@prop('footprint', w=14, h=30)
def footprint(cv, t=0.0, kind='slipper', a=1.0, squash=1.0, len=30, side='l', dir=0.0, col=(82, 60, 44), **kw):
    """One footprint pressed into damp earth / wet grass, seen from above; origin = its centre, the toes
    point up the screen.  It is translucent (throws no shadow).
    State: kind 'slipper' (a flat sole with tread bars) | 'bare' (heel, ball and five toes); a 0..1
    opacity; squash (1 = true top view, 0.45 = lying on the ground in the usual oblique side view); len;
    side 'l' | 'r'; dir = heading in degrees applied BEFORE the squash (0 = walking up the screen / away,
    90 = to screen right, 180 = toward the camera) - in oblique views use dir, not the Prop's rot; col."""
    a = clamp(a)
    if a <= 0.01:
        return
    m = 1.0 if side == 'l' else -1.0                                      # the big toe is on the inner side
    rim = (226, 208, 170)
    with cv.at(0, 0, 0, 1.0, squash):
        with cv.at(0, 0, dir, len / 30.0):
            if kind in ('bare', 'long'):
                sole = [(-5.2, -7), (-3, -10.6), (1.5, -11.6), (5.0, -9.2), (5.3, -5), (3.2, -1), (1.6, 4), (3.6, 9), (2.9, 13.4),
                        (0, 15), (-3.1, 13.4), (-4.1, 9), (-4.3, 2), (-5.5, -3)]
                toes = [(4.3, -14.0, 2.35, 2.9), (1.0, -15.4, 1.55, 1.95), (-1.6, -14.9, 1.4, 1.75), (-3.7, -13.5, 1.3, 1.6),
                        (-5.5, -11.4, 1.15, 1.45)]
                if kind == 'long':                     # ep02: long, thin, wet, with long reaching toes
                    sole = [(x * 0.72, y * 1.55) for x, y in sole]
                    toes = [(x * 0.8, y * 1.55 - 5.5, rx * 0.75, ry * 2.4) for x, y, rx, ry in toes]
                    col = (70, 84, 92)
            else:
                sole = [(0, -15), (4.6, -12.2), (5.7, -5), (4.5, 3), (4.5, 10), (2.7, 14.4), (0, 15), (-2.8, 14.2), (-4.2, 9),
                        (-4.6, 2), (-6.0, -6), (-4.5, -12.6)]
                toes = []
            sole = [(x * m, y) for x, y in sole]
            cv.blob([(x * 1.06 + 0.7, y * 1.03 + 0.8) for x, y in sole], fill=(*rim, 0.40 * a))       # the squeezed-up rim
            cv.blob(sole, fill=(*col, 0.47 * a))
            cv.blob([(x * 0.72, y * 0.84 + 0.4) for x, y in sole], fill=(*shade(col, 0.72), 0.42 * a))
            for (x, y, rx, ry) in toes:
                cv.ellipse(x * m + 0.5, y + 0.5, rx * 1.15, ry * 1.12, fill=(*rim, 0.36 * a))
                cv.ellipse(x * m, y, rx, ry, fill=(*shade(col, 0.8), 0.49 * a))
                cv.ellipse(x * m, y, rx * 0.6, ry * 0.6, fill=(*shade(col, 0.6), 0.40 * a))
            if kind == 'slipper':
                for y in (-9, -4.5, 0, 9.5):
                    cv.line([(-3.4 * m, y), (3.6 * m, y - 0.6)], (*rim, 0.30 * a), 1.0, cap='butt')


@prop('thala', w=72, h=24)
def thala(cv, t=0.0, n=6, col=BRASS, **kw):
    """Brass plate (কাঁসার থালা) with n coconut-jaggery balls (নারকেল নাড়ু) on it.  State: n, col."""
    cv.ellipse(0, -5, 35, 9, fill=col, stroke=True)
    cv.ellipse(0, -6, 28, 6.4, fill=shade(col, 1.28), stroke=shade(col, 0.72), lw=1.2)
    n = max(0, int(n))
    back = (n + 1) // 2
    off = 3.2 if n - back == back else 0.0                              # equal rows: stagger them so every ball shows
    spots = ([((i - (back - 1) / 2) * 11.5 - off, -13.5) for i in range(back)]
             + [((i - (n - back - 1) / 2) * 11.5 + off, -7.5) for i in range(n - back)])
    for j, (x, y) in enumerate(spots):
        cv.ellipse(x, y, 5.3, 5.0, fill=(246, 236, 212), stroke=True, lw=1.2)
        cv.arc(x, y, 3.2, 3.0, 200, 300, (255, 252, 240), 1.2)
        cv.ellipse(x + 1.6, y + 1.8, 0.8, fill=(206, 186, 150))
        cv.ellipse(x - 1.8, y + 0.6, 0.7, fill=(206, 186, 150))


@prop('bowl', w=44, h=22)
def bowl(cv, t=0.0, fill=0.5, pods=True, col=STEEL, **kw):
    """Steel bowl (বাটি) of shelled peas.  State: fill 0..1 (how full of peas), pods (a few pea pods
    lying on the floor beside it), col."""
    pea, pod = (124, 172, 72), (104, 152, 66)
    if pods:
        for (x, y, r_, op) in ((31, -3.5, -12, False), (40, -1.5, 14, True), (-33, -2.5, 8, False)):
            with cv.at(x, y, r_):
                cv.blob([(-9, 0), (-4, -3), (4, -3), (9, 0), (4, 2.2), (-4, 2.2)], fill=pod, stroke=True, lw=1.1)
                if op:
                    cv.blob([(-6, -0.2), (0, -1.6), (6, -0.2), (0, 1.0)], fill=shade(pod, 1.4))
                    for q in (-3, 0, 3):
                        cv.ellipse(q, -0.2, 1.3, fill=pea)
                else:
                    cv.line([(-7, -0.4), (7, -0.4)], shade(pod, 0.72), 0.9)
    cv.rect(-7.5, -3, 15, 3.4, fill=shade(col, 0.72), stroke=True, lw=1.3, r=1)
    cv.pie(0, -16, 20, 14.5, 0, 180, fill=col, stroke=True)
    cv.arc(0, -16, 15, 10.5, 105, 160, (240, 244, 246), 1.8)
    cv.ellipse(0, -16, 20, 4.8, fill=shade(col, 0.6), stroke=True, lw=1.6)
    f = clamp(fill)
    if f > 0.02:
        with cv.clip(ellipse=(0, -16, 19, 4.2)):
            cv.ellipse(0, -16 + 4.5 * (1 - f), 19, 4.6, fill=pea)
            for i in range(16):
                x, y = (hash01(i, 71) - 0.5) * 34, -16 + 4.5 * (1 - f) + (hash01(i, 72) - 0.5) * 6
                cv.ellipse(x, y, 1.5, 1.3, fill=shade(pea, 0.8) if i % 2 else shade(pea, 1.3))
        if f > 0.6:                                                       # heaped above the rim
            hgt = 7.0 * (f - 0.6) / 0.4
            cv.pie(0, -16.5, 14, 1.5 + hgt, 180, 360, fill=pea, stroke=shade(pea, 0.6), lw=1.0)
            for i in range(8):
                cv.ellipse((hash01(i, 73) - 0.5) * 20, -17.5 - hash01(i, 74) * hgt * 0.7, 1.5, 1.3, fill=shade(pea, 1.3 if i % 2 else 0.8))
        cv.arc(0, -16, 20, 4.8, 0, 180, True, 1.6)


@prop('slate', w=44, h=34, grip=(0, -3), carry='upright', arm='chest')
def slate(cv, t=0.0, drawn=0.0, flat=False, col=(152, 106, 64), **kw):
    """A child's writing slate in a wooden frame; origin = the middle of its lower edge.
    State: drawn 0..1 (a chalk sword appears stroke by stroke), flat (True = lying on the floor, seen
    obliquely; False = upright, face to us, as held in front of the chest), col (frame)."""
    with cv.at(0, 0, 0, 1.0, 0.44 if flat else 1.0):
        cv.rect(-21, -33, 42, 33, fill=col, stroke=True, lw=1.8, r=2)
        cv.rect(-17, -29, 34, 25, fill=(50, 56, 60), stroke=shade(col, 0.55), lw=1.1)
        cv.ellipse(18.6, -30.4, 1.1, fill=shade(col, 0.5))
        d = clamp(drawn)
        if d > 0.01:
            chalk = (238, 238, 228, 0.92)
            h0, tip = (-12.0, -8.5), (12.5, -25.0)
            ux, uy = tip[0] - h0[0], tip[1] - h0[1]
            u1 = clamp(d / 0.55)
            g0 = (h0[0] + ux * 0.22, h0[1] + uy * 0.22)                       # the cross-guard sits here
            cv.line([h0, (h0[0] + ux * 0.86 * u1, h0[1] + uy * 0.86 * u1)], chalk, 2.4)
            if u1 >= 1.0:
                cv.poly([(h0[0] + ux * 0.86 - uy * 0.05, h0[1] + uy * 0.86 + ux * 0.05), tip,
                         (h0[0] + ux * 0.86 + uy * 0.05, h0[1] + uy * 0.86 - ux * 0.05)], fill=chalk)
            u2 = clamp((d - 0.55) / 0.3)
            if u2 > 0:
                nx, ny = -uy * 0.24, ux * 0.24
                cv.line([(g0[0] - nx, g0[1] - ny), (g0[0] - nx + 2 * nx * u2, g0[1] - ny + 2 * ny * u2)], chalk, 2.0)
            if d > 0.88:
                cv.ellipse(h0[0] - 0.6, h0[1] + 0.4, 2.0, fill=chalk)


@prop('marbles', w=50, h=10)
def marbles(cv, t=0.0, n=5, spread=22.0, seed=0, **kw):
    """Glass marbles scattered on the ground.  State: n, spread (half width of the scatter), seed."""
    cols = ((58, 120, 172), (176, 62, 58), (70, 152, 92), (206, 172, 62), (124, 84, 164))
    pts = sorted(((hash01(i, seed + 32) - 0.5) * 9 - 3.2, (i / max(n - 1, 1) - 0.5) * 2 * spread * (0.8 + 0.3 * hash01(i, seed + 31)), i)
                 for i in range(int(n)))
    for y, x, i in pts:
        cv.ellipse(x, y, 3.1, fill=cols[i % 5], stroke=True, lw=1.0)
        cv.arc(x, y, 1.7, 1.7, 30, 150, shade(cols[i % 5], 1.5), 0.9)
        cv.ellipse(x - 1.0, y - 1.1, 0.9, fill=(244, 248, 252))


@prop('bulb', w=18, h=54, light={'dx': 0, 'dy': 43, 'color': (1.15, 1.0, 0.72), 'radius': 380, 'flicker': 0.1})
def bulb(cv, t=0.0, lit=1.0, **kw):
    """A bare electric bulb on a short flex; origin = the point on the ceiling / beam it hangs from
    (the bulb is BELOW the origin).  State: lit 0..1 (key it to 0 for a power cut)."""
    cv.line([(0, 0), (0.6, 13), (0, 26)], (42, 38, 40), 1.8, smooth=True)
    cv.rect(-4.2, 25, 8.4, 9, fill=(54, 46, 44), stroke=True, lw=1.2, r=1.5)
    cv.ellipse(0, 43, 8.2, 10, fill=(252, 240, 196, 0.92) if lit > 0.05 else (212, 220, 214, 0.74), stroke=True, lw=1.4)
    cv.line([(-2.4, 40), (0, 45), (2.4, 40)], (120, 96, 60) if lit <= 0.05 else (255, 250, 230), 1.0)


@prop_glow('bulb')
def bulb_glow(cv, t=0.0, lit=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    v = clamp(lit) * (0.97 + 0.03 * flicker(t, seed, 0.3))
    cv.ellipse(0, 43, 8.2, 10, fill=(255 * v, 236 * v, 170 * v))
    cv.ellipse(0, 44, 3.6, 4.6, fill=(255 * v, 252 * v, 232 * v))
    cv.glow(0, 43, 64, (255, 214, 130), 0.6 * v)


PROP_NAMES = ['lantern', 'kupi', 'match', 'matchbox', 'oven', 'tulsi', 'mat', 'quilt', 'pillow', 'bed', 'chair',
              'mora', 'radio', 'tv', 'clock', 'calendar', 'photo', 'door', 'trunk', 'bicycle', 'pitha_plate',
              'ras_pot', 'glass', 'cup', 'notebook', 'bucket', 'slippers', 'haystack', 'umbrella', 'school_bell',
              'ghoti', 'puddle', 'khunti', 'stick', 'twig', 'phone', 'pinwheel', 'hen', 'bamboo_gate', 'gate_post',
              'shutters', 'footprint', 'thala', 'bowl', 'slate', 'marbles', 'bulb']
assert all(n in PROPS for n in PROP_NAMES)
# props that are set up to be carried with Actor.hold() (anything else is held by its base centre, upright)
HOLDABLE = ['lantern', 'kupi', 'match', 'matchbox', 'cup', 'glass', 'notebook', 'pitha_plate', 'ras_pot', 'bucket',
            'radio', 'umbrella', 'slippers', 'school_bell', 'photo', 'pillow',
            'ghoti', 'khunti', 'stick', 'twig', 'phone', 'pinwheel', 'slate']


@prop('glasses', w=26, h=10, grip=(0, -4), carry='upright', arm='chest', hand='pinch')
def glasses_prop(cv, t=0.0, col=(40, 30, 30), flat=0.0, **kw):
    """A pair of spectacles off the face: held in a hand, or lying on a mat (flat=1: seen from above, the
    arms folded behind).  Use with `actor.set('no_glasses', 1, at=...)` on a character whose spec has
    'glasses'.  State: flat 0..1, col."""
    sy = 1.0 - 0.45 * clamp(flat)
    with cv.at(0, 0, 0, 1.0, sy):
        for sx in (-7.5, 7.5):
            cv.ellipse(sx, -6, 5.6, 5.2, fill=(255, 255, 255, 0.22), stroke=col, lw=1.8)
        cv.line([(-1.9, -6.6), (1.9, -6.6)], col, 1.8)
        cv.line([(-13.0, -6.5), (-15.5, -2.0 - 5 * flat)], col, 1.6)
        cv.line([(13.0, -6.5), (15.5, -2.0 - 5 * flat)], col, 1.6)


@prop('hand_top', w=60, h=200)
def hand_top(cv, t=0.0, skin=(214, 160, 118), sleeve=(132, 44, 56), reach=150.0, cuff=(96, 28, 40), **kw):
    """An insert hand for top-down / table-top close-ups: a forearm in a sleeve that comes in from below
    with the index finger pointing up the screen.  Origin = the FINGERTIP (so `prop.move_to(x, y)` puts the
    finger on a thing); rotate the Prop to bring the arm in from another side.  State: skin, sleeve, cuff,
    reach (length of arm shown)."""
    ol = (46, 30, 30)
    cv.poly([(-17, 78), (17, 78), (25, 78 + reach), (-25, 78 + reach)], fill=sleeve, stroke=ol, lw=2.4)      # sleeve
    cv.rect(-19, 70, 38, 13, fill=cuff, stroke=ol, lw=2.2, r=4)
    cv.blob([(-15, 72), (-17, 52), (-15, 38), (-8, 33), (9, 33), (15, 39), (16, 54), (14, 72)], fill=skin, stroke=ol, lw=2.2)   # back of the hand
    for i, x in enumerate((1.5, 7.5, 12.5)):                                                                  # curled fingers
        cv.ellipse(x, 34 - (1.5 if i == 0 else 0), 4.6, 6.2, fill=shade(skin, 0.93), stroke=ol, lw=1.8)
    cv.blob([(-18, 60), (-25, 50), (-25, 42), (-19, 40), (-14, 48)], fill=skin, stroke=ol, lw=2.0)             # thumb
    cv.blob([(-11.5, 36), (-10.5, 8), (-8.5, 1.5), (-6, 0), (-3.5, 1.5), (-1.5, 8), (-1.0, 36)], fill=skin, stroke=ol, lw=2.2)   # index
    cv.ellipse(-6, 4.2, 2.6, 3.0, fill=shade(skin, 1.12))                                                      # nail


@prop('crop_bloom', w=900, h=60)
def crop_bloom(cv, t=0.0, w=900, depth=60, density=1.0, col=(246, 206, 52), bloom=1.0, size=1.0, seed=0, **kw):
    """A strip of flowering crop laid over a field (সরষে / mustard in bloom by default): small blossom
    clusters on short green stalks scattered over w x depth, origin = left end of the strip's back edge;
    the clusters get bigger toward the front (y + depth).  State: w, depth, density, col (flower colour),
    bloom 0..1 (grows in / wilts), size (cluster scale), seed."""
    k = clamp(bloom)
    if k <= 0.01:
        return
    n = int(w * depth / 260 * density / max(size, 0.3))
    stalk = (96, 128, 52)
    for i in range(n):
        fx, fy = hash01(i, seed + 11), hash01(i, seed + 12)
        x, y = fx * w, fy * depth
        s = size * (0.55 + 0.9 * fy) * (0.7 + 0.5 * hash01(i, seed + 13))
        sway = 1.2 * math.sin(t * 1.3 + i * 0.7) * s
        hgt = 9 * s * k
        cv.line([(x, y), (x + sway, y - hgt)], (*stalk, 0.85), 1.0 * s)
        r = 2.6 * s * k
        cv.ellipse(x + sway, y - hgt, r * 1.25, r, fill=(*col, 0.92))
        cv.ellipse(x + sway + r * 0.9, y - hgt + r * 0.5, r * 0.8, r * 0.7, fill=(*shade(col, 0.88), 0.9))
