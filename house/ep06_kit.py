"""ep06_kit.py - sets, props, a mood and a gesture added for episode 6 «ওম» (registered on import into the
shared registries; nothing shared is rewritten).  `import house.ep06_kit` in the episode.

MOOD
    predawn      the blue hour before a winter dawn: cool, foggy, dim but readable (not a night mood, so no dark toe);
                 a fire or a lantern warms everything near it.

GESTURE (clip)
    warm_hands   both palms held out flat toward a point (a fire), fingers spread, a slow small wiggle.
                 params: target (x, y) | callable, spread (fraction of body height between the hands, 0.05),
                 wiggle (1.0).

SETS
    gur_hearth   খেজুরতলা: the gur-boiling yard under date palms at dawn: a bamboo grove at the left with a path
                 opening (where the sixth boy comes from), date palms with sap pots, a thatched lean-to at the right,
                 a bare earth yard with frosted grass at the edges.  Place the `gur_chula` and `pata_fire` props
                 yourself.  Width 2000.  Anchors: chula (1180, 560), fire (800, 640), stone (930, 668),
                 bamboo_path (300, 548), post (1460, 548: a bamboo post with a nail; a hung lantern's grip goes at
                 (1460, 404)), centre (1000, 620).  Option frost=True.
    pora_bhite   পোড়া ভিটে: a burnt homestead at the village edge: a raised mud plinth, a long scorched mud back
                 wall (a Wall plane for cast shadows, x 360-1240, y 250-560), the stub of a side wall, black
                 charred posts, a fallen beam, ash, bamboo behind.  Place the `broken_oven` prop at anchor 'oven'.
                 Width 1600.  Anchors: oven (800, 600), corner (1130, 584), gate (180, 640), centre (800, 640).
    fire_top     a top-down insert plate of the ground round a small fire: frosty grass, bare earth, an ash ring
                 (for the ring of hands: put a `fire_top` prop at anchor 'fire' and `hand_warm` props round it).
                 option oven=True: a clay oven mouth (round ring) instead of the ash ring (a tea stall's chula).

PROPS
    gur_chula    the long clay hearth with a huge flat pan of boiling sap: lit, steam, boil, gur (0 sap .. 1 thick
                 gur colour).  A light at the fire mouth (left end).  w 420.
    pata_fire    a small fire of dry leaves and sticks on the ground: lit, size, ash.  Light.
    broken_oven  a cracked, half-broken clay oven: lit (fire), coal (0 none, 1 = a coal lying in it), coal_glow
                 (0 = dead black coal .. 1 = glowing).  Light.
    ember_shell  half a coconut shell with a coal in it: lit (glow of the coal; 0 = dead).  carry 'upright'.  Light.
    brand        a burning stick: lit, big (1 = Chacha's big brand from the hearth).  carry 'rigid'.  Light.
    leaf_strip   a strip of date leaf with a scoop of gur: gur 0..1, hard 0..1 (set hard, dull), steam.
    stone        a flat stone seat.
    frost        a patch of white frost on grass: a, w, h, melt 0..1 (shrinks to a few specks).
    dog          Lalu, a village dog curled up lying: head 0..1 (raised), whine 0..1 (shivers, ears back), tail.
    tea_stall    a city tea stall at dawn: a bench, a clay oven with a kettle (lit), glass jars, a tarp edge.  Light.
    fire_top     a small fire seen from straight above: lit, size.  Light.
    hand_warm    a top-down hand held flat over a fire, fingers spread, the forearm coming in from below (rotate the
                 Prop to bring it in from another side); origin = the middle of the palm.  State: skin, sleeve,
                 ghost 0..1 (1 = the sixth boy's hands: ash-grey-blue whatever the fire does - painted as an
                 emissive tint over a black body, so the fire light cannot warm them), small (child's hand),
                 wiggle.
    ladle        a long-handled ladle (হাতা) for stirring the pan.  carry 'rigid'.
"""
from __future__ import annotations

import math

from . import trees
from .gfx import clamp, mix, shade, vnoise, flicker, lerp
from .poses import clip, _hand_to, _world, solve
from .props import _flame, _dome, CLAY, FLAME_CORE
from .sets import (EARTH, GRASS, MUD, MUD_DARK, PAD, SETS, THATCH, THATCH_DARK, WOOD, WOOD_DARK, Y0, Y1, _Outdoor,
                   far, ground)
from .stage import MOODS, Layer, SetBase, Wall, prop, prop_glow
from .trees import rnd

# ====================================================================== mood

MOODS.setdefault('predawn', MOODS['dawn'].but(
    name='predawn', sky_top=(40, 52, 96), sky_bot=(132, 136, 168), ambient=(0.36, 0.40, 0.56),
    indoor=(0.22, 0.24, 0.34), fog_col=(150, 160, 190), fog=0.34, haze=(108, 118, 156), vignette=0.36, grain=0.016))

FIRE_LIGHT = (1.25, 0.64, 0.26)
GUR = (150, 84, 30)
SAP = (196, 168, 112)
ASH = (150, 146, 140)
CHAR = (34, 28, 26)

# ====================================================================== gesture


@clip('warm_hands')
def warm_hands(a, u, P, ctx):
    """Both palms out toward a fire, flat, fingers spread; a small slow wiggle."""
    tgt = _world(ctx.params.get('target'), ctx.t)
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    H = sk.H
    if tgt is None:
        c = sk.point('chest')
        tgt = (c[0] + 0.25 * H, c[1] + 0.1 * H)
    sp = ctx.params.get('spread', 0.05) * H
    wg = ctx.params.get('wiggle', 1.0)
    w1 = math.sin(2 * math.pi * 0.45 * u) * 0.008 * H * wg
    w2 = math.sin(2 * math.pi * 0.45 * u + 1.9) * 0.008 * H * wg
    c = sk.point('chest')
    dx, dy = tgt[0] - c[0], tgt[1] - c[1]
    d = math.hypot(dx, dy) or 1.0
    reach = min(d, 0.36 * H)                                   # never further than the arms go
    gx, gy = c[0] + dx / d * reach, c[1] + dy / d * reach
    aim = math.degrees(math.atan2(dx, dy)) if d > 1 else 90.0   # fingers toward the fire
    out = {}
    side_dir = 1.0 if abs(ctx.face) < 0.75 or abs(ctx.face) > 1.25 else 0.0
    # the two hands: side by side across the body (front / back views) or one above the other (profile)
    if side_dir:
        out.update(_hand_to(a, P, ctx, 'l', (gx - sp + w1, gy + w2), aim=aim - 8, bend=-1))
        out.update(_hand_to(a, P, ctx, 'r', (gx + sp - w1, gy - w2), aim=aim + 8, bend=1))
    else:
        out.update(_hand_to(a, P, ctx, 'l', (gx + w1, gy - sp * 0.5 + w2), aim=aim - 6))
        out.update(_hand_to(a, P, ctx, 'r', (gx - w1 * 0.5, gy + sp * 0.5 - w2), aim=aim + 6))
    out.update(hand_l='open', hand_r='open', arm_l_z='front', arm_r_z='front', shrug=max(P.get('shrug', 0), 0.35))
    return out

# ====================================================================== fire painters


def _fire(cv, x, y, w, h, t, lit, seed=0, n=5, core=True, alpha=1.0):
    """A bed of flames standing on y, spread over w."""
    if lit <= 0.02:
        return
    for i in range(n):
        u = (i + 0.5) / n
        ox = x + (u - 0.5) * w
        hh = h * lit * (0.55 + 0.45 * math.sin(math.pi * u)) * (0.85 + 0.3 * vnoise(t * 2.3, seed + i * 7))
        _flame(cv, ox, y, hh, t, seed + i * 5, col=(255, 150, 54, 0.9 * alpha), core=FLAME_CORE if core else None,
               w=w / n * 0.9)


def _embers(cv, x, y, w, t, lit, seed=0, n=10):
    for i in range(n):
        ex = x + rnd(seed, i, -0.5, 0.5) * w
        ey = y + rnd(seed, i + 30, -4, 3)
        g = 0.5 + 0.5 * math.sin(t * rnd(seed, i + 60, 2, 5) + i)
        cv.ellipse(ex, ey, rnd(seed, i + 90, 2.5, 5), rnd(seed, i + 120, 1.6, 3),
                   fill=(255, 120 + 80 * g, 40, clamp(lit) * (0.6 + 0.4 * g)))


def _sparks(cv, x, y, t, lit, seed=0, n=6, h=120):
    """Sparks drifting up from a fire."""
    for i in range(n):
        per = rnd(seed, i, 1.4, 2.6)
        ph = ((t + rnd(seed, i + 10, 0, per)) % per) / per
        sx = x + rnd(seed, i + 20, -20, 20) + math.sin(ph * 6 + i) * 10
        sy = y - ph * h
        a = clamp(lit) * (1 - ph) * 0.9
        cv.ellipse(sx, sy, 1.6, fill=(255, 200, 110, a))


def _steam_big(cv, x, y, w, h, t, amount, seed=0, n=6):
    """Billowing steam over a pan: soft overlapping puffs that rise, widen and fade."""
    if amount <= 0.01:
        return
    for i in range(n):
        per = rnd(seed, i, 3.0, 5.0)
        ph = ((t + rnd(seed, i + 7, 0, per)) % per) / per
        bx = x + rnd(seed, i + 3, -0.45, 0.45) * w + vnoise(t * 0.4 + i, seed + i) * 30
        by = y - ph * h
        r = 18 + ph * 46
        a = amount * 0.13 * math.sin(math.pi * ph)
        cv.ellipse(bx + ph * 30, by, r * 1.3, r, fill=(236, 238, 244, a))

# ====================================================================== props


@prop('gur_chula', w=420, h=110, light={'dx': 168, 'dy': -18, 'color': FIRE_LIGHT, 'radius': 430, 'flicker': 1.6})
def gur_chula(cv, t=0.0, lit=1.0, steam=1.0, boil=1.0, gur=0.5, seed=0, **kw):
    """The long clay hearth (জ্বাল দেওয়ার চুলা) with the huge flat pan of date sap."""
    # clay bank
    cv.poly([(-212, 0), (-206, -52), (-180, -64), (180, -64), (206, -52), (212, 0)], fill=MUD, stroke=True)
    cv.line([(-200, -46), (200, -46)], shade(MUD, 0.85), 2)
    for i in range(7):                                         # hand-smoothed clay strokes
        x = -180 + i * 58
        cv.line([(x, -36), (x + 30, -12)], shade(MUD, 0.88), 1.6)
    # fire mouth at the right end (Chacha's side; the boys warm at their own fire to the left)
    cv.pie(168, 0, 30, 36, 180, 360, fill=(40, 22, 18), stroke=True, lw=2.0)
    for (x0, y0, x1, y1) in ((192, -6, 250, 4), (176, -10, 236, -14), (160, -4, 226, 10)):   # date-leaf fuel
        cv.line([(x0, y0), (x1, y1)], (150, 118, 64), 4)
        for k in range(5):
            px = x0 + (x1 - x0) * (k + 1) / 6
            py = y0 + (y1 - y0) * (k + 1) / 6
            cv.line([(px, py), (px + 6, py - 7)], (170, 140, 80), 1.6)
            cv.line([(px, py), (px + 6, py + 6)], (170, 140, 80), 1.6)
    cv.ellipse(168, -50, 38, 12, fill=(30, 24, 22, 0.35))                     # smoke-black above the mouth
    # the pan: a wide shallow tray seen from a little above
    cv.ellipse(0, -66, 200, 20, fill=(70, 64, 60), stroke=True, lw=2.2)
    col = mix(SAP, GUR, clamp(gur))
    cv.ellipse(0, -68, 188, 15, fill=col)
    if boil > 0.02:                                            # bubbles and foam
        for i in range(26):
            per = rnd(seed, i, 0.5, 1.2)
            ph = ((t + rnd(seed, i + 40, 0, per)) % per) / per
            bx = rnd(seed, i + 80, -170, 170)
            by = -68 + rnd(seed, i + 120, -10, 10) * (1 - abs(bx) / 200)
            r = (2 + 5 * ph) * boil
            cv.ellipse(bx, by, r, r * 0.55, stroke=(*shade(col, 1.35), (1 - ph) * boil), lw=1.2)
        cv.ellipse(-60, -68, 70, 6, fill=(*shade(col, 1.25), 0.35 * boil))
    cv.arc(0, -66, 200, 20, 0, 180, (40, 36, 34), 3)
    _steam_big(cv, 0, -78, 360, 230, t, steam, seed + 3, n=9)


@prop_glow('gur_chula')
def gur_chula_glow(cv, t=0.0, lit=1.0, steam=1.0, seed=0, **kw):
    if lit > 0.02:
        with cv.clip(ellipse=(168, 0, 29, 35)):
            cv.rect(136, -40, 64, 40, fill=(200 * lit, 80 * lit, 22 * lit))
            _fire(cv, 168, 0, 50, 34, t, lit, seed, n=4)
        _embers(cv, 168, -2, 50, t, lit, seed)
        cv.glow(168, -10, 80, (255, 130, 50), 0.45 * lit * flicker(t, seed, 2.0))
        cv.glow(0, -70, 200, (255, 150, 70), 0.08 * lit, ry=22)     # the pan catches the fire light


@prop('pata_fire', w=110, h=60, light={'dx': 0, 'dy': -26, 'color': FIRE_LIGHT, 'radius': 380, 'flicker': 2.2})
def pata_fire(cv, t=0.0, lit=1.0, size=1.0, ash=0.0, seed=0, **kw):
    """A small fire of dry leaves and sticks on the ground (warming hands)."""
    s = size
    cv.ellipse(0, -2, 58 * s, 10 * s, fill=mix((60, 52, 46), ASH, 0.5 + 0.5 * clamp(ash)))
    for k, (a, l) in enumerate(((-28, 62), (24, 58), (-8, 54), (40, 46), (-46, 48))):     # crossed sticks
        r = math.radians(a)
        x0, y0 = -math.sin(r) * l * 0.5 * s, 2
        x1, y1 = math.sin(r) * l * 0.5 * s, -math.cos(r) * 22 * s - 4
        cv.line([(x0, y0), (x1, y1)], (92, 62, 40) if ash < 0.5 else (60, 56, 52), 5 * s)
    for i in range(8):                                         # curled dry leaves
        cv.ellipse(rnd(seed, i, -46, 46) * s, rnd(seed, i + 9, -8, 2) * s, 9 * s, 3.5 * s, fill=(150, 110, 60),
                   rot=rnd(seed, i + 20, -40, 40))


@prop_glow('pata_fire')
def pata_fire_glow(cv, t=0.0, lit=1.0, size=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    s = size
    _embers(cv, 0, -3, 70 * s, t, lit, seed, n=12)
    _fire(cv, 0, -2, 80 * s, 70 * s, t, lit, seed, n=5)
    _sparks(cv, 0, -50 * s, t, lit, seed, n=7, h=130 * s)
    cv.glow(0, -24 * s, 110 * s, (255, 136, 52), 0.5 * lit * flicker(t, seed, 2.0))


@prop('broken_oven', w=130, h=66, light={'dx': 0, 'dy': -24, 'color': FIRE_LIGHT, 'radius': 360, 'flicker': 2.0})
def broken_oven(cv, t=0.0, lit=0.0, coal=0.0, coal_glow=0.0, seed=0, **kw):
    """A cracked clay oven with a chunk of its rim broken away, soot-blackened; optionally one coal in its mouth."""
    clay = shade(CLAY, 0.78)
    pts = _dome(-60, 60, 0, 60, 16, flat=0.55)
    pts = [(x, y + (14 if x > 18 and y < -40 else 0)) for x, y in pts]       # the broken shoulder
    cv.poly(pts, fill=clay, stroke=True)
    cv.poly([(18, -46), (30, -40), (46, -46), (52, -34), (36, -30)], fill=shade(clay, 0.7), stroke=True, lw=1.4)  # the break
    for (x0, y0, x1, y1) in ((-40, -10, -26, -38), (-26, -38, -30, -52), (30, -8, 40, -26)):                     # cracks
        cv.line([(x0, y0), (x1, y1)], (60, 40, 30), 1.6)
    cv.ellipse(-10, -50, 30, 10, fill=(28, 22, 20, 0.6))                   # soot
    cv.pie(0, 0, 23, 31, 180, 360, fill=(34, 22, 20), stroke=True, lw=2.0)
    cv.ellipse(0, -2, 20, 4, fill=(110, 104, 98))                         # old ash
    if coal > 0.02 and coal_glow < 0.5:
        cv.ellipse(2, -6, 8 * coal, 5.5 * coal, fill=(26, 24, 24), stroke=(60, 56, 54), lw=1.0)
    for k in range(3):                                                    # broken chunks on the ground
        cv.poly([(70 + k * 16, 0), (76 + k * 16, -9 + k), (86 + k * 16, -6), (84 + k * 16, 0)], fill=shade(clay, 0.9), stroke=True, lw=1.2)


@prop_glow('broken_oven')
def broken_oven_glow(cv, t=0.0, lit=0.0, coal=0.0, coal_glow=0.0, seed=0, **kw):
    if coal > 0.02 and coal_glow > 0.02:
        g = coal_glow * (0.8 + 0.2 * math.sin(t * 3))
        cv.ellipse(2, -6, 8 * coal, 5.5 * coal, fill=(255 * g, 110 * g, 30 * g))
        cv.glow(2, -6, 26, (255, 120, 40), 0.5 * g)
    if lit > 0.02:
        with cv.clip(ellipse=(0, 0, 22, 30)):
            cv.rect(-24, -32, 48, 32, fill=(200 * lit, 78 * lit, 22 * lit))
            _fire(cv, 0, -1, 40, 30, t, lit, seed, n=3)
        _fire(cv, -4, -52, 46, 64 * lit, t, lit, seed + 11, n=4)        # flames out of the top and the break
        _fire(cv, 34, -42, 26, 40 * lit, t, lit, seed + 17, n=2)
        _sparks(cv, 0, -80, t, lit, seed, n=8, h=150)
        cv.glow(0, -30, 120, (255, 130, 50), 0.6 * lit * flicker(t, seed, 2.0))


@prop('ember_shell', w=36, h=20, grip=(0, -4), carry='upright', arm='chest', hand='grip',
      light={'dx': 0, 'dy': -12, 'color': (1.2, 0.55, 0.22), 'radius': 150, 'flicker': 1.2})
def ember_shell(cv, t=0.0, lit=1.0, seed=0, **kw):
    """Half a coconut shell (মালা) with a coal in it."""
    cv.pie(0, -14, 17, 14, 0, 180, fill=(110, 72, 44), stroke=True, lw=1.8)
    for k in range(6):
        x = -13 + k * 5
        cv.line([(x, -10), (x + 2, -3)], (80, 52, 32), 1.0)
    cv.ellipse(0, -14, 17, 4, fill=(70, 46, 30), stroke=True, lw=1.4)
    cv.ellipse(0, -16, 7, 4.5, fill=(30, 26, 26))


@prop_glow('ember_shell')
def ember_shell_glow(cv, t=0.0, lit=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    g = lit * (0.8 + 0.2 * math.sin(t * 2.6 + seed))
    cv.ellipse(0, -16, 6.5, 4.2, fill=(255 * g, 120 * g, 34 * g))
    cv.ellipse(-1, -17, 3, 1.8, fill=(255, 220 * g, 140 * g, g))
    cv.glow(0, -16, 30, (255, 120, 40), 0.55 * g)


@prop('brand', w=14, h=90, grip=(0, -14), carry='rigid', arm='side', hand='grip',
      light={'dx': 0, 'dy': -78, 'color': FIRE_LIGHT, 'radius': 260, 'flicker': 2.4})
def brand(cv, t=0.0, lit=1.0, big=0.0, seed=0, **kw):
    """A burning stick from an oven (চ্যালা কাঠ)."""
    L = 78 + 40 * big
    w = 6 + 4 * big
    cv.line([(0, 0), (1.5, -L)], (100, 70, 46), w + 2)
    cv.line([(0, 0), (1.5, -L)], (128, 92, 60), w)
    cv.line([(1, -L * 0.8), (1.5, -L)], (30, 24, 22), w + 1)                      # the charred end


@prop_glow('brand')
def brand_glow(cv, t=0.0, lit=1.0, big=0.0, seed=0, **kw):
    if lit <= 0.02:
        return
    L = 78 + 40 * big
    _embers(cv, 1.5, -L + 4, 8 + 4 * big, t, lit, seed, n=4)
    _fire(cv, 1.5, -L + 2, 16 + 12 * big, (26 + 22 * big), t, lit, seed, n=2 + int(big))
    cv.glow(1.5, -L - 8, 46 + 30 * big, (255, 140, 54), 0.5 * lit * flicker(t, seed, 2.4))


@prop('leaf_strip', w=64, h=10, grip=(-24, -3), carry='rigid', hand='pinch')
def leaf_strip(cv, t=0.0, gur=1.0, hard=0.0, steam=0.0, seed=0, **kw):
    """A strip of date leaf with a scoop of gur on it."""
    leaf = (150, 150, 72)
    cv.poly([(-32, -2), (30, -5), (32, -3), (-30, 1)], fill=leaf, stroke=True, lw=1.2)
    cv.line([(-31, -1), (31, -4)], shade(leaf, 0.75), 0.8)
    if gur > 0.02:
        col = mix((170, 96, 34), (96, 58, 30), clamp(hard))
        cv.blob([(-10, -3), (-8, -9 * gur), (4, -11 * gur), (14, -6 * gur), (12, -3)], fill=col, stroke=True, lw=1.0)
        if hard < 0.5:
            cv.ellipse(0, -8 * gur, 4, 1.6, fill=(240, 200, 140, 0.6 * (1 - hard)))      # wet shine
        else:
            cv.line([(-4, -6 * gur), (6, -8 * gur)], shade(col, 0.6), 0.8)               # a crack in the set gur
    if steam > 0.01:
        from .props import _steam
        _steam(cv, 2, -10, 18, t, steam, n=2, spread=4)


@prop('stone', w=80, h=24)
def stone(cv, t=0.0, frost=0.0, **kw):
    col = (150, 146, 138)
    cv.blob([(-40, 0), (-38, -12), (-20, -22), (16, -23), (36, -14), (40, 0)], fill=col, stroke=True, lw=2.0)
    cv.line([(-26, -17), (20, -18)], shade(col, 1.18), 3)
    if frost > 0.01:
        for i in range(30):
            cv.ellipse(rnd(7, i, -34, 34), rnd(7, i + 40, -20, -4), 1.6, fill=(250, 252, 255, 0.8 * frost))


@prop('frost', w=120, h=24)
def frost(cv, t=0.0, a=1.0, w=120, h=26, melt=0.0, seed=0, **kw):
    """White hoar frost on grass, a patch seen in the usual oblique view (origin = centre of the patch)."""
    a = clamp(a)
    if a <= 0.01:
        return
    k = 1.0 - 0.85 * clamp(melt)
    cv.ellipse(0, 0, w * 0.5 * k, h * 0.5 * k, fill=(236, 242, 250, 0.55 * a))
    n = int(70 * k)
    for i in range(n):
        u = rnd(seed, i, 0, 2 * math.pi)
        r = math.sqrt(rnd(seed, i + 100)) * 0.55
        x, y = math.cos(u) * w * r * k, math.sin(u) * h * r * k
        cv.line([(x, y), (x + rnd(seed, i + 200, -3, 3), y - rnd(seed, i + 300, 4, 9))], (248, 250, 255, 0.85 * a), 1.4)


@prop('dog', w=110, h=44)
def dog(cv, t=0.0, head=0.0, whine=0.0, tail=0.0, col=(186, 140, 90), seed=0, **kw):
    """Lalu: a village dog lying curled on its side, facing screen left; origin = middle of its belly line."""
    sh = whine * 1.2 * math.sin(t * 40)
    br = 1 + 0.03 * math.sin(t * 2.0)                       # breathing
    with cv.at(sh, 0):
        cv.blob([(-46, 0), (-50, -14), (-30, -30 * br), (10, -34 * br), (40, -24), (50, -8), (44, 0)], fill=col, stroke=True)
        cv.ellipse(30, -6, 20, 7, fill=shade(col, 0.88), stroke=True, lw=1.6)            # hind leg
        cv.line([(-40, -4), (-66, -2)], shade(col, 0.9), 9)                               # fore paws
        tw = math.sin(t * 6) * 6 * tail
        cv.line([(46, -10), (62, -6 + tw), (66, 4)], col, 7, smooth=True)                 # tail curled round
        hy = -16 - 18 * head
        cx, cy = -52, hy
        cv.ellipse(cx, cy, 17, 13, fill=col, stroke=True, lw=1.8)                        # head
        cv.ellipse(cx - 15, cy + 4, 9, 6.5, fill=shade(col, 1.1), stroke=True, lw=1.5)    # muzzle
        cv.ellipse(cx - 23, cy + 2, 2.6, 2.2, fill=(30, 24, 22))                          # nose
        ear = -0.4 * whine
        cv.poly([(cx + 4, cy - 10), (cx + 14 + 6 * ear, cy - 20 - 6 * (1 - whine)), (cx + 13, cy - 4)], fill=shade(col, 0.75),
                stroke=True, lw=1.4)
        if head > 0.3:
            cv.ellipse(cx - 6, cy - 3, 2.2, 2.4 * (0.4 + 0.6 * head), fill=(30, 24, 22))   # eye open
        else:
            cv.line([(cx - 9, cy - 3), (cx - 3, cy - 2)], (40, 30, 26), 1.2)              # asleep


@prop('tea_stall', w=300, h=200, light={'dx': -70, 'dy': -96, 'color': FIRE_LIGHT, 'radius': 300, 'flicker': 1.4})
def tea_stall(cv, t=0.0, lit=1.0, seed=0, **kw):
    """A pavement tea stall: plank counter on legs, a clay oven on a stand with a kettle, glass jars, a bench."""
    wood = (120, 84, 56)
    cv.rect(-150, -100, 300, 14, fill=shade(wood, 1.1), stroke=True, lw=2)                 # counter top
    for x in (-140, 130):
        cv.rect(x, -88, 10, 88, fill=wood, stroke=True, lw=1.6)
    cv.rect(-150, -86, 300, 50, fill=(150, 64, 50), stroke=True, lw=1.6)                   # painted front
    # oven on the counter at the left, kettle on it
    ox, oy = -70, -100
    cv.poly([(ox - 34, oy), (ox - 30, oy - 44), (ox + 30, oy - 44), (ox + 34, oy)], fill=CLAY, stroke=True)
    cv.pie(ox, oy, 14, 18, 180, 360, fill=(40, 22, 18), stroke=True, lw=1.6)
    cv.ellipse(ox, oy - 62, 22, 16, fill=(170, 168, 160), stroke=True, lw=1.8)            # kettle
    cv.line([(ox + 18, oy - 64), (ox + 34, oy - 76)], (170, 168, 160), 4)
    cv.arc(ox, oy - 74, 16, 12, 180, 360, (110, 108, 100), 2.2)
    for i, x in enumerate((20, 52, 84, 116)):                                              # glass jars of biscuits
        cv.rect(x - 12, oy - 34, 24, 34, fill=(214, 226, 230, 0.6), stroke=True, lw=1.4, r=4)
        cv.rect(x - 9, oy - 22, 18, 20, fill=(200, 150, 90) if i % 2 else (230, 200, 130))
        cv.rect(x - 10, oy - 38, 20, 6, fill=(190, 50, 40), stroke=True, lw=1.0)
    for k in range(5):                                                                     # glasses in a row
        cv.rect(-20 + k * 0 - 30 + k * 10, oy - 14, 7, 14, fill=(230, 236, 236, 0.7), stroke=True, lw=0.8)
    cv.line([(-160, -200), (160, -196)], (40, 70, 120), 8)                                 # tarp edge
    cv.poly([(-160, -200), (160, -196), (166, -180), (-166, -184)], fill=(52, 92, 150), stroke=True, lw=1.4)


@prop_glow('tea_stall')
def tea_stall_glow(cv, t=0.0, lit=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    ox, oy = -70, -100
    with cv.clip(ellipse=(ox, oy, 13, 17)):
        cv.rect(ox - 14, oy - 18, 28, 18, fill=(220 * lit, 90 * lit, 26 * lit))
        _fire(cv, ox, oy, 22, 16, t, lit, seed, n=2)
    cv.glow(ox, oy - 10, 50, (255, 130, 50), 0.5 * lit)
    from .props import _steam
    _steam(cv, ox + 36, oy - 80, 40, t, 0.8, n=3, spread=8)


@prop('fire_top', w=140, h=140, light={'dx': 0, 'dy': 0, 'color': FIRE_LIGHT, 'radius': 420, 'flicker': 2.0})
def fire_top(cv, t=0.0, lit=1.0, size=1.0, seed=0, **kw):
    """Sticks of a small fire seen from straight above (origin = the centre)."""
    s = size
    for k in range(7):
        a = math.radians(k * 360 / 7 + rnd(seed, k, -14, 14))
        cv.line([(math.cos(a) * 14 * s, math.sin(a) * 14 * s), (math.cos(a) * 66 * s, math.sin(a) * 66 * s)],
                (84, 58, 40), 9 * s)
        cv.line([(math.cos(a) * 14 * s, math.sin(a) * 14 * s), (math.cos(a) * 34 * s, math.sin(a) * 34 * s)], CHAR, 9 * s)


@prop_glow('fire_top')
def fire_top_glow(cv, t=0.0, lit=1.0, size=1.0, seed=0, **kw):
    if lit <= 0.02:
        return
    s = size * (0.85 + 0.15 * lit)
    for i in range(14):                                         # tongues of flame seen from above: radial blobs
        a = i * 2 * math.pi / 14 + t * 0.6 + vnoise(t * 1.3, seed + i) * 0.5
        r = (26 + 30 * (0.5 + 0.5 * vnoise(t * 3.1, seed + i * 3))) * s * lit
        x, y = math.cos(a) * r * 0.5, math.sin(a) * r * 0.5
        cv.ellipse(x, y, r * 0.55, r * 0.28, fill=(255, 140, 50, 0.55), rot=math.degrees(a))
    cv.ellipse(0, 0, 34 * s * lit, fill=(255, 190, 90, 0.85))
    cv.ellipse(0, 0, 18 * s * lit, fill=(255, 240, 190, 0.9))
    _embers(cv, 0, 0, 120 * s, t, lit, seed, n=18)
    cv.glow(0, 0, 150 * s, (255, 130, 50), 0.6 * lit * flicker(t, seed, 2.0))


def _hand_shape(cv, skin, sleeve, ol, small, wig, t, seed, lw=2.2):
    """A flat hand seen from above, fingers up the screen (toward the fire), the forearm coming from below."""
    k = 0.82 if small else 1.0
    with cv.at(0, 0, 0, k, k):
        cv.poly([(-25, 44), (25, 44), (31, 230), (-31, 230)], fill=sleeve, stroke=ol, lw=lw)             # sleeve / forearm
        cv.rect(-27, 36, 54, 16, fill=shade(sleeve, 0.8) if len(sleeve) == 3 else sleeve, stroke=ol, lw=lw, r=5)
        for i, ang in enumerate((-16, -5, 5, 15)):                                                    # four fingers, fanned
            a = math.radians(ang * (1.0 + 0.25 * wig * math.sin(t * 1.4 + seed)) )
            ln = (40, 46, 44, 36)[i]
            bx, by = -15 + i * 10, -14
            ex, ey = bx + math.sin(a) * ln, by - math.cos(a) * ln
            cv.capsule((bx, by), (ex, ey), 6.4, 5.6, fill=skin, stroke=ol, lw=lw * 0.85)
        cv.blob([(-24, 40), (-28, 6), (-22, -18), (22, -18), (27, 4), (23, 40)], fill=skin, stroke=ol, lw=lw)  # the back of the hand
        for i in range(4):                                                                             # knuckles
            cv.arc(-15 + i * 10, -12, 4, 2.5, 200, 340, (*ol[:3], 0.5) if len(ol) == 3 else ol, 1.2)
        a = math.radians(-58 + 6 * wig * math.sin(t * 1.1 + seed))                                   # thumb, out to the side
        cv.capsule((-22, 18), (-22 + math.sin(a) * 34, 18 - math.cos(a) * 34), 7.4, 6.2, fill=skin, stroke=ol, lw=lw * 0.85)


GHOST_HAND = (112, 124, 144)


@prop('hand_warm', w=60, h=200)
def hand_warm(cv, t=0.0, skin=(206, 150, 108), sleeve=(130, 60, 50), ghost=0.0, small=True, wiggle=1.0, seed=0, **kw):
    """Top-down hand held flat over a fire (origin = the palm centre; the arm comes in from below)."""
    g = clamp(ghost)
    sk = mix(skin, (6, 6, 8), g)                    # the ghost's body is black: the fire cannot light it
    sl = mix(sleeve, (6, 6, 8), g * 0.9)
    _hand_shape(cv, sk, sl, (46, 30, 30), small, wiggle * (1 - 0.8 * g), t, seed)


@prop_glow('hand_warm')
def hand_warm_glow(cv, t=0.0, ghost=0.0, small=True, wiggle=1.0, seed=0, sleeve=(130, 60, 50), **kw):
    g = clamp(ghost)
    if g <= 0.01:
        return
    col = (*GHOST_HAND, 0.42 * g)
    _hand_shape(cv, col, (*shade(GHOST_HAND, 0.5), 0.38 * g), (30, 36, 50, 0.5 * g), small, wiggle * 0.2, t, seed)


@prop('ladle', w=12, h=160, grip=(0, -110), carry='rigid', hand='grip')
def ladle(cv, t=0.0, gur=0.0, **kw):
    cv.line([(0, -150), (0, -14)], (170, 140, 90), 5)
    cv.pie(0, -10, 16, 10, 0, 180, fill=(90, 86, 84), stroke=True, lw=1.6)
    if gur > 0.01:
        cv.ellipse(0, -10, 14, 3, fill=(170, 96, 34))

# ====================================================================== sets


class GurHearth(_Outdoor):
    """খেজুরতলা at dawn: bamboo grove left (with a path), date palms with pots, a thatched lean-to right."""
    name = 'gur_hearth'
    width = 2000
    horizon = 470
    floor_y = 500
    walk = (540, 710)
    anchors = {'chula': (1180, 560), 'fire': (800, 640), 'stone': (930, 668), 'bamboo_path': (300, 548),
               'post': (1460, 548), 'lantern_hook': (1460, 404), 'centre': (1000, 620)}

    def __init__(self, mood_='predawn', seed=0, **opts):
        opts.setdefault('moon', None)
        opts.setdefault('clouds', False)
        super().__init__(mood_, seed, **opts)

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 100, far(m, (70, 96, 84), 0.62), self.seed + 3, huts=True)

    def _mid(self, cv, t):
        s = self.seed
        m = self.mood
        cv.rect(self.x0, self.horizon - 2, self.x1 - self.x0, self.floor_y - self.horizon + 40, fill=(150, 150, 104))
        # the bamboo grove at the left, a dark path opening in it
        dark = (40, 58, 44)
        cv.poly([(self.x0, Y0), (560, Y0), (640, 300), (620, 520), (self.x0, 520)], fill=dark)
        x, i = self.x0 + 30, 0
        px = self.anchors['bamboo_path'][0]
        while x < 640:
            if abs(x - px) > 70:
                trees.bamboo_clump(cv, x, 520, rnd(s, i + 5, 520, 700), s + i, col=shade((104, 128, 74), rnd(s, i + 9, 0.75, 0.95)),
                                   sway=0, n=7, spread=0.7, leaves=0.9)
            x += rnd(s, i + 15, 80, 120)
            i += 1
        cv.poly([(px - 46, 524), (px - 30, 380), (px + 30, 380), (px + 46, 524)], fill=shade(dark, 0.5))      # the path into the grove
        cv.poly([(px - 46, 524), (px + 46, 524), (px + 120, 600), (px - 60, 600)], fill=(150, 124, 92))
        # date palms with pots
        for k, (x, h, lean, pot) in enumerate(((760, 420, -0.04, True), (930, 470, 0.03, True), (1560, 440, -0.05, True),
                                              (1780, 480, 0.06, True), (1960, 400, 0.0, False), (700, 360, 0.08, False))):
            trees.date_palm(cv, x, 506, h, s + 20 + k, sway=0, lean=lean, pot=pot)
        # the thatched lean-to (চালা) on bamboo posts, right
        x0, x1, yb = 1320, 1720, 530
        for x in (x0 + 20, x0 + 200, x1 - 20):
            cv.rect(x - 6, yb - 190, 12, 190, fill=(170, 146, 96), stroke=True, lw=1.6)
        cv.poly([(x0 - 40, yb - 170), (x0 + 40, yb - 250), (x1 + 20, yb - 240), (x1 + 60, yb - 160)], fill=THATCH, stroke=True)
        for i in range(30):
            xx = x0 - 30 + i * 15
            cv.line([(xx, yb - 168 + i * 0.3), (xx + 4, yb - 150 + i * 0.3)], THATCH_DARK, 2)
        cv.rect(x0 + 60, yb - 60, 160, 60, fill=(150, 120, 70), stroke=True, lw=1.6)            # stacked dry leaves / fuel
        for i in range(12):
            cv.line([(x0 + 64 + i * 13, yb - 58), (x0 + 70 + i * 13, yb - 4)], (176, 146, 86), 2)
        for i, x in enumerate((x0 + 260, x0 + 300, x0 + 340)):                                     # sap pots in a row
            cv.ellipse(x, yb - 22, 22, 20, fill=(166, 92, 62), stroke=True, lw=1.8)
            cv.ellipse(x, yb - 40, 12, 4, fill=(60, 36, 28))
        # the post with a nail for the lantern
        hx, hy = self.anchors['lantern_hook']
        cv.rect(hx - 7, hy - 20, 14, self.anchors['post'][1] - hy + 20, fill=(176, 150, 100), stroke=True, lw=1.6)
        cv.line([(hx, hy), (hx + 8, hy - 2)], (60, 56, 52), 2.4)

    def _yard(self, cv, t):
        s = self.seed
        cv.rect(self.x0, self.floor_y + 10, self.x1 - self.x0, 40, fill=GRASS)
        ground(cv, self.x0, self.x1, self.floor_y + 30, (166, 128, 92), s, patches=20)
        for i in range(70):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 400), self.floor_y + 30 + rnd(s, i + 420, 0, 10), 26, s + i,
                             sway=0, col=(104, 136, 82))
        # grass along the bottom edge
        cv.rect(self.x0, 700, self.x1 - self.x0, Y1 - 700, fill=shade(GRASS, 0.95))
        for i in range(50):
            trees.grass_tuft(cv, self.x0 + (self.x1 - self.x0) * rnd(s, i + 500), 702 + rnd(s, i + 520, 0, 30), 34, s + i + 7,
                             sway=0, col=(100, 132, 78))
        if self.opts.get('frost', True):                                     # hoar frost on the grass
            for i in range(900):
                x = self.x0 + (self.x1 - self.x0) * rnd(s, i + 2000)
                y = self.floor_y + 14 + rnd(s, i + 3000) * 30 if i % 2 else 700 + rnd(s, i + 4000) * 110
                cv.line([(x, y), (x + 1.5, y - 4)], (238, 244, 252, 0.8), 1.4)
        cx, cy = self.anchors['fire']
        cv.ellipse(cx, cy + 2, 170, 34, fill=(118, 92, 70, 0.5))           # trodden earth round the fire

    def layers(self):
        return [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('mid', 'bg', self._mid, 0.9),
                Layer('yard', 'bg', self._yard, 1.0)]


class PoraBhite(_Outdoor):
    """A burnt homestead at the edge of the village: plinth, a long scorched back wall, charred posts."""
    name = 'pora_bhite'
    width = 1600
    horizon = 470
    floor_y = 520
    walk = (560, 710)
    anchors = {'oven': (800, 600), 'corner': (1130, 584), 'gate': (180, 640), 'centre': (800, 640)}
    WALL = (360, 1240, 560, 250)

    def __init__(self, mood_='predawn', seed=0, **opts):
        opts.setdefault('moon', None)
        opts.setdefault('clouds', False)
        super().__init__(mood_, seed, **opts)
        x0, x1, yb, yt = self.WALL
        self.walls = [Wall(x0, x1, yb, yt, ground_y=572)]

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 110, far(m, (64, 90, 76), 0.62), self.seed + 5)

    def _mid(self, cv, t):
        s = self.seed
        cv.rect(self.x0, self.horizon - 2, self.x1 - self.x0, 120, fill=(140, 140, 100))
        for i in range(12):                                                   # bamboo behind the ruin
            x = self.x0 + 40 + i * 160 + rnd(s, i, -40, 40)
            trees.bamboo_clump(cv, x, 520, rnd(s, i + 5, 420, 620), s + i, col=shade((100, 122, 72), rnd(s, i + 9, 0.7, 0.9)),
                               sway=0, n=6, spread=0.7, leaves=0.8)

    def _ruin(self, cv, t):
        s = self.seed
        x0, x1, yb, yt = self.WALL
        ground(cv, self.x0, self.x1, self.floor_y, (150, 124, 96), s, patches=16)
        cv.rect(x0 - 140, yb, x1 - x0 + 300, 28, fill=MUD_DARK, stroke=True, lw=1.6)          # the plinth edge
        # the back wall: a broken top edge, scorched from below
        top = []
        for k in range(23):
            x = x0 + (x1 - x0) * k / 22
            y = yt + (60 if 4 < k < 9 else 0) + rnd(s, k + 50, -14, 14) + (120 if k > 19 else 0)
            top.append((x, y))
        wall_col = (176, 140, 104)
        cv.poly([(x0, yb)] + top + [(x1, yb)], fill=wall_col, stroke=True)
        cv.poly([(x0, yb)] + [(x, y + 18) for x, y in top] + [(x1, yb)], fill=(60, 44, 34, 0.0))
        cv.poly(top + [(x, y + rnd(s, j + 130, 30, 70)) for j, (x, y) in enumerate(reversed(top))],
                fill=(34, 26, 22, 0.75), smooth=True)                          # soot blackening the broken top edge
        for i in range(5):                                                     # a few ragged scorch licks from the top
            bx = x0 + 90 + i * (x1 - x0 - 180) / 4 + rnd(s, i + 70, -40, 40)
            ty = top[min(22, int((bx - x0) / (x1 - x0) * 22))][1] + 30
            h = rnd(s, i + 90, 50, 120)
            cv.poly([(bx - 40, ty), (bx - 20, ty + h * 0.5), (bx - 6, ty + h), (bx + 10, ty + h * 0.6), (bx + 34, ty + h * 0.8), (bx + 46, ty)],
                    fill=(40, 30, 26, rnd(s, i + 110, 0.3, 0.5)), smooth=True)
        cv.rect(x0, yt - 10, x1 - x0, 24, fill=(30, 26, 24, 0.0))
        for i in range(6):                                                     # cracks
            cx = x0 + 80 + i * 150
            cv.line([(cx, yt + 40), (cx + 16, yt + 110), (cx + 4, yt + 170)], (90, 66, 48), 2)
        # stub of a side wall at the left
        cv.poly([(x0 - 120, yb + 20), (x0 - 120, yt + 120), (x0 - 70, yt + 90), (x0 - 20, yt + 160), (x0, yt + 140), (x0, yb)],
                fill=shade(wall_col, 0.85), stroke=True)
        # charred posts and a fallen beam
        for k, (x, h, lean) in enumerate(((x0 - 60, 330, -4), (x0 + 300, 360, 3), (x1 + 40, 300, 6))):
            cv.line([(x, yb + 18), (x + lean * 4, yb + 18 - h)], (20, 16, 14), 16)
            cv.line([(x - 3, yb + 10), (x - 3 + lean * 4, yb + 10 - h + 20)], (60, 50, 44), 3)
        cv.line([(x0 + 300 + 12, yb - 330), (x1 - 160, yb + 10)], (24, 20, 18), 14)
        # ash and rubble on the plinth
        for i in range(40):
            cv.ellipse(rnd(s, i + 200, x0 - 100, x1 + 100), rnd(s, i + 240, yb + 4, yb + 70), rnd(s, i + 280, 6, 26),
                       rnd(s, i + 320, 2, 6), fill=(110, 104, 98, 0.6) if i % 3 else (70, 54, 42, 0.7))
        # frost on the open ground
        for i in range(400):
            x = self.x0 + (self.x1 - self.x0) * rnd(s, i + 2000)
            y = yb + 30 + rnd(s, i + 3000) * (Y1 - yb)
            if not (x0 - 60 < x < x1 + 60 and y < yb + 90):
                cv.line([(x, y), (x + 1.5, y - 4)], (238, 244, 252, 0.75), 1.4)

    def layers(self):
        return [self._sky_layer(), Layer('far', 'sky', self._far, 0.3), Layer('mid', 'bg', self._mid, 0.85),
                Layer('ruin', 'bg', self._ruin, 1.0)]


class FireTop(SetBase):
    """Top-down insert plate round a small fire (ring of hands / a tea-stall oven)."""
    name = 'fire_top'
    width = 1280
    indoor = False
    floor_y = -200
    walk = (0, 720)
    anchors = {'fire': (640, 380), 'centre': (640, 360)}

    def __init__(self, mood_='predawn', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.ground = []

    def _plate(self, cv, t):
        s = self.seed
        fx, fy = self.anchors['fire']
        if self.opts.get('oven', False):
            cv.rect(-200, -100, 1700, 950, fill=(120, 110, 100))                       # city pavement
            for i in range(30):
                cv.line([(-200, -100 + i * 40), (1500, -100 + i * 40 + 6)], (100, 92, 84), 1.4)
            cv.ellipse(fx, fy, 150, 150, fill=CLAY, stroke=True, lw=3)                  # the oven's rim
            cv.ellipse(fx, fy, 104, 104, fill=(40, 22, 18), stroke=True, lw=2.4)
            for k in range(3):                                                         # the three lugs a pot sits on
                a = math.radians(90 + k * 120)
                cv.ellipse(fx + math.cos(a) * 120, fy + math.sin(a) * 120, 24, 18, fill=shade(CLAY, 0.85), stroke=True, lw=2)
            return
        cv.rect(-200, -100, 1700, 950, fill=(104, 126, 84))                            # grass
        for i in range(1400):                                                          # frost on the grass
            x, y = rnd(s, i, -200, 1500), rnd(s, i + 5000, -100, 850)
            d = math.hypot(x - fx, (y - fy) * 1.0)
            if d > 300:
                cv.line([(x, y), (x + rnd(s, i + 9000, -4, 4), y + rnd(s, i + 9500, -6, 6))], (236, 242, 250, 0.85), 2)
            elif d > 200:
                cv.line([(x, y), (x + 3, y - 4)], (110, 136, 88), 2)
        cv.ellipse(fx, fy, 290, 270, fill=(150, 116, 86))                              # bare trodden earth
        for i in range(60):
            cv.ellipse(rnd(s, i + 300, fx - 270, fx + 270), rnd(s, i + 400, fy - 250, fy + 250), rnd(s, i + 500, 4, 14),
                       fill=(*shade((150, 116, 86), rnd(s, i + 600, 0.8, 1.15)), 0.6))
        cv.ellipse(fx, fy, 112, 104, fill=(118, 112, 106))                             # ash ring
        cv.ellipse(fx, fy, 84, 78, fill=(70, 60, 54))

    def layers(self):
        return [Layer('plate', 'bg', self._plate, 1.0)]


SETS.update({GurHearth.name: GurHearth, PoraBhite.name: PoraBhite, FireTop.name: FireTop})
