"""props_ep05.py - props added for episode 5 «ঢেঁকিঘর» (registered on import, like props.py).

    dhenki        the husking pedal (ঢেঁকি) in side view: a long log beam on a forked pivot post, a pestle under
                  its head that drops into a clay mortar hole in the floor, the foot end at the right, a bamboo
                  hand-rail over it.  Origin = the ground under the pivot.  State: lift 0..1 (0 = head down in
                  the hole, 1 = head up / foot end pressed down), puff 0..1 (a flour cloud bursting at the hole),
                  flour 0..1 (white rice flour heaped in and around the hole), rail.  `dhenki_pt(name, lift, s)`
                  gives 'head', 'foot' (where a foot presses), 'hole', 'rail' in prop units.
                  `pound(prop, t0, t1, period, shot=None, gain_db)` keys a steady pounding (and its thumps).
    handprint     one rice-flour handprint on a wall, palm-on, fingers up.  kind: small (a girl of ten), broad
                  (a plump grandmother), slim (a young woman), chubby (a boy of eight), long (long thin fingers).
                  State: alpha, fresh 0..1 (bright new flour .. dull), s.  Origin = the wrist.
    palm_top      an insert hand seen flat (palm or back), the same outline as `handprint` of the same kind, so
                  a hand laid on its print fits it exactly.  State: kind, skin, sleeve, back (nails/knuckles),
                  ghost 0..1 (pale cold blue-white, faintly glowing), alpha, curl 0..1 (fingers bend toward the
                  palm: pleating), reach (sleeve length).  Origin = the wrist.
    puli          one দুধপুলি (half-moon rice-flour dumpling with a pleated edge), top view.  State: pleats (7),
                  done 0..1 (how many pleats are pinched), fine 0..1 (lace-thin pleats: Kartama's), open 0..1
                  (a flat round of dough not yet folded), split 0..1 (a crack: Mami's), s.
    puli_tray     a brass thala (seen from above at an angle) with n puli in rows, well apart, countable; odd =
                  index of the finer one (drawn last).  State: n, odd, cols, glow_odd 0..1.
    chaluni       a round bamboo-rimmed sieve, side view; dust 0..1 = flour falling through it.  Held upright.
    kulo          a winnowing fan (কুলো) leaning or lying.  hanri  a clay pot of soaked rice (water, grains).
    dough         a ball of rice dough (লেচি) or a heap of flour (heap=True).
    sari_heap     an empty white sari / veil slumped on the floor; rise 0..1 (1 = still roughly a seated shape), vis 0..1.
    mixer         a present-day mixer-grinder with its jar.   paper_boat   a folded paper boat (crumpled=1: a failed one).
"""
from __future__ import annotations

import math

from .gfx import clamp, hash01, lerp, mix, shade
from .props import BRASS, CLAY, STEEL, WOOD, WOOD_D, WOOD_L
from .stage import prop, prop_glow
from . import sound_ep05  # noqa: F401  (registers dhenki_thump / dhenki_creak)

FLOUR = (246, 242, 232)
DOUGH = (240, 232, 214)
OL = (52, 36, 30)
BAMBOO = (196, 164, 100)

# ====================================================================== the dhenki

L_HEAD, L_FOOT, PIV_H, PESTLE = 380.0, 190.0, 62.0, 58.0


def _theta(lift):
    """Beam angle (radians, screen: + = head end down)."""
    down = math.asin((PIV_H - PESTLE + 6) / L_HEAD)          # pestle tip just inside the hole
    up = math.radians(-13.0)
    return lerp(down, up, clamp(lift))


def dhenki_pt(name, lift=0.0, s=1.0):
    th = _theta(lift)
    c, sn = math.cos(th), math.sin(th)
    if name == 'head':
        return (-L_HEAD * c * s, (-PIV_H + L_HEAD * sn) * s)
    if name == 'foot':
        return ((L_FOOT - 30) * c * s, (-PIV_H - (L_FOOT - 30) * sn - 12) * s)
    if name == 'hole':
        return (-L_HEAD * s, 0.0)
    if name == 'rail':
        return (L_FOOT * 0.75 * s, -230.0 * s)
    if name == 'pivot':
        return (0.0, -PIV_H * s)
    raise KeyError(name)


@prop('dhenki', w=640, h=240)
def dhenki(cv, t=0.0, lift=0.0, puff=0.0, flour=0.6, rail=True, wear=0.5, **kw):
    th = _theta(lift)
    c, sn = math.cos(th), math.sin(th)
    hx = -L_HEAD
    # the mortar hole (গড়): a clay ring sunk in the floor, flour in it
    cv.ellipse(hx, 2, 46, 13, fill=shade(CLAY, 0.62), stroke=OL, lw=2)
    cv.ellipse(hx, 1, 32, 8, fill=(40, 26, 20))
    if flour > 0:
        cv.ellipse(hx, 1, 28 * flour, 6 * flour, fill=FLOUR)
        for i in range(9):                                                  # spilt flour round the hole
            a = hash01(i, 3) * math.tau
            cv.ellipse(hx + math.cos(a) * (56 + 30 * hash01(i, 4)), 6 + math.sin(a) * 8, 14 * flour, 3.2, fill=(*FLOUR, 0.7))
    # rail: two bamboo posts and a cross pole over the foot end
    if rail:
        for px in (L_FOOT * 0.35, L_FOOT * 1.15):
            cv.rect(px - 5, -236, 10, 236, fill=BAMBOO, stroke=OL, lw=1.6)
        cv.line([(L_FOOT * 0.25, -228), (L_FOOT * 1.25, -228)], OL, 11)
        cv.line([(L_FOOT * 0.25, -228), (L_FOOT * 1.25, -228)], BAMBOO, 7.5)
    # pivot post (two short forked uprights and an axle peg) - back one
    cv.rect(-16, -PIV_H - 14, 13, PIV_H + 14, fill=shade(WOOD_D, 0.8), stroke=OL, lw=1.6)
    # the beam: a tapered log turning about the pivot
    with cv.at(0, -PIV_H, -math.degrees(th)):      # canvas rotation is clockwise-positive
        top = [(-L_HEAD - 8, -15), (-L_HEAD * 0.4, -17), (L_FOOT * 0.6, -12), (L_FOOT, -9)]
        bot = [(L_FOOT, 9), (L_FOOT * 0.6, 12), (-L_HEAD * 0.4, 17), (-L_HEAD - 8, 16)]
        cv.poly(top + bot, fill=WOOD, stroke=OL, lw=2.4)
        for k in range(5):                                                  # grain
            y = -9 + k * 4.5
            cv.line([(-L_HEAD + 20 + 30 * hash01(k, 7), y), (L_FOOT * 0.5 - 40 * hash01(k, 8), y + 1)], (*shade(WOOD, 0.8), 0.6), 1.2)
        cv.line([(-L_HEAD * 0.9, -13), (L_FOOT * 0.8, -8)], (*shade(WOOD, 1.25), 0.5), 2.2)
        # foot pad, polished by feet
        cv.rect(L_FOOT - 64, -11, 58, 6, fill=shade(WOOD_L, 1.1 + 0.2 * wear), r=3)
        # the pestle head under the far end: a wooden block with an iron ring
        cv.rect(-L_HEAD - 14, 8, 30, PESTLE - 14, fill=WOOD_D, stroke=OL, lw=2, r=3)
        cv.rect(-L_HEAD - 16, PESTLE - 12, 34, 8, fill=(70, 70, 76), stroke=OL, lw=1.6, r=2)
        cv.ellipse(0, 0, 7, 7, fill=(70, 70, 76), stroke=OL, lw=1.4)       # axle
    # front pivot upright
    cv.rect(3, -PIV_H - 14, 13, PIV_H + 14, fill=WOOD_D, stroke=OL, lw=1.6)
    cv.ellipse(0, 2, 30, 6, fill=(0, 0, 0, 0.18))
    # the flour puff when the head lands
    if puff > 0.01:
        k = clamp(puff)
        for i in range(7):
            a = math.radians(200 + 140 * hash01(i, 11))
            r = (14 + 34 * hash01(i, 12)) * (1.2 - 0.4 * k)
            d = (18 + 40 * hash01(i, 13)) * (1.3 - k)
            cv.ellipse(hx + math.cos(a) * d, -6 + math.sin(a) * d * 0.7, r, r * 0.8, fill=(*FLOUR, 0.55 * k))


def pound(p, t0, t1, period=0.95, shot=None, gain_db=-4.0, puff=True, start_up=False):
    """Key a steady pounding on a dhenki Prop from t0 to t1: the head rises (0.45 of a period), hangs, then drops
    hard; the flour puffs as it lands.  With shot=: a 'dhenki_thump' sfx (sound_ep05) on every landing.  Returns the landing times."""
    lands = []
    t = t0
    if start_up:
        p.set('lift', 1.0, at=t0, dur=0.01)
    while t + period <= t1 + 1e-6:
        if not start_up or t > t0:
            p.set('lift', 1.0, at=t, dur=period * 0.5)
        tl = t + period * 0.66
        p.set('lift', 0.0, at=tl, dur=period * 0.12)
        land = tl + period * 0.12
        lands.append(land)
        if puff:
            p.set('puff', 1.0, at=land, dur=0.04).set('puff', 0.0, at=land + 0.05, dur=period * 0.3)
        if shot is not None:
            shot.sfx('dhenki_thump', at=land, gain_db=gain_db + (-1.5 if len(lands) % 2 else 0.0), seed=len(lands) % 5)
        t += period
    return lands


# ====================================================================== hands and handprints

# (palm w, palm h, finger lengths index..little, finger width, thumb length, thumb width)
HANDS = {
    'small': (27, 27, (19, 22, 21, 16), 6.6, 15, 7.4),
    'broad': (44, 44, (31, 35, 33, 27), 10.6, 25, 11.5),
    'slim': (33, 41, (32, 36, 34, 27), 7.4, 24, 8.2),
    'chubby': (34, 31, (19, 22, 21, 16), 9.4, 16, 9.8),
    'long': (33, 48, (52, 58, 55, 44), 6.4, 35, 7.2),
}
_ANG = (-13.0, -3.5, 6.0, 16.0)                 # finger directions (deg from straight up), index .. little


def hand_geom(kind='small', curl=0.0):
    """Outline of a flat right hand, palm toward us, wrist at (0, 0), fingers up.  Returns (palm pts,
    [(p0, p1, r0, r1)] fingers incl. the thumb)."""
    pw, ph, fl, fw, tl, tw = HANDS.get(kind, HANDS['small'])
    palm = [(-pw * 0.38, 0), (-pw * 0.5, -ph * 0.45), (-pw * 0.5, -ph * 0.9), (-pw * 0.25, -ph), (pw * 0.25, -ph),
            (pw * 0.5, -ph * 0.92), (pw * 0.5, -ph * 0.4), (pw * 0.36, 0)]
    fingers = []
    for i, (L, a) in enumerate(zip(fl, _ANG)):
        bx = -pw * 0.5 + fw * 0.55 + i * (pw - fw * 1.1) / 3
        by = -ph * (0.92 if i in (1, 2) else 0.86)
        L = L * (1 - 0.55 * curl)
        r = math.radians(a)
        fingers.append(((bx, by), (bx + math.sin(r) * L, by - math.cos(r) * L), fw * 0.5, fw * 0.44))
    r = math.radians(-58 + 18 * curl)                                         # the thumb, out to screen left
    tb = (-pw * 0.42, -ph * 0.38)
    fingers.append((tb, (tb[0] + math.sin(r) * tl, tb[1] - math.cos(r) * tl), tw * 0.55, tw * 0.45))
    return palm, fingers


def _hand_shape(cv, kind, fill, stroke=None, lw=None, curl=0.0):
    palm, fingers = hand_geom(kind, curl)
    for p0, p1, r0, r1 in fingers:
        cv.capsule(p0, p1, r0, r1, fill=fill, stroke=stroke, lw=lw)
    cv.poly(palm, fill=fill, stroke=stroke, lw=lw, smooth=True)
    if stroke:                                                                 # repaint the palm over finger roots
        cv.poly(palm, fill=fill, smooth=True)
        for p0, p1, r0, r1 in fingers[:4]:
            cv.capsule(p0, ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2), r0 * 0.8, r0 * 0.8, fill=fill)


@prop('handprint', w=60, h=110)
def handprint(cv, t=0.0, kind='small', alpha=1.0, fresh=1.0, seed=0, **kw):
    a = clamp(alpha)
    if a <= 0.005:
        return
    col = mix((214, 206, 190), FLOUR, clamp(fresh))
    with cv.group(a * 0.92):
        _hand_shape(cv, kind, col)
        palm, fingers = hand_geom(kind)
        pw, ph = HANDS.get(kind, HANDS['small'])[:2]
        for i in range(12):                                                    # thin patches where the wall shows
            x = (hash01(i, seed + 1) - 0.5) * pw * 0.7
            y = -hash01(i, seed + 2) * ph * 0.85
            cv.ellipse(x, y, 0.8 + 1.6 * hash01(i, seed + 3), 0.7 + 1.2 * hash01(i, seed + 4), fill=(190, 170, 150, 0.35))
        for p0, p1, r0, r1 in fingers:                                         # heavier flour at fingertips
            cv.ellipse(p1[0], p1[1], r1 * 0.9, r1 * 1.1, fill=(255, 255, 255, 0.5))


@prop('palm_top', w=60, h=200)
def palm_top(cv, t=0.0, kind='small', skin=(214, 160, 118), sleeve=(150, 52, 64), back=False, ghost=0.0, alpha=1.0,
             curl=0.0, reach=160.0, floury=0.0, bangles=False, **kw):
    g = clamp(ghost)
    sk = mix(skin, (214, 222, 230), g)
    pw, ph = HANDS.get(kind, HANDS['small'])[:2]
    ol = mix(OL, (90, 104, 124), g)
    with cv.group(clamp(alpha)):
        if sleeve is not None and reach > 0:
            sl = mix(sleeve, (226, 230, 236), g)
            cv.poly([(-pw * 0.44, 6), (pw * 0.42, 6), (pw * 0.52, reach), (-pw * 0.56, reach)], fill=sl, stroke=ol, lw=2)
        cv.poly([(-pw * 0.36, -2), (pw * 0.34, -2), (pw * 0.4, 12), (-pw * 0.42, 12)], fill=sk, stroke=ol, lw=1.8)   # wrist
        if bangles:
            for k in range(2):
                cv.rect(-pw * 0.44, 2 + k * 5, pw * 0.86, 4, fill=(196, 40, 40) if k == 0 else (236, 230, 216), stroke=ol, lw=1, r=2)
        _hand_shape(cv, kind, sk, stroke=ol, lw=1.9, curl=curl)
        palm, fingers = hand_geom(kind, curl)
        if back:
            for p0, p1, r0, r1 in fingers[:4]:                                 # nails and knuckles
                cv.ellipse(p1[0], p1[1] + r1 * 0.5, r1 * 0.62, r1 * 0.85, fill=shade(sk, 1.12), stroke=(*ol, 0.5), lw=0.8)
                cv.arc(p0[0], p0[1] + 2, r0 * 0.7, 2.2, 200, 340, (*ol, 0.5), 0.9)
        else:
            cv.arc(0, -ph * 0.55, pw * 0.3, ph * 0.14, 200, 330, (*shade(sk, 0.7), 0.7), 1.1)      # palm creases
            cv.arc(-pw * 0.08, -ph * 0.38, pw * 0.26, ph * 0.18, 180, 290, (*shade(sk, 0.7), 0.7), 1.1)
        if floury > 0:
            for i in range(14):
                cv.ellipse((hash01(i, 21) - 0.5) * pw * 0.8, -hash01(i, 22) * ph, 2 + 3 * hash01(i, 23), 1.6 + 2 * hash01(i, 24),
                           fill=(*FLOUR, 0.75 * clamp(floury)))


@prop_glow('palm_top')
def palm_top_glow(cv, t=0.0, kind='small', ghost=0.0, alpha=1.0, **kw):
    g = clamp(ghost) * clamp(alpha)
    if g > 0.01:
        pw, ph = HANDS.get(kind, HANDS['small'])[:2]
        cv.glow(0, -ph * 0.9, ph * 1.1, (170, 196, 230), 0.1 * g)


# ====================================================================== puli

@prop('puli', w=40, h=24)
def puli(cv, t=0.0, pleats=7, done=1.0, fine=0.0, open=0.0, split=0.0, s=1.0, col=DOUGH, **kw):
    """Top view at a slight angle.  Origin = the middle of the flat edge."""
    with cv.at(0, 0, 0, s):
        o = clamp(open)
        if o > 0.5:                                                          # a flat round of dough
            cv.ellipse(0, -9, 18, 11, fill=col, stroke=OL, lw=1.4)
            cv.ellipse(-3, -12, 6, 3, fill=(255, 250, 240, 0.6))
            return
        pts = [(-18, 0)] + [(-18 * math.cos(a), -17 * math.sin(a)) for a in [math.pi * k / 12 for k in range(1, 12)]] + [(18, 0)]
        cv.poly(pts, fill=col, stroke=OL, lw=1.5, smooth=False)
        cv.ellipse(0, -5, 12, 4, fill=(255, 252, 244, 0.5))
        n = max(1, int(pleats))
        m = clamp(done) * n
        for k in range(n):                                                    # pleats along the curved edge
            if k + 1 > m + 0.001:
                break
            a = math.pi * (k + 0.75) / (n + 0.5)
            x, y = -18 * math.cos(a), -17 * math.sin(a)
            dx, dy = math.cos(a), math.sin(a)
            w = 1.6 - 0.9 * clamp(fine)
            cv.line([(x * 0.98, y * 0.98), (x * 0.78 - dy * 2.5, y * 0.78 + dx * 2.5)], shade(col, 0.68), w * 1.4)
            cv.ellipse(x, y, 2.6 - 1.1 * fine, 2.0 - 0.7 * fine, fill=shade(col, 1.04), stroke=shade(col, 0.7), lw=0.6)
        if fine > 0.3:                                                        # a lace line inside the edge
            pts2 = [(-15 * math.cos(a), -14 * math.sin(a)) for a in [math.pi * k / 16 for k in range(1, 16)]]
            cv.line(pts2, (*shade(col, 0.75), 0.8 * fine), 0.7, dash=[1.6, 1.4])
        if split > 0.01:
            cv.line([(-4, -15), (-1, -10), (-5, -6), (-2, -2)], (90, 70, 56, clamp(split)), 1.6)


@prop('puli_tray', w=200, h=70)
def puli_tray(cv, t=0.0, n=40, odd=None, cols=10, glow_odd=0.0, s=1.0, brass=True, **kw):
    """A big kansa thala seen from above at an angle, puli in rows (front rows bigger)."""
    with cv.at(0, 0, 0, s):
        rim = BRASS if brass else STEEL
        cv.ellipse(0, -34, 104, 36, fill=shade(rim, 0.9), stroke=OL, lw=2.2)
        cv.ellipse(0, -35, 94, 30, fill=shade(rim, 1.12))
        n = int(n)
        rows = max(1, math.ceil(n / cols))
        k = 0
        for r in range(rows):
            y = -56 + r * (44 / max(rows - 1, 1))
            m = min(cols, n - r * cols)
            sc = 0.36 + 0.08 * r / max(rows - 1, 1)
            span = 150 * math.sqrt(max(0.0, 1 - ((y + 35) / 33) ** 2)) + 30
            for c in range(m):
                x = (c - (m - 1) / 2) * (span / max(cols - 1, 1))
                idx = k
                k += 1
                if odd is not None and idx == odd:
                    continue
                with cv.at(x, y):
                    puli(cv, t, s=sc, pleats=7, done=1.0)
        if odd is not None and odd < n:
            r, c = divmod(odd, cols)
            y = -56 + r * (44 / max(rows - 1, 1))
            m = min(cols, n - r * cols)
            span = 150 * math.sqrt(max(0.0, 1 - ((y + 35) / 33) ** 2)) + 30
            x = (c - (m - 1) / 2) * (span / max(cols - 1, 1))
            sc = 0.36 + 0.08 * r / max(rows - 1, 1)
            with cv.at(x, y):
                puli(cv, t, s=sc * 1.05, pleats=7, done=1.0, fine=1.0, col=(250, 248, 242))


@prop_glow('puli_tray')
def puli_tray_glow(cv, t=0.0, n=40, odd=None, cols=10, glow_odd=0.0, s=1.0, **kw):
    if odd is None or glow_odd <= 0.01:
        return
    r, c = divmod(odd, cols)
    rows = max(1, math.ceil(n / cols))
    y = -56 + r * (44 / max(rows - 1, 1))
    m = min(cols, n - r * cols)
    span = 150 * math.sqrt(max(0.0, 1 - ((y + 35) / 33) ** 2)) + 30
    x = (c - (m - 1) / 2) * (span / max(cols - 1, 1))
    cv.glow(x * s, (y - 5) * s, 14 * s, (200, 220, 255), 0.28 * glow_odd)


# ====================================================================== kitchen things

@prop('chaluni', w=90, h=30, grip=(-44, -14), carry='upright', hand='grip', arm='chest')
def chaluni(cv, t=0.0, dust=0.0, **kw):
    cv.ellipse(0, -14, 46, 12, fill=shade(BAMBOO, 0.8), stroke=OL, lw=2)
    cv.ellipse(0, -16, 40, 9, fill=(120, 110, 96))
    for k in range(-4, 5):
        cv.line([(k * 9, -24), (k * 9, -8)], (90, 80, 70, 0.6), 0.8)
    cv.ellipse(-8, -17, 18, 4, fill=(*FLOUR, 0.9))
    if dust > 0.01:
        for i in range(16):
            x = (hash01(i, 31) - 0.5) * 70
            ph = (t * 1.3 + hash01(i, 32)) % 1.0
            cv.ellipse(x, -4 + ph * 70, 1.6, 2.6, fill=(*FLOUR, clamp(dust) * (1 - ph) * 0.9))


@prop('kulo', w=110, h=90)
def kulo(cv, t=0.0, lying=False, flour=0.0, **kw):
    if lying:
        cv.poly([(-56, 0), (-44, -26), (44, -26), (56, 0)], fill=BAMBOO, stroke=OL, lw=2)
        cv.line([(-50, -4), (50, -4)], shade(BAMBOO, 0.7), 3)
        if flour > 0:
            cv.ellipse(0, -14, 34 * flour, 7 * flour, fill=FLOUR)
        return
    cv.blob([(-46, 0), (-54, -50), (-40, -86), (40, -86), (54, -50), (46, 0)], fill=BAMBOO, stroke=OL, lw=2)
    for k in range(1, 7):
        cv.line([(-44 + k * 2, -k * 12), (44 - k * 2, -k * 12)], (*shade(BAMBOO, 0.78), 0.7), 1.1)
    cv.line([(-46, 0), (46, 0)], shade(BAMBOO, 0.6), 5)


@prop('hanri', w=70, h=70)
def hanri(cv, t=0.0, rice=True, s=1.0, **kw):
    with cv.at(0, 0, 0, s):
        cv.ellipse(0, -30, 34, 30, fill=CLAY, stroke=OL, lw=2)
        cv.ellipse(0, -58, 22, 6, fill=shade(CLAY, 0.7), stroke=OL, lw=1.6)
        cv.ellipse(0, -58, 18, 4.4, fill=(70, 86, 92) if rice else (40, 30, 26))
        if rice:
            for i in range(8):
                cv.ellipse(-12 + 24 * hash01(i, 41), -58 + 3 * (hash01(i, 42) - 0.5), 2, 1.1, fill=(236, 232, 220))
        cv.arc(0, -36, 30, 10, 20, 160, (*shade(CLAY, 1.2), 0.6), 2)


@prop('dough', w=40, h=20, grip=(0, -10), carry='upright', hand='grip', arm='chest')
def dough(cv, t=0.0, heap=False, s=1.0, **kw):
    with cv.at(0, 0, 0, s):
        if heap:
            cv.blob([(-34, 0), (-20, -14), (0, -20), (20, -13), (34, 0)], fill=FLOUR, stroke=(200, 190, 170), lw=1.2)
            return
        cv.ellipse(0, -9, 12, 9, fill=DOUGH, stroke=OL, lw=1.4)
        cv.ellipse(-3, -12, 4, 2.4, fill=(255, 250, 240, 0.7))


@prop('sari_heap', w=120, h=70)
def sari_heap(cv, t=0.0, rise=0.0, col=(236, 234, 228), border=(176, 150, 96), vis=1.0, **kw):
    r = clamp(rise)
    h = lerp(22, 110, r)
    with cv.group(clamp(vis)):
        cv.blob([(-62, 0), (-50, -h * 0.4), (-24, -h * 0.85), (0, -h), (22, -h * 0.8), (48, -h * 0.35), (64, 0)],
                fill=col, stroke=(120, 110, 100), lw=1.6)
        cv.line([(-56, -4), (-30, -h * 0.35), (0, -h * 0.55), (40, -h * 0.25), (60, -3)], border, 4, smooth=True)
        for k in range(3):
            cv.line([(-30 + k * 22, -h * 0.7), (-20 + k * 24, -6)], (*shade(col, 0.82), 0.7), 1.4, smooth=True)


@prop('mixer', w=70, h=110)
def mixer(cv, t=0.0, on=0.0, **kw):
    cv.rect(-34, -46, 68, 46, fill=(232, 232, 236), stroke=OL, lw=2, r=8)
    cv.ellipse(0, -22, 9, 9, fill=(60, 64, 70), stroke=OL, lw=1.2)
    cv.rect(-24, -104, 48, 58, fill=(210, 226, 232, 0.85), stroke=OL, lw=2, r=5)
    cv.rect(-26, -110, 52, 8, fill=(60, 64, 70), stroke=OL, lw=1.4, r=2)
    cv.ellipse(0, -60, 18, 4, fill=(*FLOUR, 0.95))
    cv.rect(-30, -96, 8, 30, fill=(60, 64, 70), r=3)


@prop('paper_boat', w=40, h=20)
def paper_boat(cv, t=0.0, crumpled=0.0, **kw):
    c = clamp(crumpled)
    if c > 0.5:
        cv.blob([(-14, 0), (-16, -10), (-4, -16), (10, -14), (16, -4), (12, 0)], fill=(236, 232, 222), stroke=OL, lw=1.3)
        cv.line([(-8, -8), (4, -12), (8, -4)], (150, 140, 130), 1)
        return
    cv.poly([(-20, -8), (20, -8), (13, 0), (-13, 0)], fill=(236, 232, 222), stroke=OL, lw=1.3)
    cv.poly([(-8, -8), (0, -24), (8, -8)], fill=(246, 244, 236), stroke=OL, lw=1.3)
