"""props_ep03.py - props added for episode 3 «অনুরোধের আসর» (registered on import, like props.py).

    transistor      the family's 1990s transistor radio in its stitched leather case with a carrying strap.
                    State: on 0..1 (the dial lamp - also a soft amber point light, so a face beside it is lit),
                    tune 0..1.25 (needle; > 1 = past the last station), case, back=True (seen from behind:
                    the battery door), batt_open 0..1 (door swung down), batteries 0..2 (cells in the box),
                    hollow 0..1 (the empty battery box glowing from inside).  Carried by the strap (hang).
    batteries       two 1990s D cells lying on a sill (n = 0..2), side view
    postcard        one Indian inland postcard, front-on (for inserts and a hand): ink 0..1 (the writing
                    fades to blank), stamp, yellow 0..1 (old paper), seed (handwriting), lines (address rules),
                    w/h, rot.  Origin = centre of the card.  Held 'upright' in a pinch.
    postcard_bundle a stack of postcards tied with jute string, lying on a floor / in a trunk (oblique view):
                    n (thickness), tied 0..1 (string undone), yellow, ink 0..1 (top card's writing), fan 0..1
                    (the top cards fanned out)
    torch           a 1990s tin torch (flashlight), lying (lit=0) or held; light state 'lit'
    tamarind        a big old tamarind tree (তেঁতুলগাছ): dark twisted trunk, a low branch reaching right, a fine
                    feathery crown; `TAMARIND_HOOK` = where something hangs from the low branch
    phone_flat      a smartphone lying face-up on a table with its charger cable: screen 0..1 (a black screen
                    that still glows faintly at the edges), led 0..1 (charging dot)
    rubber_stamp    a post-office date stamp with a wooden knob; stamp_pad (tin ink pad)
    letter_box      a red pillar-style wall letter box (ডাকবাক্স) for the post office wall
"""
from __future__ import annotations

import math

from .gfx import clamp, hash01, lerp, mix, shade
from .props import BRASS, DARK, IRON, STEEL, WOOD, WOOD_D, CREAM
from .stage import prop, prop_glow
from . import trees

LEATHER = (112, 66, 40)
DIAL = (236, 220, 180)
CARD = (232, 214, 160)            # inland postcard buff
INK = (40, 52, 110)
DIAL_LIGHT = (1.0, 0.70, 0.36)

# ------------------------------------------------------------------ the transistor radio


@prop('transistor', w=150, h=118, grip=(0, -128), carry='hang', arm='hang',
      light={'dx': 22, 'dy': -58, 'color': DIAL_LIGHT, 'radius': 300, 'flicker': 0.25, 'state': 'on'})
def transistor(cv, t=0.0, on=0.0, tune=0.55, case=True, back=False, batt_open=0.0, batteries=2, hollow=0.0,
               col=(150, 40, 36), **kw):
    """Origin = base centre.  Body 150 x 96; the strap rises to y = -128."""
    w, h = 150, 96
    lc = LEATHER
    # strap
    if case:
        cv.line([(-62, -h + 8), (-40, -128), (40, -128), (62, -h + 8)], shade(lc, 0.7), 6, smooth=True)
        cv.line([(-62, -h + 8), (-40, -128), (40, -128), (62, -h + 8)], lc, 3.6, smooth=True)
        for sx in (-62, 62):
            cv.rect(sx - 5, -h + 2, 10, 12, fill=BRASS, stroke=True, lw=1.1, r=2)
    if not back:
        # antenna folded along the top
        cv.line([(-50, -h - 4), (58, -h - 4)], STEEL, 2.4)
        cv.ellipse(60, -h - 4, 3, fill=STEEL, stroke=True, lw=0.9)
        cv.rect(-w / 2, -h, w, h, fill=col, stroke=True, r=10)
        if case:                                    # the leather jacket: front window cut out
            cv.rect(-w / 2 - 3, -h - 2, w + 6, h + 4, fill=lc, stroke=True, r=12)
            for k in range(26):                      # stitches round the edge
                u = k / 26.0
                x = -w / 2 + 6 + u * (w - 12)
                cv.line([(x, -h + 5), (x + 3, -h + 5)], shade(lc, 1.5), 1.1, cap='butt')
                cv.line([(x, -6), (x + 3, -6)], shade(lc, 1.5), 1.1, cap='butt')
            cv.rect(-w / 2 + 9, -h + 12, w - 18, h - 22, fill=col, stroke=shade(lc, 0.6), lw=1.6, r=7)
        # speaker grille (left) and dial (right)
        cv.rect(-62, -h + 18, 70, 62, fill=(60, 40, 32), r=6)
        for i in range(8):
            cv.line([(-57 + i * 8.6, -h + 22), (-57 + i * 8.6, -h + 76)], (150, 116, 80), 1.8, cap='butt')
        cv.rect(14, -h + 18, 50, 26, fill=DIAL, stroke=True, lw=1.3, r=3)
        for i in range(9):
            cv.line([(18 + i * 5.2, -h + 21), (18 + i * 5.2, -h + 26 + (i % 2) * 3)], (120, 100, 80), 0.9, cap='butt')
        nx = 17 + 44 * clamp(tune, 0, 1.25) / 1.0
        nx = min(nx, 70)
        cv.line([(nx, -h + 20), (nx, -h + 42)], (196, 40, 34), 1.8, cap='butt')
        for x, r in ((26, 9), (52, 9)):
            cv.ellipse(x, -h + 64, r, fill=(48, 36, 30), stroke=True, lw=1.3)
            for a in range(0, 360, 30):
                ra = math.radians(a)
                cv.line([(x + math.cos(ra) * (r - 2), -h + 64 + math.sin(ra) * (r - 2)),
                         (x + math.cos(ra) * r, -h + 64 + math.sin(ra) * r)], (110, 96, 84), 0.8)
            cv.line([(x, -h + 64), (x + 4, -h + 58)], DIAL, 1.6)
        cv.rect(-w / 2, -h, w, h, stroke=True, r=10)
    else:
        cv.rect(-w / 2, -h, w, h, fill=shade(col, 0.8), stroke=True, r=10)
        if case:
            cv.rect(-w / 2 - 3, -h - 2, w + 6, h + 4, fill=lc, stroke=True, r=12)
            cv.rect(-w / 2 + 9, -h + 10, w - 18, h - 18, fill=shade(col, 0.8), stroke=shade(lc, 0.6), lw=1.6, r=7)
        # battery box: a dark hollow with two cell cradles
        bx0, by0, bw, bh = -52, -h + 20, 104, 52
        cv.rect(bx0, by0, bw, bh, fill=(34, 28, 26), stroke=True, lw=1.5, r=4)
        for k in range(2):
            cy = by0 + 13 + k * 26
            cv.line([(bx0 + 6, cy), (bx0 + bw - 6, cy)], (70, 60, 54), 1.2)
            cv.line([(bx0 + 4, cy - 6), (bx0 + 4, cy + 6)], STEEL, 2.0)            # spring contacts
            cv.line([(bx0 + bw - 4, cy - 5), (bx0 + bw - 4, cy + 5)], STEEL, 2.0)
            if k < int(batteries):
                cv.rect(bx0 + 8, cy - 10, bw - 16, 20, fill=(40, 120, 70), stroke=True, lw=1.2, r=6)
                cv.rect(bx0 + bw - 16, cy - 10, 8, 20, fill=STEEL, stroke=True, lw=1.0, r=3)
        o = clamp(batt_open)
        if o < 0.98:                                 # the door: hinged at the bottom, swings down toward us
            dh = bh * (1 - o)
            cv.rect(bx0 - 2, by0 + bh - dh, bw + 4, dh, fill=shade(col, 0.7), stroke=True, lw=1.4, r=3)
            if dh > 14:
                cv.line([(bx0 + bw / 2 - 10, by0 + bh - dh + 6), (bx0 + bw / 2 + 10, by0 + bh - dh + 6)], shade(col, 0.45), 2.2)
        else:
            cv.rect(bx0 - 2, by0 + bh, bw + 4, 10, fill=shade(col, 0.6), stroke=True, lw=1.2, r=2)
        cv.rect(-w / 2, -h, w, h, stroke=True, r=10)


@prop_glow('transistor')
def transistor_glow(cv, t=0.0, on=0.0, back=False, hollow=0.0, batt_open=0.0, **kw):
    v = clamp(on)
    h = 96
    if not back and v > 0.02:
        cv.rect(14, -h + 18, 50, 26, fill=(220 * v, 160 * v, 80 * v), r=3)
        cv.glow(39, -h + 31, 40, (255, 188, 100), 0.55 * v)
        cv.glow(39, -h + 31, 120, (255, 170, 90), 0.16 * v)
    if back:
        g = clamp(hollow) * clamp(batt_open * 1.4)
        if g > 0.02:
            cv.rect(-50, -h + 22, 100, 48, fill=(150 * g, 120 * g, 70 * g), r=4)
            cv.glow(0, -h + 46, 70, (255, 196, 120), 0.6 * g)
            cv.glow(0, -h + 46, 170, (255, 170, 90), 0.2 * g)


# ------------------------------------------------------------------ batteries

@prop('batteries', w=80, h=26, grip=(0, -10), carry='upright', hand='pinch', arm='chest')
def batteries(cv, t=0.0, n=2, **kw):
    """Two D cells lying side by side on a sill (side view, base centre)."""
    for k in range(int(n)):
        x = -40 + k * 44 if int(n) > 1 else -20
        cv.rect(x, -24, 38, 22, fill=(36, 116, 66), stroke=True, lw=1.4, r=5)
        cv.rect(x + 28, -24, 10, 22, fill=STEEL, stroke=True, lw=1.1, r=3)
        cv.rect(x + 37, -16, 4, 6, fill=STEEL, stroke=True, lw=0.8)
        cv.rect(x + 4, -19, 16, 6, fill=(230, 196, 60), r=2)                 # the cat-and-label stripe


# ------------------------------------------------------------------ postcards

def _scribble(cv, x0, y0, w, rows, seed, col, a=1.0, size=1.0):
    """Handwriting-like strokes (no real letters): rows of wavy words with Bengali-style headlines."""
    if a <= 0.01:
        return
    c = (*col, a)
    for r in range(rows):
        y = y0 + r * 13 * size
        x = x0
        k = 0
        while x < x0 + w - 8:
            ww = (10 + 22 * hash01(seed, r * 31 + k)) * size
            ww = min(ww, x0 + w - x)
            cv.line([(x, y - 5 * size), (x + ww, y - 5 * size)], c, 1.2 * size, cap='butt')    # matra
            pts = []
            for i in range(7):
                u = i / 6
                pts.append((x + u * ww, y + (2.5 if i % 2 else -2.5) * size * (0.6 + hash01(seed, r * 7 + k * 3 + i))))
            cv.line(pts, c, 1.1 * size, smooth=True)
            x += ww + 5 * size
            k += 1


def _card(cv, w, h, ink, stamp, yellow, seed, lines, rot):
    paper = mix(CARD, (206, 170, 96), clamp(yellow))
    with cv.at(0, 0, rot):
        cv.rect(-w / 2 + 2, -h / 2 + 3, w, h, fill=(0, 0, 0, 0.25), r=2)
        cv.rect(-w / 2, -h / 2, w, h, fill=paper, stroke=shade(paper, 0.6), lw=1.0, r=1.5)
        if stamp:                                   # printed stamp + a postmark circle
            sx, sy = w / 2 - 22, -h / 2 + 18
            cv.rect(sx - 13, sy - 14, 26, 28, fill=mix((190, 70, 60), paper, 0.25), stroke=shade(paper, 0.5), lw=0.8)
            cv.ellipse(sx, sy, 7, 8, fill=mix((240, 220, 180), paper, 0.3))
        cv.line([(0, -h / 2 + 8), (0, h / 2 - 8)], shade(paper, 0.72), 0.9)  # the divider
        if lines:
            for k in range(3):
                y = h / 2 - 34 + k * 11
                cv.line([(6, y), (w / 2 - 8, y)], shade(paper, 0.7), 0.8)
        _scribble(cv, -w / 2 + 8, -h / 2 + 16, w / 2 - 14, max(2, int(h / 14)), seed, INK, a=clamp(ink))
        _scribble(cv, 8, h / 2 - 36, w / 2 - 18, 3, seed + 99, INK, a=clamp(ink) * 0.9, size=0.8)


@prop('postcard', w=150, h=96, grip=(0, 30), carry='upright', hand='pinch', arm='chest')
def postcard(cv, t=0.0, ink=1.0, stamp=True, yellow=0.0, seed=0, lines=True, w=150, h=96, rot=0.0, **kw):
    """Front-on postcard, origin = centre (an insert; a hand holds it by the bottom edge)."""
    _card(cv, w, h, ink, stamp, yellow, seed, lines, rot)


@prop('postcard_bundle', w=170, h=60)
def postcard_bundle(cv, t=0.0, n=30, tied=1.0, yellow=0.0, ink=1.0, fan=0.0, seed=0, **kw):
    """A stack of postcards lying flat (oblique view, base centre).  n = how many (thickness)."""
    paper = mix(CARD, (206, 170, 96), clamp(yellow))
    th = min(46, 4 + n * 0.45)
    w, d = 150, 46                                   # footprint (wide, foreshortened depth)
    for k in range(int(th / 2)):                     # layered edges
        y = -k * 2
        cv.poly([(-w / 2, y), (w / 2, y), (w / 2 + 14, y - d), (-w / 2 + 14, y - d)],
                fill=shade(paper, 0.82 + 0.1 * (k % 2)), stroke=shade(paper, 0.55), lw=0.6)
    top = -th
    cv.poly([(-w / 2, top), (w / 2, top), (w / 2 + 14, top - d), (-w / 2 + 14, top - d)], fill=paper, stroke=shade(paper, 0.5), lw=1.0)
    # writing on the top card (foreshortened)
    a = clamp(ink)
    if a > 0.02:
        for r in range(4):
            y = top - 8 - r * 9
            x0 = -w / 2 + 12 + (r + 1) * 14 * 14 / d * 0.18
            cv.line([(x0, y), (x0 + 58 + 10 * hash01(seed, r), y)], (*INK, a), 1.2, cap='butt')
    cv.rect(w / 2 - 34, top - d + 6, 16, 14, fill=(180, 70, 60))
    # fanned cards sliding off the top
    f = clamp(fan)
    for k in range(3):
        if f <= 0.02:
            break
        ang = -8 - k * 9 * f
        with cv.at(-10 + k * 30 * f, top - 4 - k * 2, ang):
            cv.poly([(-w / 2, 0), (w / 2, 0), (w / 2 + 14, -d), (-w / 2 + 14, -d)], fill=shade(paper, 1.03 - 0.03 * k), stroke=shade(paper, 0.5), lw=0.9)
    t_ = clamp(tied)
    if t_ > 0.02:                                    # the jute string: a cross over the stack and a bow
        sc = (150, 116, 70, t_)
        cv.line([(-6, 0), (-6, top), (2, top - d)], sc, 2.6)
        cv.line([(-w / 2, top + th * 0.5 - d * 0.5), (w / 2 + 14, top - d * 0.5)], sc, 2.6)
        cv.ellipse(0, top - d * 0.5, 9, 5, stroke=sc, lw=2.2)
        cv.line([(0, top - d * 0.5), (-12, top - d * 0.5 + 12)], sc, 2.0)
        cv.line([(0, top - d * 0.5), (10, top - d * 0.5 + 14)], sc, 2.0)
    elif tied <= 0.02:                                # loose string lying beside
        cv.line([(w / 2 + 6, 2), (w / 2 + 40, -4), (w / 2 + 30, -14), (w / 2 + 60, -10)], (150, 116, 70), 2.0, smooth=True)


# ------------------------------------------------------------------ torch

@prop('torch', w=60, h=20, grip=(-6, -9), carry='rigid', hand='grip', arm='side',
      light={'dx': 30, 'dy': -9, 'color': (1.0, 0.9, 0.7), 'radius': 200, 'flicker': 0.1})
def torch(cv, t=0.0, lit=0.0, **kw):
    """A tin torch lying on its side (base centre), the head to the right."""
    cv.rect(-30, -16, 44, 14, fill=(150, 154, 160), stroke=True, lw=1.3, r=4)
    cv.poly([(14, -18), (26, -22), (26, 4), (14, 0)], fill=(176, 180, 186), stroke=True, lw=1.3)
    cv.rect(-12, -19, 8, 4, fill=(190, 40, 34), stroke=True, lw=0.9, r=1)
    cv.ellipse(26, -9, 3, 13, fill=(220, 220, 200) if lit < 0.05 else (255, 250, 220), stroke=True, lw=1.0)


@prop_glow('torch')
def torch_glow(cv, t=0.0, lit=0.0, **kw):
    if lit > 0.02:
        cv.ellipse(26, -9, 3, 13, fill=(255 * lit, 250 * lit, 220 * lit))
        cv.glow(30, -9, 30, (255, 240, 200), 0.6 * lit)


# ------------------------------------------------------------------ tamarind tree

TAMARIND_HOOK = (230, -300)        # end of the low branch, relative to the base


@prop('tamarind', w=640, h=600)
def tamarind(cv, t=0.0, seed=3, sway=0.6, col=(70, 100, 62), **kw):
    """A big old tamarind: twisted dark trunk, one long low branch to the right (TAMARIND_HOOK), feathery crown."""
    bark = (86, 66, 54)
    wind = math.sin(t * 0.7 + seed) * 3 * sway
    cv.poly([(-60, 0), (-34, -120), (-46, -250), (-20, -330), (24, -330), (40, -240), (30, -120), (62, 0)],
            fill=bark, stroke=shade(bark, 0.55), lw=2.4)
    for k in range(5):                                # bark furrows
        x = -30 + k * 14
        cv.line([(x, -10), (x + 6 * math.sin(k), -150), (x - 4, -300)], shade(bark, 0.72), 2.0, smooth=True)
    # the low branch
    hx, hy = TAMARIND_HOOK
    cv.limb([(20, -250), (120, -300), (hx + wind * 0.3, hy - 6)], 16, bark, stroke=shade(bark, 0.55), lw=2.0)
    cv.limb([(-20, -300), (-160, -380), (-250, -400)], 18, bark, stroke=shade(bark, 0.55), lw=2.0)
    cv.limb([(0, -320), (40, -440), (120, -480)], 16, bark, stroke=shade(bark, 0.55), lw=2.0)
    # crown: many small dense clumps of fine leaves
    for i in range(46):
        a = hash01(seed, i) * math.pi
        r = 0.55 + 0.45 * hash01(seed, i + 70)
        cx = math.cos(a) * 300 * r + wind
        cy = -430 - math.sin(a) * 150 * r + 40 * hash01(seed, i + 140)
        rr = 40 + 30 * hash01(seed, i + 210)
        cv.ellipse(cx, cy, rr * 1.3, rr, fill=shade(col, 0.72 + 0.4 * hash01(seed, i + 280)))
    for i in range(40):                               # feathery leaf fringe
        a = hash01(seed, i + 400) * math.pi
        cx = math.cos(a) * 330 + wind
        cy = -430 - math.sin(a) * 170
        cv.line([(cx, cy), (cx + 14 * math.cos(a), cy + 20)], shade(col, 0.9), 3)
    # leaves hanging over the branch end
    for i in range(8):
        x = hx - 60 + i * 14 + wind * 0.4
        cv.ellipse(x, hy - 40 - 10 * hash01(seed, i + 500), 22, 14, fill=shade(col, 0.8 + 0.2 * hash01(seed, i + 520)))


# ------------------------------------------------------------------ phone on a table

@prop('phone_flat', w=90, h=20)
def phone_flat(cv, t=0.0, screen=0.0, led=1.0, cable=True, **kw):
    """A smartphone lying face-up on a table (oblique view, base centre) with its charger cable."""
    if cable:
        cv.line([(-46, -6), (-80, -2), (-130, 4), (-170, 0)], (230, 230, 230), 2.4, smooth=True)
    cv.poly([(-44, 0), (40, 0), (48, -16), (-36, -16)], fill=(22, 24, 30), stroke=True, lw=1.4)
    cv.poly([(-40, -2), (37, -2), (44, -14), (-33, -14)], fill=(8, 9, 12))
    cv.poly([(-44, 0), (40, 0), (40, 3), (-44, 3)], fill=(40, 42, 50))


@prop_glow('phone_flat')
def phone_flat_glow(cv, t=0.0, screen=0.0, led=1.0, **kw):
    s = clamp(screen)
    if s > 0.02:                                       # a black screen that is somehow on: a faint cold sheen
        cv.poly([(-40, -2), (37, -2), (44, -14), (-33, -14)], fill=(30 * s, 40 * s, 60 * s))
        cv.glow(2, -8, 60, (120, 150, 220), 0.35 * s, ry=20)
        cv.glow(2, -8, 160, (110, 140, 220), 0.12 * s, ry=60)
    if led > 0.02:
        cv.ellipse(-30, -12, 1.6, fill=(255 * led, 60 * led, 40 * led))


# ------------------------------------------------------------------ post office things

@prop('rubber_stamp', w=24, h=46, grip=(0, -40), carry='rigid', hand='grip', arm='chest')
def rubber_stamp(cv, t=0.0, **kw):
    cv.rect(-12, -10, 24, 10, fill=(40, 36, 36), stroke=True, lw=1.2, r=2)
    cv.rect(-4, -32, 8, 22, fill=WOOD, stroke=True, lw=1.1)
    cv.ellipse(0, -38, 10, 9, fill=shade(WOOD, 0.8), stroke=True, lw=1.2)


@prop('stamp_pad', w=60, h=14)
def stamp_pad(cv, t=0.0, **kw):
    cv.rect(-30, -12, 60, 12, fill=(70, 70, 80), stroke=True, lw=1.2, r=2)
    cv.rect(-26, -12, 52, 4, fill=(40, 40, 90))


@prop('letter_box', w=70, h=120)
def letter_box(cv, t=0.0, col=(196, 40, 36), **kw):
    """A red wall-mounted letter box; origin = bottom centre."""
    cv.rect(-34, -110, 68, 110, fill=col, stroke=True, r=8)
    cv.pie(0, -110, 34, 20, 180, 360, fill=shade(col, 1.1), stroke=True, lw=1.6)
    cv.rect(-22, -88, 44, 7, fill=(30, 20, 20), r=3)
    cv.rect(-16, -60, 32, 22, fill=(236, 210, 120), stroke=True, lw=1.0, r=2)
