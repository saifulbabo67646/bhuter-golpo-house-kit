"""ep07_kit.py - things added for episode 7 «এক পায়ের খেলা» (hopscotch and the one-legged thing on the palm).
New module only: it registers its props, sets, pose and clip on import (`from house import ep07_kit`).

Props
    kitkit      a কিতকিত (hopscotch) court lying on the ground.  The court runs along screen x (from the near
                end at the origin toward +x); rows = a string of 'S' (one square) / 'P' (a pair of squares side
                by side, a "double square" where both feet land) / 'H' (the round "home" at the far end).
                State: rows ('SSSPSPH'), L (length), w (depth across), squash (1 = top view, ~0.3 = lying on the
                ground in the usual side view), style 'scratch' (grooves scratched in earth) | 'charcoal' |
                'flour' (rice flour, white, thick) | 'chalk' (thin white on concrete), drawn 0..1 (the lines
                appear stroke by stroke, scratching), erase 0..1 (rubbed out with a foot: smears), alpha,
                stone (row index of a black stone, -1 none), stone_split 0..1, flip (runs toward -x).
                `court_pt(row, rows, L, w, squash, half=None)` gives a square's centre in prop units.
    ghunti      the throwing stone: black, smooth, flat; state squash, split 0..1 (cracked in two, halves apart),
                shine.
    ekanore     the একানড়ে: very tall, thin, ONE (left) leg, long arms, frayed fibre hair, ember eyes.  Origin =
                its foot on the ground; about 560 units tall at s=1.  State: hop (0..1: in the air, the body
                rises), bend (0..1: the knee folds, landing / crouch), sway (deg), reach 0..1 (bends and puts its
                long hand down on the ground at +reach_dx), arms (0..1 how far the arms swing out), eyes 0..1,
                shadow (paint as one flat shadow colour: for wall / ground shadows), crouch 0..1 (folded up in
                the palm crown), face (+1 looking right, -1 left), alpha.  The eyes glow by themselves (prop glow).
                `hop_keys(p, xs, at, period, y=None)` keys a run of hops (x and hop/bend) and returns the end time.
    talgach     a lone tall palmyra (তালগাছ) as a prop: state h, rattle 0..1 (the fan leaves shake with no wind),
                thrash 0..1 (the whole crown whips in a gust), lean.  crown point = (lean*h, -0.86*h).
    medal       a small brass sports-day medal on a faded ribbon (held: pinch).   kite (ঘুড়ি) a paper kite,
                state col, col2, tail, flutter; string=(dx, dy) draws its string to a point.
    water_tank  a black plastic roof water tank on a brick stand (the present-day roof).
    chalk_stick a stick of chalk (held: pinch).

Pose / clip
    pose 'hop'      standing on the character's LEFT leg (the `_r` limb), the other foot lifted behind.
    clip 'hop'      hops in place: period, n, height (x H), pairs = hop indices that land on both feet; travel
                    is keyed separately (`hop_across`).
    hop_across(actor, xs, at, period, pairs=(), y=None, height=0.06) keys the clip and the glide between the
                    landing points xs; returns the time of the last landing.

Sets
    taltola     the lone palm at the field's edge: paddy_field without scarecrow, a trodden bare-earth play patch
                in front (court anchor), the palm anchor at the right.  Anchors palm (1560, 600), court
                (900, 640), path (300, 620).  Feet 585-700.
    city_roof   a present-day town roof: concrete floor, parapet, the water tank stand at the right, a dish, a
                clothesline, the town behind.  Anchors tank (1180, 560), court (560, 650), door (180, 560),
                parapet (y 520).  Feet 560-705.
    court_top   a top-down plate for inserts: surface 'earth' (yard) | 'veranda' (red-oxide / mud plinth) |
                'roof' (concrete) | 'threshold' (yard below, the sill of a door and room floor above y 250).
"""
from __future__ import annotations

import math

from .gfx import clamp, hash01, lerp, mix, shade, ease
from .poses import POSES, CLIPS, clip, pose
from .stage import Layer, SetBase, prop, prop_glow
from .sets import PAD, SETS, Y0, Y1, PaddyField, EARTH, ground
from . import trees
from .trees import rnd

INK = (14, 14, 22)

# ====================================================================== the court

LINE_STYLE = {
    #           colour            width  alpha  rim (light edge)
    'scratch': ((66, 44, 32), 4.2, 0.9, (232, 212, 178)),
    'charcoal': ((30, 28, 30), 4.2, 0.90, None),
    'flour': ((250, 248, 240), 6.0, 0.95, None),
    'chalk': ((246, 246, 240), 3.6, 0.92, None),
}


def _rows_geom(rows, L):
    """[(x0, x1, kind)] along the court; 'H' gets 1.3 the length of a square."""
    ws = [1.3 if r == 'H' else 1.0 for r in rows]
    u = L / sum(ws)
    out, x = [], 0.0
    for r, k in zip(rows, ws):
        out.append((x, x + k * u, r))
        x += k * u
    return out


def court_pt(row, rows='SSSPSPH', L=520, w=120, squash=0.3, half=None, flip=False):
    """Centre of square `row` (half = 0 / 1 for the two squares of a pair, 0 = far one) in prop units."""
    g = _rows_geom(rows, L)
    x0, x1, k = g[max(0, min(len(g) - 1, row))]
    y = 0.0
    if k == 'P' and half is not None:
        y = (-0.25 if half == 0 else 0.25) * w
    x = (x0 + x1) / 2
    return ((-x if flip else x), -w / 2 * squash + y * squash)


def _court_strokes(rows, L, w):
    """The court as a list of strokes (polylines in court units: x along, y across 0..w), in drawing order."""
    g = _rows_geom(rows, L)
    st = []
    for i, (x0, x1, k) in enumerate(g):
        if k == 'H':
            pts = []
            for j in range(13):
                a = -math.pi / 2 + math.pi * j / 12
                pts.append((x0 + math.cos(a) * (x1 - x0), w / 2 + math.sin(a) * w / 2))
            st.append(pts)
            continue
        if i == 0:
            st.append([(x0, 0), (x0, w)])
        st.append([(x0, 0), (x1, 0)])
        st.append([(x0, w), (x1, w)])
        st.append([(x1, 0), (x1, w)])
        if k == 'P':
            st.append([(x0, w / 2), (x1, w / 2)])
    return st


@prop('kitkit', w=520, h=60)
def kitkit(cv, t=0.0, rows='SSSPSPH', L=520, w=120, squash=0.3, style='scratch', drawn=1.0, erase=0.0, alpha=1.0,
           stone=-1, stone_split=0.0, flip=False, seed=7, shine=0.0, **kw):
    a = clamp(alpha) * (1 - 0.92 * clamp(erase))
    col, lw, la, rim = LINE_STYLE[style]
    strokes = _court_strokes(rows, L, w)
    total = sum(max(1.0, sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(s, s[1:]))) for s in strokes)
    budget = clamp(drawn) * total
    sx = -1.0 if flip else 1.0
    with cv.at(0, 0, 0, sx, 1.0):
        # the court's own ground patch: scuffed (earth) / a faint smudge (charcoal)
        if style == 'scratch' and a > 0:
            cv.ellipse(L / 2, -w / 2 * squash, L * 0.58, w * 0.62 * squash + 6, fill=(250, 232, 196, 0.10 * a))
        for si, s in enumerate(strokes):
            if budget <= 0:
                break
            ln = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(s, s[1:]))
            pts = [(p[0], -(w - p[1]) * squash) for p in s]
            if budget < ln:                                                     # the stroke being drawn now
                keep, acc = [pts[0]], 0.0
                for p, q in zip(pts, pts[1:]):
                    seg = math.hypot(q[0] - p[0], (q[1] - p[1]) / max(squash, 0.05))
                    if acc + seg >= budget:
                        u = (budget - acc) / max(seg, 1e-6)
                        keep.append((p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u))
                        break
                    keep.append(q)
                    acc += seg
                pts = keep
            budget -= ln
            # hand-drawn wobble
            wob = [(x + (hash01(seed, si * 31 + j) - 0.5) * 2.0, y + (hash01(seed + 1, si * 31 + j) - 0.5) * 1.6 * squash)
                   for j, (x, y) in enumerate(pts)]
            wl = lw * (0.55 + 0.45 * squash)
            if rim is not None:
                cv.line([(x + 0.8, y + 1.2) for x, y in wob], (*rim, 0.55 * a * la), wl * 0.8)
            cv.line(wob, (*col, la * a), wl)
            if style == 'flour':
                for j in range(int(len(wob) * 3)):
                    p = wob[min(len(wob) - 1, j // 3)]
                    cv.ellipse(p[0] + (hash01(seed, j + 900) - 0.5) * 8, p[1] + (hash01(seed, j + 950) - 0.5) * 5 * squash,
                               1.4, fill=(*col, 0.5 * a))
        if erase > 0.02:                                                        # foot smears across the lines
            for j in range(7):
                ex = L * (j + 0.5) / 7
                cv.ellipse(ex, -w / 2 * squash, 34, w * 0.42 * squash + 3, rot=-8,
                           fill=(214, 182, 140, 0.30 * clamp(erase * 1.6 - j * 0.08)))
        if stone >= 0:
            px, py = court_pt(stone, rows, L, w, squash)
            with cv.at(px, py):
                ghunti(cv, t, squash=max(0.35, squash), split=stone_split)
        if shine > 0:
            for s in strokes:
                cv.line([(p[0], -(w - p[1]) * squash) for p in s], (180, 220, 255, 0.25 * shine * a), lw * 2.2)


@prop('ghunti', w=26, h=12, grip=(0, -5), carry='rigid', hand='pinch', arm='chest')
def ghunti(cv, t=0.0, squash=0.45, split=0.0, shine=1.0, s=1.0, **kw):
    """The black throwing stone: smooth, flat, a cold highlight.  Origin = its centre on the ground."""
    sp = clamp(split)
    rx, ry = 13 * s, 13 * s * squash + 3 * s
    def half(sign, off):
        with cv.at(sign * off, 0):
            with cv.clip(rect=(0 if sign > 0 else -40 * s, -40 * s, 40 * s, 80 * s)):
                cv.ellipse(0, 0, rx, ry, fill=(22, 22, 28), stroke=(6, 6, 10), lw=1.4)
                cv.ellipse(-rx * 0.3, -ry * 0.35, rx * 0.45, ry * 0.32, fill=(84, 90, 104, 0.6 * shine))
                cv.ellipse(-rx * 0.38, -ry * 0.45, rx * 0.16, ry * 0.12, fill=(200, 210, 230, 0.7 * shine))
    cv.ellipse(0, 2 * s, rx * 1.05, ry * 0.7, fill=(0, 0, 0, 0.25))
    if sp <= 0.01:
        cv.ellipse(0, 0, rx, ry, fill=(22, 22, 28), stroke=(6, 6, 10), lw=1.4)
        cv.ellipse(-rx * 0.3, -ry * 0.35, rx * 0.45, ry * 0.32, fill=(84, 90, 104, 0.6 * shine))
        cv.ellipse(-rx * 0.38, -ry * 0.45, rx * 0.16, ry * 0.12, fill=(200, 210, 230, 0.7 * shine))
        return
    off = 7 * s * sp
    half(-1, off)
    half(1, off)
    cv.line([(-off, -ry), (-off - 1.5, 0), (-off, ry)], (120, 120, 130, 0.5), 1.0)


# ====================================================================== the একানড়ে

def _ek_skel(hop=0.0, bend=0.0, sway=0.0, reach=0.0, arms=0.0, crouch=0.0, t=0.0, reach_dx=150.0):
    """Joint points of the one-legged thing (facing right), origin = foot on the ground, y up negative."""
    lift = 60 * hop
    kb = clamp(bend * 0.8 + crouch)                                     # knee fold
    thigh, shin = 150, 160
    a_sh = math.radians(-12 - 50 * kb)                                  # shin leans back from the foot
    knee = (math.sin(a_sh) * -shin * 0.35 + 18 * kb, -lift - shin * math.cos(math.radians(14 * kb)) * (1 - 0.35 * kb))
    hip = (knee[0] - 30 * kb - 6, knee[1] - thigh * (1 - 0.45 * kb))
    rb = ease(clamp(reach))
    sw = math.radians(sway)
    torso = 190 * (1 - 0.25 * crouch)
    a_t = sw + math.radians(8 + 22 * crouch + 62 * rb)                  # leans forward (to +x) with reach
    chest = (hip[0] + math.sin(a_t) * torso, hip[1] - math.cos(a_t) * torso)
    neck = (chest[0] + math.sin(a_t + 0.25) * 34, chest[1] - math.cos(a_t + 0.25) * 34)
    head = (neck[0] + math.sin(a_t + 0.4) * 22, neck[1] - math.cos(a_t + 0.4) * 22)
    foot = (0.0, -lift)
    return dict(foot=foot, knee=knee, hip=hip, chest=chest, neck=neck, head=head, a_t=a_t, lift=lift)


def _ek_arm(cv, sh, side, P, col, lw, rb, arms, t, reach_dx):
    """A long thin arm with long fingers from shoulder sh.  side +1 = near arm, -1 = far arm."""
    swing = math.sin(t * 2.1 + side) * 0.08
    if side > 0 and rb > 0:
        tx, ty = reach_dx, 0.0                                          # the hand comes down on the ground
        hx = lerp(sh[0] + 40, tx, rb)
        hy = lerp(sh[1] + 300, ty - 4, rb)
    else:
        out = arms * (60 if side > 0 else 30)
        hx = sh[0] + 30 * side + out + math.sin(swing) * 40
        hy = sh[1] + 270 - arms * 70
    ex = (sh[0] + hx) / 2 + 26 * side - 10, (sh[1] + hy) / 2 + 10
    cv.line([sh, ex, (hx, hy)], col, lw, smooth=True)
    for k in range(4):                                                  # long splayed fingers
        a = math.radians(70 + k * 14 - (40 if rb > 0.5 and side > 0 else 0))
        fl = 46 - k * 5
        cv.line([(hx, hy), (hx + math.cos(a) * fl * 0.4, hy + math.sin(a) * fl * 0.6), (hx + math.cos(a) * fl, hy + math.sin(a) * fl)],
                col, lw * 0.42, smooth=True)
    return (hx, hy)


@prop('ekanore', w=260, h=560)
def ekanore(cv, t=0.0, hop=0.0, bend=0.0, sway=0.0, reach=0.0, reach_dx=150.0, arms=0.0, eyes=1.0, shadow=False,
            crouch=0.0, face=1.0, alpha=1.0, col=None, rim=0.6, **kw):
    a = clamp(alpha)
    if a <= 0.01:
        return
    J = _ek_skel(hop, bend, sway, reach, arms, crouch, t, reach_dx)
    body = col or ((0, 0, 0) if shadow else INK)
    edge = (70, 84, 120)
    c = (*body, a)
    with cv.at(0, 0, 0, 1.0 if face >= 0 else -1.0, 1.0):
        with cv.group(a if not shadow else 1.0):
            cc = body
            # far arm
            _ek_arm(cv, (J['chest'][0] - 8, J['chest'][1] + 10), -1, None, cc, 7.5, 0, arms, t, reach_dx)
            # the one leg: thigh, shin, a long knobbly foot
            if not shadow and rim > 0:
                cv.line([J['hip'], J['knee'], J['foot']], (*edge, 0.5 * rim), 23)
            cv.line([J['hip'], J['knee'], J['foot']], cc, 19)
            cv.ellipse(J['knee'][0], J['knee'][1], 13, 13, fill=cc)
            fx, fy = J['foot']
            cv.poly([(fx - 14, fy - 4), (fx + 38, fy - 3), (fx + 48, fy + 2), (fx - 16, fy + 3)], fill=cc)
            # torso: a narrow hunched spindle, ribs
            hp, ch = J['hip'], J['chest']
            nx, ny = -(ch[1] - hp[1]), ch[0] - hp[0]
            n = math.hypot(nx, ny) or 1
            nx, ny = nx / n, ny / n
            wdt = 22
            pts = [(hp[0] + nx * 12, hp[1] + ny * 12), ((hp[0] + ch[0]) / 2 + nx * wdt, (hp[1] + ch[1]) / 2 + ny * wdt),
                   (ch[0] + nx * 18, ch[1] + ny * 18), (ch[0] - nx * 20, ch[1] - ny * 20),
                   ((hp[0] + ch[0]) / 2 - nx * (wdt + 6), (hp[1] + ch[1]) / 2 - ny * (wdt + 6)), (hp[0] - nx * 12, hp[1] - ny * 12)]
            if not shadow and rim > 0:
                cv.blob([(x + 2, y) for x, y in pts], fill=(*edge, 0.45 * rim))
            cv.blob(pts, fill=cc)
            # neck and a small long head, frayed fibre hair hanging forward
            cv.line([ch, J['neck']], cc, 10)
            hx, hy = J['head']
            cv.ellipse(hx + 4, hy, 17, 24, fill=cc, rot=math.degrees(J['a_t']) * 0.8)
            for k in range(9):
                ang = J['a_t'] + math.radians(-40 + k * 14) + math.sin(t * 1.7 + k) * 0.05
                L = 40 + 18 * hash01(k, 3)
                p0 = (hx - 8 + k * 2, hy - 16)
                cv.line([p0, (p0[0] + math.sin(ang) * L * 0.5 - 10, p0[1] + 12), (p0[0] + math.sin(ang) * L - 14, p0[1] + L * 0.9)],
                        cc, 2.6, smooth=True)
            # near arm (the one that reaches)
            hand = _ek_arm(cv, (ch[0] + 6, ch[1] + 8), 1, None, cc, 8.5, ease(clamp(reach)), arms, t, reach_dx)
            if not shadow and rim > 0:
                cv.line([(ch[0] + 6, ch[1] + 8), hand], (*edge, 0.25 * rim), 3)


@prop_glow('ekanore')
def ekanore_glow(cv, t=0.0, hop=0.0, bend=0.0, sway=0.0, reach=0.0, reach_dx=150.0, arms=0.0, eyes=1.0, shadow=False,
                 crouch=0.0, face=1.0, alpha=1.0, **kw):
    e = clamp(eyes) * clamp(alpha)
    if shadow or e <= 0.01:
        return
    J = _ek_skel(hop, bend, sway, reach, arms, crouch, t, reach_dx)
    hx, hy = J['head']
    fl = 0.85 + 0.15 * math.sin(t * 5.3) * math.sin(t * 2.1 + 1)
    with cv.at(0, 0, 0, 1.0 if face >= 0 else -1.0, 1.0):
        for dx in (6, 17):
            x, y = hx + dx, hy - 2 + dx * 0.15
            cv.glow(x, y, 16, (255, 120, 40), 0.55 * e * fl)
            cv.ellipse(x, y, 4.2, 3.0, fill=(255, 196, 110, e))
            cv.ellipse(x, y, 1.8, 1.4, fill=(255, 250, 220, e))


def hop_keys(p, xs, at, period=0.62, y=None, air=0.62, land_bend=0.6):
    """Key a run of hops on an `ekanore` Prop: from its current x through xs (one hop each).  Returns the time
    of the last landing.  y = ground y (default: unchanged)."""
    t = at
    for x in xs:
        y0 = p.position(t)[1] if y is None else y
        ta = t + period * (1 - air) * 0.5
        p.set('bend', land_bend, at=t, dur=0.08)
        p.set('bend', 0.0, at=ta - 0.05, dur=0.1)
        p.set('hop', 1.0, at=ta, dur=period * air * 0.5, )
        p.set('hop', 0.0, at=ta + period * air * 0.5, dur=period * air * 0.5)
        p.move_to(x, y0, at=ta, dur=period * air)
        t = ta + period * air
        p.set('bend', land_bend, at=t, dur=0.08)
        p.set('bend', 0.0, at=t + 0.16, dur=0.2)
    return t


# ====================================================================== the palm (as a prop, so it can rattle)

@prop('talgach', w=220, h=560)
def talgach(cv, t=0.0, h=560, rattle=0.0, thrash=0.0, lean=0.02, seed=4, col=None, **kw):
    leaf = col or (74, 116, 76)
    trunk = trees.PALM_TRUNK
    wob = 0.03 * math.sin(t * 0.6 + seed)
    gust = thrash * (0.10 * math.sin(t * 5.2) + 0.06 * math.sin(t * 9.1 + 1.3))
    tx, ty = (lean + wob * 0.2 + gust * 0.6) * h, -h * 0.86
    pts = trees.catmull([(0, 0), (tx * 0.25, -h * 0.4), (tx, ty)], n=8)
    cv.line(pts, shade(trunk, 0.6), h * 0.045 + 3)
    cv.line(pts, trunk, h * 0.045)
    for k in range(1, len(pts) - 1):                                           # leaf-scar rings
        px, py = pts[k]
        for j in range(3):
            yy = py + j * h * 0.03
            cv.line([(px - h * 0.021, yy), (px + h * 0.021, yy + 2)], shade(trunk, 0.72), 1.4)
    cv.poly([(-h * 0.05, 0), (h * 0.05, 0), (h * 0.03, -h * 0.05), (-h * 0.03, -h * 0.05)], fill=shade(trunk, 0.85))
    n = 15
    for i in sorted(range(n), key=lambda i: abs(i - (n - 1) / 2), reverse=True):
        shake = rattle * (0.10 * math.sin(t * 23 + i * 1.7) + 0.06 * math.sin(t * 37 + i)) + gust * (1.4 + 0.3 * math.sin(i))
        a = math.radians(-205 + 230 * i / (n - 1) + rnd(seed, i + 5, -7, 7)) + shake
        st = h * rnd(seed, i + 20, 0.08, 0.12)
        cx, cy = tx + math.cos(a) * st, ty + math.sin(a) * st * 0.9
        cv.line([(tx, ty), (cx, cy)], shade(leaf, 0.62), h * 0.009)
        r = h * rnd(seed, i + 40, 0.11, 0.15)
        fan = [(cx - math.cos(a) * r * 0.1, cy - math.sin(a) * r * 0.1)]
        for k in range(13):
            b = a + math.radians(-64 + 128 * k / 12) + rattle * 0.05 * math.sin(t * 41 + k + i)
            rr = r * (1.0 if k % 2 == 0 else 0.78)
            fan.append((cx + math.cos(b) * rr, cy + math.sin(b) * rr))
        cv.poly(fan, fill=shade(leaf, rnd(seed, i + 60, 0.72, 1.06)), stroke=(*shade(leaf, 0.5), 0.6), lw=1.0)
    for i in range(4):                                                         # dry hanging leaves under the crown
        a = math.radians(60 + i * 18) + gust
        cv.line([(tx, ty + 6), (tx + math.cos(a) * h * 0.09, ty + h * 0.1)], (130, 104, 70), h * 0.012)
    cv.ellipse(tx, ty, h * 0.035, h * 0.03, fill=shade(trunk, 0.7))


def crown(h=560, lean=0.02):
    """The crown point of a talgach prop (prop units)."""
    return lean * h, -h * 0.86


# ====================================================================== small things

@prop('medal', w=30, h=60, grip=(0, -56), carry='hang', hand='pinch', arm='chest')
def medal(cv, t=0.0, **kw):
    cv.poly([(-9, -60), (9, -60), (6, -22), (-6, -22)], fill=(170, 50, 60), stroke=True, lw=1.2)
    cv.line([(0, -60), (0, -22)], (230, 200, 120), 2.4)
    cv.ellipse(0, -12, 13, 13, fill=(206, 164, 76), stroke=(120, 90, 40), lw=1.6)
    cv.ellipse(0, -12, 8.5, 8.5, fill=None, stroke=(150, 112, 50), lw=1.2)
    cv.line([(-4, -12), (0, -16), (4, -12), (0, -8), (-4, -12)], (150, 112, 50), 1.2)
    cv.ellipse(-4, -16, 3, 2, fill=(255, 240, 190, 0.7))


@prop('kite', w=60, h=70)
def kite(cv, t=0.0, col=(220, 60, 60), col2=(250, 220, 90), tail=1.0, flutter=1.0, string=None, s=1.0, **kw):
    """A paper kite (ঘুড়ি); origin = its centre.  string=(dx, dy): a string to that point (prop units)."""
    with cv.at(0, 0, math.sin(t * 3.1) * 6 * flutter, s):
        pts = [(0, -34), (26, 0), (0, 30), (-26, 0)]
        cv.poly(pts, fill=col, stroke=(60, 30, 30), lw=1.4)
        cv.poly([(0, -34), (26, 0), (0, 0)], fill=col2)
        cv.line([(0, -34), (0, 30)], (90, 60, 40), 1.4)
        cv.arc(0, 4, 28, 18, 200, 340, (90, 60, 40), 1.4)
        if tail:
            tp = [(0, 30)]
            for k in range(1, 7):
                tp.append((math.sin(t * 4 + k * 0.9) * 6 * flutter, 30 + k * 9))
            cv.line(tp, (240, 240, 230), 2.2, smooth=True)
    if string is not None:
        cv.line([(0, 0), ((string[0]) * 0.5, string[1] * 0.5 + 30), string], (240, 240, 230, 0.8), 1.0, smooth=True)


@prop('water_tank', w=200, h=260)
def water_tank(cv, t=0.0, **kw):
    """A black plastic water tank on a brick stand (present-day roof).  Origin = foot of the stand."""
    cv.rect(-110, -120, 220, 120, fill=(150, 96, 80), stroke=True, lw=2)                       # brick stand
    for r in range(6):
        y = -120 + r * 20
        cv.line([(-110, y), (110, y)], (120, 76, 64), 1.2)
        for c in range(-110 + (r % 2) * 18, 110, 36):
            cv.line([(c, y), (c, y + 20)], (120, 76, 64), 1.0)
    cv.rect(-118, -128, 236, 10, fill=(170, 160, 150), stroke=True, lw=1.4)
    body = [(-92, -128), (-98, -170), (-96, -228), (-80, -246), (80, -246), (96, -228), (98, -170), (92, -128)]
    cv.blob(body, fill=(34, 36, 40), stroke=(10, 10, 12), lw=2)
    for y in (-150, -175, -200, -224):
        cv.line([(-97, y), (97, y)], (60, 62, 68), 2)
    cv.ellipse(0, -248, 60, 9, fill=(46, 48, 54), stroke=(10, 10, 12), lw=1.6)
    cv.ellipse(0, -252, 26, 5, fill=(30, 30, 34), stroke=(10, 10, 12), lw=1.2)
    cv.line([(98, -150), (130, -150), (130, 0)], (200, 200, 196), 6)                         # pipe down
    cv.ellipse(-50, -200, 14, 30, fill=(80, 86, 96, 0.35))


@prop('chalk_stick', w=10, h=24, grip=(0, -8), carry='rigid', hand='pinch', arm='chest')
def chalk_stick(cv, t=0.0, col=(246, 246, 240), **kw):
    cv.rect(-3, -22, 6, 22, fill=col, stroke=(150, 150, 150), lw=0.8, r=1.5)


@prop('jhata', w=20, h=110, grip=(0, -96), carry='rigid', hand='grip', arm='hang')
def jhata(cv, t=0.0, **kw):
    """A village broom (ঝাঁটা): a bundle of coconut-leaf ribs tied near the top.  Origin = the brush tips."""
    for k in range(9):
        x = (k - 4) * 2.6
        cv.line([(x * 0.3, -104), (x, -40), (x * 2.2, 0)], (176, 150, 96), 1.3)
    cv.rect(-5, -104, 10, 16, fill=(150, 60, 50), stroke=True, lw=1.2)


# ====================================================================== hop pose / clip

@pose('hop')
def hop_pose(spec, **kw):
    """On the character's left leg (the `_r` limb), the other foot lifted behind, arms out for balance."""
    return dict(plant_l=0, hip_l=-4, kn_l=4, ph_th_l=28, ph_sh_l=-100, lean=4,
                sh_l=-38, el_l=20, sh_r=38, el_r=-20, hand_l='open', hand_r='open')


@clip('hop')
def hop_clip(a, u, P, ctx):
    """Hopping on the left leg.  params: period (0.6 s), n (hops; then stands on one leg), height (x H, 0.06),
    pairs (hop indices that land on BOTH feet), arms (balance arms out, default True)."""
    per = ctx.params.get('period', 0.6)
    n = ctx.params.get('n', 99)
    hgt = ctx.params.get('height', 0.10)
    pairs = set(ctx.params.get('pairs', ()))
    i = int(u // per)
    p = (u % per) / per
    if i >= n:
        i, p = n, 0.0
    air = 0.0 if i >= n else max(0.0, math.sin(math.pi * clamp((p - 0.18) / 0.64)))
    contact = 1.0 - clamp(abs(p - 0.0) / 0.18) if p < 0.5 else 1.0 - clamp((1.0 - p) / 0.18)
    both = (i - 1) in pairs and p < 0.3 or (i in pairs and p > 0.82)               # landing on two feet
    crouch = contact * 0.6
    out = {'root_dy': P['root_dy'] + hgt * air - 0.018 * crouch,
           'plant_l': 0, 'hip_l': -4, 'kn_l': 4,
           'ph_th_l': 0 if both else 28 + 8 * air, 'ph_sh_l': -4 if both else -100 - 10 * air,
           'lean': P['lean'] + 4 + 5 * crouch,
           'ph_th_r': 18 * crouch + 6 * air, 'ph_sh_r': -26 * crouch - 10 * air}
    if both:
        out.update(hip_l=-10, hip_r=8)
    if ctx.params.get('arms', True):
        out.update(sh_l=-40 - 14 * air, el_l=24, sh_r=40 + 14 * air, el_r=-24, hand_l='open', hand_r='open')
    return out


def hop_across(actor, xs, at, period=0.6, pairs=(), y=None, height=0.10, then=0.0):
    """Hop the actor along xs (one hop per point, gliding in the air part of each hop).  pairs = indices (into
    xs) of two-foot landings.  The actor keeps standing on one leg for `then` s after the last hop.
    Returns the time of the last landing."""
    n = len(xs)
    actor.gesture('hop', at=at, hold=n * period + then, period=period, n=n, height=height, pairs=tuple(pairs),
                  fade_in=0.15, fade_out=0.25)
    for i, x in enumerate(xs):
        t0 = at + i * period + 0.18 * period
        yy = actor.pos.value(t0)[1] if y is None else y
        actor.move_to(x, yy, at=t0, dur=0.64 * period, ease_='linear')
    return at + n * period


# ====================================================================== sets

class TalTola(PaddyField):
    """The lone palmyra at the edge of the field: harvested paddy, the village tree line, a trodden bare
    patch in front where children play.  The palm itself is the `talgach` prop (place it at anchor 'palm')."""
    name = 'taltola'
    width = 2200
    anchors = {'palm': (1420, 600), 'court': (640, 668), 'path': (300, 620), 'centre': (1100, 620),
               'aal_left': (0, 620), 'aal_right': (2200, 620), 'haystack': (420, 470), 'far_lamp': (1300, 368),
               'scarecrow': (-999, 0), 'cross_aal': (300, 600)}

    def __init__(self, mood_='day', seed=0, **opts):
        opts.setdefault('scarecrow', False)
        opts.setdefault('far_lamp', False)
        opts.setdefault('haystacks', False)
        opts.setdefault('moon', (-500, 110))
        super().__init__(mood_, seed, **opts)

    def _midfield(self, cv, t):
        s = self.seed                                     # as paddy_field, without its date palm (ours is the only palm)
        cv.rect(self.x0, self.horizon + 30, self.x1 - self.x0, 110, fill=shade(self.STUBBLE, 0.96))
        for y in (self.horizon + 46, self.horizon + 74):
            cv.line([(self.x0, y), (self.x1, y)], (*shade(EARTH, 1.05), 0.7), 3)

    def _field(self, cv, t):
        super()._field(cv, t)
        s = self.seed
        # the play patch: trodden bare earth, darker at the edges
        cx, cy = self.anchors['court']
        cv.ellipse(cx + 150, cy + 10, 760, 92, fill=shade(EARTH, 1.06))
        cv.ellipse(cx + 150, cy + 6, 690, 74, fill=shade(EARTH, 1.16))
        for i in range(26):
            x = cx - 500 + rnd(s, i + 700, 0, 1300)
            cv.ellipse(x, cy - 50 + rnd(s, i + 730, 0, 110), rnd(s, i + 760, 30, 90), 6, fill=(*shade(EARTH, 0.92), 0.4))
        px, py = self.anchors['palm']
        cv.ellipse(px, py + 4, 120, 18, fill=(*shade(EARTH, 0.8), 0.6))


class CityRoof(SetBase):
    """A present-day town roof at dusk / day: concrete floor, a parapet, the water tank stand (prop
    `water_tank` at anchor 'tank'), a dish antenna, a clothesline, the town behind."""
    name = 'city_roof'
    width = 1600
    indoor = False
    floor_y = 500
    walk = (560, 705)
    anchors = {'tank': (1210, 560), 'court': (520, 650), 'door': (170, 560), 'centre': (800, 640), 'parapet': (800, 520)}

    def __init__(self, mood_='dusk', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _sky(self, cv, t):
        m = self.mood
        cv.rect_grad(self.x0, Y0, self.x1 - self.x0, 520, m.sky_top, m.sky_bot)
        if m.night:
            for i in range(60):
                cv.ellipse(rnd(self.seed, i, self.x0, self.x1), rnd(self.seed, i + 70, -80, 300), 1.2, fill=(220, 220, 255, 0.5))

    def _town(self, cv, t):
        s = self.seed
        for layer, (base, hmin, hmax, col) in enumerate(((470, 120, 260, (120, 116, 130)), (500, 80, 200, (150, 140, 146)))):
            x = self.x0
            i = 0
            while x < self.x1:
                w = rnd(s, layer * 100 + i, 90, 200)
                h = rnd(s, layer * 100 + i + 50, hmin, hmax)
                cv.rect(x, base - h, w, h + 60, fill=col, stroke=(*shade(col, 0.7), 0.6), lw=1)
                for r in range(int(h / 34)):
                    for c in range(int(w / 40)):
                        if hash01(s + layer, i * 97 + r * 13 + c) < 0.35:
                            cv.rect(x + 12 + c * 40, base - h + 14 + r * 34, 16, 14, fill=shade(col, 0.75))
                if hash01(s, i + 300) < 0.3:                                    # a tank on top
                    cv.rect(x + w * 0.3, base - h - 26, 30, 26, fill=(40, 40, 46))
                x += w + rnd(s, layer * 100 + i + 80, 4, 30)
                i += 1
        # a mobile tower far right
        tx = 1460
        cv.line([(tx - 30, 420), (tx, 120), (tx + 30, 420)], (110, 104, 110), 3)
        for k in range(6):
            y = 400 - k * 48
            cv.line([(tx - 26 + k * 4.5, y), (tx + 26 - k * 4.5, y)], (110, 104, 110), 2)

    def _town_glow(self, cv, t):
        if self.mood.name in ('dusk', 'night', 'fog_night'):
            s = self.seed
            for i in range(40):
                cv.ellipse(rnd(s, i + 400, self.x0, self.x1), rnd(s, i + 450, 300, 490), 5, 4, fill=(255, 210, 140, 0.7))
            on = 1.0 if int(t * 1.2) % 2 == 0 else 0.25
            cv.glow(1460, 122, 14, (255, 60, 50), 0.8 * on)
            cv.ellipse(1460, 122, 3, fill=(255, 90, 80, on))

    def _roof(self, cv, t):
        f = self.floor_y
        con = (178, 172, 160)
        # parapet wall (the near edge of the roof is below frame; this is the far parapet)
        cv.rect(self.x0, f - 40, self.x1 - self.x0, 70, fill=(196, 186, 170), stroke=True, lw=2)
        cv.rect(self.x0, f - 48, self.x1 - self.x0, 10, fill=(214, 206, 192), stroke=True, lw=1.4)
        for i in range(12):
            x = rnd(self.seed, i + 200, self.x0, self.x1)
            cv.ellipse(x, f - 10, rnd(self.seed, i + 220, 20, 60), 8, fill=(150, 140, 126, 0.35))             # damp stains
        cv.rect(self.x0, f + 30, self.x1 - self.x0, Y1 - f, fill=con)
        for k in range(10):                                                       # concrete joints
            y = f + 30 + k * k * 4.5
            cv.line([(self.x0, y), (self.x1, y)], (160, 154, 142), 1.0)
        for x in range(int(self.x0), int(self.x1), 160):
            cv.line([(x, f + 30), (x + (x - 800) * 0.4, Y1)], (162, 156, 144), 1.0)
        for i in range(20):
            cv.ellipse(rnd(self.seed, i + 260, self.x0, self.x1), rnd(self.seed, i + 280, f + 50, Y1), rnd(self.seed, i + 300, 30, 110), 7,
                       fill=(140, 134, 122, 0.3))
        # stair head-room (the door to the stairs) at the left
        dx = self.anchors['door'][0]
        cv.rect(dx - 120, 260, 240, 300, fill=(206, 196, 178), stroke=True, lw=2)
        cv.rect(dx - 130, 250, 260, 16, fill=(220, 212, 198), stroke=True, lw=1.4)
        cv.rect(dx - 50, 340, 100, 220, fill=(90, 110, 120), stroke=True, lw=2)
        cv.ellipse(dx + 34, 450, 4, fill=(220, 200, 120))
        # dish antenna on the parapet, clothesline
        cv.line([(700, f - 48), (700, f - 110)], (120, 120, 120), 4)
        cv.ellipse(700, f - 130, 30, 34, fill=(214, 214, 210), stroke=True, lw=1.6, rot=-20)
        cv.line([(380, 300), (380, f + 30)], (150, 150, 150), 4)
        cv.line([(980, 290), (980, f + 30)], (150, 150, 150), 4)
        cv.line([(380, 304), (680, 318), (980, 294)], (90, 90, 90), 1.4, smooth=True)
        for x, col in ((470, (200, 80, 80)), (560, (90, 130, 190)), (820, (230, 200, 90))):
            y = 304 + (x - 380) * 0.04 + 8
            cv.poly([(x - 30, y), (x + 30, y + 1), (x + 26, y + 70), (x - 28, y + 68)], fill=col, stroke=True, lw=1.2)

    def layers(self):
        return [Layer('sky', 'sky', self._sky, 0.1), Layer('town', 'bg', self._town, 0.5),
                Layer('town_glow', 'glow', self._town_glow, 0.5, static=False), Layer('roof', 'bg', self._roof, 1.0)]


class CourtTop(SetBase):
    """A top-down plate for hopscotch inserts.  surface: 'earth' | 'veranda' | 'roof' | 'threshold'."""
    name = 'court_top'
    width = 1600
    indoor = False
    floor_y = -100
    walk = (200, 700)
    wall = None
    anchors = {'centre': (640, 380), 'sill': (640, 250)}

    def __init__(self, mood_='day', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _plate(self, cv, t):
        s = self.seed
        surf = self.opts.get('surface', 'earth')
        base = {'earth': (196, 160, 118), 'veranda': (172, 118, 92), 'roof': (180, 174, 162), 'threshold': (196, 160, 118)}[surf]
        cv.rect(self.x0, Y0, self.x1 - self.x0, Y1 - Y0, fill=base)
        for i in range(60):
            cv.ellipse(rnd(s, i, self.x0, self.x1), rnd(s, i + 70, Y0, Y1), rnd(s, i + 140, 40, 180), rnd(s, i + 210, 14, 50),
                       fill=(*shade(base, rnd(s, i + 280, 0.85, 1.12)), 0.35))
        if surf in ('earth', 'threshold'):
            for i in range(200):                                                   # grit and swept marks
                x, y = rnd(s, i + 400, self.x0, self.x1), rnd(s, i + 700, Y0, Y1)
                cv.ellipse(x, y, 1.6, fill=(*shade(base, 0.7), 0.5))
            for i in range(14):
                y = rnd(s, i + 1000, Y0, Y1)
                cv.arc(rnd(s, i + 1100, 0, 1600), y, 300, 40, 200, 330, (*shade(base, 1.12), 0.35), 2)
        if surf == 'roof':
            for k in range(-2, 14):
                cv.line([(self.x0, k * 90), (self.x1, k * 90)], (160, 154, 142), 1.4)
        if surf == 'threshold':
            sy = self.anchors['sill'][1]
            cv.rect(self.x0, Y0, self.x1 - self.x0, sy - Y0, fill=(150, 108, 80))               # the room floor
            cv.rect(self.x0, sy - 6, self.x1 - self.x0, 34, fill=(120, 84, 56), stroke=True, lw=2)   # the wooden sill
            for k in range(8):
                cv.line([(self.x0 + k * 220, sy - 6), (self.x0 + k * 220 + 10, sy + 28)], (96, 66, 44), 1.2)

    def layers(self):
        return [Layer('plate', 'bg', self._plate, 1.0)]


SETS.update({TalTola.name: TalTola, CityRoof.name: CityRoof, CourtTop.name: CourtTop})
