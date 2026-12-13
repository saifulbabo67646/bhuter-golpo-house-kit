"""trees.py - vegetation of rural Bengal as small parametric painters.

Every painter has the signature

    fn(cv, x, y, h=..., seed=0, t=0.0, sway=1.0, col=None, **options)

with (x, y) the base of the plant on the ground, h its height in world units, `seed` a
deterministic variation, `t` the scene time (only matters when sway > 0: tops lean in the
wind) and `col` an optional foliage colour override (e.g. a darker tone for far layers).
Painters use daylight colours and only Canvas calls, so they light and silhouette correctly.
"""
from __future__ import annotations

import math

from .gfx import catmull, hash01, mix, shade

LEAF = (98, 142, 78)
LEAF_DARK = (66, 108, 66)
BAMBOO = (150, 164, 88)
TRUNK = (118, 90, 66)
PALM_TRUNK = (96, 80, 70)


def rnd(seed, i, lo=0.0, hi=1.0):
    """Deterministic float in [lo, hi) from (seed, i)."""
    return lo + (hi - lo) * hash01(i, seed * 31 + 17)


def _wind(t, seed, sway):
    """Slow sideways lean factor in about -1..1 (0 when sway is 0)."""
    if not sway:
        return 0.0
    return sway * (0.6 * math.sin(t * 0.8 + seed * 1.7) + 0.4 * math.sin(t * 1.9 + seed * 0.6))


def _leaf(cv, p, ang, length, width, col):
    """One lance-shaped leaf from p in direction ang (radians)."""
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy * width, dx * width
    mx, my = p[0] + dx * length * 0.45, p[1] + dy * length * 0.45
    cv.poly([p, (mx + nx, my + ny), (p[0] + dx * length, p[1] + dy * length), (mx - nx, my - ny)], fill=col, smooth=True)


def _frond(cv, pts, width, col, rib=None):
    """Feather / strap leaf: a tapering blade around the polyline pts with a midrib."""
    n = len(pts)
    left, right = [], []
    for i, (px, py) in enumerate(pts):
        a = pts[min(i + 1, n - 1)]
        b = pts[max(i - 1, 0)]
        dx, dy = a[0] - b[0], a[1] - b[1]
        d = math.hypot(dx, dy) or 1.0
        u = i / (n - 1)
        w = width * math.sin(math.pi * min(1.0, 0.12 + u * 0.88)) ** 0.7
        left.append((px - dy / d * w, py + dx / d * w))
        right.append((px + dy / d * w, py - dx / d * w))
    cv.poly(left + right[::-1], fill=col, smooth=True)
    if rib is not None:
        cv.line(pts, rib, max(1.2, width * 0.12))

# ------------------------------------------------------------------ bamboo

def bamboo_clump(cv, x, y, h=460, seed=0, t=0.0, sway=1.0, col=None, n=7, spread=1.0, leaves=1.0):
    """A clump of arching bamboo culms.  n = number of culms, spread = how far they fan out,
    leaves = leaf density (0 = bare poles, good for dark far layers)."""
    stem = col or BAMBOO
    leaf = shade(col, 0.82) if col else LEAF
    wind = _wind(t, seed, sway)
    for i in range(n):
        hh = h * rnd(seed, i, 0.72, 1.0)
        bx = x + rnd(seed, i + 40, -0.5, 0.5) * h * 0.14
        lean = rnd(seed, i + 80, -1, 1) * spread
        dx = lean * hh * 0.30 + wind * hh * 0.035
        pts = catmull([(bx, y), (bx + dx * 0.12, y - hh * 0.4), (bx + dx * 0.45, y - hh * 0.75), (bx + dx, y - hh)], n=5)
        w = h * rnd(seed, i + 120, 0.013, 0.021)
        tone = shade(stem, rnd(seed, i + 160, 0.78, 1.08))
        cv.line(pts, shade(stem, 0.55), w + 2.2)
        cv.line(pts, tone, w)
        for k in range(2, len(pts) - 1, 2):                       # nodes
            px, py = pts[k]
            cv.line([(px - w * 0.55, py), (px + w * 0.55, py)], shade(stem, 0.55), 1.4)
        if leaves <= 0:
            continue
        m = len(pts)
        for k in range(int(9 * leaves)):                          # leaf sprays on the upper half
            j = int(m * (0.45 + 0.55 * rnd(seed, i * 17 + k, 0, 0.999)))
            p = pts[min(j, m - 1)]
            side = 1 if rnd(seed, i * 29 + k + 300) > 0.5 else -1
            base = math.pi / 2 - side * rnd(seed, i * 13 + k + 500, 0.5, 1.3) + wind * 0.08
            for q in range(3):
                _leaf(cv, p, base + (q - 1) * 0.42, h * rnd(seed, i + k + q + 700, 0.05, 0.085), h * 0.008,
                      shade(leaf, rnd(seed, i + k * 3 + q, 0.8, 1.12)))

# ------------------------------------------------------------------ banana

def banana(cv, x, y, h=300, seed=0, t=0.0, sway=1.0, col=None, n=7):
    """Banana plant: fat pale stem and big drooping strap leaves."""
    leaf = col or (108, 156, 84)
    wind = _wind(t, seed, sway)
    lean = rnd(seed, 1, -0.06, 0.06) * h
    top = (x + lean, y - h * 0.46)
    cv.limb([(x, y), top], h * 0.085, (168, 178, 116), lw=2.0)
    cv.line([(x - h * 0.02, y - h * 0.05), (top[0] - h * 0.02, top[1] + h * 0.05)], (140, 150, 92), 2.0)
    order = sorted(range(n), key=lambda i: -abs(i - (n - 1) / 2))  # outer leaves first
    for i in order:
        u = i / (n - 1)
        a = math.radians(-165 + 150 * u + rnd(seed, i + 10, -8, 8))
        length = h * rnd(seed, i + 20, 0.48, 0.62)
        droop = length * (0.55 - 0.45 * math.sin(math.pi * u)) + wind * 4
        pts = []
        for k in range(6):
            s = k / 5
            pts.append((top[0] + math.cos(a) * length * s + wind * 6 * s * s,
                        top[1] + math.sin(a) * length * s + droop * s * s))
        tone = shade(leaf, rnd(seed, i + 30, 0.82, 1.1))
        _frond(cv, pts, h * 0.075, tone, rib=shade(leaf, 1.35))
        cv.line(pts[:2], (168, 178, 116), h * 0.022)

# ------------------------------------------------------------------ palms

def palm(cv, x, y, h=520, seed=0, t=0.0, sway=1.0, col=None, lean=0.0):
    """Taal (palmyra) palm: tall thin trunk, round crown of stiff fan leaves.
    lean = sideways offset of the crown as a fraction of h."""
    leaf = col or (74, 116, 76)
    trunk = shade(col, 0.6) if col else PALM_TRUNK
    wind = _wind(t, seed, sway)
    tx, ty = x + lean * h + rnd(seed, 1, -0.03, 0.03) * h, y - h * 0.82
    pts = catmull([(x, y), (x + (tx - x) * 0.3, y - h * 0.4), (tx, ty)], n=6)
    cv.line(pts, shade(trunk, 0.6), h * 0.04 + 2.4)
    cv.line(pts, trunk, h * 0.04)
    for k in range(1, len(pts) - 1):
        px, py = pts[k]
        cv.line([(px - h * 0.018, py), (px + h * 0.018, py + 2)], shade(trunk, 0.7), 1.4)
    n = 11
    for i in sorted(range(n), key=lambda i: abs(i - (n - 1) / 2), reverse=True):
        a = math.radians(-200 + 220 * i / (n - 1) + rnd(seed, i + 5, -7, 7)) + wind * 0.04
        st = h * rnd(seed, i + 20, 0.07, 0.11)
        cx, cy = tx + math.cos(a) * st, ty + math.sin(a) * st * 0.9
        cv.line([(tx, ty), (cx, cy)], shade(leaf, 0.7), h * 0.008)
        r = h * rnd(seed, i + 40, 0.10, 0.135)
        fan = [(cx - math.cos(a) * r * 0.1, cy - math.sin(a) * r * 0.1)]
        for k in range(11):
            b = a + math.radians(-62 + 124 * k / 10)
            rr = r * (1.0 if k % 2 == 0 else 0.8)
            fan.append((cx + math.cos(b) * rr, cy + math.sin(b) * rr))
        cv.poly(fan, fill=shade(leaf, rnd(seed, i + 60, 0.78, 1.1)))
    cv.ellipse(tx, ty, h * 0.03, h * 0.026, fill=shade(trunk, 0.7))


def date_palm(cv, x, y, h=380, seed=0, t=0.0, sway=1.0, col=None, lean=0.0, pot=False):
    """Khejur (date) palm: rough scarred trunk, arching feather fronds.
    pot=True hangs a clay rasa pot under the tapped (shaved) patch below the crown."""
    leaf = col or (92, 134, 82)
    trunk = shade(col, 0.6) if col else (126, 100, 76)
    wind = _wind(t, seed, sway)
    tx, ty = x + lean * h + rnd(seed, 1, -0.05, 0.05) * h, y - h * 0.68
    pts = catmull([(x, y), (x + (tx - x) * 0.2, y - h * 0.3), (tx, ty)], n=6)
    cv.line(pts, shade(trunk, 0.55), h * 0.075 + 2.4)
    cv.line(pts, trunk, h * 0.075)
    for k in range(len(pts) - 1):                                   # diamond scars
        (ax, ay), (bx, by) = pts[k], pts[k + 1]
        w = h * 0.036
        cv.line([(ax - w, ay), (bx + w, by)], shade(trunk, 0.68), 1.5)
        cv.line([(ax + w, ay), (bx - w, by)], shade(trunk, 0.68), 1.5)
    n = 10
    for i in sorted(range(n), key=lambda i: abs(i - (n - 1) / 2), reverse=True):
        a = math.radians(-195 + 210 * i / (n - 1) + rnd(seed, i + 5, -8, 8))
        length = h * rnd(seed, i + 20, 0.42, 0.56)
        fr = []
        for k in range(7):
            s = k / 6
            fr.append((tx + math.cos(a) * length * s + wind * 7 * s * s,
                       ty + math.sin(a) * length * 0.62 * s + length * 0.55 * s * s))
        tone = shade(leaf, rnd(seed, i + 40, 0.78, 1.1))
        _frond(cv, fr, h * 0.035, tone)
        for k in range(1, 6):                                        # leaflet comb
            px, py = fr[k]
            qx, qy = fr[k + 1]
            dx, dy = qx - px, qy - py
            d = math.hypot(dx, dy) or 1.0
            for sgn in (-1, 1):
                cv.line([(px, py), (px + dx * 0.5 - sgn * dy / d * h * 0.05, py + dy * 0.5 + sgn * dx / d * h * 0.05)],
                        tone, h * 0.012)
    cv.ellipse(tx, ty + h * 0.01, h * 0.05, h * 0.04, fill=shade(trunk, 0.8))
    if pot:
        px, py = pts[-2][0], pts[-2][1] + h * 0.02
        cv.poly([(px - h * 0.03, py - h * 0.045), (px + h * 0.03, py - h * 0.045), (px, py + h * 0.01)], fill=(226, 200, 160))
        cv.line([(px, py), (px + h * 0.05, py + h * 0.03)], (170, 150, 90), 2.2)          # bamboo spout
        jx, jy = px + h * 0.062, py + h * 0.085
        cv.line([(px + h * 0.03, py - h * 0.02), (jx, jy - h * 0.04)], (90, 70, 50), 1.6)  # rope
        cv.ellipse(jx, jy, h * 0.05, h * 0.045, fill=(166, 92, 62), stroke=True, lw=2.0)
        cv.ellipse(jx, jy - h * 0.04, h * 0.028, h * 0.009, fill=(120, 62, 44), stroke=True, lw=1.6)

# ------------------------------------------------------------------ broadleaf trees

def _canopy(cv, cx, cy, rx, ry, seed, col, n=9):
    """Cloud of overlapping leaf blobs: dark mass first, lighter clumps on the upper left."""
    for i in range(n):
        a = 2 * math.pi * i / n + rnd(seed, i, -0.3, 0.3)
        r = rnd(seed, i + 20, 0.42, 0.62)
        cv.ellipse(cx + math.cos(a) * rx * 0.55, cy + math.sin(a) * ry * 0.5, rx * r, ry * r, fill=shade(col, 0.78))
    cv.ellipse(cx, cy, rx * 0.7, ry * 0.66, fill=shade(col, 0.78))
    for i in range(n - 2):
        a = 2 * math.pi * i / (n - 2) + rnd(seed, i + 40, -0.4, 0.4)
        r = rnd(seed, i + 60, 0.26, 0.40)
        cv.ellipse(cx + math.cos(a) * rx * 0.48 - rx * 0.08, cy + math.sin(a) * ry * 0.42 - ry * 0.12, rx * r, ry * r,
                   fill=shade(col, rnd(seed, i + 80, 0.95, 1.12)))


def shiuli(cv, x, y, h=260, seed=0, t=0.0, sway=1.0, col=None, flowers=True, fallen=True):
    """Shiuli (night jasmine): small crooked tree dotted with white, orange-stemmed flowers;
    fallen=True scatters blossoms on the ground under it."""
    leaf = col or (88, 136, 84)
    wind = _wind(t, seed, sway) * 3
    fork = (x + rnd(seed, 1, -0.05, 0.05) * h, y - h * 0.42)
    cv.limb([(x, y), (x + (fork[0] - x) * 0.4 + h * 0.03, y - h * 0.22), fork], h * 0.05, (128, 104, 84), lw=2.0)
    tips = [(fork[0] - h * 0.2, fork[1] - h * 0.22), (fork[0] + h * 0.04, fork[1] - h * 0.3), (fork[0] + h * 0.24, fork[1] - h * 0.16)]
    for p in tips:
        cv.limb([fork, p], h * 0.03, (128, 104, 84), lw=1.8)
    cx, cy = fork[0] + wind, fork[1] - h * 0.26
    _canopy(cv, cx, cy, h * 0.42, h * 0.33, seed, leaf, 8)
    if flowers and col is None:
        for i in range(34):
            a, r = rnd(seed, i + 100, 0, 6.283), math.sqrt(rnd(seed, i + 140))
            fx, fy = cx + math.cos(a) * r * h * 0.38, cy + math.sin(a) * r * h * 0.28
            cv.ellipse(fx, fy, h * 0.014, fill=(250, 248, 240))
            cv.ellipse(fx, fy, h * 0.005, fill=(236, 132, 50))
    if fallen and col is None:
        for i in range(16):
            fx = x + rnd(seed, i + 200, -0.5, 0.5) * h * 0.9
            fy = y + rnd(seed, i + 240, 0.0, 0.11) * h
            cv.ellipse(fx, fy, h * 0.014, h * 0.009, fill=(250, 248, 240))
            cv.ellipse(fx, fy, h * 0.005, h * 0.004, fill=(236, 132, 50))


def big_tree(cv, x, y, h=540, seed=0, t=0.0, sway=1.0, col=None, kind='mango'):
    """Large shade tree.  kind='mango' (round dense crown) or 'banyan' (wide crown with
    hanging aerial roots - the classic haunted tree)."""
    leaf = col or (LEAF_DARK if kind == 'banyan' else (84, 128, 72))
    trunk = shade(col, 0.55) if col else (104, 80, 60)
    wind = _wind(t, seed, sway) * 4
    wide = 1.35 if kind == 'banyan' else 1.0
    tw = h * (0.085 if kind == 'banyan' else 0.06)
    top = (x + rnd(seed, 1, -0.03, 0.03) * h, y - h * 0.48)
    cv.poly([(x - tw * 1.7, y), (x - tw * 0.9, y - h * 0.12), (top[0] - tw * 0.7, top[1]), (top[0] + tw * 0.7, top[1]),
             (x + tw * 0.9, y - h * 0.12), (x + tw * 1.7, y)], fill=trunk, stroke=shade(trunk, 0.55), lw=2.2)
    for i, (bx, by) in enumerate(((-0.26, -0.2), (0.02, -0.28), (0.28, -0.18))):
        cv.limb([top, (top[0] + bx * h * wide, top[1] + by * h)], tw * 0.8, trunk, stroke=shade(trunk, 0.55), lw=2.0)
    cv.line([(x - tw * 0.2, y - h * 0.05), (top[0] - tw * 0.1, top[1] + h * 0.1)], shade(trunk, 0.75), 2.0)
    cx, cy = top[0] + wind, top[1] - h * 0.2
    if kind == 'banyan' and col is None:
        for i in range(12):                                            # aerial roots behind the crown edge
            rx = cx + rnd(seed, i + 300, -0.42, 0.42) * h * wide
            length = h * rnd(seed, i + 330, 0.18, 0.5)
            cv.line([(rx, cy + h * 0.1), (rx + wind * 0.8 + rnd(seed, i + 360, -4, 4), cy + h * 0.1 + length)],
                    shade(trunk, 0.85), rnd(seed, i + 390, 1.6, 3.4))
    _canopy(cv, cx, cy, h * 0.44 * wide, h * 0.33, seed, leaf, 11)


def bush(cv, x, y, h=70, seed=0, t=0.0, sway=1.0, col=None):
    """Low rounded shrub."""
    leaf = col or (92, 136, 80)
    wind = _wind(t, seed, sway) * 1.5
    for i in range(5):
        u = i / 4 - 0.5
        r = h * rnd(seed, i, 0.42, 0.62)
        cv.ellipse(x + u * h * 1.5 + wind, y - r * 0.8, r, r * 0.95, fill=shade(leaf, rnd(seed, i + 9, 0.78, 1.08)))


def grass_tuft(cv, x, y, h=34, seed=0, t=0.0, sway=1.0, col=None, n=7):
    """A few curved blades of grass / reed / stubble."""
    leaf = col or (116, 150, 86)
    wind = _wind(t, seed, sway) * h * 0.12
    for i in range(n):
        u = i / (n - 1) - 0.5
        hh = h * rnd(seed, i, 0.55, 1.0)
        tip = (x + u * h * 1.3 + rnd(seed, i + 9, -0.15, 0.15) * h + wind, y - hh)
        bx = x + u * h * 0.5
        cv.poly([(bx - h * 0.05, y), ((bx + tip[0]) / 2 - h * 0.04, y - hh * 0.55), tip, (bx + h * 0.05, y)],
                fill=shade(leaf, rnd(seed, i + 19, 0.8, 1.1)))

# ------------------------------------------------------------------ far silhouettes

def tree_line(cv, x0, x1, y, h=90, col=(70, 100, 84), seed=0, palms=True, huts=False):
    """Flat far-away line of tree crowns standing on y, between x0 and x1 (one colour: paint it
    in a hazy tone for the horizon).  palms adds palm silhouettes, huts a few roof shapes."""
    x, i = x0 - h, 0
    while x < x1 + h:                                               # overlapping round crowns
        r = h * rnd(seed, i, 0.30, 0.56)
        top = h * rnd(seed, i + 500, 0.6, 1.0)
        cv.ellipse(x, y - top + r * 0.8, r * 1.2, r, fill=col)
        cv.ellipse(x + r * 0.8, y - top * 0.62 + r * 0.5, r * 0.9, r * 0.8, fill=col)
        x += r * rnd(seed, i + 900, 0.9, 1.6)
        i += 1
    cv.rect(x0 - h, y - h * 0.5, x1 - x0 + 2 * h, h * 0.5 + 6, fill=col)
    span = x1 - x0
    if palms:
        for k in range(max(1, int(span / 420))):
            px = x0 + span * rnd(seed, k + 900)
            ph = h * rnd(seed, k + 930, 1.5, 2.3)
            lean = rnd(seed, k + 960, -0.12, 0.12) * ph
            cv.line([(px, y), (px + lean * 0.4, y - ph * 0.5), (px + lean, y - ph)], col, max(2.0, h * 0.045), smooth=True)
            for q in range(9):
                a = math.radians(-190 + 200 * q / 8)
                cv.line([(px + lean, y - ph), (px + lean + math.cos(a) * h * 0.38, y - ph + math.sin(a) * h * 0.22 + h * 0.1)],
                        col, max(2.0, h * 0.05))
    if huts:
        for k in range(max(1, int(span / 700))):
            hx = x0 + span * rnd(seed, k + 1200)
            w = h * rnd(seed, k + 1230, 0.9, 1.3)
            c2 = mix(col, (0, 0, 0), 0.12)
            cv.rect(hx - w * 0.42, y - h * 0.34, w * 0.84, h * 0.36, fill=c2)
            cv.poly([(hx - w * 0.6, y - h * 0.3), (hx - w * 0.36, y - h * 0.62), (hx + w * 0.36, y - h * 0.62), (hx + w * 0.6, y - h * 0.3)], fill=c2)
