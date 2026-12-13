"""body.py - torso, limbs, feet, hair and cloth of a character, drawn for any body facing.

rig.solve() has already turned the skeleton (shoulders, hips and feet swap sides and overlap as the body
turns; `sk.c`, `sk.sn` = cos / sin of the facing).  This module paints it:

  * the torso is an elliptical column: its silhouette narrows toward the profile, clothing details live on
    its front (collar, buttons, pallu, lungi knot) or its back (pallu end, braid, shawl point) and slide
    round with it;
  * arms and legs are layered by depth (`sk.az`, `sk.lz`), the far ones a shade darker;
  * skirts (sari, lungi, dhuti, frock, school skirt, kurta tails) are cloth hung on the legs: the hem
    follows the knees and ankles, trails behind a walk or a turn, and pools on the floor when sitting.

Secondary motion comes in as `cloth = {'lag': (dx, dy), 'amp': a, 'ph': phase}` (see Actor.state):
lag = follow-through offset of loose ends in world units, amp = how lively the cloth is (0 at rest),
ph = swing phase.  The module is stateless.
"""
from __future__ import annotations

import math

from .gfx import Canvas, LW, clamp, lerp, shade, mix, hash01
from . import rig
from . import head as _head

STILL = {'lag': (0.0, 0.0), 'amp': 0.0, 'ph': 0.0}
SIDES = (('l', -1.0), ('r', 1.0))


def _along(a, b, u):
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def _sleeves(sp):
    if sp.sleeves:
        return sp.sleeves
    return {'sweater': 'long', 'shirt': 'half', 'kurta': 'long', 'kameez': 'half', 'blouse': 'half', 'frock': 'half',
            'vest': 'none', 'bare': 'none'}.get(sp.top, 'long')


def _cuff(cv, a, b, p, w, col, lw=None):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / n * w / 2, dx / n * w / 2
    cv.line([(p[0] - nx, p[1] - ny), (p[0] + nx, p[1] + ny)], col, LW * 1.1 if lw is None else lw, cap='butt')


def _lower_chain(pts):
    """Lower (larger y) convex envelope of points, left to right."""
    ps = sorted(set((round(p[0], 2), round(p[1], 2)) for p in pts))
    out = []
    for p in ps:
        while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) >= 0:
            out.pop()
        out.append(p)
    return out

# ------------------------------------------------------------------ arms

def _draw_arm(cv, sp, sk, k, far, held, forearm_only=False):
    d = sp.dims
    s = sk.s
    skin = sp.skin_rgb
    col = sp.top_col
    if far:
        skin, col = shade(skin, 0.86), shade(col, 0.86)
    S, E, Wr = sk.sh[k], sk.el[k], sk.wr[k]
    aw = d.arm_w * s
    sl = _sleeves(sp)
    pts = [E, Wr] if forearm_only else [S, E, Wr]
    cv.line(pts, True, aw + 2 * LW)
    cv.line(pts, skin, aw)
    if sl == 'long':
        cuff = _along(E, Wr, 0.86)
        cv.line(([E, cuff] if forearm_only else [S, E, cuff]), col, aw + 1.0, cap='butt')
        if not forearm_only:
            cv.ellipse(S[0], S[1], aw / 2 + 0.5, aw / 2 + 0.5, fill=col)
        cv.ellipse(E[0], E[1], aw / 2 + 0.5, aw / 2 + 0.5, fill=col)
        if math.hypot(Wr[0] - E[0], Wr[1] - E[1]) > aw * 0.5:
            _cuff(cv, E, Wr, cuff, aw, sp.trim_col or shade(col, 0.72))
    elif sl == 'half' and not forearm_only:
        cuff = _along(S, E, 0.62)
        cv.line([S, cuff], col, aw + 2.0, cap='butt')
        cv.ellipse(S[0], S[1], aw / 2 + 1.0, aw / 2 + 1.0, fill=col)
        if math.hypot(E[0] - S[0], E[1] - S[1]) > aw * 0.5:
            _cuff(cv, S, E, cuff, aw + 2.0, sp.trim_col or shade(col, 0.72))
    if sp.has('bangles') and sl != 'long':
        for u, c_ in ((0.80, (214, 60, 60)), (0.88, (240, 236, 226))):
            _cuff(cv, E, Wr, _along(E, Wr, u), aw + 1.5, c_, 2.4)
    # hand (+ whatever it holds).  Thumbs point toward the body from the front, forward in profile.
    ha = sk.ha[k]
    pose = sk.P['hand_' + k]
    m = (1.0 if k == 'l' else -1.0) * sk.c + sk.sn
    mirror = (1.0 if m >= 0 else -1.0) * (-1.0 if abs(rig.wrap(ha)) > 100 else 1.0)
    kw = _HAND_KW(sk, k)
    L = d.hand * s
    if held and held.get(k):
        rig.draw_hand(cv, pose, Wr, ha, L, skin, mirror, 'back', **kw)
        held[k](cv, sk, k)
        rig.draw_hand(cv, pose, Wr, ha, L, skin, mirror, 'front', **kw)
    else:
        rig.draw_hand(cv, pose, Wr, ha, L, skin, mirror, **kw)
    if sp.has('alta') and pose in ('open', 'flat', 'wave'):          # red-dyed fingertips
        tip = sk.hand_tip(k, 0.90)
        cv.ellipse(tip[0], tip[1], 0.30 * L, 0.13 * L, fill=(150, 26, 34), rot=-ha)


def _HAND_KW(sk, k):
    """Extra draw_hand arguments: back=True when the camera sees the back of the hand."""
    if not _HAND_BACK:
        return {}
    return {'back': sk.c < -0.2}


try:
    import inspect
    _HAND_BACK = 'back' in inspect.signature(rig.draw_hand).parameters
except Exception:                                                     # pragma: no cover
    _HAND_BACK = False

# ------------------------------------------------------------------ legs & feet

def _draw_foot(cv, sp, sk, k, side, far):
    d = sp.dims
    s = sk.s
    A = sk.an[k]
    skin = shade(sp.skin_rgb, 0.86) if far else sp.skin_rgb
    c, sn = sk.c, sk.sn
    a_s = abs(sn)
    L = d.foot * s
    fh = d.foot_h * s
    rot = sk.fa[k]
    pitch = sk.P['ft_' + k] * c * clamp(sk.P['plant_' + k])             # toes toward / away from the camera
    rx_ = lerp(0.36 if c >= 0 else 0.27, 0.56, a_s) * L
    ry_ = fh * 1.05 * clamp(1.0 + 0.014 * pitch, 0.75, 1.7)
    out = side * c * (1 - a_s) * 0.12 * L
    lx = sn * 0.30 * L + out
    ly = fh - ry_ + (0.10 * fh * c if c > 0 else 0.0)
    with cv.at(A[0], A[1], rot=rot):
        if sp.feet == 'shoe':
            cv.ellipse(lx, ly, rx_ * 1.05, ry_ * 1.1, fill=(52, 44, 44), stroke=True)
        else:
            cv.ellipse(lx, ly, rx_, ry_, fill=skin, stroke=True)
            if sp.feet == 'sandal':
                cv.line([(lx - rx_ * 0.95, ly + ry_ * 0.95), (lx + rx_ * 0.95, ly + ry_ * 0.95)], (60, 44, 40), LW * 1.5)
                if c > -0.3:
                    cv.line([(lx - rx_ * 0.2, ly - ry_ * 0.8), (lx + sn * rx_ * 0.4, ly + ry_ * 0.4)], (70, 50, 110), LW * 1.3)


def _hip_pts(sk):
    px, py = sk.pelvis
    return [(px - sk.thw, py), (px + sk.thw, py)]


def _draw_legs(cv, sp, sk, cl):
    d = sp.dims
    s = sk.s
    lw_ = d.leg_w * s
    skin = sp.skin_rgb
    col = sp.bottom_col
    order = sorted(SIDES, key=lambda ks: sk.lz[ks[0]])
    side_view = abs(sk.sn) > 0.3
    bt = sp.bottom
    for i, (k, side) in enumerate(order):
        far = side_view and i == 0
        pts = [sk.hip[k], sk.kn[k], sk.an[k]]
        sk_col = shade(skin, 0.86) if far else skin
        cv.line(pts, True, lw_ + 2 * LW)
        cv.line(pts, sk_col, lw_)
        _draw_foot(cv, sp, sk, k, side, far)
        c = shade(col, 0.86) if far else col
        if bt == 'halfpant':
            end = _along(sk.hip[k], sk.kn[k], 0.66)
            cv.line([sk.hip[k], end], True, lw_ + 5 + 2 * LW, cap='butt')
            cv.line([sk.hip[k], end], c, lw_ + 5, cap='butt')
            _cuff(cv, sk.hip[k], sk.kn[k], end, lw_ + 5, True)
        elif bt in ('pajama', 'salwar'):
            w = lw_ + (11 if bt == 'salwar' else 5)
            end = _along(sk.kn[k], sk.an[k], 0.90)
            cv.line([sk.hip[k], sk.kn[k], end], True, w + 2 * LW, cap='butt')
            cv.line([sk.hip[k], sk.kn[k], end], c, w, cap='butt')
            cv.ellipse(sk.kn[k][0], sk.kn[k][1], w / 2, w / 2, fill=c)
            _cuff(cv, sk.kn[k], sk.an[k], end, w, True)
    if bt in ('lungi', 'dhuti', 'sari', 'skirt'):
        _draw_skirt(cv, sp, sk, bt, col, cl)
    else:
        hp = _hip_pts(sk)
        cv.hull(hp, lw_ / 2 + 3.5, fill=col, stroke=True)
        cv.hull(hp, lw_ / 2 + 2.2, fill=col)

# ------------------------------------------------------------------ cloth hung on the legs

_HEM = {'sari': (1.0, 0.014), 'lungi': (0.80, 0.016), 'dhuti': (0.72, 0.014), 'skirt': (0.12, 0.040), 'frock': (0.06, 0.052)}


def _draw_skirt(cv, sp, sk, kind, col, cl, r=None):
    """A skirt-like garment from the hips to its hem.  The outline is the rounded hull of the hips, the
    knees and the hem points (so it follows a stride, a squat or crossed legs); loose hem points trail the
    motion (cloth lag) and sway; borders, pleats and checks are drawn inside, tied to the same points."""
    d = sp.dims
    s, H = sk.s, sk.H
    c, sn = sk.c, sk.sn
    P = sk.P
    lw_ = d.leg_w * s
    px, py = sk.pelvis
    sit = clamp((0.62 - P['pelvis']) / 0.25)                 # 0 standing .. 1 on the floor
    free = 1.0 - sit
    hem_u, fl = _HEM[kind]
    flare = fl * H
    lagx, lagy = cl['lag']
    amp, ph = cl['amp'], cl['ph']
    short = kind in ('skirt', 'frock')
    hems = {k: _along(sk.kn[k], sk.an[k], hem_u if not (short and sit > 0.5) else 0.35) for k in 'lr'}
    if not short and free > 0.0:                             # a stride pushes the cloth out, but not as far as the feet go
        mx = (hems['l'][0] + hems['r'][0]) / 2
        hy = max(hems['l'][1], hems['r'][1])
        pull = 0.38 * free * abs(sn)
        hems = {k: (lerp(p[0], mx, pull), lerp(p[1], hy, 0.6 * free)) for k, p in hems.items()}
    drop = 0.012 * H * free if kind == 'sari' else 0.0
    if r is None:
        r = lw_ / 2 + (0.012 * H if not short else 0.020 * H)
    pts = _hip_pts(sk)
    hem_pts = []
    turn = clamp(c * 3.0, -1.0, 1.0)
    for k, side in SIDES:
        if not short or sit > 0.5:
            kn = sk.kn[k]
            pts.append((kn[0] + lagx * 0.22 * free, kn[1]))
        sway = amp * 0.011 * H * math.sin(ph + (0.0 if k == 'l' else 2.1)) * free
        hem_pts.append((hems[k][0] + side * turn * flare * free + lagx * 0.9 * free + sway,
                        hems[k][1] + drop - abs(lagx) * 0.10 * free))
    lo_y = max(p[1] for p in hem_pts)
    a_s = abs(sn)
    if a_s > 0.05 and free > 0.0:                            # profile: cloth in front of the shins and trailing behind
        fx = (flare + 0.010 * H) * a_s * free
        x_lo, x_hi = min(p[0] for p in hem_pts), max(p[0] for p in hem_pts)
        fwd = 1.0 if sn > 0 else -1.0
        front_x = (x_hi if fwd > 0 else x_lo) + fwd * fx * 0.8
        back_x = (x_lo if fwd > 0 else x_hi) - fwd * fx * 1.2 + lagx * 0.5
        hem_pts += [(front_x, lo_y - 0.004 * H), (back_x, lo_y - 0.006 * H * (1 + amp))]
    if sit > 0.3 and not short:                              # sitting: the cloth pools on the floor round the hips
        fy = sk.y - r - 0.003 * H
        w_ = (sk.thw + 0.075 * H) * sit
        hem_pts += [(px - w_, fy), (px + w_, fy)]
        for k in 'lr':
            hem_pts.append((sk.an[k][0], max(sk.an[k][1], sk.kn[k][1]) + 0.012 * H))
    pts += hem_pts
    cv.hull(pts, r, fill=col, stroke=True)
    chain = _lower_chain(hem_pts)
    x0, x1 = min(p[0] for p in pts) - r, max(p[0] for p in pts) + r
    lo = max(p[1] for p in chain)
    with cv.clip_hull(pts, r):
        top_l, top_r = (px - sk.thw - r, py), (px + sk.thw + r, py)
        bot_l, bot_r = (chain[0][0] - r, chain[0][1] + r), (chain[-1][0] + r, chain[-1][1] + r)
        if kind == 'lungi':
            dk = shade(col, 0.72)
            n = max(3, int((top_r[0] - top_l[0]) / (0.05 * H)) + 1)
            for i in range(n):
                u = (i + 0.5) / n
                cv.line([_along(top_l, top_r, u), _along(bot_l, bot_r, u)], dk, 1.3, cap='butt')
            m = max(2, int((lo + r - py) / (0.05 * H)))
            for j in range(1, m + 1):
                v = j / (m + 0.4)
                a, b = _along(top_l, bot_l, v), _along(top_r, bot_r, v)
                cv.line([a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.006 * H), b], dk, 1.3, cap='butt', smooth=True)
        border = sp.border_col if kind in ('sari', 'dhuti') else (sp.trim_col if short else None)
        if border:
            bw = (0.024 if kind == 'sari' else 0.016) * H
            line = [(x0 - r, chain[0][1] + r - bw / 2)] + [(p[0], p[1] + r - bw / 2) for p in chain] + [(x1 + r, chain[-1][1] + r - bw / 2)]
            cv.line(line, border, bw, cap='butt')
            if kind == 'sari':
                cv.line([(p[0], p[1] - bw * 0.95) for p in line], mix(border, col, 0.35), 1.4, cap='butt')
        fold = shade(col, 0.80)
        if kind == 'sari':
            xm = (hems['l'][0] + hems['r'][0]) / 2
            if c > 0.15:                                      # front pleats fanning from the waist, ends swinging
                wx = px + sn * d.hd * s * 0.9
                for i, o in enumerate((-0.026, -0.004, 0.018)):
                    end = (xm + sn * flare + o * 1.9 * H * c + (lagx * 1.05 + amp * 0.008 * H * math.sin(ph + i * 0.9)) * free, lo + r)
                    cv.line([(wx + o * H * c, py + 0.02 * H), end], fold, 1.3)
                cv.line([(px - sk.thw - r, py + 0.05 * H), (hems['r'][0] + r, lerp(py, lo, 0.62))], (*fold, 0.7), 1.2)   # the wrap
            elif c < -0.15:
                for k in 'lr':
                    cv.line([(sk.hip[k][0], py + 0.05 * H), (hems[k][0] + lagx * 0.6 * free, lo + r)], (*fold, 0.8), 1.2)
            if a_s > 0.5 and free > 0.5:
                cv.line([(px, py + 0.04 * H), ((chain[0][0] + chain[-1][0]) / 2 + lagx * 0.5, lo + r)], (*fold, 0.8), 1.2)
        elif short:
            n = 4
            for i in range(n):
                u = (i + 0.5) / n
                a, b = _along(top_l, top_r, 0.25 + 0.5 * u), _along(bot_l, bot_r, u)
                cv.line([_along(a, b, 0.25), b], (*fold, 0.75), 1.2)
    if kind == 'lungi' and c > -0.2:                          # the tucked knot at the waist
        cv.ellipse(px + 0.02 * H * c + sn * d.hd * s, py - 0.012 * H, 0.022 * H, 0.016 * H, fill=shade(col, 0.85), stroke=True, lw=LW * 0.7)
    if kind == 'dhuti' and c > 0.1 and sit < 0.5:             # kochano: the pleated fall down the front
        wx = px + sn * d.hd * s
        kny = (sk.kn['l'][1] + sk.kn['r'][1]) / 2
        sw_ = lagx * 0.6 + amp * 0.008 * H * math.sin(ph)
        w_ = 0.030 * H * max(c, 0.3)
        cv.blob([(wx - w_ * 0.5, py - 0.01 * H), (wx + w_ * 0.5, py - 0.01 * H), (wx + w_ + sw_, kny - 0.02 * H),
                 (wx + w_ * 0.4 + sw_, kny + 0.035 * H), (wx - w_ * 0.2 + sw_, kny + 0.005 * H), (wx - w_ + sw_, kny + 0.03 * H)],
                fill=shade(col, 1.04), stroke=True, lw=LW * 0.8)
        cv.line([(wx, py + 0.01 * H), (wx + sw_, kny)], shade(col, 0.80), 1.2)

# ------------------------------------------------------------------ torso

def _torso_pts(sk):
    C = sk.chest
    ax, ay = sk.ax
    up = sk.P['shrug'] * 0.035 * sk.H
    fx = sk.sn * 0.006 * sk.H
    tw = sk.tw
    px, py = sk.pelvis
    return [(C[0] + fx - ax * tw, C[1] - ay * tw - up), (C[0] + fx + ax * tw, C[1] + ay * tw - up),
            (px + sk.thw, py), (px - sk.thw, py)]


def _tpt(sk, u, v, back=False):
    """Point on the torso's front (or back) surface: u -1..1 across the shoulders (`_l` side .. `_r` side),
    v 0 (shoulder line) .. 1 (hip line).  The surface turns with the body, so details squeeze toward the
    profile edge and swap sides in the back view."""
    d = sk.spec.dims
    s = sk.s
    c, sn = sk.c, sk.sn
    C = sk.chest
    ax, ay = sk.ax
    up = sk.P['shrug'] * 0.035 * sk.H
    f = -0.9 if back else 0.9
    top = (C[0] + ax * u * d.sw * s * c + f * sn * d.sd * s, C[1] + ay * u * d.sw * s * c - up)
    bot = (sk.pelvis[0] + u * d.hw * s * c + f * sn * d.hd * s, sk.pelvis[1])
    return _along(top, bot, v)


def _draw_torso(cv, sp, sk, cl):
    d = sp.dims
    s = sk.s
    H = sk.H
    r = d.tr * s
    c, sn = sk.c, sk.sn
    col = sp.top_col
    skin = sp.skin_rgb
    trim = sp.trim_col or shade(col, 0.72)
    pts = _torso_pts(sk)
    standing = sk.P['pelvis'] > 0.6
    lagx = cl['lag'][0]
    if sp.top in ('kurta', 'kameez', 'jacket') and standing:
        ext = 0.15 * H if sp.top == 'kurta' else 0.22 * H if sp.top == 'kameez' else 0.07 * H
        sw_ = lagx * 0.7 + cl['amp'] * 0.006 * H * math.sin(cl['ph'])
        hp = _hip_pts(sk)
        tail = [hp[0], hp[1], (hp[1][0] + 0.012 * H + sw_, hp[1][1] + ext), (hp[0][0] - 0.012 * H + sw_, hp[0][1] + ext)]
        cv.hull(tail, r, fill=col, stroke=True)
        if abs(sn) > 0.4:                                     # side slit
            cv.line([(sk.pelvis[0] + sw_ * 0.5, sk.pelvis[1] + ext * 0.45), (sk.pelvis[0] + sw_, sk.pelvis[1] + ext + r)], shade(col, 0.74), 1.3)
    if sp.top == 'frock':
        _draw_skirt(cv, sp, sk, 'frock', col, cl, r=r)
    fill = skin if sp.top == 'bare' else col
    cv.hull(pts, r, fill=fill, stroke=True)
    nk = sk.neck
    with cv.clip_hull(pts, r):
        if c > 0.06:
            _torso_front(cv, sp, sk, H, r, c, sn, col, skin, trim, nk)
        elif c < -0.06:
            _torso_back(cv, sp, sk, H, r, c, sn, col, skin, trim, nk)
        if abs(sn) > 0.5 and sp.top == 'sweater':             # hem rib seen from the side
            a, b = pts[3], pts[2]
            cv.line([(a[0] - r, a[1] - 0.012 * H), (b[0] + r, b[1] - 0.012 * H)], (*trim, clamp((abs(sn) - 0.5) * 3)), 0.02 * H, cap='butt')
        if sp.pallu:
            _pallu_wrap(cv, sp, sk, H, r)
    cv.hull(pts, r, stroke=True)
    if sp.has('weed'):
        for i in range(4):
            a = _tpt(sk, -1.1 + 0.7 * i, -0.25, back=c < 0)
            ln = (0.10 + 0.10 * hash01(i, sp.seed + 21)) * H
            cv.line([a, (a[0] + 0.02 * H, a[1] + ln * 0.5), (a[0] - 0.012 * H, a[1] + ln)], (58, 104, 66), 0.014 * H, smooth=True)


def _pallu_wrap(cv, sp, sk, H, r):
    """The sari end wrapped round the torso column: it comes round the `_l` hip, crosses the chest
    diagonally and goes up over the `_r` shoulder (its loose end is _draw_pallu_end).  Drawn as bands of the
    column's surface between the diagonal edge and the shoulder, whatever part of them faces the camera -
    so the drape is right from the front, from either side and from behind."""
    d = sp.dims
    s = sk.s
    c, sn = sk.c, sk.sn
    C = sk.chest
    ax, ay = sk.ax
    up = sk.P['shrug'] * 0.035 * H
    px, py = sk.pelvis
    col = sp.bottom_col
    border = sp.border_col or shade(col, 0.7)
    Rw0, Rd0 = d.sw * s + r, d.sd * s + r
    Rw1, Rd1 = d.hw * s + r, d.hd * s + r
    phi_c = math.degrees(math.atan2(-(Rw0 + Rw1) * sn, (Rd0 + Rd1) * c))      # the azimuth that faces the camera
    PHI_MAX = 104.0

    def at(phi, v):
        f = math.radians(phi)
        sf, cf = math.sin(f), math.cos(f)
        x0 = C[0] + ax * Rw0 * sf * c + Rd0 * cf * sn
        y0 = C[1] + ay * Rw0 * sf * c - up
        x1 = px + Rw1 * sf * c + Rd1 * cf * sn
        return (x0 + (x1 - x0) * v, y0 + (py - y0) * v)

    rows, edge = [], []
    n = 13
    for i in range(n + 1):
        v = -0.75 + 2.35 * i / n
        u = min(1.0, -1.0 - 2.31 * (v - 0.42))                 # upper edge: from under the `_l` arm up to the `_r` shoulder
        phi_d = math.degrees(math.asin(u)) if u > -1.0 else -104.0
        on_edge = -1.0 < u < 1.0
        lo_, hi_ = phi_d, PHI_MAX
        seg = None
        for k in (-360.0, 0.0, 360.0):                        # intersect with the half of the column we can see
            a, b = max(lo_, phi_c - 90.0 + k), min(hi_, phi_c + 90.0 + k)
            if b > a:
                seg = (a, b)
                break
        if seg is None:
            rows.append(None)
            continue
        rows.append((at(seg[0], v), at(seg[1], v)))
        if on_edge and abs(seg[0] - phi_d) < 1e-6:
            edge.append(at(phi_d, v))
    for i in range(n):
        a, b = rows[i], rows[i + 1]
        if a is None or b is None:
            continue
        cv.poly([(a[0][0], a[0][1] - 0.6), (a[1][0], a[1][1] - 0.6), (b[1][0], b[1][1] + 0.6), (b[0][0], b[0][1] + 0.6)], fill=col)
    if len(edge) >= 2:
        cv.line(edge, border, 0.022 * H, cap='butt')
        cv.line([(x + 0.03 * H * max(c, 0.2), y + 0.012 * H) for x, y in edge], shade(col, 0.86), 1.3)


def _torso_front(cv, sp, sk, H, r, c, sn, col, skin, trim, nk):
    nx = nk[0] + sn * sp.dims.sd * sk.s * 0.6
    kx = max(c, 0.25)
    if sp.top == 'sweater':
        a, b = _tpt(sk, -2.4, 0.90), _tpt(sk, 2.4, 0.90)
        cv.line([a, b], trim, 0.02 * H, cap='butt')
        cv.arc(nx, nk[1] - 0.2 * r, 0.050 * H * kx, 0.030 * H, 0, 180, trim, 0.016 * H)
    elif sp.top in ('shirt', 'kurta', 'kameez'):
        a, b = _tpt(sk, 0, -0.15), _tpt(sk, 0, 0.55 if sp.top != 'shirt' else 1.3)
        cv.line([a, b], trim, 1.6)
        for v in (0.12, 0.34):
            p = _tpt(sk, 0.10, v)
            cv.ellipse(p[0], p[1], 0.007 * H, 0.007 * H, fill=trim)
        cv.poly([(nx - 0.035 * H * kx, nk[1] - 0.4 * r), (nx + 0.035 * H * kx, nk[1] - 0.4 * r), (nx, nk[1] + 0.035 * H)], fill=skin)
    elif sp.top == 'jacket':                                  # zip, stand-up collar, two slanted pockets
        a, b = _tpt(sk, 0, -0.2), _tpt(sk, 0, 1.6)
        cv.line([a, b], shade(col, 0.6), 2.2)
        cv.line([(a[0] + 1.6, a[1]), (b[0] + 1.6, b[1])], shade(col, 1.25), 1.0)
        cv.arc(nx, nk[1] - 0.2 * r, 0.058 * H * kx, 0.036 * H, 0, 180, trim, 0.026 * H)
        for sg in (-1, 1):
            p, q = _tpt(sk, sg * 1.5, 0.72), _tpt(sk, sg * 0.9, 0.95)
            cv.line([p, q], shade(col, 0.7), 1.6)
    elif sp.top == 'vest':
        cv.ellipse(nx, nk[1] - 0.1 * r, 0.050 * H * kx, 0.050 * H, fill=skin, stroke=True, lw=LW * 0.7)
        for k in ('l', 'r'):
            S = sk.sh[k]
            cv.ellipse(S[0], S[1] + 0.02 * H, 0.030 * H * kx, 0.055 * H, fill=skin)
    elif sp.top == 'frock':
        cv.arc(nx, nk[1] - 0.25 * r, 0.048 * H * kx, 0.030 * H, 0, 180, trim, 0.014 * H)
        for i in range(7):
            p = _tpt(sk, -0.8 + 1.6 * hash01(i, sp.seed + 2), 0.15 + 0.9 * hash01(i, sp.seed + 9))
            cv.ellipse(p[0], p[1], 0.007 * H, 0.007 * H, fill=trim)
    elif sp.top == 'blouse':
        cv.arc(nx, nk[1] - 0.25 * r, 0.050 * H * kx, 0.034 * H, 0, 180, skin, 0.03 * H)
    if sp.orna:
        cv.line([_tpt(sk, -1.2, -0.3), _tpt(sk, 0, 0.42), _tpt(sk, 1.2, -0.3)], sp.orna, 0.045 * H, smooth=True)


def _torso_back(cv, sp, sk, H, r, c, sn, col, skin, trim, nk):
    nx = nk[0] - sn * sp.dims.sd * sk.s * 0.6
    kx = max(-c, 0.25)
    B = lambda u, v: _tpt(sk, u, v, back=True)
    if sp.top == 'sweater':
        cv.line([B(-2.4, 0.90), B(2.4, 0.90)], trim, 0.02 * H, cap='butt')
        cv.arc(nx, nk[1] - 0.42 * r, 0.046 * H * kx, 0.018 * H, 0, 180, trim, 0.014 * H)
    elif sp.top in ('shirt', 'kurta', 'kameez'):
        cv.line([B(-1.6, 0.16), B(0, 0.22), B(1.6, 0.16)], shade(col, 0.80), 1.4, smooth=True)      # yoke seam
        cv.arc(nx, nk[1] - 0.42 * r, 0.044 * H * kx, 0.016 * H, 0, 180, trim, 0.012 * H)
    elif sp.top == 'vest':
        cv.ellipse(nx, nk[1] - 0.25 * r, 0.046 * H * kx, 0.036 * H, fill=skin, stroke=True, lw=LW * 0.7)
        for k in ('l', 'r'):
            S = sk.sh[k]
            cv.ellipse(S[0], S[1] + 0.02 * H, 0.030 * H * kx, 0.055 * H, fill=skin)
    elif sp.top == 'frock':
        cv.arc(nx, nk[1] - 0.42 * r, 0.044 * H * kx, 0.016 * H, 0, 180, trim, 0.012 * H)
        cv.line([B(0, -0.1), B(0, 0.55)], shade(col, 0.78), 1.3)                                     # back buttons
        for v in (0.1, 0.3):
            p = B(0, v)
            cv.ellipse(p[0], p[1], 0.006 * H, 0.006 * H, fill=trim)
        a, b = B(-0.5, 0.86), B(0.5, 0.86)                                                            # sash bow
        cv.line([a, b], trim, 0.014 * H)
    elif sp.top == 'blouse':
        cv.ellipse(nx, nk[1] + 0.012 * H, 0.050 * H * kx, 0.040 * H, fill=skin)                      # low back
        if not sp.pallu:
            cv.line([B(-2.4, 0.62), B(2.4, 0.62)], shade(col, 0.78), 1.4)
        mid = B(0, 0.80)
        cv.ellipse(mid[0], mid[1], sk.thw * 0.9 + r, 0.05 * H, fill=skin)                            # waist between blouse and sari
    if sp.orna:
        cv.line([B(-1.3, -0.35), B(-1.0, 0.5)], sp.orna, 0.04 * H)
        cv.line([B(1.3, -0.35), B(1.0, 0.5)], sp.orna, 0.04 * H)


def _draw_pallu_end(cv, sp, sk, cl):
    """The loose end of the sari (anchal) hanging down the back from the `_r` shoulder: a swinging panel
    with the border along its lower edge.  Drawn behind the body from the front, over it from behind."""
    H = sk.H
    c, sn = sk.c, sk.sn
    S = sk.sh['r']
    lagx, lagy = cl['lag']
    sw_ = lagx * 1.2 + cl['amp'] * 0.012 * H * math.sin(cl['ph'] + 1.0)
    col = sp.bottom_col
    border = sp.border_col or shade(col, 0.7)
    d = sp.dims
    bx = S[0] - sn * d.sd * sk.s * 1.1 - 0.012 * H * c                # hangs off the back of the shoulder
    w = 0.050 * H * (0.55 + 0.45 * abs(c))
    ln = 0.33 * H if c < 0 else 0.29 * H
    top_l, top_r = (bx - w, S[1] - 0.022 * H), (bx + w, S[1] - 0.022 * H)
    bot_l, bot_r = (bx - w * 1.25 + sw_, S[1] + ln - abs(lagx) * 0.12), (bx + w * 1.25 + sw_, S[1] + ln + 0.014 * H - abs(lagx) * 0.12)
    mid_l, mid_r = (bx - w * 1.1 + sw_ * 0.4, S[1] + ln * 0.5), (bx + w * 1.1 + sw_ * 0.4, S[1] + ln * 0.5)
    pts = [top_l, top_r, mid_r, bot_r, bot_l, mid_l]
    cv.blob(pts, fill=col, stroke=True)
    with cv.clip(pts, smooth=True):
        bw = 0.024 * H
        cv.line([(bot_l[0] - w, bot_l[1] - bw * 0.5), (bot_r[0] + w, bot_r[1] - bw * 0.5)], border, bw, cap='butt')
        cv.line([(bot_l[0] - w, bot_l[1] - bw * 1.45), (bot_r[0] + w, bot_r[1] - bw * 1.45)], mix(border, col, 0.35), 1.4, cap='butt')
        cv.line([(bx - w * 0.2, S[1]), (bx - w * 0.3 + sw_ * 0.8, S[1] + ln - bw * 1.6)], shade(col, 0.84), 1.2)
        cv.line([(bx + w * 0.45, S[1]), (bx + w * 0.5 + sw_ * 0.8, S[1] + ln - bw * 1.6)], shade(col, 0.84), 1.2)


def _draw_shawl(cv, sp, sk, cl):
    """Shawl / chador wrapped round the shoulders, one end thrown over the `_r` shoulder."""
    d = sp.dims
    s = sk.s
    H = sk.H
    c, sn = sk.c, sk.sn
    col = sp.shawl
    r = d.tr * s + 0.012 * H
    T = _torso_pts(sk)
    lagx = cl['lag'][0]
    sway = lagx * 0.5 + cl['amp'] * 0.007 * H * math.sin(cl['ph'] + 0.6)
    lo_l, lo_r = _along(T[0], T[3], 0.66), _along(T[1], T[2], 0.66)
    pts = [(T[0][0], T[0][1] - 0.004 * H), (T[1][0], T[1][1] - 0.004 * H), (lo_l[0] + sway * 0.5, lo_l[1]), (lo_r[0] + sway * 0.5, lo_r[1])]
    tucked = sk.P.get('tucked', 0.0) > 0.5
    if tucked:                                             # both arms inside: the cloth hangs to the hips, elbows make the bulge
        lo_l, lo_r = _along(T[0], T[3], 0.94), _along(T[1], T[2], 0.94)
        pts[2], pts[3] = (lo_l[0] + sway * 0.5, lo_l[1]), (lo_r[0] + sway * 0.5, lo_r[1])
    for k in ('l', 'r'):                                   # drape over the upper arms, but never follow a raised arm upwards
        e = _along(sk.sh[k], sk.el[k], 1.04 if tucked else 0.72)
        if e[1] > sk.sh[k][1] + 0.02 * H:
            pts.append(e)
        if tucked:
            pts.append(sk.wr[k])
    if c < -0.1:                                           # the point hanging down the back
        pts.append((sk.pelvis[0] + sway * 1.4, sk.pelvis[1] - 0.02 * H * (1 + c)))
    cv.hull(pts, r, fill=col, stroke=True)
    with cv.clip_hull(pts, r):
        if c > 0.1:
            a, b = _tpt(sk, 1.9, -0.55), _tpt(sk, -0.55, 1.2)
            b = (b[0] + sway, b[1])
            cv.line([a, b], shade(col, 0.74), 0.014 * H)
            cv.line([(a[0] - 0.035 * H * c, a[1]), (b[0] - 0.035 * H * c, b[1])], shade(col, 0.86), 1.4)
        elif c < -0.1:
            a, b = _tpt(sk, 1.5, -0.4, True), (sk.pelvis[0] + sway * 1.4, sk.pelvis[1])
            cv.line([a, b], shade(col, 0.80), 1.4)
            cv.line([_tpt(sk, -1.5, -0.4, True), b], shade(col, 0.80), 1.4)
            yb = sk.pelvis[1] - 0.02 * H * (1 + c) + r
            for i in range(-3, 4):                         # fringe
                cv.line([(b[0] + i * 0.012 * H, yb - 0.03 * H), (b[0] + i * 0.013 * H, yb)], shade(col, 0.70), 1.2)
        else:
            cv.line([(sk.chest[0] + sn * 0.02 * H, T[0][1]), (sk.chest[0] + sn * 0.03 * H + sway, lo_l[1] + r)], shade(col, 0.78), 1.4)
    if c > -0.3:
        cv.ellipse(sk.neck[0] + sn * 0.012 * H, sk.neck[1] - 0.012 * H, 0.060 * H * max(abs(c), 0.55), 0.030 * H, fill=shade(col, 0.88), stroke=True, lw=LW * 0.8)

# ------------------------------------------------------------------ hair behind / over the body

def _hair_drape(cv, sp, sk, lag, over):
    """Hair or veil that hangs below the head: long hair, the sari veil's drape, pigtails, a front-view bun.
    Called twice: over=False before the body (head seen from the front), over=True after the torso
    (head seen from behind, when it lies on the back)."""
    rx, ry = sk.rx, sk.ry
    hair = sp.hair_col
    hx, hy = sk.head
    hc, hs = _head._cs(sk.yaw)
    behind_view = hc < 0.0
    if over != behind_view:
        if not over and sp.hair == 'pigtails' and sp.ghomta <= 0:
            pass                                             # pigtails are always drawn before the head
        else:
            return
    back = -hs                                                # screen direction of the back of the head
    H = sk.H
    if sp.ghomta > 0:
        col = sp.bottom_col
        border = sp.border_col or shade(col, 0.7)
        w = 1.14 - 0.10 * abs(hs)
        sx = back * 0.22 * rx
        shl = min(sk.sh['l'][0], sk.sh['r'][0]) - 0.02 * H
        shr = max(sk.sh['l'][0], sk.sh['r'][0]) + 0.02 * H
        shy = max(sk.sh['l'][1], sk.sh['r'][1]) + 0.05 * H
        if not over:
            cv.blob([(hx - w * rx + sx, hy - 0.3 * ry), (hx + sx * 0.4, hy - 1.16 * ry), (hx + w * rx + sx, hy - 0.3 * ry),
                     (max(shr, hx + 0.9 * rx) + sx + lag[0] * 0.3, shy), (hx + sx + lag[0] * 0.4, sk.chest[1] + 0.02 * H),
                     (min(shl, hx - 0.9 * rx) + sx + lag[0] * 0.3, shy)], fill=col, stroke=True)
        else:                                                 # down the back to below the shoulder blades
            lo = lerp(sk.chest[1], sk.pelvis[1], 0.42)
            pts = [(hx - w * rx, hy - 0.3 * ry), (hx, hy - 1.16 * ry), (hx + w * rx, hy - 0.3 * ry),
                   (max(shr, hx + 0.9 * rx) + lag[0] * 0.5, lo - 0.02 * H), (hx + lag[0] * 0.7, lo + 0.03 * H),
                   (min(shl, hx - 0.9 * rx) + lag[0] * 0.5, lo - 0.02 * H)]
            cv.blob(pts, fill=col, stroke=True)
            with cv.clip(pts, smooth=True):
                bw = 0.022 * H
                cv.line([(pts[5][0] - bw, lo - 0.02 * H - bw * 0.2), (pts[4][0], lo + 0.03 * H - bw * 0.7), (pts[3][0] + bw, lo - 0.02 * H - bw * 0.2)],
                        border, bw, smooth=True, cap='butt')
                cv.line([(hx - 0.3 * rx, hy + 0.9 * ry), (hx - 0.4 * rx + lag[0] * 0.5, lo - 0.03 * H)], shade(col, 0.85), 1.2)
                cv.line([(hx + 0.35 * rx, hy + 0.9 * ry), (hx + 0.45 * rx + lag[0] * 0.5, lo - 0.03 * H)], shade(col, 0.85), 1.2)
        return
    if sp.hair in ('long', 'wet'):
        ln = (1.5 if sp.hair == 'long' else 1.15) * ry
        w = 1.08 - 0.22 * abs(hs)
        sx = back * 0.38 * rx
        cv.blob([(hx - w * rx + sx, hy - 0.2 * ry), (hx + sx * 0.3, hy - 1.05 * ry), (hx + w * rx + sx, hy - 0.2 * ry),
                 (hx + w * 0.93 * rx + sx + lag[0] * 0.6, hy + ln + lag[1] * 0.4), (hx + sx + lag[0], hy + ln * 1.12 + lag[1] * 0.4),
                 (hx - w * 0.93 * rx + sx + lag[0] * 0.6, hy + ln + lag[1] * 0.4)], fill=hair, stroke=True)
        if over:
            for o in (-0.4, 0.0, 0.42):
                cv.line([(hx + o * rx, hy + 0.7 * ry), (hx + o * rx * 0.9 + lag[0] * 0.7, hy + ln * 0.98)], shade(hair, 1.7), 1.2)
    elif sp.hair == 'bun' and not over:
        bx, by = _head.bun_pos(rx, ry, hc, hs)
        cv.ellipse(hx + bx, hy + by, 0.44 * rx, 0.42 * ry, fill=hair, stroke=True)
    elif sp.hair == 'pigtails' and not over:
        for side in (-1, 1):
            bx = hx + side * rx * 1.02 * hc - hs * 0.25 * rx
            by = hy + 0.10 * ry
            end = (bx + side * 0.16 * rx * hc + lag[0], by + 0.95 * ry + lag[1] * 0.4)
            cv.limb([(bx, by), ((bx + end[0]) / 2 + side * 0.10 * rx * hc, (by + end[1]) / 2), end], 0.34 * rx, hair)
            cv.ellipse(bx, by, 0.13 * rx, 0.13 * rx, fill=(206, 52, 52), stroke=True, lw=LW * 0.7)


def _veil_locks(cv, sp, sk, lag):
    """Loose black hair escaping from under a low veil, down over the chest (the bride ghost)."""
    hc, hs = _head._cs(sk.yaw)
    if hc < -0.3:
        return
    rx, ry = sk.rx, sk.ry
    hx, hy = sk.head
    hair = sp.hair_col
    lo = lerp(sk.chest[1], sk.pelvis[1], 0.50)
    for i, side in enumerate((-1, 1)):
        if -side * hs < -0.5:                                  # the far side is hidden in profile
            continue
        x0 = hx + (side * 0.66 * hc + 0.30 * hs) * rx
        w = (0.20 - 0.04 * i) * rx
        end = (x0 + side * 0.10 * rx * hc + lag[0] * 0.8, lo - i * 0.03 * sk.H + lag[1] * 0.3)
        pts = [(x0, hy + 0.45 * ry), (x0 + side * 0.10 * rx, hy + 1.15 * ry), (x0 - side * 0.04 * rx + lag[0] * 0.3, (hy + 1.15 * ry + end[1]) / 2), end]
        cv.line(pts, True, w + 2 * LW, smooth=True)
        cv.line(pts, hair, w, smooth=True)
        cv.line([(p[0] + side * w * 0.9, p[1] + 0.2 * ry) for p in pts[1:]] + [(end[0] + side * w * 0.4, end[1] + 0.35 * ry)], hair, w * 0.35, smooth=True)


def _braid_base(sk):
    """Where the braid leaves the head (head-relative x in radii, depth): it is worn forward over the `_l`
    shoulder, so it shows from the front and from that side, and hangs down the back otherwise."""
    hc, hs = _head._cs(sk.yaw)
    front_x, front_z = -0.80 * hc + 0.10 * hs, 0.80 * hs + 0.10 * hc
    return hc, hs, front_x, front_z


def _braid(cv, sp, sk, lag):
    rx, ry = sk.rx, sk.ry
    hair = sp.hair_col
    hx, hy = sk.head
    hc, hs, fx, fz = _braid_base(sk)
    down_back = hc < -0.15 or fz < -0.35                       # seen from behind / from the other side
    if down_back:
        base = (hx - hs * 0.45 * rx, hy + 0.55 * ry)
        side = -1.0 if hs >= 0 else 1.0
    else:
        base = (hx + fx * rx, hy + 0.55 * ry)
        side = -1.0 if fx <= 0 else 1.0
    n = 5
    seg = 0.36 * ry * (1.12 if down_back else 1.0)
    pts = [base]
    for i in range(1, n + 1):
        u = i / n
        pts.append((base[0] + side * 0.10 * rx * math.sin(u * 2.0) * (0.3 if down_back else 1.0) + lag[0] * u * u, base[1] + seg * i + lag[1] * 0.3 * u))
    cv.limb(pts, 0.30 * rx, hair)
    for i in range(1, n):
        p = pts[i]
        cv.line([(p[0] - 0.13 * rx, p[1] - 0.05 * ry), (p[0] + 0.13 * rx, p[1] + 0.05 * ry)], shade(hair, 1.9), 1.3)
    e = pts[-1]
    cv.ellipse(e[0], e[1], 0.15 * rx, 0.12 * rx, fill=(206, 52, 52) if sp.has('ribbons') else shade(hair, 1.5), stroke=True, lw=LW * 0.7)
    cv.blob([(e[0] - 0.12 * rx, e[1] + 0.05 * ry), (e[0] + 0.12 * rx, e[1] + 0.05 * ry), (e[0] + 0.06 * rx + lag[0] * 0.2, e[1] + 0.34 * ry), (e[0] - 0.06 * rx + lag[0] * 0.2, e[1] + 0.34 * ry)],
            fill=hair, stroke=True, lw=LW * 0.7)

# ------------------------------------------------------------------ whole character

def draw_character(cv: Canvas, spec, sk, face=None, layer: str = 'all', held: dict | None = None, lag=(0.0, 0.0), cloth=None):
    """Paint one character.
    layer: 'all' | 'body' (everything except front arms/hands) | 'hands' (front arms' forearms + hands only,
           used for hands gripping a quilt edge drawn over the body).
    held:  {'l': fn(cv, skel, side), 'r': ...} painters for objects in the hands (drawn inside the grip).
    lag:   follow-through offset for loose hair ends (world units).
    cloth: {'lag': (dx, dy), 'amp': a, 'ph': phase} secondary motion of skirts, sari ends and shawls."""
    f = face or rig.Face()
    P = sk.P
    cl = cloth or sk.cloth or STILL
    old_ol, old_sil = cv.outline, cv.sil
    if spec.outline:
        cv.outline = spec.outline
    if spec.flat is not None and cv.sil is None:
        cv.sil = spec.flat
    try:
        c, sn = sk.c, sk.sn
        side_view = abs(sn) > 0.3
        back = [k for k in ('l', 'r') if sk.az[k] < -1e-6]
        back.sort(key=lambda k: sk.az[k])
        front = sorted((k for k in ('l', 'r') if k not in back), key=lambda k: sk.az[k])
        far = min(('l', 'r'), key=lambda k: sk.az[k]) if side_view else None
        if layer == 'hands':
            for k in front:
                _draw_arm(cv, spec, sk, k, False, held, forearm_only=True)
            return
        _hair_drape(cv, spec, sk, lag, over=False)
        pallu_end = spec.pallu and P['pelvis'] > 0.45
        if pallu_end and c >= 0.0:
            _draw_pallu_end(cv, spec, sk, cl)
        braid = spec.hair == 'braid' and spec.ghomta <= 0
        braid_first = braid and _braid_base(sk)[3] < -0.35 and _head._cs(sk.yaw)[0] >= -0.15
        if braid_first:                                           # on the far side of the neck
            _braid(cv, spec, sk, lag)
        for k in back:
            _draw_arm(cv, spec, sk, k, k == far, held)
        if not P['legs_front']:
            _draw_legs(cv, spec, sk, cl)
        _draw_torso(cv, spec, sk, cl)
        if P['legs_front']:
            _draw_legs(cv, spec, sk, cl)
        if pallu_end and c < 0.0:
            _draw_pallu_end(cv, spec, sk, cl)
        # neck
        nw = 0.058 * sk.H * (0.7 + 0.3 * spec.build)
        ncol = spec.cap_col if (spec.has('monkey_cap') or spec.has('hood')) else spec.skin_rgb
        cv.limb([sk.neck, _along(sk.neck, sk.head, 0.75)], nw, ncol)
        if spec.has('muffler'):
            mc = spec.trim_col or (176, 60, 52)
            H = sk.H
            cv.limb([(sk.neck[0] - 0.045 * H * max(abs(c), 0.6), sk.neck[1] - 0.012 * H), (sk.neck[0] + 0.045 * H * max(abs(c), 0.6), sk.neck[1] - 0.012 * H)], 0.036 * H, mc)
            ex = sk.neck[0] + (0.03 * c - 0.02 * sn) * H
            cv.limb([(ex, sk.neck[1]), (ex + 0.01 * H + lag[0] * 0.4, sk.neck[1] + 0.11 * H)], 0.034 * H, mc)
        _hair_drape(cv, spec, sk, lag, over=True)
        if spec.ghomta > 0.6 and spec.hair in ('long', 'wet'):
            _veil_locks(cv, spec, sk, lag)
        if braid and not braid_first:
            _braid(cv, spec, sk, lag)
        _head.draw_head(cv, spec, sk, f)
        if spec.has('weed'):
            hx, hy = sk.head
            for i in range(3):
                x0 = hx + (i - 1) * 0.5 * sk.rx
                cv.line([(x0, hy - 0.95 * sk.ry), (x0 + 0.1 * sk.rx, hy - 0.3 * sk.ry), (x0 - 0.08 * sk.rx, hy + (0.2 + 0.3 * hash01(i, spec.seed)) * sk.ry)],
                        (58, 104, 66), 0.07 * sk.rx, smooth=True)
        if layer == 'body':
            if spec.shawl:
                _draw_shawl(cv, spec, sk, cl)
            return
        for k in front:
            _draw_arm(cv, spec, sk, k, k == far, held)
        if spec.shawl:
            _draw_shawl(cv, spec, sk, cl)
            if P.get('tucked', 0.0) <= 0.5:
                for k in front:
                    _draw_arm(cv, spec, sk, k, k == far, held, forearm_only=True)
        if spec.has('drip'):
            for i in range(5):
                ph = (f.t * (0.55 + 0.2 * hash01(i, spec.seed)) + hash01(i, spec.seed + 7)) % 1.0
                src = (sk.wr['l'], sk.wr['r'], sk.hip['l'], sk.hip['r'], sk.sh['l'])[i]
                yy = src[1] + ph * ph * 0.30 * sk.H
                if yy < sk.y:
                    cv.ellipse(src[0], yy, 0.006 * sk.H, 0.012 * sk.H, fill=(170, 210, 230))
    finally:
        cv.outline, cv.sil = old_ol, old_sil
