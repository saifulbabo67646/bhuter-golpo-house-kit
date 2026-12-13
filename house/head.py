"""head.py - the head, drawn for any yaw: front, three-quarter, profile, back and everything between.

The head is modelled as a ball with a flatter face plane.  A feature that sits `a` head-radii to the side of
the face's centre line and `F` radii in front of the head's axis lands at

    x = a * cos(psi) + F * sin(psi)          psi = yaw * 90 deg  (yaw 0 front, 1 profile, 2 back)

so eyes, brows, mouth, glasses and hairline slide across the skull, squeeze and disappear behind the far
edge as the head turns; the silhouette grows a jaw, a nose and a visible ear toward the profile, and the
back view is all hair (or veil / cap) with both ears peeking out.  Everything is a continuous function of
yaw, so a head turn is an in-between-free animation.

Used by rig.draw_character; `eye_geo` / `feature_point` are also used for glows and gaze targets.
"""
from __future__ import annotations

import math

from .gfx import Canvas, LW, clamp, lerp, shade, mix, hash01, vnoise

F_EYE, A_EYE = 0.68, 0.40          # eyes: forward distance and half-spacing (head radii)
F_MOUTH, F_CORNER, A_MOUTH = 0.93, 0.62, 0.25
MASK = 64.0                        # half-angle of the face (hairline to hairline) from the front, degrees;
MASK_SIDE = 22.0                   # ... it opens up toward the profile so the face keeps its share of the head
LIP = (150, 62, 60)


def _cs(yaw):
    r = yaw * math.pi / 2
    return math.cos(r), math.sin(r)


def feature_point(sk, name):
    """Head-local (x, y) of 'eyes' | 'mouth' (centre of the visible face) for Skel.point()."""
    c, s = _cs(sk.yaw)
    if name == 'eyes':
        return (F_EYE * s * sk.rx, (0.10 + 0.16 * sk.P['nod']) * sk.ry)
    return (0.84 * s * sk.rx, (0.56 + 0.14 * sk.P['nod']) * sk.ry)


def eye_geo(sk):
    """[(side, x, y, k)] in head-local units: k = horizontal squeeze 0..1 of that eye (0 = hidden)."""
    c, s = _cs(sk.yaw)
    psi = sk.yaw * 90.0
    ey = (0.10 + 0.16 * sk.P['nod']) * sk.ry
    out = []
    for side in (-1, 1):
        beta = math.radians(psi + side * 24.0)
        cb = math.cos(beta)
        k = (cb ** 0.8) / 0.93 if cb > 0 else 0.0
        out.append((side, (F_EYE * s + side * A_EYE * c) * sk.rx, ey, min(1.0, k)))
    return out


def eye_points(sk):
    """World positions of both eyes [(x, y, visible 0..1)], for glows."""
    return [(*sk.local_to_world(x, y), clamp((k - 0.10) / 0.3)) for _, x, y, k in eye_geo(sk)]


# ------------------------------------------------------------------ the head

def draw_head(cv: Canvas, sp, sk, f):
    rx, ry = sk.rx, sk.ry
    skin = sp.skin_rgb
    yaw = sk.yaw
    q = abs(yaw)
    sg = 1.0 if yaw >= 0 else -1.0
    c, s_ = _cs(yaw)                     # signed sin
    ss = abs(s_)
    nod = sk.P['nod']
    sq = sk.P['squash']
    cap = sp.has('monkey_cap')
    veil = sp.ghomta >= 0.5
    hair = sp.hair_col
    bald = sp.hair == 'bald'
    e = f.emo
    mo = clamp(max(e['mouth_open'], f.mouth_open) * (1.0 - f.mouth_press), 0, 1)
    hood = sp.has('hood') and not cap
    cover = sp.cap_col if (cap or hood) else (sp.bottom_col if veil else None)
    top_col = cover or (skin if bald else hair)
    grow = 1.0 if (bald and not cover) else 1.05
    # silhouette pieces (head-local): skull, jaw / lower face, nose
    kx, ky = -0.09 * s_ * rx, -0.02 * ry
    krx, kry = rx * grow * (1 + 0.04 * ss), ry * grow
    jx, jy = 0.38 * s_ * rx, (0.33 + 0.085 * mo) * ry
    jrx, jry = 0.63 * rx, 0.69 * ry
    turned = clamp((1.45 - q) / 0.35)                     # 1 while the face is toward us or in profile
    nose_t = clamp((ss - 0.72) / 0.28) * clamp((1.18 - q) / 0.16)
    ny = (0.30 + 0.16 * nod) * ry
    nxc = sg * (0.38 * ss + 0.63 - 0.05 + 0.10 * nose_t) * rx
    show_nose = sp.eyes != 'none' and sp.ghomta < 0.95 and not (cap and False)
    O = 2 * LW
    with cv.at(sk.head[0], sk.head[1], rot=sk.head_tilt, sx=1 + 0.8 * sq, sy=1 - sq):
        ears = [] if (cap or veil or hood) else _ears(rx, ry, c, s_)
        for ex, ez, erx_, ery_ in ears:                   # ears behind the skull (front / back views, far ear)
            if ez <= 0.3:
                cv.ellipse(ex, 0.16 * ry, erx_, ery_, fill=skin, stroke=True)
        # outline pass (double width, the fills below cover the inner half)
        cv.ellipse(jx, jy, jrx, jry, stroke=True, lw=O)
        cv.ellipse(kx, ky, krx, kry, stroke=True, lw=O)
        if nose_t > 0.02 and show_nose:
            cv.ellipse(nxc, ny, 0.13 * rx, 0.105 * ry, stroke=True, lw=O)
        cv.ellipse(jx, jy, jrx, jry, fill=shade(skin, 0.97) if cap else skin)
        if cap:
            cv.ellipse(jx, jy, jrx, jry, fill=sp.cap_col)
        if nose_t > 0.02 and show_nose:
            cv.ellipse(nxc, ny, 0.13 * rx, 0.105 * ry, fill=skin)
        cv.ellipse(kx, ky, krx, kry, fill=top_col)
        # face mask: the skin-coloured window of the skull that is the face
        m_half = (50.0 if cap else MASK) + MASK_SIDE * ss
        psi = yaw * 90.0
        xl = math.sin(math.radians(clamp(psi - m_half, -90, 90))) * rx
        xr = math.sin(math.radians(clamp(psi + m_half, -90, 90))) * rx
        if abs(psi) + m_half > 180:
            xl = xr = sg * rx
        wcx, ww = (xl + xr) / 2, (xr - xl) / 2 * 1.04
        wy, wh = (0.22 + 0.06 * nod) * ry, 0.90 * ry
        if cap:
            wy, wh = (0.16 + 0.06 * nod) * ry, 0.66 * ry
        has_face = ww > 0.03 * rx
        with cv.clip(ellipse=(kx, ky, krx, kry)):
            if has_face and not (bald and not cover):
                cv.ellipse(wcx, wy, ww, wh, fill=skin)
            if has_face and not cap and not bald and not veil:
                _fringe(cv, sp, rx, ry, wcx, ww / (0.94 * rx), sg, q)
            if hood and has_face:                             # the hood's rim round the face
                cv.arc(wcx, wy, ww + 0.02 * rx, wh + 0.03 * ry, 150, 390, shade(sp.cap_col, 0.72), 0.09 * rx)
        if has_face:
            with cv.clip(ellipse=(kx + 0.12 * s_ * rx, 0.03 * ry, krx + 0.10 * ss * rx, max(kry, jy + jry - 0.03 * ry) + 0.02 * ry)):
                _features(cv, sp, sk, f, rx, ry, c, s_, sg, q, nod, mo, turned)
                if veil:
                    with cv.clip(ellipse=(kx, ky, krx, kry * 1.2)):
                        _veil_front(cv, sp, rx, ry, wcx, ww, wy, wh, nod, sg, ss)
                if sp.hair == 'wet' and q < 1.3:
                    for i in range(7):
                        hx_ = wcx + (i - 3) * 0.26 * ww + 0.05 * rx * vnoise(i * 1.7, sp.seed)
                        ln = (0.55 + 0.75 * hash01(i, sp.seed + 3)) * ry
                        cv.line([(hx_, -0.95 * ry), (hx_ + 0.03 * rx, -0.9 * ry + ln * 0.6), (hx_ - 0.02 * rx, -0.9 * ry + ln)],
                                hair, 0.085 * rx, smooth=True)
        if cap:
            if has_face:
                with cv.clip(ellipse=(kx, ky, krx + LW, kry + LW)):
                    cv.arc(wcx, wy, ww + 0.06 * rx, wh + 0.07 * ry, 0, 360, shade(sp.cap_col, 0.72), 0.07 * rx)
            cv.ellipse(kx * 0.5, -1.10 * ry, 0.17 * rx, 0.17 * rx, fill=shade(sp.cap_col, 1.25), stroke=True)
        if bald and not cap and not veil:
            _bald_rim(cv, sp, rx, ry, c, s_, kx, ky, krx, kry)
        if sp.has('tupi') and not cap and not veil:          # white crocheted prayer cap (টুপি) on the crown
            tc = (240, 238, 230)
            band = -0.40 * ry
            cv.arc(kx, ky - 0.03 * ry, krx * 1.03, kry * 1.05, 196, 344, True, LW)
            with cv.clip(ellipse=(kx, ky - 0.03 * ry, krx * 1.03, kry * 1.05)):
                cv.rect(kx - 2 * rx, ky - 2 * ry, 4 * rx, 2 * ry + band, fill=tc)
                cv.line([(kx - 2 * rx, band), (kx + 2 * rx, band)], shade(tc, 0.7), LW * 1.2)
                for i in range(9):                            # crochet holes
                    for j in range(2):
                        x_ = kx + (i - 4) * 0.22 * rx + j * 0.11 * rx - s_ * 0.2 * rx
                        cv.ellipse(x_, band - (0.16 + 0.2 * j) * ry, 0.035 * rx, 0.03 * ry, fill=shade(tc, 0.78))
        if sp.has('tiki') and not cap and not veil:          # a Brahmin's tuft (টিকি) at the back of the crown
            tx_ = kx - s_ * 0.62 * krx
            ty_ = ky - 0.86 * kry
            cv.line([(tx_, ty_), (tx_ - s_ * 0.16 * rx, ty_ - 0.24 * ry), (tx_ - s_ * 0.34 * rx, ty_ - 0.20 * ry)],
                    hair if not bald else (60, 56, 52), 0.10 * rx, smooth=True)
        # the near ear sits on top of the hair
        for ex, ez, erx_, ery_ in ears:
            if ez > 0.3:
                cv.ellipse(ex, 0.17 * ry, erx_, ery_, fill=skin, stroke=True)
                cv.arc(ex + sg * 0.03 * rx, 0.17 * ry, erx_ * 0.45, ery_ * 0.55, 90 if sg > 0 else -90, 270 if sg > 0 else 90,
                       shade(skin, 0.72), LW * 0.7)
        # nose: an arc on the face in front / three-quarter views (the profile nose is part of the silhouette)
        if show_nose and nose_t < 0.6 and has_face and q < 1.2:
            nx = sg * 0.90 * ss * rx
            d_ = sg if q > 0.12 else 1.0
            cv.arc(nx - d_ * 0.05 * rx, ny, 0.075 * rx, 0.075 * ry, -70 if d_ > 0 else 110, 70 if d_ > 0 else 250,
                   shade(skin, 0.70), LW * 0.85)
        if sp.has('glasses') and has_face and sk.P.get('no_glasses', 0.0) < 0.5:
            _glasses(cv, sp, sk, rx, ry, c, s_, sg)
        if sp.hair == 'bun' and not cover and c < 0.0:     # seen from behind the bun sits on the hair
            bx, by = bun_pos(rx, ry, c, s_)
            cv.ellipse(bx, by, 0.44 * rx, 0.42 * ry, fill=hair, stroke=True)
            cv.arc(bx, by, 0.24 * rx, 0.22 * ry, 200, 340, shade(hair, 1.7), LW * 0.7)
        if cover is None and not bald and c < -0.25:        # back of the head: a parting / crown line
            a_ = clamp((-c - 0.25) / 0.4)
            px_ = -s_ * 0.55 * rx
            if sp.hair in ('braid', 'long', 'bun', 'pigtails'):
                cv.line([(px_, -1.0 * ry), (px_ * 0.9, -0.45 * ry)], (*shade(hair, 1.8), 0.8 * a_), 1.5)
            else:
                cv.arc(px_, -0.52 * ry, 0.20 * rx, 0.16 * ry, 180, 330, (*shade(hair, 1.8), 0.8 * a_), 1.4)
                with cv.clip(ellipse=(kx, ky, krx, kry)):   # nape: skin under the short hair
                    cv.ellipse(px_ * 0.2, 1.12 * ry, 0.62 * rx, 0.30 * ry, fill=(*skin, a_))
        if veil and c < 0.2:                                # the veil's border running over the crown, seen from behind
            a_ = clamp((0.2 - c) / 0.4)
            border = sp.border_col or shade(sp.bottom_col, 0.7)
            with cv.clip(ellipse=(kx, ky, krx, kry)):
                cv.line([(-s_ * 1.15 * rx - 0.2 * rx, -0.2 * ry), (-s_ * 0.85 * rx, -0.75 * ry), (-s_ * 0.5 * rx + 0.1 * rx, -1.02 * ry)],
                        (*shade(sp.bottom_col, 0.84), a_), 1.5, smooth=True)


def bun_pos(rx, ry, c, s_):
    """Hair bun (khopa): on the crown from the front so it reads, low at the back of the head otherwise."""
    back = clamp(1.0 - c)                                   # 0 front .. 1 profile and beyond
    return (-s_ * 0.80 * rx, lerp(-0.98, 0.16, min(1.0, back * 1.15)) * ry)


def _ears(rx, ry, c, s_):
    """[(x, depth, rx, ry)] for both ears."""
    out = []
    ss = abs(s_)
    for side in (-1, 1):
        ez = -side * s_
        out.append((side * 0.985 * c * rx - 0.10 * s_ * rx * (1 if ez > 0 else 0), ez,
                    (0.12 + 0.08 * ss) * rx, (0.21 + 0.04 * ss) * ry))
    return out


def _bald_rim(cv, sp, rx, ry, c, s_, kx, ky, krx, kry):
    """Dadu's grey fringe: tufts over the ears from the front, a horseshoe band round the back."""
    hair = sp.hair_col
    psi = abs(math.degrees(math.atan2(s_, c)))               # 0 front .. 180 back
    sg = 1.0 if s_ >= 0 else -1.0
    xa = math.sin(math.radians(max(psi - 96.0, -90.0)))        # the band starts just behind the near ear ...
    xb = math.sin(math.radians(psi + 96.0)) if math.cos(math.radians(psi + 96.0)) > 0 else -1.0   # ... and ends behind the far one
    if xa > -0.97:
        lo_x, hi_x = sorted((sg * xa * rx, sg * xb * rx))
        with cv.clip(ellipse=(kx, ky, krx, kry)):
            with cv.clip(rect=(lo_x - (0.2 * rx if abs(xb) >= 1 else 0), -ry, hi_x - lo_x + 0.2 * rx, 3 * ry)):
                px_ = -s_ * 0.55 * rx
                cv.blob([(px_ - 1.5 * rx, -0.05 * ry), (px_, 0.12 * ry), (px_ + 1.5 * rx, -0.05 * ry), (px_ + 1.5 * rx, 1.2 * ry),
                         (px_ - 1.5 * rx, 1.2 * ry)], fill=hair)
    for side in (-1, 1):
        ez = -side * s_
        if ez < -0.25:
            continue
        tx_ = side * rx * 0.86 * c - 0.16 * s_ * rx
        cv.blob([(tx_ - 0.16 * rx, -0.42 * ry), (tx_ + 0.14 * rx, -0.50 * ry), (tx_ + 0.20 * rx, -0.05 * ry),
                 (tx_ + 0.04 * rx, 0.22 * ry), (tx_ - 0.18 * rx, 0.10 * ry)], fill=hair, stroke=True, lw=LW * 0.8)


def _fringe(cv, sp, rx, ry, wcx, k, sg, q):
    """Hairline shapes over the forehead, drawn in the face-mask frame (squeezed when turned)."""
    hair = sp.hair_col
    with cv.at(wcx, 0, sx=max(0.12, k), sy=1.0):
        if sp.hair in ('short', 'wet'):
            cv.poly([(-1.1 * rx, -1.1 * ry), (1.1 * rx, -1.1 * ry), (1.02 * rx, -0.28 * ry), (0.62 * rx, -0.50 * ry),
                     (0.40 * rx, -0.36 * ry), (0.12 * rx, -0.52 * ry), (-0.14 * rx, -0.38 * ry), (-0.44 * rx, -0.52 * ry),
                     (-0.66 * rx, -0.36 * ry), (-1.02 * rx, -0.26 * ry)], fill=hair)
        elif sp.hair == 'side_part':
            cv.blob([(-1.1 * rx, -1.1 * ry), (1.1 * rx, -1.1 * ry), (1.05 * rx, -0.18 * ry), (0.72 * rx, -0.40 * ry),
                     (0.2 * rx, -0.56 * ry), (-0.42 * rx, -0.66 * ry), (-1.0 * rx, -0.34 * ry)], fill=hair)
            cv.line([(-0.42 * rx, -0.98 * ry), (-0.36 * rx, -0.66 * ry)], shade(hair, 1.6), 1.6)
        else:                                            # centre parting: bun, braid, long, pigtails
            for side in (-1, 1):
                cv.blob([(side * 0.02 * rx, -1.1 * ry), (side * 1.1 * rx, -1.1 * ry), (side * 1.06 * rx, 0.02 * ry),
                         (side * 0.80 * rx, -0.22 * ry), (side * 0.46 * rx, -0.52 * ry), (side * 0.03 * rx, -0.70 * ry)],
                        fill=hair)
            if sp.has('sindoor'):
                cv.line([(0, -0.98 * ry), (0, -0.70 * ry)], (200, 36, 36), 0.05 * rx / max(0.3, k))


def _veil_front(cv, sp, rx, ry, wcx, ww, wy, wh, nod, sg, ss):
    """Sari veil over the head.  ghomta 0.5: edge on the hair above the forehead; 0.8+: pulled down to the
    nose, the upper face in its shadow; the red border frames the opening."""
    col = sp.bottom_col
    border = sp.border_col or shade(col, 0.7)
    g = clamp((sp.ghomta - 0.5) * 2)
    low = (-0.42 + 0.95 * g) * ry + 0.06 * nod * ry
    k = max(0.14, ww / (0.94 * rx))
    with cv.at(wcx, 0, sx=k, sy=1.0):
        if g > 0.3:                                       # shadow the veil throws on the face
            a_ = 0.30 + 0.34 * g
            cv.blob([(-1.1 * rx, low + 0.20 * ry), (0, low - 0.02 * ry), (1.1 * rx, low + 0.20 * ry), (0.85 * rx, low + (0.55 + 0.5 * g) * ry),
                     (0, low + (0.42 + 0.62 * g) * ry), (-0.85 * rx, low + (0.55 + 0.5 * g) * ry)], fill=(26, 18, 34, a_))
        pts = [(-1.4 * rx, -1.3 * ry), (1.4 * rx, -1.3 * ry), (1.4 * rx, low + 0.34 * ry), (0.58 * rx, low + 0.07 * ry),
               (0, low), (-0.58 * rx, low + 0.07 * ry), (-1.4 * rx, low + 0.34 * ry)]
        cv.blob(pts, fill=col)
        cv.line([(-0.5 * rx, -0.9 * ry), (-0.28 * rx, low - 0.10 * ry)], shade(col, 0.86), 1.3 / k)      # soft folds
        cv.line([(0.42 * rx, -0.95 * ry), (0.30 * rx, low - 0.08 * ry)], shade(col, 0.86), 1.3 / k)
    # border round the opening: over the forehead and down both sides of the face (unscaled, so its width holds)
    e_ = [(wcx + u * rx * k, low + (0.34 if abs(u) > 1 else 0.07 if abs(u) > 0.3 else 0.0) * ry) for u in (-1.4, -0.58, 0.0, 0.58, 1.4)]
    bw = 0.095 * rx
    with cv.clip(rect=(wcx - ww - bw, low + 0.05 * ry, 2 * (ww + bw), 3 * ry)):
        cv.arc(wcx, wy, ww + bw * 0.1, wh + bw * 0.1, 0, 360, border, bw * 0.5)
    with cv.clip(ellipse=(wcx, wy, ww + bw * 0.35, wh + ry)):
        cv.line(e_, border, bw, smooth=True)
        cv.line([(x, y - 0.075 * ry) for x, y in e_], shade(border, 1.25) if g > 0.5 else mix(border, col, 0.5), 0.022 * rx, smooth=True)


def _glasses(cv, sp, sk, rx, ry, c, s_, sg):
    col = (40, 30, 30)
    r = 0.30 * rx
    geo = eye_geo(sk)
    vis = [(side, x, y, k) for side, x, y, k in geo if k > 0.16]
    for side, x, y, k in vis:
        cv.ellipse(x, y, r * max(k, 0.22), r, fill=(255, 255, 255, 0.16), stroke=col, lw=LW * 0.95)
    if len(vis) == 2:
        (_, x0, y0, k0), (_, x1, _, k1) = vis
        cv.line([(x0 + r * k0, y0), (x1 - r * k1, y0)], col, LW * 0.95)
    if vis and abs(s_) > 0.2 and not (sp.has('monkey_cap') or sp.ghomta >= 0.5):   # temple arm back to the near ear
        side, x, y, k = min(vis, key=lambda v: v[0] * sg)
        cv.line([(x - sg * r * max(k, 0.22), y), (-sg * 0.985 * c * rx * 1.0 - 0.10 * s_ * rx, y - 0.02 * ry)], col, LW * 0.95)


def _features(cv, sp, sk, f, rx, ry, c, s_, sg, q, nod, mo, turned):
    e = f.emo
    skin = sp.skin_rgb
    ol = cv.outline
    ss = abs(s_)
    grey = sum(sp.hair_col) > 380
    brow_col = shade(sp.hair_col, 0.8) if grey else (40, 26, 24)
    hollow = sp.eyes == 'hollow'
    jit = e['jitter']
    jx = 0.05 * rx * jit * vnoise(f.t * 17.0, sp.seed)
    jy = 0.04 * ry * jit * vnoise(f.t * 19.0, sp.seed + 5)
    open_ = e['eye_open'] * (1 - f.blink)
    geo = eye_geo(sk)
    ey = geo[0][2]
    veiled = sp.ghomta >= 0.8
    if sp.eyes != 'none' and not veiled:
        for side, ex, _, k in geo:
            if k < 0.12:
                continue
            erx = 0.185 * rx * e['eye_size'] * max(k, 0.3)
            ery = 0.235 * ry * e['eye_size'] * (0.9 + 0.1 * min(1.0, k * 1.6))
            if hollow:
                cv.ellipse(ex, ey, erx * 1.25, ery * 1.2, fill=(22, 24, 38))
                cv.ellipse(ex + f.gaze[0] * 0.2 * erx, ey + f.gaze[1] * 0.2 * ery, erx * 0.22, erx * 0.22, fill=(226, 236, 240))
                continue
            oy = ery * open_
            if oy < 0.18 * ery:                           # closed: a lash curve
                b = 0.10 * ery * (1 if e['smile'] > 0.6 or e['eye_open'] < 0.05 else -1)
                cv.line([(ex - erx, ey + b * 0.2), (ex, ey + b * 1.2 + 0.1 * ery), (ex + erx, ey + b * 0.2)], ol, LW * 0.95, smooth=True)
            else:
                cv.ellipse(ex, ey, erx, oy, fill=(250, 248, 240), stroke=ol, lw=LW * 0.75)
                with cv.clip(ellipse=(ex, ey, erx, oy)):
                    kk = max(k, 0.5)
                    pr = 0.52 * 0.185 * rx * e['eye_size'] * e['pupil']
                    px = ex + (f.gaze[0] * 0.42 + 0.30 * s_ * (1 - kk) * 2) * erx + jx
                    py = ey + f.gaze[1] * 0.36 * ery + jy
                    cv.ellipse(px, py, pr * kk, pr * 1.12, fill=(36, 22, 20))
                    cv.ellipse(px - pr * 0.3 * kk, py - pr * 0.38, pr * 0.26, pr * 0.26, fill=(255, 255, 255))
                    if e['lid'] > 0.02:
                        cv.rect(ex - erx * 1.2, ey - ery * 1.3, erx * 2.4, ery * 1.3 - oy + 2 * oy * e['lid'], fill=shade(skin, 0.90))
                        yl = ey - oy + 2 * oy * e['lid']
                        cv.line([(ex - erx * 1.1, yl), (ex + erx * 1.1, yl)], ol, LW * 0.9)
                    if e['lid_low'] > 0.02:
                        yl = ey + oy - 2 * oy * e['lid_low'] * 0.6
                        cv.rect(ex - erx * 1.2, yl, erx * 2.4, ery * 1.5, fill=skin)
                        cv.line([(ex - erx * 1.1, yl), (ex + erx * 1.1, yl)], shade(skin, 0.7), LW * 0.8)
            # brow (inner end toward the nose)
            by = ey - ery * (1.22 + 0.55 * e['brow_y']) - 0.02 * ry
            tilt = e['brow_tilt'] * 0.42 * ery
            inner, outer = ex - side * erx * 0.95, ex + side * erx * 1.05
            cv.line([(inner, by - tilt), ((inner + outer) / 2, by - 0.10 * ery - tilt * 0.15), (outer, by + tilt * 0.55)],
                    brow_col, 0.062 * rx * (1.25 if grey else 1.0), smooth=True)
    # ---- mouth: jaw opening `mo`, lip shape `wide` (-1 round .. +1 spread), teeth, pressed lips
    speaking = f.mouth_open > e['mouth_open'] or f.mouth_press > 0.05 or f.mouth_teeth > 0.05
    wide = f.mouth_wide if speaking else e['mouth_wide']
    teeth = f.mouth_teeth if speaking else 0.0
    press = f.mouth_press
    my = (0.56 + 0.14 * nod) * ry
    fv = clamp((1.22 - q) / 0.2)                           # the mouth goes out of sight past the profile
    xc = F_MOUTH * s_ * rx                                 # middle of the lips
    near = -sg if ss > 0.02 else -1.0
    x_n = (F_CORNER * s_ + near * A_MOUTH * c) * rx        # near corner, far corner
    x_f = (F_CORNER * s_ - near * A_MOUTH * c) * rx
    vis_f = clamp(c * 2.2)                                 # the far half hides behind the lips in profile
    x_f = lerp(xc, x_f, vis_f)
    dark = sp.skin in ('ghost', 'pale') or sp.ghomta >= 0.8
    lipc = (96, 30, 40) if dark else ol
    if sp.eyes == 'none' or fv <= 0.0:
        pass
    elif mo < 0.10:
        sm = e['smile']
        st = 1.0 + 0.25 * max(sm, 0) - 0.22 * press
        xa, xb = xc + (x_n - xc) * st * fv, xc + (x_f - xc) * st
        yc_, ye = my + sm * 0.09 * ry * (1 - press), my - sm * 0.07 * ry * (1 - press)
        if dark:                                           # a ghost's lips: a dark, full shape that reads at a distance
            ym = (ye + yc_) / 2
            cv.blob([(xa, ye), ((xa + xc) / 2, ym - 0.055 * ry), (xc, ym - 0.035 * ry), ((xb + xc) / 2, ym - 0.055 * ry), (xb, ye),
                     ((xb + xc) / 2, ym + 0.065 * ry), (xc, ym + 0.085 * ry), ((xa + xc) / 2, ym + 0.065 * ry)], fill=(112, 22, 34))
        cv.line([(xa, ye), (xc, yc_), (xb, ye)], lipc, LW * (1.05 + 0.45 * press), smooth=True)
        if press > 0.4:                                    # pressed lips: tucked corners and the lower lip's shadow
            t_ = 0.035 * ry * press
            cv.line([(xa, ye - t_), (xa, ye + t_)], ol, LW * 0.8)
            if vis_f > 0.5:
                cv.line([(xb, ye - t_), (xb, ye + t_)], ol, LW * 0.8)
            cv.line([(lerp(xa, xc, 0.45), my + 0.085 * ry), (lerp(xb, xc, 0.45), my + 0.085 * ry)], shade(skin, 0.80), LW * 0.8)
    else:
        spread, rnd = max(wide, 0.0), max(-wide, 0.0)
        half = 0.5 * abs(x_n - x_f) + 0.045 * rx * ss
        w_ = max(0.035 * rx, half * (0.62 + 0.42 * spread - 0.30 * rnd) / 0.5 * 0.5)
        h_ = ry * (0.045 + 0.20 * mo) * (1.0 + 0.25 * rnd - 0.12 * spread)
        if teeth > 0.3:
            h_ = max(h_ * (1 - 0.35 * teeth), 0.06 * ry)
        mx = lerp((x_n + x_f) / 2, xc - sg * w_ * 0.8, ss * ss)
        cy_ = my + h_ * 0.5
        cv.ellipse(mx, cy_, w_, h_, fill=(104, 36, 38), stroke=ol, lw=LW * 0.9)
        with cv.clip(ellipse=(mx, cy_, w_, h_)):
            if teeth > 0.3:                                # clenched teeth: s, sh, ch, j
                th_ = h_ * (1.2 + 0.5 * teeth)
                cv.rect(mx - w_, cy_ - th_ / 2, 2 * w_, th_, fill=(246, 242, 232))
                cv.line([(mx - w_, cy_), (mx + w_, cy_)], (150, 140, 136), LW * 0.6)
            else:
                if spread > 0.3 and mo > 0.3:
                    cv.rect(mx - w_, cy_ - h_ - 1, 2 * w_, h_ * 0.52 + 1, fill=(246, 242, 232))
                if mo > 0.4:
                    cv.ellipse(mx, cy_ + h_ * 0.95, w_ * 0.8, h_ * 0.7, fill=(206, 96, 96))
        if rnd > 0.35:                                     # rounded, pushed-out lips: a lip ring
            cv.ellipse(mx, cy_, w_ + LW * 0.5, h_ + LW * 0.5, stroke=(*LIP, 0.55 * rnd), lw=LW * 1.1)
    # facial hair and marks ride on the same face frame
    kf = max(c, 0.0) * 0.72 + 0.28
    mxc = xc - sg * ss * 0.20 * rx
    mw = 0.25 * rx
    if sp.has('moustache') and fv > 0:
        with cv.at(mxc, 0, sx=kf, sy=1.0):
            cv.blob([(-mw * 1.25, my - 0.10 * ry), (-mw * 0.5, my - 0.20 * ry), (0, my - 0.16 * ry), (mw * 0.5, my - 0.20 * ry),
                     (mw * 1.25, my - 0.10 * ry), (mw * 0.6, my - 0.05 * ry), (0, my - 0.08 * ry), (-mw * 0.6, my - 0.05 * ry)],
                    fill=sp.hair_col, stroke=ol, lw=LW * 0.6)
    if sp.has('beard') and fv > 0:
        with cv.at(mxc - sg * ss * 0.12 * rx, 0.085 * mo * ry, sx=kf, sy=1.0):
            cv.blob([(-mw * 1.9, my - 0.05 * ry), (-mw * 1.2, my + 0.16 * ry), (0, my + 0.12 * ry), (mw * 1.2, my + 0.16 * ry),
                     (mw * 1.9, my - 0.05 * ry), (mw * 1.3, my + 0.5 * ry), (0, my + 0.62 * ry), (-mw * 1.3, my + 0.5 * ry)],
                    fill=sp.hair_col)
    if sp.has('bindi') and q < 0.9:
        cv.ellipse(0.84 * s_ * rx, ey - 0.42 * ry, 0.055 * rx * max(c, 0.3), 0.055 * rx, fill=(200, 36, 36))
    if sp.has('blush'):
        for side in (-1, 1):
            z = -side * 0.5 * s_ + 0.6 * c
            if z > 0.25:
                cv.glow((0.60 * s_ + side * 0.50 * c) * rx, ey + 0.36 * ry, 0.2 * rx, (240, 120, 100), 0.42 * clamp((z - 0.25) * 4))
    if e['sweat'] > 0.3 and q < 1.1:
        sx_ = (F_EYE * s_ + near * (A_EYE + 0.34) * c) * rx - sg * ss * 0.30 * rx
        sy_ = ey - 0.34 * ry + 0.10 * ry * ((f.t * 0.9 + hash01(sp.seed, 4)) % 1.0)
        cv.blob([(sx_, sy_ - 0.14 * ry), (sx_ + 0.07 * rx, sy_ + 0.03 * ry), (sx_, sy_ + 0.09 * ry), (sx_ - 0.07 * rx, sy_ + 0.03 * ry)],
                fill=(190, 226, 244), stroke=(90, 130, 160), lw=LW * 0.5)
