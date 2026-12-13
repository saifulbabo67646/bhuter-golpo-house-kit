"""rig.py - the character rig: spec -> proportions -> skeleton for any facing -> clean vector drawing.

A character is described by a `CharacterSpec` (age preset, build, skin, hair, outfit, extras).
`solve(spec, pose, x, y, s, face)` turns a pose dict (joint angles in degrees, see POSE_DEFAULTS) into
joint positions for the body facing `face`; `draw_character(cv, spec, skel, face)` paints it (head.py
draws the head, body.py the rest).  Animation (tracks, clips, lip-sync) lives in actor.py and poses.py -
this module is stateless.

Facing: `face` 0 = front, 0.5 = three-quarter, +1 = profile to screen right, -1 = to screen left,
+-2 = back to the camera; any value in between is a valid in-between drawing, so turns are continuous.
Head yaw (pose key 'yaw') is relative to the body in the same units.

Angles: poses are authored in BODY space, as seen from the front: a limb angle `a` points along
(sin a, cos a), i.e. 0 = straight down, +90 = toward the `_r` side, 180 = up; child joints are relative
(elbow / knee angles are added to the parent's).  `_l` is the limb on the SCREEN-left side of a
front-facing character (the character's own right), `_r` the other.  Out-of-plane direction comes from
`fs_*` (< 1 = foreshortened: pointing forward, or backward with arm_*_z='back') and `ph_*` (swing in the
sagittal plane, + = forward).  solve() projects all of it for the current facing.  Arms driven by IK
gestures are screen space instead (`scr_l` / `scr_r` = 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .gfx import Canvas, OUTLINE, LW, clamp, lerp, shade, mix, hash01, vnoise

# ------------------------------------------------------------------ spec & proportions

AGES = {  # height in world units, heads tall, shoulder / hip half-width (xH), limb thickness factor
    'tot':   dict(height=172, heads=2.95, sh=0.118, hip=0.092, thick=1.22),
    'child': dict(height=214, heads=3.25, sh=0.116, hip=0.088, thick=1.12),
    'teen':  dict(height=256, heads=3.60, sh=0.114, hip=0.086, thick=1.02),
    'adult': dict(height=300, heads=3.95, sh=0.118, hip=0.090, thick=1.00),
    'elder': dict(height=280, heads=3.80, sh=0.114, hip=0.092, thick=1.00),
}

SKIN = {'fair': (236, 186, 142), 'wheat': (224, 170, 124), 'brown': (198, 142, 100), 'dark': (160, 108, 74),
        'ghost': (150, 176, 192), 'pale': (206, 212, 214)}


@dataclass
class CharacterSpec:
    """Everything that defines how a character looks.  Colours are (r, g, b) daylight albedo."""
    name: str = 'person'
    age: str = 'adult'                 # tot (~7) | child (~11) | teen (~14) | adult | elder
    height: float | None = None        # world units; default from the age preset
    build: float = 1.0                 # body width factor (0.8 thin ... 1.25 stout)
    limb: float = 1.0                  # limb length factor (shadow figures: 1.2+)
    head: float = 1.0                  # head size factor
    skin: tuple | str = 'wheat'
    hair: str = 'short'                # short | side_part | bun | braid | long | pigtails | bald | wet
    hair_col: tuple = (34, 24, 24)
    top: str = 'sweater'               # sweater | shirt | vest | kurta | blouse | frock | kameez | jacket | bare
    top_col: tuple = (198, 152, 62)
    trim_col: tuple | None = None      # collar / cuffs / frock dots; default = darker top_col
    sleeves: str | None = None         # long | half | none ; default from `top`
    bottom: str = 'halfpant'           # halfpant | pajama | salwar | lungi | dhuti | sari | skirt
    bottom_col: tuple = (70, 78, 110)
    border_col: tuple | None = None    # sari / dhuti border colour
    pallu: bool = False                # sari end draped across the chest
    ghomta: float = 0.0                # sari veil over the head: 0 none, 0.5 on the hair, 0.85 down to the nose (eyes hidden), 1 over the whole face
    shawl: tuple | None = None         # shawl / chador colour wrapped round the shoulders
    orna: tuple | None = None          # dupatta colour (kameez)
    feet: str = 'bare'                 # bare | sandal | shoe
    extras: tuple = ()                 # tupi (white prayer cap), tiki (Brahmin tuft at the back of the crown), hood (jacket hood up, colour cap_col), glasses, monkey_cap, moustache, beard, bindi, sindoor, muffler, ribbons, bangles, alta (red fingertips), weed, drip, blush
    cap_col: tuple = (120, 60, 50)
    eyes: str = 'normal'               # normal | hollow (dark sockets) | glow | none
    eye_glow: tuple | None = None      # emissive eye colour (ghosts)
    glow: float = 1.0                  # how strongly the eyes glow to begin with (Actor channel 'glow'; 0 = keep it for a reveal)
    flat: tuple | None = None          # draw the whole figure as a flat silhouette of this colour
    outline: tuple | None = None       # outline colour override
    self_light: tuple | None = None    # ghosts: own pale light (r, g, b multipliers) independent of lamps
    alpha: float = 1.0
    seed: int = 0

    def but(self, **kw):
        """A modified copy: cast['ma'].but(top_col=(...), name='mashi')."""
        return replace(self, **kw)

    @property
    def skin_rgb(self):
        return SKIN[self.skin] if isinstance(self.skin, str) else self.skin

    @property
    def dims(self):
        d = getattr(self, '_dims', None)
        if d is None:
            d = Dims(self)
            object.__setattr__(self, '_dims', d)
        return d

    def has(self, extra):
        return extra in self.extras


class Dims:
    """Proportions in world units for scale 1 (see AGES)."""

    def __init__(self, sp: CharacterSpec):
        a = AGES[sp.age]
        H = sp.height or a['height']
        self.H = H
        head_h = H / a['heads'] * sp.head
        self.ry = head_h / 2
        self.rx = self.ry * 1.06
        body = H - head_h * 0.93                       # ground -> chin (chin overlaps the neck a little)
        self.foot_h = 0.028 * H
        leg = body * 0.50 * (sp.limb ** 0.5)
        self.thigh = (leg - self.foot_h) * 0.5
        self.shin = (leg - self.foot_h) * 0.5
        self.torso = (body - leg) * 0.80
        self.neck = (body - leg) * 0.20
        self.uarm = body * 0.215 * sp.limb
        self.farm = body * 0.195 * sp.limb
        self.hand = 0.088 * H * (1.08 if sp.age in ('tot', 'child') else 1.0)
        self.foot = 0.105 * H
        th = a['thick'] * (0.55 + 0.45 * sp.build)
        self.arm_w = 0.050 * H * th
        self.leg_w = 0.060 * H * th
        self.sw = a['sh'] * H * sp.build               # shoulder half-width (joint)
        self.hw = a['hip'] * H * sp.build
        self.tr = 0.048 * H * (0.6 + 0.4 * sp.build)   # torso hull radius
        self.sd = 0.056 * H * (0.5 + 0.5 * sp.build)   # chest / hip half-depth inside the hull radius (profile width)
        self.hd = 0.050 * H * (0.5 + 0.5 * sp.build)
        self.hip_h = self.thigh + self.shin + self.foot_h


POSE_DEFAULTS = dict(
    pelvis=1.0, root_dx=0.0, root_dy=0.0, lean=0.0, sh_tilt=0.0, shrug=0.0,
    neck=0.0, tilt=0.0, yaw=0.0, nod=0.0, squash=0.0,
    sh_l=-7.0, el_l=6.0, wr_l=0.0, sh_r=7.0, el_r=-6.0, wr_r=0.0,
    hand_l='open', hand_r='open', arm_l_z='auto', arm_r_z='auto',     # 'auto' (by depth) | 'front' | 'back' of the torso
    fs_ua_l=1.0, fs_fa_l=1.0, fs_ua_r=1.0, fs_fa_r=1.0,
    ph_ua_l=0.0, ph_fa_l=0.0, ph_ua_r=0.0, ph_fa_r=0.0,                # sagittal swing of the arm bones (deg, + = forward)
    ph_th_l=0.0, ph_sh_l=0.0, ph_th_r=0.0, ph_sh_r=0.0,                # ... and of FK legs
    scr_l=0.0, scr_r=0.0,                                              # 1 = this arm's angles are screen-space (IK gestures)
    plant_l=1.0, plant_r=1.0, foot_l=(-0.07, 0.0), foot_r=(0.07, 0.0), step_l=(0.0, 0.0), step_r=(0.0, 0.0),
    hip_l=0.0, kn_l=0.0, hip_r=0.0, kn_r=0.0, fs_th_l=1.0, fs_sh_l=1.0, fs_th_r=1.0, fs_sh_r=1.0,
    ft_l=0.0, ft_r=0.0, kbend_l=0.0, kbend_r=0.0, legs_front=False,
    tucked=0.0, no_glasses=0.0,                                                        # 1 = both arms hidden inside the shawl (clip 'tuck')
    footw_l=None, footw_r=None,        # walking: absolute world ground point (x, y) under the ankle (overrides foot_/step_)
    lift_l=0.0, lift_r=0.0,            # ... and how high that foot is off the ground (x H)
)

DEPTH_Y = 0.22                         # a body-depth offset of d world units shows as d * DEPTH_Y on screen y

# ------------------------------------------------------------------ kinematics

def _dir(a):
    r = math.radians(a)
    return math.sin(r), math.cos(r)


def _ang(dx, dy):
    return math.degrees(math.atan2(dx, dy))


def wrap(a):
    """Angle into (-180, 180]."""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def facing_cs(face):
    """Body facing (0 front, +1 screen right, -1 left, +-2 back; any value, period 4) -> (cos, sin) of the turn."""
    th = face * math.pi / 2
    return math.cos(th), math.sin(th)


def wrap_face(f):
    """Facing / yaw into (-2, 2]."""
    f = (f + 2.0) % 4.0 - 2.0
    return 2.0 if f == -2.0 else f


def foot_rest(spec, P, k, x, y, s=1.0, face=0.0):
    """World point on the ground under ankle `k` ('l' | 'r') when that foot simply stands (no step), for a
    character whose root is at (x, y).  The feet turn with the body: side by side in front / back views,
    one behind the other (the far one a little higher on screen) in profile."""
    d = spec.dims
    H = d.H * s
    c, sn = facing_cs(face)
    ft = P['foot_' + k]
    lat = ft[0] * H
    dz = math.copysign(d.hw * s * 0.5, lat) if lat else 0.0     # same depth offset as that side's hip joint
    return (x + lat * c, y - ft[1] * H - dz * sn * DEPTH_Y)


def ik2(root, target, l1, l2, bend):
    """Two-bone IK.  Returns (a1, a2_rel): direction of bone 1 and the relative angle of bone 2.
    bend = +1 puts the middle joint on the clockwise(+angle) side of the root->target line."""
    dx, dy = target[0] - root[0], target[1] - root[1]
    d = math.hypot(dx, dy)
    d = clamp(d, abs(l1 - l2) + 1e-3, l1 + l2 - 1e-3)
    base = _ang(dx, dy)
    A = math.degrees(math.acos(clamp((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1, 1)))
    a1 = base + bend * A
    s1, c1 = _dir(a1)
    ex, ey = root[0] + l1 * s1, root[1] + l1 * c1
    sb, cb = _dir(base)
    tx, ty = root[0] + d * sb, root[1] + d * cb
    return a1, wrap(_ang(tx - ex, ty - ey) - a1)


class Skel:
    """Solved joint positions (world units) of one character at one instant."""
    __slots__ = ('spec', 'P', 'x', 'y', 's', 'face', 'H', 'pelvis', 'chest', 'neck', 'head', 'head_tilt', 'yaw',
                 'sh', 'el', 'wr', 'ha', 'hip', 'kn', 'an', 'fa', 'rx', 'ry', 'cf',
                 'c', 'sn', 'tw', 'thw', 'ax', 'az', 'lz', 'cloth')

    def hand_tip(self, k, frac=1.0):
        """Point along the hand (0 = wrist, 0.55 = grip centre, 1 = fingertips)."""
        s, c = _dir(self.ha[k])
        L = self.spec.dims.hand * self.s * frac
        return (self.wr[k][0] + s * L, self.wr[k][1] + c * L)

    def grip(self, k, pose='grip'):
        """Attach frame of hand k for a held object: (x, y, angle).  (x, y) is where the object's grip
        point goes - inside the curled fingers for 'grip' (the same point as point('grip_' + k)), between
        fingertip and thumb for 'pinch', on the palm for 'open' / 'flat' - and angle is the direction the
        fingers point (0 = down, +90 = screen right).  draw_hand() paints its two layers around this point."""
        x, y = self.hand_tip(k, GRIP_FRAC.get(pose, 0.5))
        return (x, y, self.ha[k])

    def local_to_world(self, lx, ly):
        """Head-local point (units of world, origin head centre) -> world."""
        r = math.radians(self.head_tilt)
        c, s = math.cos(r), math.sin(r)
        return (self.head[0] + lx * c - ly * s, self.head[1] + lx * s + ly * c)

    def point(self, name):
        """Named points: head, eyes, mouth, chest, pelvis, feet, top, hand_l/r, grip_l/r, sh_l/r, el_l/r, kn_l/r, an_l/r."""
        if name == 'head':
            return self.head
        if name in ('eyes', 'mouth'):
            return self.local_to_world(*_head.feature_point(self, name))
        if name == 'top':
            return (self.head[0], self.head[1] - self.ry)
        if name == 'chest':
            return ((self.chest[0] * 2 + self.pelvis[0]) / 3, (self.chest[1] * 2 + self.pelvis[1]) / 3)
        if name == 'pelvis':
            return self.pelvis
        if name == 'feet':
            return (self.x, self.y)
        part, k = name.rsplit('_', 1)
        if part == 'hand':
            return self.hand_tip(k, 0.6)
        if part == 'grip':
            return self.hand_tip(k, 0.5)
        return {'sh': self.sh, 'el': self.el, 'wr': self.wr, 'kn': self.kn, 'an': self.an, 'hip': self.hip}[part][k]


def _bone(a, fs, ph, back, c, sn, inward=0.0):
    """Body-space bone -> (screen dx, screen dy, depth toward the camera) per unit of bone length.
    a  = direction in the body's frontal plane (0 down, +90 toward the `_r` side),
    fs = length factor in that plane; fs < 1 means the bone also points out of the plane - forward, or
         backward when `back` - by sqrt(1 - fs^2) (plain foreshortening); fs > 1 is a cartoon stretch,
    ph = swing in the sagittal plane in degrees (+ = forward, the way the character faces).
    inward: for arms, +-k - a bone pointing across the body (toward its midline) must pass in front of the
         chest, so that much of its sideways reach also counts as forward (seen in profile and for layering).
    (c, sn) = facing_cs(face) turns the body about its vertical axis."""
    r = math.radians(a)
    u, dn = fs * math.sin(r), fs * math.cos(r)
    f = fs if fs < 1.0 else 1.0
    fw = math.sqrt(1.0 - f * f)
    if back:
        fw = -fw
    elif inward and u * inward > 0:
        fw += u * inward
    if ph:
        p = math.radians(ph)
        cp, sp_ = math.cos(p), math.sin(p)
        dn, fw = dn * cp - fw * sp_, dn * sp_ + fw * cp
    return u * c + fw * sn, dn, fw * c - u * sn


def _leg_ik(hip, tgt, th, shn, c, sn, side, kbend):
    """Knee and ankle for a foot planted at `tgt`.  In profile this is rigid two-bone IK with the knee
    forward; seen from the front or the back a bent leg is foreshortened instead (the knee comes toward
    or goes away from the camera, a little outward), and a far-away target may stretch it by 10 %."""
    dx, dy = tgt[0] - hip[0], tgt[1] - hip[1]
    dist = math.hypot(dx, dy) or 1e-6
    full = th + shn
    a_s = abs(sn)
    wp = 1.0 if kbend else clamp((a_s - 0.30) / 0.45)
    wp = wp * wp * (3 - 2 * wp)
    Kp = Ap = Kd = Ad = None
    if wp > 0.001:
        bend = kbend or (1.0 if sn >= 0 else -1.0)
        a1, a2 = ik2(hip, tgt, th, shn, bend)
        s1, c1 = _dir(a1)
        s2, c2 = _dir(a1 + a2)
        Kp = (hip[0] + th * s1, hip[1] + th * c1)
        Ap = (Kp[0] + shn * s2, Kp[1] + shn * c2)
        if wp >= 0.999:
            return Kp, Ap
    k = min(1.0, 1.10 * full / dist)
    Ad = (hip[0] + dx * k, hip[1] + dy * k)
    fold = dist / full
    zk = th * math.sqrt(max(0.0, 1.0 - min(fold, 1.0) ** 2))       # how far the knee comes out of the plane
    u = th / full
    Kd = (hip[0] + dx * k * u + side * c * 0.30 * zk, hip[1] + dy * k * u + c * zk * 0.40)
    if Kp is None:
        return Kd, Ad
    return ((lerp(Kd[0], Kp[0], wp), lerp(Kd[1], Kp[1], wp)), (lerp(Ad[0], Ap[0], wp), lerp(Ad[1], Ap[1], wp)))


def solve(spec: CharacterSpec, P: dict, x: float, y: float, s: float = 1.0, face: float = 0.0) -> Skel:
    """Pose dict + ground position -> joint positions.  (x, y) is the point on the ground under the pelvis.

    The body is a turntable: `face` rotates it about its vertical axis (0 front, 1 = profile to screen right,
    2 = back, any value - 3 is the same as -1), so shoulders, hips and feet swap sides and overlap as it
    turns.  Limb angles in the pose are BODY space (authored as if seen from the front) and are projected
    for the current facing; an arm whose `scr_*` is 1 (IK gestures) is already in screen space."""
    d = spec.dims
    sk = Skel()
    sk.spec, sk.P, sk.x, sk.y, sk.s, sk.face = spec, P, x, y, s, face
    H = d.H * s
    sk.H = H
    c, sn = facing_cs(face)
    sk.c, sk.sn, sk.cf = c, sn, abs(c)
    px = x + P['root_dx'] * H
    py = y - d.hip_h * s * P['pelvis'] - P['root_dy'] * H
    sk.pelvis = (px, py)
    lean = P['lean']
    sl, cl = _dir(lean)
    tl = d.torso * s
    C = (px + tl * sl, py - tl * cl)
    sk.chest = C
    phi = math.radians(lean * 0.6 + P['sh_tilt'])
    ax, ay = math.cos(phi), math.sin(phi)
    up = P['shrug'] * 0.035 * H
    sw, hw = d.sw * s, d.hw * s
    dzy = DEPTH_Y * 0.5
    sk.tw = math.hypot(sw * c, d.sd * s * sn)                      # half-widths of the chest / hip silhouette
    sk.thw = math.hypot(hw * c, d.hd * s * sn)
    sk.ax = (ax, ay)
    sk.sh, sk.hip, sk.el, sk.wr, sk.ha, sk.az = {}, {}, {}, {}, {}, {}
    # arms
    for k, side in (('l', -1.0), ('r', 1.0)):
        sz = -side * sw * sn                                        # shoulder depth (+ = nearer the camera)
        S = (C[0] + side * sw * c * ax, C[1] + side * sw * c * ay - up + sz * dzy)
        sk.sh[k] = S
        a1 = P['sh_' + k]
        a2 = a1 + P['el_' + k]
        f1, f2 = P['fs_ua_' + k], P['fs_fa_' + k]
        zmode = P['arm_%s_z' % k]
        back = zmode == 'back'
        v1 = _bone(a1, f1, P['ph_ua_' + k], back, c, sn, -0.35 * side)
        v2 = _bone(a2, f2, P['ph_fa_' + k], back, c, sn, -0.75 * side)
        scr = P['scr_' + k]
        ua, fa = d.uarm * s, d.farm * s
        zb = (v1[2] * ua + (v1[2] * ua + v2[2] * fa)) * 0.5        # mean depth of elbow and wrist
        wrk = P['wr_' + k]
        if scr > 0.001:
            s1, c1 = _dir(a1)
            s2, c2 = _dir(a2)
            v1 = (lerp(v1[0], f1 * s1, scr), lerp(v1[1], f1 * c1, scr))
            v2 = (lerp(v2[0], f2 * s2, scr), lerp(v2[1], f2 * c2, scr))
            zb = lerp(zb, 0.0, scr)
            if zmode == 'auto':
                zb += scr * 0.5 * (ua + fa) * c                    # gesturing hands are in front of the body
        else:
            wrk *= c
        if zmode != 'auto':
            zb += (-0.5 if back else 0.5) * (ua + fa) * c
        E = (S[0] + ua * v1[0], S[1] + ua * v1[1])
        sk.el[k] = E
        sk.wr[k] = (E[0] + fa * v2[0], E[1] + fa * v2[1])
        fa_ang = _ang(v2[0], v2[1]) if math.hypot(v2[0], v2[1]) > 0.14 else _ang(v1[0] + v2[0], v1[1] + v2[1] + 1e-6)
        sk.ha[k] = fa_ang + wrk
        sk.az[k] = sz + zb
    # legs: FK (body space) blended by joint position with planted-foot IK
    sk.kn, sk.an, sk.fa, sk.lz = {}, {}, {}, {}
    th, shn = d.thigh * s, d.shin * s
    for k, side in (('l', -1.0), ('r', 1.0)):
        hz = -side * hw * sn
        hipp = (px + side * hw * c, py + hz * dzy)
        sk.hip[k] = hipp
        w = P['plant_' + k]
        K = A = None
        zf = 0.0
        if w < 0.999:
            a1 = P['hip_' + k]
            v1 = _bone(a1, P['fs_th_' + k], P['ph_th_' + k], False, c, sn)
            v2 = _bone(a1 + P['kn_' + k], P['fs_sh_' + k], P['ph_sh_' + k], False, c, sn)
            K = (hipp[0] + th * v1[0], hipp[1] + th * v1[1])
            A = (K[0] + shn * v2[0], K[1] + shn * v2[1])
            zf = v1[2] * th + v2[2] * shn
        if w > 0.001:
            fw = P.get('footw_' + k)
            if fw is not None:
                tx, ty = fw[0], fw[1] - d.foot_h * s - P.get('lift_' + k, 0.0) * H
            else:
                st = P['step_' + k]
                rx_, ry_ = foot_rest(spec, P, k, x, y, s, face)
                tx, ty = rx_ + st[0] * H, ry_ - d.foot_h * s - (st[1] + P.get('lift_' + k, 0.0)) * H
            Ki, Ai = _leg_ik(hipp, (tx, ty), th, shn, c, sn, side, P['kbend_' + k])
            if K is None:
                K, A = Ki, Ai
            else:
                w2 = w * w * (3 - 2 * w)
                K = (lerp(K[0], Ki[0], w2), lerp(K[1], Ki[1], w2))
                A = (lerp(A[0], Ai[0], w2), lerp(A[1], Ai[1], w2))
                zf *= 1 - w2
        sk.kn[k], sk.an[k] = K, A
        sk.fa[k] = P['ft_' + k] * lerp(1.0, sn, clamp(w))
        sk.lz[k] = hz + 0.5 * zf + (A[1] - y)
    # neck & head
    nd = lean * 0.7 + P['neck']
    sn_, cn = _dir(nd)
    nb = (C[0] + sn * 0.010 * H, C[1] - d.tr * s * 0.5 - up * 0.6)
    sk.neck = nb
    sk.rx, sk.ry = d.rx * s, d.ry * s
    L = d.neck * s + sk.ry * 0.80
    sq = P['squash']
    sk.head = (nb[0] + L * sn_ + sn * 0.022 * H, nb[1] - L * cn + sq * sk.ry)
    sk.head_tilt = P['tilt'] + nd * 0.6
    sk.yaw = wrap_face(face + P['yaw'])
    sk.cloth = None
    return sk

# ------------------------------------------------------------------ hands

HAND_POSES = ('open', 'fist', 'point', 'grip', 'wave', 'pinch', 'flat')
# where along the hand (0 = wrist .. 1 = fingertips) a held object sits, per hand pose (default 0.5 = inside the fist)
GRIP_FRAC = {'pinch': 0.95, 'open': 0.56, 'flat': 0.56, 'wave': 0.56}
_HAND_SPLIT = ('grip', 'pinch', 'open', 'flat')          # poses drawn in two layers around a held object
# outlines in units of the hand length (x across the palm towards the thumb, y from the wrist to the fingertips)
_FIST = ((-0.40, 0.00), (-0.45, 0.30), (-0.44, 0.54), (-0.33, 0.685), (-0.21, 0.655), (-0.10, 0.71), (0.0, 0.67),
         (0.11, 0.71), (0.21, 0.655), (0.33, 0.685), (0.44, 0.54), (0.45, 0.30), (0.40, 0.00))
_GRIP_BACK = ((-0.40, 0.00), (-0.45, 0.30), (-0.44, 0.58), (-0.33, 0.76), (-0.12, 0.83), (0.12, 0.83), (0.33, 0.76),
              (0.44, 0.58), (0.45, 0.30), (0.40, 0.00))


def draw_hand(cv: Canvas, pose: str, wrist, angle: float, L: float, skin, mirror: float = 1.0, part: str = 'all',
              back: bool = False):
    """Mitten hand.  wrist = (x, y); angle = direction the fingers point; L = hand length;
    mirror = +1 thumb on the local +x side, -1 on the other; back=True shows the back of the hand
    (knuckles, thumb tucked away) instead of the palm.

    part: 'all' for an empty hand, or 'back' then 'front' with a held object painted in between.  Seen from
    the palm the object lies on the palm and thumb and the curled fingers close over it ('grip'), the index
    finger pinches it against the thumb ('pinch'), or the thumb holds it down on a flat hand ('open', 'flat').
    Seen from the back the whole hand covers it.  The object's grip point belongs at Skel.grip(k, pose):
    GRIP_FRAC[pose] (default 0.5) of the hand length from the wrist.

    'fist' is a tight ball: knuckle bumps and the thumb locked across the fingers.  'grip' is a hollow hand:
    palm, a dark gap where the handle goes, the finger block curled over it and the thumb opposing from
    the side - so the two stay apart at 30 px."""
    if part != 'all':
        if pose == 'fist':
            pose = 'grip'                                    # a closed hand with something in it
        if part == 'front' and pose not in _HAND_SPLIT:
            return
    far, near = part != 'front', part != 'back'              # the layer behind a held object, the layer over it
    dk = shade(skin, 0.72)
    dl = clamp(0.055 * L, 1.1, 2.6)
    w = 0.40 * L                                             # half width of the palm
    with cv.at(wrist[0], wrist[1], rot=-angle, sx=mirror, sy=1.0):
        if pose in ('open', 'flat'):
            tip = (w * 1.55, 0.62 * L) if pose == 'open' else (w * 1.20, 0.68 * L)
            if far and (back or part == 'all'):
                cv.capsule((w * 0.95, 0.30 * L), tip, 0.15 * L, 0.12 * L, fill=skin, stroke=True)       # thumb
            if near if back else far:
                cv.rect(-w, -0.04 * L, 2 * w, 1.04 * L, fill=skin, stroke=True, r=0.34 * L)
                cv.line([(-w * 0.2, 0.62 * L), (-w * 0.2, 0.93 * L)], dk, dl)
                if back:
                    cv.line([(-w * 0.62, 0.50 * L), (-w * 0.36, 0.48 * L)], dk, dl)                  # knuckles
                    cv.line([(w * 0.10, 0.48 * L), (w * 0.38, 0.50 * L)], dk, dl)
                else:
                    cv.line([(w * 0.55, 0.20 * L), (w * 0.05, 0.40 * L)], dk, dl)                    # palm crease
            if part == 'front' and not back:
                cv.capsule((w * 0.95, 0.30 * L), (w * 0.50, 0.60 * L), 0.15 * L, 0.12 * L, fill=skin, stroke=True)
        elif pose == 'wave':
            for i, (fx, fl, fa) in enumerate(((-0.30, 0.50, -16), (-0.10, 0.58, -5), (0.11, 0.56, 6), (0.30, 0.46, 17))):
                sx_, cx_ = _dir(fa)
                b = (fx * L, 0.52 * L)
                cv.capsule(b, (b[0] + sx_ * fl * L, b[1] + cx_ * fl * L), 0.105 * L, 0.095 * L, fill=skin, stroke=True)
            cv.capsule((w * 0.8, 0.30 * L), (w * 1.75, 0.52 * L), 0.14 * L, 0.11 * L, fill=skin, stroke=True)
            cv.rect(-w, -0.04 * L, 2 * w, 0.70 * L, fill=skin, stroke=True, r=0.30 * L)
            if back:
                cv.line([(-w * 0.55, 0.50 * L), (w * 0.55, 0.50 * L)], dk, dl, dash=[0.16 * L, 0.14 * L])
        elif pose == 'fist':
            if back:
                cv.capsule((0.36 * L, 0.16 * L), (0.50 * L, 0.42 * L), 0.13 * L, 0.11 * L, fill=skin, stroke=True)
            cv.blob([(x * L, y * L) for x, y in _FIST], fill=skin, stroke=True)
            for fx in (-0.21, 0.0, 0.21):                                                           # between the knuckles
                cv.line([(fx * L, 0.62 * L), (fx * L, (0.52 if back else 0.46) * L)], dk, dl)
            if not back:                                                                            # thumb locked across
                cv.capsule((0.40 * L, 0.20 * L), (0.0, 0.44 * L), 0.15 * L, 0.13 * L, fill=skin, stroke=True)
        elif pose == 'grip':
            if back:
                if far:
                    cv.capsule((0.36 * L, 0.14 * L), (0.54 * L, 0.50 * L), 0.14 * L, 0.115 * L, fill=skin, stroke=True)
                if near:                                                                            # back of the hand
                    cv.blob([(x * L, y * L) for x, y in _GRIP_BACK], fill=skin, stroke=True)
                    for fx in (-0.21, 0.0, 0.21):
                        cv.line([(fx * L, 0.74 * L), (fx * L, 0.60 * L)], dk, dl)
            else:
                if far:
                    cv.capsule((0.34 * L, 0.14 * L), (0.56 * L, 0.52 * L), 0.15 * L, 0.12 * L, fill=skin, stroke=True)
                    cv.rect(-w, -0.02 * L, 2 * w, 0.54 * L, fill=skin, stroke=True, r=0.24 * L)       # palm
                if near:
                    y0 = 0.40 if part == 'all' else 0.30                                            # curled fingers
                    cv.rect(-1.08 * w, y0 * L, 1.98 * w, (0.85 - y0) * L, fill=skin, stroke=True, r=0.19 * L)
                    for fx in (-0.60, -0.14, 0.32):
                        cv.line([(fx * w, (y0 + 0.13) * L), (fx * w, 0.79 * L)], dk, dl)
                    if part == 'all':                                                               # the hollow
                        cv.ellipse(-0.04 * L, 0.41 * L, 0.30 * L, 0.07 * L, fill=shade(skin, 0.40))
        elif pose == 'point':
            if back:
                cv.capsule((0.36 * L, 0.16 * L), (0.50 * L, 0.42 * L), 0.13 * L, 0.11 * L, fill=skin, stroke=True)
            cv.capsule((-0.12 * L, 0.45 * L), (-0.12 * L, 1.22 * L), 0.125 * L, 0.105 * L, fill=skin, stroke=True)  # index
            cv.rect(-w * 1.02, -0.02 * L, 2.04 * w, 0.72 * L, fill=skin, stroke=True, r=0.30 * L)
            if back:
                cv.line([(0.08 * L, 0.64 * L), (0.08 * L, 0.52 * L)], dk, dl)
                cv.line([(0.24 * L, 0.62 * L), (0.24 * L, 0.52 * L)], dk, dl)
            else:
                cv.capsule((w * 0.9, 0.22 * L), (w * 0.4, 0.50 * L), 0.14 * L, 0.12 * L, fill=skin, stroke=True)
                cv.line([(0.1 * w, 0.50 * L), (0.1 * w, 0.68 * L)], dk, dl)
        elif pose == 'pinch':
            thumb = ((w * 0.85, 0.30 * L), (0.10 * L, 0.96 * L), 0.13 * L, 0.10 * L)
            if far and (back or part != 'all'):
                cv.capsule(*thumb, fill=skin, stroke=True)
            if near if back else far:
                cv.rect(-w * 0.95, -0.02 * L, 1.9 * w, 0.66 * L, fill=skin, stroke=True, r=0.28 * L)
            if near:
                cv.capsule((-0.16 * L, 0.48 * L), (0.02 * L, 0.98 * L), 0.12 * L, 0.10 * L, fill=skin, stroke=True)  # index
            if part == 'all' and not back:
                cv.capsule(*thumb, fill=skin, stroke=True)

# ------------------------------------------------------------------ face

EMOTIONS = {
    #            eye_open size pupil lid  low  brow_y tilt  smile  m_open m_wide sweat jitter
    'neutral':    (1.00, 1.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.20, 0.00, 0.0, 0.0, 0.0),
    'happy':      (0.92, 1.02, 1.00, 0.00, 0.40, 0.18, 0.05, 1.00, 0.14, 0.7, 0.0, 0.0),
    'scared':     (1.20, 1.12, 0.74, 0.00, 0.00, 0.38, 0.60, -0.55, 0.22, -0.7, 0.5, 0.3),
    'terrified':  (1.34, 1.26, 0.48, 0.00, 0.00, 0.62, 0.85, -0.80, 0.85, -0.25, 1.0, 1.0),
    'sad':        (0.80, 1.00, 1.00, 0.24, 0.00, 0.10, 0.78, -0.85, 0.00, 0.0, 0.0, 0.0),
    'suspicious': (0.60, 1.00, 0.95, 0.40, 0.30, -0.28, -0.50, -0.30, 0.00, 0.0, 0.0, 0.0),
    'sleepy':     (0.50, 1.00, 1.00, 0.55, 0.00, -0.12, 0.18, 0.00, 0.00, 0.0, 0.0, 0.0),
    'angry':      (0.86, 1.00, 0.90, 0.20, 0.10, -0.34, -0.85, -0.70, 0.00, 0.0, 0.0, 0.0),
    'surprised':  (1.30, 1.16, 0.80, 0.00, 0.00, 0.62, 0.10, 0.00, 0.50, -0.85, 0.0, 0.0),
    'asleep':     (0.00, 1.00, 1.00, 0.00, 0.00, -0.05, 0.10, 0.10, 0.00, 0.0, 0.0, 0.0),
    'blank':      (1.05, 1.00, 0.85, 0.00, 0.00, 0.00, 0.00, -0.05, 0.00, 0.0, 0.0, 0.0),
}
EMO_KEYS = ('eye_open', 'eye_size', 'pupil', 'lid', 'lid_low', 'brow_y', 'brow_tilt', 'smile',
            'mouth_open', 'mouth_wide', 'sweat', 'jitter')

VISEMES = {  # name -> (open, wide, teeth, press)   open = jaw 0..1; wide: -1 rounded / pursed .. +1 spread;
    #                                              teeth = teeth showing (s, ch, j); press = lips pressed (p, b, m)
    'closed': (0.0, 0.0, 0.0, 0.0), 'small': (0.28, 0.1, 0.0, 0.0), 'open': (0.62, 0.15, 0.0, 0.0),
    'wide': (0.8, 0.9, 0.3, 0.0), 'O': (0.6, -1.0, 0.0, 0.0),
    'aa': (0.85, 0.25, 0.0, 0.0), 'i': (0.30, 0.95, 0.5, 0.0), 'u': (0.26, -1.0, 0.0, 0.0), 'e': (0.48, 0.65, 0.2, 0.0),
    'o': (0.52, -0.75, 0.0, 0.0), 'mbp': (0.0, 0.0, 0.0, 1.0), 'teeth': (0.16, 0.55, 1.0, 0.0),
}


def emotion(name) -> dict:
    return dict(zip(EMO_KEYS, EMOTIONS[name]))


@dataclass
class Face:
    """Face state for one frame (built by Actor)."""
    emo: dict = field(default_factory=lambda: emotion('neutral'))
    gaze: tuple = (0.0, 0.0)       # pupil offset -1..1
    blink: float = 0.0             # 1 = closed
    mouth_open: float = 0.0        # speech / explicit, added on top of the emotion's mouth
    mouth_wide: float = 0.0
    t: float = 0.0
    mouth_teeth: float = 0.0       # teeth showing (sibilants)
    mouth_press: float = 0.0       # lips pressed together (p, b, m)


# ------------------------------------------------------------------ drawing (head.py, body.py)

from . import head as _head, body as _body      # noqa: E402  (they import this module)

draw_character = _body.draw_character
eye_points = _head.eye_points
