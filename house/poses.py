"""poses.py - pose library (static poses) and clips (time-dependent gestures, walk / run cycles).

A *pose* is a dict of rig keys (see rig.POSE_DEFAULTS) or a function `(spec, **params) -> dict`.
Missing keys mean "default".  Besides rig keys a pose may give IK hand targets that are resolved
to shoulder / elbow angles when the pose is applied:

    'reach_l': ('kn_l', dx, dy)      # put the L wrist at skeleton point 'kn_l' + (dx, dy) * height
    'aim_l': angle                   # absolute direction of the L hand after the reach

A *clip* (gesture) is a function `(actor, u, P, ctx) -> dict` evaluated every frame while the
gesture is active: u = seconds since it started, P = the pose so far (base pose + earlier
overlays), ctx = Ctx(t, x, y, s, face, params, dur).  It returns the keys it wants to override;
the actor blends them in and out.  Register new ones with @clip('name').

Angles: 0 = down, +90 = screen right, -90 = screen left, 180 = up.  `_l` = screen-left limb.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .gfx import clamp, lerp, ease, ease_out, ease_back, vnoise
from .rig import POSE_DEFAULTS, solve, ik2, wrap, _ang, facing_cs

POSES: dict = {}
CLIPS: dict = {}


def pose(name):
    def deco(fn):
        POSES[name] = fn
        return fn
    return deco


def clip(name):
    def deco(fn):
        CLIPS[name] = fn
        return fn
    return deco


def mirror(p: dict) -> dict:
    """Left-right mirror of a pose dict."""
    out = {}
    neg = ('lean', 'sh_tilt', 'neck', 'tilt', 'yaw', 'root_dx')
    for k, v in p.items():
        base, _, side = k.rpartition('_')
        if side in ('l', 'r') and base:
            k2 = base + '_' + ('r' if side == 'l' else 'l')
            if base in ('sh', 'el', 'wr', 'hip', 'kn', 'ft', 'kbend', 'aim'):
                v = -v
            elif base in ('foot', 'step'):
                v = (-v[0], v[1])
            elif base == 'reach':
                tgt = v[0]
                if tgt[-2:] in ('_l', '_r'):
                    tgt = tgt[:-1] + ('r' if tgt[-1] == 'l' else 'l')
                v = (tgt, -v[1], v[2])
            out[k2] = v
        elif k in neg:
            out[k] = -v
        else:
            out[k] = v
    return out

# ------------------------------------------------------------------ static poses

POSES['stand'] = {}
POSES['stand_shy'] = dict(sh_l=4, el_l=38, sh_r=-4, el_r=-38, hand_l='fist', hand_r='fist', shrug=0.3, nod=0.15,
                          arm_l_z='front', arm_r_z='front')
POSES['hands_behind'] = dict(sh_l=12, el_l=24, sh_r=-12, el_r=-24, arm_l_z='back', arm_r_z='back')
POSES['hands_hips'] = dict(sh_l=-38, el_l=92, sh_r=38, el_r=-92, hand_l='fist', hand_r='fist', wr_l=-30, wr_r=30)
POSES['arms_crossed'] = dict(sh_l=10, el_l=96, sh_r=-10, el_r=-96, hand_l='flat', hand_r='fist', wr_l=-8, wr_r=8, shrug=0.2)
POSES['hug_self'] = dict(sh_l=14, el_l=112, sh_r=-14, el_r=-112, hand_l='flat', hand_r='flat', shrug=0.75, nod=0.12, lean=0)
POSES['arms_up'] = dict(sh_l=-158, el_l=-14, sh_r=158, el_r=14, hand_l='wave', hand_r='wave')
@pose('squat')
def squat(spec, **kw):
    """Squatting on the heels (the village way to sit by an oven / at the pond), front view."""
    d = spec.dims
    fs = 0.5
    pelvis_y = d.foot_h + d.shin * math.cos(math.radians(5)) - d.thigh * fs * math.cos(math.radians(30))
    return dict(pelvis=pelvis_y / d.hip_h, plant_l=0, plant_r=0, legs_front=True,
                hip_l=-150, kn_l=155, fs_th_l=fs, hip_r=150, kn_r=-155, fs_th_r=fs,
                reach_l=('kn_l', 0.02, -0.03), reach_r=('kn_r', -0.02, -0.03), hand_l='flat', hand_r='flat', nod=0.08)


@pose('sit_cross')
def sit_cross(spec, hands='knees', **kw):
    """Cross-legged on the floor / mat, front view.  hands: 'knees' | 'lap'."""
    # knees a little lower and wider than a strict tailor's seat, trunk settled forward, shoulders dropped,
    # head a touch down: a body at rest rather than a statue (ep02 fix)
    p = dict(pelvis=0.12, plant_l=0, plant_r=0, legs_front=True,
             hip_l=-84, kn_l=160, fs_th_l=0.82, fs_sh_l=1.06, hip_r=82, kn_r=-158, fs_th_r=0.80, fs_sh_r=1.08,
             ft_l=-66, ft_r=72, lean=4, shrug=-0.15, nod=0.06)
    if hands == 'lap':
        p.update(reach_l=('pelvis', -0.025, -0.03), reach_r=('pelvis', 0.035, -0.04), hand_l='flat', hand_r='flat')
    else:
        p.update(reach_l=('kn_l', 0.04, -0.05), reach_r=('kn_r', -0.03, -0.04), hand_l='flat', hand_r='flat')
    return p


@pose('sit_chair')
def sit_chair(spec, seat=62.0, **kw):
    """On a chair / stool / bed edge seen from the front.  seat = seat height in world units
    (chair 62, mora 44, chouki bed ~110).  Short legs dangle when the seat is high."""
    d = spec.dims
    pelvis_y = seat + d.leg_w * 0.35
    drop = pelvis_y - d.shin - d.foot_h                    # vertical room left for the (foreshortened) thigh
    fs = clamp(drop / d.thigh, 0.22, 0.55) if drop > 0 else 0.22
    return dict(pelvis=pelvis_y / d.hip_h, plant_l=0, plant_r=0, legs_front=True,
                hip_l=-14, kn_l=14, fs_th_l=fs, hip_r=14, kn_r=-14, fs_th_r=fs,
                reach_l=('kn_l', 0.0, -0.05), reach_r=('kn_r', 0.0, -0.05), hand_l='flat', hand_r='flat')


@pose('sit_side')
def sit_side(spec, seat=62.0, dir=1, **kw):
    """Same as sit_chair (poses are body space: turn the actor with face=+-1 for the side view).  Kept for
    old scripts; `dir` is ignored."""
    return sit_chair(spec, seat=seat)


@pose('hug_knees')
def hug_knees(spec, **kw):
    """Sitting on the floor, knees drawn up, arms wrapped round the shins (cold / fear)."""
    return dict(pelvis=0.13, plant_l=0, plant_r=0, legs_front=True,
                hip_l=-9, kn_l=9, fs_th_l=1.30, ph_th_l=152, fs_sh_l=1.28, ph_sh_l=-14,
                hip_r=9, kn_r=-9, fs_th_r=1.30, ph_th_r=152, fs_sh_r=1.28, ph_sh_r=-14,
                reach_l=('kn_r', -0.03, 0.10), reach_r=('kn_l', 0.03, 0.12), hand_l='flat', hand_r='flat',
                shrug=0.8, nod=0.28)


@pose('kneel')
def kneel(spec, **kw):
    """Kneeling / sitting back on the heels (serving food, praying, lighting the lamp at the tulsi mancha)."""
    return dict(pelvis=0.34, plant_l=0, plant_r=0, legs_front=True, hip_l=-9, kn_l=9, ph_th_l=52, ph_sh_l=-84,
                hip_r=9, kn_r=-9, ph_th_r=52, ph_sh_r=-84, reach_l=('pelvis', -0.06, 0.02), reach_r=('pelvis', 0.06, 0.02),
                hand_l='flat', hand_r='flat')


@pose('lie_quilt')
def lie_quilt(spec, **kw):
    """In bed under a quilt in the reference's front view: head on the pillow, both hands gripping
    the quilt's top edge.  Draw order: actor layer='body' -> quilt -> actor layer='hands' (Scene.tuck_in does it)."""
    return dict(sh_l=-16, el_l=150, sh_r=16, el_r=-150, wr_l=20, wr_r=-20, hand_l='fist', hand_r='fist', shrug=0.4)


POSES['lie_flat'] = dict(sh_l=-5, el_l=4, sh_r=5, el_r=-4)   # use with actor rot = +-90 (side view on a bed / floor)

# ------------------------------------------------------------------ clip helpers

@dataclass
class Ctx:
    t: float = 0.0
    x: float = 0.0
    y: float = 0.0
    s: float = 1.0
    face: float = 0.0
    dur: float = 1.0
    params: dict = field(default_factory=dict)


def _world(target, ctx_t):
    """A gesture target -> world point.  Accepts (x, y), an Actor (its head), (Actor, 'point name') or t -> (x, y)."""
    if target is None:
        return None
    if callable(target) and not hasattr(target, 'point'):      # t -> (x, y): a moving point (a prop being carried)
        return target(ctx_t)
    if hasattr(target, 'point'):
        return target.point('head', ctx_t)
    if isinstance(target, tuple) and len(target) == 2 and hasattr(target[0], 'point'):
        return target[0].point(target[1], ctx_t)
    return target


def elbow_bend(k, face):
    """IK bend sign that keeps arm k's elbow natural for a body facing: out to its own side seen from the
    front or the back, backward in profile."""
    c, sn = facing_cs(face)
    b = (-1.0 if k == 'l' else 1.0) * c - sn
    return 1.0 if b >= 0 else -1.0


def reach_angles(a, P, ctx, k, wrist, bend=None):
    """IK: screen-space shoulder / elbow angles that put wrist `k` at a world point (use with scr_k = 1)."""
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    d = a.spec.dims
    if bend is None:
        bend = elbow_bend(k, ctx.face)
        if wrist[1] < sk.sh[k][1] - 0.02 * sk.H and abs(sk.sn) <= 0.45:
            out = (1 if k == 'r' else -1) * (1 if sk.c >= 0 else -1)
            bend = -bend if (wrist[0] - sk.sh[k][0]) * out < 0 else bend
    a1, a2 = ik2(sk.sh[k], wrist, d.uarm * ctx.s * P['fs_ua_' + k], d.farm * ctx.s * P['fs_fa_' + k], bend)
    return a1, a2, sk


def _near(a, b):
    """b shifted by multiples of 360 to be closest to a (so blends take the short way)."""
    return a + wrap(b - a)


def _side_for(a, P, ctx, target):
    """Which arm should deal with a world point: the one on that side of the body."""
    return 'r' if target[0] >= ctx.x + P['root_dx'] * a.spec.dims.H * ctx.s else 'l'


def _hand_to(a, P, ctx, k, grip, aim=None, frac=0.5, bend=None):
    """Keys that put the hand's grip point (frac along the hand) at world `grip`, fingers along `aim`."""
    L = a.spec.dims.hand * ctx.s * frac
    if aim is None:
        aim = _ang(grip[0] - (ctx.x), grip[1] - (ctx.y - 0.6 * a.spec.dims.H * ctx.s))
    r = math.radians(aim)
    wrist = (grip[0] - math.sin(r) * L, grip[1] - math.cos(r) * L)
    a1, a2, sk = reach_angles(a, P, ctx, k, wrist, bend)
    a1 = _near(P['sh_' + k], a1)
    return {'sh_' + k: a1, 'el_' + k: a2, 'wr_' + k: wrap(aim - (a1 + a2)), 'scr_' + k: 1.0}

# ------------------------------------------------------------------ gestures

@clip('point')
def point_at(a, u, P, ctx):
    """Point at a world position.  params: target (x, y) | Actor, side 'l'|'r'|None (auto), lean=True."""
    tgt = _world(ctx.params.get('target'), ctx.t) or (ctx.x + 300, ctx.y - 300)
    k = ctx.params.get('side') or _side_for(a, P, ctx, tgt)
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    S = sk.sh[k]
    ang = _ang(tgt[0] - S[0], tgt[1] - S[1])
    jab = 1.0 + 0.06 * math.exp(-u * 6) * math.cos(u * 22)            # little settle wobble
    sgn = 1 if tgt[0] >= S[0] else -1
    out = {'sh_' + k: _near(P['sh_' + k], ang - sgn * 7), 'el_' + k: sgn * 9 * jab, 'wr_' + k: sgn * 4,
           'hand_' + k: 'point', 'arm_%s_z' % k: 'front', 'fs_ua_' + k: 1.0, 'fs_fa_' + k: 1.0, 'scr_' + k: 1.0}
    if ctx.params.get('lean', True):
        out['lean'] = P['lean'] + clamp((tgt[0] - S[0]) / (3.0 * sk.H), -1, 1) * 5
    return out


@clip('wave')
def wave(a, u, P, ctx):
    """Wave a raised hand.  params: side ('r'), speed (2.4 Hz), big=False."""
    k = ctx.params.get('side', 'r')
    sgn = 1 if k == 'r' else -1
    w = math.sin(2 * math.pi * ctx.params.get('speed', 2.4) * u)
    big = ctx.params.get('big', False)
    return {'sh_' + k: sgn * (150 if big else 128), 'el_' + k: sgn * (18 + 26 * w), 'wr_' + k: sgn * 14 * w,
            'hand_' + k: 'wave', 'arm_%s_z' % k: 'front', 'sh_tilt': P['sh_tilt'] - sgn * 3}


@clip('hold')
def hold_out(a, u, P, ctx):
    """Carry something in a hand.  params: side ('r'), hand (hand pose, 'grip'), style, height 0..1, arm (True).
      style 'hang'   by its handle, the hand pointing down: 0 = by the thigh .. 1 = raised to light the way
            'side'   held out upright (kupi, torch): 0 = low beside the hip .. 1 = raised
            'up'     fist beside the shoulder, pointing up (umbrella, flag, stick): 0 = at the ribs .. 1 = above the shoulder
            'chest'  in front of the chest (cup, glass, notebook, plate): 0 = at the belly .. 1 = up at the mouth
            'high'   the arm raised above the head, the thing hanging from the fist (a lantern lifted to light the way
                     for everyone ahead): 0 = hand at head height .. 1 = arm almost straight up
    arm=False only closes the hand (Actor.hold(..., pose=False)).  The angles are screen-space for every
    facing (scr_* = 1): seen from the front or back the arm goes out to its own side, in profile it reaches forward."""
    k = ctx.params.get('side', 'r')
    out = {'hand_' + k: ctx.params.get('hand') or 'grip'}
    if not ctx.params.get('arm', True):
        return out
    style = ctx.params.get('style') or 'hang'
    h = ctx.params.get('height')
    if h is None:
        h = {'hang': 0.25, 'side': 0.5, 'up': 0.5, 'chest': 0.35}.get(style, 0.25)
    elif hasattr(h, 'value'):
        h = h.value(ctx.t)                                    # a Track: the hand rises / sinks while it carries
    elif callable(h):
        h = h(ctx.t)
    th = clamp(ctx.face, -2, 2) * math.pi / 2
    c, sn = math.cos(th), math.sin(th)
    own = (1 if k == 'r' else -1) * (1 if c >= 0 else -1)     # the screen side this arm is on (front / back view)
    fwd = 1 if sn >= 0 else -1                                # where "forward" is in profile
    w = clamp((abs(sn) - 0.25) / 0.5)
    w = w * w * (3 - 2 * w)                                   # 0 = front / back view .. 1 = profile
    out['scr_' + k] = 1.0
    if style == 'chest':
        sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
        H = sk.H
        (cx, cy), (mx, my) = sk.point('chest'), sk.point('mouth')
        fx, fy = lerp(cx + own * 0.075 * H, mx + own * 0.055 * H, h), lerp(cy + 0.10 * H, my + 0.035 * H, h)
        px, py = lerp(cx + fwd * 0.17 * H, mx + fwd * 0.085 * H, h), lerp(cy + 0.08 * H, my + 0.035 * H, h)
        A = lerp(100, 118, h)                                 # fingers point inwards (front) / forwards (profile), a little up
        aim = -own * (A if -own == fwd else A + (360 - 2 * A) * w) if w < 1 else fwd * A
        out.update(_hand_to(a, P, ctx, k, (lerp(fx, px, w), lerp(fy, py, w)), aim=wrap(aim)))
        out['arm_%s_z' % k] = 'front' if c > -0.3 else 'back'
        return out
    sh = lerp(own * lerp(22, 62, h), fwd * lerp(14, 62, h), w)
    if style == 'high':
        sh = lerp(own * lerp(118, 152, h), fwd * lerp(116, 150, h), w)
        el = lerp(own * 10, fwd * 10, w)
        out.update({'sh_' + k: sh, 'el_' + k: el, 'wr_' + k: 0.0, 'ph_ua_' + k: 0.0, 'ph_fa_' + k: 0.0,
                    'arm_%s_z' % k: 'front' if c > -0.3 else 'auto', 'sh_tilt': P['sh_tilt'] - (4 if k == 'r' else -4) * (1 - w)})
        return out
    if style == 'up':
        sh = lerp(own * lerp(10, 34, h), fwd * lerp(12, 40, h), w)
        el = lerp(own * lerp(128, 118, h), fwd * lerp(112, 104, h), w)
        ha = lerp(own * 172, fwd * 174, w)
    elif style == 'side':
        el = lerp(own * lerp(34, 48, h), fwd * lerp(44, 40, h), w)
        ha = lerp(own * lerp(70, 100, h), fwd * lerp(72, 100, h), w)
    else:
        el = lerp(own * lerp(-4, 46, h), fwd * lerp(20, 34, h), w)
        ha = lerp(own * 3, fwd * 5, w)
    out.update({'sh_' + k: sh, 'el_' + k: el, 'wr_' + k: ha - (sh + el), 'arm_%s_z' % k: 'front' if c > -0.3 else 'auto'})
    return out


@clip('reach')
def reach(a, u, P, ctx):
    """Put a hand on a world point (pick up / put down / touch).  params: target, side, aim, hand ('grip')."""
    tgt = _world(ctx.params.get('target'), ctx.t)
    k = ctx.params.get('side') or _side_for(a, P, ctx, tgt)
    out = _hand_to(a, P, ctx, k, tgt, ctx.params.get('aim'))
    out['hand_' + k] = ctx.params.get('hand', 'grip')
    out['arm_%s_z' % k] = 'front'
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    far = math.hypot(tgt[0] - sk.sh[k][0], tgt[1] - sk.sh[k][1]) / ((a.spec.dims.uarm + a.spec.dims.farm) * ctx.s)
    if far > 0.92 and ctx.params.get('lean', True):           # lean in when it is at arm's length
        out['lean'] = P['lean'] + clamp((tgt[0] - sk.chest[0]) / sk.H, -0.6, 0.6) * 34 * clamp(far - 0.9, 0, 0.6)
    return out


@clip('cover_mouth')
def cover_mouth(a, u, P, ctx):
    """Hand(s) fly up to cover the mouth.  params: both=False, side."""
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    m = sk.point('mouth')
    out = {}
    sides = ('l', 'r') if ctx.params.get('both') else (ctx.params.get('side', 'r'),)
    for i, k in enumerate(sides):
        sgn = 1 if k == 'r' else -1
        g = (m[0] + sgn * (0.018 if len(sides) == 2 else -0.004) * sk.H, m[1] + (0.012 + 0.02 * i) * sk.H)
        out.update(_hand_to(a, P, ctx, k, g, aim=180 - sgn * (26 if len(sides) == 2 else 14), frac=0.55, bend=sgn))
        out['hand_' + k] = 'flat'
        out['arm_%s_z' % k] = 'front'
    out['shrug'] = max(P['shrug'], 0.7)
    return out


@clip('flinch')
def flinch(a, u, P, ctx):
    """Jump-scare reaction: pop up, recoil away, shoulders up, arms jerk in.  params: away (-1/+1 direction
    to recoil, default away from `source`), source (x, y), strength (1.0), arms=True."""
    st = ctx.params.get('strength', 1.0)
    src = _world(ctx.params.get('source'), ctx.t)
    away = ctx.params.get('away')
    if away is None:
        away = (-1.0 if src[0] > ctx.x else 1.0) if src else 0.0
    hop = math.sin(clamp(u / 0.26) * math.pi) * 0.050 * st            # up and down in a quarter second
    settle = ease_back(clamp((u - 0.05) / 0.45), 2.2)
    out = {'root_dy': P['root_dy'] + hop - 0.012 * st * settle,
           'root_dx': P['root_dx'] + away * 0.035 * st * settle,
           'lean': P['lean'] + away * 9 * st * settle,
           'shrug': lerp(P['shrug'], 1.0, clamp(u / 0.08)),
           'squash': P['squash'] + (-0.13 * math.sin(clamp(u / 0.13) * math.pi) + 0.10 * math.sin(clamp((u - 0.13) / 0.2) * math.pi)) * st}
    if ctx.params.get('arms', True):
        jerk = ease_back(clamp(u / 0.16), 2.6)
        out.update({'sh_l': lerp(P['sh_l'], -24, jerk), 'el_l': lerp(P['el_l'], 128, jerk), 'sh_r': lerp(P['sh_r'], 24, jerk),
                    'el_r': lerp(P['el_r'], -128, jerk), 'hand_l': 'wave' if u < 0.5 else 'fist', 'hand_r': 'wave' if u < 0.5 else 'fist',
                    'wr_l': -20, 'wr_r': 20, 'arm_l_z': 'front', 'arm_r_z': 'front'})
    return out


@clip('cling')
def cling(a, u, P, ctx):
    """Grab hold of another character.  params: target Actor (required), point ('chest')."""
    other = ctx.params['target']
    tp = other.point(ctx.params.get('point', 'chest'), ctx.t)
    sgn = 1.0 if tp[0] >= ctx.x else -1.0
    H = a.spec.dims.H * ctx.s
    out = {'lean': P['lean'] + sgn * 12, 'shrug': 0.9, 'root_dx': P['root_dx'] + sgn * 0.02}
    P2 = dict(P)
    P2.update(out)
    near, farK = ('r', 'l') if sgn > 0 else ('l', 'r')
    out.update(_hand_to(a, P2, ctx, near, (tp[0] - sgn * 0.02 * H, tp[1] + 0.03 * H), aim=sgn * 100, bend=-sgn))
    out.update(_hand_to(a, P2, ctx, farK, (tp[0] - sgn * 0.05 * H, tp[1] - 0.05 * H), aim=sgn * 112, bend=-sgn))
    out.update(hand_l='fist', hand_r='fist', arm_l_z='front', arm_r_z='front')
    return out


@clip('tuck')
def tuck(a, u, P, ctx):
    """Both hands tucked inside the shawl against the cold (the character needs a `shawl`): the arms fold
    across the chest under the cloth and no hand shows.  Layer it over standing or walking
    (`a.gesture('tuck', at=0, hold=None)`); it overrides the walk's arm swing.  params: shiver (0..1)."""
    sv = ctx.params.get('shiver', 0.0) * math.sin(u * 31.0)
    return {'sh_l': 12 + sv, 'el_l': 104, 'sh_r': -12 - sv, 'el_r': -104, 'wr_l': 0, 'wr_r': 0,
            'ph_ua_l': 0.0, 'ph_fa_l': 0.0, 'ph_ua_r': 0.0, 'ph_fa_r': 0.0, 'scr_l': 0.0, 'scr_r': 0.0,
            'fs_ua_l': 1.0, 'fs_fa_l': 1.0, 'fs_ua_r': 1.0, 'fs_fa_r': 1.0,
            'hand_l': 'fist', 'hand_r': 'fist', 'arm_l_z': 'front', 'arm_r_z': 'front',
            'shrug': max(P['shrug'], 0.55), 'tucked': 1.0}


@clip('raise_hand')
def raise_hand(a, u, P, ctx):
    """One hand raised beside the head: a warning finger, a schoolchild owning up, a number shown on the
    fingers.  params: side ('r'), height 0..1 (0 = hand at the shoulder, 1 = arm straight up), hand ('point' |
    'open' | 'flat' | 'fist' | 'wave'), wag (0..1 side-to-side wag of the forearm: "don't you dare"), speed (Hz)."""
    k = ctx.params.get('side', 'r')
    sgn = 1 if k == 'r' else -1
    h = clamp(ctx.params.get('height', 0.5))
    w = ctx.params.get('wag', 0.0) * math.sin(2 * math.pi * ctx.params.get('speed', 2.6) * u)
    return {'sh_' + k: sgn * lerp(62, 150, h), 'el_' + k: sgn * (lerp(112, 22, h) + 13 * w), 'wr_' + k: sgn * 8 * w,
            'hand_' + k: ctx.params.get('hand', 'point'), 'arm_%s_z' % k: 'front', 'sh_tilt': P['sh_tilt'] - sgn * 2}


@clip('measure')
def measure_hands(a, u, P, ctx):
    """Both hands held up in front of the chest, palms facing each other, showing a size ("half the way!").
    params: gap 0..1 (how far apart), chop (0..1: a small downward beat of both hands at the start)."""
    g = clamp(ctx.params.get('gap', 0.5))
    ch = ctx.params.get('chop', 0.0) * math.exp(-u * 3.0) * math.sin(u * 14.0)
    sh, el = lerp(20, 44, g), lerp(118, 96, g) + 10 * ch
    return {'sh_l': -sh, 'el_l': -el, 'sh_r': sh, 'el_r': el, 'wr_l': 0, 'wr_r': 0,
            'ph_ua_l': 0.0, 'ph_fa_l': 0.0, 'ph_ua_r': 0.0, 'ph_fa_r': 0.0,
            'hand_l': 'flat', 'hand_r': 'flat', 'arm_l_z': 'front', 'arm_r_z': 'front'}


@clip('look_back')
def look_back(a, u, P, ctx):
    """Look over the shoulder.  params: dir (+1 screen right / -1 left)."""
    d = ctx.params.get('dir', 1)
    return {'yaw': d * 0.95, 'sh_tilt': P['sh_tilt'] + d * 5, 'lean': P['lean'] - d * 2, 'tilt': -d * 4}


@clip('head_turn')
def head_turn(a, u, P, ctx):
    """Turn the head.  params: yaw relative to the body (0.5 = three-quarter, 1 = over the shoulder), nod, tilt."""
    return {'yaw': ctx.params.get('yaw', 1.0), 'nod': ctx.params.get('nod', P['nod']), 'tilt': ctx.params.get('tilt', P['tilt'])}


@clip('nod')
def nod(a, u, P, ctx):
    """Nod yes.  params: speed (2.2 Hz), amount."""
    return {'nod': P['nod'] + ctx.params.get('amount', 0.45) * max(0.0, math.sin(2 * math.pi * ctx.params.get('speed', 2.2) * u))}


@clip('shake_head')
def shake_head(a, u, P, ctx):
    """Shake the head no.  params: speed (2.6 Hz), amount."""
    return {'yaw': P['yaw'] + ctx.params.get('amount', 0.30) * math.sin(2 * math.pi * ctx.params.get('speed', 2.6) * u)}


@clip('rub_hands')
def rub_hands(a, u, P, ctx):
    """Rub the hands together for warmth in front of the chest."""
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    c = sk.point('chest')
    w = math.sin(2 * math.pi * 3.2 * u) * 0.014 * sk.H
    out = {}
    out.update(_hand_to(a, P, ctx, 'l', (c[0] - 0.006 * sk.H, c[1] + 0.03 * sk.H + w), aim=118, bend=-1))
    out.update(_hand_to(a, P, ctx, 'r', (c[0] + 0.006 * sk.H, c[1] + 0.03 * sk.H - w), aim=-118, bend=1))
    out.update(hand_l='flat', hand_r='flat', arm_l_z='front', arm_r_z='front', shrug=0.6)
    return out


@clip('talk')
def talk(a, u, P, ctx):
    """Small conversational hand beat that follows the voice.  params: side ('r'), env fn(t)->0..1, amount."""
    k = ctx.params.get('side', 'r')
    sgn = 1 if k == 'r' else -1
    env = ctx.params.get('env')
    e = env(ctx.t) if env else 0.5 + 0.5 * math.sin(u * 5)
    am = ctx.params.get('amount', 1.0)
    lift = (0.55 + 0.45 * e) * am
    return {'sh_' + k: lerp(P['sh_' + k], sgn * 16, lift), 'el_' + k: lerp(P['el_' + k], sgn * (84 + 14 * math.sin(u * 3.1)), lift),
            'wr_' + k: sgn * (-12 + 10 * math.sin(u * 4.3)), 'hand_' + k: 'open', 'arm_%s_z' % k: 'front',
            'nod': P['nod'] + 0.10 * e * am}


@clip('strike_match')
def strike_match(a, u, P, ctx):
    """Strike a match on a box and carry the flame to a wick.
    params: light_at (world x, y of the wick, optional), box_side ('l').  Timing (seconds from start):
      0.00-0.45 hands come together   0.45-0.65 first stroke (fails)   0.80-1.00 second stroke -> flare at 1.00
      1.00-1.50 hold the flame up     1.50-2.20 carry it to `light_at`  2.20-2.90 hold on the wick   then return.
    The clip steers the match *head*: it drags along the striker edge of the box and ends exactly on `light_at`;
    the pinching hand follows one match length (props.MATCH_LEN) behind it.
    The Actor.strike_match() helper schedules this clip together with the matchbox / match props and returns the cue times."""
    bk = ctx.params.get('box_side', 'l')
    mk = 'r' if bk == 'l' else 'l'
    sg = 1 if mk == 'r' else -1
    sk = solve(a.spec, P, ctx.x, ctx.y, ctx.s, ctx.face)
    H = sk.H
    s = ctx.s
    Lm = 25.0 * s                                             # props.MATCH_LEN in world units
    c = sk.point('chest')
    box = (c[0] - sg * 0.05 * H, c[1] + 0.11 * H)
    out = {}
    out.update(_hand_to(a, P, ctx, bk, box, aim=sg * 96, bend=-sg))
    out['hand_' + bk] = 'grip'

    def stroke(v):                                            # the head drags outwards along the striker (top edge of the box)
        return (box[0] + sg * (-2.0 + 13.0 * v) * s, box[1] - (7.5 + 2.0 * v * v) * s)
    aim = -sg * 68.0                                          # the stick points inwards and down at the box
    if u < 0.45:
        hd = stroke(0.0)
    elif u < 0.65:
        hd = stroke(ease_out((u - 0.45) / 0.17))
    elif u < 0.80:
        hd = stroke(1 - ease((u - 0.65) / 0.15))
    elif u < 1.00:
        hd = stroke(ease_out((u - 0.80) / 0.15) * 1.25)
    else:
        up = (box[0] + sg * 0.085 * H, box[1] - 0.15 * H)
        k1 = ease((u - 1.00) / 0.35)
        s1 = stroke(1.25)
        hd = (lerp(s1[0], up[0], k1), lerp(s1[1], up[1], k1))
        aim = lerp(aim, -sg * 140.0, k1)                      # flame up, in front of the face
        tgt = ctx.params.get('light_at')
        if tgt is not None and u > 1.50:
            k2 = ease((u - 1.50) / 0.70)
            hd = (lerp(up[0], tgt[0], k2), lerp(up[1], tgt[1], k2) - math.sin(k2 * math.pi) * 0.03 * H)
            S = sk.sh[mk]
            at = _ang(tgt[0] - S[0], tgt[1] - S[1])           # reach along the line shoulder -> wick, never steeper than 40 deg down
            if abs(at) < 50.0:
                at = math.copysign(50.0, at if abs(at) > 1.0 else -sg)
            aim = lerp(-sg * 140.0, _near(-sg * 140.0, at), k2)
            if ctx.params.get('lean', True):
                out['lean'] = P['lean'] + clamp((tgt[0] - c[0]) / H, -0.5, 0.5) * 30 * k2
                out['nod'] = P['nod'] + 0.25 * k2
    r = math.radians(aim)
    p = (hd[0] - math.sin(r) * Lm, hd[1] - math.cos(r) * Lm)  # the pinch point: one match length behind the head
    P2 = dict(P)
    P2.update(out)
    out.update(_hand_to(a, P2, ctx, mk, p, aim=aim, frac=0.95, bend=-sg))      # elbow down beside the ribs
    out['hand_' + mk] = 'pinch'
    z = 'front' if math.cos(clamp(ctx.face, -2, 2) * math.pi / 2) > -0.3 else 'back'     # hidden by the body from behind
    out.update(arm_l_z=z, arm_r_z=z, scr_l=1.0, scr_r=1.0)
    if 'nod' not in out:
        out['nod'] = P['nod'] + 0.3
    return out

# ------------------------------------------------------------------ locomotion
#
# Walking is planned, not cycled: Actor.walk_to() builds a WalkPlan - a path on the ground, a speed profile
# and a list of footfalls - and every frame asks it for the world position of both feet.  A foot that is on
# the ground keeps one world point for its whole stance, so nothing can slide; the walk starts with a half
# step out of the standing position and ends with a closing step into it.

from .rig import foot_rest as _foot_rest, wrap_face as _wrap_face, DEPTH_Y as _DEPTH_Y          # noqa: E402

GROUND_Y = 0.45        # ground foreshortening: a stride of length L towards / away from the camera covers L * GROUND_Y in screen y

#           a = reach of the foot in front of / behind the hip (x H), sf = stance fraction of the cycle,
#           lift, bob (x H), lean (deg), arm swing (deg), elbow flex (deg), pelvis drop, push-off / heel-strike pitch (deg)
#           cadence = cycles per second at the natural speed, glide = how gently a swinging foot starts and stops
#           (1 = from rest; a running foot must leave the ground at speed or the leg would have to stretch)
GAITS = {
    'walk':  dict(a=0.125, sf=0.55, lift=0.050, bob=0.014, lean=3.5, swing=26.0, elb=14.0, drop=0.945, push=14.0, heel=16.0, cadence=1.55, glide=0.85),
    'run':   dict(a=0.190, sf=0.36, lift=0.110, bob=0.045, lean=13.0, swing=46.0, elb=82.0, drop=0.900, push=24.0, heel=8.0, cadence=2.6, glide=0.35),
    'sneak': dict(a=0.100, sf=0.56, lift=0.070, bob=0.012, lean=10.0, swing=10.0, elb=60.0, drop=0.860, push=5.0, heel=0.0, cadence=0.9, glide=1.0),
}
WALK_STANCE = 0.05     # half the distance between the feet while walking (x H); standing poses use their own foot_l / foot_r


def _gait(run=False, sneak=False):
    return GAITS['run' if run else 'sneak' if sneak else 'walk']


def cycle_length(spec, run=False, sneak=False):
    """Ground distance covered by one full walk cycle (two steps) at scale 1."""
    g = _gait(run, sneak)
    return 2 * g['a'] / g['sf'] * spec.dims.H


def default_speed(spec, run=False, sneak=False):
    """Natural speed in world units / second (along the ground) at scale 1."""
    return cycle_length(spec, run, sneak) * _gait(run, sneak)['cadence'] * (1.15 if spec.age in ('tot', 'child') else 0.9 if spec.age == 'elder' else 1.0)


def ground_dist(p, q):
    """Distance between two world points measured on the ground (screen y is foreshortened by GROUND_Y)."""
    return math.hypot(q[0] - p[0], (q[1] - p[1]) / GROUND_Y)


def path_facing(dx, dy):
    """Body facing of somebody who walks along the screen vector (dx, dy): +1 right, -1 left, 0 towards the
    camera (down the screen), 2 away from it, anything in between for diagonals."""
    return _wrap_face(math.degrees(math.atan2(dx, dy / GROUND_Y)) / 90.0)


def face_delta(f0, f1):
    """Shortest turn from facing f0 to f1, in (-2, 2]."""
    return _wrap_face(f1 - f0)


def _round_corners(pts, cut):
    """Polyline -> polyline whose interior corners are replaced by short arcs (quadratic Beziers)."""
    if len(pts) < 3:
        return list(pts)
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c_ = pts[i - 1], pts[i], pts[i + 1]
        la, lc = ground_dist(a, b), ground_dist(b, c_)
        if la < 1e-6 or lc < 1e-6:
            continue
        ka = min(cut, la * (0.5 if i > 1 else 0.8)) / la
        kc = min(cut, lc * (0.5 if i < len(pts) - 2 else 0.8)) / lc
        p0 = (b[0] + (a[0] - b[0]) * ka, b[1] + (a[1] - b[1]) * ka)
        p2 = (b[0] + (c_[0] - b[0]) * kc, b[1] + (c_[1] - b[1]) * kc)
        n = 6
        for j in range(n + 1):
            u = j / n
            out.append(((1 - u) ** 2 * p0[0] + 2 * u * (1 - u) * b[0] + u * u * p2[0],
                        (1 - u) ** 2 * p0[1] + 2 * u * (1 - u) * b[1] + u * u * p2[1]))
    out.append(pts[-1])
    res = [out[0]]
    for p in out[1:]:
        if ground_dist(res[-1], p) > 1e-4:
            res.append(p)
    return res


def _smin(a, b, k):
    """Smooth minimum (no kink where the two limits cross)."""
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


class WalkPlan:
    """One walk: the root path, its timing and every footfall.  Built by Actor.walk_plan(); pure data, so any
    frame can be evaluated in any order.

    Clock: phi = (t - t0) / tau counts steps.  Step k (1..N) swings while phi is in [k - 1, k - 1 + q]; the feet
    alternate.  The root runs along the path with a trapezoid speed profile (accelerating over about two steps,
    stopping over about two), and each footfall is put half way between where the root is when that foot lands
    and where it is when the foot lifts again - so a foot is never further from the hip than the leg can reach,
    the first step comes out as a half step and the last one closes the feet."""

    def __init__(self, spec, pts, t0, s0, s1, face0, face_end=None, speed=None, dur=None, run=False, sneak=False, carry=None):
        self.spec, self.t0, self.carry = spec, float(t0), carry
        self.run, self.sneak = run, sneak
        g = self.g = _gait(run, sneak)
        H = spec.dims.H
        sm = 0.5 * (s0 + s1)
        self.L0 = g['a'] / g['sf'] * H * sm                         # nominal step (half a cycle) on the ground
        self.pts = _round_corners([(float(p[0]), float(p[1])) for p in pts], 0.7 * self.L0)
        self.S = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            self.S.append(self.S[-1] + ground_dist(a, b))
        self.D = D = self.S[-1]
        self.s0, self.s1 = float(s0), float(s1)
        self.seg_face = [path_facing(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.pts, self.pts[1:])]
        self.face0 = float(face0)
        self.face_end = self.seg_face[-1] if face_end is None else float(face_end)
        # ---- step clock
        sf = g['sf']
        q = 2 * (1 - sf)
        self.q, self.q1, self.qn1, self.qn = q, min(q, 0.9), min(q, 1.0), min(q, 0.9)
        self.rs = 2 * (1.5 - sf)
        psi1 = 1.5 + self.qn - self.qn1
        self.re = 1.08 * psi1 * psi1 / (2 * sf)
        best = None
        for n in range(2, int(D / self.L0) + 8):
            L = D / self._total(n - 1 + self.qn + 0.5)
            if best is None or abs(math.log(L / self.L0)) < abs(math.log(best[1] / self.L0)):
                best = (n, L)
            if L < self.L0:
                break
        self.N, self.L = best
        self.PHI = self.N - 1 + self.qn + 0.5
        self.total = self._total(self.PHI)
        peak = min(1.0, self.PHI / (self.rs + self.re))            # a short walk never reaches full speed
        self.k_amp = clamp(self.L / self.L0 * peak, 0.3, 1.0)       # ... and shuffles move the body less
        v = (speed or default_speed(spec, run, sneak)) * sm
        if dur is not None:
            self.tau = max(dur, 0.05) / self.PHI
        else:
            self.tau = max(self.L, 0.62 * self.L0) / v              # steps never come quicker than ~1.6x the natural cadence
        self.dur = self.PHI * self.tau
        self.t1 = self.t0 + self.dur
        self.speed = self.L / self.tau                              # steady ground speed actually used
        # ---- footfalls (centre line; the lateral offsets are added by set_rests)
        self.lift_phi = [k - 1.0 for k in range(1, self.N + 1)]
        self.land_phi = [k - 1 + (self.q1 if k == 1 else self.qn if k == self.N else self.qn1 if k == self.N - 1 else q)
                         for k in range(1, self.N + 1)]
        self.fall = []
        for k in range(1, self.N + 1):
            if k >= self.N - 1:
                self.fall.append(D)
            else:
                self.fall.append(0.5 * (self.sigma(self.land_phi[k - 1]) + self.sigma(self.lift_phi[k + 1])))
        self.first = 'r'
        self.steps = None
        self._sig = None

    # ---- timing ----
    def _total(self, PHI):
        rs, re = self.rs, self.re
        if rs + re <= PHI:
            return PHI - 0.5 * (rs + re)
        ps = PHI * rs / (rs + re)
        return ps * ps / (2 * rs) + (PHI - ps) ** 2 / (2 * re)

    def _W(self, phi):
        PHI, rs, re = self.PHI, self.rs, self.re
        phi = clamp(phi, 0.0, PHI)
        if rs + re <= PHI:
            if phi < rs:
                return phi * phi / (2 * rs)
            if phi <= PHI - re:
                return phi - 0.5 * rs
            return self.total - (PHI - phi) ** 2 / (2 * re)
        ps = PHI * rs / (rs + re)
        if phi < ps:
            return phi * phi / (2 * rs)
        return self.total - (PHI - phi) ** 2 / (2 * re)

    def speed_frac(self, phi):
        """Root speed at step clock phi as a fraction of the steady speed (0 at both ends)."""
        return max(0.0, min(phi / self.rs, 1.0, (self.PHI - phi) / self.re))

    def sigma(self, phi):
        """Ground distance travelled by the root at step clock phi."""
        if phi >= self.PHI:
            return self.D
        return self.D * self._W(phi) / self.total

    def phi_of(self, sig):
        """Inverse of sigma()."""
        if sig <= 0:
            return 0.0
        if sig >= self.D:
            return self.PHI
        lo, hi = 0.0, self.PHI
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.sigma(mid) < sig:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def time_of(self, sig):
        return self.t0 + self.phi_of(sig) * self.tau

    # ---- path ----
    def _seg(self, sig):
        S = self.S
        lo, hi = 0, len(S) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if S[mid] <= sig:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def at_dist(self, sig):
        """(x, y) on the path after `sig` units of ground distance."""
        sig = clamp(sig, 0.0, self.D)
        j = self._seg(sig)
        a, b = self.pts[j], self.pts[j + 1]
        u = (sig - self.S[j]) / max(self.S[j + 1] - self.S[j], 1e-9)
        return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)

    def scale_at(self, sig):
        """Character scale at ground distance sig (follows screen y, i.e. depth; linear in distance on a level path)."""
        y0, y1 = self.pts[0][1], self.pts[-1][1]
        if abs(y1 - y0) > 1.0:
            u = (self.at_dist(sig)[1] - y0) / (y1 - y0)
        else:
            u = sig / self.D
        return self.s0 + (self.s1 - self.s0) * u

    def root(self, t):
        """Root (x, y) at time t (stands at the start before t0 and at the target after t1)."""
        return self.at_dist(self.sigma((t - self.t0) / self.tau))

    def face_at(self, sig):
        return self.seg_face[self._seg(clamp(sig, 0.0, self.D - 1e-9))]

    # ---- footfalls ----
    def set_rests(self, rest0, rest1):
        """rest0 / rest1: {'l': (x, y), 'r': (x, y)} standing positions of the feet at the start and at the target
        (rig.foot_rest).  Fixes which foot goes first and the world point of every footfall."""
        d0 = (self.pts[1][0] - self.pts[0][0], (self.pts[1][1] - self.pts[0][1]) / GROUND_Y)
        adv = {k: rest0[k][0] * d0[0] + rest0[k][1] / GROUND_Y * d0[1] for k in 'lr'}
        if abs(adv['l'] - adv['r']) > 1e-6 * (abs(d0[0]) + abs(d0[1])) * self.spec.dims.H:
            self.first = 'l' if adv['l'] > adv['r'] else 'r'       # the foot that is already ahead opens the walk
        else:
            self.first = 'l' if rest0['l'][1] < rest0['r'][1] else 'r'      # tie: the far foot, the near one stays in view
        other = 'r' if self.first == 'l' else 'l'
        self.rest0, self.rest1 = rest0, rest1
        g, H, N = self.g, self.spec.dims.H, self.N
        cur = {'l': rest0['l'], 'r': rest0['r']}
        steps = {'l': [], 'r': []}
        for k in range(1, N + 1):
            f = self.first if k % 2 == 1 else other
            if k >= N - 1:
                to = rest1[f]
            else:
                sig = self.fall[k - 1]
                p = self.at_dist(sig)
                lat = (-WALK_STANCE if f == 'l' else WALK_STANCE)
                to = _foot_rest(self.spec, {'foot_' + f: (lat, 0.0)}, f, p[0], p[1], self.scale_at(sig), self.face_at(sig))
            fr = cur[f]
            ln = ground_dist(fr, to)
            kk = clamp(ln / (2 * self.L0), 0.0, 1.0)
            last = k >= N - 1
            steps[f].append(dict(p0=self.lift_phi[k - 1], p1=self.land_phi[k - 1], a=fr, b=to,
                                 lift=g['lift'] * (0.35 + 0.65 * kk),
                                 push=g['push'] * kk * (0.0 if k == 1 else 1.0),      # pitch when the foot leaves the ground
                                 heel=-g['heel'] * kk * (0.35 if last else 1.0),      # pitch when it lands
                                 kick=22.0 * (0.4 + 0.6 * kk)))
            cur[f] = to
        self.steps = steps
        return self

    def foot(self, k, phi):
        """Foot k at step clock phi -> ((x, y) ground point, lift x H, sagittal pitch in degrees)."""
        st = self.steps[k]
        prev = None
        for i, sp in enumerate(st):
            if phi < sp['p0']:
                break
            prev = i
        nxt = st[prev + 1] if prev is not None and prev + 1 < len(st) else (st[0] if prev is None and st else None)
        if prev is None:                                            # still standing where the walk found it
            pos, pitch = self.rest0[k], 0.0
            land = 0.0
        else:
            sp = st[prev]
            if phi < sp['p1']:                                      # swinging
                v = (phi - sp['p0']) / (sp['p1'] - sp['p0'])
                e = v - self.g['glide'] * math.sin(2 * math.pi * v) / (2 * math.pi)
                sn = math.sin(math.pi * v)
                pos = (sp['a'][0] + (sp['b'][0] - sp['a'][0]) * e, sp['a'][1] + (sp['b'][1] - sp['a'][1]) * e)
                return pos, sp['lift'] * sn ** 1.2, lerp(sp['push'], sp['heel'], v) + sp['kick'] * sn
            pos, land = sp['b'], sp['p1']
            pitch = sp['heel'] * (1 - ease((phi - land) / 0.28))      # heel strike, then flat on the ground
        if nxt is not None and nxt['push']:
            w0 = max(land + 0.28, nxt['p0'] - 0.42)
            if phi > w0:
                pitch += nxt['push'] * ease((phi - w0) / max(nxt['p0'] - w0, 1e-6))   # heel comes up before the foot leaves
        return pos, 0.0, pitch

    # ---- per-frame keys ----
    def keys(self, t, P, x, y, s, face):
        """Rig keys of this walk at time t for a body whose pose so far is P and whose root is at (x, y), scale s."""
        phi = clamp((t - self.t0) / self.tau, 0.0, self.PHI)
        g, d = self.g, self.spec.dims
        H = d.H * s
        rx, ry = self.at_dist(self.sigma(phi))
        ox, oy = x - rx, y - ry                                     # a Puppet is not where its own plan says
        if abs(ox) + abs(oy) < 1e-6:
            ox = oy = 0.0
        amp = min(ease(phi), ease(self.PHI - phi))
        ka = amp * self.k_amp
        out = {}
        feet = {}
        for k in 'lr':
            pos, lift, pitch = self.foot(k, phi)
            pos = (pos[0] + ox, pos[1] + oy)
            feet[k] = (pos, lift)
            out['footw_' + k] = pos
            out['lift_' + k] = lift
            out['step_' + k] = (0.0, 0.0)
            out['ft_' + k] = pitch
            out['plant_' + k] = lerp(P['plant_' + k], 1.0, ease(phi * 2.5))
            out['kbend_' + k] = 0.0
        # body: bob, weight shift, counter-rotation, lean
        c, sn = math.cos(face * math.pi / 2), math.sin(face * math.pi / 2)
        lat2 = 1.0 if self.first == 'l' else -1.0                   # side of the foot that carries the first step
        sw = math.sin(math.pi * phi)
        ph0 = (1 - self.q) * 0.5
        if self.run:
            bob = 0.5 * (1 + math.cos(2 * math.pi * (phi + ph0)))  # highest in the flight phase
        else:
            bob = 0.5 * (1 - math.cos(2 * math.pi * (phi + ph0)))  # lowest when both feet are down
        pel = lerp(P['pelvis'], g['drop'] + g['bob'] * bob, ka if not self.run else amp)
        rdx = P['root_dx'] + 0.012 * lat2 * c * sw * ka
        # ... and never higher than the legs can reach (this is what makes the body sink into a long stride)
        al = min(ease(phi * 2), ease((self.PHI - phi) * 2))        # (not while still standing: no pop at either end)
        hx, leg = x + rdx * H, (d.thigh + d.shin) * s * (1 - 0.015 * al)
        nom = pel
        wp = ease((abs(sn) - 0.28) / 0.40)                          # a little wider than the rig's own profile blend
        for k, side in (('l', -1.0), ('r', 1.0)):
            (fx, fy), lift = feet[k]
            gx = fx - (hx + side * d.hw * s * c)                    # from the hip joint, on the ground
            gy = (fy - (y - side * WALK_STANCE * H * sn * _DEPTH_Y)) / GROUND_Y
            dd = gx * gx + gy * gy
            lim = (d.foot_h * s + lift * H + math.sqrt(max(leg * leg - dd, (0.45 * leg) ** 2))) / (d.hip_h * s)
            if wp > 0.0:                                            # side views: the rig's legs are rigid on screen
                hzd = -side * d.hw * s * sn * _DEPTH_Y * 0.5        # (hip depth offset, as in rig.solve)
                py = fy - d.foot_h * s - lift * H - hzd - math.sqrt(max(leg * leg - gx * gx, (0.45 * leg) ** 2))
                lim = lerp(lim, min(lim, (y - P['root_dy'] * H - py) / (d.hip_h * s)), wp)
            pel = _smin(pel, lim, 0.012)
        out['pelvis'] = lerp(nom, pel, al)
        out['root_dx'] = rdx
        out['sh_tilt'] = P['sh_tilt'] + 2.5 * lat2 * sw * ka * (1 - 0.5 * abs(sn))
        out['lean'] = P['lean'] + g['lean'] * sn * ease(self.speed_frac(phi)) * self.k_amp
        # arms swing against the legs (body space; the rig turns them for the view)
        cs = math.cos(math.pi * phi)
        for k in 'lr':
            if self.carry and k in self.carry:                  # 'l' | 'r' | 'lr'
                continue
            a_ = g['swing'] * cs * (1.0 if k == self.first else -1.0) * ka
            out['ph_ua_' + k] = P['ph_ua_' + k] + a_
            out['ph_fa_' + k] = P['ph_fa_' + k] + a_ + (g['elb'] + 8.0 * max(0.0, a_ / g['swing'])) * (amp if self.run or self.sneak else ka)
            out['scr_' + k] = P['scr_' + k] * (1 - amp)
            if self.run and amp > 0.5:
                out['hand_' + k] = 'fist'
        return out


def walk_keys(plan: WalkPlan, t, P, x, y, s, face):
    """Rig keys of a planned walk at time t (see WalkPlan.keys)."""
    return plan.keys(t, P, x, y, s, face)
