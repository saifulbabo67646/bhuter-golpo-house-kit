"""actor.py - a character on a timeline: keyed poses, gestures, walking, looking, emotions, lip-sync.

    a = Actor(cast['tukai'], x=500, y=610, pose='sit_cross')
    a.walk_to(700, at=1.0)                    # planted-foot walk, returns the arrival time
    a.pose('sit_cross', at=3.2, dur=0.7)      # change the base pose (overlapping action is automatic)
    a.gesture('point', at=5.0, hold=1.5, target=(980, 240))
    a.look(other_actor, at=5.2)               # gaze + head turn
    a.emote('scared', at=5.3)
    a.say(t0, lip_track(wav, text_bn))        # lip-sync (Shot.say does this for you)

All times are seconds on the shot's clock.  Everything is a pure function of time: frames can be
rendered in any order and in parallel.  Key the timeline of one actor in chronological order.
"""
from __future__ import annotations

import bisect
import math
import cairo

from .gfx import Canvas, clamp, lerp, ease, pulse, hash01, vnoise, EASES
from .rig import (CharacterSpec, POSE_DEFAULTS, Face, Skel, solve, draw_character, emotion, eye_points, ik2, wrap,
                  _ang, VISEMES, facing_cs, wrap_face)
from .poses import POSES, CLIPS, Ctx, walk_keys, cycle_length, default_speed, _world, elbow_bend
from .stage import PROPS, draw_prop

GHOST_DESAT = 0.6           # how far self-lit ghosts are pulled to grey when drawn (0 = full colour)

FPS = 24.0

# ------------------------------------------------------------------ tracks

def blend(a, b, u):
    """Interpolate numbers, tuples and dicts; switch anything else half way."""
    if u <= 0:
        return a
    if u >= 1:
        return b
    ta = type(a)
    if ta is bool or type(b) is bool:
        return b if u >= 0.5 else a
    if ta in (float, int) and type(b) in (float, int):
        return a + (b - a) * u
    if ta is tuple and type(b) is tuple and len(a) == len(b) and all(type(v) in (float, int) for v in a + b):
        return tuple(x + (y - x) * u for x, y in zip(a, b))
    if ta is dict and type(b) is dict:
        return {k: blend(a.get(k, b[k]), b[k], u) for k in b}
    return b if u >= 0.5 else a


class Track:
    """A keyed channel.  key(t, v, dur) starts moving towards v at time t and arrives at t + dur."""

    def __init__(self, default):
        self.default = default
        self.keys = []            # [t, value, dur, ease_fn, v0]
        self._times = []
        self._dirty = False

    def key(self, t, value, dur=0.0, ease_='ease'):
        fn = EASES[ease_] if isinstance(ease_, str) else ease_
        self.keys.append([float(t), value, max(0.0, float(dur)), fn, None])
        self._dirty = True
        return self

    def _prep(self):
        self.keys.sort(key=lambda k: k[0])
        prev = None
        for k in self.keys:
            k[4] = self.default if prev is None else self._eval(prev, k[0])
            prev = k
        self._times = [k[0] for k in self.keys]
        self._dirty = False

    @staticmethod
    def _eval(k, t):
        if k[2] <= 0 or t >= k[0] + k[2]:
            return k[1]
        return blend(k[4], k[1], k[3]((t - k[0]) / k[2]))

    def value(self, t):
        if self._dirty:
            self._prep()
        i = bisect.bisect_right(self._times, t) - 1
        if i < 0:
            return self.default
        return self._eval(self.keys[i], t)

    def last_time(self):
        return max((k[0] + k[2] for k in self.keys), default=0.0)


# -- walking -------------------------------------------------------------------------
from .poses import WalkPlan, face_delta                       # noqa: E402
from .rig import foot_rest, wrap_face                         # noqa: E402


def _walk_ease(plan, ta, tb, sa, sb):
    """Ease for one path segment of a planned walk: time fraction of [ta, tb] -> fraction of the ground
    distance [sa, sb] covered, so that keyed tracks follow WalkPlan.root() exactly."""
    def fn(u):
        u = clamp(u)
        if u >= 1.0:
            return 1.0
        return clamp((plan.sigma((ta + (tb - ta) * u - plan.t0) / plan.tau) - sa) / max(sb - sa, 1e-9))
    return fn


def _key_turn(track, t, f0, f1, dur, ease_='ease'):
    """Key a body turn from facing f0 to f1 the short way round, starting at t.  Facing values stay inside
    [-2, 2]: a turn through the back view jumps from +2 to -2 (the same drawing).  Returns the facing reached."""
    dl = face_delta(f0, f1)
    end = f0 + dl
    if abs(dl) < 1e-6:
        return f0
    if -2.0 <= end <= 2.0:
        track.key(t, end, dur, ease_)
        return end
    seam = 2.0 if end > 2.0 else -2.0
    u = (seam - f0) / dl
    lin = ease_ == 'linear'
    track.key(t, seam, dur * u, 'linear' if lin else 'in')
    track.key(t + dur * u, -seam, 0.0)
    track.key(t + dur * u, end - 2 * seam, dur * (1 - u), 'linear' if lin else 'out')
    return end - 2 * seam


class _Overlay:
    __slots__ = ('t0', 't1', 'fin', 'fout', 'fn', 'params', 'name')

    def weight(self, t):
        if t <= self.t0 or t >= self.t1:
            return 0.0
        return min(ease((t - self.t0) / self.fin) if self.fin > 0 else 1.0,
                   ease((self.t1 - t) / self.fout) if self.fout > 0 else 1.0)


class _Hold:
    """Something carried in a hand."""
    __slots__ = ('prop', 'hand', 't0', 't1', 'state', 'swing', 'rot', 'scale', 'tracks', 'carry', 'grip', 'ov')


def _hold_frame(h, sk, swing):
    """Where a carried prop sits: (x, y, rotation deg, scale, flip, hand angle).  (x, y) is the hand's
    attach point (Skel.grip) and the prop is drawn with its own grip point there.  swing = pendulum angle."""
    pd = PROPS[h.prop]
    gx, gy, ha = sk.grip(h.hand, pd.hand)
    if h.carry == 'hang':
        ang = swing + h.rot
    elif h.carry == 'rigid':
        ang = 180.0 - ha + h.rot
    else:                                                    # 'upright'
        ang = h.rot
    # an off-centre handle (cup ear, kupi ring, plate rim) faces the wrist
    flip = h.carry != 'rigid' and h.grip[0] != 0 and (sk.wr[h.hand][0] - gx) * h.grip[0] < 0
    return gx, gy, ang, h.scale * sk.s, flip, ha

# joint groups for overlapping action: (delay s, ease)
_DELAY = {}
for _k in POSE_DEFAULTS:
    base = _k.rsplit('_', 1)[0] if _k[-2:] in ('_l', '_r') else _k
    if base in ('sh', 'fs_ua', 'ph_ua'):
        _DELAY[_k] = (0.03, 'ease')
    elif base in ('el', 'fs_fa', 'ph_fa'):
        _DELAY[_k] = (0.07, 'back')
    elif base in ('wr', 'hand'):
        _DELAY[_k] = (0.10, 'back')
    elif base in ('neck', 'tilt', 'yaw', 'nod'):
        _DELAY[_k] = (0.05, 'ease')
    else:
        _DELAY[_k] = (0.0, 'ease')


class State:
    """Everything needed to draw an actor at one instant."""
    __slots__ = ('sk', 'face', 'lag', 'alpha', 'rot', 'x', 'y', 't', 'swing', 'cloth')

# ------------------------------------------------------------------ actor

class Actor:
    def __init__(self, spec: CharacterSpec, x=640.0, y=600.0, face=0.0, pose='stand', scale=1.0, name=None, **pose_params):
        self.spec = spec
        self.name = name or spec.name
        self.seed = (spec.seed * 7919 + sum(ord(c) for c in self.name)) % 100003
        self.pos = Track((float(x), float(y)))
        self.facing = Track(float(face))
        self.ch = {'scale': Track(float(scale)), 'alpha': Track(float(spec.alpha)), 'rot': Track(0.0), 'light': Track(1.0),
                   'tremble': Track(0.0), 'glow': Track(float(spec.glow)), 'visible': Track(1.0), 'breath': Track(1.0), 'idle': Track(1.0)}
        P0 = self._normalize(pose, face, pose_params)
        self.reaches = [(-1e9, 1e-3, P0.pop('_reach'))]      # (time, blend-in, IK hand targets of the base pose)
        self.base = {k: Track(P0[k]) for k in POSE_DEFAULTS}
        self.overlays = []
        self.walks = []            # WalkPlan objects (poses.py), sorted by start time
        self.depth_scale = 0.0016  # perspective: growth per world unit walked down the screen (0 = none)
        self.looks = []            # [t, target, dur, head]
        self.emo = Track(emotion('neutral'))
        self.speech = []           # (t0, t1, env[(open, wide, teeth, press)], fps)
        self.mouth = Track((0.0, 0.0, 0.0, 0.0))
        self.blinks = []
        self.holds = []
        self.z = None              # draw-order override (default: ground y)
        self._cache = {}
        self._skc = {}
        self._busy = False

    # -- building the timeline ------------------------------------------------------
    def _normalize(self, p, face, params=None):
        """Pose name / dict / function -> full numeric pose (IK reach targets resolved)."""
        if isinstance(p, str):
            p = POSES[p]
        if callable(p):
            p = p(self.spec, **(params or {}))
        P = dict(POSE_DEFAULTS)
        reach, aim = {}, {}
        for k, v in p.items():
            if k.startswith('reach_'):
                reach[k[-1]] = v
            elif k.startswith('aim_'):
                aim[k[-1]] = v
            else:
                P[k] = v
        d = self.spec.dims
        sk = solve(self.spec, P, 0.0, 0.0, 1.0, face)
        if reach:
            self._reach_ik(P, sk, reach, aim, 1.0, 1.0)
            sk = solve(self.spec, P, 0.0, 0.0, 1.0, face)
        c_ = sk.c
        for k in ('l', 'r'):
            if P['plant_' + k] < 0.5:                                    # FK pose: remember where the foot ends up
                an = sk.an[k]
                P['foot_' + k] = (an[0] * c_ / (c_ * c_ + 0.15) / d.H, (-an[1] - d.foot_h) / d.H)
        P['_reach'] = (reach, aim) if reach else None
        return P

    def _reach_ik(self, P, sk, reach, aim, s, w):
        """Resolve a pose's IK hand targets ('reach_l': (point, dx, dy)) for the skeleton as it is now: the arm
        becomes screen-space (scr = 1) with fresh shoulder / elbow angles, blended in by w."""
        d = self.spec.dims
        for k, (pt, dx, dy) in reach.items():
            tp = sk.point(pt)
            a1, a2 = ik2(sk.sh[k], (tp[0] + dx * sk.H, tp[1] + dy * sk.H), d.uarm * s * P['fs_ua_' + k],
                         d.farm * s * P['fs_fa_' + k], elbow_bend(k, sk.face))
            wr = wrap(aim[k] - (a1 + a2)) if k in aim else P['wr_' + k]
            if w >= 0.999:
                P['sh_' + k], P['el_' + k], P['wr_' + k], P['scr_' + k] = a1, a2, wr, 1.0
            else:
                P['sh_' + k] += wrap(a1 - P['sh_' + k]) * w
                P['el_' + k] += wrap(a2 - P['el_' + k]) * w
                P['wr_' + k] += wrap(wr - P['wr_' + k]) * w
                P['scr_' + k] = lerp(P['scr_' + k], 1.0, w)

    def pose(self, name, at=0.0, dur=0.5, **params):
        """Change the base pose (name from poses.POSES, or a dict of rig keys)."""
        P = self._normalize(name, self.facing.value(at + dur), params)
        rc = P.pop('_reach')
        self.reaches.append((float(at), max(float(dur), 1e-3), rc))
        self.reaches.sort(key=lambda r: r[0])
        for k, v in P.items():
            dl, es = _DELAY[k]
            self.base[k].key(at + dl * min(1.0, dur / 0.4), v, dur, es)
        return at + dur

    def set(self, channel, value, at=0.0, dur=0.0):
        """Key a raw channel: scale, alpha, rot (whole-body rotation, deg), light (brightness), tremble (0..1),
        glow (eye glow 0..1), visible, breath - or any rig pose key (e.g. 'lean', 'shrug', 'sh_l')."""
        (self.ch[channel] if channel in self.ch else self.base[channel]).key(at, value, dur)
        return self

    def face_to(self, face, at=0.0, dur=0.35):
        """Turn the body on the spot: 0 front, +-0.5 three-quarter, +-1 profile, +-2 back to camera.  The turn
        takes the short way round and passes through every view in between (allow ~0.35 s per quarter turn);
        the feet shuffle round with it, cloth and hair trail."""
        _key_turn(self.facing, at, self.facing.value(at), wrap_face(float(face)), dur)
        return at + dur

    def move_to(self, x, y=None, at=0.0, dur=0.5, ease_='ease'):
        """Glide to a position without a walk cycle (scooting while seated, being pulled, ghosts drifting)."""
        y = self.pos.value(at)[1] if y is None else y
        self.pos.key(at, (float(x), float(y)), dur, ease_)
        return at + dur

    def walk_plan(self, x, y=None, at=0.0, speed=None, dur=None, run=False, sneak=False, then_face=None, carry=None,
                  via=None, scale_to=None, depth=True):
        """Plan a walk without keying it (same arguments as walk_to).  Returns a poses.WalkPlan - .t1 is the
        arrival time, .root(t) the planned position - or None when there is nowhere to go.
        staging.walk_together() uses this to try departures before committing them with walk_commit()."""
        p0 = self.pos.value(at)
        y = p0[1] if y is None else y
        pts = [(float(p0[0]), float(p0[1]))]
        for p in list(via or []) + [(x, y)]:
            p = (float(p[0]), float(p[1]))
            if math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) >= 1.0:
                pts.append(p)
        if len(pts) < 2:
            return None
        s0 = self.ch['scale'].value(at)
        if scale_to is not None:
            s1 = float(scale_to)
        elif depth and self.depth_scale:
            s1 = s0 * math.exp(self.depth_scale * (pts[-1][1] - pts[0][1]))
        else:
            s1 = s0
        f0 = self.facing.value(at)
        return WalkPlan(self.spec, pts, at, s0, s1, f0, then_face, speed, dur, run, sneak, carry)

    def walk_commit(self, w):
        """Key a WalkPlan made by walk_plan() on this actor's timeline.  Returns the arrival time."""
        ts = [w.time_of(S) for S in w.S]
        ts[0], ts[-1] = w.t0, w.t1
        n = len(w.pts) - 1
        for j in range(n):                                           # root position (and scale) follow the path exactly
            fn = _walk_ease(w, ts[j], ts[j + 1], w.S[j], w.S[j + 1])
            self.pos.key(ts[j], w.pts[j + 1], ts[j + 1] - ts[j], fn)
            if w.s1 != w.s0:
                self.ch['scale'].key(ts[j], w.scale_at(w.S[j + 1]), ts[j + 1] - ts[j], fn)
        # body facing: turn into the path, follow its corners, turn to then_face over the last step
        cur = wrap_face(w.face0)
        if cur != w.face0:
            self.facing.key(w.t0, cur, 0.0)
        turns = []                                                   # (start, duration, facing) of the corner turns
        for j in range(1, n):
            if abs(face_delta(w.seg_face[j - 1], w.seg_face[j])) > 1e-4:
                h = min(0.15, 0.5 * (ts[j] - ts[j - 1]), 0.5 * (ts[j + 1] - ts[j]))
                turns.append((ts[j] - h, 2 * h, w.seg_face[j]))
        t_free = turns[0][0] if turns else w.t1
        d0 = min(0.3 * max(1.0, abs(face_delta(cur, w.seg_face[0]))), max(0.02, t_free - w.t0), 0.6 * w.dur)
        cur = _key_turn(self.facing, w.t0, cur, w.seg_face[0], d0)
        for (ta, da, f) in turns:
            cur = _key_turn(self.facing, ta, cur, f, da, 'linear')
        t_busy = max(turns[-1][0] + turns[-1][1] if turns else 0.0, w.t0 + d0)
        de = min(0.35 * max(1.0, 0.8 * abs(face_delta(cur, w.face_end))), 1.3 * w.tau, max(0.02, w.t1 - t_busy))
        _key_turn(self.facing, w.t1 - de, cur, w.face_end, de)
        self.walks.append(w)
        self.walks.sort(key=lambda w_: w_.t0)
        return w.t1

    def walk_to(self, x, y=None, at=0.0, speed=None, dur=None, run=False, sneak=False, then_face=None, carry=None,
                via=None, scale_to=None, depth=True):
        """Walk (or run / sneak) to (x, y), optionally through the waypoints via=[(x, y), ...] without stopping.

        The walk is planned footfall by footfall: a half step out of the standing position, alternating full
        steps, a closing step into the standing position at the target.  A foot on the ground keeps its world
        point, so feet never slide - also not during the first and the last step.  The body faces along the
        path (true angle: +-1 across the screen, 0 towards the camera, 2 away from it) and turns to `then_face`
        during the last step if that is given.

        speed    ground units/s at scale 1 (default: natural for the character) - or give dur (seconds).
                 Distances along screen y count 1 / poses.GROUND_Y times as long (the ground is foreshortened).
        carry    'l' | 'r': that arm holds something and stays out of the arm swing.
        depth    walking down the screen (towards the camera) makes the character grow by `self.depth_scale`
                 per world unit, walking up the screen shrinks it; scale_to=... forces the scale on arrival,
                 depth=False keeps the scale.
        Returns the arrival time (feet together, facing reached)."""
        w = self.walk_plan(x, y, at, speed, dur, run, sneak, then_face, carry, via, scale_to, depth)
        if w is None:
            if then_face is not None:
                return self.face_to(then_face, at)
            return at
        return self.walk_commit(w)

    def _walk_rests(self, w):
        """Give a plan the standing positions of the feet at its start and its target (again whenever the base
        pose was keyed since, so a pose change at the arrival time is met exactly)."""
        sig = (len(self.base['foot_l'].keys), len(self.base['foot_r'].keys))
        if w._sig != sig:
            rests = []
            for tt, p, s, f in ((w.t0, w.pts[0], w.s0, w.face0), (w.t1, w.pts[-1], w.s1, w.face_end)):
                Pf = {'foot_l': self.base['foot_l'].value(tt), 'foot_r': self.base['foot_r'].value(tt)}
                rests.append({k: foot_rest(self.spec, Pf, k, p[0], p[1], s, f) for k in 'lr'})
            w.set_rests(*rests)
            w._sig = sig
        return w

    def gesture(self, name, at=0.0, hold=1.0, fade_in=0.25, fade_out=0.35, **params):
        """Layer a clip from poses.CLIPS (or a pose name / dict) over the base pose.
        hold=None keeps it until stop(name).  Returns the time it has fully faded out."""
        ov = _Overlay()
        ov.name = name if isinstance(name, str) else 'pose'
        if isinstance(name, str) and name in CLIPS:
            ov.fn = CLIPS[name]
        else:
            if isinstance(name, str):
                src = POSES[name]
                src = src(self.spec, **params) if callable(src) else src
            else:
                src = name
            fixed = self._normalize(src, self.facing.value(at), None)
            fixed.pop('_reach')
            keys = [k for k in fixed if (k in src) or k[:-2] in ('sh', 'el', 'wr', 'scr') and ('reach_' + k[-1]) in src]
            vals = {k: fixed[k] for k in keys}
            ov.fn = lambda a, u, P, ctx, _v=vals: _v
        ov.t0, ov.fin, ov.fout, ov.params = at, fade_in, fade_out, params
        ov.t1 = 1e9 if hold is None else at + fade_in + hold + fade_out
        self.overlays.append(ov)
        return ov.t1

    def stop(self, name, at, fade_out=0.35):
        """End an open-ended gesture."""
        for ov in self.overlays:
            if ov.name == name and ov.t0 <= at < ov.t1:
                ov.t1, ov.fout = at + fade_out, fade_out
        return at + fade_out

    def look(self, target, at=0.0, dur=0.3, head=0.75):
        """Look at a world point (x, y), another Actor, (Actor, 'hand_r'), 'camera', or None (rest).
        head = how much of the turn the head takes (the eyes do the rest)."""
        self.looks.append([float(at), target, max(dur, 1e-3), head])
        self.looks.sort(key=lambda k: k[0])
        return self

    def emote(self, name, at=0.0, dur=0.25, **tweak):
        """Blend the face to an emotion from rig.EMOTIONS; tweak individual params, e.g. smile=0.6."""
        e = emotion(name)
        e.update(tweak)
        self.emo.key(at, e, dur)
        return self

    def blink(self, at):
        self.blinks.append(float(at))
        return self

    def say(self, t0, env, fps=FPS):
        """Lip-sync: env = one mouth shape per frame, (open, wide, teeth, press) - see rig.VISEMES and
        voice.lip_track(); plain (open, wide) pairs are accepted too."""
        self.speech.append((float(t0), float(t0) + len(env) / fps, env, fps))
        return self

    def viseme(self, name, at, dur=0.08):
        """Force a mouth shape (a name from rig.VISEMES: closed, small, open, wide, O, aa, i, u, e, o, mbp, teeth)
        outside speech."""
        self.mouth.key(at, VISEMES[name], dur)
        return self

    def tremble(self, amount, at=0.0, dur=0.3):
        self.ch['tremble'].key(at, float(amount), dur)
        return self

    def hold(self, prop, hand='r', at=0.0, until=1e9, swing=None, rot=0.0, scale=1.0, pose=True, height=None,
             carry=None, grip=None, style=None, **state):
        """Carry a registered prop in a hand.  The prop's grip point is pinned to the hand's attach point
        (Skel.grip) and drawn between the palm and the fingers, so the hand really closes around it.

        How it follows the hand comes from the prop (stage.prop) or from carry=:
          'hang'    hangs under the hand and swings as a pendulum (lantern, bucket, pot, radio); swing=False keeps it still
          'rigid'   turns with the hand, pointing where the fingers point (match, matchbox); rot adds an angle
          'upright' stays vertical whatever the wrist does (cup, glass, kupi, plate, notebook, umbrella); rot tilts it
        pose=True also layers the 'hold' arm gesture in the prop's style - 'hang' (down by the thigh), 'side'
        (held out to light the way), 'up' (fist beside the shoulder: umbrella) or 'chest' (in front of the chest;
        height 1 = up at the mouth) - override with style=; height 0..1 raises the hand.  pose=False leaves the arm to your own gestures and only closes the hand.
        grip=(dx, dy) overrides the prop's grip point.  state = initial prop state (lit=1.0 ...); change it later
        with the returned handle: h.set('lit', 0.0, at=4.0, dur=0.2), and h.release(at) to let go."""
        h = _Hold()
        pd = PROPS[prop]
        h.prop, h.hand, h.t0, h.t1 = prop, hand, float(at), float(until)
        h.carry = carry or pd.carry
        h.grip = tuple(grip) if grip is not None else pd.grip
        h.swing = h.carry == 'hang' and (swing is None or bool(swing))
        h.rot, h.scale = rot, scale
        st = dict(pd.defaults)
        st.update(pd.held)
        st.update(state)
        h.tracks = {k: Track(v) for k, v in st.items()}
        h.state = st
        self.holds.append(h)
        dur = None if until >= 1e8 else until - at
        if pose:
            self.gesture('hold', at=at - 0.2, hold=dur, side=hand, height=height, style=style or pd.arm, hand=pd.hand)
        else:
            self.gesture('hold', at=at, hold=dur, fade_in=0.04, fade_out=0.04, side=hand, hand=pd.hand, arm=False)
        h.ov = self.overlays[-1]
        return _HoldHandle(h)

    def strike_match(self, at, light_at=None, box_side='l'):
        """Strike a match (two strokes, flare) and optionally carry the flame to `light_at` (x, y).
        Returns cue times {'strike1', 'strike2', 'flare', 'touch', 'done'} for sound and for lighting the lamp."""
        total = 2.95 if light_at is not None else 1.9
        mk = 'r' if box_side == 'l' else 'l'
        self.gesture('strike_match', at=at, hold=total - 0.3, fade_in=0.3, fade_out=0.45, light_at=light_at, box_side=box_side)
        self.hold('matchbox', box_side, at=at + 0.12, until=at + total + 0.25, pose=False, rot=90 if box_side == 'l' else -90, swing=False)
        m = self.hold('match', mk, at=at + 0.12, until=at + total + 0.25, pose=False, swing=False, lit=0.0, flare=0.0, burnt=0.0)
        m.set('lit', 1.0, at + 1.0, 0.05).set('flare', 1.0, at + 1.0, 0.04).set('flare', 0.0, at + 1.08, 0.5)
        m.set('lit', 0.0, at + total - 0.05, 0.12).set('burnt', 1.0, at + total - 0.05, 0.1)
        return {'strike1': at + 0.45, 'strike2': at + 0.80, 'flare': at + 1.00, 'touch': at + 2.20, 'done': at + total + 0.45}

    def react(self, at, source=None, emotion_='terrified', strength=1.0, tremble=0.8, look=True):
        """Fear reaction in one call: flinch + face + look at the source + tremble."""
        self.emote(emotion_, at, 0.10)
        self.gesture('flinch', at=at, hold=None, fade_in=0.04, source=source, strength=strength)
        if look and source is not None:
            self.look(source, at + 0.02, 0.14, head=0.85)
        self.tremble(tremble, at + 0.3, 0.4)
        return at + 0.6

    # -- evaluation -----------------------------------------------------------------
    def _base(self, t):
        x, y = self.pos.value(t)
        return ({k: tr.value(t) for k, tr in self.base.items()}, x, y, self.ch['scale'].value(t), self.facing.value(t))

    def _pose(self, t):
        key = int(round(t * 480))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        self._busy = True
        try:
            out = self._compute(t)
        finally:
            self._busy = False
        if len(self._cache) > 400:
            self._cache.clear()
        self._cache[key] = out
        return out

    def _compute(self, t):
        P, x, y, s, face = self._base(t)
        # breathing
        br = math.sin(2 * math.pi * (t / 3.6 + hash01(self.seed, 1))) * self.ch['breath'].value(t)
        P['shrug'] += 0.11 * br
        P['sh_l'] -= 0.7 * br
        P['sh_r'] += 0.7 * br
        # idle life: a slow sway of the trunk and a drifting head, stronger when seated (a seated body is never
        # bolt upright); elders stoop a little and keep their elbows soft.  Channel 'idle' (0 = off).
        idl = self.ch['idle'].value(t)
        if idl > 0 and self.spec.flat is None:
            seated = P.get('plant_l', 1) < 0.5 and P.get('plant_r', 1) < 0.5 and P['pelvis'] < 0.75
            k = idl * (1.6 if seated else 1.0)
            h1, h2 = hash01(self.seed, 7), hash01(self.seed, 8)
            P['lean'] += k * (1.1 * math.sin(2 * math.pi * (t / 6.3 + h1)) + 0.5 * math.sin(2 * math.pi * (t / 2.9 + h2)))
            P['nod'] += k * 0.025 * math.sin(2 * math.pi * (t / 4.7 + h2))
            if seated:
                P['lean'] += 3.0 * idl
                P['nod'] += 0.04 * idl
            if self.spec.age == 'elder':
                P['lean'] += 4.0 * idl
                P['nod'] += 0.05 * idl
                P['shrug'] += 0.12 * idl
                P['el_l'] += 9.0 * idl
                P['el_r'] -= 9.0 * idl
        # walking: world foot targets and the body motion of the planned walk (see poses.WalkPlan)
        for w in self.walks:
            if w.t0 <= t <= w.t1:
                P.update(self._walk_rests(w).keys(t, P, x, y, s, face))
                break
        else:
            # turning on the spot: the feet step round instead of sliding (one small step per quarter turn)
            rate = wrap_face(face - self.facing.value(t - 0.08)) / 0.08
            if abs(rate) > 0.05 and P['plant_l'] > 0.5 and P['plant_r'] > 0.5:
                g = clamp(abs(rate) / 1.2) * 0.020
                sw = math.sin(2 * math.pi * face)
                P['lift_l'] += g * max(0.0, sw)
                P['lift_r'] += g * max(0.0, -sw)
                P['pelvis'] -= g * 0.25
        # IK hand targets of the base pose (hands on knees, in the lap ...) follow the body as it moves and turns
        i = bisect.bisect_right([r[0] for r in self.reaches], t) - 1
        if i >= 0 and self.reaches[i][2]:
            t0, dur_, (reach, aim) = self.reaches[i]
            self._reach_ik(P, solve(self.spec, P, x, y, s, face), reach, aim, s, ease((t - t0) / dur_))
        ctx = Ctx(t, x, y, s, face)
        for ov in self.overlays:
            w = ov.weight(t)
            if w > 0:
                ctx.params, ctx.dur = ov.params, ov.t1 - ov.t0
                for k, v in ov.fn(self, t - ov.t0, P, ctx).items():
                    if v is not None:
                        P[k] = blend(P[k], v, w)
        P, x, y, s, face = self._after(t, P, x, y, s, face)
        gaze = self._apply_look(t, P, x, y, s, face)
        tr = self.ch['tremble'].value(t)
        if tr > 0.01:
            sd = self.seed
            P['root_dx'] += 0.0045 * tr * vnoise(t * 13.0, sd)
            P['sh_l'] += 3.0 * tr * vnoise(t * 15.0, sd + 1)
            P['sh_r'] += 3.0 * tr * vnoise(t * 14.0, sd + 2)
            P['el_l'] += 5.0 * tr * vnoise(t * 16.0, sd + 3)
            P['el_r'] += 5.0 * tr * vnoise(t * 17.0, sd + 4)
            P['tilt'] += 2.2 * tr * vnoise(t * 12.0, sd + 5)
            P['shrug'] += 0.25 * tr
        return (P, x, y, s, face, gaze)

    def _after(self, t, P, x, y, s, face):
        return P, x, y, s, face

    def _look_dir(self, target, t, sk, face):
        """Desired (absolute head yaw, pitch) towards a look target.  Yaw is in facing units: 0 at the camera,
        +-1 profile; a character standing with its back to us looks at things across its shoulder (beyond +-1)."""
        if target is None:
            return None
        if target == 'camera':
            return (0.0, 0.0)
        other = target if isinstance(target, Actor) else target[0] if isinstance(target, tuple) and isinstance(target[0], Actor) else None
        if other is not None and other._busy:                    # two actors looking at each other: use a rough head position
            d = other.spec.dims
            ox, oy = other.pos.value(t)
            tp = (ox, oy - (other.base['pelvis'].value(t) * d.hip_h + d.torso + d.neck + d.ry) * other.ch['scale'].value(t))
        else:
            tp = _world(target, t)
        dx, dy = tp[0] - sk.head[0], tp[1] - sk.head[1]
        ya = clamp(dx / (1.9 * sk.H), -0.9, 0.9)
        if abs(wrap_face(face)) > 1.0:                           # back to camera: the target is beyond the body
            ya = math.copysign(2.0 - abs(ya), ya if abs(ya) > 1e-3 else wrap_face(face))
        return (ya, clamp(dy / (1.1 * sk.H), -1.0, 1.0))

    def _apply_look(self, t, P, x, y, s, face):
        i = bisect.bisect_right([k[0] for k in self.looks], t) - 1
        if i < 0:
            gx = 0.25 * vnoise(t * 0.45, self.seed + 9)
            return (gx, 0.12 * vnoise(t * 0.38, self.seed + 10))
        sk = solve(self.spec, P, x, y, s, face)
        cur = self.looks[i]
        u = ease((t - cur[0]) / cur[2])

        def resolve(k):                                           # -> (head yaw relative to the body, pitch, head weight)
            d = self._look_dir(k[1], t, sk, face)
            if d is None:
                return (P['yaw'], P['nod'] * 1.2, 0.0)
            return (wrap_face(d[0] - face), d[1], k[3])
        ya, pa, hw = resolve(cur)
        if u < 1.0:
            y0, p0, h0 = resolve(self.looks[i - 1]) if i > 0 else (P['yaw'], P['nod'] * 1.2, 0.0)
            ya, pa, hw = lerp(y0, ya, u), lerp(p0, pa, u), lerp(h0, hw, u)
        rel = clamp(ya, -0.92, 0.92)                              # a neck turns a quarter turn at most
        P['yaw'] = lerp(P['yaw'], rel, hw)
        P['nod'] = lerp(P['nod'], pa * 0.75, hw)
        gx = clamp((ya - P['yaw']) * 3.2, -1, 1)
        if abs(wrap_face(face + P['yaw'])) > 1.0:                 # head seen from behind: the eyes mirror
            gx = -gx
        gy = clamp((pa - P['nod'] / 0.75 * 0.75) * 1.8, -1, 1)
        return (gx, gy)

    def _skel(self, t) -> Skel:
        key = int(round(t * 480))
        sk = self._skc.get(key)
        if sk is None:
            P, x, y, s, face, _ = self._pose(t)
            sk = solve(self.spec, P, x, y, s, face)
            if len(self._skc) > 400:
                self._skc.clear()
            self._skc[key] = sk
        return sk

    def _blink(self, t, emo):
        if emo['eye_open'] > 1.25:
            return 0.0
        per = 3.3
        i = math.floor(t / per)
        b = 0.0
        for j in (i - 1, i):
            t0 = (j + 0.25 + 0.6 * hash01(j, self.seed + 3)) * per
            b = max(b, 1 - abs((t - t0) / 0.075 - 1)) if t0 <= t <= t0 + 0.15 else b
        for t0 in self.blinks:
            if t0 <= t <= t0 + 0.15:
                b = max(b, 1 - abs((t - t0) / 0.075 - 1))
        return clamp(b * 1.4)

    def _mouth(self, t):
        for (t0, t1, env, fps) in self.speech:
            if t0 <= t < t1:
                f = (t - t0) * fps
                i = min(int(f), len(env) - 1)
                a = tuple(env[i]) + (0.0, 0.0)
                b = tuple(env[min(i + 1, len(env) - 1)]) + (0.0, 0.0)
                u = f - i
                return tuple(a[j] + (b[j] - a[j]) * u for j in range(4))
        return self.mouth.value(t)

    def talking(self, t):
        """Speech loudness envelope 0..1 at time t (for 'talk' hand beats)."""
        return clamp(self._mouth(t)[0] * 1.4)

    def state(self, t) -> State:
        P, x, y, s, face, gaze = self._pose(t)
        dt = 1 / FPS
        sk0 = self._skel(t)
        sk1, sk2 = self._skel(t - dt), self._skel(t - 2 * dt)
        H = sk0.H
        vx = (sk0.head[0] - sk1.head[0]) / dt
        vy = (sk0.head[1] - sk1.head[1]) / dt
        ay = (sk0.head[1] - 2 * sk1.head[1] + sk2.head[1]) / (dt * dt)
        st = State()
        st.t, st.x, st.y = t, x, y
        auto = clamp(-ay / H * 0.008, -0.07, 0.09)
        if abs(auto) > 0.004:
            P = dict(P)
            P['squash'] = P['squash'] + auto
            sk0 = solve(self.spec, P, x, y, s, face)
        st.sk = sk0
        st.lag = (clamp(-vx * 0.05, -0.2 * H, 0.2 * H), clamp(-vy * 0.03, -0.1 * H, 0.1 * H))
        st.cloth = self._cloth(t, sk0, sk2, face)
        emo = self.emo.value(t)
        mo, mw, mt, mp = self._mouth(t)
        st.face = Face(emo, gaze, self._blink(t, emo), mo, mw, t, mt, mp)
        st.alpha = self.ch['alpha'].value(t) * self.ch['visible'].value(t)
        st.rot = self.ch['rot'].value(t)
        st.swing = {}
        for h in self.holds:
            if h.t0 <= t < h.t1 and h.swing:
                st.swing[id(h)] = self._pendulum(h, t)
        return st

    def _cloth(self, t, sk0, sk2, face):
        """Secondary motion of loose cloth (see body.py): it trails the hips when the character moves or
        turns, overshoots when the motion stops, and flicks with every step."""
        dt = 1 / FPS
        H = sk0.H
        ska, skb = self._skel(t - 5 * dt), self._skel(t - 9 * dt)
        v0 = (sk0.pelvis[0] - sk2.pelvis[0]) / (2 * dt)            # hip speed now, a moment ago, before that
        v1 = (sk2.pelvis[0] - ska.pelvis[0]) / (3 * dt)
        v2 = (ska.pelvis[0] - skb.pelvis[0]) / (4 * dt)
        vy = (sk0.pelvis[1] - sk2.pelvis[1]) / (2 * dt)
        turn = wrap_face(face - ska.face) / (5 * dt)                # quarter turns per second
        turn1 = wrap_face(ska.face - skb.face) / (4 * dt)
        lag = -(0.55 * v0 + 0.50 * v1 - 0.32 * v2) * 0.055 - (0.7 * turn - 0.3 * turn1) * 0.030 * H * sk0.c
        speed = abs(v0) + 2.2 * abs(vy)
        amp = clamp(0.10 + speed / (0.55 * H) + 0.8 * abs(turn))
        x, y = sk0.x, sk0.y
        ph = (x + y / 0.45) / (0.105 * H) + t * 1.3 + 6.28 * hash01(self.seed, 5)
        return {'lag': (clamp(lag, -0.085 * H, 0.085 * H), clamp(-vy * 0.03, -0.04 * H, 0.04 * H)), 'amp': amp, 'ph': ph}

    def _pendulum(self, h, t):
        """Swing angle (deg) of a hanging prop: damped pendulum driven by the sideways acceleration of the grip point."""
        n, dt = 30, 1 / FPS
        pose = PROPS[h.prop].hand
        xs = [self._skel(t - (n - i) * dt).grip(h.hand, pose)[0] for i in range(n + 1)]
        L = clamp(0.7 * abs(h.grip[1]), 36.0, 90.0) * h.scale * self._skel(t).s        # grip -> centre of mass
        th, om = 0.0, 0.0
        g = 1500.0
        for i in range(1, n):
            ax = (xs[i + 1] - 2 * xs[i] + xs[i - 1]) / (dt * dt)
            for _ in range(2):
                al = -(g / L) * math.sin(th) - ax / L * math.cos(th) - 2.6 * om
                om += al * dt / 2
                th += om * dt / 2
            th = clamp(th, -0.75, 0.75)
        return math.degrees(th)

    # -- queries --------------------------------------------------------------------
    def point(self, name, t):
        """World position of a named skeleton point ('head', 'eyes', 'mouth', 'chest', 'hand_r', 'grip_l', 'feet', 'top' ...).
        Asked while this actor's own pose is being computed (A reaches for B while B clings to A), it answers from
        the nearest pose already computed instead of recursing (a frame-old point; the very first frame of such a
        pair uses the standing position)."""
        if self._busy:
            key = int(round(t * 480))
            if self._cache:
                near = min(self._cache, key=lambda k: abs(k - key))
                t = near / 480.0
            else:
                x, y = self.pos.value(t)
                return (x, y - 0.6 * (self.spec.height or 200.0) * self.ch['scale'].value(t))
        sk = self._skel(t)
        p = sk.point(name)
        r = self.ch['rot'].value(t)
        if r:
            a = math.radians(r)
            dx, dy = p[0] - sk.x, p[1] - sk.y
            p = (sk.x + dx * math.cos(a) - dy * math.sin(a), sk.y + dx * math.sin(a) + dy * math.cos(a))
        return p

    def position(self, t):
        return self.pos.value(t)

    def end_time(self):
        """Last keyed moment (used to auto-fit shot lengths)."""
        ts = [self.pos.last_time(), self.facing.last_time(), self.emo.last_time()]
        ts += [tr.last_time() for tr in self.base.values()]
        ts += [ov.t1 for ov in self.overlays if ov.t1 < 1e8]
        ts += [s_[1] for s_ in self.speech]
        return max(ts)

    # -- drawing --------------------------------------------------------------------
    def _held_painters(self, st, glow=False):
        """{hand: painter(cv, sk, k)} for what each hand carries now; body._draw_arm calls the painter between
        the two layers of the hand (palm and thumb behind the object, fingers over it)."""
        t = st.t
        out = {}
        for h in self.holds:
            if not (h.t0 <= t < h.t1):
                continue
            state = {k: tr.value(t) for k, tr in h.tracks.items()}

            def fn(cv, sk, k, h=h, state=state):
                gx, gy, ang, ps, flip, _ = _hold_frame(h, sk, st.swing.get(id(h), 0.0))
                with cv.at(gx, gy, rot=ang):
                    with cv.at(-h.grip[0] * ps * (-1 if flip else 1), -h.grip[1] * ps):
                        draw_prop(cv, h.prop, 0, 0, s=ps, t=t, glow=glow, flip=flip, world_rot=ang, **state)
            out.setdefault(h.hand, [])
            out[h.hand].append(fn)
        return {k: (lambda cv, sk, kk, fns=fns: [f(cv, sk, kk) for f in fns]) for k, fns in out.items()}

    def draw(self, cv: Canvas, t, layer='all'):
        """Paint the actor (layer: 'all' | 'body' | 'hands')."""
        st = self.state(t)
        if st.alpha <= 0.003:
            return
        sk = st.sk
        held = self._held_painters(st)

        def paint():
            if st.rot:
                with cv.at(sk.x, sk.y, rot=st.rot):
                    with cv.at(-sk.x, -sk.y):
                        draw_character(cv, self.spec, sk, st.face, layer, held, st.lag, st.cloth)
            else:
                draw_character(cv, self.spec, sk, st.face, layer, held, st.lag, st.cloth)
        dz = GHOST_DESAT if (self.spec.self_light is not None and cv.sil is None) else 0.0
        if dz > 0:                                    # self-lit ghosts: drawn greyed-out, so they read pale and dim
            c = cv.ctx
            c.push_group()
            paint()
            pat = c.pop_group()
            c.save()
            if st.alpha < 0.997:
                c.push_group()
            c.set_source(pat)
            c.paint()
            c.set_operator(cairo.OPERATOR_HSL_SATURATION)
            c.set_source_rgba(0.5, 0.52, 0.56, dz)
            c.mask(pat)
            if st.alpha < 0.997:
                c.pop_group_to_source()
                c.set_operator(cairo.OPERATOR_OVER)
                c.paint_with_alpha(st.alpha)
            c.restore()
        elif st.alpha < 0.997 and cv.sil is None:
            with cv.group(st.alpha):
                paint()
        else:
            paint()

    def draw_glow(self, cv: Canvas, t):
        """Emissive parts: flames of held props, glowing eyes."""
        st = self.state(t)
        sk = st.sk
        if st.alpha > 0.003:
            for k, fn in self._held_painters(st, glow=True).items():
                fn(cv, sk, k)
        if self.spec.eye_glow is not None:
            # eyes follow the 'glow' and 'visible' channels only, so a body with alpha 0 (CAST['eyes']) still stares
            g = self.ch['glow'].value(t) * self.ch['visible'].value(t) * (1 - st.face.blink)
            if g > 0.01:
                for (ex, ey, vis) in eye_points(sk):
                    if vis > 0.05:
                        r = 0.11 * sk.rx
                        cv.ellipse(ex, ey, r, r * 1.15, fill=(*self.spec.eye_glow, clamp(g * vis)))
                        cv.glow(ex, ey, r * 3.2, self.spec.eye_glow, 0.55 * g * vis)

    def lights(self, t):
        """Point lights carried by this actor: [(x, y, (r, g, b), radius, flicker)] - each sits on the drawn flame."""
        out = []
        for h in self.holds:
            pd = PROPS[h.prop]
            if pd.light is None or not (h.t0 <= t < h.t1):
                continue
            L = pd.light
            lvl = h.tracks[L.get('state', 'lit')].value(t) if L.get('state', 'lit') in h.tracks else 0.0
            if 'flare' in h.tracks:
                lvl *= 1 + 1.5 * h.tracks['flare'].value(t)
            if lvl <= 0.003:
                continue
            st = self.state(t)
            gx, gy, ang, ps, flip, _ = _hold_frame(h, st.sk, st.swing.get(id(h), 0.0))
            a = math.radians(ang)
            ox, oy = (L.get('dx', 0) - h.grip[0]) * ps * (-1 if flip else 1), (L.get('dy', 0) - h.grip[1]) * ps
            x, y = gx + ox * math.cos(a) - oy * math.sin(a), gy + ox * math.sin(a) + oy * math.cos(a)
            if st.rot:                                       # the actor itself is tipped over (lying down ...)
                r = math.radians(st.rot)
                dx, dy = x - st.sk.x, y - st.sk.y
                x, y = st.sk.x + dx * math.cos(r) - dy * math.sin(r), st.sk.y + dx * math.sin(r) + dy * math.cos(r)
            out.append((x, y - L.get('rise', 0) * ps, tuple(c * lvl for c in L['color']), L['radius'] * ps ** 0.5,
                        L.get('flicker', 1.0)))
        return out


class _HoldHandle:
    """Returned by Actor.hold(): key the carried prop's state, let go of it."""

    def __init__(self, h):
        self._h = h

    def set(self, key, value, at=0.0, dur=0.0):
        if key not in self._h.tracks:
            self._h.tracks[key] = Track(value)
        self._h.tracks[key].key(at, value, dur)
        return self

    def release(self, at, fade_out=0.3):
        """Let go at time `at`: the prop leaves the hand and the 'hold' arm gesture fades out."""
        self._h.t1 = float(at)
        ov = self._h.ov
        if ov is not None and ov.t1 > at + fade_out:
            ov.t1, ov.fout = at + fade_out, min(ov.fout, fade_out) if ov.fout > 0 else fade_out
        return self


class Puppet(Actor):
    """A copy of another actor that mirrors it until told otherwise - the shadow that disobeys.

        sh = Puppet(tukai)
        sh.gesture('wave', at=6.0, hold=2.0)        # the shadow waves, its owner does not
        sh.release(at=8.0, dur=1.0); sh.pose('stand', at=8.0, dur=1.2)   # ... then stands up on its own
        sh.shift(120, 0, at=9.0, dur=2.0)           # and slides along the wall
    """

    def __init__(self, owner: Actor, spec: CharacterSpec | None = None):
        P0, x, y, s, f = owner._base(0.0)
        super().__init__(spec or owner.spec, x, y, f, 'stand', s, name=owner.name + '_shadow')
        self.owner = owner
        self.free = Track(0.0)
        self.offset = Track((0.0, 0.0))

    def release(self, at=0.0, dur=0.6):
        """Stop mirroring the owner's body: the puppet's own pose()/walk_to() keys take over."""
        self.free.key(at, 1.0, dur)
        return self

    def follow(self, at=0.0, dur=0.6):
        self.free.key(at, 0.0, dur)
        return self

    def shift(self, dx, dy=0.0, at=0.0, dur=1.0):
        """Slide away from the owner's position."""
        self.offset.key(at, (float(dx), float(dy)), dur)
        return self

    def _base(self, t):
        P, x, y, s, face, _ = self.owner._pose(t)
        P = dict(P)
        w = self.free.value(t)
        if w > 0:
            P2, x2, y2, s2, f2 = Actor._base(self, t)
            P = {k: blend(P[k], P2[k], w) for k in P}
            face = lerp(face, f2, w)
        ox, oy = self.offset.value(t)
        if ox or oy:                                               # the owner's walk plants feet at world points: shift them too
            for k in ('footw_l', 'footw_r'):
                if P.get(k) is not None:
                    P[k] = (P[k][0] + ox, P[k][1] + oy)
        return P, x + ox, y + oy, s, face

    def _apply_look(self, t, P, x, y, s, face):
        if not self.looks or t < self.looks[0][0]:
            return (0.0, 0.0)
        return super()._apply_look(t, P, x, y, s, face)
