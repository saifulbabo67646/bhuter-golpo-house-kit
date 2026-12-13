"""ride.py - riding a bicycle: a Bike that travels, rolls and sinks, and riders mounted on it.

    from house.ride import Bike
    bike = Bike(s, 400, 640, fish=6)                 # the 'cycle' prop (props_more.py), facing right
    abba = s.actor('abba', 0, 640, face=1)
    moyna = s.actor('moyna', 0, 642, face=0.45)
    bike.mount(abba, 'saddle')                       # pelvis on the saddle, feet on the pedals, hands on the bars
    bike.mount(moyna, 'bar')                         # side-saddle on the front rod, a hand on the stem
    bike.go(1800, at=0.0, dur=14.0)                  # ride (linear by default); bike.stop(at) / bike.sink(1, at, dur)
    ghost = s.actor('mecho', 0, 640, face=1); ghost.shadow_only = True
    bike.mount(ghost, 'carrier')                     # an unseen rider: only its moon shadow on the road

Everything is a pure function of t: the Bike's travel is a Track, the prop's position and wheel roll and the
riders' positions follow it (Fn), the riders' pelvis / feet are re-solved every frame by the clips 'pedal'
(saddle + crank: the feet stay on the pedals through house.rig's planted-foot IK) and 'perch' (any seat point,
legs hanging).  The bike draws behind its riders (z), its silhouette throws a ground shadow like an actor.
"""
from __future__ import annotations

import math

from .actor import Track
from .gfx import clamp
from .poses import clip
from .props_more import cycle_geom

SEATS = {'saddle', 'bar', 'carrier'}


class Fn:
    """A read-only stand-in for a Track whose value is computed: value(t) = fn(t)."""

    def __init__(self, fn):
        self.fn = fn
        self.keys = []

    def value(self, t):
        return self.fn(t)

    def last_time(self):
        return 0.0

    def key(self, *a, **k):
        raise TypeError('this channel follows a Bike; move the Bike instead')


class Bike:
    def __init__(self, s, x, y, scale=1.0, flip=False, **state):
        """s = a Shot or Scene.  (x, y) = point on the ground between the tyres.  state = cycle prop state
        (fish=6, stand=1, lock=1 ...).  flip=True faces left (riders then use face=-1)."""
        self.y, self.k, self.flip = float(y), float(scale), bool(flip)
        self.dir = -1.0 if flip else 1.0
        self.X = Track(float(x))
        self.x0 = float(x)
        self.p = s.prop('cycle', x, y, s=scale, flip=flip, **state)
        self.p.pos = Fn(lambda t: (self.X.value(t), self.y))
        roll0 = float(state.get('roll', 0.0))
        self.p.tracks['roll'] = Fn(lambda t: roll0 + (self.X.value(t) - self.x0) * self.dir / self.k)
        self.p.casts_shadow = True
        self.p.z = self.y - 0.5                       # behind its riders
        self.riders = []

    # -- motion ---------------------------------------------------------------------
    def go(self, x, at=0.0, dur=None, speed=None, ease_='linear'):
        """Ride to world x.  Give dur or speed (world units/s).  Returns the arrival time."""
        x0 = self.X.value(at)
        if dur is None:
            dur = abs(x - x0) / float(speed or 120.0)
        self.X.key(at, float(x), dur, ease_)
        return at + dur

    def coast_to(self, x, at=0.0, dur=2.0):
        """Slow to a stop at x (ease out)."""
        return self.go(x, at, dur, ease_='out')

    def sink(self, v=1.0, at=0.0, dur=0.4):
        """Tyres flatten, the rear dips (someone heavy climbed on); 0 = light again."""
        self.p.set('sink', float(v), at, dur)
        return at + dur

    def x(self, t):
        return self.X.value(t)

    def speed(self, t, dt=0.05):
        return (self.X.value(t + dt) - self.X.value(t - dt)) / (2 * dt)

    def pt(self, name, t):
        """World position of a named cycle point ('saddle', 'grip', 'stem', 'bar_seat', 'carrier', 'bell', 'hang',
        'pedal_a', 'pedal_b', 'bb', 'lamp', 'rear', 'front') at time t."""
        st = self.p.state(t)
        g = cycle_geom(st.get('sink', 0.0), st.get('roll', 0.0))
        lx, ly = g[name]
        return (self.X.value(t) + lx * self.k * self.dir, self.y + ly * self.k)

    # -- riders ---------------------------------------------------------------------
    def mount(self, actor, seat='saddle', dx=0.0, dy=None, pedal=True, hands=True, lean=None, at=0.0):
        """Put an actor on the bike for the rest of the shot.
        seat 'saddle': rider pedals (clip 'pedal'), hands on the grips (two 'reach' gestures; hands=False leaves
                       the arms free);
             'bar':    a child side-saddle on the front rod, legs hanging toward the camera, one hand on the stem
                       (hands='stem' | False);
             'carrier': sitting on the carrier, legs hanging (the third rider).
        The actor's root follows the seat; its draw order is set just in front of the bike (bar: in front of
        the saddle rider too)."""
        assert seat in SEATS, seat
        name = {'saddle': 'saddle', 'bar': 'bar_seat', 'carrier': 'carrier'}[seat]
        off = {'saddle': 0.0, 'bar': 0.0, 'carrier': 6.0}[seat]
        zoff = {'saddle': 0.3, 'bar': 1.2, 'carrier': 0.1}[seat]
        ground = self.y + (2.0 if seat == 'bar' else 0.0) if dy is None else self.y + dy
        actor.pos = Fn(lambda t, n=name: (self.pt(n, t)[0] + (dx + off) * self.dir, ground))
        actor.z = self.y + zoff
        actor.depth_scale = 0.0
        if seat == 'saddle' and pedal:
            actor.gesture('pedal', at=at - 0.05, hold=None, fade_in=0.01, bike=self, lean=12.0 if lean is None else lean)
            if hands:
                for k, d in (('l', 0.0), ('r', -5.0)):
                    actor.gesture('reach', at=at - 0.05, hold=None, fade_in=0.01, side=k, hand='grip', lean=False,
                                  target=lambda t, d=d: (self.pt('grip', t)[0] + d * self.dir, self.pt('grip', t)[1] + 1))
        else:
            actor.gesture('perch', at=at - 0.05, hold=None, fade_in=0.01, bike=self, seat=name, lean=0.0 if lean is None else lean)
            if seat == 'bar' and hands:
                actor.gesture('reach', at=at - 0.05, hold=None, fade_in=0.01, side='r' if not self.flip else 'l', hand='grip', lean=False,
                              target=lambda t: (self.pt('stem', t)[0] - 3 * self.dir, self.pt('stem', t)[1] + 6))
        self.riders.append((actor, seat))
        return actor


def _pelvis_for(a, ctx, seat_y, raise_=4.0):
    """Pose key 'pelvis' that puts the pelvis joint `raise_` world units above seat_y (scale-aware)."""
    d = a.spec.dims
    return (ctx.y - (seat_y - raise_ * ctx.s)) / (d.hip_h * ctx.s)


@clip('pedal')
def pedal(a, u, P, ctx):
    """Seated on a Bike's saddle with both feet on the pedals.  params: bike, lean."""
    bike = ctx.params['bike']
    t = ctx.t
    sx, sy = bike.pt('saddle', t)
    out = {'pelvis': _pelvis_for(a, ctx, sy, 5.0), 'root_dx': 0.0, 'root_dy': 0.0,
           'lean': ctx.params.get('lean', 12.0) * (1 if ctx.face >= 0 else -1), 'legs_front': False}
    H = a.spec.dims.H * ctx.s
    for k, pk in (('l', 'pedal_a'), ('r', 'pedal_b')):              # _l = the near leg in a right-facing profile
        px, py = bike.pt(pk, t)
        out['plant_' + k] = 1.0
        out['footw_' + k] = (px, ctx.y)
        out['lift_' + k] = (ctx.y - py) / H
        out['step_' + k] = (0.0, 0.0)
    return out


@clip('perch')
def perch(a, u, P, ctx):
    """Sitting on a Bike point (front rod / carrier) with the legs hanging.  params: bike, seat, lean."""
    bike = ctx.params['bike']
    sx, sy = bike.pt(ctx.params.get('seat', 'bar_seat'), ctx.t)
    d = a.spec.dims
    drop = (sy - ctx.y) * -1.0                                     # seat height above the ground
    room = drop - d.shin * ctx.s - d.foot_h * ctx.s
    fs = clamp(room / (d.thigh * ctx.s), 0.22, 0.55) if room > 0 else 0.22
    out = {'pelvis': _pelvis_for(a, ctx, sy, 3.0), 'plant_l': 0.0, 'plant_r': 0.0, 'legs_front': True,
           'hip_l': -10.0, 'kn_l': 16.0, 'fs_th_l': fs, 'hip_r': 12.0, 'kn_r': -8.0, 'fs_th_r': fs,
           'lean': ctx.params.get('lean', 0.0)}
    sw = math.sin(ctx.t * 2.3 + a.seed) * 4.0                      # legs swing a little with the ride
    out['kn_l'] += sw
    out['kn_r'] -= sw
    return out
