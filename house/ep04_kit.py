"""ep04_kit.py - sets, props and the van-rickshaw added for episode 4 «পাঁচ নম্বর টিকিট» (registered on import;
`import house.ep04_kit` once, e.g. from the episode's common.py).

Props
    coach         a 1990s local-train coach in side view (maroon, cream band, barred windows that glow at night,
                  open doorways, bogies with turning wheels); n coaches in a row; tail=True puts the red tail lamp
                  on the rear end.  Origin = rail level under the middle of the train.  Width 1120 per coach.
    coach_end     the rear face of the last coach seen down the track (for the shrinking tail-lamp shot)
    ticket        an Edmondson card ticket (পিচবোর্ডের টিকিট): col 'buff' | 'yellow' | 'green' | 'pink', from/to
                  station names, back=True shows the date stamp, punched 0..1 (a clipped hole appears), old 0..1.
                  Origin = centre.  60 x 34 at s=1 (an insert); s~0.2 in a hand.
    ticket_fan    n tickets fanned out in a hand (one of them `odd` - the yellow one)
    ticket_gate   the halt's exit: two whitewashed posts, a low wooden swing gate (open 0..1), a little board
    van           a van-rickshaw (ভ্যান রিকশা) in side view facing right: front wheel, saddle and handlebar, a long
                  plank platform on two rear wheels.  See Van below.
    tin_box       the clerk's small tin trunk (green, a painted flower band, a brass hasp); open 0..1; doll=True
    doll          a cloth doll in a red sari (held or lying)
    mosquito_net  a white net hung over a bed: translucent box, drawn in front of the sleepers (layer='front')
    pencil_box    a tin pencil box, open 0..1, with a ticket inside (ticket=True)
    drawing       a child's crayon drawing on a sheet: a man with a box (and the date ষোলোই পৌষ in a corner)
    thonga        a paper cone of jhalmuri (ঝালমুড়ির ঠোঙা), held upright
    tube_light    the present-day halt light: a pole with a tube light (light, lit)
    shoeprint     a city-shoe print (heel and sole, a nailed heel), top / oblique view like `footprint`

Sets
    train_in      inside a local-train compartment: wooden slat bench under three barred windows, luggage rack,
                  the corner seat by the door at the right; the window view scrolls (speed=) or stands in fog
                  (fog_win=1).  1600 wide.
    bil_side      the far side of the halt: the railway embankment with a coach standing on it and the reeds and
                  open water of the বিল below; no platform.  1920 wide.
    halt          railway_platform with the station name as an option (station=, station_en=)
    track_fog     looking down the line from the platform end: two rails converging to a vanishing point in fog,
                  the platform edge at the left, one lamp post.  1280 wide.

Van
    van = Van(s, x, y)                     # like house.ride.Bike: go / coast_to / x / pt
    van.mount(puller, 'saddle')            # pedals (clip 'pedal')
    van.mount(tiya, 'seat', k=1)           # sitting on the near edge of the platform facing the camera, legs hanging
    van.lamp                                # the kupi hanging under the platform (a Prop that follows the van)
"""
from __future__ import annotations

import math

from . import trees
from .actor import Track
from .gfx import clamp, flicker, lerp, mix, shade
from .props import BRASS, CREAM, DARK, IRON, STEEL, WOOD, WOOD_D, WOOD_L, _flame, FLAME_CORE
from .ride import Bike, Fn
from .sets import EARTH, GRASS, PAD, SETS, Y0, Y1, _Outdoor, far, ground
from .stage import Layer, SetBase, prop, prop_glow
from .text import put_text
from .trees import rnd

MAROON = (122, 44, 40)
MAROON_D = (88, 30, 30)
COACH_CREAM = (222, 206, 160)
WIN_LIT = (255, 206, 120)
TICKET_COL = {'buff': (214, 196, 150), 'yellow': (236, 200, 70), 'green': (150, 190, 140), 'pink': (230, 170, 170),
              'white': (236, 232, 220)}

# ====================================================================== coach

COACH_W = 1120.0
COACH_H = 330.0               # rail to roof
FLOOR = 78.0                  # rail to coach floor


def _coach_one(cv, x0, t, lit, doors, roll, tail, last, wear):
    """One coach whose left end is at x0 (rail level y=0)."""
    w, h = COACH_W - 20, COACH_H
    body_top, body_bot = -h, -FLOOR
    cv.rect(x0, body_top + 20, w, body_bot - body_top - 20, fill=MAROON, stroke=True, lw=2.4, r=6)
    cv.poly([(x0, body_top + 22), (x0 + 30, body_top + 4), (x0 + w - 30, body_top + 4), (x0 + w, body_top + 22)],
            fill=(110, 110, 110), stroke=True, lw=2)                                  # curved roof
    cv.rect(x0, body_top + 22, w, 10, fill=MAROON_D)
    cv.rect(x0, body_top + 96, w, 12, fill=COACH_CREAM)
    cv.rect(x0, body_bot - 36, w, 10, fill=COACH_CREAM)
    # doors at both ends, windows between
    for dxd in (30, w - 120):
        dx = x0 + dxd
        cv.rect(dx, body_top + 40, 90, body_bot - body_top - 40, fill=(30, 22, 22) if doors else MAROON_D, stroke=True, lw=2)
        if doors:
            cv.rect(dx + 6, body_top + 46, 78, 120, fill=(*WIN_LIT, 0.25 * lit) if lit > 0 else (40, 30, 30))
            cv.line([(dx + 4, body_top + 60), (dx + 4, body_bot - 10)], STEEL, 3)        # grab rails
            cv.line([(dx + 86, body_top + 60), (dx + 86, body_bot - 10)], STEEL, 3)
        cv.rect(dx - 6, body_bot - 4, 102, 10, fill=IRON)                                  # footboard
    nwin = 8
    for k in range(nwin):
        wx = x0 + 160 + k * (w - 320) / nwin + 6
        ww = (w - 320) / nwin - 24
        cv.rect(wx, body_top + 120, ww, 90, fill=(36, 28, 30), stroke=True, lw=1.6, r=3)
        for b in range(1, 5):
            cv.line([(wx, body_top + 120 + b * 18), (wx + ww, body_top + 120 + b * 18)], (150, 150, 150), 2.0)
    for k in range(int(6 * wear)):                                                     # grime streaks
        gx = x0 + rnd(7, k, 40, w - 40)
        cv.rect(gx, body_top + 36, rnd(7, k + 9, 8, 30), body_bot - body_top - 40, fill=(40, 20, 20, 0.12))
    put_text(cv, 'ER', x0 + w / 2, body_bot - 60, 22, fill=COACH_CREAM)
    # underframe and bogies
    cv.rect(x0 + 20, body_bot, w - 40, 22, fill=(40, 40, 44))
    spin = roll / 30.0
    for bx in (x0 + 170, x0 + w - 170):
        cv.rect(bx - 110, body_bot + 10, 220, 34, fill=(50, 50, 56), stroke=True, lw=1.6, r=4)
        for wxo in (-70, 70):
            cx, cy = bx + wxo, -30
            cv.ellipse(cx, cy, 30, fill=(56, 56, 60), stroke=True, lw=2)
            cv.ellipse(cx, cy, 22, stroke=(90, 90, 96), lw=1.5)
            for i in range(3):
                an = spin + i * math.pi / 3
                cv.line([(cx - math.cos(an) * 22, cy - math.sin(an) * 22), (cx + math.cos(an) * 22, cy + math.sin(an) * 22)],
                        (90, 90, 96), 2.4)
            cv.ellipse(cx, cy, 6, fill=STEEL, stroke=True, lw=1)
    if tail and last:
        cv.rect(x0 + w - 2, body_bot - 70, 20, 40, fill=(40, 36, 36), stroke=True, lw=1.5, r=3)
        cv.ellipse(x0 + w + 8, body_bot - 50, 7, fill=(200, 40, 40), stroke=True, lw=1.2)


@prop('coach', w=1120, h=330)
def coach(cv, t=0.0, n=1, lit=0.0, doors=True, roll=0.0, tail=False, wear=1.0, **kw):
    """Local-train coaches in side view; origin = rail level under the middle of the train."""
    total = n * COACH_W
    for i in range(int(n)):
        x0 = -total / 2 + i * COACH_W
        _coach_one(cv, x0, t, lit, doors, roll, tail, i == n - 1, wear)
        if i < n - 1:
            cv.rect(x0 + COACH_W - 22, -COACH_H + 60, 24, COACH_H - FLOOR - 70, fill=(30, 30, 30))   # gangway


@prop_glow('coach')
def coach_glow(cv, t=0.0, n=1, lit=0.0, tail=False, **kw):
    total = n * COACH_W
    w, h = COACH_W - 20, COACH_H
    for i in range(int(n)):
        x0 = -total / 2 + i * COACH_W
        if lit > 0.02:
            for k in range(8):
                wx = x0 + 160 + k * (w - 320) / 8 + 6
                ww = (w - 320) / 8 - 24
                f = 0.85 + 0.15 * math.sin(t * 7 + k * 1.7 + i)
                cv.rect(wx + 2, -h + 122, ww - 4, 86, fill=tuple(int(c * lit * f * 0.8) for c in WIN_LIT))
                for b in range(1, 5):
                    cv.line([(wx, -h + 120 + b * 18), (wx + ww, -h + 120 + b * 18)], (0, 0, 0), 2.0)
        if tail and i == n - 1:
            cv.ellipse(x0 + w + 8, -FLOOR - 50, 7, fill=(255, 60, 50))
            cv.glow(x0 + w + 8, -FLOOR - 50, 46, (255, 50, 40), 0.9)


@prop('coach_end', w=300, h=340)
def coach_end(cv, t=0.0, lamp=1.0, **kw):
    """The rear face of the last coach seen straight down the track (origin = between the rails)."""
    cv.rect(-150, -330, 300, 252, fill=MAROON, stroke=True, lw=3, r=8)
    cv.poly([(-150, -320), (-120, -344), (120, -344), (150, -320)], fill=(110, 110, 110), stroke=True, lw=2)
    cv.rect(-40, -300, 80, 200, fill=(30, 22, 22), stroke=True, lw=2)                      # gangway door
    cv.rect(-150, -110, 300, 30, fill=(40, 40, 44))
    for sx in (-100, 100):
        cv.rect(sx - 20, -80, 40, 50, fill=(50, 50, 56))
        cv.ellipse(sx, -40, 24, 10, fill=(70, 70, 74))
    cv.ellipse(0, -96, 12, fill=(150, 30, 30), stroke=True, lw=1.4)


@prop_glow('coach_end')
def coach_end_glow(cv, t=0.0, lamp=1.0, **kw):
    if lamp > 0.02:
        cv.ellipse(0, -96, 12, fill=(int(255 * lamp), int(60 * lamp), int(50 * lamp)))
        cv.glow(0, -96, 120, (255, 50, 40), 0.9 * lamp)

# ====================================================================== tickets


def _ticket_face(cv, col, frm, to, back, punched, old, date, cls, fare):
    c = TICKET_COL.get(col, col) if isinstance(col, str) else col
    if old > 0:
        c = mix(c, (180, 150, 90), 0.35 * old)
    cv.rect(-30, -17, 60, 34, fill=c, stroke=(70, 56, 40), lw=1.0, r=2.5)
    ink = (40, 30, 30)
    if not back:
        cv.rect(-27, -14.5, 54, 7, fill=(*shade(c, 0.85), 1.0))
        put_text(cv, 'পূর্ব রেলওয়ে', 0, -11, 5.4, fill=ink)
        put_text(cv, frm, 0, -2.5, 6.6, fill=ink)
        put_text(cv, 'থেকে', 0, 3.4, 3.6, fill=ink, bold=False)
        put_text(cv, to, 0, 9.5, 6.6, fill=ink)
        put_text(cv, cls, -21, 13.2, 3.4, fill=ink, bold=False)
        put_text(cv, fare, 21, 13.2, 3.4, fill=ink, bold=False)
    else:
        put_text(cv, '০০৪১৭', -14, -9, 5, fill=ink)
        with cv.at(9, 3, -8):
            cv.ellipse(0, 0, 15, 9, stroke=(110, 40, 60, 0.85), lw=1.2)
            put_text(cv, date, 0, -1.5, 4.6, fill=(110, 40, 60), alpha=0.95)
            put_text(cv, 'কদমতলি', 0, 4.4, 3.2, fill=(110, 40, 60), alpha=0.85, bold=False)
    if old > 0:
        for k in range(5):
            cv.ellipse(rnd(3, k, -24, 24), rnd(3, k + 9, -12, 12), rnd(3, k + 20, 3, 8), rnd(3, k + 30, 2, 5),
                       fill=(120, 90, 50, 0.18 * old))
        cv.line([(-30, 6), (30, 4)], (120, 100, 70, 0.4 * old), 0.6)                       # a fold
    if punched > 0.01:
        r = 3.4 * clamp(punched * 1.4)
        cv.ellipse(18, -2, r, r * 0.8, fill=(12, 10, 10))


@prop('ticket', w=60, h=34, grip=(-26, 0), carry='rigid', hand='pinch', arm='chest')
def ticket(cv, t=0.0, col='buff', frm='শিয়ালদহ', to='কদমতলি', back=False, punched=0.0, old=0.0, date='১৬ পৌষ',
           cls='দ্বিতীয় শ্রেণি', fare='টা. ৯.০০', flutter=0.0, flat=0.0, **kw):
    """An Edmondson card ticket, origin = its centre.  flutter 0..1 = it rocks as if in a wind; flat 0..1 = lying
    on the ground in the oblique side view (squashed to 35 % height)."""
    a = math.sin(t * 13.0) * 14 * flutter
    sy = (1.0 - 0.3 * flutter * (0.5 + 0.5 * math.sin(t * 9.0))) * (1.0 - 0.65 * clamp(flat))
    with cv.at(0, 0, a, 1.0, sy):
        _ticket_face(cv, col, frm, to, back, punched, old, date, cls, fare)


@prop('ticket_fan', w=70, h=40, grip=(0, 10), carry='rigid', hand='pinch', arm='chest')
def ticket_fan(cv, t=0.0, n=5, odd=-1, spread=1.0, col='buff', **kw):
    """n tickets fanned out from a pinch point at the origin (held in a hand); `odd` = index of the yellow one."""
    n = int(n)
    for i in range(n):
        a = (i - (n - 1) / 2) * 13 * spread
        with cv.at(0, 10, a):
            with cv.at(0, -26):
                _ticket_face(cv, 'yellow' if i == odd else col, 'শিয়ালদহ', 'কদমতলি', False, 0, 0.6 if i == odd else 0,
                             '১৬ পৌষ', 'দ্বিতীয় শ্রেণি', 'টা. ৯.০০')

# ====================================================================== the halt gate


@prop('ticket_gate', w=200, h=150)
def ticket_gate(cv, t=0.0, open=0.0, **kw):
    """Two whitewashed brick posts and a low wooden swing gate between them; origin = middle of the gap."""
    for sx in (-100, 100):
        cv.rect(sx - 14, -150, 28, 150, fill=(226, 220, 204), stroke=True, lw=2)
        cv.rect(sx - 18, -158, 36, 12, fill=(206, 198, 180), stroke=True, lw=1.6)
        cv.rect(sx - 14, -40, 28, 40, fill=(170, 80, 64))
    w = 172 * (1 - 0.85 * clamp(open))
    x0 = -86
    cv.rect(x0, -98, w, 10, fill=WOOD, stroke=True, lw=1.6)
    cv.rect(x0, -38, w, 10, fill=WOOD, stroke=True, lw=1.6)
    for k in range(6):
        px = x0 + 6 + k * (w - 12) / 5
        cv.rect(px - 4, -104, 8, 80, fill=WOOD_L, stroke=True, lw=1.2)
    cv.line([(x0 + 4, -36), (x0 + w - 4, -96)], WOOD_D, 6)
    cv.rect(-150, -150 - 46, 92, 34, fill=(40, 60, 110), stroke=True, lw=1.6, r=3)
    put_text(cv, 'বাহির', -104, -150 - 29, 18, fill=(244, 240, 226))

# ====================================================================== van-rickshaw

VAN_R_REAR, VAN_R_FRONT = 42.0, 46.0
VAN_REAR = (-90.0, -VAN_R_REAR)
VAN_FRONT = (190.0, -VAN_R_FRONT)
VAN_BB, VAN_CRANK = (128.0, -50.0), 16.0
PLATFORM = (-230.0, 60.0, -112.0)           # x0, x1, top y of the plank platform


def van_geom(roll=0.0):
    a = roll / VAN_R_REAR * 0.45
    bb = VAN_BB
    g = {'saddle': (118.0, -126.0), 'grip': (172.0, -148.0), 'bb': bb, 'crank': VAN_CRANK,
         'pedal_a': (bb[0] + math.sin(a) * VAN_CRANK, bb[1] + math.cos(a) * VAN_CRANK),
         'pedal_b': (bb[0] - math.sin(a) * VAN_CRANK, bb[1] - math.cos(a) * VAN_CRANK),
         'rear': VAN_REAR, 'front': VAN_FRONT, 'lamp': (-30.0, -96.0)}
    x0, x1, top = PLATFORM
    for k in range(5):
        g['seat_%d' % k] = (x0 + 26 + k * (x1 - x0 - 46) / 4.0, top)
    return g


def _van_wheel(cv, x, y, r, spin):
    cv.ellipse(x, y, r - 2.5, stroke=(34, 30, 30), lw=6.0)
    cv.ellipse(x, y, r - 7, stroke=(176, 180, 186), lw=1.6)
    for i in range(12):
        an = spin + i * math.pi / 6
        cv.line([(x + math.cos(an) * 3, y + math.sin(an) * 3), (x + math.cos(an) * (r - 8), y + math.sin(an) * (r - 8))],
                (160, 164, 170), 0.9)
    cv.ellipse(x, y, 4.5, fill=STEEL, stroke=True, lw=1.0)


@prop('van', w=440, h=160)
def van(cv, t=0.0, roll=0.0, load=0.0, **kw):
    """Van-rickshaw facing right; origin = ground under the middle.  roll = distance travelled (wheels, cranks);
    load 0..1 = the springs sag under a heavy load."""
    g = van_geom(roll)
    sag = 5.0 * clamp(load)
    x0, x1, top = PLATFORM
    top += sag
    frame = (40, 52, 60)
    # far rear wheel peeks under the platform
    _van_wheel(cv, VAN_REAR[0] + 10, VAN_REAR[1] - 2, VAN_R_REAR - 4, roll / VAN_R_REAR + 0.4)
    # chassis: from the rear axle to the head tube
    cv.line([(VAN_REAR[0], VAN_REAR[1]), (x1, top + 14), (150, -112), (VAN_FRONT[0] - 8, -128)], frame, 6)
    cv.line([(VAN_BB[0], VAN_BB[1]), (118, -122)], frame, 6)                                   # seat tube
    cv.line([(VAN_BB[0], VAN_BB[1]), (x1, top + 14)], frame, 5)
    cv.line([(VAN_BB[0], VAN_BB[1]), (VAN_REAR[0], VAN_REAR[1])], (60, 60, 64), 1.5)           # chain
    cv.line([(VAN_FRONT[0] - 8, -128), VAN_FRONT], frame, 5)                                   # fork
    cv.line([(VAN_FRONT[0] - 8, -128), (VAN_FRONT[0] - 14, -146), (172, -148)], frame, 4)      # stem + bar
    cv.ellipse(172, -148, 6, 4, fill=(30, 30, 30))
    # saddle
    cv.blob([(100, -128), (136, -130), (138, -122), (104, -120)], fill=(70, 46, 36), stroke=True, lw=1.4)
    # platform: planks with a raised rim at the back
    cv.rect(x0, top, x1 - x0, 14, fill=WOOD_L, stroke=True, lw=1.8)
    for k in range(1, 9):
        xx = x0 + k * (x1 - x0) / 9
        cv.line([(xx, top + 1), (xx, top + 13)], WOOD_D, 1.2)
    cv.rect(x0, top + 14, x1 - x0, 6, fill=(56, 60, 64))
    cv.rect(x0 - 4, top - 10, 8, 24, fill=WOOD, stroke=True, lw=1.2)
    # near wheels
    _van_wheel(cv, VAN_REAR[0], VAN_REAR[1] + sag * 0.2, VAN_R_REAR, roll / VAN_R_REAR)
    _van_wheel(cv, VAN_FRONT[0], VAN_FRONT[1], VAN_R_FRONT, roll / VAN_R_FRONT)
    cv.line([(VAN_REAR[0], VAN_REAR[1]), (VAN_REAR[0] + 10, top + 14)], frame, 4)               # spring hanger
    # cranks
    for k, c in (('pedal_b', (70, 70, 74)), ('pedal_a', (40, 40, 44))):
        px, py = g[k]
        cv.line([VAN_BB, (px, py)], c, 4)
        cv.rect(px - 7, py - 2, 14, 4, fill=c)
    cv.ellipse(*VAN_BB, 7, fill=(80, 80, 86), stroke=True, lw=1.2)
    # the lamp hook
    lx, ly = g['lamp']
    cv.line([(lx, top + 18), (lx, ly - 6)], IRON, 1.2)


class Van(Bike):
    """A van-rickshaw that travels like a Bike.  Seats: 'saddle' (the puller pedals) and 'seat' (k = 0..4, from the
    back of the platform to the front: sitting on its near edge, facing the camera, legs hanging)."""

    def __init__(self, s, x, y, scale=1.0, lamp=True, **state):
        self.y, self.k, self.flip = float(y), float(scale), False
        self.dir = 1.0
        self.X = Track(float(x))
        self.x0 = float(x)
        self.p = s.prop('van', x, y, s=scale, **state)
        self.p.pos = Fn(lambda t: (self.X.value(t), self.y))
        self.p.tracks['roll'] = Fn(lambda t: (self.X.value(t) - self.x0) / self.k)
        self.p.casts_shadow = True
        self.p.z = self.y - 0.5
        self.riders = []
        self.lamp = None
        if lamp:
            self.lamp = s.prop('kupi', x, y, s=scale, lit=1.0)
            self.lamp.pos = Fn(lambda t: (self.pt('lamp', t)[0], self.pt('lamp', t)[1] + 30 * self.k))
            self.lamp.z = self.y + 30
            self.lamp.casts_shadow = False

    def pt(self, name, t):
        g = van_geom(self.p.state(t).get('roll', 0.0))
        lx, ly = g[name]
        return (self.X.value(t) + lx * self.k, self.y + ly * self.k)

    def mount(self, actor, seat='saddle', k=0, dx=0.0, at=0.0, lean=None, hands=True, face=0.0):
        if seat == 'saddle':
            actor.pos = Fn(lambda t: (self.pt('saddle', t)[0] + dx, self.y))
            actor.z = self.y + 0.3
            actor.depth_scale = 0.0
            actor.gesture('pedal', at=at - 0.05, hold=None, fade_in=0.01, bike=self, lean=12.0 if lean is None else lean)
            if hands:
                for side, d in (('l', 0.0), ('r', -5.0)):
                    actor.gesture('reach', at=at - 0.05, hold=None, fade_in=0.01, side=side, hand='grip', lean=False,
                                  target=lambda t, d=d: (self.pt('grip', t)[0] + d, self.pt('grip', t)[1] + 1))
        else:
            name = 'seat_%d' % k
            actor.pos = Fn(lambda t, n=name: (self.pt(n, t)[0] + dx, self.y + 14 * self.k))
            actor.z = self.y + 2.0 + k * 0.1
            actor.depth_scale = 0.0
            actor.gesture('perch', at=at - 0.05, hold=None, fade_in=0.01, bike=self, seat=name, lean=0.0 if lean is None else lean)
        self.riders.append((actor, seat))
        return actor

# ====================================================================== small things


@prop('tin_box', w=90, h=60, grip=(0, -62), carry='hang', arm='hang', hand='grip')
def tin_box(cv, t=0.0, open=0.0, doll=True, col=(70, 110, 90), dust=0.0, **kw):
    """The clerk's small tin trunk; origin = base centre.  open 0..1 lifts the lid (hinged at the back)."""
    o = clamp(open)
    cv.rect(-44, -46, 88, 46, fill=col, stroke=True, lw=1.8, r=3)
    cv.rect(-44, -30, 88, 12, fill=(200, 150, 80))                                  # painted band
    for k in range(5):
        cx = -34 + k * 17
        for p in range(5):
            a = p * 72
            cv.ellipse(cx + math.cos(math.radians(a)) * 3.2, -24 + math.sin(math.radians(a)) * 3.2, 2.2, fill=(190, 60, 60))
        cv.ellipse(cx, -24, 1.6, fill=(250, 220, 120))
    cv.rect(-44, -4, 88, 4, fill=shade(col, 0.7))
    if o < 0.05:
        cv.rect(-46, -58, 92, 14, fill=shade(col, 1.1), stroke=True, lw=1.8, r=4)
        cv.rect(-6, -50, 12, 14, fill=BRASS, stroke=True, lw=1.0, r=2)
        cv.arc(0, -60, 10, 6, 180, 360, IRON, 2.2)
    else:
        if doll:
            with cv.at(4, -44, -78):
                doll_prop(cv, t)
        h = 46 * o
        cv.poly([(-46, -46), (46, -46), (46, -46 - h), (-46, -46 - h)], fill=shade(col, 0.78), stroke=True, lw=1.6)
        cv.rect(-40, -46 - h * 0.9, 80, h * 0.75, fill=(200, 60, 60, 0.6))          # a red cloth lining
    if dust > 0:
        cv.rect(-44, -58, 88, 58, fill=(200, 190, 170, 0.3 * dust))


@prop('doll', w=30, h=60, grip=(0, -30), carry='upright', arm='chest', hand='grip')
def doll_prop(cv, t=0.0, **kw):
    """A cloth doll in a red sari with a gold border, black wool hair, painted eyes; origin = its feet."""
    red, gold = (196, 40, 46), (232, 188, 70)
    cv.blob([(-11, 0), (11, 0), (9, -30), (-9, -30)], fill=red, stroke=True, lw=1.2)
    cv.line([(-11, -2), (11, -2)], gold, 2.4)
    cv.poly([(-8, -30), (9, -32), (-2, -8)], fill=shade(red, 0.86))                    # the pallu
    cv.line([(-8, -30), (-2, -8)], gold, 1.6)
    cv.rect(-8, -40, 16, 11, fill=(220, 120, 60), stroke=True, lw=1.0, r=3)            # blouse
    cv.line([(-8, -38), (-13, -24)], (226, 186, 150), 3)
    cv.line([(8, -38), (13, -24)], (226, 186, 150), 3)
    cv.ellipse(0, -48, 8, 9, fill=(232, 196, 160), stroke=True, lw=1.1)
    cv.pie(0, -50, 9, 8, 180, 360, fill=(30, 26, 26))
    cv.ellipse(0, -56, 4.5, 3.5, fill=(30, 26, 26))
    cv.ellipse(-3, -48, 1.1, fill=DARK)
    cv.ellipse(3, -48, 1.1, fill=DARK)
    cv.arc(0, -45, 2.4, 1.6, 20, 160, (170, 40, 40), 1.0)
    cv.ellipse(0, -51.5, 1.0, fill=(200, 30, 30))


@prop('mosquito_net', w=520, h=260)
def mosquito_net(cv, t=0.0, w=520, h=250, depth=90, a=1.0, **kw):
    """A white cotton mosquito net hung over a bed (origin = front-bottom centre of the bed top): a translucent
    box, the front panel slightly sagging, tucked edges, the mesh drawn as fine lines."""
    a = clamp(a)
    col = (236, 236, 230)
    x0, x1 = -w / 2, w / 2
    top = -h
    sway = math.sin(t * 0.6) * 3
    cv.poly([(x0 + 20, top - depth * 0.3), (x1 - 20, top - depth * 0.3), (x1, top), (x0, top)], fill=(*col, 0.16 * a))
    cv.poly([(x0, top), (x1, top), (x1 + sway * 0.3, 0), (x0 + sway * 0.3, 0)], fill=(*col, 0.22 * a))
    for k in range(0, int(w), 9):
        cv.line([(x0 + k, top), (x0 + k + sway * 0.3, 0)], (*col, 0.10 * a), 0.7)
    for k in range(0, int(h), 9):
        cv.line([(x0, top + k), (x1, top + k)], (*col, 0.08 * a), 0.6)
    for sx in (x0, x1):
        cv.line([(sx, top), (sx + sway * 0.3, 0)], (*col, 0.5 * a), 1.6)
    cv.line([(x0, top), (x1, top)], (*col, 0.5 * a), 1.6)
    cv.line([(x0 + 20, top - depth * 0.3), (x0, top)], (*col, 0.4 * a), 1.2)
    cv.line([(x1 - 20, top - depth * 0.3), (x1, top)], (*col, 0.4 * a), 1.2)
    cv.rect(x0, -10, w, 10, fill=(*col, 0.35 * a))


@prop('pencil_box', w=70, h=24, grip=(0, -6), carry='upright', arm='chest', hand='flat')
def pencil_box(cv, t=0.0, open=0.0, ticket=True, warm=0.0, **kw):
    """A tin pencil box seen from above-front (origin = base centre); open 0..1; ticket = the yellow ticket inside;
    warm 0..1 = a faint heat shimmer over it."""
    col = (60, 120, 170)
    cv.rect(-34, -18, 68, 18, fill=col, stroke=True, lw=1.4, r=3)
    cv.rect(-30, -15, 60, 12, fill=(40, 36, 40))
    if open > 0.05:
        cv.line([(-24, -10), (8, -12)], (230, 190, 60), 3)                         # a pencil
        cv.line([(8, -12), (12, -12.2)], (60, 50, 40), 2)
        if ticket:
            with cv.at(4, -8, 4, 0.42):
                _ticket_face(cv, 'yellow', 'শিয়ালদহ', 'কদমতলি', False, 0, 0.6, '১৬ পৌষ', '', '')
        cv.poly([(-34, -18), (34, -18), (34, -18 - 20 * open), (-34, -18 - 20 * open)], fill=shade(col, 1.15), stroke=True, lw=1.2)
        for k, sx in enumerate((-18, 0, 18)):                                       # three printed stars on the lid
            cv.ellipse(sx, -18 - 10 * open, 3.2, 3.2 * clamp(open), fill=(250, 214, 90) if k != 1 else (240, 240, 240))
    else:
        cv.rect(-35, -20, 70, 6, fill=shade(col, 1.15), stroke=True, lw=1.2, r=2)
    if warm > 0.01:
        for k in range(3):
            y = -24 - k * 9 - (t * 12) % 9
            cv.line([(-10 + k * 8, y), (-6 + k * 8, y - 6), (-10 + k * 8, y - 12)], (255, 200, 140, 0.35 * warm), 1.2, smooth=True)


@prop('drawing', w=80, h=60, grip=(0, 0), carry='upright', arm='chest', hand='flat')
def drawing(cv, t=0.0, a=1.0, **kw):
    """A child's crayon drawing on an exercise-book page (origin = centre): a stick man in a shirt holding a box,
    a train line, a house with a door."""
    cv.rect(-40, -30, 80, 60, fill=(244, 240, 226), stroke=(150, 140, 120), lw=1.0)
    for k in range(6):
        cv.line([(-38, -22 + k * 9), (38, -22 + k * 9)], (170, 190, 220, 0.6), 0.5)
    blue, red, black = (60, 80, 180), (200, 60, 50), (30, 30, 30)
    cv.line([(-36, 22), (-8, 22)], black, 1.2)
    for k in range(5):
        cv.line([(-34 + k * 6, 20), (-34 + k * 6, 24)], black, 0.8)
    cv.ellipse(-6, -14, 5, fill=None, stroke=black, lw=1.2)                               # the man
    cv.line([(-6, -9), (-6, 6)], blue, 2.0)
    cv.line([(-6, 6), (-10, 18)], black, 1.2)
    cv.line([(-6, 6), (-2, 18)], black, 1.2)
    cv.line([(-6, -5), (-14, 2)], black, 1.2)
    cv.line([(-6, -5), (2, 0)], black, 1.2)
    cv.rect(1, -4, 10, 8, fill=(80, 150, 100), stroke=black, lw=0.9)                       # his box
    cv.poly([(16, 0), (26, -12), (36, 0)], fill=None, stroke=red, lw=1.2)                    # a house
    cv.rect(18, 0, 16, 14, stroke=red, lw=1.2)
    cv.rect(24, 5, 5, 9, fill=(120, 80, 40))


@prop('thonga', w=20, h=30, grip=(0, -8), carry='upright', arm='chest', hand='grip')
def thonga(cv, t=0.0, **kw):
    """A newspaper cone of jhalmuri: puffed rice heaped at the top, a green chilli."""
    cv.poly([(-10, -26), (10, -26), (0, 0)], fill=(214, 206, 186), stroke=True, lw=1.0)
    for k in range(3):
        cv.line([(-7 + k * 2, -22 + k * 5), (7 - k * 2, -22 + k * 5)], (120, 120, 120, 0.6), 0.6)
    cv.ellipse(0, -27, 10, 5, fill=(232, 210, 160), stroke=True, lw=0.8)
    cv.line([(2, -30), (8, -34)], (60, 140, 60), 1.8)


@prop('tube_light', w=40, h=330, light={'dx': 0, 'dy': -300, 'color': (0.95, 1.05, 1.15), 'radius': 520, 'flicker': 0.15})
def tube_light(cv, t=0.0, lit=1.0, **kw):
    """Present-day halt light: a concrete pole with a tube-light bracket; origin = foot of the pole."""
    cv.poly([(-8, 0), (8, 0), (5, -320), (-5, -320)], fill=(190, 186, 176), stroke=True, lw=1.6)
    cv.line([(0, -306), (34, -312)], IRON, 3)
    cv.rect(-6, -318, 76, 10, fill=(80, 84, 90), stroke=True, lw=1.2, r=2)
    cv.rect(-2, -309, 68, 5, fill=(236, 240, 244) if lit > 0.1 else (150, 150, 150), r=2)


@prop_glow('tube_light')
def tube_light_glow(cv, t=0.0, lit=1.0, **kw):
    if lit > 0.05:
        cv.rect(-2, -309, 68, 5, fill=(int(240 * lit), int(250 * lit), 255), r=2)
        cv.glow(32, -306, 110, (200, 225, 255), 0.6 * lit, ry=60)


@prop('shoeprint', w=14, h=30)
def shoeprint(cv, t=0.0, a=1.0, squash=1.0, len=30, side='l', dir=0.0, col=(70, 62, 58), **kw):
    """A city-shoe print in dew (a sole and a separate heel with nail dots), same conventions as `footprint`."""
    a = clamp(a)
    if a <= 0.01:
        return
    m = 1.0 if side == 'l' else -1.0
    with cv.at(0, 0, 0, 1.0, squash):
        with cv.at(0, 0, dir, len / 30.0):
            sole = [(0, -15), (4.8, -12.5), (5.6, -5), (4.4, 1.5), (-4.4, 1.5), (-5.6, -6), (-4.6, -12.6)]
            sole = [(x * m, y) for x, y in sole]
            cv.blob(sole, fill=(*col, 0.55 * a))
            cv.rect(-4.2, 5, 8.4, 9.5, fill=(*col, 0.55 * a), r=2)
            for k in range(4):
                cv.ellipse(-2.4 + k * 1.6, 12.5, 0.6, fill=(*shade(col, 0.5), 0.6 * a))
            for y in (-10, -6, -2):
                cv.line([(-3.6 * m, y), (3.6 * m, y - 0.4)], (220, 220, 210, 0.3 * a), 0.8, cap='butt')

# ====================================================================== sets


class TrainIn(SetBase):
    """Inside a local-train compartment (side view of the long bench): three barred windows in the back wall
    (the outside scrolls by: speed= world units / s; fog_win 0..1 turns the view to fog), a slatted wooden bench
    under them (people sit facing the camera: feet y ~ 600, seat height ~ 470), luggage rack above, ceiling
    fans, the open doorway at the right end with the corner seat next to it.

    Options: speed=0 (0 = standing still), fog_win=0.0, dusk tint follows the mood.
    Anchors: seat_0 .. seat_4 (seat points on the bench, left to right; seat_4 = the corner seat), door (centre of
             the doorway), window_0..2 (centres), floor (640, 640).
    Wall plane (0, 1600, 520, 60).  Feet: y 580-700.
    """
    name = 'train_in'
    width = 1600
    indoor = True
    floor_y = 520
    walk = (580, 700)
    wall = (-200, 1800, 520, 60)
    WINS = ((170, 180, 260, 170), (560, 180, 260, 170), (950, 180, 260, 170))
    DOOR = (1340, 120, 170, 400)
    openings = tuple(WINS) + (DOOR,)
    anchors = {'seat_0': (250, 470), 'seat_1': (470, 470), 'seat_2': (690, 470), 'seat_3': (910, 470),
               'seat_4': (1170, 470), 'door': (1425, 330), 'floor': (640, 640),
               'window_0': (300, 265), 'window_1': (690, 265), 'window_2': (1080, 265)}

    def __init__(self, mood_='day', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _outside(self, cv, t):
        m = self.mood
        sp = float(self.opts.get('speed', 0.0))
        fog = float(self.opts.get('fog_win', 0.0))
        sky = (196, 214, 226) if not m.night else (40, 50, 76)
        if m.name == 'dusk':
            sky = (220, 170, 140)
        cv.rect(self.x0, Y0, self.x1 - self.x0, 560, fill=sky)
        off = -(t * sp)
        hz = 330
        for k in range(-2, 12):                                                 # far tree line
            x = (k * 260 + off * 0.25) % 2400 - 400
            cv.ellipse(x, hz, 140, 40, fill=far(m, (90, 120, 80), 0.5))
        cv.rect(self.x0, hz, self.x1 - self.x0, 260, fill=far(m, (168, 160, 96), 0.25))
        for k in range(-2, 30):                                                 # paddy stubble rows, palms, poles
            x = (k * 120 + off) % 3000 - 500
            cv.line([(x, hz + 30), (x - 40, hz + 200)], far(m, (140, 130, 80), 0.2), 2)
        for k in range(-1, 8):
            x = (k * 420 + off * 0.6) % 2800 - 400
            trees.palm(cv, x, hz + 10, 160, self.seed + k, sway=0)
        for k in range(-1, 10):
            x = (k * 330 + off * 1.4) % 3200 - 600
            cv.rect(x, 120, 8, 300, fill=(70, 70, 70))
        if fog > 0:
            cv.rect(self.x0, Y0, self.x1 - self.x0, 600, fill=(*((200, 204, 210) if not m.night else (110, 118, 140)), 0.92 * fog))

    def _room(self, cv, t):
        f = self.floor_y
        wall = (150, 160, 130)
        # the wall around the openings
        cv.rect(self.x0, Y0, self.x1 - self.x0, 180 - Y0, fill=wall)
        cv.rect(self.x0, 350, self.x1 - self.x0, f - 350, fill=wall)
        xs = [self.x0] + [v for (x, y, w, h) in self.WINS for v in (x, x + w)] + [self.DOOR[0], self.DOOR[0] + self.DOOR[2], self.x1]
        for i in range(0, len(xs) - 1, 2):
            cv.rect(xs[i], 170, xs[i + 1] - xs[i], 190, fill=wall)
        dx, dy, dw, dh = self.DOOR
        cv.rect(dx, Y0, dw, dy - Y0, fill=wall)
        cv.rect(self.x0, f - 20, self.x1 - self.x0, 20, fill=shade(wall, 0.8))
        for (x, y, w, h) in self.WINS:                                           # window frames and bars
            cv.rect(x - 8, y - 8, w + 16, h + 16, stroke=(90, 90, 80), lw=6)
            for b in range(1, 6):
                cv.line([(x, y + b * h / 6), (x + w, y + b * h / 6)], (120, 124, 124), 4)
            cv.rect(x - 10, y + h + 8, w + 20, 8, fill=(110, 100, 80), stroke=True, lw=1.2)
        cv.rect(dx - 10, dy - 10, dw + 20, dh + 10, stroke=(90, 90, 80), lw=8)
        cv.line([(dx + 12, dy + 30), (dx + 12, dy + dh - 20)], STEEL, 4)
        # luggage rack and ceiling
        cv.rect(self.x0, Y0, self.x1 - self.x0, 70 - Y0, fill=(190, 196, 180))
        cv.rect(self.x0, 120, dx - self.x0 - 20, 8, fill=(80, 80, 84))
        for x in range(int(self.x0), int(dx - 20), 18):
            cv.line([(x, 128), (x + 6, 150)], (90, 90, 94), 1.4)
        cv.rect(self.x0, 150, dx - self.x0 - 20, 5, fill=(80, 80, 84))
        for fx in (420, 1000):
            cv.rect(fx - 4, 70, 8, 26, fill=(60, 60, 64))
            cv.ellipse(fx, 100, 54, 8, fill=(60, 66, 70), stroke=True, lw=1.2)
        # floor
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=(120, 110, 96))
        for k in range(12):
            cv.line([(self.x0, f + 18 + k * 26), (self.x1, f + 18 + k * 26)], (104, 96, 84), 1.2)
        # the bench (back rest against the wall, slatted seat)
        x0b, x1b = 120, 1310
        for k in range(4):
            cv.rect(x0b, 380 + k * 18, x1b - x0b, 12, fill=WOOD_L, stroke=True, lw=1.2, r=2)
        cv.rect(x0b, 462, x1b - x0b, 16, fill=WOOD, stroke=True, lw=1.4, r=2)
        cv.rect(x0b, 478, x1b - x0b, 8, fill=WOOD_D)
        for lx in (x0b + 20, 700, x1b - 30):
            cv.rect(lx, 486, 10, f + 70 - 486, fill=(70, 70, 74))
        # the corner seat's dust and the mark
        sx, sy = self.anchors['seat_4']
        cv.ellipse(sx, sy - 2, 70, 6, fill=(200, 190, 170, 0.35))

    def layers(self):
        return [Layer('outside', 'sky', self._outside, 1.0, static=float(self.opts.get('speed', 0.0)) == 0.0),
                Layer('room', 'bg', self._room, 1.0)]


class BilSide(_Outdoor):
    """The far side of the line at the halt: a raised railway embankment across the frame (rails on top at y 380),
    dark reeds and the open water of the বিল below it toward the camera; no platform on this side.

    Anchors: rail (960, 380: rail level, put a 'coach' prop here), water (900, 640), reeds_l (300, 560),
             reeds_r (1600, 560), foot (960, 470: the foot of the embankment slope).
    Feet: y 440-520 on the slope; the water is not walkable.
    """
    name = 'bil_side'
    width = 1920
    horizon = 330
    floor_y = 400
    walk = (440, 520)
    anchors = {'rail': (960, 380), 'water': (900, 640), 'reeds_l': (300, 560), 'reeds_r': (1600, 560),
               'foot': (960, 470)}

    def _far(self, cv, t):
        m = self.mood
        trees.tree_line(cv, self.x0, self.x1, self.horizon + 6, 70, far(m, (70, 96, 80), 0.6), self.seed + 2)

    def _bank(self, cv, t):
        s = self.seed
        cv.rect(self.x0, self.horizon, self.x1 - self.x0, 60, fill=far(self.mood, (110, 120, 90), 0.4))
        cv.poly([(self.x0, 384), (self.x1, 384), (self.x1, 470), (self.x0, 470)], fill=(130, 110, 90))      # embankment
        for i in range(60):
            cv.ellipse(rnd(s, i, self.x0, self.x1), rnd(s, i + 70, 392, 466), rnd(s, i + 140, 4, 9), 3,
                       fill=shade((130, 110, 90), 0.8 if i % 2 else 1.15))
        for x in range(int(self.x0), int(self.x1), 40):                                                      # sleeper ends
            cv.rect(x, 378, 26, 8, fill=(84, 66, 56))
        cv.rect(self.x0, 372, self.x1 - self.x0, 6, fill=(170, 172, 180))
        # water
        cv.rect(self.x0, 470, self.x1 - self.x0, Y1 - 470, fill=(70, 90, 100))
        for k in range(26):
            y = 490 + k * 12
            x = rnd(s, k + 300, self.x0, self.x1 - 300)
            cv.line([(x, y), (x + rnd(s, k + 340, 60, 260), y)], (140, 160, 170, 0.45), 1.4)

    def _reeds(self, cv, t):
        s = self.seed
        for grp, (cx, n) in enumerate(((180, 26), (560, 14), (1380, 18), (1760, 28))):
            for i in range(n):
                x = cx + rnd(s, grp * 50 + i, -120, 120)
                h = rnd(s, grp * 50 + i + 500, 90, 220)
                sw = math.sin(t * 0.8 + i) * 4
                cv.line([(x, 720), (x + sw, 720 - h)], (60, 76, 50), 2.4)
                cv.ellipse(x + sw, 720 - h, 3, 12, fill=(120, 100, 70))

    def layers(self):
        return [self._sky_layer(), Layer('far', 'bg', self._far, 0.4), Layer('bank', 'bg', self._bank, 1.0),
                Layer('reeds', 'front', self._reeds, 1.15, static=False)]


class TrackFog(_Outdoor):
    """Looking down the line from the end of the platform: two rails and sleepers converging to a vanishing point
    (640, 330), the platform edge and a lamp post at the left, a signal far away.  For the train leaving into fog
    (put 'coach_end' on the track centre line and shrink it toward VP).

    Anchors: vp (640, 330), track (640, 700), lamp (220, 150), platform (220, 600).
    """
    name = 'track_fog'
    width = 1280
    horizon = 330
    floor_y = 330
    walk = (560, 700)
    anchors = {'vp': (640, 330), 'track': (640, 700), 'lamp': (200, 120), 'platform': (180, 600)}

    def _ground(self, cv, t):
        vx, vy = self.anchors['vp']
        cv.rect(self.x0, vy, self.x1 - self.x0, Y1 - vy, fill=(110, 104, 96))
        cv.poly([(self.x0, vy), (vx - 10, vy), (self.x0 + 300, Y1), (self.x0, Y1)], fill=(176, 166, 152))   # platform
        cv.poly([(self.x0, Y1), (self.x0 + 300, Y1), (vx - 10, vy), (vx - 14, vy)], fill=(236, 226, 190, 0.4))
        cv.poly([(vx + 20, vy), (self.x1, vy + 30), (self.x1, Y1), (vx + 300, Y1)], fill=(90, 100, 80))      # the far side
        for k in range(1, 40):                                                                              # sleepers
            u = (k / 40.0) ** 2.2
            y = vy + (Y1 - vy) * u
            hw = 10 + 420 * u
            cv.line([(vx - hw, y), (vx + hw, y)], (84, 66, 56), max(1.0, 18 * u))
        for sg in (-1, 1):
            cv.line([(vx + sg * 3, vy), (vx + sg * 270, Y1)], (170, 172, 180), 4)
        lx, ly = self.anchors['lamp']
        cv.limb([(lx, 640), (lx, ly + 30)], 12, (70, 78, 84), lw=2)
        cv.poly([(lx - 20, ly + 30), (lx + 20, ly + 30), (lx + 28, ly - 14), (lx - 28, ly - 14)], fill=(214, 214, 200), stroke=True, lw=2)
        cv.poly([(lx - 36, ly - 14), (lx + 36, ly - 14), (lx, ly - 44)], fill=(70, 78, 84), stroke=True, lw=2)
        cv.limb([(vx + 120, vy + 10), (vx + 120, vy - 90)], 3, (200, 196, 190), lw=1)                        # far signal
        cv.rect(vx + 112, vy - 96, 22, 8, fill=(200, 52, 44))

    def _glow(self, cv, t):
        lx, ly = self.anchors['lamp']
        cv.glow(lx, ly + 6, 160, (255, 210, 140), 0.55 * flicker(t, 3, 0.4))
        cv.rect(lx - 18, ly - 10, 36, 36, fill=(255, 214, 150))

    def layers(self):
        out = [self._sky_layer(), Layer('ground', 'bg', self._ground, 1.0)]
        if self.mood.night:
            out.append(Layer('glow', 'glow', self._glow, 1.0, static=False))
        return out


class Halt(SETS['railway_platform']):
    """`railway_platform` renamed for a small halt: options station='কদমতলি', station_en='KADAMTOLI'
    (make_set's own `name` argument shadows the platform's `name` option, so it is passed through here)."""
    name = 'halt'

    def __init__(self, mood_='night', seed=0, **opts):
        opts['name'] = opts.pop('station', 'কদমতলি')
        opts['name_en'] = opts.pop('station_en', 'KADAMTOLI')
        super().__init__(mood_, seed, **opts)


SETS.update({cls.name: cls for cls in (TrainIn, BilSide, TrackFog, Halt)})
