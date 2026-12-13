"""props_more.py - props added for episode 2 «ভাগ» (registered on import, like props.py).

    cycle          a 1990s roadster sized for the rig (adult rider: scale 1.0): spring saddle, front rod, carrier,
                   brass bell, dynamo lamp, kick stand; states for riding (roll, sink, ring), a string of fish
                   hanging from the handlebar, a padlocked chain.  Geometry for riders: cycle_geom() / house.ride.
    fish           one fish lying or hanging: kind 'koi' (small, dark olive) | 'boal' (big whiskered catfish)
    fish_string    a jute cord with N loops threaded through the gills of up to N koi (held or hung)
    fish_bones     a clean fish skeleton lying on a floor (top / oblique view)
    fish_basket    a low bamboo basket of silver fish on sacking (the হাট)
    fishing_rod    a long bamboo rod (ছিপ) with a wound line and float: on a wall, held, or leaning
    banana_leaf    a banana leaf on the ground, optionally with a big boal on it
    balance        a hand scale (দাঁড়িপাল্লা) with two pans
    chain_lock     a chain with a closed (or open) padlock lying on the floor / round a post
    shopping_bag   a cloth bazaar bag with a hilsa's tail sticking out
    footprint      (props.py) gains kind='long': a long, thin, wet bare print with long toes
"""
from __future__ import annotations

import math

from .gfx import clamp, hash01, lerp, mix, shade, vnoise
from .props import BRASS, DARK, IRON, STEEL, WOOD, WOOD_D, BAMBOO, CREAM
from .stage import prop, prop_glow

# ------------------------------------------------------------------ the roadster

FRAME = (30, 34, 40)            # black enamel
TYRE = (34, 30, 30)
RIM = (176, 180, 186)
SADDLE = (92, 58, 40)
KOI = (92, 84, 52)
KOI_BELLY = (176, 160, 104)
BOAL = (134, 138, 132)
BOAL_BELLY = (206, 208, 196)
JUTE = (178, 150, 96)

R_WHEEL = 50.0
REAR, FRONT = (-72.0, -50.0), (74.0, -50.0)
BB, CRANK = (-4.0, -46.0), 17.0


def _drop(x, sink):
    """How far a frame point at local x sinks when the tyres flatten (the rear, under the carrier, most)."""
    u = clamp((FRONT[0] - x) / (FRONT[0] - REAR[0] + 40.0))
    return sink * (4.0 + 7.0 * u)


def cycle_geom(sink=0.0, roll=0.0):
    """Named points of the roadster in prop space (facing right, origin between the tyre contacts, y up
    negative, scale 1), after `sink`.  saddle = top of the saddle (where the rider's pelvis sits),
    grip = near handlebar grip, stem = top of the stem (a child's hand), bar_seat = the front rod (top tube)
    where a child sits side-saddle, carrier = top of the carrier, bell, hang = where a fish string hangs,
    pedal_a / pedal_b = the two pedals (a = near side), bb, crank."""
    P = lambda x, y: (x, y + _drop(x, sink))
    a = roll / R_WHEEL * 0.5                                   # crank turns at half the wheel's angle (gear ratio fudge)
    bb = P(*BB)
    return {
        'saddle': P(-32.0, -122.0), 'grip': P(26.0, -142.0), 'stem': P(50.0, -140.0), 'bar_seat': P(22.0, -116.0),
        'carrier': P(-78.0, -114.0), 'bell': P(42.0, -146.0), 'hang': P(38.0, -136.0), 'lamp': P(70.0, -108.0),
        'bb': bb, 'crank': CRANK,
        'pedal_a': (bb[0] + math.sin(a) * CRANK, bb[1] + math.cos(a) * CRANK),
        'pedal_b': (bb[0] - math.sin(a) * CRANK, bb[1] - math.cos(a) * CRANK),
        'rear': P(*REAR), 'front': P(*FRONT),
    }


def _wheel(cv, hub, sink, spin, flat):
    x, y = hub
    r = R_WHEEL
    # a flattened tyre: the contact patch widens, the lower arc squashes
    sq = clamp(flat / 10.0)
    cv.ellipse(x, y + 1.5 * sq, r - 2.5 + 2.0 * sq, r - 2.5 - 1.5 * sq, stroke=TYRE, lw=6.5)
    if sq > 0.05:
        cv.ellipse(x, y + r - 3.5, 10 + 14 * sq, 3.2 * sq, fill=TYRE)
    cv.ellipse(x, y, r - 7.5, stroke=RIM, lw=1.8)
    for i in range(12):
        an = spin + i * math.pi / 6
        cv.line([(x + math.cos(an) * 3, y + math.sin(an) * 3), (x + math.cos(an) * (r - 8), y + math.sin(an) * (r - 8))],
                (160, 164, 170), 0.9)
    cv.ellipse(x, y, 4.5, fill=STEEL, stroke=True, lw=1.0)


@prop('cycle', w=240, h=150)
def cycle(cv, t=0.0, roll=0.0, sink=0.0, ring=0.0, stand=0.0, fish=-1, loops=6, wriggle=1.0, wet=0.0, lock=0.0,
          drip=0.0, lamp=0.0, col=FRAME, **kw):
    """1990s black roadster (Dada's), side view facing right; origin = between the tyre contacts.
    Sized for the rig: an adult rider at scale 1 sits on `saddle` with the feet on the pedals (house.ride).
    State: roll (distance travelled, turns wheels and cranks), sink 0..1 (tyres flatten, the rear dips: the
    weight of an unseen rider), ring 0..1 (the brass bell trembles), stand 0..1 (kick stand down),
    fish (-1 = no string; n = a string of `loops` loops with the first n holding a koi, hanging from the
    handlebar), wriggle (how much the koi move), wet 0..1 (water glinting on the empty loop / carrier),
    lock 0..1 (a chain and padlock round the down tube), drip 0..1 (drops falling from the carrier), lamp."""
    g = cycle_geom(sink, roll)
    P = lambda x, y: (x, y + _drop(x, sink))
    spin = roll / R_WHEEL
    flat = _drop(REAR[0], sink)
    # kick stand (behind the rear wheel)
    if stand > 0.01:
        rx, ry = g['rear']
        cv.line([(rx + 4, ry + 4), (rx + 4 - 30 * stand, ry + 4 + 44 * stand)], IRON, 3.0)
    for hub, fl in ((g['rear'], flat), (g['front'], _drop(FRONT[0], sink))):
        _wheel(cv, hub, sink, spin, fl)
    # mudguards
    for hub, a0, a1 in ((g['rear'], 180, 345), (g['front'], 205, 330)):
        cv.arc(hub[0], hub[1], R_WHEEL + 5, R_WHEEL + 5, a0, a1, col, 3.6)
    # carrier
    c0, c1 = P(-30, -114), P(-112, -114)
    cv.line([c0, c1], IRON, 3.4)
    cv.line([P(-34, -110), P(-108, -110)], IRON, 1.6)
    cv.line([P(-104, -112), g['rear']], IRON, 2.2)
    cv.line([P(-58, -112), g['rear']], IRON, 2.0)
    # frame: roadster diamond with a horizontal top tube (the "rod" a child sits on)
    seat, head_t, head_b, bb = P(-26, -112), P(54, -118), P(60, -96), g['bb']
    for a_, b_ in ((g['rear'], bb), (g['rear'], seat), (bb, seat), (seat, head_t), (bb, head_b), (head_t, head_b)):
        cv.line([a_, b_], col, 5.6)
    cv.line([head_b, P(66, -74), g['front']], col, 4.8, smooth=True)          # fork
    # chain guard + chain ring
    cv.capsule(bb, P(-70, -50), 13, 6, fill=shade(col, 1.6), stroke=True, lw=1.4)
    cv.ellipse(bb[0], bb[1], 11, fill=shade(col, 1.3), stroke=True, lw=1.2)
    # cranks and pedals (b = far side, drawn behind the near crank)
    for k, w_ in (('pedal_b', 0.75), ('pedal_a', 1.0)):
        px, py = g[k]
        cv.line([bb, (px, py)], shade(STEEL, w_), 3.2)
        cv.rect(px - 8, py - 2.5, 16, 5, fill=shade(DARK, 1.0 + 0.6 * (1 - w_)), r=1.2)
    # saddle on two coil springs
    sx, sy = g['saddle']
    cv.line([seat, (sx + 4, sy + 6)], STEEL, 3.2)
    for dx in (-10, 8):
        for k in range(4):
            cv.ellipse(sx + dx, sy + 6 + k * 2.6, 3.2, 1.3, stroke=STEEL, lw=1.0)
    cv.blob([(sx - 22, sy - 1), (sx - 12, sy - 6), (sx + 10, sy - 4), (sx + 18, sy), (sx + 4, sy + 4), (sx - 18, sy + 5)],
            fill=SADDLE, stroke=True, lw=1.6)
    # stem and swept-back roadster bars
    st = g['stem']
    cv.line([head_t, st], STEEL, 3.4)
    gx, gy = g['grip']
    cv.line([st, (st[0] - 4, st[1] - 3), (gx + 10, gy - 2), (gx, gy)], STEEL, 3.0, smooth=True)
    cv.capsule((gx + 7, gy - 1), (gx - 5, gy + 1), 3.6, fill=(60, 44, 36), stroke=True, lw=1.0)
    # brass bell (trembles when it rings)
    bx, by = g['bell']
    j = ring * 1.4 * math.sin(t * 95.0)
    cv.ellipse(bx + j, by, 5.2, 4.4, fill=BRASS, stroke=True, lw=1.1)
    cv.ellipse(bx + j - 1.4, by - 1.4, 1.6, 1.2, fill=shade(BRASS, 1.35))
    if ring > 0.05:
        for k in (1, 2):
            cv.arc(bx, by, 8 + 4 * k, 7 + 4 * k, 200, 340, (230, 210, 150, 0.5 * ring), 1.0)
    # dynamo lamp on the fork
    lx, ly = g['lamp']
    cv.ellipse(lx, ly, 5.5, 6.5, fill=STEEL, stroke=True, lw=1.2)
    cv.ellipse(lx + 2.5, ly, 2.6, 4.5, fill=(240, 226, 170) if lamp > 0.5 else (150, 146, 130))
    # padlocked chain round the down tube
    if lock > 0.01:
        mx, my = lerp(bb[0], head_b[0], 0.45), lerp(bb[1], head_b[1], 0.45)
        for k in range(7):
            an = k * 0.9
            cv.ellipse(mx + math.cos(an) * 9, my + math.sin(an) * 7, 3.0, 2.0, stroke=(*IRON, lock), lw=1.4, rot=math.degrees(an))
        cv.rect(mx - 5, my + 8, 10, 9, fill=(*BRASS, lock), stroke=True, lw=1.0, r=1.5)
        cv.arc(mx, my + 8, 3.5, 4.5, 180, 360, (*STEEL, lock), 1.6)
    # wet carrier
    if wet > 0.01:
        cv.line([c0, c1], (200, 220, 236, 0.55 * wet), 1.2)
    if drip > 0.01:
        for k in range(3):
            ph = (t * 0.9 + k * 0.37) % 1.0
            x = lerp(c0[0], c1[0], 0.25 + 0.3 * k)
            cv.ellipse(x, c0[1] + 6 + ph * 70, 1.4, 2.2, fill=(190, 214, 232, 0.8 * drip * (1 - ph)))
    # the fish, hanging from the bars
    if fish >= 0:
        hx, hy = g['hang']
        with cv.at(hx, hy, 6.0 * math.sin(t * 2.1) * wriggle):
            fish_bunch(cv, t, n=int(fish), loops=int(loops), wriggle=wriggle, wet=wet, scale=0.9)


@prop_glow('cycle')
def cycle_glow(cv, t=0.0, lamp=0.0, sink=0.0, **kw):
    if lamp > 0.01:
        lx, ly = cycle_geom(sink)['lamp']
        cv.glow(lx + 4, ly, 22, (255, 230, 170), 0.6 * lamp)

# ------------------------------------------------------------------ fish


def koi(cv, x, y, ang=0.0, s=1.0, t=0.0, wriggle=0.0, seed=0, alive=1.0):
    """A small কই (climbing perch): stout dark olive body, spiny back, a dark spot by the tail.
    (x, y) = the gill (where a string goes through), the body hangs along `ang` (0 = down)."""
    w = wriggle * alive * math.sin(t * 9.0 + seed * 1.7) * 14.0
    with cv.at(x, y, ang + w, s):
        body = [(0, -2), (6.0, 2), (7.6, 9), (6.6, 17), (3.6, 24), (0, 27), (-3.6, 24), (-6.6, 17), (-7.6, 9), (-6.0, 2)]
        cv.blob(body, fill=KOI, stroke=True, lw=1.1)
        cv.blob([(0, 4), (3.4, 9), (3.0, 18), (0, 23), (-1.6, 14)], fill=(*KOI_BELLY, 0.5))
        for k in range(5):                                      # dorsal spines
            yy = 6 + k * 3.6
            cv.line([(-7.2, yy), (-9.6, yy + 1.4)], shade(KOI, 0.6), 1.0)
        cv.ellipse(0, 22, 1.8, fill=DARK)
        cv.blob([(0, 26), (5.2, 33), (2, 31.5), (0, 34), (-2, 31.5), (-5.2, 33)], fill=shade(KOI, 0.85), stroke=True, lw=1.0)
        cv.ellipse(2.6, 1.6, 1.4, fill=(230, 220, 170))
        cv.ellipse(2.6, 1.6, 0.7, fill=DARK)


def fish_bunch(cv, t=0.0, n=6, loops=6, wriggle=1.0, wet=0.0, scale=1.0):
    """A jute cord hanging from (0, 0) with `loops` small loops; the first n loops carry a koi by its gills."""
    with cv.at(0, 0, 0, scale):
        cv.line([(0, 0), (0, 14)], JUTE, 1.8)
        for i in range(loops):
            an = (i - (loops - 1) / 2) * 0.42
            lx, ly = math.sin(an) * 13, 14 + math.cos(an) * 10
            cv.line([(0, 14), (lx, ly)], JUTE, 1.3)
            cv.ellipse(lx, ly + 2.5, 2.6, 3.0, stroke=JUTE, lw=1.3)
            if i < n:
                koi(cv, lx, ly + 3, ang=-math.degrees(an) * 0.6, s=0.95, t=t, wriggle=wriggle, seed=i)
            elif wet > 0.01:
                cv.ellipse(lx + 1, ly + 3, 1.4, fill=(214, 232, 246, 0.85 * wet))
                cv.ellipse(lx, ly + 8 + 6 * ((t * 0.7 + i * 0.3) % 1.0), 0.9, 1.4, fill=(200, 222, 240, 0.7 * wet))


@prop('fish_string', w=60, h=70, grip=(0, -66), carry='hang', arm='chest', hand='pinch')
def fish_string(cv, t=0.0, n=6, loops=6, wriggle=1.0, wet=0.0, **kw):
    """A string of koi as carried (origin = bottom of the bunch, grip = the top of the cord).
    State: n fish on `loops` loops, wriggle, wet (the empty loops drip)."""
    with cv.at(0, -66):
        fish_bunch(cv, t, n, loops, wriggle, wet, 1.0)


@prop('fish', w=60, h=20)
def fish(cv, t=0.0, kind='koi', s=1.0, wriggle=0.0, gill=0.0, **kw):
    """One fish lying on its side (origin = belly centre on the ground, head to the right).
    kind 'koi' (≈30 long) | 'boal' (≈170 long: a big silver-grey catfish with long whiskers);
    wriggle = flapping on the ground, gill 0..1 = the gill cover breathing (alive)."""
    w = wriggle * math.sin(t * 11.0) * 6.0
    if kind == 'boal':
        L = 170.0 * s
        with cv.at(0, -12 * s, w * 0.3, 1.0, 1.0):
            body = [(L * 0.50, -4), (L * 0.38, -15 * s), (L * 0.1, -19 * s), (-L * 0.25, -14 * s), (-L * 0.45, -6 * s),
                    (-L * 0.50, 0), (-L * 0.45, 6 * s), (-L * 0.25, 12 * s), (L * 0.1, 15 * s), (L * 0.38, 12 * s)]
            cv.blob(body, fill=BOAL, stroke=True, lw=1.8)
            cv.blob([(L * 0.4, 4 * s), (L * 0.1, 12 * s), (-L * 0.3, 9 * s), (-L * 0.05, 5 * s)], fill=(*BOAL_BELLY, 0.7))
            cv.line([(-L * 0.42, 0), (L * 0.33, -2 * s)], (*shade(BOAL, 0.75), 0.6), 1.2)            # lateral line
            cv.blob([(-L * 0.48, 0), (-L * 0.62, -12 * s), (-L * 0.58, 0), (-L * 0.62, 12 * s)], fill=shade(BOAL, 0.8),
                    stroke=True, lw=1.4)                                                               # tail
            cv.blob([(-L * 0.42, 6 * s), (L * 0.05, 14 * s), (L * 0.05, 18 * s), (-L * 0.4, 12 * s)], fill=shade(BOAL, 0.82))
            cv.ellipse(L * 0.40, -6 * s, 2.4 * s, fill=DARK)
            cv.arc(L * 0.32, -1 * s, 6 * s, 10 * s, 290, 70, shade(BOAL, 0.6 - 0.1 * gill * math.sin(t * 3)), 1.4)
            for k, (dy, ln) in enumerate(((-6, 48), (-2, 40), (2, 26))):                               # whiskers
                ww = 3 * math.sin(t * 1.3 + k)
                cv.line([(L * 0.5, dy * s), (L * 0.5 + ln * 0.5 * s, (dy + 6 + ww) * s), (L * 0.5 + ln * s, (dy + 16 + ww) * s)],
                        shade(BOAL, 0.55), 1.3, smooth=True)
    else:
        with cv.at(0, -6 * s, 90 + w, s):
            koi(cv, 0, -14, 0, 1.0)


@prop('fish_bones', w=40, h=12)
def fish_bones(cv, t=0.0, s=1.0, squash=0.55, a=1.0, ang=0.0, **kw):
    """A clean fish skeleton lying on the floor: skull, spine, ribs, tail fan.  squash (1 = straight down,
    0.55 = the usual oblique floor view), ang = heading in degrees (0 = head up the screen)."""
    col = (232, 226, 210)
    with cv.at(0, -2, 0, 1.0, squash):
        with cv.at(0, 0, ang, s):
            cv.line([(0, -14), (0, 16)], (*col, a), 1.6)
            for k in range(8):
                y = -9 + k * 3.2
                h = 5.2 - abs(k - 3) * 0.6
                cv.line([(-h, y + 2), (0, y), (h, y + 2)], (*col, a), 0.9)
            cv.blob([(0, -22), (4.6, -17), (3.6, -12), (0, -11), (-3.6, -12), (-4.6, -17)], fill=(*col, a * 0.9), stroke=(*shade(col, 0.6), a), lw=0.8)
            cv.ellipse(1.6, -17, 1.2, fill=(40, 30, 30, a))
            cv.line([(0, 16), (-4.5, 22)], (*col, a), 1.0)
            cv.line([(0, 16), (4.5, 22)], (*col, a), 1.0)
            cv.line([(0, 16), (0, 22)], (*col, a), 1.0)


@prop('fish_basket', w=120, h=40)
def fish_basket(cv, t=0.0, kind='mixed', n=14, seed=0, **kw):
    """A low round bamboo basket (ডালা) on jute sacking, heaped with fish catching the lamp light.
    kind 'mixed' | 'koi' | 'silver'; n fish visible on top."""
    cv.ellipse(0, -2, 66, 12, fill=(150, 118, 76), stroke=True, lw=1.4)                     # sacking
    cv.ellipse(0, -10, 52, 12, fill=BAMBOO, stroke=True, lw=1.6)
    cv.rect(-52, -24, 104, 14, fill=shade(BAMBOO, 0.9))
    for k in range(9):
        cv.line([(-52 + k * 13, -24), (-50 + k * 13, -10)], shade(BAMBOO, 0.7), 0.9)
    cv.ellipse(0, -24, 52, 10, fill=shade(BAMBOO, 1.08), stroke=True, lw=1.6)
    for i in range(n):
        u, v = hash01(seed, i * 3) - 0.5, hash01(seed, i * 3 + 1) - 0.5
        x, y = u * 80, -26 + v * 10 - (0.5 - abs(u)) * 8
        a = hash01(seed, i * 3 + 2) * 360
        silver = kind == 'silver' or (kind == 'mixed' and i % 3)
        col = (196, 202, 204) if silver else KOI
        with cv.at(x, y, a):
            cv.ellipse(0, 0, 11, 3.6, fill=col, stroke=True, lw=0.8)
            cv.blob([(-10, 0), (-15, -3.5), (-15, 3.5)], fill=shade(col, 0.8))
            if silver:
                cv.line([(-6, -1), (7, -1.4)], (255, 255, 255, 0.55), 1.0)


@prop('fishing_rod', w=20, h=330, grip=(0, -40), carry='rigid', arm='chest', hand='grip')
def fishing_rod(cv, t=0.0, length=330.0, bend=0.0, line=1.0, ang=0.0, slide=0.0, **kw):
    """ছিপ: a long tapering bamboo rod with node rings, the line wound round it near the butt and a red-white
    float tied on.  Origin = the butt end, the rod points up (-y); grip = 40 up from the butt.
    State: length, bend (the tip droops), line 0..1 (the wound line and float visible), slide = how far the rod
    has slid out of the hand along its own axis (a held rod drawn up and away by something unseen)."""
    if slide > 0.01:
        with cv.at(0, -slide, 0, 1.0):
            fishing_rod(cv, t, length, bend, line, ang)
        return
    pts = []
    for k in range(9):
        u = k / 8
        pts.append((bend * 40 * u * u, -length * u))
    for k in range(8):
        w = lerp(7.0, 2.0, k / 8)
        cv.line([pts[k], pts[k + 1]], shade(BAMBOO, 0.92), w)
        cv.line([(pts[k + 1][0] - w * 0.6, pts[k + 1][1]), (pts[k + 1][0] + w * 0.6, pts[k + 1][1])], shade(BAMBOO, 0.62), 1.2)
    if line > 0.01:
        for k in range(7):
            y = -60 - k * 3
            cv.ellipse(0, y, 5.2, 1.2, stroke=(220, 216, 200, line), lw=0.9)
        cv.ellipse(5, -86, 3, 5, fill=(196, 50, 40, line), stroke=True, lw=0.8)
        cv.ellipse(5, -82, 3, 2, fill=(236, 230, 214, line))
        cv.line([pts[-1], (pts[-1][0] + 2, pts[-1][1] + 30)], (220, 216, 200, 0.6 * line), 0.7)


@prop('banana_leaf', w=200, h=30)
def banana_leaf(cv, t=0.0, boal=0.0, s=1.0, gill=1.0, **kw):
    """A cut banana leaf lying on the doorstep (oblique view, origin = its centre); boal 0..1 = the big
    fresh catfish lying on it, its gill cover still moving (gill)."""
    with cv.at(0, 0, 0, s):
        leaf = [(-108, 0), (-80, -16), (0, -22), (90, -16), (112, -2), (86, 12), (0, 18), (-84, 12)]
        cv.blob(leaf, fill=(96, 150, 70), stroke=shade((96, 150, 70), 0.6), lw=1.6)
        cv.line([(-104, 0), (108, -2)], (150, 190, 110), 2.0)
        for k in range(13):
            x = -90 + k * 15
            cv.line([(x, -1), (x + 8, -16 + abs(k - 6) * 0.6)], (*shade((96, 150, 70), 1.25), 0.6), 0.9)
            cv.line([(x, 1), (x + 8, 14 - abs(k - 6) * 0.5)], (*shade((96, 150, 70), 0.8), 0.6), 0.9)
        if boal > 0.01:
            with cv.at(0, 4, 0, boal):
                fish(cv, t=t, kind='boal', s=1.0, gill=gill)


@prop('balance', w=90, h=70)
def balance(cv, t=0.0, tip=0.0, **kw):
    """দাঁড়িপাল্লা: a beam scale hanging from a cord, two brass pans; tip = beam tilt (-1..1)."""
    a = tip * 10.0
    cv.line([(0, -70), (0, -58)], JUTE, 1.4)
    with cv.at(0, -58, a):
        cv.line([(-40, 0), (40, 0)], IRON, 3.0)
        for sx in (-40, 40):
            with cv.at(sx, 0, -a):
                cv.line([(0, 0), (-12, 30)], JUTE, 0.9)
                cv.line([(0, 0), (12, 30)], JUTE, 0.9)
                cv.pie(0, 30, 15, 6, 0, 180, fill=BRASS, stroke=True, lw=1.0)


@prop('chain_lock', w=60, h=16)
def chain_lock(cv, t=0.0, open=0.0, **kw):
    """An iron chain lying in a loose heap with a brass padlock (open 0..1 = the shackle swung open)."""
    for k in range(14):
        an = k * 0.55
        x, y = -26 + k * 3.6, -4 + math.sin(an) * 3
        cv.ellipse(x, y, 3.4, 2.0, stroke=IRON, lw=1.5, rot=(k % 2) * 70)
    cv.rect(20, -16, 14, 12, fill=BRASS, stroke=True, lw=1.1, r=2)
    with cv.at(27, -16, -70 * open):
        cv.arc(0, 0, 5, 6, 180, 360, STEEL, 2.0)


@prop('shopping_bag', w=60, h=70, grip=(0, -68), carry='hang', arm='hang', hand='grip')
def shopping_bag(cv, t=0.0, fish=1.0, **kw):
    """A cloth bazaar bag (green, with two handles) heavy with vegetables; fish = a hilsa's silver tail
    sticking out of the top."""
    cv.arc(-10, -48, 8, 22, 180, 360, (70, 110, 80), 3.0)
    cv.arc(10, -48, 8, 22, 180, 360, (70, 110, 80), 3.0)
    cv.blob([(-26, -48), (26, -48), (30, -6), (22, 0), (-22, 0), (-30, -6)], fill=(90, 138, 96), stroke=True, lw=1.6)
    cv.line([(-26, -40), (26, -40)], (230, 214, 170), 2.0)
    cv.ellipse(-12, -50, 9, 6, fill=(120, 170, 70), stroke=True, lw=1.0)          # greens
    cv.ellipse(6, -52, 7, 7, fill=(200, 80, 60), stroke=True, lw=1.0)             # a tomato
    if fish > 0.01:
        with cv.at(16, -50, 28):
            cv.ellipse(0, -10, 6, 14, fill=(206, 214, 222), stroke=True, lw=1.0)
            cv.blob([(0, -22), (-8, -34), (0, -29), (8, -34)], fill=(186, 196, 206), stroke=True, lw=1.0)
            cv.line([(0, -2), (0, -20)], (255, 255, 255, 0.6), 1.0)
