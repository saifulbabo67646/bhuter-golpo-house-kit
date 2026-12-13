"""staging.py - moving several characters at once without bunching.

    arr = walk_together([(thakuma, (548, 554)), (ma, (410, 540)), (didi, (900, 542)), (tukai, (768, 562))],
                        at=0.3, then_face=0)
    arr[ma]        # when Ma arrives        arr.last   # when everybody has arrived
    arr.depart[ma] # when she set off

    walk_behind(bhai, didi, at=2.0)        # bhai walks behind didi along her path and stops one gap behind her

Everybody still walks with Actor.walk_to() (planned footfalls, planted feet).  This module only decides the
order, the departure times, the speeds and a few waypoints so that nobody walks through - or right on top of -
anybody else.  Distances are measured on the ground: screen y counts 1 / poses.GROUND_Y times as much as x.
"""
from __future__ import annotations

import math

from .poses import GROUND_Y

__all__ = ['walk_together', 'walk_behind', 'Arrivals', 'default_gap']

_DT = 0.1            # time step of the dry run (s)


class Arrivals(dict):
    """{actor: arrival time} plus .depart ({actor: departure time}), .plans ({actor: WalkPlan}), .last (the
    latest arrival) and .tight ([(actor, other, distance)] for pairs that could not be kept a full gap apart)."""

    def __init__(self):
        super().__init__()
        self.depart, self.plans, self.tight = {}, {}, []

    @property
    def last(self):
        return max(self.values(), default=0.0)


def _g(p):
    return (float(p[0]), float(p[1]) / GROUND_Y)


def _w(g):
    return (g[0], g[1] * GROUND_Y)


def _gd(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def default_gap(a, b=None, t=0.0):
    """Comfortable centre-to-centre distance on the ground between two walkers (about a body width and a bit)."""
    hs = [x.spec.dims.H * x.ch['scale'].value(t) for x in (a, b) if x is not None]
    return 0.42 * sum(hs) / len(hs)


def _closest(poly, p):
    """Closest point of a polyline (ground coords) to p -> (distance, segment index, u on the segment, point)."""
    best = (1e18, 0, 0.0, poly[0])
    for i in range(len(poly) - 1):
        a, b = poly[i], poly[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L2 = dx * dx + dy * dy
        u = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
        q = (a[0] + dx * u, a[1] + dy * u)
        d = _gd(p, q)
        if d < best[0]:
            best = (d, i, u, q)
    return best


def _detour(poly, obstacles, pass_side, clear=1.3):
    """Insert waypoints so that the polyline (ground coords) keeps clear of stationary obstacles
    [((x, y), gap), ...].  `clear` x gap is how far out the waypoint goes (corners get rounded afterwards)."""
    poly = list(poly)
    for o, gap in obstacles:
        if _gd(o, poly[0]) < 0.9 * gap or _gd(o, poly[-1]) < 0.9 * gap:
            continue                                               # standing next to the start / the goal: cannot go round
        d, i, u, q = _closest(poly, o)
        if d >= gap * 1.05:
            continue
        a, b = poly[i], poly[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / L, dx / L
        side = (q[0] - o[0]) * nx + (q[1] - o[1]) * ny            # which side of the obstacle the path already is
        if abs(side) < 0.12 * gap:                                 # dead centre: choose
            want = 1.0 if pass_side == 'front' else -1.0           # front = nearer the camera (+y)
            side = want if ny >= 0 else -want
            if abs(ny) < 0.2:
                side = 1.0
        sg = 1.0 if side >= 0 else -1.0
        poly.insert(i + 1, (o[0] + sg * nx * gap * clear, o[1] + sg * ny * gap * clear))
    return poly


def _conflict(actor, plan, done, gap, t_end):
    """First moment at which `plan` comes closer than the gap to a walker already scheduled.
    -> (time, other entry, worst distance / gap) or None."""
    t0 = plan.t0
    n = int(math.ceil((t_end - t0) / _DT)) + 1
    first, worst = None, 1e9
    for e in done:
        g_eff = e['gap_to'](actor)
        if g_eff <= 0:
            continue
        for i in range(n + 1):
            t = t0 + i * _DT
            if t < e['plan'].t0:
                continue
            d = _gd(_g(plan.root(t)), _g(e['plan'].root(t)))
            if d < g_eff * 0.985:
                worst = min(worst, d / g_eff)
                if first is None or t < first[0]:
                    first = (t, e)
                break
    return None if first is None else (first[0], first[1], worst)


def walk_together(walkers, at=0.0, lane=0.0, gap=None, stagger=0.0, order=None, avoid=(), pass_side='back',
                  max_wait=8.0, **walk_kw):
    """Send several actors on their way so that they do not bunch up.

    walkers    [(actor, (x, y)), ...] or [(actor, (x, y), {walk_to keyword overrides}), ...]
    at         earliest departure
    lane       0: single file - everybody takes the direct way and leaves as soon as the one before is a gap
               ahead.  > 0: side-by-side lanes this far apart (ground units) for the travelling part of the way;
               the walkers merge into their lane after the start and leave it before their goal.
    gap        minimum centre-to-centre ground distance between any two of them while both are under way
               (default: default_gap(), about 0.42 body heights).  Pairs whose starts or goals are closer than
               that (a formation, neighbouring seats) are only held to 90 % of that distance.
    stagger    extra seconds between successive departures
    order      departure order (list of actors); default: whoever has to go furthest leaves first, so nobody
               has to pass somebody who has already arrived
    avoid      people (Actors) or points standing in the way: paths are bent round them, and round the goals
               of those who left earlier.  pass_side 'back' | 'front' = behind them / on the camera side when
               the path runs straight at them.
    walk_kw    passed to every walk_to (speed=, run=, then_face=, carry= ...)

    A walker that would catch up with a slower one is slowed to that one's speed; otherwise departures are
    delayed in steps of 0.1 s (at most max_wait).  Returns Arrivals: {actor: arrival time}, .last, .depart."""
    ent = []
    for w in walkers:
        a, tgt = w[0], (float(w[1][0]), float(w[1][1]))
        kw = dict(walk_kw)
        if len(w) > 2 and w[2]:
            kw.update(w[2])
        ent.append(dict(actor=a, target=tgt, kw=kw, start=a.pos.value(at)))
    res = Arrivals()
    if not ent:
        return res
    # common direction of travel (ground coords)
    ux = sum(_g(e['target'])[0] - _g(e['start'])[0] for e in ent)
    uy = sum(_g(e['target'])[1] - _g(e['start'])[1] for e in ent)
    ul = math.hypot(ux, uy)
    ux, uy = (ux / ul, uy / ul) if ul > 1e-6 else (1.0, 0.0)
    nx, ny = -uy, ux
    c0 = (sum(_g(e['start'])[0] for e in ent) / len(ent), sum(_g(e['start'])[1] for e in ent) / len(ent))

    def along(p):
        return (p[0] - c0[0]) * ux + (p[1] - c0[1]) * uy

    def lateral(p):
        return (p[0] - c0[0]) * nx + (p[1] - c0[1]) * ny

    if order is not None:
        rank = {id(a): i for i, a in enumerate(order)}
        ent.sort(key=lambda e: rank.get(id(e['actor']), len(rank)))
    else:
        ent.sort(key=lambda e: -along(_g(e['target'])))
    # lanes
    if lane and lane > 0 and len(ent) > 1:
        by_lat = sorted(ent, key=lambda e: (lateral(_g(e['target'])), lateral(_g(e['start']))))
        mid = sum(lateral(_g(e['target'])) + lateral(_g(e['start'])) for e in ent) / (2 * len(ent))
        for i, e in enumerate(by_lat):
            lam = mid + (i - (len(by_lat) - 1) / 2) * lane
            gs, gt = _g(e['start']), _g(e['target'])
            a_s = along(gs) + max(0.8 * lane, 1.5 * abs(lam - lateral(gs)))
            a_t = along(gt) - max(0.8 * lane, 1.5 * abs(lam - lateral(gt)))
            e['lane'] = []
            if a_t - a_s > 0.5 * lane:
                e['lane'] = [(c0[0] + a_s * ux + lam * nx, c0[1] + a_s * uy + lam * ny),
                             (c0[0] + a_t * ux + lam * nx, c0[1] + a_t * uy + lam * ny)]
    still = [(o, _g(o.pos.value(at))) if hasattr(o, 'pos') else (None, _g(o)) for o in avoid]
    done = []
    t_prev = at - stagger
    for e in ent:
        a, kw = e['actor'], e['kw']
        own_via = 'via' in kw

        def route(clear, a=a, e=e, kw=kw):
            """Lane waypoints, bent round people who stand (or will sit) in the way."""
            gp = [_g(e['start'])] + e.get('lane', []) + [_g(e['target'])]
            obs = [(p, gap if gap is not None else default_gap(a, o, at)) for o, p in still]
            obs += [(_g(d['target']), gap if gap is not None else default_gap(a, d['actor'], at)) for d in done]
            gp = _detour(gp, obs, pass_side, clear)
            kw.pop('via', None)
            if len(gp) > 2:
                kw['via'] = [_w(p) for p in gp[1:-1]]
        clear = 1.3
        if not own_via:
            route(clear)

        def gap_to(other, me=e):
            """Gap this (already scheduled) walker demands from `other`."""
            g0 = gap if gap is not None else default_gap(me['actor'], other, at)
            oe = next(x for x in ent if x['actor'] is other)
            ds, dt_ = _gd(_g(me['start']), _g(oe['start'])), _gd(_g(me['target']), _g(oe['target']))
            g1 = g0
            if ds >= 0.5 * g0:
                g1 = min(g1, 0.9 * ds)                              # they already stand this close: a formation
            if dt_ > 1.0:
                g1 = min(g1, 0.9 * dt_)                             # neighbouring seats
            return g1
        e['gap_to'] = gap_to
        depart = max(at, t_prev + stagger)
        base = depart
        slowed = False
        widened = 0
        best = None
        while True:
            plan = a.walk_plan(*e['target'], at=depart, **kw)
            if plan is None:
                break
            t_end = max([plan.t1] + [d['plan'].t1 for d in done])
            hit = _conflict(a, plan, done, gap, t_end)
            if hit is None:
                best = (plan, None)
                break
            if best is None or hit[2] > best[1][2]:
                best = (plan, hit)
            tc, other, _ = hit
            if tc >= other['plan'].t1 - 0.05:                      # the other one has arrived and stands in the way:
                if own_via or widened >= 3:                        # waiting cannot help, go round in a wider arc
                    break
                widened += 1
                clear *= 1.25
                route(clear)
                continue
            sm = 0.5 * (plan.s0 + plan.s1)
            if not slowed and tc - depart > 0.35 and plan.speed > other['plan'].speed * 1.02 and 'dur' not in kw:
                kw['speed'] = other['plan'].speed / sm                # catching up: fall in behind at the same speed
                slowed = True
                depart, best = base, None
                continue
            depart += _DT
            if depart - base > max_wait:
                break
        if plan is None:
            res[a] = at
            res.depart[a] = at
            continue
        plan, hit = best
        if hit is not None:
            res.tight.append((a, hit[1]['actor'], hit[2]))
        e['plan'] = plan
        res[a] = a.walk_commit(plan)
        res.depart[a] = plan.t0
        res.plans[a] = plan
        t_prev = plan.t0
        done.append(e)
    return res


def walk_behind(follower, leader, gap=None, at=None, **walk_kw):
    """`follower` walks behind `leader` along the leader's (already keyed) walk and stops one gap behind where
    the leader stops.  It sets off as soon as the leader is a gap ahead and keeps the leader's speed.
    Returns the follower's arrival time (or `at` if the leader is not going anywhere)."""
    t_ref = at if at is not None else (leader.walks[0].t0 if leader.walks else 0.0)
    lw = next((w for w in leader.walks if w.t1 > t_ref), None)
    if lw is None:
        return t_ref
    g0 = gap if gap is not None else default_gap(follower, leader, t_ref)
    start = follower.pos.value(t_ref)
    d_end = max(0.0, lw.D - g0)
    # join the leader's path a little ahead of the point that is nearest to the follower
    poly = [_g(p) for p in lw.pts]
    _, i, u, _q = _closest(poly, _g(start))
    s_join = lw.S[i] + (lw.S[i + 1] - lw.S[i]) * u + 0.5 * g0
    if s_join >= d_end:
        s_join = d_end
    via = [lw.at_dist(s_join)] if s_join < d_end - 1.0 else []
    via += [p for p, s in zip(lw.pts, lw.S) if s_join + 1.0 < s < d_end - 1.0]
    target = lw.at_dist(d_end)
    kw = dict(walk_kw)
    kw.setdefault('run', lw.run)
    kw.setdefault('sneak', lw.sneak)
    speed = kw.pop('speed', None)
    g_end = 0.97 * min(g0, max(_gd(_g(target), _g(lw.pts[-1])), 1.0))
    depart = max(t_ref, lw.t0)
    plan = None
    for _ in range(200):
        sm = follower.ch['scale'].value(depart)
        plan = follower.walk_plan(*target, at=depart, via=via, speed=speed or lw.speed / max(sm, 1e-6), **kw)
        if plan is None:
            return depart
        n = int(math.ceil((max(plan.t1, lw.t1) - depart) / _DT)) + 1
        if all(_gd(_g(plan.root(depart + j * _DT)), _g(lw.root(depart + j * _DT))) >= g_end for j in range(n + 1)):
            break
        depart += _DT
    return follower.walk_commit(plan)
