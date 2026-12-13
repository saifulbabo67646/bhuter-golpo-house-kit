"""sound_ep04.py - sounds added for episode 4 «পাঁচ নম্বর টিকিট» (registered into sound.AMBIENCE / SFX on import).

AMBIENCE (dur, seed=0, **kw) -> stereo float32
    train_in     inside a moving local train: the rail joints' double clack (rate = clacks per second; 0 = standing
                 still: only a faint hum and the carriage creaking), wheel roar, a fan rattle; ~-30 dBFS RMS
    van_ride     a van-rickshaw on a village road: chain tick, plank rattle, tyre crunch, a loose bolt; ~-34 dBFS
SFX (seed=0, **kw) -> stereo float32
    train_depart a near train pulling out: a horn, couplings banging tight, the clack speeding up and receding (~9 s)
    punch        a ticket clipper biting card: a small dry metallic click with a paper snap
    paper_flick  a card ticket snatched by the wind (a flutter)
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _Noise, _blocks, _place, _rng, _sos, _t, bp, hp, lp, reverb


def _clack(rng, gain=1.0):
    tt = _t(0.09)
    x = rng.standard_normal(len(tt)) * np.exp(-tt * 70)
    body = np.sin(2 * np.pi * 180 * tt) * np.exp(-tt * 40)
    return (bp(x, 300, 2600) * 0.5 + body * 0.6) * gain


def train_in(dur, seed=0, rate=2.4):
    rng = _rng(seed, 'train_in')
    roar = _Noise(rng, _sos('bp', 60.0, 500.0, 1))
    hiss = _Noise(rng, _sos('bp', 1200.0, 4000.0, 1))
    k = min(1.0, rate / 2.4)

    def render(t):
        x = roar.take(len(t)) * np.float32(0.05 * (0.25 + 0.75 * k))
        x += hiss.take(len(t)) * np.float32(0.006 * k)
        return x
    out = _blocks(dur, render)
    if rate > 0.05:
        t = rng.uniform(0.0, 0.3)
        while t < dur:
            _place(out, t, _clack(rng, 0.10), 1.0, -0.2)
            _place(out, t + 0.16, _clack(rng, 0.085), 1.0, 0.2)
            t += 1.0 / rate * rng.uniform(0.97, 1.03)
    else:
        t = rng.uniform(0.5, 2.0)
        while t < dur - 0.5:                                  # a standing carriage: creaks
            tt = _t(0.4)
            cr = bp(rng.standard_normal(len(tt)), 500, 1400) * np.exp(-((tt - 0.2) / 0.12) ** 2)
            _place(out, t, cr * 0.03, 1.0, rng.uniform(-0.5, 0.5))
            t += rng.uniform(2.5, 5.0)
    return out


def van_ride(dur, seed=0, rate=1.2):
    rng = _rng(seed, 'van')
    crunch = _Noise(rng, _sos('bp', 300.0, 3000.0, 1))
    rumble = _Noise(rng, _sos('bp', 50.0, 160.0, 1))

    def render(t):
        ph = (t * rate) % 1.0
        stroke = 0.6 + 0.4 * np.cos(2 * np.pi * 2 * ph)
        return crunch.take(len(t)) * (0.007 * stroke)[:, None].astype(np.float32) + rumble.take(len(t)) * np.float32(0.014)
    out = _blocks(dur, render)
    t = rng.uniform(0.1, 0.5)
    while t < dur:
        tt = _t(0.05)
        c = rng.standard_normal(len(tt)) * np.exp(-tt * 120)
        _place(out, t, bp(c, 500, 3000) * 0.025 * rng.uniform(0.4, 1.0), 1.0, rng.uniform(-0.3, 0.3))   # plank rattle
        t += rng.uniform(0.18, 0.6)
    return out


def train_depart(seed=0):
    rng = _rng(seed, 'depart')
    dur = 9.5
    out = np.zeros((int(dur * SR), 2), np.float32)
    th = _t(1.6)
    horn = (np.sin(2 * np.pi * 247 * th) + np.sin(2 * np.pi * 294 * th) + 0.4 * np.sin(2 * np.pi * 494 * th))
    horn *= np.minimum(1, th / 0.08) * np.minimum(1, (th[-1] - th) / 0.3)
    _place(out, 0.0, reverb(lp(horn, 1800), 2.2, 0.45, seed=4) * 0.09, 1.0, -0.1)
    for k in range(5):                                         # couplings banging tight, one after another
        tt = _t(0.25)
        bang = bp(rng.standard_normal(len(tt)), 120, 1500) * np.exp(-tt * 28) + np.sin(2 * np.pi * 70 * tt) * np.exp(-tt * 18)
        _place(out, 1.6 + k * 0.22, bang * 0.16 * (1 - 0.1 * k), 1.0, -0.4 + 0.2 * k)
    t, rate = 2.8, 0.8
    while t < dur - 0.2:                                       # clack speeding up and fading away to the left
        g = max(0.0, 1 - (t - 2.8) / (dur - 2.8)) ** 1.3
        _place(out, t, _clack(rng, 0.16 * g), 1.0, -0.6)
        _place(out, t + 0.12 / max(rate, 0.8), _clack(rng, 0.13 * g), 1.0, -0.6)
        rate = min(3.6, rate * 1.12)
        t += 1.0 / rate
    roar = bp(rng.standard_normal(len(out)), 50, 600)
    env = np.clip((_t(dur)[:len(out)] - 1.6) / 1.5, 0, 1) * np.clip(1 - (_t(dur)[:len(out)] - 4.0) / 5.5, 0, 1)
    out += (roar * env * 0.05)[:, None].astype(np.float32)
    return reverb(out, 1.2, 0.2, seed=5)


def punch(seed=0):
    rng = _rng(seed, 'punch')
    tt = _t(0.25)
    click = hp(rng.standard_normal(len(tt)), 2500) * np.exp(-tt * 260) * 0.5
    ring = np.sin(2 * np.pi * 3100 * tt) * np.exp(-tt * 60) * 0.12 + np.sin(2 * np.pi * 4700 * tt) * np.exp(-tt * 90) * 0.06
    snap = bp(rng.standard_normal(len(tt)), 800, 3000) * np.exp(-np.maximum(0, tt - 0.012) * 300) * (tt > 0.012) * 0.35
    x = (click + ring + snap).astype(np.float32)
    return np.stack([x, x], 1) * 0.9


def paper_flick(seed=0):
    rng = _rng(seed, 'paper')
    tt = _t(0.7)
    flut = bp(rng.standard_normal(len(tt)), 1500, 6000) * (0.5 + 0.5 * np.sin(2 * np.pi * 22 * tt)) * np.exp(-tt * 4)
    x = (flut * 0.12).astype(np.float32)
    return np.stack([x * 0.8, x], 1)


S.AMBIENCE.update(train_in=train_in, van_ride=van_ride)
S.SFX.update(train_depart=train_depart, punch=punch, paper_flick=paper_flick)
