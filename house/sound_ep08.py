"""sound_ep08.py - sounds added for episode 8 «আট নম্বর খাতা» (registered into sound.AMBIENCE / SFX on import).

SFX (seed=0, **kw) -> stereo float32
    khorom      wooden sandals (খড়ম) walking: n steps of a hard, hollow wooden clack (peg sole on cement), each a
                dry knock + a tiny heel-toe double; soft=1 for bare earth (duller, no ring).  Peak -12 dBFS.
    bel_fall    a ripe bel fruit dropping through leaves and landing on earth: a short leaf rustle then a dull,
                heavy thud (soft=1: caught in two hands, a muffled pat).  Peak -8 dBFS.
    reed_snap   a dry reed pen snapping: a sharp splintering crack (~0.15 s).  Peak -10 dBFS.
    chalk       chalk writing on a blackboard: scratchy strokes for `dur` seconds (stroke rhythm, taps).  Peak -18.
    duster      a felt duster rubbing a blackboard: soft broadband swishes for `dur` seconds.  Peak -20 dBFS.
    puja_bell   a small brass hand bell (ঘণ্টা) rung `n` times: bright inharmonic partials, a long shimmer.  Peak -12.
AMBIENCE
    puja_morning a school courtyard on the puja morning: far children's chatter murmur, birds, a light breeze.
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _Noise, _blocks, _ctl, _edges, _pan, _peak, _place, _rng, _sos, _t, bp, hp, lp


def _reverb(x, amt=0.3):
    try:
        return S.reverb(x, amt, 0.1, 0.006, 0.4, seed=9)
    except Exception:
        return x


def khorom(seed=0, n=4, interval=0.62, soft=0.0):
    rng = _rng(seed, 'khorom')
    out = np.zeros((int((n * interval + 0.6) * SR), 2), np.float32)
    for k in range(n):
        t = _t(0.25)
        clack = np.zeros(len(t))
        for d, a in ((0.0, 1.0), (rng.uniform(0.025, 0.045), 0.55)):          # heel peg, then the sole slaps
            td = np.maximum(t - d, 0)
            nz = rng.standard_normal(len(t))
            body = bp(nz, 500 if soft < 0.5 else 200, (2600 if soft < 0.5 else 900)) * (t >= d) * np.exp(-td * (150 if soft < 0.5 else 90))
            hollow = bp(rng.standard_normal(len(t)), rng.uniform(700, 900), rng.uniform(1100, 1300), 1) * (t >= d) * np.exp(-td * 60) * (0.0 if soft >= 0.5 else 0.8)
            low = lp(nz, 180) * (t >= d) * np.minimum(1, td / 0.002) * np.exp(-td * 40) * (0.6 + 1.2 * soft)
            clack += (body + hollow + low) * a
        g = rng.uniform(0.75, 1.0) * (1.0 if k % 2 else 0.85)
        _place(out, k * interval + rng.uniform(-0.04, 0.04) * (k > 0) + 0.02, clack.astype(np.float32), g, 0.12 * (-1) ** k)
    return _peak(_reverb(out, 0.35 if soft < 0.5 else 0.15), -12)


def bel_fall(seed=0, soft=0.0):
    rng = _rng(seed, 'bel_fall')
    out = np.zeros((int(1.2 * SR), 2), np.float32)
    t = _t(0.35)
    rustle = bp(rng.standard_normal(len(t)), 1500, 6000, 1) * np.sin(np.pi * t / 0.35) ** 2 * (0.5 + 0.5 * _ctl(rng, 0.35, 40.0)(t) ** 2) * 0.12
    _place(out, 0.0, rustle.astype(np.float32), 1.0, 0.1)
    t = _t(0.6)
    nz = rng.standard_normal(len(t))
    if soft < 0.5:
        x = lp(nz, 220) * np.minimum(1, t / 0.003) * np.exp(-t * 22) * 2.4 + bp(nz, 300, 1400) * np.exp(-t * 60) * 0.5
        x += np.sin(2 * np.pi * (70 * t - 30 * t * t)) * np.exp(-t * 14) * 0.6
    else:
        x = lp(nz, 400) * np.minimum(1, t / 0.006) * np.exp(-t * 40) * 1.2 + bp(nz, 400, 2000) * np.exp(-t * 90) * 0.25
    _place(out, 0.36, x.astype(np.float32), 1.0, 0.0)
    return _peak(_edges(out), -8)


def reed_snap(seed=0):
    rng = _rng(seed, 'snap')
    out = np.zeros((int(0.5 * SR), 2), np.float32)
    tc = 0.0
    for k in range(int(rng.integers(3, 6))):                                   # splinters
        L = rng.uniform(0.004, 0.012)
        tt = _t(L * 6)
        nz = rng.standard_normal(len(tt))
        c = hp(nz, 1500) * np.exp(-tt / L) * (1.0 if k == 0 else rng.uniform(0.3, 0.6))
        c += bp(nz, 600, 2000) * np.exp(-tt / L * 1.5) * 0.5
        _place(out, 0.01 + tc, c.astype(np.float32), 1.0, rng.uniform(-0.2, 0.2))
        tc += rng.uniform(0.006, 0.03)
    return _peak(_reverb(out, 0.25), -10)


def chalk(seed=0, dur=2.0):
    rng = _rng(seed, 'chalk')
    t = _t(dur)
    nz = rng.standard_normal(len(t))
    strokes = np.zeros(len(t))
    tc = 0.05
    while tc < dur - 0.1:                                                      # each stroke 0.12-0.4 s
        L = rng.uniform(0.12, 0.4)
        m = (t >= tc) & (t < tc + L)
        u = (t[m] - tc) / L
        strokes[m] = np.sin(np.pi * u) ** 0.6 * rng.uniform(0.6, 1.0)
        tc += L + rng.uniform(0.04, 0.15)
    grain = 0.6 + 0.4 * (_ctl(rng, dur, 90.0)(t) ** 2)
    x = (bp(nz, 1800, 7000, 1) * 0.5 + bp(nz, 900, 2000) * 0.3) * strokes * grain
    return _peak(_reverb(_pan(_edges(x.astype(np.float32)), 0.0), 0.2), -18)


def duster(seed=0, dur=1.2):
    rng = _rng(seed, 'duster')
    t = _t(dur)
    nz = rng.standard_normal(len(t))
    env = np.abs(np.sin(np.pi * t * rng.uniform(2.2, 3.0))) ** 1.2 * np.sin(np.pi * t / dur) ** 0.5
    x = bp(nz, 400, 3000) * env
    return _peak(_pan(_edges(x.astype(np.float32)), 0.0), -20)


def puja_bell(seed=0, n=6, interval=0.22):
    rng = _rng(seed, 'ghanta')
    out = np.zeros((int((n * interval + 2.4) * SR), 2), np.float32)
    f0 = rng.uniform(1750, 1900)
    parts = ((1.0, 1.0, 2.2), (2.41, 0.5, 3.4), (2.98, 0.35, 4.0), (4.1, 0.2, 6.0), (5.4, 0.12, 8.0))
    for k in range(n):
        t = _t(2.2)
        x = np.zeros(len(t))
        for r, a, d in parts:
            f = f0 * r * (1 + rng.uniform(-0.002, 0.002))
            x += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t * d) * (1 + 0.15 * np.sin(2 * np.pi * 5.5 * t))
        x += hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 300) * 0.3            # clapper strike
        _place(out, k * interval + rng.uniform(-0.02, 0.02), x.astype(np.float32), rng.uniform(0.6, 1.0), rng.uniform(-0.2, 0.2))
    return _peak(_reverb(out, 0.3), -12)


def puja_morning(dur, seed=0):
    rng = _rng(seed, 'puja_morning')
    mur = _Noise(rng, _sos('bp', 300.0, 1500.0, 1))
    m = _ctl(rng, dur, 0.6, 0.5, 1.0)
    out = _blocks(dur, lambda t: mur.take(len(t)) * (0.006 * m(t))[:, None].astype(np.float32))
    try:
        b = S.AMBIENCE['dawn_birds'](dur, seed=seed + 1) * 0.8
        out[:len(b)] += b[:len(out)]
    except Exception:
        pass
    return out


S.SFX.update(khorom=khorom, bel_fall=bel_fall, reed_snap=reed_snap, chalk=chalk, duster=duster, puja_bell=puja_bell)
S.AMBIENCE.update(puja_morning=puja_morning)
