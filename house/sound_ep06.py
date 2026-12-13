"""sound_ep06.py - sounds added for episode 6 «ওম» (registered into sound.AMBIENCE / SFX on import).

AMBIENCE (dur, seed=0, **kw) -> stereo float32
    gur_boil     a wide pan of date sap at the boil: thick slow bubbling, little plops, a steady steam hiss; ~-36 dBFS
    dawn_birds   a winter village before sunrise: sparse sleepy bird chirps, a far rooster now and then, a cold breeze
SFX (seed=0, **kw) -> stereo float32
    dog_whine    a dog's high, uneasy whine through the nose, twice (~1.6 s)
    ember_blow   a child blowing on a coal: three soft breathy puffs (~2.4 s)
    fire_catch   a fire catching all at once: a low whoomph that swells into a crackling roar (~2.5 s)
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _Noise, _blocks, _ctl, _edges, _pan, _peak, _place, _rng, _sos, _t, bp, hp, lp


def gur_boil(dur, seed=0):
    rng = _rng(seed, 'gur_boil')
    hiss = _Noise(rng, _sos('bp', 1800.0, 6000.0, 1))
    slow = _ctl(rng, dur, 0.4, 0.6, 1.0)
    out = _blocks(dur, lambda t: hiss.take(len(t)) * (0.015 * slow(t))[:, None].astype(np.float32))
    t = 0.0
    while t < dur - 0.2:                                        # bubbles: a short pitched 'plop'
        L = rng.uniform(0.03, 0.08)
        tt = _t(L)
        f = rng.uniform(180, 520) * (1 + 1.5 * tt / L)
        b = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt / L * 4) * np.sin(np.pi * np.clip(tt / 0.006, 0, 1) / 2)
        _place(out, t, b.astype(np.float32), rng.uniform(0.025, 0.12), rng.uniform(-0.5, 0.5))
        t += rng.exponential(0.09)
    return out


def dawn_birds(dur, seed=0):
    rng = _rng(seed, 'dawn_birds')
    air = _Noise(rng, _sos('bp', 150.0, 900.0, 1))
    gust = _ctl(rng, dur, 0.15, 0.3, 1.0)
    out = _blocks(dur, lambda t: air.take(len(t)) * (0.010 * gust(t))[:, None].astype(np.float32))
    t = rng.uniform(0.5, 2.0)
    while t < dur - 1.0:
        n = int(rng.integers(2, 5))
        f0 = rng.uniform(2600, 4200)
        pan = rng.uniform(-0.8, 0.8)
        for k in range(n):                                       # a short chirp group
            L = rng.uniform(0.05, 0.11)
            tt = _t(L)
            f = f0 * (1 + rng.uniform(-0.25, 0.25) * tt / L)
            c = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * tt / L) ** 2
            _place(out, t + k * rng.uniform(0.12, 0.2), c.astype(np.float32), rng.uniform(0.008, 0.02), pan)
        t += rng.uniform(1.5, 4.5)
    if dur > 8:                                                  # one far rooster
        r = S.SFX['rooster'](seed=seed + 3) * 0.25
        _place(out, rng.uniform(2.0, dur - 4.0), r, 1.0, 0.0)
    return out


def dog_whine(seed=0):
    rng = _rng(seed, 'whine')
    out = np.zeros((int(1.7 * SR), 2), np.float32)
    for st, L in ((0.0, 0.62), (0.8, 0.8)):
        tt = _t(L)
        u = tt / L
        f = rng.uniform(820, 900) * (1 + 0.25 * np.sin(np.pi * u) - 0.12 * u)
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.sin(np.pi * u) ** 1.5 * (0.85 + 0.15 * np.sin(2 * np.pi * 9 * tt))
        x = (np.sin(ph) + 0.35 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph)) * env
        x += bp(rng.standard_normal(len(tt)), 600, 2400) * env * 0.12                    # breath through the nose
        _place(out, st, x.astype(np.float32), 1.0, 0.0)
    return _peak(_edges(out), -14)


def ember_blow(seed=0):
    rng = _rng(seed, 'ember_blow')
    out = np.zeros((int(2.6 * SR), 2), np.float32)
    for k in range(3):
        L = rng.uniform(0.45, 0.6)
        tt = _t(L)
        u = tt / L
        env = np.where(u < 0.2, u / 0.2, 1.0) * np.exp(-np.maximum(u - 0.2, 0) * 3.5)
        x = (bp(rng.standard_normal(len(tt)), 300, 2200) * 0.8 + lp(rng.standard_normal(len(tt)), 300) * 0.6) * env
        _place(out, k * 0.82, x.astype(np.float32), 1.0, 0.0)
    return _peak(_edges(out), -16)


def fire_catch(seed=0):
    rng = _rng(seed, 'fire_catch')
    dur = 2.6
    t = _t(dur)
    nz = rng.standard_normal(len(t))
    whump = lp(nz, 260) * np.sin(np.pi * np.clip(t / 0.45, 0, 1)) ** 2 * np.exp(-np.maximum(t - 0.45, 0) * 2.5) * 2.2
    roar = bp(nz, 120, 900) * np.clip((t - 0.15) / 0.8, 0, 1) * 0.6
    x = (whump + roar).astype(np.float32)
    out = _pan(_edges(x), 0.0)
    tc = 0.3
    while tc < dur - 0.05:                                       # crackles thickening
        L = rng.uniform(0.004, 0.02)
        tt = _t(L)
        pop = hp(rng.standard_normal(len(tt)) * np.exp(-tt * rng.uniform(200, 600)), rng.uniform(900, 3000))
        _place(out, tc, pop.astype(np.float32), rng.uniform(0.03, 0.2), rng.uniform(-0.5, 0.5))
        tc += rng.exponential(0.06)
    return _peak(out, -8)


S.AMBIENCE.update(gur_boil=gur_boil, dawn_birds=dawn_birds)
S.SFX.update(dog_whine=dog_whine, ember_blow=ember_blow, fire_catch=fire_catch)
