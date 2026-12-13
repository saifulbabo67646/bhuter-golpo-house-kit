"""sound_more.py - sounds added for episode 2 «ভাগ» (registered into sound.AMBIENCE / SFX and voice_fx).

AMBIENCE (dur, seed=0, **kw) -> stereo float32
    haat        a village market at dusk: crowd murmur (no words), far calls, a fish-seller's knock, a bell-less
                cycle passing; ~-30 dBFS RMS
    bamboo      the grove at night: culms creaking and knocking, leaves hissing in gusts, a few crickets; ~-33 dBFS
    freewheel   a bicycle rolling on an earth road: chain whirr / pedal rhythm (rate = turns per second), tyre
                crunch on dust and pebbles; heavy=0..1 adds a low groan of an overloaded frame; ~-32 dBFS
    drip        a quiet room where something wet hangs: slow irregular drips on a mud floor; ~-40 dBFS
    city        a small town at night today: far traffic, an auto-rickshaw, a rare horn, a fan; ~-33 dBFS
SFX (seed=0, **kw) -> stereo float32
    fish_flap   live koi slapping in a string / basket (n flaps)         chew       slow wet chewing with small
    bike_creak  frame and spokes groan as weight comes on                           crunches of fish bones (soft)
    chain_lock  a cycle lock chain pulled through spokes and snapped    rod_whoosh a fishing rod cutting the air
    kickstand   a stand flipped down, the bike rocking onto it          phone_buzz a phone vibrating on a table
    drip_one    one drop on a mud floor                                 slurp      a long wet breath in (the eater)
voice_fx kinds: 'mecho' (the fish-ghost: nasal, wet, a pitch-down double, a small damp tail - every word stays
clear) and 'mecho_muffled' (the same through a wall / out of the dark).
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _Noise, _blocks, _ctl, _fit, _pan, _peak, _place, _reson, _rng, _sos, _t, bp, db, hp, lp, reverb

# ================================================================== ambience


def haat(dur, seed=0, density=1.0):
    rng = _rng(seed, 'haat')
    murmur = [_Noise(rng, _sos('bp', f / 1.4, f * 1.4, 1)) for f in (220.0, 420.0, 800.0, 1500.0)]
    ctl = [_ctl(rng, dur, r, 0.2, 1.0) for r in (3.1, 4.3, 5.7, 2.2)]
    slow = _ctl(rng, dur, 0.25, 0.6, 1.0)

    def render(t):
        x = 0
        for nz, c, g in zip(murmur, ctl, (0.016, 0.018, 0.012, 0.005)):
            x = x + nz.take(len(t)) * (g * c(t) ** 2 * slow(t))[:, None].astype(np.float32)
        return x * (4.0 * density)
    out = _blocks(dur, render)
    t = rng.uniform(0.5, 3)
    while t < dur - 1:                                       # far calls: a pitched, vowel-ish swoop, never words
        d = rng.uniform(0.5, 1.1)
        tt = _t(d)
        f0 = rng.uniform(220, 380) * (1 + 0.25 * np.sin(np.pi * tt / d))
        ph = 2 * np.pi * np.cumsum(f0) / SR
        v = sum(np.sin(k * ph) / k for k in range(1, 7)) * np.sin(np.pi * tt / d) ** 1.5
        v = _reson(v, rng.uniform(600, 900), 3) + 0.6 * _reson(v, rng.uniform(1100, 1600), 4)
        _place(out, t, reverb(v.astype(np.float32), 1.0, 0.4, 0.02, 0.3, seed=int(t * 10))[:, 0] * 0.05, 1.0, rng.uniform(-0.9, 0.9))
        t += rng.uniform(2.0, 5.5)
    t = rng.uniform(1, 4)
    while t < dur - 0.5:                                     # a knife on a wooden block, a pan of scales
        tt = _t(0.12)
        k = rng.standard_normal(len(tt)) * np.exp(-tt * 70)
        _place(out, t, _reson(k, rng.uniform(700, 1300), 6) * 0.15, 1.0, rng.uniform(-0.6, 0.6))
        t += rng.uniform(0.8, 4.0)
    return out


def bamboo(dur, seed=0, strength=0.6):
    rng = _rng(seed, 'bamboo')
    leaves = _Noise(rng, _sos('bp', 1800.0, 7000.0, 1))
    gust = _ctl(rng, dur, 0.35, 0.15, 1.0)
    cr = S._crickets_r(seed + 3, 0.35, 0.5)
    out = _blocks(dur, lambda t: leaves.take(len(t)) * (0.05 * strength * gust(t) ** 2)[:, None].astype(np.float32) + cr(t))
    t = rng.uniform(0.3, 2.0)
    while t < dur - 1.5:                                     # creaks: a slow rubbed resonance with a rising pitch
        d = rng.uniform(0.4, 1.2)
        tt = _t(d)
        f = rng.uniform(260, 520) * (1 + 0.3 * tt / d)
        grain = (np.sin(2 * np.pi * np.cumsum(f) / SR) > 0.6).astype(np.float64) * rng.standard_normal(len(tt)) * 0.5
        grain += np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.4
        env = np.sin(np.pi * tt / d) ** 2
        _place(out, t, lp(grain * env, 2500) * 0.12 * strength, 1.0, rng.uniform(-0.8, 0.8))
        t += rng.uniform(1.0, 4.0)
    t = rng.uniform(1, 5)
    while t < dur - 0.5:                                     # culm on culm: hollow knocks
        for k in range(int(rng.integers(1, 4))):
            tt = _t(0.25)
            x = _reson(rng.standard_normal(len(tt)) * np.exp(-tt * 120), rng.uniform(380, 560), 14) * np.exp(-tt * 14)
            _place(out, t + k * rng.uniform(0.15, 0.3), x * 0.15 * strength, 1.0, rng.uniform(-0.7, 0.7))
        t += rng.uniform(3.0, 8.0)
    return out


def freewheel(dur, seed=0, rate=1.1, heavy=0.0):
    rng = _rng(seed, 'freewheel')
    crunch = _Noise(rng, _sos('bp', 900.0, 5000.0, 1))
    rumble = _Noise(rng, _sos('bp', 60.0, 300.0, 1))
    var = _ctl(rng, dur, 6.0, 0.3, 1.0)

    def render(t):
        ph = (t * rate) % 1.0
        stroke = 0.6 + 0.4 * np.cos(2 * np.pi * 2 * ph)          # two pushes per turn
        x = crunch.take(len(t)) * (0.006 * var(t) ** 2 * stroke)[:, None].astype(np.float32)
        x += rumble.take(len(t)) * np.float32(0.012 * (1 + 1.5 * heavy))
        return x
    out = _blocks(dur, render)
    t, k = 0.0, 0
    tick_dt = 1.0 / (rate * 18)                              # chain links over the sprocket
    while t < dur:
        tt = _t(0.015)
        c = rng.standard_normal(len(tt)) * np.exp(-tt * 900)
        _place(out, t, hp(c, 3000) * 0.006 * (0.6 + 0.4 * np.cos(2 * np.pi * 2 * ((t * rate) % 1.0))), 1.0, 0.1)
        t += tick_dt * rng.uniform(0.9, 1.1)
        k += 1
    if heavy > 0:
        t = rng.uniform(0.2, 1.0)
        while t < dur - 1:
            _place(out, t, S.SFX['bike_creak'](seed=int(t * 100)) * (0.5 * heavy), 1.0)
            t += 1.0 / rate * rng.uniform(1.5, 3.0)
    return out


def drip(dur, seed=0, rate=0.6):
    rng = _rng(seed, 'drip')
    air = _Noise(rng, _sos('bp', 50.0, 200.0, 1))
    out = _blocks(dur, lambda t: air.take(len(t)) * 0.006)
    t = rng.uniform(0.2, 1.0)
    while t < dur - 0.3:
        _place(out, t, drip_one(seed=int(t * 1000))[:, 0] * rng.uniform(0.4, 1.0), 1.0, rng.uniform(-0.3, 0.3))
        t += rng.exponential(1.0 / rate) + 0.2
    return out


def city(dur, seed=0):
    rng = _rng(seed, 'city')
    traffic = _Noise(rng, _sos('bp', 70.0, 900.0, 1))
    hiss = _Noise(rng, _sos('bp', 1500.0, 5000.0, 1))
    swell = _ctl(rng, dur, 0.15, 0.5, 1.0)
    fan = lambda t: (0.5 + 0.5 * np.sin(2 * np.pi * 4.3 * t)) * 0.3 + 0.7
    out = _blocks(dur, lambda t: traffic.take(len(t)) * (0.02 * swell(t))[:, None].astype(np.float32)
                  + hiss.take(len(t)) * (0.0025 * fan(t))[:, None].astype(np.float32))
    t = rng.uniform(2, 8)
    while t < dur - 3:                                       # an auto-rickshaw passing: buzzy two-stroke
        d = rng.uniform(2.5, 4.0)
        tt = _t(d)
        f = 34 + 6 * np.sin(np.pi * tt / d)
        x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.5 + rng.standard_normal(len(tt)) * 0.2
        x = lp(x, 1200) * np.sin(np.pi * tt / d) ** 2 * 0.02
        _place(out, t, x, 1.0, rng.uniform(-0.7, 0.7))
        t += rng.uniform(7, 16)
    t = rng.uniform(4, 12)
    while t < dur - 1:                                       # a far horn
        tt = _t(0.5)
        x = (np.sin(2 * np.pi * 420 * tt) + 0.6 * np.sin(2 * np.pi * 530 * tt)) * np.minimum(1, tt / 0.02) * np.minimum(1, (0.5 - tt) / 0.05)
        _place(out, t, lp(x, 2000) * 0.008, 1.0, rng.uniform(-0.8, 0.8))
        t += rng.uniform(9, 20)
    return out

# ================================================================== one-shots


def fish_flap(seed=0, n=4):
    """Live fish flapping: wet slaps with a little rattle of the string / basket.  Peak -14 dBFS."""
    rng = _rng(seed, 'flap')
    out = np.zeros((int((n * 0.22 + 0.6) * SR), 2), np.float32)
    t = 0.0
    for k in range(n):
        tt = _t(0.12)
        slap = bp(rng.standard_normal(len(tt)), 300, 2600) * np.exp(-tt * 45)
        wet = bp(rng.standard_normal(len(tt)), 2500, 7000) * np.exp(-tt * 25) * 0.5
        _place(out, t, (slap + wet) * rng.uniform(0.6, 1.0), 1.0, rng.uniform(-0.2, 0.2))
        t += rng.uniform(0.12, 0.26)
    return _peak(out, -14)


def chew(seed=0, n=6, bones=True):
    """Slow wet chewing, small crunches of bones; deliberately soft and dull (heard in the dark).  Peak -20 dBFS."""
    rng = _rng(seed, 'chew')
    per = 0.42
    out = np.zeros((int((n * per + 0.8) * SR), 2), np.float32)
    for k in range(n):
        t0 = k * per + rng.uniform(-0.03, 0.03)
        tt = _t(0.3)
        squish = lp(rng.standard_normal(len(tt)), 1600) * np.sin(np.pi * np.clip(tt / 0.3, 0, 1)) ** 2 * 0.5
        _place(out, t0, squish, 1.0, 0.0)
        if bones and rng.random() < 0.6:
            tt = _t(0.05)
            cr = hp(rng.standard_normal(len(tt)), 1800) * np.exp(-tt * 90)
            for j in range(int(rng.integers(2, 5))):
                _place(out, t0 + 0.08 + j * 0.018, cr * rng.uniform(0.3, 0.8), 1.0, 0.0)
    return _peak(reverb(out[:, 0].copy(), 0.6, 0.2, 0.01, 0.3, seed=seed), -20)


def bike_creak(seed=0):
    """Frame and spokes groan as weight comes on (a sinking bike).  Peak -16 dBFS."""
    rng = _rng(seed, 'creak')
    d = 0.9
    tt = _t(d)
    f = rng.uniform(140, 200) * (1 - 0.25 * tt / d)
    stick = (np.sin(2 * np.pi * np.cumsum(f) / SR) > 0.3).astype(np.float64)
    x = _reson(stick * rng.standard_normal(len(tt)), 900, 4) + 0.5 * _reson(stick, 2300, 8)
    x = x * np.sin(np.pi * tt / d) ** 1.2
    ping = np.sin(2 * np.pi * 2900 * tt) * np.exp(-tt * 9) * 0.25                  # a spoke ringing
    return _peak(_pan(lp(x, 4000) + ping, 0.0), -16)


def chain_lock(seed=0):
    """A chain pulled through the spokes (rattle) and a lock snapping shut.  Peak -12 dBFS."""
    rng = _rng(seed, 'lock')
    out = np.zeros((int(1.8 * SR), 2), np.float32)
    t = 0.0
    while t < 1.1:
        tt = _t(0.03)
        _place(out, t, _reson(rng.standard_normal(len(tt)) * np.exp(-tt * 200), rng.uniform(2500, 4200), 10) * 0.4, 1.0,
               rng.uniform(-0.2, 0.2))
        t += rng.uniform(0.02, 0.07)
    tt = _t(0.2)
    snap = _reson(rng.standard_normal(len(tt)) * np.exp(-tt * 300), 1800, 6) + _reson(np.exp(-tt * 200) * rng.standard_normal(len(tt)), 3400, 10)
    _place(out, 1.35, snap, 1.0)
    return _peak(out, -12)


def kickstand(seed=0):
    """The stand flipped down with the foot, the bike rocking back onto it.  Peak -14 dBFS."""
    rng = _rng(seed, 'stand')
    out = np.zeros((int(0.9 * SR), 2), np.float32)
    tt = _t(0.25)
    clank = _reson(rng.standard_normal(len(tt)) * np.exp(-tt * 150), 1500, 8) + 0.6 * _reson(rng.standard_normal(len(tt)) * np.exp(-tt * 150), 2700, 12)
    _place(out, 0.0, clank, 1.0)
    _place(out, 0.32, clank * 0.6 + lp(rng.standard_normal(len(tt)), 300) * np.exp(-tt * 30) * 0.5, 1.0)
    return _peak(out, -14)


def rod_whoosh(seed=0):
    """A thin bamboo rod cut through the air (a high, short swish).  Peak -16 dBFS."""
    rng = _rng(seed, 'rod')
    d = 0.45
    tt = _t(d)
    env = np.exp(-((tt - 0.18) / 0.07) ** 2)
    x = bp(rng.standard_normal(len(tt)), 1800, 7000) * env
    return _peak(_pan(x, 0.2), -16)


def phone_buzz(seed=0, n=2):
    """A phone vibrating on a wooden table.  Peak -18 dBFS."""
    rng = _rng(seed, 'buzz')
    out = np.zeros((int((n * 0.9 + 0.3) * SR), 2), np.float32)
    for k in range(n):
        tt = _t(0.55)
        x = np.sign(np.sin(2 * np.pi * 170 * tt)) * 0.4 + np.sin(2 * np.pi * 340 * tt) * 0.3
        x = lp(x, 1800) * np.minimum(1, tt / 0.02) * np.minimum(1, (0.55 - tt) / 0.03)
        _place(out, k * 0.9, x + _reson(x, 900, 6) * 0.3, 1.0)
    return _peak(out, -18)


def drip_one(seed=0):
    """One drop on a mud floor: a soft plip with a tiny pitch rise.  Peak -20 dBFS."""
    rng = _rng(seed, 'drop')
    tt = _t(0.12)
    f = rng.uniform(900, 1400) * (1 + 0.8 * tt / 0.12)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 50)
    x += lp(rng.standard_normal(len(tt)), 2000) * np.exp(-tt * 120) * 0.4
    return _peak(_pan(x, 0.0), -20)


def slurp(seed=0):
    """A long wet breath in through the mouth (the eater, close).  Peak -18 dBFS."""
    rng = _rng(seed, 'slurp')
    d = 1.3
    tt = _t(d)
    env = np.sin(np.pi * tt / d) ** 1.5
    bub = (0.5 + 0.5 * np.sin(2 * np.pi * (9 + 5 * tt) * tt)) ** 3
    x = bp(rng.standard_normal(len(tt)), 500, 3000) * env * (0.4 + 0.6 * bub)
    return _peak(_pan(_reson(x, 1100, 3) * 0.6 + x * 0.6, 0.0), -18)

# ================================================================== voice FX


def _mecho(x, muffled=False):
    x = np.asarray(x, np.float32)
    nasal = _reson(x, 1050, 3.5) * 0.55 + bp(x, 500, 2600) * 0.6          # pinched, through-the-nose
    low = S._pitch(x, 0.86).astype(np.float32) * db(-9)                    # a heavier double under it
    env = np.maximum(lp(np.abs(x), 30), 0)
    rng = _rng(len(x), 'mechofx')
    gurgle = (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(rng.uniform(16, 26, len(x))) / SR)) ** 4
    wet = bp(rng.standard_normal(len(x)), 1800, 6000) * env * gurgle * 0.12  # a wet, bubbly edge on loud parts
    y = (0.55 * x + nasal + low + wet).astype(np.float32)
    out = np.zeros(len(y) + int(0.6 * SR), np.float32)
    out[:len(y)] = y
    for dl, a in ((0.045, 0.22), (0.09, 0.1)):                             # a damp slap, close walls of water
        k = int(dl * SR)
        out[k:k + len(y)] += lp(y, 2400) * a
    out = _fit(reverb(out, 1.2, 0.18, 0.02, 0.25, seed=31)[:, 0], len(out))
    if muffled:
        out = lp(out, 1100) * 1.4 + 0.4 * _reson(out, 380, 3).astype(np.float32)
    return S._level_like(out.astype(np.float32), x, 0.9 if not muffled else 0.8)


_base_voice_fx = S.voice_fx


def voice_fx(mono, kind='dry'):
    if kind == 'mecho':
        return _mecho(mono)
    if kind == 'mecho_muffled':
        return _mecho(mono, True)
    return _base_voice_fx(mono, kind)


voice_fx.__doc__ = (_base_voice_fx.__doc__ or '') + """    'mecho'    the fish-ghost (episode 2): nasal, a wet bubbly edge, a pitch-down double, a damp slap
    'mecho_muffled'  the same through a wall / out of the dark doorway
"""

S.voice_fx = voice_fx
S.AMBIENCE.update(haat=haat, bamboo=bamboo, freewheel=freewheel, drip=drip, city=city)
S.SFX.update(fish_flap=fish_flap, chew=chew, bike_creak=bike_creak, chain_lock=chain_lock, kickstand=kickstand,
             rod_whoosh=rod_whoosh, phone_buzz=phone_buzz, drip_one=drip_one, slurp=slurp)
