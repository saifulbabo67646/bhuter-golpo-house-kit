"""sound_ep07.py - sounds added for episode 7 «এক পায়ের খেলা» (registered on import, like sound_ep05.py).

SFX   'dry_clap'     one dry hand-clap high up in a tree: a short broadband crack (no pitch) with an open-air
                     slap; peak -10 dBFS.
      'palm_rattle'  palmyra fan-leaves rattling with no wind: dry granular clatter 1-6 kHz swelling and dying
                     (dur s); peak -14 dBFS.
      'tin_hop'      one hop landing on a tin roof over your head: a dull, NON-tonal thud through the rafters plus
                     a short buzz of the sheet (band noise 1.2-3 kHz); peak -9 dBFS.  Use n= / interval= for a run.
      'scratch'      a line scratched in earth with a stick / chalk on concrete (kind='earth'|'chalk'): friction
                     noise in strokes; n strokes; peak -16 dBFS.
      'stone_drop'   a small stone dropped onto packed earth: a soft 'tup' and a tiny click; peak -12 dBFS.
      'stone_crack'  a stone splitting: a sharp crack and two small knocks; peak -8 dBFS.
      'gust'         one howling gust that rises, thrashes and drops away (dur s); peak -10 dBFS.
Voice fx 'ekanore'   the one-legged thing: dry and papery (mids lifted, lows thinned), a faint pitched-down double,
                     a short high open-air slap: it speaks from above.  Levelled like the dry voice.
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _edges, _pan, _peak, _rng, _t, bp, hp, lp, reverb, _fit


def dry_clap(seed=0):
    rng = _rng(seed, 'clap')
    t = _t(0.9)
    n = rng.standard_normal(len(t))
    crack = bp(n, 900, 4200) * np.exp(-t * 70)
    body = bp(rng.standard_normal(len(t)), 300, 900) * np.exp(-t * 45) * 0.5
    x = (crack + body) * np.minimum(1, t / 0.0015)
    # a second tiny reflection in the leaves 40 ms later
    k = int(0.04 * SR)
    x[k:] += 0.25 * x[:-k]
    y = reverb(x.astype(np.float32), 0.9, 0.22, 0.02, 0.6, seed=71)[:, 0]
    return _peak(_pan(_edges(_fit(y, len(t)), 0.0005, 0.1), 0.0), -10)


def palm_rattle(seed=0, dur=1.8):
    rng = _rng(seed, 'palmr')
    t = _t(dur)
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 0.8
    clicks = (rng.random(len(t)) < 0.012 + 0.03 * env).astype(np.float32)
    x = bp(clicks * rng.standard_normal(len(t)), 1200, 6000) * 2.2
    x += bp(rng.standard_normal(len(t)), 700, 2500) * 0.15
    x *= env * (0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 7.0 * t + rng.uniform(0, 6))))
    y = reverb(x.astype(np.float32), 0.8, 0.2, 0.02, 0.6, seed=72)[:, 0]
    return _peak(_pan(_edges(_fit(y, len(t)), 0.01, 0.1), 0.1), -14)


def tin_hop(seed=0, n=1, interval=0.62):
    rng = _rng(seed, 'tinhop')
    L = 0.6 + interval * (n - 1)
    out = np.zeros(int(L * SR), np.float32)
    for i in range(n):
        t = _t(0.6)
        a = rng.standard_normal(len(t))
        thud = bp(a, 60, 220) * np.exp(-t * 26) * 1.0                  # the weight, through the rafters
        dull = bp(rng.standard_normal(len(t)), 250, 700) * np.exp(-t * 40) * 0.6
        buzz = bp(rng.standard_normal(len(t)), 1200, 3000) * np.exp(-t * 18) * 0.22 * (1 + 0.5 * np.sin(2 * np.pi * 31 * t))
        x = (thud + dull + buzz) * np.minimum(1, t / 0.004) * (0.85 + 0.3 * rng.random())
        k = int((i * interval + rng.uniform(-0.02, 0.02)) * SR)
        k = max(0, k)
        m = min(len(x), len(out) - k)
        out[k:k + m] += x[:m]
    return _peak(_pan(_edges(out, 0.001, 0.08), 0.0), -9)


def scratch(seed=0, n=3, kind='earth', stroke=0.45, gap=0.25):
    rng = _rng(seed, 'scratch')
    L = n * (stroke + gap)
    out = np.zeros(int(L * SR), np.float32)
    for i in range(n):
        d = stroke * (0.8 + 0.4 * rng.random())
        t = _t(d)
        nz = rng.standard_normal(len(t))
        grain = np.abs(lp(rng.standard_normal(len(t)), 60))
        grain /= grain.max() + 1e-9
        if kind == 'chalk':
            x = bp(nz, 1500, 7000) * (0.4 + grain) + 0.2 * bp(nz, 400, 1200)
        else:
            x = bp(nz, 500, 3500) * (0.3 + grain) + 0.3 * bp(rng.standard_normal(len(t)), 150, 500) * grain
        x *= np.sin(np.pi * t / d) ** 0.6
        k = int(i * (stroke + gap) * SR)
        out[k:k + len(x)] += x[:len(out) - k]
    return _peak(_pan(_edges(out, 0.005, 0.03), 0.0), -16)


def stone_drop(seed=0):
    rng = _rng(seed, 'stdrop')
    t = _t(0.4)
    tup = bp(rng.standard_normal(len(t)), 150, 600) * np.exp(-t * 50)
    click = bp(rng.standard_normal(len(t)), 2500, 6000) * np.exp(-t * 300) * 0.5
    x = (tup + click) * np.minimum(1, t / 0.001)
    return _peak(_pan(_edges(x.astype(np.float32), 0.0003, 0.05), 0.0), -12)


def stone_crack(seed=0):
    rng = _rng(seed, 'stcrack')
    t = _t(0.7)
    crack = bp(rng.standard_normal(len(t)), 1500, 7000) * np.exp(-t * 120)
    body = bp(rng.standard_normal(len(t)), 300, 1200) * np.exp(-t * 60) * 0.6
    x = (crack + body) * np.minimum(1, t / 0.0008)
    for dl, a in ((0.09, 0.35), (0.17, 0.2)):
        k = int(dl * SR)
        x[k:] += a * bp(rng.standard_normal(len(t) - k), 500, 2500) * np.exp(-t[:len(t) - k] * 90)
    y = reverb(x.astype(np.float32), 0.6, 0.15, 0.01, 0.6, seed=73)[:, 0]
    return _peak(_pan(_edges(_fit(y, len(t)), 0.0003, 0.08), 0.0), -8)


def gust(seed=0, dur=3.0):
    rng = _rng(seed, 'gust')
    t = _t(dur)
    env = np.clip(t / (dur * 0.3), 0, 1) ** 1.5 * np.clip((dur - t) / (dur * 0.55), 0, 1) ** 1.2
    nz = rng.standard_normal(len(t))
    f = 300 + 900 * env
    # a howl: a narrow band that follows the envelope (made by mixing three fixed bands by weight)
    x = 0.0
    for fc in (350, 650, 1100):
        w = np.exp(-np.log(f / fc) ** 2 / (2 * 0.35 ** 2))
        x = x + bp(nz, fc / 1.18, fc * 1.18) * w * 1.6
    x = x + bp(rng.standard_normal(len(t)), 80, 300) * 0.8 + hp(rng.standard_normal(len(t)), 2500) * 0.1
    x *= env
    return _peak(_pan(_edges(x.astype(np.float32), 0.05, 0.2), 0.0), -10)


def _ekanore(x):
    x = np.asarray(x, np.float32)
    y = hp(x, 180) * 0.9 + 0.35 * bp(x, 1400, 3600)                       # dry, papery
    y = y + S.db(-10) * S._pitch(x, 0.86).astype(np.float32)             # a faint lower double
    out = np.zeros(len(y) + int(0.6 * SR), np.float32)
    out[:len(y)] = y
    k = int(0.09 * SR)
    out[k:k + len(y)] += lp(y, 2600) * 0.18                               # a slap from the open air below
    out = out + _fit(reverb(y.astype(np.float32), 0.9, 0.18, 0.02, 0.7, seed=74, dry=0.0)[:, 0], len(out))
    return S._level_like(out, x, 0.95)


_base_voice_fx = S.voice_fx


def voice_fx(mono, kind='dry'):
    if kind == 'ekanore':
        return _ekanore(mono)
    return _base_voice_fx(mono, kind)


voice_fx.__doc__ = (_base_voice_fx.__doc__ or '') + """    'ekanore'  the one-legged thing on the palm (episode 7): dry, papery, a faint lower double, a slap from above
"""

S.voice_fx = voice_fx
S.SFX.update(dry_clap=dry_clap, palm_rattle=palm_rattle, tin_hop=tin_hop, scratch=scratch, stone_drop=stone_drop,
             stone_crack=stone_crack, gust=gust)
