"""sound_ep03.py - sounds added for episode 3 «অনুরোধের আসর» (registered on import, like sound_more.py).

Ambience   'carrier'    the hum of a dead station: a faint AM carrier hiss with a slow wandering whistle and
                        soft crackle (under the voice in the radio).  ~-34 dBFS RMS at gain 0.
SFX        'radio_on'   knob click, then a short swell of static that settles into the carrier (1.2 s)
           'radio_off'  a squeezed static blip and a falling whistle, then nothing
           'static_burst' a short crackle (0.3-0.6 s)
           'stick_fall' a bamboo walking stick dropping on a mud floor: knock, bounce, roll
           'trunk_lid'  a tin trunk lid lifted / shut: a hollow metal boom with a creak (shut=True: the clang)
           'key_lock'   a small padlock key turning and the shackle snapping home
           'paper'      postcards turned over / a string untied: dry paper flicks (n=)
Voice FX   'nishi_radio'  the announcer in the dead radio: the transistor band, a little carrier hiss that
                          follows the voice, a faint far hollow tail that does not belong to the room
           'nishi_trunk'  the same, shut inside a tin trunk: low-passed, boxy, a metal ring
           'radio_far'    a real broadcast from a neighbour's veranda across the lane (thin, outdoor slap)
           'phone'        a small phone speaker on a table: thin and close, with the same far tail
           'next_room'    someone talking in their sleep in the next room: dull, quiet, a short room tail
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _Noise, _blocks, _ctl, _fit, _pan, _peak, _place, _reson, _rng, _sos, _t, bp, db, hp, lp, reverb

# ================================================================== ambience


def carrier(dur, seed=0, whistle=1.0):
    rng = _rng(seed, 'carrier')
    nz = _Noise(rng, _sos('bp', 900.0, 4200.0, 1))
    sw = _ctl(rng, dur + 1, 0.12, 1700, 2600)
    amp = _ctl(rng, dur + 1, 0.3, 0.5, 1.0)
    crk_rate = 3.0

    def render(t):
        n = len(t)
        hiss = nz.take(n) * 0.03 * amp(t)[:, None]
        ph = 2 * np.pi * np.cumsum(sw(t)) / SR
        wh = (np.sin(ph) * 0.004 * whistle).astype(np.float32)[:, None]
        crk = np.zeros((n, 2), np.float32)
        k = rng.poisson(crk_rate * n / SR)
        for _ in range(k):
            i = rng.integers(0, max(1, n - 200))
            m = min(200, n - i)
            crk[i:i + m] += (rng.standard_normal((m, 1)) * np.exp(-np.arange(m) / 40.0)[:, None] * 0.05).astype(np.float32)
        return hiss + wh + crk
    return _blocks(dur, render)


# ================================================================== one-shots


def static_burst(seed=0, dur=0.45):
    rng = _rng(seed, 'sburst')
    tt = _t(dur)
    env = np.minimum(1, tt / 0.01) * np.exp(-tt * 4) * (0.6 + 0.4 * (rng.random(len(tt)) > 0.6))
    x = bp(rng.standard_normal(len(tt)), 700, 5200) * env
    return _peak(_pan(x.astype(np.float32), 0.0), -18)


def radio_on(seed=0):
    out = np.zeros((int(1.3 * SR), 2), np.float32)
    _place(out, 0.0, S.SFX['switch_click'](seed=seed), 1.0)
    rng = _rng(seed, 'ron')
    tt = _t(1.1)
    env = np.minimum(1, tt / 0.15) * (0.35 + 0.65 * np.exp(-tt * 3))
    x = bp(rng.standard_normal(len(tt)), 800, 4800) * env * 0.5
    ph = 2 * np.pi * np.cumsum(2900 - 900 * np.minimum(1, tt / 0.6)) / SR
    x += np.sin(ph) * 0.06 * np.exp(-tt * 2.5)
    _place(out, 0.12, _pan(x.astype(np.float32), 0.0), 1.0)
    return _peak(out, -16)


def radio_off(seed=0):
    rng = _rng(seed, 'roff')
    tt = _t(0.5)
    env = np.exp(-tt * 9)
    x = bp(rng.standard_normal(len(tt)), 900, 4000) * env * 0.6
    ph = 2 * np.pi * np.cumsum(2400 * np.exp(-tt * 4) + 200) / SR
    x += np.sin(ph) * 0.12 * env
    return _peak(_pan(x.astype(np.float32), 0.0), -18)


def stick_fall(seed=0):
    rng = _rng(seed, 'stick')
    out = np.zeros((int(1.4 * SR), 2), np.float32)
    for t0, a, f in ((0.0, 1.0, 310), (0.19, 0.55, 360), (0.31, 0.3, 420), (0.42, 0.16, 400)):
        tt = _t(0.18)
        knock = (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 40) + 0.6 * np.sin(2 * np.pi * f * 2.7 * tt) * np.exp(-tt * 70))
        knock += lp(rng.standard_normal(len(tt)), 3000) * np.exp(-tt * 160) * 0.5
        _place(out, t0, _pan((knock * a).astype(np.float32), -0.1), 1.0)
    tt = _t(0.7)
    roll = lp(rng.standard_normal(len(tt)), 900) * (0.5 + 0.5 * np.sin(2 * np.pi * 7 * tt)) * np.exp(-tt * 4) * 0.12
    _place(out, 0.5, _pan(roll.astype(np.float32), -0.1), 1.0)
    return _peak(out, -10)


def trunk_lid(seed=0, shut=False):
    rng = _rng(seed, 'trunk')
    d = 1.2
    tt = _t(d)
    out = np.zeros((len(tt), 2), np.float32)
    if not shut:
        cr = bp(rng.standard_normal(len(tt)), 900, 2600) * (0.5 + 0.5 * np.sin(2 * np.pi * 23 * tt)) ** 6
        cr *= np.sin(np.pi * np.minimum(1, tt / 0.7)) * 0.4
        out += _pan(cr.astype(np.float32), 0.0)
        boom_at, a = 0.75, 0.4
    else:
        boom_at, a = 0.0, 1.0
    t2 = _t(d - boom_at)
    boom = sum(np.sin(2 * np.pi * f * t2) * np.exp(-t2 * k) * g for f, k, g in ((140, 6, 1.0), (233, 9, 0.6), (517, 14, 0.4), (1290, 25, 0.2)))
    boom += lp(rng.standard_normal(len(t2)), 2500) * np.exp(-t2 * 60) * 0.8
    _place(out, boom_at, _pan((boom * a).astype(np.float32), 0.0), 1.0)
    return _peak(out, -10 if shut else -14)


def key_lock(seed=0):
    rng = _rng(seed, 'key')
    out = np.zeros((int(0.8 * SR), 2), np.float32)
    for t0, f, a in ((0.0, 2600, 0.4), (0.12, 3100, 0.35), (0.22, 2800, 0.3), (0.5, 1900, 1.0)):
        tt = _t(0.12)
        x = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 90) + bp(rng.standard_normal(len(tt)), 2000, 8000) * np.exp(-tt * 300) * 0.6
        _place(out, t0, _pan((x * a).astype(np.float32), 0.05), 1.0)
    return _peak(out, -16)


def paper(seed=0, n=3, interval=0.45):
    rng = _rng(seed, 'paper')
    out = np.zeros((int((n * interval + 0.4) * SR), 2), np.float32)
    for k in range(n):
        tt = _t(0.22)
        env = np.sin(np.pi * np.minimum(1, tt / 0.22)) ** 2
        x = hp(rng.standard_normal(len(tt)), 2200) * env * (0.6 + 0.4 * rng.random(len(tt)))
        _place(out, k * interval * rng.uniform(0.85, 1.15), _pan(x.astype(np.float32), rng.uniform(-0.2, 0.2)), 1.0)
    return _peak(out, -20)


# ================================================================== voice FX


def _far_tail(x, wet=0.22):
    """A faint long dark tail that is not the room's: the voice comes from somewhere much bigger."""
    t = reverb(lp(x, 2600).astype(np.float32), 3.2, 1.0, 0.06, 0.25, seed=41, dry=0.0)[:, 0]
    return t * wet


def _radio_band(x, lo=330, hi=3200, drive=2.2):
    y = np.tanh(bp(x, lo, hi) * drive) * 0.75
    env = np.maximum(lp(np.abs(x), 15), 0)
    return (y + bp(_rng(len(x), 'nishifx').standard_normal(len(x)), 1500, 5000) * env * 0.05).astype(np.float32)


def _nishi(x, where='radio'):
    x = np.asarray(x, np.float32)
    y = _radio_band(x)
    if where == 'trunk':
        y = lp(y, 1300) * 1.6 + 0.5 * _reson(y, 520, 4).astype(np.float32) + 0.2 * _reson(y, 1210, 9).astype(np.float32)
    if where == 'phone':
        y = _radio_band(x, 600, 4500, 1.6)
    tail = _far_tail(y, 0.2 if where != 'trunk' else 0.12)
    out = np.zeros(max(len(tail), len(y) + int(0.25 * SR)), np.float32)
    out[:len(y)] += y
    k = int(0.024 * SR)                               # the box: a tiny early reflection
    out[k:k + len(y)] += y * 0.18
    out[:len(tail)] += tail
    return S._level_like(out, x, 0.9 if where != 'trunk' else 0.8)


def _radio_far(x):
    x = np.asarray(x, np.float32)
    y = _radio_band(x, 400, 2800, 1.8)
    out = np.zeros(len(y) + int(0.6 * SR), np.float32)
    out[:len(y)] = y
    for dl, a in ((0.11, 0.2), (0.27, 0.08)):
        k = int(dl * SR)
        out[k:k + len(y)] += lp(y, 1800) * a
    return S._level_like(out, x, 0.7)


def _next_room(x):
    x = np.asarray(x, np.float32)
    y = lp(x, 1500) * 1.3 + 0.3 * _reson(x, 400, 3).astype(np.float32)
    out = reverb(y.astype(np.float32), 0.6, 0.35, 0.02, 0.3, seed=42)[:, 0]
    return S._level_like(out.astype(np.float32), x, 0.75)


_base_voice_fx = S.voice_fx


def voice_fx(mono, kind='dry'):
    if kind == 'nishi_radio':
        return _nishi(mono)
    if kind == 'nishi_trunk':
        return _nishi(mono, 'trunk')
    if kind == 'phone':
        return _nishi(mono, 'phone')
    if kind == 'radio_far':
        return _radio_far(mono)
    if kind == 'next_room':
        return _next_room(mono)
    return _base_voice_fx(mono, kind)


voice_fx.__doc__ = (_base_voice_fx.__doc__ or '') + """    'nishi_radio' / 'nishi_trunk' / 'phone' / 'radio_far' / 'next_room'   (episode 3, see sound_ep03.py)
"""

S.voice_fx = voice_fx
S.AMBIENCE.update(carrier=carrier)
S.SFX.update(radio_on=radio_on, radio_off=radio_off, static_burst=static_burst, stick_fall=stick_fall,
             trunk_lid=trunk_lid, key_lock=key_lock, paper=paper)
