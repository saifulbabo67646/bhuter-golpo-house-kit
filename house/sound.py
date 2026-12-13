"""sound.py - the synthesised sound kit: ambience, SFX, music beds, voice FX, mixer, mastering.

Everything is made from NumPy/SciPy maths - no samples, no instruments recorded, and every
tune is generated from a seed (random-walk motifs in folk-flavoured scales), so nothing quotes
an existing melody.

    AMBIENCE[name](dur, seed=0, **kw) -> float32 stereo (int(dur * SR), 2)   continuous beds
    SFX[name](seed=0, **kw)           -> float32 stereo one-shot, tail included
    MUSIC[name](dur, seed=0, **kw)    -> float32 stereo (int(dur * SR), 2)
    voice_fx(mono, kind)              -> mono float32 (room / ghost / radio / outdoor / narrator)
    Mixer(duration)                   .voice() .amb() .music() .sfx() .mixdown(duck_db=-10)
    master(stereo, path, lufs=-16, tp=-1) -> {'I', 'TP', 'LRA'}   (verified with ffmpeg ebur128)

Levels: every generator is calibrated so that gain_db=0 sits right in a mix whose speech was levelled
by voice.normalise (active speech at -15 dBFS K-weighted RMS, peaks around 0.7; such a line measures
about -14 LUFS): night/room ambience lands 10-17 LU under the speech, music and the radio 3-8 LU under
it, stings peak at -6 dBFS.  The docstrings give the nominal level: RMS for beds, peak for one-shots.
Quiet one-shots (steps -16, cloth -20, owl -20, dogs -24 dBFS peak) are background colour at 0 dB; when
the picture is about them (a walk-in, an owl that makes someone look up) give them +3..+8 dB and keep
them clear of speech - under a line they are ducked and masked.
Auditioned with an audio model (blind and A/B reels, the demo mix): speech, steps, match, creak, bells,
riser + sting, drone, night/room beds, radio and the plucked music read as intended; dog_far,
gasp_breath and conch are the weak ones - keep them low and in the background.
Memory: beds are rendered in 10-second blocks with stateful filters (no seams, no whole-episode
float64 temporaries); the Mixer owns three full-length stereo float32 buses and nothing more.
"""
from __future__ import annotations

import math
import re
import subprocess
import wave
import zlib
from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

SR = 48000
BLOCK = 10 * SR                  # bed rendering block (samples)
MATCH_FLARE_AT = 0.20            # seconds into SFX['match_strike'] at which the head flares

# ================================================================== small helpers

def db(x):
    """Decibels -> linear gain."""
    return 10.0 ** (x / 20.0)


def clamp01(v):
    return min(1.0, max(0.0, float(v)))


def _rng(seed, salt):
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, zlib.crc32(salt.encode())])


def _t(dur):
    return np.arange(int(dur * SR)) / SR


@lru_cache(maxsize=256)
def _sos(kind, f1, f2=0.0, order=2):
    ny = SR / 2
    if kind == 'lp':
        return signal.butter(order, f1 / ny, 'low', output='sos')
    if kind == 'hp':
        return signal.butter(order, f1 / ny, 'high', output='sos')
    return signal.butter(order, [f1 / ny, min(f2, ny * 0.98) / ny], 'band', output='sos')


def lp(x, fc, order=2):
    return signal.sosfilt(_sos('lp', fc, 0.0, order), x, axis=0).astype(np.float32)


def hp(x, fc, order=2):
    return signal.sosfilt(_sos('hp', fc, 0.0, order), x, axis=0).astype(np.float32)


def bp(x, f1, f2, order=2):
    return signal.sosfilt(_sos('bp', f1, f2, order), x, axis=0).astype(np.float32)


def _reson(x, f, q):
    """Single resonance (peaking band-pass, unity gain at f)."""
    b, a = signal.iirpeak(f / (SR / 2), q)
    return signal.lfilter(b, a, x, axis=0)


def _pan(mono, pan=0.0):
    """Mono -> stereo, equal power; pan -1 (left) .. +1 (right)."""
    a = (float(np.clip(pan, -1, 1)) + 1) * math.pi / 4
    return np.stack([mono * math.cos(a), mono * math.sin(a)], axis=1).astype(np.float32)


def _peak(x, dbfs):
    """Scale a one-shot so that its peak sits at dbfs."""
    return (x * (db(dbfs) / (np.abs(x).max() + 1e-12))).astype(np.float32)


def _edges(x, a=0.004, r=0.02):
    """Short fade in / out in place (click safety for one-shots)."""
    na, nr = min(int(a * SR), len(x) // 2), min(int(r * SR), len(x) // 2)
    if na:
        x[:na] *= np.linspace(0, 1, na).reshape((-1,) + (1,) * (x.ndim - 1))
    if nr:
        x[-nr:] *= np.linspace(1, 0, nr).reshape((-1,) + (1,) * (x.ndim - 1))
    return x


def _place(buf, t, x, gain=1.0, pan=None):
    """Add a mono or stereo sound into a stereo buffer at time t (clipped at the ends)."""
    if x.ndim == 1:
        x = _pan(x, pan or 0.0)
    elif pan:
        x = x * np.array([min(1.0, 1 - pan), min(1.0, 1 + pan)], np.float32)
    i = int(round(t * SR))
    if i < 0:
        x, i = x[-i:], 0
    m = min(len(x), len(buf) - i)
    for k in range(0, max(m, 0), BLOCK):                     # in blocks: no bed-sized temporary
        j = min(m, k + BLOCK)
        buf[i + k:i + j] += x[k:j] * np.float32(gain)


def _fit(x, n):
    """Trim or zero-pad to exactly n rows."""
    if len(x) >= n:
        return x[:n]
    out = np.zeros((n,) + x.shape[1:], np.float32)
    out[:len(x)] = x
    return out


class _Noise:
    """Endless filtered noise at unit RMS: take(n) continues where the last call stopped,
    so beds rendered block by block have no seams."""

    def __init__(self, rng, sos=None, ch=2):
        self.rng, self.sos, self.ch = rng, sos, ch
        self.norm = 1.0
        if sos is not None:
            imp = np.zeros(1 << 15)
            imp[0] = 1
            self.norm = 1.0 / math.sqrt(float((signal.sosfilt(sos, imp) ** 2).sum()))
            self.zi = np.zeros((sos.shape[0], 2, ch))

    def take(self, n):
        x = self.rng.standard_normal((n, self.ch), dtype=np.float32)
        if self.sos is not None:
            x, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return (x * self.norm).astype(np.float32)


class _Filt:
    """A filter that keeps its state between blocks."""

    def __init__(self, sos, ch=1):
        self.sos = sos
        self.zi = np.zeros((sos.shape[0], 2, ch))

    def run(self, x):
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


def _ctl(rng, dur, rate, lo=0.0, hi=1.0):
    """Random smooth control curve: returns f(t seconds array) -> values in lo..hi."""
    m = int(dur * rate) + 4
    v = rng.uniform(lo, hi, m)

    def f(t):
        x = np.clip(np.asarray(t) * rate, 0, m - 1.001)
        i = np.floor(x).astype(np.int64)
        u = x - i
        u = u * u * (3 - 2 * u)
        return v[i] * (1 - u) + v[i + 1] * u
    return f


def _blocks(dur, render):
    """Render a bed block by block: render(t) gets absolute times (float64 seconds) and returns (m, 2)."""
    n = int(dur * SR)
    out = np.empty((n, 2), np.float32)
    for i in range(0, n, BLOCK):
        m = min(BLOCK, n - i)
        out[i:i + m] = render((i + np.arange(m)) / SR)
    return out


def _filt_blocks(x, sos):
    """Filter a long (n, ch) float32 array in place, block by block with carried state."""
    zi = np.zeros((sos.shape[0], 2, x.shape[1]))
    for i in range(0, len(x), BLOCK):
        y, zi = signal.sosfilt(sos, x[i:i + BLOCK], axis=0, zi=zi)
        x[i:i + BLOCK] = y
    return x

# ================================================================== reverb

@lru_cache(maxsize=32)
def _ir(rt60, bright, seed):
    """Synthetic stereo impulse response: decaying noise whose top end dies faster; unit energy."""
    n = int((rt60 * 1.15 + 0.05) * SR)
    t = np.arange(n) / SR
    ir = _rng(seed, 'ir').standard_normal((n, 2)) * np.exp(-6.91 * t / rt60)[:, None]
    dark = lp(ir, 900 + 5000 * bright)
    w = np.clip(t / (rt60 * 0.45), 0, 1)[:, None] * (1 - 0.6 * bright)
    ir = ir * (1 - w) + dark * w
    k = int(0.006 * SR)
    ir[:k] *= np.linspace(0.2, 1, k)[:, None]
    ir /= np.sqrt((ir ** 2).sum(0))[None, :]
    return ir.astype(np.float32)


def reverb(x, rt60=1.5, wet=0.3, predelay=0.02, bright=0.5, seed=0, dry=1.0):
    """dry*x + wet*tail.  x mono (n,) or stereo (n, 2) -> stereo (n + tail, 2)."""
    ir = _ir(round(float(rt60), 3), round(float(bright), 3), seed)
    xs = x if x.ndim == 2 else np.stack([x, x], 1)
    pd = int(predelay * SR)
    out = np.zeros((len(xs) + len(ir) + pd, 2), np.float32)
    out[:len(xs)] = xs * np.float32(dry)
    for c in (0, 1):
        out[pd:pd + len(xs) + len(ir) - 1, c] += wet * signal.oaconvolve(xs[:, c], ir[:, c]).astype(np.float32)
    return out

# ================================================================== tone generators shared by several sounds

def _plink(rng, f0=None, level=1.0):
    """Water drop / bubble: a short rising sine chirp."""
    f0 = rng.uniform(900, 2400) if f0 is None else f0
    t = _t(rng.uniform(0.035, 0.09))
    ph = 2 * np.pi * f0 * (t + rng.uniform(1.5, 5.0) * t * t)
    return (np.sin(ph) * np.exp(-t * rng.uniform(45, 100)) * np.minimum(1, t / 0.002) * level).astype(np.float32)


def _bird(rng):
    """A sparrow-like phrase: 2-6 quick FM chirps."""
    k = int(rng.integers(2, 7))
    f0 = rng.uniform(3000, 5200)
    gap = rng.uniform(0.07, 0.13)
    out = np.zeros(int((k * gap + 0.12) * SR), np.float32)
    for i in range(k):
        t = _t(rng.uniform(0.035, 0.075))
        u = t / t[-1]
        f = f0 * (1 + rng.uniform(-0.25, 0.35) * u + 0.08 * np.sin(np.pi * u * rng.uniform(1, 3)))
        c = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * u) ** 2 * rng.uniform(0.5, 1.0)
        j = int(i * gap * SR)
        out[j:j + len(c)] += c.astype(np.float32)
    return out


def _dove(rng):
    """Spotted-dove coo: three soft low notes with tremolo."""
    out = np.zeros(int(1.5 * SR), np.float32)
    f0 = rng.uniform(430, 520)
    for start, length, k in ((0.0, 0.22, 1.0), (0.3, 0.42, 1.06), (0.85, 0.3, 0.97)):
        t = _t(length)
        u = t / length
        c = np.sin(2 * np.pi * f0 * k * t * (1 - 0.03 * u)) * np.sin(np.pi * u) ** 1.3 * (0.8 + 0.2 * np.sin(2 * np.pi * 22 * t))
        j = int(start * SR)
        out[j:j + len(c)] += c.astype(np.float32)
    return out


def _frog(rng):
    """A pond frog call: a pulsed, damped resonance ('wraak'), 2-4 calls."""
    calls = int(rng.integers(2, 5))
    f = rng.uniform(650, 1050)
    rate = rng.uniform(26, 36)
    gap = rng.uniform(0.42, 0.6)
    out = np.zeros(int((calls * gap + 0.3) * SR), np.float32)
    for c in range(calls):
        t = _t(rng.uniform(0.22, 0.38))
        u = (t * rate) % 1.0
        pulses = np.sin(2 * np.pi * f * u / rate) * np.exp(-u * 5.5)
        call = pulses * np.sin(np.pi * t / (t[-1] + 1e-3)) ** 0.7 * (1 + 0.3 * np.sin(2 * np.pi * f * 1.9 * t))
        j = int(c * gap * SR)
        out[j:j + len(call)] += call.astype(np.float32)
    return lp(out, 2600)


def _tick(rng, low=False):
    """One escapement tick of a wooden wall clock."""
    t = _t(0.09)
    click = rng.standard_normal(len(t)) * np.exp(-t * 700)
    k = 0.8 if low else 1.0
    body = _reson(click, 2150 * k, 9) + 0.7 * _reson(click, 3600 * k, 12)
    wood = np.sin(2 * np.pi * 410 * k * t) * np.exp(-t * 60) * 0.35
    return _edges((body * 0.6 + wood).astype(np.float32), 0.0005, 0.01)


def _deg(scale, d):
    """Scale degree (may run over several octaves) -> frequency ratio."""
    return scale[d % len(scale)] * 2.0 ** (d // len(scale))


def _melody(rng, bars, beats=4, density=0.78, span=(0, 8), rest_every=4):
    """An original tune as [(beat, degree, length_beats)]: a two-bar motif A from a random walk,
    a varied repeat that resolves, a higher answering motif B, and A again - then new variations."""
    half = beats * 2

    def motif(start):
        notes, d, b = [], start, 0.0
        while b < half - 1e-6:
            ln = min(float(rng.choice([0.5, 0.5, 1.0, 1.0, 1.5, 2.0])), half - b)
            if rng.random() < density or b == 0.0:
                notes.append((b, d, ln))
            d = int(np.clip(d + rng.choice([-2, -1, -1, 0, 1, 1, 2]), span[0], span[1]))
            b += ln
        return notes

    def vary(m, resolve, shift=0):
        m = [(b, int(np.clip(d + shift, span[0], span[1])), ln) for b, d, ln in m]
        if resolve is not None:
            b, _, ln = m[-1]
            m[-1] = (b, resolve, ln)
        return m

    a_, b_ = motif(int(rng.integers(1, 4))), motif(int(rng.integers(4, 7)))
    seq, bar, phrase = [], 0, 0
    while bar < bars:
        shift = 0 if phrase % 2 == 0 else int(rng.choice([-1, 1, 2]))
        for k, (m, res) in enumerate(((a_, None), (a_, 4), (b_, None), (a_, 0))):
            if bar >= bars:
                break
            mm = vary(m, res, shift if k != 3 else 0)
            if k == 3 and rest_every:                      # let the last bar of the phrase ring
                mm = [x for x in mm if x[0] < beats] or mm[:1]
            seq += [(bar * beats + b, d, ln) for b, d, ln in mm]
            bar += 2
        phrase += 1
    return seq


@lru_cache(maxsize=512)
def _pluck_cached(cents, dur_ms, variant, bright_pc):
    """Karplus-Strong plucked string (dotara / ektara flavour), retuned to the exact pitch."""
    freq = 440.0 * 2 ** (cents / 1200.0)
    rng = _rng(variant, 'pluck%d' % cents)
    n = max(2, int(SR / freq))
    nper = int(dur_ms / 1000 * SR / n) + 2
    buf = rng.uniform(-1, 1, n)
    b = bright_pc / 100
    buf = b * buf + (1 - b) * (buf + np.roll(buf, 1) + np.roll(buf, 2) + np.roll(buf, 3)) / 4
    buf -= buf.mean()
    out = np.empty(nper * n)
    for i in range(nper):
        out[i * n:(i + 1) * n] = buf
        buf = 0.4985 * (buf + np.roll(buf, 1))
    speed = freq / (SR / (n + 0.5))                        # the averaging loop adds half a sample
    m = int(dur_ms / 1000 * SR)
    y = np.interp(np.arange(m) * speed, np.arange(len(out)), out, right=0.0)
    y *= np.minimum(1, np.arange(m) / (0.0015 * SR))
    y[-int(0.03 * SR):] *= np.linspace(1, 0, int(0.03 * SR))
    y /= 3.2 * np.sqrt((y[:int(0.15 * SR)] ** 2).mean()) + 1e-9      # level by the body of the note, not the pick click
    return np.tanh(y).astype(np.float32)


def _pluck(freq, dur, rng, bright=0.55):
    cents = int(round(1200 * math.log2(freq / 440.0)))
    return _pluck_cached(cents, int(round(dur * 20)) * 50, int(rng.integers(0, 3)), int(bright * 100))

# ================================================================== AMBIENCE

def _crickets_r(seed, density=1.0, gain=1.0):
    """Block renderer of the cricket chorus (shared by the beds that contain crickets).  Every insect keeps
    its own wavering tempo, sings chirps of uneven loudness, falls silent at irregular moments and drifts a
    little in pitch; one or two are near, the rest far - so the bed never sounds like a loop."""
    rng = _rng(seed, 'crickets')
    ps = [dict(fc=rng.uniform(3600, 5400), period=rng.uniform(0.5, 1.25), pulses=int(rng.integers(2, 6)),
               prate=rng.uniform(26, 42), gain=rng.uniform(0.3, 1.0) ** 2.2 + 0.08, phase=rng.uniform(0, 1.1),
               a=(rng.uniform(-0.9, 0.9) + 1) * math.pi / 4, gper=(rng.uniform(5, 11), rng.uniform(13, 29)), gph=rng.uniform(0, 6.28, 2),
               wper=(rng.uniform(2.3, 4.1), rng.uniform(6.5, 11.0)), wph=rng.uniform(0, 6.28, 2), wob=rng.uniform(0.25, 0.6),
               salt=rng.uniform(0.2, 0.9))
          for _ in range(max(2, int(round(7 * density))))]

    def render(t):
        o = np.zeros((len(t), 2), np.float32)
        for p in ps:
            # the insect's own clock runs fast and slow (two slow incommensurate wobbles)
            tw = t + p['phase'] + p['wob'] * p['period'] * (np.sin(2 * np.pi * t / p['wper'][0] + p['wph'][0])
                                                            + 0.6 * np.sin(2 * np.pi * t / p['wper'][1] + p['wph'][1]))
            n_chirp = np.floor(tw / p['period'])
            x = (tw - n_chirp * p['period']) * p['prate']
            within = x % 1.0
            e = np.where((x < p['pulses']) & (within < 0.55), np.sin(np.pi * within / 0.55) ** 2, 0.0)
            loud = 0.55 + 0.45 * np.sin(n_chirp * (2.399963 + p['salt']))                     # every chirp its own loudness
            g1 = np.sin(2 * np.pi * t / p['gper'][0] + p['gph'][0])
            g2 = np.sin(2 * np.pi * t / p['gper'][1] + p['gph'][1])
            gate = np.clip(2.5 * (g1 + 0.8 * g2 + 0.55), 0, 1)                                # pauses of uneven length
            fc = p['fc'] * (1 + 0.012 * np.sin(2 * np.pi * t / p['wper'][1] + p['gph'][0]))
            s = (np.sin(2 * np.pi * fc * t + 0.3 * np.sin(2 * np.pi * p['prate'] * t)) * e * loud * gate * p['gain']).astype(np.float32)
            o[:, 0] += s * math.cos(p['a'])
            o[:, 1] += s * math.sin(p['a'])
        return o * np.float32(0.13 * gain)
    return render


def crickets(dur, seed=0, density=1.0):
    """Night crickets: several individuals, pulsed 4-5 kHz chirps, spread in stereo.
    ~-37 dBFS RMS (peaks -15; sounds louder than it meters)."""
    return _blocks(dur, _crickets_r(seed, density))


_WIND_BANDS = (140.0, 230.0, 380.0, 620.0, 1000.0, 1650.0)


def _wind_r(dur, seed, strength=0.5, gain=1.0):
    """Block renderer of the wind (shared by the beds that contain wind)."""
    rng = _rng(seed, 'wind')
    body = _Noise(rng, _sos('bp', 70.0, 260.0, 1))
    bands = [_Noise(rng, _sos('bp', f / 1.25, f * 1.25, 1)) for f in _WIND_BANDS]
    gust, centre, bal = _ctl(rng, dur, 0.45, 0.2, 1.0), _ctl(rng, dur, 0.3), _ctl(rng, dur, 0.2, -0.3, 0.3)
    top = math.log((500 + 900 * strength) / 220)

    def render(t):
        g = gust(t) ** 1.5
        c = 220 * np.exp(centre(t) * top)
        o = body.take(len(t)) * (0.4 * (0.4 + 0.6 * g))[:, None].astype(np.float32)
        for f, nz in zip(_WIND_BANDS, bands):
            w = np.exp(-np.log(f / c) ** 2 / (2 * 0.45 ** 2)) * g
            o += nz.take(len(t)) * (1.3 * w)[:, None].astype(np.float32)
        b = bal(t)
        o[:, 0] *= (1 - b)
        o[:, 1] *= (1 + b)
        return o * np.float32(0.052 * (0.3 + 1.4 * strength) * gain)
    return render


def wind(dur, seed=0, strength=0.5):
    """Cold gusting wind: low body + a resonant band that wanders (the howl).
    strength 0..1; ~-30 dBFS RMS at 0.25, ~-26 at 0.5, ~-21 at 1.0."""
    return _blocks(dur, _wind_r(dur, seed, strength))


def night(dur, seed=0, owl=True, dogs=True):
    """Village winter night outdoors: crickets, light cold wind, a rare owl, dogs far off.  ~-31 dBFS RMS."""
    rng = _rng(seed, 'night')
    cr, wi = _crickets_r(seed, gain=0.7), _wind_r(dur, seed + 1, 0.15)
    out = _blocks(dur, lambda t: cr(t) + wi(t))
    t = rng.uniform(5, 16)
    while owl and t < dur - 2:
        _place(out, t, SFX['owl'](seed=int(rng.integers(1 << 20))), 0.8, rng.uniform(-0.6, 0.6))
        t += rng.uniform(18, 40)
    t = rng.uniform(9, 26)
    while dogs and t < dur - 2:
        _place(out, t, SFX['dog_far'](seed=int(rng.integers(1 << 20))), 0.9, rng.uniform(-0.7, 0.7))
        t += rng.uniform(22, 50)
    return out


def room_night(dur, seed=0):
    """Quiet indoor night tone: low room rumble, crickets and wind faint through the walls.  ~-35 dBFS RMS."""
    rng = _rng(seed, 'room')
    rumble = _Noise(rng, _sos('bp', 45.0, 170.0, 1))
    air = _Noise(rng, _sos('bp', 300.0, 2500.0, 1))
    cr, wi = _crickets_r(seed, 0.6, 0.17), _wind_r(dur, seed + 1, 0.15, 0.22)
    return _blocks(dur, lambda t: rumble.take(len(t)) * 0.016 + air.take(len(t)) * 0.0035 + cr(t) + wi(t))


def day_village(dur, seed=0, hens=False):
    """Soft winter daytime: light air, sparrows, a dove, a far crow, distant wood-chopping.  ~-32 dBFS RMS.
    hens=True adds a few hens clucking about the yard (the default is the bed without them)."""
    rng = _rng(seed, 'day')
    air = _Noise(rng, _sos('bp', 90.0, 650.0, 1))
    leaf = _Noise(rng, _sos('bp', 2200.0, 6500.0, 1))
    sway = _ctl(rng, dur, 0.3, 0.3, 1.0)
    out = _blocks(dur, lambda t: air.take(len(t)) * 0.013 + leaf.take(len(t)) * (0.007 * sway(t))[:, None].astype(np.float32))
    t = rng.uniform(0.2, 1.0)
    while t < dur:
        _place(out, t, _bird(rng), rng.uniform(0.04, 0.14), rng.uniform(-0.9, 0.9))
        t += rng.uniform(0.5, 2.4)
    t = rng.uniform(1.5, 6)
    while t < dur - 1.5:
        _place(out, t, _dove(rng), rng.uniform(0.05, 0.09), rng.uniform(-0.6, 0.6))
        t += rng.uniform(8, 16)
    t = rng.uniform(6, 16)
    while t < dur - 1:                                       # far crow: 2-3 harsh caws
        f0, pan = rng.uniform(480, 560), rng.uniform(-0.8, 0.8)
        for k in range(int(rng.integers(2, 4))):
            tt = _t(0.24)
            saw = 2 * ((np.cumsum(f0 * (1 - 0.12 * tt / 0.24)) / SR) % 1) - 1
            caw = _reson(saw + 0.5 * rng.standard_normal(len(tt)), 1500, 3) * np.sin(np.pi * tt / 0.24) ** 0.6
            _place(out, t + k * 0.36, lp(caw, 2600), 0.012, pan)
        t += rng.uniform(14, 30)
    t = rng.uniform(3, 12)
    while t < dur - 3:                                       # someone chopping wood, far away
        pan = rng.uniform(-0.8, 0.8)
        for k in range(int(rng.integers(3, 7))):
            tt = _t(0.18)
            thock = (np.sin(2 * np.pi * 230 * tt) * np.exp(-tt * 45) + bp(rng.standard_normal(len(tt)), 400, 1800) * np.exp(-tt * 70))
            _place(out, t + k * rng.uniform(0.75, 0.9), thock.astype(np.float32), 0.03, pan)
        t += rng.uniform(15, 30)
    if hens:                                                 # their own random stream: the rest of the bed is unchanged
        hr = _rng(seed, 'hens')
        t = hr.uniform(1.0, 4.0)
        while t < dur - 1.5:
            _place(out, t, _hen(hr), hr.uniform(0.12, 0.26), hr.uniform(-0.7, 0.7))
            t += hr.uniform(3.0, 8.0)
    out *= np.float32(1.45)
    return out


def pond(dur, seed=0, frogs=True):
    """Pond edge at night: water lapping on the ghat, bubbles, frogs, insects.  ~-31 dBFS RMS."""
    rng = _rng(seed, 'pond')
    water = _Noise(rng, _sos('bp', 260.0, 1500.0, 1))
    hiss = _Noise(rng, _sos('bp', 1800.0, 5000.0, 1))
    p1, p2 = rng.uniform(0, 6.28, 2)
    drift = _ctl(rng, dur, 0.2, 0.6, 1.0)
    cr = _crickets_r(seed + 3, 0.6, 0.3)

    def render(t):
        e = (0.5 + 0.5 * np.sin(2 * np.pi * t / 2.1 + p1)) ** 3 + 0.6 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 3.3 + p2)) ** 4
        e = (e * drift(t)).astype(np.float32)[:, None]
        return water.take(len(t)) * (0.055 * e + 0.009) + hiss.take(len(t)) * (0.018 * e * e) + cr(t)
    out = _blocks(dur, render)
    t = rng.uniform(0.1, 0.6)
    while t < dur:
        _place(out, t, _plink(rng), rng.uniform(0.015, 0.07), rng.uniform(-0.8, 0.8))
        t += rng.exponential(0.45)
    t = rng.uniform(1, 4)
    while frogs and t < dur - 1:
        _place(out, t, _frog(rng), rng.uniform(0.045, 0.1), rng.uniform(-0.9, 0.9))
        t += rng.uniform(2.5, 7)
    out *= np.float32(0.65)
    return out


def clock_tick(dur, seed=0, rate=1.0):
    """Wall-clock tick ... tock (rate = ticks per second).  Ticks peak ~-23 dBFS."""
    rng = _rng(seed, 'clock')
    out = np.zeros((int(dur * SR), 2), np.float32)
    tick, tock = _tick(rng), _tick(rng, low=True)
    for k in range(int(dur * rate) + 1):
        _place(out, k / rate + 0.05, tock if k % 2 else tick, 0.2 if k % 2 else 0.24, 0.1)
    return out


def lantern_hiss(dur, seed=0):
    """Hurricane-lantern burner: a soft breathy hiss that flutters with the flame, and the odd sputter.
    ~-40 dBFS RMS."""
    rng = _rng(seed, 'hiss')
    nz = _Noise(rng, _sos('bp', 1500.0, 5500.0, 1))
    low = _Noise(rng, _sos('bp', 180.0, 600.0, 1))
    flut, slow = _ctl(rng, dur, 9.0, 0.45, 1.0), _ctl(rng, dur, 0.8, 0.6, 1.0)
    out = _blocks(dur, lambda t: (nz.take(len(t)) * 0.0125 + low.take(len(t)) * 0.004) * (flut(t) * slow(t))[:, None].astype(np.float32))
    t = rng.uniform(2, 6)
    while t < dur - 0.3:
        tt = _t(0.12)
        _place(out, t, bp(rng.standard_normal(len(tt)) * np.exp(-tt * 30), 1500, 7000), 0.02, 0.0)
        t += rng.uniform(4, 11)
    return out


def rain(dur, seed=0, heavy=0.5):
    """Steady village rain: a broad hiss on leaves and the yard, a low patter on a tin roof and single
    drips; heavy 0..1.  ~-34 dBFS RMS at heavy=0.5."""
    rng = _rng(seed, 'rain')
    hiss = _Noise(rng, _sos('bp', 900.0, 7000.0, 1))
    pat = _Noise(rng, _sos('bp', 250.0, 1400.0, 1))
    swell = _ctl(rng, dur, 0.15, 0.75, 1.0)
    g = 0.5 + heavy
    out = _blocks(dur, lambda t: (hiss.take(len(t)) * 0.022 + pat.take(len(t)) * 0.012) * (g * swell(t))[:, None].astype(np.float32))
    t = rng.uniform(0.1, 0.5)
    while t < dur - 0.1:
        tt = _t(0.05)
        _place(out, t, bp(rng.standard_normal(len(tt)) * np.exp(-tt * 90), 1800, 6000), 0.03 * rng.uniform(0.3, 1.0), rng.uniform(-0.7, 0.7))
        t += rng.uniform(0.04, 0.3) / g
    return out


DRONE_GAIN = 0.55      # calibrates the rumble to the documented levels


def drone(dur, seed=0, intensity=0.5):
    """Dread drone.  Steady low sine tones read as a mains hum however they are tuned, so the body of this
    drone is *rumble*: narrow bands of noise around A1 Eb2 Ab2 D3 (tritones, no common fundamental) whose
    level wanders by itself like far thunder, each swelling and sinking on its own, the bottom throbbing
    like slow breathing, under a wider band of rumble (140-420 Hz) that small speakers still play; only a
    faint pair of beating tones underneath gives it a pitch.
    intensity 0..1 adds level, upper bands, a stronger throb and the unnatural part: thin wavering 'voices'
    a semitone apart (narrow noise bands near 470 / 495 / 940 / 1400 / 1480 Hz) that keep the dread audible
    on small speakers.  ~-29 dBFS RMS at 0.3, ~-25 at 0.6, ~-22 at 1.0."""
    rng = _rng(seed, 'drone')
    bands = [(_Noise(rng, _sos('bp', f * 0.95, f * 1.05, 1)), a, _ctl(rng, dur, r, 0.12, 1.0), f < 100)
             for f, a, r in ((55.0, 1.0, 0.16), (77.8, 0.62, 0.21), (103.8, 0.6, 0.13), (146.8, 0.36 * (0.4 + intensity), 0.19),
                             (207.7, 0.34 * intensity, 0.23), (311.6, 0.16 * intensity ** 2, 0.27))]
    tones = [(55.0, 0.16), (55.6, 0.12), (77.8, 0.06)]
    ph = rng.uniform(0, 6.28, (len(tones), 2))
    air = _Noise(rng, _sos('lp', 130.0, 0.0, 2))
    body = _Noise(rng, _sos('bp', 140.0, 420.0, 1))               # the part of the rumble small speakers still play
    body_sw = _ctl(rng, dur, 0.17, 0.2, 1.0)
    voices = [(_Noise(rng, _sos('bp', f * 0.975, f * 1.025, 1)), g, _ctl(rng, dur, 0.2, 0.1, 1.0))
              for f, g in ((466.2, 0.62), (493.9, 0.52), (932.3, 0.22), (1396.9, 0.1), (1480.0, 0.09))]
    bph, tph = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    throb_hz = rng.uniform(0.42, 0.52)

    def render(t):
        o = air.take(len(t)) * 0.12
        o += body.take(len(t)) * ((0.3 + 0.5 * intensity) * body_sw(t) ** 1.5)[:, None].astype(np.float32)
        throb = 1.0 + (0.2 + 0.5 * intensity) * (np.maximum(0, np.sin(2 * np.pi * throb_hz * t + tph)) ** 3 - 0.3)
        for nzb, a, sw, low in bands:
            g = a * 0.8 * sw(t) ** 1.3
            o += nzb.take(len(t)) * (g * throb if low else g)[:, None].astype(np.float32)
        for k, (f, a) in enumerate(tones):
            sgl = np.sin(2 * np.pi * f * t + ph[k, 0] + 2.0 * np.sin(2 * np.pi * t / (9.0 + 4 * k) + ph[k, 1])) * a * throb
            o += sgl[:, None].astype(np.float32)
        for nzv, g, sw in voices:
            o += nzv.take(len(t)) * (g * 0.6 * math.sqrt(intensity / 0.6) * sw(t) ** 1.5)[:, None].astype(np.float32)
        breath = 1.0 + 0.3 * np.sin(2 * np.pi * t / 7.3 + bph)
        return o * (DRONE_GAIN * (0.058 + 0.12 * intensity) * breath)[:, None].astype(np.float32)
    return _blocks(dur, render)


def sub(dur, seed=0):
    """Sub-bass rumble you feel more than hear (33-50 Hz).  ~-25 dBFS RMS."""
    rng = _rng(seed, 'sub')
    nz = _Noise(rng, _sos('lp', 55.0, 0.0, 4))
    ph = rng.uniform(0, 6.28, 3)
    swell = [_ctl(rng, dur, 0.25, 0.3, 1.0) for _ in range(3)]

    def render(t):
        s = sum(np.sin(2 * np.pi * f * t + ph[k]) * swell[k](t) for k, f in enumerate((33.0, 41.2, 49.5)))
        return nz.take(len(t)) * 0.035 + (s * 0.052).astype(np.float32)[:, None]
    return _blocks(dur, render)


def radio(dur, seed=0):
    """A transistor radio playing an (original, generated) film-song-like tune: reedy lead, hand-drum
    pattern, squeezed through a tinny AM band with static, fading and a faint whistle.  ~-22 dBFS RMS."""
    rng = _rng(seed, 'radio')
    n = int(dur * SR)
    beat = 60 / 104.0
    scale = (1, 9 / 8, 5 / 4, 4 / 3, 3 / 2, 5 / 3, 16 / 9)
    dry = np.zeros((n + SR, 1), np.float32)
    for b, d, ln in _melody(rng, int(dur / (beat * 4)) + 2, density=0.88, span=(0, 9), rest_every=0):
        i = int(b * beat * SR)
        if i >= n:
            break
        t = _t(ln * beat * 0.95 + 0.05)
        f = 330 * _deg(scale, d) * (1 + 0.004 * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(f) / SR
        tone = (np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph) + 0.12 * np.sin(4 * ph))
        tone *= np.minimum(1, t / 0.03) * np.exp(-t * 1.1) * np.minimum(1, (t[-1] - t) / 0.04)
        dry[i:i + len(t), 0] += (tone * 0.5).astype(np.float32)[:n + SR - i]
    td = _t(0.3)
    dha = np.sin(2 * np.pi * (95 * td - 40 * td * td)) * np.exp(-td * 13)
    na = np.sin(2 * np.pi * 390 * td) * np.exp(-td * 32) + 0.4 * rng.standard_normal(len(td)) * np.exp(-td * 200)
    for k in range(int(dur / (beat / 2)) + 1):
        hit = (dha, None, na, na, dha, dha, na, None)[k % 8]
        i = int(k * beat / 2 * SR)
        if hit is not None and i < n:
            dry[i:i + len(td), 0] += (hit * 0.45).astype(np.float32)[:n + SR - i]
    dry = _filt_blocks(dry[:n], _sos('bp', 380.0, 3100.0, 2))
    static = _Noise(rng, _sos('bp', 1500.0, 5200.0, 1))
    fade = _ctl(rng, dur, 0.15, 0.6, 1.0)
    whistle = _ctl(rng, dur, 0.1, 2700, 3100)
    speaker = _Filt(_sos('hp', 420.0, 0.0, 3))            # the 2-inch speaker: nothing below ~400 Hz survives

    def render(t):
        i = int(round(t[0] * SR))
        x = speaker.run(np.tanh(2.4 * dry[i:i + len(t), 0] * fade(t))[:, None])[:, 0]
        x = x + 0.012 * np.sin(2 * np.pi * np.cumsum(whistle(t)) / SR)
        o = static.take(len(t)) * 0.03
        o[:, 0] += (x * 0.8).astype(np.float32)           # small speaker: almost mono
        o[:, 1] += x.astype(np.float32)
        return o * 0.23
    return _blocks(dur, render)


def fire(dur, seed=0):
    """Clay-oven fire: soft roar and irregular crackles.  ~-31 dBFS RMS."""
    rng = _rng(seed, 'fire')
    roar = _Noise(rng, _sos('bp', 90.0, 700.0, 1))
    breath = _ctl(rng, dur, 2.0, 0.5, 1.0)
    out = _blocks(dur, lambda t: roar.take(len(t)) * (0.035 * breath(t))[:, None].astype(np.float32))
    t = 0.0
    while t < dur:
        tt = _t(rng.uniform(0.004, 0.03))
        pop = rng.standard_normal(len(tt)) * np.exp(-tt * rng.uniform(150, 600))
        _place(out, t, hp(pop, rng.uniform(800, 3000)), rng.uniform(0.01, 0.12) ** 1.3 * 2.2, rng.uniform(-0.5, 0.5))
        t += rng.exponential(0.11)
    return out


def train_far(dur, seed=0):
    """A train passing far away across the fields: low rumble with a wheel rhythm and one horn.  ~-30 dBFS RMS."""
    rng = _rng(seed, 'train')
    nz = _Noise(rng, _sos('bp', 60.0, 420.0, 1))

    def render(t):
        clack = (np.exp(-((t * 2.9) % 1.0) * 9) + 0.7 * np.exp(-((t * 2.9 + 0.22) % 1.0) * 9))
        swell = np.sin(np.pi * np.clip(t / max(dur, 1e-3), 0, 1)) ** 1.5
        return nz.take(len(t)) * (0.095 * swell * (0.35 + 0.65 * clack))[:, None].astype(np.float32)
    out = _blocks(dur, render)
    th = _t(min(1.8, dur * 0.4))
    horn = (np.sin(2 * np.pi * 311 * th) + np.sin(2 * np.pi * 370 * th) + 0.4 * np.sin(2 * np.pi * 622 * th)) * np.sin(np.pi * th / (th[-1] + 1e-3)) ** 0.4
    _place(out, dur * 0.3, reverb(lp(horn, 1200), 2.0, 0.5, seed=3), 0.027, -0.3)
    return out


AMBIENCE = {'night': night, 'crickets': crickets, 'wind': wind, 'room_night': room_night, 'day_village': day_village,
            'pond': pond, 'clock_tick': clock_tick, 'lantern_hiss': lantern_hiss, 'drone': drone, 'sub': sub,
            'radio': radio, 'fire': fire, 'train_far': train_far}

# ================================================================== SFX (one-shots)

def sting(seed=0):
    """Hard horror hit at t=0, heavy rather than harsh: a clean sub drop (120 -> 42 Hz), a chest-level thud
    with overtones (200 -> 80 Hz), a dissonant cluster of minor seconds from 117 to 740 Hz that rings on,
    and a short slap of noise - no clipping or saturation anywhere - in a long reverb (~7 s).  About a third
    of its energy sits above 150 Hz on purpose: phone and laptop speakers play nothing below that, and a
    hit that is all sub is silent there.  Peak -6 dBFS."""
    rng = _rng(seed, 'sting')
    t = _t(4.2)
    att = np.minimum(1, t / 0.006)
    ph = 2 * np.pi * (42 * t + 78 * (1 - np.exp(-14 * t)) / 14)
    boom = (np.sin(ph) + 0.3 * np.sin(2 * ph)) * np.exp(-1.15 * t) * att
    ph2 = 2 * np.pi * (80 * t + 120 * (1 - np.exp(-10 * t)) / 10)
    punch = (np.sin(ph2) + 0.5 * np.sin(2 * ph2) + 0.25 * np.sin(3 * ph2)) * np.exp(-4.0 * t) * att
    x = np.zeros((len(t), 2))
    for k, f in enumerate((116.5, 123.5, 233.1, 246.9, 349.2, 370.0, 466.2, 493.9, 698.5, 740.0)):
        c = np.sin(2 * np.pi * f * t * (1 + 0.002 * np.sin(2 * np.pi * (3.5 + 0.6 * k) * t)) + rng.uniform(0, 6.28))
        c *= np.minimum(1, t / 0.012) * np.exp(-(0.6 + 0.12 * k) * t) * 0.55 * 0.9 ** k
        x[:, k % 2] += c
        x[:, 1 - k % 2] += 0.4 * c
    burst = bp(rng.standard_normal((len(t), 2)), 200, 3000) * (np.exp(-t * 9) * 0.45 + np.exp(-t * 70) * 0.9)[:, None]
    x += (boom * 0.55 + punch * 0.8)[:, None] + burst
    x *= np.minimum(1.0, (t[-1] - t) / 1.6)[:, None] ** 2                      # nothing is still sounding where the dry part ends
    return _peak(reverb(x.astype(np.float32), 3.2, 0.42, 0.02, 0.4, seed=1), -6)


def sting_soft(seed=0):
    """Eerie swell: a cold cluster blooms over ~1.2 s and fades (~5 s).  Peak -12 dBFS, loudest at 1.2 s."""
    rng = _rng(seed, 'soft')
    t = _t(3.6)
    env = np.where(t < 1.2, np.sin(np.pi * t / 2.4) ** 2, np.exp(-(t - 1.2) * 1.5))
    x = np.zeros((len(t), 2))
    for k, f in enumerate((311.1, 329.6, 466.2, 622.3, 659.3)):
        c = np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * (0.75 + 0.25 * np.sin(2 * np.pi * (5.5 + 0.7 * k) * t)) * env
        x[:, k % 2] += c
        x[:, 1 - k % 2] += 0.5 * c
    x += hp(rng.standard_normal((len(t), 2)), 3000) * (np.where(t < 1.2, (t / 1.2) ** 3, np.exp(-(t - 1.2) * 14)) * 0.5)[:, None]
    return _peak(reverb(x.astype(np.float32), 2.4, 0.4, 0.02, 0.5, seed=2), -12)


def riser(seed=0, dur=2.5):
    """Rising tension that ends at `dur` (put a sting or silence right there): a tight cluster of bowed-
    string-like tones (semitones apart, trembling) that slides up only a minor third while it swells, over
    a breath of air that opens up - an orchestral horror crescendo, not a synth sweep (fast wide pitch
    sweeps read as a sci-fi 'zap').  It creeps in from nothing and is loudest at the end.  Peak -9 dBFS."""
    rng = _rng(seed, 'riser')
    t = _t(dur)
    u = t / dur
    x = np.zeros((len(t), 2))
    gl = 2 ** (3.0 / 12 * u ** 1.4)                                               # up a minor third
    for k in range(9):
        f0 = 311.1 * 2 ** ((k - 4) / 12 + rng.uniform(-0.12, 0.12) / 12) * (2 if k % 3 == 2 else 1)
        vib = 1 + 0.004 * np.sin(2 * np.pi * rng.uniform(4.6, 6.4) * t + rng.uniform(0, 6.28)) * (0.3 + 0.7 * u)
        phs = 2 * np.pi * np.cumsum(f0 * gl * vib) / SR + rng.uniform(0, 6.28)
        trem = 0.7 + 0.3 * np.sin(2 * np.pi * rng.uniform(9, 13) * t + rng.uniform(0, 6.28)) * u    # the bows shake harder
        tone = (np.sin(phs) + 0.5 * np.sin(2 * phs) + 0.33 * np.sin(3 * phs) + 0.2 * np.sin(4 * phs)) * trem
        pan = 0.2 + 0.6 * k / 8
        x[:, 0] += tone * (1 - pan)
        x[:, 1] += tone * pan
    x = lp(x, 3200) * 0.2
    nz = rng.standard_normal((len(t), 2))
    x += (bp(nz, 300, 1200) * (0.5 + 0.5 * (1 - u))[:, None] + bp(nz, 1200, 3600) * (u ** 2)[:, None]) * 0.22   # the breath
    x *= (0.03 + 0.97 * u ** 1.8)[:, None]
    x = _edges(x.astype(np.float32), min(0.5, dur * 0.25), 0.09)
    return _peak(reverb(x, 1.6, 0.25, 0.01, 0.4, seed=4), -9)


def whoosh(seed=0, dur=0.6, direction=1):
    """Something passes: band of noise sweeping up and back, panning across (direction +1 = left to right).  Peak -10 dBFS."""
    rng = _rng(seed, 'whoosh')
    t = _t(dur)
    u = t / dur
    c = 350 * np.exp(np.sin(np.pi * u) * math.log(8))
    nz = rng.standard_normal(len(t))
    x = sum(bp(nz, f / 1.5, f * 1.5, 1) * np.exp(-np.log(f / c) ** 2 / 0.5) for f in (300, 600, 1200, 2400, 4800))
    x = x * np.sin(np.pi * u) ** 2
    a = (0.5 + 0.4 * direction * np.cos(np.pi * (1 - u))) * math.pi / 2
    return _peak(np.stack([x * np.cos(a), x * np.sin(a)], 1), -10)


def wet_steps(seed=0, n=4, interval=0.55):
    """Wet bare feet on a floor: a soft slap, the squelch of water pressed out and a drip after each step.
    Peak -12 dBFS."""
    rng = _rng(seed, 'wet')
    out = np.zeros((int((n * interval + 0.8) * SR), 2), np.float32)
    for k in range(n):
        t = _t(0.3)
        u = np.clip(t / 0.16, 0, 1)
        nz = rng.standard_normal(len(t))
        slap = lp(nz, 1500) * np.minimum(1, t / 0.003) * np.exp(-t * 120) * 0.9
        body = bp(nz, 180, 600) * np.minimum(1, t / 0.006) * np.exp(-t * 30) * 1.0
        # squelch: noise through a mouth-like resonance that slides upward as the sole peels off
        sq = sum(_reson(nz, f, 5) * np.exp(-((u - c) / 0.3) ** 2) for f, c in ((420, 0.0), (700, 0.5), (1150, 1.0)))
        sq *= np.sin(np.pi * np.clip((t - 0.03) / 0.17, 0, 1)) ** 1.5 * (0.6 + 0.4 * _ctl(rng, 0.3, 70.0)(t)) * 0.55
        step = (slap + body + sq) * rng.uniform(0.7, 1.0)
        t0 = k * interval + rng.uniform(-0.02, 0.02) + 0.03
        pan = 0.18 * (-1) ** k
        _place(out, t0, step.astype(np.float32), 1.0, pan)
        for _ in range(int(rng.integers(1, 3))):
            _place(out, t0 + rng.uniform(0.12, 0.32), _plink(rng, rng.uniform(1300, 2600)), rng.uniform(0.06, 0.16), pan + rng.uniform(-0.2, 0.2))
    return _peak(out, -12)


def steps(seed=0, n=4, interval=0.5):
    """Footsteps on packed earth (bare feet / sandals): a dull, soft heel, the ball of the foot a moment
    later and a faint, dull 'shff' of dust under the sole (kept low: bright grit reads as crinkling plastic).
    No two steps are alike and the pace wavers a little.
    Peak -16 dBFS."""
    rng = _rng(seed, 'steps')
    out = np.zeros((int((n * interval + 0.3) * SR), 2), np.float32)
    for k in range(n):
        t = _t(0.28)
        nz = rng.standard_normal(len(t))
        heel = lp(nz, rng.uniform(140, 230)) * np.minimum(1, t / 0.014) * np.exp(-t * rng.uniform(32, 46)) * 1.7
        d = rng.uniform(0.05, 0.1)                                # heel -> ball of the foot
        td = np.maximum(t - d, 0)
        ball = bp(rng.standard_normal(len(t)), 160, 900) * (t >= d) * np.minimum(1, td / 0.014) * np.exp(-td * rng.uniform(30, 42)) * 0.6
        scrape = np.sin(np.pi * np.clip((t - 0.015) / 0.24, 0, 1)) ** 1.5 * np.exp(-t * 7)
        grit = bp(rng.standard_normal(len(t)), 700, 2400, 1) * (0.5 + 0.5 * _ctl(rng, 0.28, 35.0)(t) ** 2) * scrape * rng.uniform(0.05, 0.13)
        step = (heel * rng.uniform(0.6, 1.0) + ball * rng.uniform(0.6, 1.0) + grit) * rng.uniform(0.55, 1.0) * (1.0 if k % 2 else 0.85)
        _place(out, k * interval + rng.uniform(-0.12, 0.12) * interval * (0 < k) + 0.03, step.astype(np.float32), 1.0, 0.15 * (-1) ** k)
    return _peak(reverb(out, 0.3, 0.1, 0.006, 0.35, seed=9), -16)


def water_lap(seed=0):
    """A few gentle laps of pond water against the ghat steps (~2.6 s).  Peak -16 dBFS."""
    rng = _rng(seed, 'lap')
    t = _t(2.6)
    e = sum(np.exp(-((t - c) / w) ** 2) * a for c, w, a in ((0.5, 0.22, 1.0), (1.3, 0.28, 0.8), (2.0, 0.25, 0.6)))
    x = _pan(bp(rng.standard_normal(len(t)), 280, 1500) * e, 0.0)
    for _ in range(7):
        _place(x, rng.uniform(0.3, 2.3), _plink(rng), rng.uniform(0.15, 0.5), rng.uniform(-0.6, 0.6))
    return _peak(_edges(x), -16)


def splash(seed=0):
    """Something falls into the pond: plunge, spray, droplets (~2 s).  Peak -8 dBFS."""
    rng = _rng(seed, 'splash')
    t = _t(1.9)
    nz = rng.standard_normal((len(t), 2))
    att = np.minimum(1, t / 0.006)
    x = hp(nz, 2500) * (att * np.exp(-t * 9))[:, None] + bp(nz, 150, 1300) * (att * np.exp(-t * 3.6))[:, None] * 1.2
    x += (np.sin(2 * np.pi * (85 * t - 20 * t * t)) * np.exp(-t * 11))[:, None] * 0.8
    x = x.astype(np.float32)
    for _ in range(9):
        _place(x, rng.uniform(0.25, 1.5), _plink(rng), rng.uniform(0.1, 0.35), rng.uniform(-0.8, 0.8))
    return _peak(_edges(x), -8)


def door_creak(seed=0, dur=1.4):
    """Old wooden door creaking open: stick-slip pulses of a dry hinge through the door's wood resonances,
    over a low groan of the planks.  Peak -12 dBFS."""
    rng = _rng(seed, 'creak')
    t = _t(dur)
    u = t / dur
    jit = _ctl(rng, dur, 14.0, 0.82, 1.18)
    rate = (26 + 62 * u ** 1.4 * (0.75 + 0.25 * np.sin(np.pi * u * 2.3))) * jit(t)
    saw = 1 - 2 * ((np.cumsum(rate) / SR) % 1.0)
    tune = 1 + 0.15 * (seed % 3)
    x = sum(_reson(saw, f * tune, q) * g for f, q, g in ((210, 4, 0.7), (520, 7, 1.0), (1250, 9, 0.8), (2650, 10, 0.4), (3900, 8, 0.15)))
    x = x * np.sin(np.pi * u) ** 0.6 * (0.7 + 0.3 * jit(t * 1.7))
    x += bp(rng.standard_normal(len(t)), 800, 3000) * 0.03 * np.sin(np.pi * u)
    return _peak(reverb(_edges(x.astype(np.float32), 0.02, 0.05), 0.5, 0.15, 0.01, 0.6, seed=4), -12)


def door_slam(seed=0):
    """A wooden door banging shut in a tin-walled room: thump, crack, latch and wall rattle.  Peak -6 dBFS."""
    rng = _rng(seed, 'slam')
    t = _t(1.0)
    nz = rng.standard_normal(len(t))
    x = np.sin(2 * np.pi * (70 * t - 12 * t * t)) * np.exp(-t * 17) + bp(nz, 200, 2600) * np.exp(-t * 32) * 0.9
    x += bp(nz, 800, 3200) * (0.5 + 0.5 * np.sin(2 * np.pi * 46 * t)) * np.exp(-t * 6.5) * 0.14       # tin sheet rattle
    for d, a in ((0.06, 0.5), (0.11, 0.35), (0.19, 0.2)):                                         # latch chain
        k = int(d * SR)
        x[k:] += (_reson(rng.standard_normal(len(t) - k) * np.exp(-t[:len(t) - k] * 260), 3400, 12) * a)
    return _peak(reverb(x.astype(np.float32), 0.45, 0.22, 0.008, 0.6, seed=5), -6)


def match_strike(seed=0):
    """A safety match: the head rasps along the box - a short gritty scrape of irregular grains - then
    flares at MATCH_FLARE_AT = 0.2 s with a 'fwoosh' whose colour falls as the head burns out, and settles
    into a small crackling flame; a short room tail.  Peak -12 dBFS."""
    rng = _rng(seed, 'match')
    t = _t(1.3)
    n = len(t)
    nz = rng.standard_normal(n)
    F = MATCH_FLARE_AT
    us = np.clip(t / F, 0, 1)
    grain = 0.25 + 0.75 * _ctl(rng, 1.3, 240.0)(t) ** 3 * 2.5                                 # irregular sandpaper grains
    scratch = (bp(nz, 1500, 6000) + 0.7 * bp(nz, 500, 1500)) * grain * (0.5 + 0.5 * us) * (t < F) * np.minimum(1, t / 0.006)
    tf = np.maximum(t - F, 0)
    on = (t >= F) * np.minimum(1, tf / 0.006)
    nz2 = rng.standard_normal(n)
    flare = (bp(nz2, 2500, 7500) * np.exp(-tf * 9.0) + bp(nz2, 700, 2500) * np.exp(-tf * 5.0) * (1 - np.exp(-tf * 40)) * 0.9
             + bp(nz2, 150, 700) * np.exp(-tf * 3.5) * (1 - np.exp(-tf * 20)) * 0.8) * on
    scratch *= 0.85 * np.abs(flare).max() / (np.abs(scratch).max() + 1e-9)                   # the flare stays the loudest part
    x = _pan((scratch + flare).astype(np.float32), 0.0)
    for _ in range(7):
        tt = _t(0.01)
        _place(x, F + rng.uniform(0.08, 0.95), hp(rng.standard_normal(len(tt)) * np.exp(-tt * 500), 1500),
               rng.uniform(0.15, 0.3), rng.uniform(-0.3, 0.3))
    return _peak(reverb(_edges(x, 0.004, 0.1), 0.45, 0.14, 0.008, 0.5, seed=8), -12)


def flame_puff(seed=0):
    """A lantern wick catching: soft low 'whump' and the hiss coming up (~0.7 s).  Peak -16 dBFS."""
    rng = _rng(seed, 'puff')
    t = _t(0.7)
    nz = rng.standard_normal(len(t))
    x = lp(nz, 350) * np.sin(np.pi * np.clip(t / 0.28, 0, 1)) ** 2 * 1.6 + bp(nz, 2500, 8000) * np.sin(np.pi * t / 0.7) ** 2 * 0.25
    return _peak(_pan(_edges(x.astype(np.float32)), 0.0), -16)


def lantern_flicker(seed=0, dur=1.2):
    """A lantern flame guttering: sputtering hiss and small puffs.  Peak -18 dBFS."""
    rng = _rng(seed, 'flick')
    t = _t(dur)
    nz = rng.standard_normal(len(t))
    sput = _ctl(rng, dur, 14.0)(t) ** 3
    x = bp(nz, 2000, 8000) * sput + lp(nz, 300) * _ctl(rng, dur, 6.0)(t) ** 4 * 2.0
    return _peak(_pan(_edges((x * np.sin(np.pi * t / dur) ** 0.5).astype(np.float32)), 0.0), -18)


def blow_out(seed=0, dur=0.9):
    """A cold gust that kills a flame: swelling wind, then a small puff at ~0.8 * dur.  Peak -10 dBFS."""
    rng = _rng(seed, 'blow')
    t = _t(dur)
    u = t / dur
    nz = rng.standard_normal((len(t), 2))
    env = np.where(u < 0.75, (u / 0.75) ** 2, np.exp(-(u - 0.75) * 22))
    x = (bp(nz, 250, 1400) + 0.5 * bp(nz, 1400, 5000) * u[:, None]) * env[:, None]
    tp_ = np.maximum(t - 0.78 * dur, 0)
    x += (lp(nz[:, :1], 500) * ((t >= 0.78 * dur) * np.exp(-tp_ * 28))[:, None]) * 2.5
    return _peak(_edges(x.astype(np.float32)), -10)


def owl(seed=0):
    """A distant owl: 'hoo-hoo ... hooo', soft and breathy, with a little forest echo (~3.5 s).  Peak -20 dBFS."""
    rng = _rng(seed, 'owl')
    f0 = rng.uniform(300, 345)
    x = np.zeros(int(2.0 * SR))
    for start, length, k in ((0.0, 0.3, 1.0), (0.42, 0.3, 1.0), (1.2, 0.6, 0.95)):
        t = _t(length)
        u = t / length
        f = f0 * k * (1 + 0.035 * np.sin(np.pi * np.clip(u / 0.25, 0, 1) / 2) - 0.06 * u) * (1 + 0.004 * lp(rng.standard_normal(len(t)), 40) * 10)
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.sin(np.pi * u) ** 1.2 * (0.85 + 0.15 * np.sin(2 * np.pi * 17 * t))            # slight flutter of the throat
        hoot = (np.sin(ph) + 0.22 * np.sin(2 * ph) + 0.09 * np.sin(3 * ph) + 0.04 * np.sin(4 * ph)) * env
        hoot += _reson(rng.standard_normal(len(t)), f0 * k, 6) * env * 0.5                      # breath in the same pipe
        i = int(start * SR)
        x[i:i + len(t)] += hoot
    return _peak(reverb(lp(x, 1800), 1.8, 0.4, 0.05, 0.3, seed=6), -20)


def dog_far(seed=0, n=None):
    """Village dogs barking far away across the fields (3-5 barks in loose groups, no two alike, echoing).
    Peak -24 dBFS."""
    rng = _rng(seed, 'dog')
    n = int(rng.integers(3, 6)) if n is None else n
    times, t0 = [], 0.0
    for k in range(n):
        times.append(t0)
        t0 += rng.uniform(0.25, 0.36) if rng.random() < 0.5 else rng.uniform(0.55, 1.0)
    x = np.zeros(int((times[-1] + 0.6) * SR))
    base = rng.uniform(310, 400)
    for tb in times:
        t = _t(rng.uniform(0.1, 0.18))
        u = t / t[-1]
        f = base * rng.uniform(0.86, 1.14) * (1 - rng.uniform(0.2, 0.34) * u) * (1 + 0.03 * lp(rng.standard_normal(len(t)), 90) * 6)
        saw = 2 * ((np.cumsum(f) / SR) % 1.0) - 1 + rng.uniform(0.5, 0.8) * rng.standard_normal(len(t))
        bark = (_reson(saw, 850 * rng.uniform(0.9, 1.1), 3) + 0.7 * _reson(saw, 1800, 4)) * np.minimum(1, t / 0.008) * np.exp(-u * rng.uniform(1.8, 2.8))
        i = int(tb * SR)
        x[i:i + len(t)] += bark * rng.uniform(0.5, 1.0)
    x = hp(lp(x, 1600), 250)
    d = int(0.19 * SR)
    x[d:] += 0.35 * x[:-d].copy()
    return _peak(reverb(x, 1.6, 0.45, 0.04, 0.25, seed=7), -24)


def thump(seed=0, hard=1.0):
    """A dull thump: the power cutting out, a body or a trunk lid dropping.  hard = how much knock there is
    on top of the low body: 1 = on wood, 0.2 = something set down on a mat or on earth.  Peak -8 dBFS."""
    rng = _rng(seed, 'thump')
    t = _t(0.6)
    knock = lp(rng.standard_normal(len(t)), 600 + 2400 * clamp01(hard)) * np.exp(-t * (90 + 130 * clamp01(hard))) * 0.3 * hard
    x = np.sin(2 * np.pi * (75 * t - 45 * t * t)) * np.minimum(1, t / (0.001 + 0.006 * (1 - clamp01(hard)))) * np.exp(-t * 12) * 0.55 + knock
    return _peak(_pan(_edges(x.astype(np.float32), 0.001, 0.05), 0.0), -8)


def heartbeat(seed=0, n=4, bpm=70):
    """Heartbeats (lub-dub), with enough upper harmonics to survive phone speakers.  Peak -10 dBFS."""
    period = 60.0 / bpm
    t = _t(0.3)
    hb = (np.sin(2 * np.pi * 52 * t) + 0.35 * np.sin(2 * np.pi * 104 * t) + 0.12 * np.sin(2 * np.pi * 156 * t)) * np.exp(-t * 22) * np.minimum(1, t / 0.009)
    out = np.zeros((int((n * period + 0.4) * SR), 2), np.float32)
    for k in range(n):
        _place(out, k * period, hb.astype(np.float32), 1.0, 0.0)
        _place(out, k * period + min(0.27, period * 0.3), hb.astype(np.float32), 0.68, 0.0)
    return _peak(out, -10)


_PENTA = (0, 2, 4, 7, 9)


def count_ting(seed=0, step=0, wrong=False):
    """Small bell for the count overlays (১ ২ ৩ ...): `step` walks up a pentatonic scale;
    wrong=True is the extra, detuned, darker one that should not be there.  Peak -14 dBFS (-12 wrong)."""
    t = _t(2.6 if wrong else 1.5)
    if wrong:
        f0 = 1318.5 / 2 * 2 ** (1 / 12)
        x = (np.sin(2 * np.pi * f0 * t) + 0.9 * np.sin(2 * np.pi * f0 * 1.06 * t) + 0.4 * np.sin(2 * np.pi * f0 * 2.76 * t)) * np.exp(-t * 2.2)
    else:
        f0 = 1318.5 * 2 ** (_PENTA[step % 5] / 12 + step // 5)
        x = np.sin(2 * np.pi * f0 * t) * np.exp(-t * 5) + 0.4 * np.sin(2 * np.pi * f0 * 2.76 * t) * np.exp(-t * 7) \
            + 0.15 * np.sin(2 * np.pi * f0 * 5.4 * t) * np.exp(-t * 11)
    x *= np.minimum(1, t / 0.002)
    return _peak(reverb(x.astype(np.float32), 1.2, 0.18, 0.02, 0.7, seed=8), -12 if wrong else -14)


def clock_chime(seed=0, n=1):
    """Wall-clock gong strikes, 1.3 s apart, each ringing ~3 s.  Peak -12 dBFS."""
    t = _t(3.2)
    one = sum(np.sin(2 * np.pi * 523.0 * r * t) * a * np.exp(-t * d)
              for r, a, d in ((1, 1.0, 1.2), (2.0, 0.6, 1.8), (3.01, 0.35, 2.6), (4.2, 0.2, 3.5), (5.4, 0.1, 5.0)))
    one = one * np.minimum(1, t / 0.002) + lp(_rng(seed, 'chime').standard_normal(len(t)), 2500) * np.exp(-t * 300) * 0.5
    x = np.zeros(int((3.2 + 1.3 * (n - 1)) * SR))
    for k in range(n):
        i = int(k * 1.3 * SR)
        x[i:i + len(one)] += one
    return _peak(reverb(x.astype(np.float32), 1.0, 0.2, 0.015, 0.5, seed=9), -12)


def tv_static(seed=0, dur=1.5):
    """Black-and-white TV snow: hiss, mains buzz and a faint line whine.  ~-26 dBFS RMS (peak ~-12)."""
    rng = _rng(seed, 'tv')
    t = _t(dur)
    nz = rng.standard_normal((len(t), 2))
    nz = hp(lp(nz * 0.3 + nz[:, :1] * 0.7, 7000), 300)
    buzz = lp(2 * ((50 * t) % 1.0) - 1, 900) * 0.25
    x = nz * (0.8 + 0.2 * np.sin(2 * np.pi * 50 * t))[:, None] + (buzz + 0.01 * np.sin(2 * np.pi * 15625 * t))[:, None]
    x = _edges(x.astype(np.float32), 0.003, 0.01)
    return (x * (db(-26) / np.sqrt((x ** 2).mean()))).astype(np.float32)


def switch_click(seed=0):
    """A bakelite switch / radio knob: 'clack-ck' - contact, plastic body and the spring settling.  Peak -14 dBFS."""
    rng = _rng(seed, 'click')
    t = _t(0.2)
    x = np.zeros(len(t))
    for d, a in ((0.0, 1.0), (0.048, 0.5)):
        k = int(d * SR)
        tt = t[:len(t) - k]
        snap = bp(rng.standard_normal(len(tt)) * np.exp(-tt * 700), 900, 5500)
        body = np.sin(2 * np.pi * 1150 * tt) * np.exp(-tt * 130) * 0.5 + np.sin(2 * np.pi * 2450 * tt) * np.exp(-tt * 210) * 0.3 \
            + np.sin(2 * np.pi * 310 * tt) * np.exp(-tt * 85) * 0.45
        x[k:] += (snap + body * np.minimum(1, tt / 0.0008)) * a
    return _peak(_pan(_edges(x.astype(np.float32), 0.0005, 0.03), 0.0), -14)


def cloth_rustle(seed=0, dur=0.5):
    """Quilt / sari / shawl moving: one or two soft swishes of fabric on fabric.  Peak -20 dBFS."""
    rng = _rng(seed, 'cloth')
    t = _t(dur)
    nz = rng.standard_normal(len(t))
    swish = _ctl(rng, dur, 7.0)(t) ** 2 * (0.7 + 0.3 * _ctl(rng, dur, 30.0)(t))
    x = (bp(nz, 900, 4200, 1) + 0.7 * bp(nz, 300, 900, 1)) * swish * np.sin(np.pi * t / dur) ** 1.5
    return _peak(_pan(x.astype(np.float32), 0.0), -20)


def gasp_breath(seed=0, dur=0.42):
    """A sharp frightened inhale: breath through rising mouth formants with a thin voiced catch at the end,
    cut short.  The seed changes the voice (higher / lower).  Peak -14 dBFS.
    (A synthetic gasp only works under a picture of someone gasping; for an important reaction record a
    real voice line instead.)"""
    rng = _rng(seed, 'gasp')
    t = _t(dur)
    u = t / dur
    nz = rng.standard_normal(len(t))
    x = _reson(nz, 950, 4) * (1 - u) + _reson(nz, 1600, 4) + _reson(nz, 2700, 5) * u * 1.2 + hp(nz, 4000) * 0.08
    f = rng.uniform(260, 420) * (1 + 0.45 * u ** 2) * (1 + 0.02 * lp(rng.standard_normal(len(t)), 50) * 8)
    voc = 2 * ((np.cumsum(f) / SR) % 1.0) - 1
    voc = (_reson(voc, 900, 4) + 0.6 * _reson(voc, 1500, 5) + 0.3 * _reson(voc, 2800, 6)) * np.clip((u - 0.35) / 0.4, 0, 1) ** 2
    x = x + voc * 0.5 * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(voc ** 2)) + 1e-9))
    x = x * u ** 0.7 * np.minimum(1, (dur - t) / 0.025)
    return _peak(_pan(_edges(x.astype(np.float32), 0.01, 0.002), 0.0), -14)


def bicycle_bell(seed=0, n=2):
    """'Tring-tring': a thumb-lever bicycle bell.  Peak -14 dBFS."""
    rng = _rng(seed, 'bell')
    x = np.zeros(int((n * 0.45 + 1.2) * SR))
    for k in range(n):
        for h in range(7):
            i = int((k * 0.45 + h / 23.0) * SR)
            t = _t(1.0)
            hit = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * a * np.exp(-t * d)
                      for f, a, d in ((2080, 1.0, 7), (4350, 0.6, 9), (6300, 0.35, 12), (8100, 0.2, 16)))
            x[i:i + len(t)] += hit * (0.6 + 0.4 * (h == 0))
    return _peak(_pan(_edges(x.astype(np.float32)), 0.0), -14)


def conch(seed=0, dur=3.2):
    """Evening conch shell (শাঁখ) blown in a neighbouring house: breath first, then one long note that scoops
    up, wavers with the blower's breath, brightens as it swells and sags as the air runs out.  Peak -18 dBFS."""
    rng = _rng(seed, 'conch')
    t = _t(dur)
    f0 = rng.uniform(430, 470)
    cents = -45 * np.exp(-t * 7) - 35 * np.clip((t - (dur - 0.5)) / 0.5, 0, 1) ** 2 + 6 * lp(rng.standard_normal(len(t)), 6) * 20
    f = f0 * 2 ** (cents / 1200)
    ph = 2 * np.pi * np.cumsum(f) / SR
    waver = 1 - 0.22 * np.clip(t / 1.0, 0, 1) * (0.5 + 0.5 * np.sin(2 * np.pi * 3.6 * t + 0.4 * np.sin(2 * np.pi * 0.7 * t)))
    env = np.minimum(1, t / 0.4) ** 1.3 * np.minimum(1, (dur - t) / 0.45) * (0.8 + 0.2 * np.sin(np.pi * t / dur)) * waver
    x = sum(np.sin(k * ph + rng.uniform(0, 6.28)) * a * env ** (1 + 0.45 * (k - 1))
            for k, a in ((1, 1.0), (2, 0.6), (3, 0.45), (4, 0.24), (5, 0.18), (6, 0.1), (7, 0.07)))
    air = np.minimum(1, t / 0.05) * np.minimum(1, (dur - t) / 0.08) * (0.1 + 0.9 * (np.exp(-t * 6) + np.exp(-(dur - t) * 5)))
    x = x + bp(rng.standard_normal(len(t)), 500, 3500) * (0.07 * env + 0.3 * air)
    return _peak(reverb(lp(x, 3800), 1.8, 0.35, 0.03, 0.4, seed=10), -18)


SFX = {'sting': sting, 'sting_soft': sting_soft, 'riser': riser, 'whoosh': whoosh, 'wet_steps': wet_steps, 'steps': steps,
       'water_lap': water_lap, 'splash': splash, 'door_creak': door_creak, 'door_slam': door_slam,
       'match_strike': match_strike, 'flame_puff': flame_puff, 'lantern_flicker': lantern_flicker, 'blow_out': blow_out,
       'owl': owl, 'dog_far': dog_far, 'thump': thump, 'heartbeat': heartbeat, 'count_ting': count_ting,
       'clock_chime': clock_chime, 'tv_static': tv_static, 'switch_click': switch_click, 'cloth_rustle': cloth_rustle,
       'gasp_breath': gasp_breath, 'bicycle_bell': bicycle_bell, 'conch': conch}

# ================================================================== MUSIC

_BHUPALI = (1, 9 / 8, 5 / 4, 3 / 2, 5 / 3)          # S R G P D  - bright, open, pastoral
_SHIVARANJANI = (1, 9 / 8, 6 / 5, 3 / 2, 5 / 3)     # S R g P D  - the same shape with a sad third
_BODY = signal.butter(1, [170 / (SR / 2), 420 / (SR / 2)], 'band', output='sos')


def _string_piece(dur, rng, scale, tempo, sa=293.66, density=0.72, wet=0.24):
    """Shared engine of the nostalgia beds: generated melody on a plucked string over drone plucks."""
    n = int(dur * SR)
    beat = 60.0 / tempo
    lead = np.zeros((n, 1), np.float32)
    dr = np.zeros((n, 1), np.float32)

    def put(buf, t, note, g):
        i = int(t * SR)
        if 0 <= i < n:
            m = min(len(note), n - i)
            buf[i:i + m, 0] += note[:m] * np.float32(g)

    for b, d, ln in _melody(rng, int(dur / (beat * 4)) + 1, density=density, span=(0, 8)):
        t = b * beat + rng.uniform(-0.008, 0.008)
        f = sa * _deg(scale, d)
        vel = rng.uniform(0.6, 1.0) * (1.1 if b % 4 == 0 else 0.9)
        if rng.random() < 0.18 and d > 0:                    # quick grace note from the degree below
            put(lead, t - 0.07, _pluck(sa * _deg(scale, d - 1), 0.25, rng), vel * 0.4)
        put(lead, t, _pluck(f, min(3.0, ln * beat + 1.4), rng), vel)
    for bar in range(int(dur / (beat * 4)) + 1):
        t = bar * 4 * beat
        put(dr, t + rng.uniform(0, 0.01), _pluck(sa / 2, 3.5, rng, 0.4), rng.uniform(0.5, 0.65))
        put(dr, t + 2 * beat + rng.uniform(0, 0.012), _pluck(sa / 2 * 1.5, 2.5, rng, 0.4), rng.uniform(0.28, 0.4))
    for buf in (lead, dr):                                   # wooden body: lift the low mids a little
        buf += 0.6 * _filt_blocks(buf.copy(), _BODY)
    dry = _pan(lead[:, 0], -0.18) + _pan(dr[:, 0], 0.22)
    return _fit(reverb(dry, 1.4, wet, 0.015, 0.55, seed=11), n)


def nostalgia(dur, seed=0, tempo=66):
    """Gentle plucked-string nostalgia: an original generated tune on a dotara-like string in a Bhupali-like
    pentatonic, over soft drone plucks.  Warm and sparse.  ~-27 dBFS RMS (plucks peak ~-8; about -22 LUFS)."""
    return _string_piece(dur, _rng(seed, 'nostalgia'), _BHUPALI, tempo) * np.float32(0.45)


def nostalgia_sad(dur, seed=0, tempo=50):
    """The nostalgia string, slower and with a sad (komal ga) third - for the elder's backstory.  ~-28 dBFS RMS (plucks peak ~-8)."""
    return _string_piece(dur, _rng(seed, 'sad'), _SHIVARANJANI, tempo, sa=261.63, density=0.62, wet=0.3) * np.float32(0.45)


def dread(dur, seed=0):
    """Low bowed-string-like drone with slow dissonant swells.  ~-25 dBFS RMS."""
    rng = _rng(seed, 'dread')
    voices = [(base * det, rng.uniform(0, 6.28), rng.uniform(0.06, 0.17), pan)
              for base in (55.0, 82.41) for det, pan in ((0.996, 0.25), (1.0, 0.5), (1.005, 0.75))]
    cluster = [(233.08, 0.3), (246.94, 0.7), (349.23, 0.4), (369.99, 0.6)]
    cph = rng.uniform(0, 6.28, len(cluster))
    swell = _ctl(rng, dur, 0.13)

    def render(t):
        o = np.zeros((len(t), 2), np.float32)
        for f, p0, am, pan in voices:
            ph = 2 * np.pi * f * t + p0
            s = sum(np.sin(k * ph) / k ** 1.4 for k in range(1, 8)) * (0.65 + 0.35 * np.sin(2 * np.pi * am * t + p0))
            o[:, 0] += (s * (1 - pan)).astype(np.float32)
            o[:, 1] += (s * pan).astype(np.float32)
        e = np.clip(swell(t) * 2.2 - 0.7, 0, 1) ** 2
        for k, (f, pan) in enumerate(cluster):
            s = np.sin(2 * np.pi * f * t + cph[k]) * e * (0.8 + 0.2 * np.sin(2 * np.pi * (5 + k) * t)) * 0.9
            o[:, 0] += (s * (1 - pan)).astype(np.float32)
            o[:, 1] += (s * pan).astype(np.float32)
        return o * 0.072
    return _blocks(dur, render)


def tension_pulse(dur, seed=0, bpm=72):
    """A slow double pulse under a cold tremolo that grows over the cue.  ~-25 dBFS RMS."""
    rng = _rng(seed, 'pulse')
    n = int(dur * SR)
    out = np.zeros((n, 2), np.float32)
    period = 60.0 / bpm
    t = _t(0.35)
    hit = ((np.sin(2 * np.pi * (58 * t - 20 * t * t)) + 0.3 * np.sin(2 * np.pi * 116 * t)) * np.exp(-t * 16) * np.minimum(1, t / 0.004)).astype(np.float32)
    tt = _t(0.05)
    tick = (_reson(rng.standard_normal(len(tt)) * np.exp(-tt * 400), 1900, 8)).astype(np.float32)
    for k in range(int(dur / period) + 1):
        _place(out, k * period, hit, 0.5, 0.0)
        _place(out, k * period + 0.26, hit, 0.32, 0.0)
        _place(out, (k + 0.5) * period, tick, 0.09, 0.3)
    ph = rng.uniform(0, 6.28, 2)

    def render(t_):
        grow = (0.3 + 0.7 * np.clip(t_ / max(dur, 1e-3), 0, 1)) * 0.036
        a = np.sin(2 * np.pi * 1244.5 * t_ + ph[0]) * (0.5 + 0.5 * np.sin(2 * np.pi * 7.0 * t_))
        b = np.sin(2 * np.pi * 1318.5 * t_ + ph[1]) * (0.5 + 0.5 * np.sin(2 * np.pi * 7.6 * t_ + 1))
        return np.stack([(a + 0.4 * b) * grow, (b + 0.4 * a) * grow], 1).astype(np.float32)
    out += _blocks(dur, render)
    return out


def end_card(dur=6.0, seed=0):
    """A short warm resolve of the nostalgia string for the end card: a rising phrase that settles on Sa and rings.
    ~-25 dBFS RMS over the first 4 s (plucks peak ~-9)."""
    rng = _rng(seed, 'end')
    n = int(dur * SR)
    sa = 293.66
    x = np.zeros((n, 2), np.float32)
    for t, d, g in ((0.0, 3, 0.8), (0.42, 4, 0.8), (0.84, 5, 0.9), (1.5, 6, 0.75), (1.92, 5, 1.0),
                    (2.9, 0, 0.7), (3.02, 2, 0.6), (3.14, 3, 0.6), (3.26, 5, 0.75)):
        _place(x, t + rng.uniform(0, 0.008), _pluck(sa * _deg(_BHUPALI, d), 3.0, rng), g, -0.15)
    for t, f, g in ((0.0, sa / 2, 0.6), (1.5, sa * 0.75, 0.35), (2.9, sa / 2, 0.7)):
        _place(x, t, _pluck(f, 3.5, rng, 0.4), g, 0.2)
    return _fit(reverb(x, 1.8, 0.3, 0.02, 0.55, seed=11), n) * np.float32(0.4)


MUSIC = {'nostalgia': nostalgia, 'nostalgia_sad': nostalgia_sad, 'dread': dread, 'tension_pulse': tension_pulse,
         'end_card': end_card}

# ================================================================== episode kit: jatra night, yard, kitchen, road
# (registered into AMBIENCE / SFX / MUSIC at the end of this section)

def _add(buf, t, x, g=1.0):
    """Add a mono sound into a mono buffer at time t (clipped at the ends)."""
    i = int(round(t * SR))
    if i < 0:
        x, i = x[-i:], 0
    m = min(len(x), len(buf) - i)
    if m > 0:
        buf[i:i + m] += x[:m] * g


def _modes(t, modes, rng=None, k=1.0, damp=1.0):
    """Struck metal / wood / bamboo: a sum of decaying partials [(freq, amp, decay per s)]."""
    x = np.zeros(len(t))
    for f, a, d in modes:
        x += np.sin(2 * np.pi * f * k * t + (rng.uniform(0, 6.28) if rng is not None else 0.0)) * a * np.exp(-t * d * damp)
    return x * np.minimum(1, t / 0.0008)


def _saw(f):
    """Sawtooth from a frequency curve (Hz per sample)."""
    return 2 * ((np.cumsum(f) / SR) % 1.0) - 1


_VOWELS = {'a': (730, 1090, 2440), 'o': (570, 840, 2410), 'e': (530, 1840, 2480), 'i': (300, 2200, 2900), 'u': (320, 870, 2240)}


def _formants(src, F, q=(5, 7, 8), g=(1.0, 0.6, 0.25)):
    return sum(_reson(src, f, qq) * gg for f, qq, gg in zip(F, q, g))


def _hen(rng):
    """A hen: 'bok bok bok' and now and then a longer 'b'gaawk'."""
    k = int(rng.integers(3, 8))
    f0 = rng.uniform(380, 470)
    out = np.zeros(int((k * 0.34 + 0.5) * SR), np.float32)
    tb = 0.0
    for i in range(k):
        long_ = i == k - 1 and rng.random() < 0.4
        L = rng.uniform(0.2, 0.3) if long_ else rng.uniform(0.05, 0.085)
        t = _t(L)
        u = t / L
        f = f0 * rng.uniform(0.92, 1.1) * (1 + (0.8 if long_ else 0.45) * np.sin(np.pi * np.clip(u / (0.5 if long_ else 1.0), 0, 1) / (2 if long_ else 1)))
        src = _saw(f * (1 + 0.02 * lp(rng.standard_normal(len(t)), 80) * 5)) + 0.25 * rng.standard_normal(len(t))
        y = _formants(src, (1150, 2300, 3300), (4, 5, 6), (1.0, 0.7, 0.3))
        y *= np.minimum(1, t / 0.006) * (np.sin(np.pi * u) ** 0.5 * (0.8 + 0.2 * np.sin(2 * np.pi * 55 * t)) if long_ else np.exp(-u * 2.2) * np.minimum(1, (L - t) / 0.01))
        _add(out, tb, y.astype(np.float32), rng.uniform(0.6, 1.0))
        tb += L + rng.uniform(0.1, 0.26)
    return lp(out, 4200)


# ---- the jatra show

def _dhol(rng, kind, vel=1.0):
    """One stroke of a dhol: 'dha' (bass + treble together), 'ge' (bass head, open), 'na' (treble stick, ringing),
    'tak' (treble, damped)."""
    t = _t(0.42)
    x = np.zeros(len(t))
    if kind in ('dha', 'ge'):
        f0 = rng.uniform(76, 84) * (1.08 if kind == 'ge' else 1.0)
        ph = 2 * np.pi * (f0 * t + 34 * (1 - np.exp(-24 * t)) / 24)
        x += (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3.1 * ph) + 0.16 * np.sin(4.3 * ph)) * np.exp(-t * (9 if kind == 'dha' else 12)) \
            * np.minimum(1, t / 0.003)
        x += lp(rng.standard_normal(len(t)), 900) * np.exp(-t * 85) * 0.5
    if kind in ('dha', 'na', 'tak'):
        f = rng.uniform(372, 404)
        d = 2.2 if kind == 'tak' else 1.0
        y = (np.sin(2 * np.pi * f * t) * np.exp(-t * 26 * d) + 0.5 * np.sin(2 * np.pi * 2.31 * f * t) * np.exp(-t * 44 * d)
             + 0.22 * np.sin(2 * np.pi * 3.62 * f * t) * np.exp(-t * 60 * d)) * np.minimum(1, t / 0.001)
        y += bp(rng.standard_normal(len(t)), 1500, 6000) * np.exp(-t * 170) * 0.55
        x += y * (0.55 if kind == 'dha' else 0.8)
    return (x * vel).astype(np.float32)


_DHOL_BARS = (('dha', 'ge', 'na', 'tak', 'na', 'ge', 'dha', 'na'),
              ('dha', None, 'na', 'tak', 'na', 'ge', 'dha', 'tak'),
              ('dha', 'ge', 'na', 'na', 'tak', 'ge', 'dha', 'na'),
              ('dha', 'tak', 'na', 'ge', 'dha', 'ge', 'na', 'tak'))
_DHOL_FILL = ('dha', 'na', 'tak', 'na', 'dha', 'tak', 'na', 'na', 'tak', 'na', 'dha', 'dha', 'na', 'tak', 'dha', 'dha')
_KAFI = (1, 9 / 8, 6 / 5, 4 / 3, 3 / 2, 5 / 3, 16 / 9)     # a folk-song heptatonic (komal ga and ni)


def _jhanj(rng, long_=True):
    """A pair of brass cymbals: clash and shimmer (long) or a short damped 'chhik'."""
    t = _t(1.3 if long_ else 0.16)
    dec = 4.0 if long_ else 34.0
    x = sum(np.sin(2 * np.pi * rng.uniform(2600, 9000) * t + rng.uniform(0, 6.28)) * rng.uniform(0.3, 1.0) * np.exp(-t * dec * rng.uniform(0.7, 1.8))
            for _ in range(16))
    x = x / 5 + bp(rng.standard_normal(len(t)), 4000, 10000) * np.exp(-t * dec * 1.3) * 0.8
    return (x * np.minimum(1, t / 0.002) * np.minimum(1, (t[-1] - t) / 0.03)).astype(np.float32)


def _declaim(rng, dur):
    """A jatra actor declaiming, heard as a wordless speech-like murmur: a pitched buzz through vowel formants
    that change from syllable to syllable, in phrases with a long trembling last syllable and pauses."""
    out = np.zeros(int(dur * SR), np.float32)
    base = rng.uniform(150, 185)
    t0 = rng.uniform(0.15, 0.4)
    vow = list(_VOWELS.values())
    while t0 < dur - 0.6:
        nsyl = int(rng.integers(4, 10))
        top = rng.uniform(1.15, 1.4)
        for i in range(nsyl):
            last = i == nsyl - 1
            L = rng.uniform(0.45, 0.85) if last else (rng.uniform(0.3, 0.45) if rng.random() < 0.15 else rng.uniform(0.11, 0.2))
            if t0 + L > dur - 0.1:
                break
            t = _t(L)
            u = t / L
            contour = top + (0.95 - top) * i / max(nsyl - 1, 1)
            f = base * contour * rng.uniform(0.96, 1.14) * (1 + (0.22 * np.sin(np.pi * u) if last else 0.05 * np.sin(np.pi * u)))
            f = f * (1 + 0.03 * np.clip((t - 0.15) / 0.2, 0, 1) * np.sin(2 * np.pi * 6.2 * t)) * (1 + 0.01 * lp(rng.standard_normal(len(t)), 40) * 5)
            src = _saw(f)
            F = vow[int(rng.integers(len(vow)))]
            y = _formants(src, [x * rng.uniform(0.94, 1.06) for x in F])
            y *= np.minimum(1, t / 0.02) * np.minimum(1, (L - t) / 0.04) * (0.75 + 0.25 * np.sin(np.pi * u)) * rng.uniform(0.6, 1.0)
            if rng.random() < 0.35:                               # a consonant in front of it
                tc = _t(0.035)
                _add(out, t0 - 0.03, bp(rng.standard_normal(len(tc)) * np.sin(np.pi * tc / 0.035), 2000, 5000), 0.12)
            _add(out, t0, y.astype(np.float32))
            t0 += L + rng.uniform(0.01, 0.04)
        t0 += rng.uniform(0.4, 1.0)
    return out


def _flute_note(rng, f_from, f_to, L):
    """One note of a bamboo flute: breathy, a soft chiff, vibrato that comes in late, a glide from the last note."""
    t = _t(L + 0.06)
    f = f_to + (f_from - f_to) * np.exp(-t / 0.022)
    f = f * (1 + 0.006 * np.clip((t - 0.18) / 0.25, 0, 1) * np.sin(2 * np.pi * 5.3 * t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(1, t / 0.045) * np.minimum(1, np.maximum(L + 0.06 - t, 0) / 0.07) * (0.85 + 0.15 * np.sin(np.pi * np.clip(t / L, 0, 1)))
    nz = rng.standard_normal(len(t))
    x = (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.2 * np.sin(3 * ph) + 0.08 * np.sin(4 * ph)) * env
    x += bp(nz, f_to * 0.9, f_to * 3.2, 1) * env * 0.16 + bp(nz, 1500, 6000, 1) * np.exp(-t * 60) * 0.2
    return x.astype(np.float32)


def jatra(dur, seed=0, distance=0.0, drums_only=False):
    """A village jatra show as a bed (an original, generated piece - nothing quoted): a dhol pattern with
    variations and fills, a bamboo-flute tune from the seed in a folk heptatonic, brass cymbals, and in
    between the musical sections an actor declaiming (a wordless speech-like murmur over a sparse drum),
    with small reactions of the crowd.
    distance 0 = sitting in the crowd (full and bright, ~-24 dBFS RMS) .. 1 = heard across a field (low-passed
    near 700 Hz, mostly drum thumps and a murmur in a long open-air tail, ~-39 dBFS RMS).  A pair (d0, d1)
    ramps the distance over the bed - walking away from the show.
    drums_only=True: just the dhol (the troupe rehearsing somewhere)."""
    rng = _rng(seed, 'jatra')
    n = int(dur * SR)
    beat = 60.0 / rng.uniform(98, 106)
    e8 = beat / 2
    bars = int(dur / (4 * beat)) + 1
    drums, flute, cym, act = (np.zeros(n, np.float32) for _ in range(4))
    crowd = np.zeros((n, 2), np.float32)
    # sections of four bars: music, music, speech, music, music, speech ... (rehearsal: drums all the way)
    speech = [False if drums_only else (s % 3 == 2) for s in range(bars // 4 + 1)]
    pat = _DHOL_BARS[0]
    for bar in range(bars):
        sp = speech[bar // 4]
        tb = bar * 4 * beat
        if bar % 2 == 0:
            pat = _DHOL_BARS[int(rng.integers(len(_DHOL_BARS)))]
        fill = bar % 4 == 3 and not sp
        for i in range(8):
            if fill and i >= 4:
                break
            k = pat[i]
            if sp:                                                 # under the actor: a soft pulse only
                k = {0: 'ge', 4: 'tak', 6: 'ge'}.get(i) if bar % 4 != 3 else {0: 'ge', 4: 'na', 5: 'na', 6: 'dha', 7: 'dha'}.get(i)
            if k is None or (i % 2 and rng.random() < 0.08):
                continue
            vel = (1.0 if i in (0, 6) else 0.8 if i == 4 else 0.62) * rng.uniform(0.82, 1.0) * (0.55 if sp else 1.0)
            _add(drums, tb + i * e8 + rng.uniform(-0.007, 0.007), _dhol(rng, k, vel))
        if fill:
            for j in range(8):
                _add(drums, tb + 2 * beat + j * e8 / 2 + rng.uniform(-0.004, 0.004), _dhol(rng, _DHOL_FILL[8 + j], 0.55 + 0.06 * j))
    if not drums_only:
        sa = 493.88
        prev = None
        for b, d, ln in _melody(rng, bars, density=0.86, span=(0, 9)):
            if speech[int(b // 16)]:
                prev = None
                continue
            f = sa * _deg(_KAFI, d)
            L = ln * beat * 0.97
            _add(flute, b * beat + rng.uniform(-0.01, 0.01), _flute_note(rng, prev or f * 0.97, f, L), rng.uniform(0.7, 1.0))
            prev = f
        for s, sp in enumerate(speech):
            tb = s * 16 * beat
            if tb >= dur:
                break
            if sp:
                seg = _declaim(rng, min(16 * beat, dur - tb) + 0.01)
                _add(act, tb, seg)
                _add(cym, tb + 16 * beat - 0.02, _jhanj(rng), 0.9)   # ... and the band crashes back in
            else:
                _add(cym, tb, _jhanj(rng), 0.6 if s else 0.0)
                for bar in range(4):
                    for bt in (1, 3):
                        _add(cym, tb + (bar * 4 + bt) * beat + rng.uniform(-0.006, 0.006), _jhanj(rng, False), rng.uniform(0.2, 0.34))
        murm = _Noise(rng, _sos('bp', 260.0, 1100.0, 1))
        bab = [_ctl(rng, dur, r, 0.2, 1.0) for r in (2.7, 0.35)]
        for i in range(0, n, BLOCK):
            tt = (i + np.arange(min(BLOCK, n - i))) / SR
            crowd[i:i + len(tt)] = murm.take(len(tt)) * (0.03 * bab[0](tt) * bab[1](tt))[:, None].astype(np.float32)
        tc = rng.uniform(3, 7)
        while tc < dur - 2:
            L = rng.uniform(1.2, 1.8)
            t = _t(L)
            if rng.random() < 0.5:                                 # "ohh"
                nz = rng.standard_normal((len(t), 2))
                y = np.stack([_formants(nz[:, c], (520, 900, 2400), (3, 4, 5)) for c in (0, 1)], 1) * (np.sin(np.pi * t / L) ** 2)[:, None] * 0.11
            else:                                                  # a ripple of clapping
                y = np.zeros((len(t), 2))
                dens = np.sin(np.pi * t / L) ** 1.5
                tk = 0.0
                while tk < L - 0.02:
                    if rng.random() < dens[int(tk * SR)] + 0.05:
                        tt = _t(0.012)
                        c = bp(rng.standard_normal(len(tt)) * np.exp(-tt * 380), 900, 3600)
                        a = (rng.uniform(-0.8, 0.8) + 1) * math.pi / 4
                        j = int(tk * SR)
                        y[j:j + len(tt)] += np.stack([c * math.cos(a), c * math.sin(a)], 1) * rng.uniform(0.3, 0.8)
                    tk += rng.exponential(0.012)
                y *= 0.13
            _place(crowd, tc, y.astype(np.float32))
            tc += rng.uniform(7, 14)
    d = np.asarray(distance, np.float64)
    dcurve = np.linspace(float(d.flat[0]), float(d.flat[-1]), n).clip(0, 1) if d.size > 1 else None
    d0, d1 = (float(d.flat[0]), float(d.flat[-1])) if d.size > 1 else (float(d), float(d))
    lo, hi = min(d0, d1), max(d0, d1)
    out = np.zeros((n, 2), np.float32)
    if lo < 0.999:                                                  # in the crowd
        near = _pan(drums, -0.15) * 0.62 + _pan(flute, 0.25) * 0.34 + _pan(cym, 0.32) * 0.26 + _pan(act, 0.05) * 0.5 + crowd
        near = _fit(reverb(near, 0.9, 0.22, 0.02, 0.6, seed=41), n) * np.float32(0.36)
        if dcurve is None:
            out += near * np.float32((1 - d0) ** 2)
        else:
            out += near * ((1 - dcurve) ** 2)[:, None].astype(np.float32)
    if hi > 0.001:                                                  # across the field
        far = _pan(drums, -0.05) * 0.62 + _pan(flute, 0.1) * 0.10 + _pan(act, 0.0) * 0.22 + crowd * 0.4
        far = _filt_blocks(far, _sos('lp', 700.0, 0.0, 2))
        far = _fit(reverb(far, 2.4, 0.5, 0.06, 0.2, seed=42), n) * np.float32(0.115)
        if dcurve is None:
            out += far * np.float32(1 - (1 - d0) ** 2)
        else:
            out += far * (1 - (1 - dcurve) ** 2)[:, None].astype(np.float32)
    return out


def sizzle(dur, seed=0):
    """Something frying in the next room: a steady crackly hiss, little pops of oil, and now and then a soft
    tink of the spatula on the iron pan.  ~-38 dBFS RMS."""
    rng = _rng(seed, 'sizzle')
    hiss = _Noise(rng, _sos('bp', 2600.0, 8000.0, 1))
    mid = _Noise(rng, _sos('bp', 500.0, 1600.0, 1))
    crack, slow, bub = _ctl(rng, dur, 45.0), _ctl(rng, dur, 0.5, 0.6, 1.0), _ctl(rng, dur, 11.0)
    out = _blocks(dur, lambda t: (hiss.take(len(t)) * (0.011 * (0.5 + 1.6 * crack(t) ** 3))[:, None].astype(np.float32)
                                  + mid.take(len(t)) * (0.006 * bub(t) ** 2)[:, None].astype(np.float32)) * slow(t)[:, None].astype(np.float32))
    t = 0.0
    while t < dur:
        tt = _t(rng.uniform(0.002, 0.012))
        pop = rng.standard_normal(len(tt)) * np.exp(-tt * rng.uniform(300, 900))
        _place(out, t, hp(pop, rng.uniform(2000, 5000)), rng.uniform(0.004, 0.05) ** 1.2 * 1.5, rng.uniform(-0.3, 0.3))
        t += rng.exponential(0.07)
    t = rng.uniform(2.5, 6)
    while t < dur - 0.5:
        for k in range(int(rng.integers(1, 3))):
            tt = _t(0.35)
            tink_ = _modes(tt, ((1850, 1.0, 30), (3120, 0.6, 42), (4710, 0.3, 60)), rng, rng.uniform(0.97, 1.03)) \
                + bp(rng.standard_normal(len(tt)) * np.exp(-tt * 600), 1500, 6000) * 0.4
            _place(out, t + k * rng.uniform(0.16, 0.3), tink_.astype(np.float32), rng.uniform(0.012, 0.022), 0.1)
        t += rng.uniform(4, 9)
    out = _filt_blocks(out, _sos('lp', 5200.0, 0.0, 1))
    out *= np.float32(2.1)
    return out


def pinwheel(dur, seed=0):
    """A paper pinwheel (চরকি) from the fair: the blades tick round faster and slower with the gusts over a
    faint papery whirr, and stop when the air is still.  ~-46 dBFS RMS (ticks peak ~-20): a detail, not a bed."""
    rng = _rng(seed, 'pinwheel')
    n = int(dur * SR)
    t = np.arange(n) / SR
    gust = _ctl(rng, dur, 0.55)(t) ** 1.6
    rate = 5.0 + 30.0 * gust
    ph = np.cumsum(rate) / SR
    since = (ph % 1.0) / rate                                       # seconds since the last blade passed
    loud = 0.6 + 0.4 * np.sin(np.floor(ph) * 2.399963)
    nz = rng.standard_normal(n)
    tick = bp(nz, 1400, 5200) * np.exp(-since * 110) * np.minimum(1, since / 0.0015) * loud
    whirr = bp(rng.standard_normal(n), 350, 1500, 1) * (0.6 + 0.4 * np.sin(2 * np.pi * ph)) * 0.4
    x = (tick + whirr) * np.clip(gust * 1.6, 0, 1)
    return _pan((x * 0.105).astype(np.float32), 0.1)


# ---- one-shots

def rooster(seed=0):
    """One cock-crow at dawn from a few yards away: three short rising syllables and a long one that falls
    and roughens (~1.8 s + echo).  Peak -20 dBFS."""
    rng = _rng(seed, 'rooster')
    f0 = rng.uniform(560, 640)
    x = np.zeros(int(2.0 * SR))
    for start, L, a, b, c in ((0.0, 0.17, 1.0, 1.22, 1.15), (0.24, 0.13, 1.15, 1.3, 1.25), (0.42, 0.30, 1.2, 1.5, 1.45), (0.78, 0.95, 1.45, 1.56, 0.86)):
        t = _t(L)
        u = t / L
        f = f0 * np.where(u < 0.3, a + (b - a) * u / 0.3, b + (c - b) * (np.maximum(u - 0.3, 0) / 0.7) ** 1.8)
        f = f * (1 + 0.012 * lp(rng.standard_normal(len(t)), 60) * 5)
        ph = np.cumsum(f) / SR
        src = 2 * (ph % 1.0) - 1
        rough = 1 - 0.45 * np.clip((u - 0.55) / 0.3, 0, 1) * (0.5 + 0.5 * np.sin(np.pi * ph)) if L > 0.5 else 1.0   # the crow breaks up
        y = (_reson(src, 1350, 3) + 0.8 * _reson(src, 2500, 4) + 0.3 * _reson(src, 3700, 5)) * rough
        y *= np.minimum(1, t / 0.02) * np.minimum(1, (L - t) / 0.06) * (1 - 0.45 * u if L > 0.5 else 0.8 + 0.2 * u)
        _add(x, start, y)
    return _peak(reverb(hp(lp(x, 3400), 350), 1.6, 0.4, 0.05, 0.3, seed=12), -20)


def brass_clang(seed=0):
    """A brass ঘটি dropped on a mud veranda: the clang with its inharmonic ring, two or three bounces, the rim
    rolling round and settling, a slosh of water (~2.3 s).  Peak -9 dBFS."""
    rng = _rng(seed, 'brass')
    t = _t(2.3)
    n = len(t)
    x = np.zeros(n)
    k = rng.uniform(0.96, 1.04)
    modes = ((690, 1.0, 4.2), (1235, 0.8, 5.0), (1870, 0.6, 6.5), (2590, 0.42, 8.5), (3480, 0.26, 11.0), (4630, 0.14, 15.0))
    hits = [(0.0, 1.0), (0.27, 0.5), (0.45, 0.3), (0.57, 0.2)]
    tr, gap = 0.66, 0.11
    while tr < 1.55:                                                # the rim rolls round, faster and fainter
        hits.append((tr, 0.02 + 0.10 * (1 - (tr - 0.66) / 0.9)))
        gap *= 0.88
        tr += max(gap, 0.034)
    for t0, a in hits:
        i = int(t0 * SR)
        tt = t[:n - i]
        ring = _modes(tt, [(f, g * rng.uniform(0.6, 1.0), d) for f, g, d in modes], rng, k, 1.0 if a > 0.4 else 1.6)
        m = min(len(tt), int(0.12 * SR))
        nz = rng.standard_normal(m)
        ring[:m] += bp(nz * np.exp(-tt[:m] * 500), 1200, 6000) * 0.5
        if a >= 0.2:
            ring[:m] += lp(nz, 260) * np.exp(-tt[:m] * 40) * 1.4      # the mud floor under it
        x[i:] += ring * a
    tw = _t(0.7)
    x[int(0.04 * SR):int(0.04 * SR) + len(tw)] += bp(rng.standard_normal(len(tw)), 400, 2600) * np.sin(np.pi * tw / 0.7) ** 3 * np.exp(-tw * 3) * 0.3
    x = _pan(lp(x, 7000), 0.0)
    for _ in range(4):
        _place(x, rng.uniform(0.25, 1.2), _plink(rng), rng.uniform(0.05, 0.12), rng.uniform(-0.4, 0.4))
    return _peak(reverb(_edges(x, 0.0005, 0.1), 0.5, 0.12, 0.008, 0.6, seed=13), -9)


def latch(seed=0):
    """The iron hook of a wooden shutter dropped into its eye: 'click-clack' and a tiny rattle.  Peak -14 dBFS."""
    rng = _rng(seed, 'latch')
    t = _t(0.4)
    x = np.zeros(len(t))
    for d, a, metal in ((0.0, 0.8, 1.0), (rng.uniform(0.09, 0.12), 1.0, 0.5), (0.2, 0.25, 0.9), (0.245, 0.14, 0.9)):
        i = int(d * SR)
        tt = t[:len(t) - i]
        nz = rng.standard_normal(len(tt))
        hit = _modes(tt, ((2380, 0.5, 90), (4150, 0.3, 130), (980, 0.3, 70)), rng) * metal \
            + _modes(tt, ((230, 1.0, 38), (410, 0.6, 55)), rng) * (1.2 - metal) + bp(nz * np.exp(-tt * 420), 700, 5000) * 0.5
        x[i:] += hit * a
    return _peak(reverb(_edges(x.astype(np.float32), 0.0005, 0.04), 0.4, 0.14, 0.008, 0.6, seed=5), -14)


def shutter_creak(seed=0, dur=0.9):
    """A wooden window shutter swinging on its dry hinges: a short, light creak.  Peak -14 dBFS."""
    rng = _rng(seed, 'shutter')
    t = _t(dur)
    u = t / dur
    jit = _ctl(rng, dur, 16.0, 0.8, 1.2)
    rate = (38 + 80 * np.sin(np.pi * u) ** 1.2 * (0.8 + 0.2 * np.sin(np.pi * u * 3.1))) * jit(t)
    saw = 1 - 2 * ((np.cumsum(rate) / SR) % 1.0)
    tune = 1 + 0.12 * (seed % 3)
    x = sum(_reson(saw, f * tune, q) * g for f, q, g in ((340, 4, 0.6), (780, 7, 1.0), (1700, 9, 0.7), (3100, 9, 0.3)))
    x = x * np.sin(np.pi * u) ** 0.7 * (0.7 + 0.3 * jit(t * 1.9))
    x += bp(rng.standard_normal(len(t)), 800, 3000) * 0.03 * np.sin(np.pi * u)
    return _peak(reverb(_edges(x.astype(np.float32), 0.02, 0.05), 0.45, 0.15, 0.01, 0.6, seed=4), -14)


def bamboo_clatter(seed=0):
    """The bamboo bar of a gate (আগল) lifted out and dropped back: a dry scrape, then hollow knocks that
    bounce to rest (~0.9 s).  Peak -10 dBFS."""
    rng = _rng(seed, 'bamboo')
    t = _t(0.95)
    x = np.zeros(len(t))
    ts = _t(0.2)
    x[:len(ts)] += bp(rng.standard_normal(len(ts)), 500, 2400) * np.sin(np.pi * ts / 0.2) ** 2 * (0.5 + 0.5 * _ctl(rng, 0.2, 60.0)(ts)) * 0.22
    f0 = rng.uniform(330, 400)
    for d, a, k in ((0.24, 1.0, 1.0), (0.41, 0.5, 1.33), (0.52, 0.3, 1.0), (0.59, 0.16, 1.33)):
        i = int((d + rng.uniform(-0.01, 0.01)) * SR)
        tt = t[:len(t) - i]
        knock = _modes(tt, ((f0 * k, 1.0, 34), (f0 * k * 2.72, 0.5, 52), (f0 * k * 5.1, 0.2, 80)), rng) \
            + bp(rng.standard_normal(len(tt)) * np.exp(-tt * 260), 600, 4000) * 0.5
        x[i:] += knock * a
    return _peak(reverb(_edges(x.astype(np.float32), 0.004, 0.05), 0.5, 0.14, 0.01, 0.5, seed=15), -10)


def stick_tap(seed=0, n=4, interval=0.6):
    """A walking stick on hard earth, step after step: a small woody tick with a dull thud under it.
    Peak -16 dBFS."""
    rng = _rng(seed, 'stick')
    out = np.zeros(int((n * interval + 0.4) * SR), np.float32)
    for k in range(n):
        t = _t(0.2)
        nz = rng.standard_normal(len(t))
        f = rng.uniform(820, 980)
        tap = _modes(t, ((f, 1.0, 70), (f * 1.9, 0.5, 95), (f * 3.3, 0.2, 130)), rng) + bp(nz * np.exp(-t * 330), 800, 3200) * 0.6 \
            + lp(nz, 210) * np.minimum(1, t / 0.004) * np.exp(-t * 45) * 1.6
        _add(out, k * interval + rng.uniform(-0.03, 0.03) * (k > 0) + 0.02, tap.astype(np.float32), rng.uniform(0.65, 1.0))
    return _peak(reverb(out, 0.3, 0.1, 0.006, 0.4, seed=9), -16)


def bare_step(seed=0, n=1, interval=0.5):
    """Bare feet on wet grass, softer and duller than wet_steps: the sole pressing the blades down, a faint
    wet give, no slap.  Peak -20 dBFS."""
    rng = _rng(seed, 'bare')
    out = np.zeros((int((n * interval + 0.5) * SR), 2), np.float32)
    for k in range(n):
        t = _t(0.34)
        nz = rng.standard_normal(len(t))
        press = lp(nz, rng.uniform(130, 180)) * np.minimum(1, t / 0.022) * np.exp(-t * 24) * 2.2
        grass = bp(rng.standard_normal(len(t)), 1200, 3800, 1) * np.sin(np.pi * np.clip(t / 0.2, 0, 1)) ** 1.5 * (0.5 + 0.5 * _ctl(rng, 0.34, 50.0)(t) ** 2) * 0.16
        give = bp(nz, 280, 700) * np.sin(np.pi * np.clip((t - 0.04) / 0.2, 0, 1)) ** 2 * 0.35
        _place(out, k * interval + rng.uniform(-0.03, 0.03) * (k > 0) + 0.03, ((press + grass + give) * rng.uniform(0.7, 1.0)).astype(np.float32), 1.0,
               0.12 * (-1) ** k)
    return _peak(out, -20)


def shoe_steps(seed=0, n=4, interval=0.5):
    """Shoes on an asphalt road at night: heel, then the sole rolling down with a little grit.  Peak -16 dBFS."""
    rng = _rng(seed, 'shoe')
    out = np.zeros((int((n * interval + 0.4) * SR), 2), np.float32)
    for k in range(n):
        t = _t(0.26)
        nz = rng.standard_normal(len(t))
        heel = bp(nz, 500, 2600) * np.minimum(1, t / 0.002) * np.exp(-t * rng.uniform(110, 150)) + _modes(t, ((rng.uniform(950, 1200), 0.5, 120),), rng) \
            + lp(nz, 180) * np.exp(-t * 50) * 1.2
        d = rng.uniform(0.07, 0.1)
        td = np.maximum(t - d, 0)
        sole = bp(rng.standard_normal(len(t)), 900, 4200, 1) * (t >= d) * np.minimum(1, td / 0.008) * np.exp(-td * 38) * (0.5 + 0.5 * _ctl(rng, 0.26, 45.0)(t)) * 0.4
        step = (heel * rng.uniform(0.7, 1.0) + sole) * rng.uniform(0.7, 1.0) * (1.0 if k % 2 else 0.88)
        _place(out, k * interval + rng.uniform(-0.06, 0.06) * interval * (0 < k) + 0.02, step.astype(np.float32), 1.0, 0.15 * (-1) ** k)
    return _peak(reverb(out, 0.5, 0.12, 0.012, 0.5, seed=16), -16)


def tink(seed=0):
    """A fingernail tapped on the tin tank of a hurricane lantern - an empty one: a small hollow metallic
    'tink'.  Peak -18 dBFS."""
    rng = _rng(seed, 'tink')
    t = _t(0.5)
    k = rng.uniform(0.95, 1.05)
    x = _modes(t, ((1250, 1.0, 34), (2180, 0.7, 48), (3460, 0.4, 66), (4900, 0.2, 90)), rng, k) + _modes(t, ((430, 0.8, 17), (655, 0.35, 24)), rng, k)
    x += hp(rng.standard_normal(len(t)) * np.exp(-t * 900), 3000) * 0.5
    return _peak(reverb(_edges(x.astype(np.float32), 0.0003, 0.05), 0.35, 0.1, 0.006, 0.6, seed=17), -18)


def lantern_squeak(seed=0, dur=0.8):
    """The wire handle of a hurricane lantern squeaking in its eyelets as the lantern swings: two thin
    'eek's, there and back.  Peak -22 dBFS."""
    rng = _rng(seed, 'squeak')
    t = _t(dur)
    u = t / dur
    f0 = rng.uniform(2100, 2600)
    lobes = np.abs(np.sin(2 * np.pi * u)) ** 1.4 * np.where(u < 0.5, 1.0, 0.7)
    f = f0 * (1 + 0.16 * np.sin(2 * np.pi * u) + 0.01 * lp(rng.standard_normal(len(t)), 50) * 6)
    ph = 2 * np.pi * np.cumsum(f) / SR
    grit = 0.6 + 0.4 * np.sign(np.sin(2 * np.pi * np.cumsum(rng.uniform(95, 130) * (1 + 0.3 * _ctl(rng, dur, 20.0, -1, 1)(t))) / SR))
    x = (np.sin(ph) + 0.4 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)) * lobes * lp(grit, 900)
    x += bp(rng.standard_normal(len(t)), 1500, 5000) * lobes * 0.06
    return _peak(reverb(_edges(lp(x, 6000), 0.01, 0.04), 0.35, 0.1, 0.008, 0.5, seed=18), -22)


def giggle(seed=0):
    """A small child's stifled giggle behind her hands: five to seven quick little 'hih's that tumble down
    in pitch, more breath than voice (~1 s).  Peak -20 dBFS.  (Synthetic: keep it under other sound.)"""
    rng = _rng(seed, 'giggle')
    k = int(rng.integers(5, 8))
    f0 = rng.uniform(430, 500)
    gap = rng.uniform(0.135, 0.16)
    x = np.zeros(int((k * gap * 1.25 + 0.5) * SR))
    tb = 0.02
    rms = lambda v: np.sqrt(np.mean(v ** 2)) + 1e-9
    for i in range(k):
        L = rng.uniform(0.07, 0.10)
        t = _t(L + 0.05)
        u = np.clip(t / L, 0, 1)
        f = f0 * (1.12 - 0.035 * i) * (1 + 0.10 * np.sin(np.pi * u)) * (1 + 0.01 * lp(rng.standard_normal(len(t)), 60) * 4)
        ph = 2 * np.pi * np.cumsum(f) / SR
        src = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph) + 0.15 * np.sin(4 * ph) + 0.08 * np.sin(5 * ph)
        voiced = (_reson(src, 520, 3) + 0.5 * _reson(src, 1500, 4) + 0.2 * _reson(src, 2900, 5)) * np.sin(np.pi * u) ** 1.2 * (t < L)
        nz = rng.standard_normal(len(t))
        breath = (_reson(nz, 900, 2) + 0.7 * _reson(nz, 1900, 2.5) + 0.3 * hp(nz, 3500)) * np.sin(np.pi * np.clip(t / (L + 0.05), 0, 1)) ** 0.8
        burst = voiced / rms(voiced) * 0.55 + breath / rms(breath) * 0.42
        _add(x, tb, burst, (1 - 0.09 * i) * rng.uniform(0.8, 1.0))
        tb += gap * (1 + 0.06 * i) * rng.uniform(0.94, 1.06)
    return _peak(reverb(_edges(lp(x, 3200), 0.005, 0.05), 0.5, 0.12, 0.01, 0.5, seed=14), -20)


def crowd_aah(seed=0):
    """The neighbourhood's "যাঃ!" when the power goes: many far voices, men, women and children, in one
    falling wordless groan (~1.4 s + echo).  Peak -22 dBFS."""
    rng = _rng(seed, 'aah')
    L = 1.5
    t = _t(L)
    x = np.zeros((len(t), 2))
    for v in range(16):
        f0 = (rng.uniform(105, 150), rng.uniform(180, 250), rng.uniform(260, 340))[int(rng.integers(3))]
        d = rng.uniform(0, 0.28)
        tv = np.maximum(t - d, 0)
        u = np.clip(tv / (L - d - 0.1), 0, 1)
        semis = 2 * np.sin(np.pi * np.clip(u / 0.25, 0, 1) / 2) - rng.uniform(4, 7) * u ** 1.3
        f = f0 * 2 ** (semis / 12) * (1 + 0.012 * lp(rng.standard_normal(len(t)), 30) * 5)
        src = _saw(f) + 0.15 * rng.standard_normal(len(t))
        y = _formants(src, (720 * rng.uniform(0.9, 1.1), 1150 * rng.uniform(0.9, 1.1), 2500), (4, 5, 6))
        y *= (t >= d) * np.minimum(1, tv / 0.09) * np.sin(np.pi * u) ** 0.6 * (1 - 0.4 * u) * rng.uniform(0.5, 1.0)
        a = (rng.uniform(-0.9, 0.9) + 1) * math.pi / 4
        x[:, 0] += y * math.cos(a)
        x[:, 1] += y * math.sin(a)
    x = hp(lp(x, 1700), 250)
    return _peak(reverb(x, 1.8, 0.5, 0.06, 0.25, seed=19), -22)


def pea_drop(seed=0, n=3):
    """Shelled peas dropping into a metal bowl: tiny ticks that ring the bowl for a moment.  Peak -22 dBFS."""
    rng = _rng(seed, 'pea')
    times, t0 = [], 0.02
    for _ in range(n):
        times.append(t0)
        t0 += rng.uniform(0.08, 0.26)
    x = np.zeros(int((t0 + 0.5) * SR))
    k = rng.uniform(0.95, 1.05)
    for tb in times:
        t = _t(0.3)
        hit = _modes(t, ((1520, 1.0, 22), (2660, 0.6, 30), (4080, 0.3, 44)), rng, k * rng.uniform(0.99, 1.01)) \
            + hp(rng.standard_normal(len(t)) * np.exp(-t * 700), 2500) * 0.6
        a = rng.uniform(0.5, 1.0)
        _add(x, tb, hit, a)
        _add(x, tb + rng.uniform(0.035, 0.06), hit, a * 0.3)       # the pea skips once
    return _peak(reverb(_edges(x.astype(np.float32), 0.0003, 0.05), 0.35, 0.1, 0.006, 0.6, seed=20), -22)


def utensil_clatter(seed=0):
    """An iron খুন্তি (spatula) slipping from a hand onto an earthen floor: a flat-bar clank and a quick
    rattle to rest (~0.8 s).  Peak -10 dBFS."""
    rng = _rng(seed, 'utensil')
    t = _t(0.85)
    n = len(t)
    x = np.zeros(n)
    k = rng.uniform(0.95, 1.05)
    modes = ((620, 1.0, 16), (1710, 0.7, 20), (3350, 0.4, 28), (5540, 0.18, 40))
    for d, a in ((0.0, 1.0), (0.11, 0.55), (0.19, 0.38), (0.25, 0.26), (0.295, 0.17), (0.33, 0.1)):
        i = int(d * SR)
        tt = t[:n - i]
        hit = _modes(tt, [(f, g * rng.uniform(0.5, 1.0), dd) for f, g, dd in modes], rng, k, 1.0 + 1.5 * (d > 0))
        m = min(len(tt), int(0.1 * SR))
        nz = rng.standard_normal(m)
        hit[:m] += bp(nz * np.exp(-tt[:m] * 420), 1000, 6000) * 0.5 + lp(nz, 240) * np.exp(-tt[:m] * 45) * 1.2
        x[i:] += hit * a
    return _peak(reverb(_edges(lp(x, 7000), 0.0005, 0.05), 0.45, 0.13, 0.008, 0.6, seed=21), -10)


def breath_cold(seed=0, dur=1.6, reverse=False):
    """A long, slow, airy exhale - somebody else's breath on the back of the neck.  reverse=True plays it
    backwards: a breath that swells and is cut off, the "reversed breath" that leads into / out of a sting.
    Peak -18 dBFS."""
    rng = _rng(seed, 'breathc')
    t = _t(dur)
    u = t / dur
    nz = rng.standard_normal((len(t), 2))
    nz = nz * 0.35 + nz[:, :1] * 0.65
    env = np.minimum(1, t / (0.12 * dur)) ** 1.5 * np.exp(-u * 3.2) * (0.85 + 0.15 * _ctl(rng, dur, 9.0)(t))
    x = (bp(nz, 420, 950, 1) * (1.0 - 0.4 * u)[:, None] + bp(nz, 1200, 2700, 1) * (0.75 * (1 - 0.6 * u))[:, None] + hp(nz, 4200) * 0.07) * env[:, None]
    x = _edges(x.astype(np.float32), 0.02, 0.2)
    if reverse:
        x = x[::-1].copy()
    return _peak(x, -18)


def pluck(seed=0, degree=0, octave=0, sad=False):
    """ONE note of the nostalgia string (same instrument, tuning and room as MUSIC['nostalgia']; sad=True =
    the tuning of 'nostalgia_sad'), ringing ~2.5 s.  degree = step of the pentatonic (0 = Sa, 3 = Pa, 5 = upper
    Sa), octave shifts it.  Peak -10 dBFS."""
    rng = _rng(seed, 'pluck1')
    scale, sa = (_SHIVARANJANI, 261.63) if sad else (_BHUPALI, 293.66)
    note = _pluck(sa * _deg(scale, int(degree)) * 2.0 ** octave, 2.6, rng)
    x = note + 0.6 * signal.sosfilt(_BODY, note)
    return _peak(reverb(_pan(x.astype(np.float32), -0.1), 1.4, 0.24, 0.015, 0.55, seed=11), -10)


def low_hit(seed=0):
    """A soft low bowed hit, gentler than sting_soft: low strings (D2 A2 D3 F3) bite and die away over
    ~3 s - the quiet "the light was... behind" beat.  Over a third of its energy is above 150 Hz.
    Peak -12 dBFS."""
    rng = _rng(seed, 'lowhit')
    t = _t(3.0)
    x = np.zeros((len(t), 2))
    for k, (f, g) in enumerate(((73.42, 0.6), (110.0, 0.8), (146.83, 0.85), (174.61, 0.6), (220.0, 0.45))):
        for det, pan in ((0.997, 0.3), (1.003, 0.7)):
            ph = 2 * np.pi * f * det * t * (1 + 0.0015 * np.sin(2 * np.pi * (4.6 + 0.3 * k) * t)) + rng.uniform(0, 6.28)
            s = sum(np.sin(h * ph) / h ** 1.25 for h in range(1, 9)) * g
            s *= np.minimum(1, t / 0.05) ** 1.5 * np.exp(-t * (1.1 + 0.15 * k)) * (0.85 + 0.15 * np.sin(2 * np.pi * (4.5 + 0.4 * k) * t))
            x[:, 0] += s * (1 - pan)
            x[:, 1] += s * pan
    x = lp(x, 1100) * 0.5
    nz = rng.standard_normal(len(t))
    x += (bp(nz, 150, 600) * np.minimum(1, t / 0.01) * np.exp(-t * 22) * 0.5)[:, None]          # the bow biting
    x *= np.minimum(1.0, (t[-1] - t) / 1.2)[:, None]
    return _peak(reverb(x.astype(np.float32), 2.2, 0.35, 0.02, 0.35, seed=22), -12)


def drum_hit(seed=0):
    """One low hit on a big ঢাক-like drum, with the room after it - for a title card.  The skin's overtones
    (150-420 Hz) carry it on small speakers.  Peak -8 dBFS."""
    rng = _rng(seed, 'drumhit')
    t = _t(1.4)
    ph = 2 * np.pi * (62 * t + 58 * (1 - np.exp(-18 * t)) / 18)
    x = (np.sin(ph) + 0.4 * np.sin(2 * ph)) * np.exp(-t * 5.5)
    x += _modes(t, ((152, 0.8, 8), (226, 0.7, 10), (310, 0.5, 13), (418, 0.3, 17)), rng) * 0.9
    nz = rng.standard_normal(len(t))
    x += bp(nz, 500, 2600) * np.exp(-t * 110) * 0.7 + lp(nz, 400) * np.exp(-t * 40) * 0.5
    x *= np.minimum(1, t / 0.002) * np.minimum(1, (t[-1] - t) / 0.3)
    return _peak(reverb(x.astype(np.float32), 0.9, 0.25, 0.015, 0.45, seed=23), -8)


def knock_wood(seed=0, n=2):
    """Soft knuckle knocks on a wooden shutter.  Peak -16 dBFS."""
    rng = _rng(seed, 'knock')
    x = np.zeros(int((n * 0.3 + 0.4) * SR))
    f0 = rng.uniform(240, 290)
    for k in range(n):
        t = _t(0.25)
        nz = rng.standard_normal(len(t))
        hit = _modes(t, ((f0, 1.0, 36), (f0 * 2.1, 0.6, 50), (f0 * 3.9, 0.2, 80)), rng, rng.uniform(0.98, 1.02)) \
            + lp(nz, 1200) * np.exp(-t * 150) * 0.6
        _add(x, 0.02 + k * rng.uniform(0.26, 0.31), hit, rng.uniform(0.75, 1.0))
    return _peak(reverb(_edges(x.astype(np.float32), 0.0008, 0.05), 0.4, 0.15, 0.008, 0.5, seed=5), -16)


def radio_cut(seed=0, dur=0.5):
    """A neighbour's transistor radio cut off mid-song by the power cut: `dur` seconds of the AMBIENCE['radio']
    tune (at the level of that bed, ~-22 dBFS RMS), then a click and nothing."""
    rng = _rng(seed, 'radiocut')
    x = radio(dur + 0.4, seed)[int(0.4 * SR):]
    x = _edges(x, 0.08, 0.004)
    out = np.zeros((len(x) + int(0.25 * SR), 2), np.float32)
    out[:len(x)] = x
    t = _t(0.2)
    click = bp(rng.standard_normal(len(t)) * np.exp(-t * 500), 400, 4000) * 0.9 + np.sin(2 * np.pi * 180 * t) * np.exp(-t * 60) * 0.6
    _place(out, dur - 0.003, _peak(_pan(click.astype(np.float32), 0.0), -16))
    return out


# ---- music

def _bowed_r(dur, rng, f0, bright, gain):
    """Block renderer of one bowed-string note (esraj-like): two unison strings a hair apart, slow bow swells,
    a vibrato that breathes, a little rosin noise."""
    ph0 = rng.uniform(0, 6.28, 2)
    swell, vdepth = _ctl(rng, dur, 0.16, 0.5, 1.0), _ctl(rng, dur, 0.3, 0.3, 1.0)
    rosin = _Noise(rng, _sos('bp', f0 * 2, f0 * 9, 1))
    vr = rng.uniform(4.8, 5.4)
    roll = 1.12 - 0.12 * bright
    fund = 0.5 + 0.3 * bright
    nh = 10

    def render(t):
        o = np.zeros((len(t), 2), np.float32)
        vib = 0.0035 * vdepth(t) * np.sin(2 * np.pi * vr * t) / (2 * np.pi * vr)      # phase deviation of a vibrato
        e = swell(t) * np.minimum(1, t / 0.9)
        for k, (det, pan) in enumerate(((0.9985, 0.35), (1.0015, 0.65))):
            ph = 2 * np.pi * f0 * det * (t + vib * 2 * np.pi * vr) + ph0[k]
            s = sum(np.sin(h * ph) / h ** roll * (1.0 if h > 1 else fund) for h in range(1, nh + 1)) * e
            o[:, 0] += (s * (1 - pan)).astype(np.float32)
            o[:, 1] += (s * pan).astype(np.float32)
        o += rosin.take(len(t)) * (0.05 * e)[:, None].astype(np.float32)
        return o * np.float32(gain)
    return render


def held_note(dur, seed=0, sad=True):
    """A single held bowed-string note: sad=True the low, sad one (C3, the Sa of 'nostalgia_sad') for a
    confession or a flashback; sad=False a brighter one an octave above the nostalgia string's low Sa (D4) -
    "the motif thins to a single held note".  It swells and sinks with the bow and never sits still; two
    thirds of the low note's energy is in its overtones above 150 Hz.  ~-33 dBFS RMS."""
    rng = _rng(seed, 'held')
    f0 = 130.81 if sad else 293.66
    r = _bowed_r(dur, rng, f0, 0.0 if sad else 1.0, 0.062 if sad else 0.058)
    x = _blocks(dur, r)
    x = _filt_blocks(x, _sos('lp', 2400.0 if sad else 4200.0, 0.0, 1))
    return _fit(reverb(x, 2.0, 0.3, 0.02, 0.45, seed=26), int(dur * SR))


def nostalgia_full(dur, seed=0, tempo=66):
    """The nostalgia motif come home: the SAME generated tune as MUSIC['nostalgia'] with the same seed and
    tempo (so it reads as the motif returning), now with a second string doubling the strong notes an octave
    below, a tanpura-like shimmer of Sa and Pa and a soft bowed Sa under it.  ~-24 dBFS RMS."""
    n = int(dur * SR)
    x = _string_piece(dur, _rng(seed, 'nostalgia'), _BHUPALI, tempo)          # identical lead + drone plucks
    rng = _rng(seed, 'nostalgia')
    beat = 60.0 / tempo
    sa = 293.66
    seq = _melody(rng, int(dur / (beat * 4)) + 1, density=0.72, span=(0, 8))  # the same notes again (first draw of the stream)
    r2 = _rng(seed, 'nostalgia2')
    low = np.zeros(n, np.float32)
    for b, d, ln in seq:
        if b % 2 == 0 and b * beat < dur:
            _add(low, b * beat + 0.012, _pluck(sa / 2 * _deg(_BHUPALI, d), min(3.0, ln * beat + 1.6), r2, 0.42), r2.uniform(0.4, 0.55))
    tan = np.zeros(n, np.float32)
    k = 0
    while k * beat < dur:                                                     # Pa Sa' Sa' Sa, round and round
        f = (sa * 0.75, sa, sa, sa / 2)[k % 4]
        _add(tan, k * beat + r2.uniform(0.0, 0.015), _pluck(f, 3.5, r2, 0.75), 0.16 if k % 4 != 3 else 0.22)
        k += 1
    low += 0.6 * signal.sosfilt(_BODY, low).astype(np.float32)
    extra = _pan(low, 0.3) + _pan(tan, -0.35)
    extra = _fit(reverb(extra, 1.6, 0.3, 0.02, 0.55, seed=27), n)
    pad = _blocks(dur, _bowed_r(dur, r2, sa / 2, 0.3, 0.03))
    pad = _fit(reverb(_filt_blocks(pad, _sos('lp', 1800.0, 0.0, 1)), 2.0, 0.3, 0.02, 0.45, seed=26), n)
    return (x + extra) * np.float32(0.45) + pad


AMBIENCE.update(rain=rain, jatra=jatra, sizzle=sizzle, pinwheel=pinwheel)
SFX.update(rooster=rooster, brass_clang=brass_clang, latch=latch, shutter_creak=shutter_creak, bamboo_clatter=bamboo_clatter,
           stick_tap=stick_tap, bare_step=bare_step, shoe_steps=shoe_steps, tink=tink, lantern_squeak=lantern_squeak,
           giggle=giggle, crowd_aah=crowd_aah, pea_drop=pea_drop, utensil_clatter=utensil_clatter, breath_cold=breath_cold,
           pluck=pluck, low_hit=low_hit, drum_hit=drum_hit, knock_wood=knock_wood, radio_cut=radio_cut)
MUSIC.update(held_note=held_note, nostalgia_full=nostalgia_full)

# ================================================================== voice FX

def _pitch(x, ratio, win=0.06):
    """Pitch-shift without changing length (two cross-faded moving delay taps)."""
    n = len(x)
    idx = np.arange(n, dtype=np.float64)
    d = int(win * SR)
    out = np.zeros(n)
    for k in (0.0, 0.5):
        ph = (idx * (1 - ratio) / d + k) % 1.0
        out += (0.5 - 0.5 * np.cos(2 * np.pi * ph)) * np.interp(idx - ph * d, idx, x, left=0.0)
    return out


def _whisper(x, rng):
    """Channel-vocoder whisper: the voice's band envelopes imposed on noise."""
    nz = rng.standard_normal(len(x))
    out = np.zeros(len(x))
    for (f1, f2), w in zip(((300, 600), (600, 1100), (1100, 1900), (1900, 3200), (3200, 5500), (5500, 9000)),
                           (0.7, 0.9, 1.0, 1.2, 1.3, 1.1)):
        env = np.maximum(lp(np.abs(bp(x, f1, f2)), 40), 0)
        out += bp(nz, f1, f2) * env * w
    return out * 2.5


def _level_like(y, x, k=1.0):
    """Scale the processed voice y so that it is as loud as the dry voice x over the stretch where x sounds
    (times k) - an effect must not make a line louder than its neighbours."""
    n = min(len(x), len(y))
    g = k * math.sqrt(float(np.mean(x[:n] ** 2)) / (float(np.mean(y[:n] ** 2)) + 1e-12)) if n else 1.0
    return (y * g).astype(np.float32)


def voice_fx(mono, kind='dry'):
    """Place a voice in a space.  Returns mono float32 aligned to the same start (longer when there is a tail).

    'dry'      untouched
    'narrator' gentle warmth + light compression (the grown-up narrator, close and intimate)
    'room'     small tin-walled room: early reflections + a short bright tail
    'outdoor'  open night air: one soft slap-back, slightly thinner
    'radio'    band-limited and overdriven, as heard from a transistor radio / TV
    'ghost'    pitched-down shadow voice + whisper layer + swelling pre-echo + long cold tail
    'hollow'   a gentle ghost (a boy calling a roll, never menacing): slightly dulled, a faint pitched-down
               double under the voice, a hollow dark plate tail (~2 s); no whisper, every word stays clear
    'hollow_soft'  the same at about a third of the effect - warmer, nearly alive (the release)
    'muffled'  'hollow' heard through a closed wooden shutter: low-passed near 1.1 kHz, a little boxy
    'memory'   a line remembered: short pre-delay and a soft ~1.5 s tail, 15 % wet
    'field_call'  a voice carrying over an open foggy field: two soft echoes (0.33 s, 0.7 s) and a faint long tail
    """
    x = np.asarray(mono, np.float32)
    if kind == 'dry':
        return x
    if kind == 'narrator':
        y = hp(x, 70) + 0.22 * lp(x, 220, 1)
        env = np.maximum(lp(np.abs(y), 12), 1e-5)
        gain = np.where(env > 0.16, (env / 0.16) ** (1 / 2.2 - 1), 1.0)
        return (y * gain * 1.12).astype(np.float32)
    if kind == 'room':
        out = np.zeros(len(x) + int(0.5 * SR), np.float32)
        out[:len(x)] = x
        for dl, a in ((0.031, 0.22), (0.053, 0.16), (0.083, 0.11), (0.127, 0.07)):
            k = int(dl * SR)
            out[k:k + len(x)] += x * a
        return out + _fit(reverb(x, 0.35, 0.1, 0.01, 0.8, seed=21, dry=0.0)[:, 0], len(out))
    if kind == 'outdoor':
        out = np.zeros(len(x) + int(0.4 * SR), np.float32)
        out[:len(x)] = hp(x, 140) * 1.1
        k = int(0.14 * SR)
        out[k:k + len(x)] += lp(x, 2200) * 0.16
        k = int(0.29 * SR)
        out[k:k + len(x)] += lp(x, 1400) * 0.06
        return out
    if kind == 'radio':
        y = np.tanh(bp(x, 350, 3000) * 3.0) * 0.7
        env = np.maximum(lp(np.abs(x), 15), 0)
        return (y + bp(_rng(len(x), 'radiofx').standard_normal(len(x)), 1500, 5000) * env * 0.06).astype(np.float32)
    if kind == 'ghost':
        low = _pitch(x, 0.8)
        wet_in = (0.75 * x + 0.5 * low + 0.28 * _whisper(x, _rng(len(x), 'ghostfx'))).astype(np.float32)
        out = reverb(wet_in, 2.8, 0.45, 0.03, 0.4, seed=22)[:, 0]
        pre = reverb(x[::-1].copy(), 1.2, 1.0, 0.0, 0.3, seed=23, dry=0.0)[:, 0]    # reversed tail = swell before each word
        out[:len(x)] += 0.22 * pre[::-1][len(pre) - len(x):]
        return out.astype(np.float32)
    if kind in ('hollow', 'hollow_soft', 'muffled'):
        k = 0.34 if kind == 'hollow_soft' else 1.0
        y = lp(x, 7000 if kind == 'hollow_soft' else 4500, 1)
        y = y + (0.22 * k) * bp(x, 350, 900, 1) + (db(-12) * k) * _pitch(x, 0.94).astype(np.float32)
        if kind == 'muffled':                                 # the planks of the shutter in between
            y = lp(y, 1100) * 1.5 + 0.5 * _reson(y, 420, 3).astype(np.float32)
            return _level_like(reverb(y.astype(np.float32), 1.6, 0.3, 0.03, 0.15, seed=24)[:, 0], x, 0.85)
        return _level_like(reverb(y.astype(np.float32), 1.4 if kind == 'hollow_soft' else 2.0, 0.36 * k, 0.035, 0.3, seed=24)[:, 0], x)
    if kind == 'memory':
        return reverb(x, 1.5, 0.15, 0.045, 0.5, seed=25)[:, 0].astype(np.float32)
    if kind == 'field_call':
        out = np.zeros(len(x) + int(1.0 * SR), np.float32)
        out[:len(x)] = hp(x, 120) * 1.05
        for dl, a, fc in ((0.33, 0.28, 2000), (0.70, 0.15, 1300)):
            k = int(dl * SR)
            out[k:k + len(x)] += lp(x, fc) * a
        tail = reverb(x, 2.6, 0.10, 0.05, 0.3, seed=28, dry=0.0)[:, 0]
        m = max(len(out), len(tail))
        return (_fit(out, m) + _fit(tail, m)).astype(np.float32)
    raise ValueError('unknown voice fx %r' % kind)

# ================================================================== mixer

class Mixer:
    """Timeline mixer with three buses: speech, bed (ambience + music, ducked under speech), sfx (lightly ducked).

        m = Mixer(duration)
        m.amb('room_night', 0, 40, gain_db=0)
        m.music('nostalgia', 2, 30, gain_db=-2)
        m.voice(4.2, wav_mono, fx='narrator')
        m.sfx('sting', 31.0)
        mix = m.mixdown(duck_db=-10)          # consumes the mixer
        master(mix, 'out.wav')
    """

    def __init__(self, duration):
        self.duration = float(duration)
        self.n = int(round(duration * SR))
        self.bed = np.zeros((self.n, 2), np.float32)
        self.fx = np.zeros((self.n, 2), np.float32)
        self.vo = np.zeros((self.n, 2), np.float32)
        self.space = 0.1                   # default room reverb on one-shots (see sfx)

    def voice(self, t, mono, gain_db=0.0, pan=0.0, fx='dry'):
        """Place a speech line (mono float32 at SR) at time t.  Drives the ducker."""
        x = voice_fx(mono, fx)
        _place(self.vo, t, np.stack([x, x], 1), db(gain_db), pan)

    def _bed(self, registry, sound, t0, t1, gain_db, fade, kw):
        t0, t1 = max(0.0, t0), min(self.duration, t1)
        if t1 - t0 <= 0.01:
            return
        if isinstance(sound, str):
            kw.setdefault('seed', zlib.crc32(('%s%.2f' % (sound, t0)).encode()) & 0xFFFF)
            x = registry[sound](t1 - t0, **kw)
        else:
            x = np.array(sound[:int((t1 - t0) * SR)], np.float32)
            x = x if x.ndim == 2 else np.stack([x, x], 1)
        k = min(int(fade * SR), len(x) // 2)
        if k > 0:
            ramp = np.linspace(0, 1, k, dtype=np.float32)[:, None]
            x[:k] *= ramp
            x[-k:] *= ramp[::-1]
        _place(self.bed, t0, x, db(gain_db))

    def amb(self, sound, t0, t1, gain_db=0.0, fade=0.6, **kw):
        """Ambience from t0 to t1: a name in AMBIENCE (extra kw go to the generator) or a stereo array."""
        self._bed(AMBIENCE, sound, t0, t1, gain_db, fade, kw)

    def music(self, sound, t0, t1, gain_db=0.0, fade=1.0, **kw):
        """Music bed from t0 to t1: a name in MUSIC or a stereo array."""
        self._bed(MUSIC, sound, t0, t1, gain_db, fade, kw)

    def sfx(self, sound, t, gain_db=0.0, pan=0.0, space=None, **kw):
        """One-shot at time t: a name in SFX (extra kw go to the generator) or a mono / stereo array.
        space = 0..1 of shared room reverb added to it (None = Mixer.space, 0.1): dry synthetic one-shots
        sound pasted on, a common tail puts them in the same place as the voices; 0 = dry."""
        x = SFX[sound](**kw) if isinstance(sound, str) else np.asarray(sound, np.float32)
        sp = self.space if space is None else space
        if sp > 0.005:
            if x.ndim == 1:
                x, pan = _pan(x, pan), 0.0                    # placed first, so the tail spreads around it
            x = reverb(x, 0.7, sp, 0.012, 0.4, seed=31)
        _place(self.fx, t, x, db(gain_db), pan)

    def duck_curve(self, rate=200):
        """Speech presence 0..1 at `rate` Hz: gate with 60 ms look-ahead, hold over word gaps,
        ~80 ms attack and ~350 ms release."""
        hop = SR // rate
        nb = self.n // hop + 1
        pk = np.zeros(nb, np.float32)
        for i in range(0, self.n, BLOCK):
            seg = np.abs(self.vo[i:i + BLOCK]).max(axis=1)
            k = -(-len(seg) // hop)
            seg = np.pad(seg, (0, k * hop - len(seg)))
            pk[i // hop:i // hop + k] = seg.reshape(k, hop).max(axis=1)
        gate = (pk > 0.02).astype(np.float32)
        hold = int(0.45 * rate)
        gate = maximum_filter1d(gate, size=hold, origin=hold // 2 - 1)            # hold after the last syllable
        gate = np.concatenate([gate[int(0.06 * rate):], np.zeros(int(0.06 * rate), np.float32)])   # look-ahead
        ka, kr = 1 - math.exp(-1 / (0.035 * rate)), 1 - math.exp(-1 / (0.15 * rate))
        out, v = [], 0.0
        for g in gate.tolist():
            v += (g - v) * (ka if g > v else kr)
            out.append(v)
        return np.asarray(out, np.float32)

    def mixdown(self, duck_db=-10.0, sfx_duck_db=-3.0):
        """Duck the bed by duck_db (and sfx by sfx_duck_db) under speech and sum the buses.
        Works in place and consumes the mixer: call once."""
        if self.bed is None:
            raise RuntimeError('Mixer.mixdown() was already called')
        rate = 200
        curve = self.duck_curve(rate)
        pos = np.arange(len(curve)) * (SR // rate)
        for i in range(0, self.n, BLOCK):
            j = min(self.n, i + BLOCK)
            g = np.interp(np.arange(i, j), pos, curve).astype(np.float32)[:, None]
            self.bed[i:j] *= np.float32(10.0) ** (g * (duck_db / 20.0))
            self.bed[i:j] += self.fx[i:j] * np.float32(10.0) ** (g * (sfx_duck_db / 20.0))
            self.bed[i:j] += self.vo[i:j]
        out, self.bed, self.fx, self.vo = self.bed, None, None, None
        return out

# ================================================================== loudness, limiter, mastering

_KW = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
                [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]])


def loudness(stereo):
    """Integrated loudness in LUFS (ITU-R BS.1770 K-weighting with gating), computed in blocks."""
    hop = SR // 10
    nb = len(stereo) // hop
    if nb < 4:
        return float('-inf')
    ms = np.zeros(nb)
    zi = np.zeros((2, 2, 2))
    for i in range(0, nb * hop, 100 * hop):
        y, zi = signal.sosfilt(_KW, stereo[i:min(i + 100 * hop, nb * hop)], axis=0, zi=zi)
        k = len(y) // hop
        ms[i // hop:i // hop + k] = (y.reshape(k, hop, 2) ** 2).mean(axis=1).sum(axis=1)
    blk = (ms[:-3] + ms[1:-2] + ms[2:-1] + ms[3:]) / 4
    lk = -0.691 + 10 * np.log10(blk + 1e-12)
    if not (lk > -70).any():
        return float('-inf')
    rel = -0.691 + 10 * math.log10(blk[lk > -70].mean()) - 10
    return -0.691 + 10 * math.log10(blk[lk > max(rel, -70)].mean())


def true_peak(stereo):
    """True peak (linear) estimated with 4x oversampling."""
    pk = 0.0
    step = SR * 4
    for i in range(0, len(stereo), step):
        seg = stereo[max(0, i - 64):i + step + 64]
        pk = max(pk, float(np.abs(signal.resample_poly(seg, 4, 1, axis=0)).max()))
    return pk


def limit(x, ceiling):
    """Look-ahead peak limiter, in place: no sample exceeds `ceiling`.  The gain is computed at a 1 kHz
    control rate (instant attack reached over ~5 ms of look-ahead, ~120 ms release)."""
    n, hop = len(x), SR // 1000
    nb = -(-n // hop)
    pk = np.zeros(nb, np.float32)
    for i in range(0, n, BLOCK):
        seg = np.abs(x[i:i + BLOCK]).max(axis=1)
        k = -(-len(seg) // hop)
        seg = np.pad(seg, (0, k * hop - len(seg)))
        pk[i // hop:i // hop + k] = seg.reshape(k, hop).max(axis=1)
    need = np.minimum(1.0, ceiling / np.maximum(pk, 1e-9))
    if need.min() >= 1.0:
        return x
    kr = 1 - math.exp(-1 / 120.0)
    rel, v = [], 1.0
    for g in need.tolist():
        v += (1.0 - v) * kr
        if g < v:
            v = g
        rel.append(v)
    g = minimum_filter1d(np.asarray(rel), size=7, origin=-2, mode='nearest')      # min over [k-1, k+5]
    g = uniform_filter1d(g, size=5, origin=2, mode='nearest')                      # mean over [k-4, k]
    pos = np.arange(nb) * hop + (hop - 1) / 2
    for i in range(0, n, BLOCK):
        j = min(n, i + BLOCK)
        x[i:j] *= np.interp(np.arange(i, j), pos, g).astype(np.float32)[:, None]
    return x


def _write_wav(path, x):
    rng = np.random.default_rng(1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        for i in range(0, len(x), BLOCK):
            seg = x[i:i + BLOCK] * 32767.0
            seg = seg + (rng.random(seg.shape, dtype=np.float32) - rng.random(seg.shape, dtype=np.float32))   # TPDF dither
            w.writeframes(np.clip(np.round(seg), -32768, 32767).astype('<i2').tobytes())


def measure(path):
    """EBU R128 numbers of an audio (or video) file via ffmpeg: {'I': LUFS, 'TP': dBTP, 'LRA': LU}."""
    r = subprocess.run(['ffmpeg', '-nostats', '-hide_banner', '-i', path, '-vn', '-af', 'ebur128=peak=true', '-f', 'null', '-'],
                       capture_output=True, text=True)
    s = r.stderr[r.stderr.rfind('Summary:'):]
    out = {}
    for key, pat in (('I', r'I:\s+(-?[\d.]+|-?inf) LUFS'), ('LRA', r'LRA:\s+(-?[\d.]+) LU'), ('TP', r'Peak:\s+(-?[\d.]+|-?inf) dBFS')):
        m = re.search(pat, s)
        out[key] = float(m.group(1)) if m else float('nan')
    return out


def master(stereo, path, lufs=-16.0, tp=-1.0, inplace=False):
    """Normalise to `lufs` integrated loudness with true peak below `tp` dBTP, write a 48 kHz 16-bit stereo
    WAV and verify it with ffmpeg ebur128.  Returns {'I', 'TP', 'LRA', 'gain_db'}.
    inplace=True works on `stereo` itself (saves one episode-sized copy)."""
    x = stereo if inplace and stereo.dtype == np.float32 else np.array(stereo, np.float32)
    start = loudness(x)
    if not math.isfinite(start):
        _write_wav(path, x)
        return dict(measure(path), gain_db=0.0)
    ceiling = db(tp - 0.8)
    total = 0.0
    stats = {}
    for _ in range(3):                                       # outer loop: agree with ffmpeg's meter
        for _ in range(6):                                   # inner loop: gain -> limit -> re-measure
            now = loudness(x)
            x *= np.float32(db(lufs - now))
            total += lufs - now
            limit(x, ceiling)
            peak_db = 20 * math.log10(true_peak(x) + 1e-12)
            if peak_db >= tp - 0.05:
                ceiling *= db(tp - 0.2 - peak_db)
                continue
            if abs(loudness(x) - lufs) <= 0.15:
                break
        _write_wav(path, x)
        stats = measure(path)
        if abs(stats['I'] - lufs) <= 0.5 and stats['TP'] < tp:
            break
        if stats['TP'] >= tp:
            ceiling *= db(tp - 0.3 - stats['TP'])
        x *= np.float32(db(lufs - stats['I']))
        total += lufs - stats['I']
    stats['gain_db'] = round(total, 2)
    return stats
