"""voice.py - voice lines: lines.json, WAV loading, duration estimates, lip-sync tracks, REQUESTS.md.

Workflow (voices are made by hand in Google AI Studio's speech playground, Gemini TTS):
  1. write `voice/lines.json`: [{"id": "t01", "speaker": "tukai", "voice": "Leda", "style": "frightened whisper, 11-year-old boy",
                                 "text_bn": "...", "text_en": "..."}, ...]
  2. `python episode.py --requests`  ->  voice/REQUESTS.md (lines grouped per speaker, with what is still missing)
  3. generate each line, save it as voice/<id>.wav (any sample rate, mono or stereo)
     - or record a whole speaker in one take and cut it:  python -m house.voice split take.wav t01 t02 t03 ...
  4. render again: shots re-time themselves to the real durations.
Lines without a WAV render with an estimated duration (about 2.6 Bengali words per second) and silence.

Lip-sync: lip_track(audio, text_bn) reads the mouth shapes off the Bengali text (bn_visemes) and times them on
the WAV (speech_segments + alignment); check a line with:  python -m house.voice lips voice/t01.wav "<text>"
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import wave
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

SR = 48000
WORDS_PER_SEC = 2.6
PEAK = 0.7                      # normalised speech peak (sound.py's beds are calibrated against this)


@dataclass
class Line:
    id: str
    speaker: str = 'narrator'
    voice: str = ''
    style: str = ''
    text_bn: str = ''
    text_en: str = ''
    audio: np.ndarray | None = None      # mono float32 @ SR, trimmed and normalised; None = no WAV yet
    dur: float = 0.0
    estimated: bool = True


def estimate_duration(text_bn: str) -> float:
    """Speaking time of a Bengali line: words / 2.6 per second plus pauses at punctuation."""
    words = [w for w in re.split(r'\s+', text_bn.strip()) if re.search(r'[ঀ-৿A-Za-z0-9]', w)]
    pauses = 0.16 * len(re.findall(r'[,;:—–-]', text_bn)) + 0.32 * len(re.findall(r'[।.!?…]+', text_bn))
    return max(0.7, len(words) / WORDS_PER_SEC + pauses)


def read_wav(path) -> np.ndarray:
    """Any WAV -> mono float32 at 48 kHz (falls back to ffmpeg for odd formats)."""
    try:
        with wave.open(path) as w:
            n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
            raw = w.readframes(n)
        if sw == 2:
            a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
        elif sw == 4:
            a = np.frombuffer(raw, np.int32).astype(np.float32) / 2147483648
        elif sw == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            a = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype(np.float32) / 8388608
        else:
            raise ValueError('sample width')
        if ch > 1:
            a = a.reshape(-1, ch).mean(axis=1)
        if sr != SR:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(SR, sr)
            a = resample_poly(a, SR // g, sr // g).astype(np.float32)
        return a
    except Exception:
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-'],
                             capture_output=True, check=True).stdout
        return np.frombuffer(out, np.float32).copy()


def _env(a, win):
    n = max(1, int(win))
    c = np.cumsum(np.concatenate([[0.0], a.astype(np.float64) ** 2]))
    e = np.sqrt(np.maximum(c[n:] - c[:-n], 0) / n)
    pad = len(a) - len(e)
    return np.concatenate([np.full(pad // 2, e[0] if len(e) else 0.0), e, np.full(pad - pad // 2, e[-1] if len(e) else 0.0)])


def trim(a, lead=0.06, tail=0.16, thr=0.025):
    """Cut leading / trailing silence, keep a little air, fade the ends.

    The gate is `thr` x the loudest 20 ms (about -32 dB; raised a little when the take has an audible noise
    floor), so soft onsets (স, হ, ছ) and whispered tails survive the cut.  An end that is still sounding where
    the audio stops - TTS takes often start on the first consonant or stop inside the last breath - gets a
    longer fade (20 ms in / 70 ms out) instead of the normal 8 ms, so it never clicks."""
    if len(a) < SR // 20:
        return a
    e = _env(a, SR * 0.02)
    top = float(e.max())
    if top <= 0:
        return a
    gate = max(top * thr, min(float(np.percentile(e, 5)) * 3.0, top * 0.05))
    idx = np.where(e > gate)[0]
    if not len(idx):
        return a
    i0, i1 = max(0, idx[0] - int(lead * SR)), min(len(a), idx[-1] + int(tail * SR))
    a = a[i0:i1].astype(np.float32, copy=True)
    k = int(0.02 * SR)
    hot_in = float(np.sqrt(np.mean(a[:k] ** 2))) > gate        # begins / ends inside sound?
    hot_out = float(np.sqrt(np.mean(a[-k:] ** 2))) > gate
    fi = min(int((0.020 if hot_in else 0.008) * SR), len(a) // 2)
    fo = min(int((0.070 if hot_out else 0.008) * SR), len(a) // 2)
    a[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    a[-fo:] *= np.cos(np.linspace(0, np.pi / 2, fo, dtype=np.float32)) ** 2
    return a


# ITU-R BS.1770 K-weighting at 48 kHz (same filter as sound.loudness)
_KW = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
                [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621]])
SPEECH_LEVEL = 0.254            # active-speech K-weighted RMS as a fraction of PEAK (0.7 -> -15 dBFS)


def speech_level(a) -> float:
    """K-weighted RMS (linear) of the active speech in a mono line: 20 ms frames within 20 dB of the loud
    ones, so pauses and breaths do not count.  0.0 for silence."""
    if len(a) < SR // 25:
        return 0.0
    from scipy.signal import sosfilt
    w = sosfilt(_KW, np.asarray(a, np.float64))
    hop = SR // 50
    nb = len(w) // hop
    ms = (w[:nb * hop].reshape(nb, hop) ** 2).mean(axis=1)
    top = float(np.percentile(ms, 95))
    if top < 1e-10:
        return 0.0
    return float(np.sqrt(ms[ms > top * 0.01].mean()))


WHISPER_BOOST_DB = 2.0          # a pure whisper is levelled this much hotter than voiced speech (see normalise)


def voiced_fraction(a) -> float:
    """Share (0..1) of the active speech frames that are voiced (have a pitch between 70 and 450 Hz).
    Normal speech is about 0.6-0.9, a true whisper under 0.15."""
    if len(a) < SR // 10:
        return 1.0
    x = np.asarray(a[:len(a) // 4 * 4], np.float64).reshape(-1, 4).mean(axis=1)    # 12 kHz is plenty for pitch
    sr = SR // 4
    win, hop = int(0.04 * sr), int(0.02 * sr)
    nb = (len(x) - win) // hop + 1
    if nb < 2:
        return 1.0
    idx = np.arange(win)[None, :] + hop * np.arange(nb)[:, None]
    fr = x[idx] - x[idx].mean(axis=1, keepdims=True)
    en = (fr ** 2).mean(axis=1)
    act = en > np.percentile(en, 95) * 0.01
    if not act.any():
        return 1.0
    fr = fr[act] * np.hanning(win)[None, :]
    sp = np.fft.rfft(fr, 2 * win, axis=1)
    ac = np.fft.irfft(np.abs(sp) ** 2, axis=1)[:, :win]
    ac /= ac[:, :1] + 1e-12
    lo, hi = sr // 450, sr // 70
    taper = 1.0 - np.arange(win) / win                       # undo the window's bias on long lags
    peak = (ac[:, lo:hi] / taper[None, lo:hi]).max(axis=1)
    return float((peak > 0.5).mean())


def normalise(a, peak=PEAK):
    """Level a line by loudness, not by its loudest sample: the K-weighted RMS of its active speech is set to
    peak x SPEECH_LEVEL (-15 dBFS for the default peak of 0.7, which leaves ordinary speech peaking around
    0.7).  Lines cut from one take, shouted lines and whispers then sit level with each other (peak
    normalising left them up to 8 dB apart).  Whispers measure as loud as voiced speech but are heard as
    quieter, so unvoiced lines get up to WHISPER_BOOST_DB more.  Rare peaks above 0.8 are soft-limited below 0.98."""
    lv = speech_level(a)
    if lv < 1e-5:
        p = np.percentile(np.abs(a), 99.9) if len(a) else 0
        return a if p < 1e-5 else np.clip(a * (peak / p), -0.98, 0.98).astype(np.float32)
    boost = WHISPER_BOOST_DB * float(np.clip((0.6 - voiced_fraction(a)) / 0.5, 0.0, 1.0))
    y = (np.asarray(a, np.float32) * np.float32(peak * SPEECH_LEVEL / lv * 10 ** (boost / 20)))
    knee, top = 0.8, 0.98
    m = np.abs(y)
    over = m > knee
    if over.any():
        y[over] = np.sign(y[over]) * (knee + (top - knee) * np.tanh((m[over] - knee) / (top - knee)))
    return y.astype(np.float32)


def load_take(path) -> np.ndarray:
    return normalise(trim(read_wav(path)))


def mouth_track(audio: np.ndarray, fps: float = 24.0):
    """Amplitude-only lip-sync (the fallback of lip_track when a line has no text): one
    (open, wide, teeth, press) tuple per video frame.  open 0..1 follows loudness (fast attack, ~70 ms
    release, gated); wide (-1 round 'O' .. +1 spread) follows the balance of high- vs low-formant energy,
    so shapes vary between vowels; teeth and press stay 0."""
    hop = SR / fps
    n = int(np.ceil(len(audio) / hop)) + 1
    win = int(SR * 0.045)
    amp = np.zeros(n, np.float32)
    wide = np.zeros(n, np.float32)
    window = np.hanning(2048).astype(np.float32)
    freqs = np.fft.rfftfreq(2048, 1 / SR)
    lo = (freqs > 250) & (freqs < 900)
    hi = (freqs > 1300) & (freqs < 3600)
    for i in range(n):
        c = int((i + 0.6) * hop)                       # look slightly ahead: the mouth leads the sound
        seg = audio[max(0, c - win // 2): c + win // 2]
        if len(seg) < 8:
            continue
        amp[i] = float(np.sqrt(np.mean(seg ** 2)))
        s = audio[max(0, c - 1024): c + 1024]
        if len(s) == 2048 and amp[i] > 1e-4:
            sp = np.abs(np.fft.rfft(s * window))
            a_lo, a_hi = float(sp[lo].sum()) + 1e-9, float(sp[hi].sum())
            wide[i] = np.clip((np.log10(a_hi / a_lo) + 0.55) * 1.6, -1, 1)
    ref = np.percentile(amp, 92) if amp.max() > 0 else 1.0
    o = np.clip(amp / max(ref, 1e-5), 0, 1.25) / 1.25
    o = np.where(o < 0.10, 0.0, o) ** 0.75
    out = np.zeros(n, np.float32)
    prev = 0.0
    for i in range(n):                                  # fast attack, slower release
        prev = o[i] if o[i] > prev else prev + (o[i] - prev) * 0.55
        out[i] = prev
    ws = np.convolve(wide, [0.25, 0.5, 0.25], 'same')
    return [(float(out[i]), float(ws[i]), 0.0, 0.0) for i in range(n)]


# ---------------------------------------------------------------------------------------------------
# text-driven lip-sync: Bengali text -> viseme units -> aligned to the WAV -> (open, wide, teeth, press)
# ---------------------------------------------------------------------------------------------------
ENV_RATE = 200                  # envelope samples per second used by speech_segments() / lip_track()
LIP_LEAD = 0.04                 # the mouth leads the sound by this many seconds

# mouth shapes (open, wide, teeth, press) - same numbers as rig.VISEMES for the shared names
LIP_SHAPES = {
    'aa': (0.85, 0.25, 0.0, 0.0), 'i': (0.30, 0.95, 0.5, 0.0), 'u': (0.26, -1.0, 0.0, 0.0),
    'e': (0.48, 0.65, 0.2, 0.0), 'o': (0.52, -0.75, 0.0, 0.0),
    'a': (0.56, -0.40, 0.0, 0.0),       # the inherent vowel (অ, [ɔ]): open-mid, a little rounded
    'ae': (0.72, 0.60, 0.15, 0.0),      # অ্যা / ্যা ([æ])
    'mbp': (0.0, 0.0, 0.0, 1.0), 'teeth': (0.16, 0.55, 1.0, 0.0),
    'cons': (0.22, 0.0, 0.1, 0.0),      # any other consonant: shape comes from the neighbouring vowels
    'sil': (0.0, 0.0, 0.0, 0.0),
}


class Unit(NamedTuple):
    """One step of a line's mouth movement (see bn_visemes)."""
    kind: str               # 'V' vowel | 'C' consonant | 'P' punctuation pause | 'W' word boundary
    vis: str                # key of LIP_SHAPES
    w: float                # nominal duration weight (a plain vowel is 1)
    label: str              # romanised label (debugging)
    rank: int = 0           # pauses: 1 comma / dash, 2 sentence end, 3 ellipsis
    loud: float = 0.0       # expected relative loudness 0..1   } used to line the units up with the WAV
    bright: float = 0.0     # expected share of hiss 0..1       }


_HAS = '্'                                        # hasanta
_RRA, _RHA, _YYA = 'ড়', 'ঢ়', 'য়'       # ড়  ঢ়  য়
_INDEP = {'অ': 'a', 'আ': 'aa', 'ই': 'i', 'ঈ': 'i', 'উ': 'u', 'ঊ': 'u', 'ঋ': 'ri', 'এ': 'e', 'ঐ': 'oi', 'ও': 'o', 'ঔ': 'ou'}
_SIGN = {'া': 'aa', 'ি': 'i', 'ী': 'i', 'ু': 'u', 'ূ': 'u', 'ৃ': 'ri',
         'ে': 'e', 'ৈ': 'oi', 'ো': 'o', 'ৌ': 'ou', 'ৗ': 'u'}
_MODS = 'ঁংঃ'                           # chandrabindu, anusvara, visarga
_VOWEL = {  # viseme -> (weight, loudness, hiss)
    'aa': (1.1, 1.0, 0.10), 'ae': (1.1, 1.0, 0.15), 'e': (1.0, 0.95, 0.18), 'o': (1.0, 0.95, 0.08),
    'a': (0.85, 0.95, 0.08), 'i': (0.9, 0.85, 0.22), 'u': (0.9, 0.85, 0.06)}
_CONS = {}                                             # consonant -> (label, viseme, loudness, hiss, weight)
for _ch, _lab in zip('পফবভ', ('p', 'ph', 'b', 'bh')):
    _CONS[_ch] = (_lab, 'mbp', 0.25, 0.25, 0.6)
_CONS['ম'] = ('m', 'mbp', 0.6, 0.10, 0.6)
for _ch, _lab in zip('চছজঝয', ('ch', 'chh', 'j', 'jh', 'j')):
    _CONS[_ch] = (_lab, 'teeth', 0.4, 0.85 if _lab.startswith('ch') else 0.6, 0.6)
for _ch in 'সশষ':
    _CONS[_ch] = ('sh', 'teeth', 0.5, 1.0, 0.65)
for _ch, _lab in zip('কখগঘটঠডঢতথদধৎ', ('k', 'kh', 'g', 'gh', 't', 'th', 'd', 'dh', 't', 'th', 'd', 'dh', 't')):
    _CONS[_ch] = (_lab, 'cons', 0.3, 0.3, 0.5)
for _ch, _lab in zip('নণঙঞলর' + _RRA + _RHA, ('n', 'n', 'ng', 'n', 'l', 'r', 'r', 'rh')):
    _CONS[_ch] = (_lab, 'cons', 0.7, 0.12, 0.45)
_CONS['হ'] = ('h', 'cons', 0.5, 0.4, 0.4)
_CONS[_YYA] = ('y', 'cons', 0.8, 0.12, 0.35)
del _ch, _lab

_PAUSE_W = {1: 1.6, 2: 3.2, 3: 4.5}                    # pause weights (in vowel lengths)
_PAUSE_S = {1: 0.16, 2: 0.32, 3: 0.45}                 # ... and seconds, for lines without a WAV
_PAUSE_LABEL = {1: ',', 2: '|', 3: '...'}


def _norm_bn(s: str) -> str:
    """Canonical code points: precomposed ড় ঢ় য় and ো ৌ, no zero-width joiners."""
    return (s.replace('ড়', _RRA).replace('ঢ়', _RHA).replace('য়', _YYA)
            .replace('ো', 'ো').replace('ৌ', 'ৌ')
            .replace('‌', '').replace('‍', ''))


# words whose final inherent vowel is pronounced ("o") although the general rule would drop it
_FINAL_O = {_norm_bn(w) for w in (
    'বড় ছোট ভাল মত যত তত কত এত অত শত গত মৃত নত ঘন যেন কেন হেন তব মম '
    'হল ছিল গেল এল দিল নিল খেল পেল হত যেত দিত নিত খেত পেত আসত '
    'এগার তের পনের ষোল সতের আঠার').split()}
# verb stems: stem + ল (simple past) / stem + ত (habitual past) end in "o" (বলল, করল, থাকত ...)
_VERB_STEMS = {_norm_bn(w) for w in (
    'বল কর দেখ বস পড় উঠ থাক লাগ চল হাস কাঁদ শুন খুল ধর মার রাখ ডাক ভাব জান পার আস ফির নাম কাঁপ জ্বল নিভ '
    'ছুট বুঝ কাট ফেল তুল খুঁজ ঢুক ঘুর জাগ ভাঙ হাঁট লিখ পৌঁছ সর নড় ঝুঁক মিল গুন বাজ থাম ডুব ভাস নিভ কাট ছাড় '
    'দাঁড়া তাকা পালা ঘুমা লুকা চেঁচা জানা দেখা শোনা বাড়া হারা ফুরা এগো পিছো বের চমক').split()}


def _suffix_like(aks, k) -> bool:
    """Does akshara k start a common ending (verb ending, classifier, plural)?  Before those the stem's
    inherent vowel is dropped: বস-লাম, গুন-লে, থাক-তে, কর-ছি, লোক-টা, চার-জন, আম-রা, ঘর-গুলো."""
    a = aks[k]
    if len(a['cl']) != 1:
        return False
    c, v, last = a['cl'][0], a['v'], k == len(aks) - 1
    if c == 'ল':
        return True
    if c == 'ত':
        return v in ('e', 'aa', 'o', 'i')
    if c == 'ছ':
        return v in ('i', 'e', 'o')
    if c == 'ব':
        return v in ('e', 'o', 'i') and k >= len(aks) - 2
    if c == 'ট':
        return v in ('aa', 'i', 'u')
    if c == 'গ':
        return v == 'u'
    if c == 'ক':
        return v == 'e' and last
    if c == 'দ':
        return v == 'e'
    if c == 'র':
        return v == 'aa' and last
    if c == 'ন':
        return v == 'i' and last
    if c == 'জ':                                        # -জন
        return a['inh'] and k + 1 == len(aks) - 1 and aks[k + 1]['cl'] == ['ন'] and aks[k + 1]['v'] is None
    return False


def _bn_word(word: str) -> list:
    """One Bengali word -> units.  Works akshara by akshara (consonant cluster + vowel)."""
    w, n, i, aks = word, len(word), 0, []
    while i < n:                                        # --- 1. split into aksharas
        ch = w[i]
        if ch in _INDEP:
            ak = dict(cl=[], v=_INDEP[ch], inh=False, dead=False, mods='')
            i += 1
            if w[i:i + 2] == _HAS + 'য':                # অ্যা, এ্যা = [æ]
                i += 2
                ak['v'] = 'ae'
                if i < n and w[i] == 'া':
                    i += 1
        elif ch in _CONS:
            cl = [ch]
            i += 1
            while i + 1 < n and w[i] == _HAS and w[i + 1] in _CONS:
                cl.append(w[i + 1])
                i += 2
            ak = dict(cl=cl, v=None, inh=False, dead=cl[-1] == 'ৎ', mods='')
            if i < n and w[i] == _HAS:                  # explicit hasanta: no vowel
                ak['dead'] = True
                i += 1
            if i < n and w[i] in _SIGN:
                ak['v'] = _SIGN[w[i]]
                i += 1
        elif ch in _SIGN:                               # stray vowel sign
            ak = dict(cl=[], v=_SIGN[ch], inh=False, dead=False, mods='')
            i += 1
        else:
            if ch in _MODS and aks:
                aks[-1]['mods'] += ch
            i += 1
            continue
        while i < n and w[i] in _MODS:
            ak['mods'] += w[i]
            i += 1
        aks.append(ak)
    if not aks:
        return []

    def bare(a):
        return a['v'] is None and not a['dead'] and bool(a['cl'])

    # --- 2. inherent vowels.  Heuristics (Bengali spelling does not mark them):
    #   * first akshara keeps it;  * the last one drops it (রাত, মাস, চারজন) unless the word is a single
    #     akshara, ends in a conjunct (গল্প, শান্ত) / ং ঃ / হ / -িত, or is a listed word or verb form
    #     (বড়, ছিল, গেল, বলল, থাকত ...) - then it is "o";  য় at the end is a glide without a vowel;
    #   * in the middle it is dropped only after a vowel and before a common ending (see _suffix_like),
    #     the same consonant again (উনিশশো) or the particles ও / ই (আজও).
    last = aks[-1]
    if bare(last):
        cl, keep = last['cl'], None
        if len(aks) == 1:
            keep = 'a'
        elif cl[-1] == _YYA and len(cl) == 1:
            keep = None
        elif len(cl) >= 2 and (cl[-1] == 'ট' and cl[-2] != 'ষ' or cl[-2:] in (['ন', 'ড'], ['র', 'ড'])):
            keep = None                                  # loan words: কারেন্ট, পোস্ট, কার্ড
        elif w in _FINAL_O or len(cl) >= 2 or cl[-1] == 'হ' or '\u0983' in aks[-2]['mods']:
            keep = 'o'
        elif 'ং' in last['mods'] or 'ঃ' in last['mods']:
            keep = 'a'
        elif cl[-1] in 'লত' and w[:-1] in _VERB_STEMS:
            keep = 'o'
        elif len(aks) >= 3 and w.endswith('িত'):
            keep = 'o'
        last['v'], last['inh'], last['dead'] = keep, keep is not None, keep is None
    for k in range(len(aks) - 1):
        a = aks[k]
        if not bare(a):
            continue
        a['v'], a['inh'] = 'a', True
        if k == 0 or len(a['cl']) != 1 or a['mods']:
            continue
        nxt = aks[k + 1]
        if bare(nxt):
            nxt = dict(nxt, v='a', inh=True)
            probe = aks[:k + 1] + [nxt] + aks[k + 2:]
        else:
            probe = aks
        if aks[k - 1]['v'] is None or nxt['v'] is None:
            continue
        particle = not nxt['cl'] and nxt['v'] in ('o', 'i') and k + 1 == len(aks) - 1     # আজও, এখনই
        if _suffix_like(probe, k + 1) or nxt['cl'][:1] == a['cl'] or particle:
            a['v'], a['inh'], a['dead'] = None, False, True

    # --- 3. units
    out = []
    for k, a in enumerate(aks):
        cl, j, yaphala = a['cl'], 0, False
        while j < len(cl):
            c = cl[j]
            nx = cl[j + 1] if j + 1 < len(cl) else ''
            if (c == 'ক' and nx == 'ষ') or (c == 'জ' and nx == 'ঞ'):          # ক্ষ = kkh, জ্ঞ = gg
                out.append(Unit('C', 'cons', 0.7, 'kkh' if c == 'ক' else 'gg', 0, 0.3, 0.3))
                j += 2
                continue
            if j > 0:
                silent = (c == 'য'                                            # য-ফলা: doubles the consonant
                          or (c == 'ব' and cl[j - 1] not in 'মবল')            # ব-ফলা: silent (স্ব, দ্ব, ত্ব, জ্ব)
                          or (c == 'ম' and cl[j - 1] in 'দতসশষ')              # ম-ফলা: silent (পদ্ম, আত্মা, স্মৃতি)
                          or c == cl[j - 1])                                  # doubled letter
                if silent:
                    yaphala = yaphala or c == 'য'
                    if out and out[-1].kind == 'C':
                        out[-1] = out[-1]._replace(w=out[-1].w + 0.3)
                    j += 1
                    continue
            lab, vis, loud, bright, wt = _CONS[c]
            if c == 'র' and len(cl) > 1:                                      # রেফ / র-ফলা: a quick flap
                wt = 0.3
            out.append(Unit('C', vis, wt, lab, 0, loud, bright))
            j += 1
        v = a['v']
        if yaphala and (v == 'aa' or (a['inh'] and k == 0)):                  # ব্যা-, ব্যথা = [bæ]
            v = 'ae'
        if v == 'ri':
            out.append(Unit('C', 'cons', 0.3, 'r', 0, 0.7, 0.12))
            v = 'i'
        for vv, scale in {'oi': (('o', 0.7), ('i', 0.6)), 'ou': (('o', 0.7), ('u', 0.6))}.get(v, ((v, 1.0),) if v else ()):
            wt, loud, bright = _VOWEL[vv]
            if a['inh'] and vv == 'o':
                wt = 0.8
            out.append(Unit('V', vv, wt * scale, vv, 0, loud, bright))
        if 'ং' in a['mods']:
            out.append(Unit('C', 'cons', 0.4, 'ng', 0, 0.65, 0.1))
        if 'ঃ' in a['mods']:
            out.append(Unit('C', 'cons', 0.3, 'h', 0, 0.3, 0.4))
    return out


_LATIN = {'a': 'aa', 'e': 'e', 'i': 'i', 'o': 'o', 'u': 'u', 'y': 'i'}
_TOKEN = re.compile(r'([ঀ-৥ৰ-৿‌‍]+)|([০-৯0-9]+)|([A-Za-z]+)'
                    r'|(\.{2,}|…+)|([।॥.!?]+)|([,;:—–]|\s+-+\s+)|([\s-]+)|(.)', re.S)


def bn_visemes(text_bn: str) -> list:
    """Bengali text -> list of Unit (see the class): what the mouth has to do, in order.

    Vowels (independent letters and signs): অ / inherent vowel 'a' (open-mid, rounded-ish), আ 'aa' wide open,
    ই ঈ 'i' spread, উ ঊ 'u' tight round, এ 'e', ও 'o', ঐ = o+i, ঔ = o+u, ঋ = r+i, অ্যা / ্যা 'ae'.
    Consonants: প ফ ব ভ ম -> 'mbp' (lips pressed); চ ছ জ ঝ স শ ষ and য -> 'teeth'; everything else 'cons'
    (neutral: takes its shape from the vowels around it).  Conjuncts carry no vowel inside; য-ফলা, silent
    ব-ফলা / ম-ফলা and doubled letters lengthen the consonant; রেফ and র-ফলা are short; ক্ষ and জ্ঞ are neutral;
    ং is a short nasal, ঃ a breath, ঁ nothing.  Inherent vowels are kept or dropped by the heuristics in
    _bn_word (they cannot be read off the spelling; expect the odd miss such as দরজা).
    Punctuation becomes 'P' units with rank 1 (, ; : dash), 2 (। ? !) or 3 (… ...); spaces and hyphens become
    'W' word boundaries of zero length.  Digits and Latin words get neutral syllables.  Leading and trailing
    pauses are dropped (takes are trimmed)."""
    out, pend = [], -1                                   # pend: rank of the boundary waiting to be written
    for m in _TOKEN.finditer(_norm_bn(text_bn or '')):
        word, digits, latin, ell, stop, comma, space, _other = m.groups()
        units = []
        if word:
            units = _bn_word(word)
        elif digits:
            for _ in digits:
                units += [Unit('C', 'cons', 0.5, 'd', 0, 0.3, 0.3), Unit('V', 'a', 0.9, 'a', 0, 0.95, 0.08)]
        elif latin:
            for ch in latin.lower():
                if ch in _LATIN:
                    wt, loud, bright = _VOWEL[_LATIN[ch]]
                    units.append(Unit('V', _LATIN[ch], wt * 0.8, ch, 0, loud, bright))
                elif ch in 'bpm':
                    units.append(Unit('C', 'mbp', 0.6, ch, 0, 0.3, 0.2))
                elif ch in 'szcjxfv':
                    units.append(Unit('C', 'teeth', 0.6, ch, 0, 0.45, 0.9))
                else:
                    units.append(Unit('C', 'cons', 0.45, ch, 0, 0.5, 0.2))
        else:
            rank = 3 if ell else 2 if stop else 1 if comma else 0 if space else -1
            if rank >= 0 and out:
                pend = max(pend, rank)
            continue
        if not units:
            continue
        if out and pend < 0:
            pend = 0
        if pend == 0:
            out.append(Unit('W', 'sil', 0.0, ' '))
        elif pend > 0:
            out.append(Unit('P', 'sil', _PAUSE_W[pend], _PAUSE_LABEL[pend], pend))
        pend = -1
        out += units
    return out


def _features(audio, sr=SR):
    """Loudness envelope (RMS, 20 ms window) and a brightness measure (RMS of the first difference over
    RMS: ~0.1 for voiced vowels, ~0.8 for hiss), both at ENV_RATE."""
    x = np.asarray(audio, np.float64)
    hop = max(1, int(round(sr / ENV_RATE)))
    n = len(x) // hop + 1
    c = np.arange(n) * hop
    a0, a1 = np.clip(c - 2 * hop, 0, len(x)), np.clip(c + 2 * hop, 0, len(x))
    cnt = np.maximum(a1 - a0, 1)
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    e = np.sqrt(np.maximum(cs[a1] - cs[a0], 0) / cnt)
    d = np.diff(x, prepend=x[:1]) * (sr / 48000.0)
    cd = np.concatenate([[0.0], np.cumsum(d * d)])
    ed = np.sqrt(np.maximum(cd[a1] - cd[a0], 0) / cnt)
    return e, ed / (e + 0.02 * (float(e.max()) if n else 1.0) + 1e-9)


def _smooth(a, n):
    """Hann-weighted moving average over n samples (same length)."""
    n = int(n)
    if n < 3 or len(a) < 2:
        return np.asarray(a, np.float64)
    k = np.hanning(n + 2)[1:-1]
    pad = n // 2
    return np.convolve(np.pad(a, (pad, n - 1 - pad), mode='edge'), k / k.sum(), 'valid')


def _segments(env, min_gap=0.09, min_len=0.04):
    if not len(env) or float(env.max()) < 1e-5:
        return []
    es = _smooth(env, 3)
    ref, floor = float(np.percentile(es, 95)), float(np.percentile(es, 2))
    on = min(max(0.08 * ref, 3.0 * floor), 0.3 * ref)
    off = 0.6 * on
    hot = es > on                                        # hysteresis: start above `on`, last while above `off`
    warm = es > off
    d = np.diff(np.concatenate([[0], warm.astype(np.int8), [0]]))
    runs = [(a, b) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if hot[a:b].any()]
    segs = []
    for a, b in runs:
        t0, t1 = a / ENV_RATE, b / ENV_RATE
        if segs and t0 - segs[-1][1] < min_gap:
            segs[-1] = (segs[-1][0], t1)
        else:
            segs.append((t0, t1))
    keep = [s for s in segs if s[1] - s[0] >= min_len]
    return keep or segs[:1]


def speech_segments(audio, sr=SR, min_gap=0.09, min_len=0.04):
    """Where somebody is speaking: ([(t0, t1), ...] in seconds, loudness envelope at ENV_RATE).
    Works on energy alone (threshold adapted to the take's level and noise floor, with hysteresis), so
    whispers count; gaps shorter than min_gap (stop closures) are bridged, blips shorter than min_len dropped."""
    env, _ = _features(audio, sr)
    return _segments(env, min_gap, min_len), env


def _groups(units):
    """Index ranges of the words [(u0, u1)] and the rank of the boundary after each word but the last."""
    words, bounds, u0 = [], [], None
    for i, u in enumerate(units):
        if u.kind in 'PW':
            if u0 is not None:
                words.append((u0, i))
                bounds.append(u.rank)
                u0 = None
        elif u0 is None:
            u0 = i
    if u0 is not None:
        words.append((u0, len(units)))
    return words, bounds[:len(words) - 1]


def _assign(weights, bounds, segs):
    """Give each audio segment a run of words: dynamic programme that puts the punctuation on the silences
    (a silence in a take nearly always is a comma or a sentence end, the heavier the mark the surer) and
    otherwise keeps the share of text per segment close to the segment's share of speaking time (every
    segment gets a bonus for its drawn-out last syllable).  -> [(first word, one past last word)] per segment."""
    n, m = len(weights), len(segs)
    W = np.concatenate([[0.0], np.cumsum(weights)])
    D = [b - a for a, b in segs]
    tail = 0.8                                           # phrase-final lengthening, in vowel lengths
    Wt, Dt = float(W[-1]) + tail * m, float(sum(D))
    gaps = [segs[j + 1][0] - segs[j][1] for j in range(m - 1)]
    reward = (0.0, 1.2, 2.0, 2.4)
    INF = 1e18
    f = [[INF] * (n + 1) for _ in range(m + 1)]
    back = [[0] * (n + 1) for _ in range(m + 1)]
    f[0][0] = 0.0
    for j in range(1, m + 1):
        share = math.log(D[j - 1] / Dt)
        for b in range(j, n - (m - j) + 1):
            best, arg = INF, j - 1
            for a in range(j - 1, b):
                if f[j - 1][a] >= INF:
                    continue
                c = f[j - 1][a] + (math.log((W[b] - W[a] + tail) / Wt) - share) ** 2
                if j > 1:
                    c -= reward[bounds[a - 1]] * min(0.5 + gaps[j - 2] / 0.5, 1.0)
                if c < best:
                    best, arg = c, a
            f[j][b], back[j][b] = best, arg
    cuts, b = [], n
    for j in range(m, 0, -1):
        a = back[j][b]
        cuts.append((a, b))
        b = a
    return cuts[::-1]


def _layout(units, runs, segs):
    """Spread the units of each run [(u0, u1)] over its segment in proportion to their weights
    (the last vowel before a pause is held longer).  -> spans [(t0, t1)] per unit (pauses fill the gaps)."""
    spans = [None] * len(units)
    for (u0, u1), (t0, t1) in zip(runs, segs):
        w = [0.0 if units[i].kind in 'PW' else units[i].w for i in range(u0, u1)]
        for i in range(u1 - 1, u0 - 1, -1):
            if units[i].kind == 'V':
                w[i - u0] *= 1.35
                break
        tot = sum(w) or 1.0
        t = t0
        for i in range(u0, u1):
            d = (t1 - t0) * w[i - u0] / tot
            spans[i] = (t, t + d)
            t += d
    prev = 0.0
    for i in range(len(units)):                          # pauses between runs take the gap
        if spans[i] is None:
            nxt = next((spans[j][0] for j in range(i + 1, len(units)) if spans[j] is not None), prev)
            spans[i] = (prev, max(prev, nxt))
        prev = spans[i][1]
    return spans


def _anchor(units, spans, runs, segs, bright):
    """Coarse alignment on hiss: sibilants and affricates (স শ চ ছ, less reliably জ) show up as bursts of
    brightness in a voiced take.  Match the 'teeth' units of each segment to those bursts (in order, each
    at most 0.25 s from where the proportional layout put it; unmatched ones are skipped) and stretch the
    stretches between them to fit."""
    spans = list(spans)
    G = ENV_RATE
    for (u0, u1), (t0, t1) in zip(runs, segs):
        i0, i1 = int(t0 * G), min(int(t1 * G) + 1, len(bright))
        hot = bright[i0:i1] > 0.55
        d = np.diff(np.concatenate([[0], hot.astype(np.int8), [0]]))
        marks = []
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b - a >= 0.02 * G:
                wgt = bright[i0 + a:i0 + b]
                c = t0 + float((np.arange(a, b) * wgt).sum() / wgt.sum()) / G
                if marks and c - marks[-1] < 0.05:
                    continue
                marks.append(c)
        teeth = [i for i in range(u0, u1) if units[i].vis == 'teeth' and spans[i][1] > spans[i][0]]
        if not marks or not teeth:
            continue
        cen = [0.5 * (spans[i][0] + spans[i][1]) for i in teeth]
        skip_u = [0.5 if units[i].bright > 0.8 else 0.3 for i in teeth]
        P, Q, INF = len(teeth), len(marks), 1e9
        f = [[INF] * (Q + 1) for _ in range(P + 1)]
        how = [[0] * (Q + 1) for _ in range(P + 1)]
        f[0] = [0.35 * q for q in range(Q + 1)]
        how[0] = [2] * (Q + 1)
        for i in range(1, P + 1):
            f[i][0], how[i][0] = f[i - 1][0] + skip_u[i - 1], 1
            for q in range(1, Q + 1):
                dist = abs(cen[i - 1] - marks[q - 1]) / 0.25
                opts = (f[i - 1][q - 1] + dist if dist <= 1.0 else INF, f[i - 1][q] + skip_u[i - 1], f[i][q - 1] + 0.35)
                how[i][q] = min(range(3), key=opts.__getitem__)
                f[i][q] = opts[how[i][q]]
        pairs, i, q = [], P, Q
        while i > 0 or q > 0:
            h = how[i][q]
            if h == 0:
                pairs.append((cen[i - 1], marks[q - 1]))
                i, q = i - 1, q - 1
            elif h == 1:
                i -= 1
            else:
                q -= 1
        pairs = [(t0, t0)] + pairs[::-1] + [(t1, t1)]
        while len(pairs) > 2:                            # no stretch may be squeezed or pulled beyond 2.5x
            slope = [(pairs[k + 1][1] - pairs[k][1]) / max(pairs[k + 1][0] - pairs[k][0], 1e-6) for k in range(len(pairs) - 1)]
            bad = [k for k, sl in enumerate(slope) if not 0.4 <= sl <= 2.5]
            if not bad:
                break
            near = {k for b in bad for k in (b, b + 1) if 0 < k < len(pairs) - 1}
            pairs.pop(max(near, key=lambda k: abs(pairs[k][1] - pairs[k][0])))
        if len(pairs) > 2:
            xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
            for i in range(u0, u1):
                a, b = spans[i]
                spans[i] = (float(np.interp(a, xs, ys)), float(np.interp(b, xs, ys)))
    return spans


def _warp(units, spans, runs, segs, env, bright, band=9):
    """Fine alignment: inside each segment, slide the unit boundaries by at most +-90 ms so that expected
    loud / quiet / hissy stretches (vowels, stop closures, sibilants) sit on the matching stretches of the
    WAV.  Band-limited dynamic time warping between the expected and the measured (loudness, brightness)
    profiles at 100 Hz; every unit keeps at least 40 % of its length."""
    r = ENV_RATE // 100
    L, B = env[::r], bright[::r]
    spans = list(spans)
    ks = np.arange(-band, band + 1)
    for (u0, u1), (t0, t1) in zip(runs, segs):
        i0, i1 = int(round(t0 * 100)), min(int(round(t1 * 100)), len(L) - 1)
        T = i1 - i0 + 1
        idx = [i for i in range(u0, u1) if spans[i][1] > spans[i][0]]
        if T < 12 or len(idx) < 2:
            continue
        tt = t0 + np.arange(T) / 100.0
        ends = np.array([spans[i][1] for i in idx])
        which = np.minimum(np.searchsorted(ends, tt, side='right'), len(idx) - 1)
        eL = _smooth(np.array([units[i].loud for i in idx])[which], 5)
        eB = _smooth(np.array([units[i].bright for i in idx])[which], 5)
        aL, aB = L[i0:i1 + 1], B[i0:i1 + 1]
        J = np.arange(T)[:, None] + ks[None, :]
        ok = (J >= 0) & (J < T)
        Jc = np.clip(J, 0, T - 1)
        C = (eL[:, None] - aL[Jc]) ** 2 + 0.6 * (eB[:, None] - aB[Jc]) ** 2 + 0.03 * (ks[None, :] / band) ** 2
        C[~ok] = 1e9
        nk = len(ks)
        Dm = np.full((T, nk), 1e9)
        arg = np.zeros((T, nk), np.int8)
        Dm[0, band] = C[0, band]
        big = np.array([1e9])
        for i in range(1, T):                            # steps of 0, 1 or 2 audio frames per expected frame
            p = Dm[i - 1]
            cand = np.stack([np.concatenate([p[1:], big]) + 0.012, p, np.concatenate([big, p[:-1]]) + 0.012])
            a = np.argmin(cand, axis=0)
            Dm[i] = C[i] + cand[a, np.arange(nk)]
            arg[i] = a
        k, path = band, np.zeros(T)
        for i in range(T - 1, -1, -1):
            path[i] = i + ks[k]
            k += (1, 0, -1)[arg[i, k]]
            k = min(max(k, 0), nk - 1)
        path = np.maximum.accumulate(np.clip(path, 0, T - 1))
        bnd = [spans[idx[0]][0]] + [spans[i][1] for i in idx]
        new = [t0 + float(np.interp((b - t0) * 100.0, np.arange(T), path)) / 100.0 for b in bnd]
        new[0], new[-1] = bnd[0], bnd[-1]
        mind = [0.4 * (bnd[q + 1] - bnd[q]) for q in range(len(idx))]
        for q in range(len(idx) - 1):                    # keep every unit at least 40 % of its length
            new[q + 1] = max(new[q + 1], new[q] + mind[q])
        for q in range(len(idx) - 1, 0, -1):
            new[q] = min(new[q], new[q + 1] - mind[q])
        for q, i in enumerate(idx):
            spans[i] = (new[q], new[q + 1])
        for i in range(u0, u1):                          # zero-length units (word boundaries) follow along
            if i not in idx:
                p = next((spans[j][1] for j in range(i - 1, u0 - 1, -1) if j in idx), t0)
                spans[i] = (p, p)
    return spans


def _unit_shapes(units):
    """Target (open, wide, teeth, press) per unit: vowels from LIP_SHAPES; consonants borrow the lip
    rounding / spread and part of the jaw opening from the vowels next to them (coarticulation)."""
    n = len(units)
    prev_v, nxt_v, last = [None] * n, [None] * n, None
    for i, u in enumerate(units):
        if u.kind == 'P':
            last = None
        elif u.kind == 'V':
            last = LIP_SHAPES[u.vis]
        prev_v[i] = last
    last = None
    for i in range(n - 1, -1, -1):
        u = units[i]
        if u.kind == 'P':
            last = None
        elif u.kind == 'V':
            last = LIP_SHAPES[u.vis]
        nxt_v[i] = last
    out = []
    for i, u in enumerate(units):
        base = LIP_SHAPES[u.vis]
        if u.kind != 'C':
            out.append(base)
            continue
        a, b = prev_v[i] or nxt_v[i], nxt_v[i] or prev_v[i]
        if a is None:
            out.append(base)
            continue
        op, wd = 0.5 * (a[0] + b[0]), 0.35 * a[1] + 0.65 * b[1]
        if u.vis == 'mbp':
            out.append((0.0, 0.5 * wd, 0.0, 1.0))
        elif u.vis == 'teeth':
            out.append((base[0], 0.5 * base[1] + 0.5 * wd, 1.0, 0.0))
        else:
            out.append((min(0.34, max(0.10, 0.55 * op)), wd, 0.12, 0.0))
    return out


def _render(units, spans, segs, n, fps, dur, env=None):
    """Units + their time spans -> n frames of (open, wide, teeth, press)."""
    G = ENV_RATE
    N = int(math.ceil(dur * G)) + 3
    shapes = _unit_shapes(units)
    tgt = np.zeros((4, N))
    lips = []
    for u, sh, (a, b) in zip(units, shapes, spans):
        if b <= a or u.kind in 'PW':
            continue
        i0, i1 = int(round(a * G)), max(int(round(b * G)), int(round(a * G)) + 1)
        tgt[:, i0:i1] = np.array(sh)[:, None]
        if u.vis == 'mbp':
            lips.append((a, b))
    for a, b in lips:                                    # lip closures last, at least ~65 ms long
        c, h = 0.5 * (a + b), max(0.0325, 0.5 * (b - a))
        i0, i1 = max(0, int(round((c - h) * G))), int(round((c + h) * G))
        tgt[0, i0:i1], tgt[2, i0:i1], tgt[3, i0:i1] = 0.0, 0.0, 1.0
    op, wd, te = (_smooth(tgt[k], 19) for k in range(3))          # ~95 ms Hann = about two frames of blending
    pr = np.clip(_smooth(tgt[3], 9) * 1.15, 0, 1)
    mask = np.zeros(N)
    for a, b in segs:
        mask[max(0, int((a - 0.01) * G)): int((b + 0.02) * G) + 1] = 1.0
    mask = _smooth(mask, 15)
    if env is not None and len(env):
        es = _smooth(np.pad(env, (0, max(0, N - len(env))))[:N], 7)
        act = es[mask > 0.5]
        ref = float(np.percentile(act, 90)) if len(act) else float(es.max())
        g = np.clip(np.sqrt(es / max(ref, 1e-6)), 0, 1.15)
    else:                                                # no WAV: steady voice, a little livelier per syllable
        g = np.full(N, 0.85)
        for q, (u, (a, b)) in enumerate(zip(units, spans)):
            if u.kind == 'V':
                g[int(a * G): int(b * G) + 1] = 0.72 + 0.26 * ((q * 7919 % 13) / 12.0)
        g = _smooth(g, 15)
    op = np.clip(op * (0.4 + 0.8 * g) * (1.0 - pr) * mask, 0, 1)
    wd, te, pr = wd * mask, te * mask * (1.0 - pr), pr * mask
    t = np.arange(n) / fps + LIP_LEAD                    # the mouth leads the sound
    x = np.arange(N) / G
    out = np.stack([np.interp(t, x, c, right=0.0) for c in (op, wd, te, pr)], axis=1)
    for a, b in lips:                                    # a closure must be seen: one frame fully pressed,
        f = (0.5 * (a + b) - LIP_LEAD) * fps             # its nearer neighbour half pressed
        i = int(round(f))
        if 0 <= i < n:
            out[i, 3], out[i, 0], out[i, 2] = max(out[i, 3], 0.92), min(out[i, 0], 0.03), min(out[i, 2], 0.1)
            j = i + (1 if f > i else -1)
            if 0 <= j < n and out[j, 3] < 0.5 and out[j, 0] < 0.5:
                out[j, 3], out[j, 0] = 0.5, min(out[j, 0], 0.2)
    out[-1] = 0.0
    out[np.abs(out) < 0.004] = 0.0
    return [tuple(round(float(v), 3) for v in row) for row in out]


def lip_align(audio, text_bn, dur=None):
    """The alignment behind lip_track: -> dict(units, spans [(t0, t1) per unit], segs, env, bright, dur)
    or None when the text has nothing to pronounce (or the take is silent).  Useful for debugging plots."""
    units = bn_visemes(text_bn)
    words, bounds = _groups(units)
    if not words:
        return None
    if audio is None or len(audio) < 16:                 # no WAV yet: time the line from the text alone
        dur = float(dur) if dur else estimate_duration(text_bn)
        phrases, u0 = [], 0
        for i, u in enumerate(units + [Unit('P', 'sil', 0, '', 2)]):
            if u.kind == 'P':
                phrases.append((u0, i))
                u0 = i + 1
        pauses = [_PAUSE_S[units[b].rank] for _, b in phrases[:-1]]
        lead, tail = 0.04, min(0.2, 0.08 * dur)
        k = min(1.0, 0.45 * dur / max(sum(pauses), 1e-6))
        pauses = [p * k for p in pauses]
        speak = dur - lead - tail - sum(pauses)
        wts = [sum(units[i].w for i in range(a, b)) for a, b in phrases]
        segs, t = [], lead
        for q, wgt in enumerate(wts):
            d = speak * wgt / sum(wts)
            segs.append((t, t + d))
            t += d + (pauses[q] if q < len(pauses) else 0.0)
        return dict(units=units, spans=_layout(units, phrases, segs), segs=segs, env=None, bright=None, dur=dur)
    env, bright = _features(audio)
    segs = _segments(env)
    if not segs:
        return None
    dur = len(audio) / SR
    while len(segs) > len(words):                        # more bursts than words: bridge the shortest gaps
        j = min(range(len(segs) - 1), key=lambda q: segs[q + 1][0] - segs[q][1])
        segs[j:j + 2] = [(segs[j][0], segs[j + 1][1])]
    wts = [sum(units[i].w for i in range(a, b)) for a, b in words]
    runs = [(words[a][0], words[b - 1][1]) for a, b in _assign(wts, bounds, segs)]
    spans = _layout(units, runs, segs)
    # measured profiles, normalised: loudness relative to the local syllable peaks, brightness to the take
    es = _smooth(env, 5)
    hood = int(0.30 * ENV_RATE) | 1
    pad = np.pad(es, hood // 2, mode='edge')
    peak = np.lib.stride_tricks.sliding_window_view(pad, hood).max(axis=1)
    loud = np.clip(es / np.maximum(_smooth(peak, hood), 0.2 * float(np.percentile(es, 95)) + 1e-6), 0, 1) ** 0.7
    act = np.zeros(len(env), bool)
    for a, b in segs:
        act[int(a * ENV_RATE): int(b * ENV_RATE) + 1] = True
    bs = _smooth(bright, 5)
    lo, hi = np.percentile(bs[act], [10, 97]) if act.any() else (0.0, 1.0)
    br = np.clip((bs - lo) / max(hi - lo, 1e-6), 0, 1)
    if float(np.median(bright[act])) < 0.3:              # a voiced take (in whispers everything hisses)
        spans = _anchor(units, spans, runs, segs, br)
    spans = _warp(units, spans, runs, segs, loud, br)
    return dict(units=units, spans=spans, segs=segs, env=env, bright=br, dur=dur)


def _flap(n):
    """Text-less, voice-less placeholder: plain flapping."""
    return [(max(0.0, 0.45 + 0.4 * math.sin(i * 1.9) * math.sin(i * 0.53 + 1)), 0.6 * math.sin(i * 0.7), 0.0, 0.0)
            for i in range(n - 1)] + [(0.0, 0.0, 0.0, 0.0)]


def lip_track(audio, text_bn='', fps: float = 24.0, dur=None):
    """Lip-sync track for one voice line: a list with one (open, wide, teeth, press) tuple per video frame
    (open = jaw 0..1, wide = -1 rounded .. +1 spread, teeth = teeth showing, press = lips pressed together).

    The Bengali text says WHICH shapes the mouth makes (bn_visemes), the WAV says WHEN: the words are dealt
    out over the take's active segments (speech_segments; heavy punctuation lands on the long silences),
    the sounds of each segment are spread by nominal length and then nudged onto the matching loud / quiet /
    hissy stretches, and the jaw opening is scaled by the loudness, so silences are closed and loud
    syllables open wider.  Lip closures for প ফ ব ভ ম are always visible for a frame or more; the mouth
    leads the sound by 40 ms.
      audio None    -> the same shapes timed from the text alone over `dur` seconds (placeholder lines)
      text_bn empty -> amplitude-only fallback (mouth_track)."""
    al = lip_align(audio, text_bn, dur)
    if audio is not None and len(audio) >= 16:
        n = int(np.ceil(len(audio) / (SR / fps))) + 1
        if al is None:
            return mouth_track(audio, fps)
    else:
        n = int((float(dur) if dur else estimate_duration(text_bn or '')) * fps) + 1
        if al is None:
            return _flap(n)
    return _render(al['units'], al['spans'], al['segs'], n, fps, al['dur'], al['env'])


class VoiceBank:
    """lines.json + the WAVs next to it."""

    def __init__(self, voice_dir, tempo=None, cache_dir=None):
        """tempo: None | a factor | {speaker or line id or 'default': factor} - takes are time-stretched at
        load (pitch kept, ffmpeg rubberband; 1.07 = 7 % faster); the WAV files are never touched.
        cache_dir: where the stretched takes are kept between runs."""
        self.dir = voice_dir
        self.tempo, self.cache_dir = tempo, cache_dir
        self.lines: dict[str, Line] = {}
        path = os.path.join(voice_dir, 'lines.json')
        if os.path.exists(path):
            for d in json.load(open(path, encoding='utf-8')):
                self.lines[d['id']] = Line(**{k: d.get(k, '') for k in ('id', 'speaker', 'voice', 'style', 'text_bn', 'text_en')})
        self._loaded = set()

    def add(self, id, speaker='narrator', text_bn='', text_en='', voice='', style=''):
        """Define a line in Python instead of lines.json."""
        self.lines[id] = Line(id, speaker, voice, style, text_bn, text_en)
        return self.lines[id]

    def get(self, id) -> Line:
        ln = self.lines[id]
        if id not in self._loaded:
            self._loaded.add(id)
            p = os.path.join(self.dir, id + '.wav')
            if os.path.exists(p) and os.path.getsize(p) > 2000:
                ln.audio = load_take(p)
                k = self.tempo_of(ln)
                if abs(k - 1.0) > 0.004:
                    ln.audio = self._stretched(ln, p, k)
                ln.dur = len(ln.audio) / SR
                ln.estimated = False
            else:
                ln.dur = estimate_duration(ln.text_bn)
        return ln

    def tempo_of(self, ln) -> float:
        tp = self.tempo
        if tp is None:
            return 1.0
        if isinstance(tp, dict):
            return float(tp.get(ln.id, tp.get(ln.speaker, tp.get('default', 1.0))))
        return float(tp)

    def _stretched(self, ln, path, k):
        """The trimmed take of a line played k times faster at the same pitch (cached as .npy)."""
        import subprocess
        cache = None
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            cache = os.path.join(self.cache_dir, f'{ln.id}_{k:.3f}_{int(os.path.getmtime(path))}_{os.path.getsize(path)}.npy')
            if os.path.exists(cache):
                return np.load(cache)
        r = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0',
                            '-af', f'rubberband=tempo={k:.4f}:transients=smooth:formant=preserved',
                            '-f', 'f32le', '-ar', str(SR), '-ac', '1', 'pipe:1'],
                           input=np.asarray(ln.audio, np.float32).tobytes(), capture_output=True)
        out = np.frombuffer(r.stdout, np.float32).copy()
        if r.returncode != 0 or len(out) < 0.5 * len(ln.audio) / k:
            return ln.audio                                   # no rubberband in this ffmpeg: keep the take as it is
        n = int(round(len(ln.audio) / k))
        out = out[:n] if len(out) >= n else np.concatenate([out, np.zeros(n - len(out), np.float32)])
        f = min(len(out), int(0.01 * SR))
        out[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
        if cache:
            np.save(cache, out)
        return out

    def missing(self):
        return [i for i in self.lines if self.get(i).estimated]

    def export_requests(self, path=None):
        """Write voice/REQUESTS.md: every line grouped per speaker, ready to paste into the TTS playground."""
        path = path or os.path.join(self.dir, 'REQUESTS.md')
        by = {}
        for ln in self.lines.values():
            by.setdefault(ln.speaker, []).append(ln)
        miss = set(self.missing())
        out = ['# Voice requests', '',
               'Generate each line in Google AI Studio (speech playground, Gemini TTS), download it and save it as',
               '`voice/<id>.wav` (any sample rate). Lines marked ☐ are still missing; ☑ already have a WAV.',
               'A whole speaker can also be recorded in one take (paste the "one take" block, leave the blank lines so',
               'there is a clear pause between lines) and cut with:',
               '', '    python -m house.voice split <take.wav> <id> <id> ...   (run inside the episode folder)', '',
               f'Total: {len(self.lines)} lines, {len(miss)} missing.', '']
        for sp, lines in by.items():
            voices = sorted({l.voice for l in lines if l.voice})
            out += [f'## {sp}  ({len(lines)} lines, {sum(l.id in miss for l in lines)} missing)', '']
            if voices:
                out.append('Voice: ' + ', '.join(voices))
            out.append('')
            for l in lines:
                box = '☐' if l.id in miss else '☑'
                out += [f'### {box} `{l.id}`' + (f' — style: {l.style}' if l.style else ''), '', '```', l.text_bn, '```']
                if l.text_en:
                    out.append(f'_{l.text_en}_')
                out.append('')
            todo = [l for l in lines if l.id in miss]
            if len(todo) > 1:
                out += ['One take for the missing lines (' + ' '.join(l.id for l in todo) + '):', '', '```']
                out += ['\n\n'.join(l.text_bn for l in todo), '```', '']
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(out))
        return path


def split_take(path, n, min_gap=0.18):
    """Cut one long take into n lines at its n-1 longest silences.  Returns a list of mono arrays.

    A silence is a stretch at least `min_gap` long that stays about 30 dB under the loudest speech; each cut
    falls in the middle of one, so every line keeps its own breath tail, then trim() removes the rest and
    normalise() levels the lines against each other."""
    a = read_wav(path)
    if n <= 1:
        return [normalise(trim(a))]
    e = _env(a, SR * 0.03)
    quiet = e < e.max() * 0.03
    d = np.diff(quiet.astype(np.int8))
    starts, ends = list(np.where(d == 1)[0] + 1), list(np.where(d == -1)[0] + 1)
    if quiet[0]:
        starts = [0] + starts
    if quiet[-1]:
        ends = ends + [len(a)]
    gaps = [(s, e2) for s, e2 in zip(starts, ends) if s > 0 and e2 < len(a) and (e2 - s) / SR >= min_gap]
    gaps = sorted(sorted(gaps, key=lambda g: g[0] - g[1])[:n - 1])
    if len(gaps) < n - 1:
        raise ValueError(f'{path}: found only {len(gaps) + 1} phrases, expected {n} '
                         f'(leave a clear pause between lines when recording, or lower min_gap)')
    cuts = [0] + [(s + e2) // 2 for s, e2 in gaps] + [len(a)]
    return [normalise(trim(a[cuts[i]:cuts[i + 1]])) for i in range(n)]


def write_wav(path, a):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'split':
        ids = sys.argv[3:]
        os.makedirs('voice', exist_ok=True)
        for i, seg in zip(ids, split_take(sys.argv[2], len(ids))):
            write_wav(os.path.join('voice', i + '.wav'), seg)
            print(f'voice/{i}.wav  {len(seg) / SR:.2f}s')
    elif len(sys.argv) >= 3 and sys.argv[1] == 'lips':           # python -m house.voice lips <wav> "<bengali text>"
        audio = load_take(sys.argv[2]) if sys.argv[2] not in ('-', '') else None
        text = sys.argv[3] if len(sys.argv) > 3 else ''
        al = lip_align(audio, text)
        if al:
            print('units: ' + ' '.join(f'{u.label}[{a:.2f}-{b:.2f}]' if u.kind in 'VC' else u.label.strip() or '_'
                                        for u, (a, b) in zip(al['units'], al['spans'])))
            print('segments: ' + ' '.join(f'{a:.2f}-{b:.2f}' for a, b in al['segs']))
        print('frame  time   open   wide  teeth  press')
        for i, (o, w, te, pr) in enumerate(lip_track(audio, text)):
            print(f'{i:5d} {i / 24.0:5.2f}  {o:5.2f}  {w:5.2f}  {te:5.2f}  {pr:5.2f}  ' + '#' * int(round(o * 20)) + ('  M' if pr > 0.5 else ''))
    else:
        print(__doc__)
