#!/usr/bin/env python
"""Sound-kit tour and self-check.

    ../.venv/bin/python make_sound_test.py           # writes sound_test.wav (+ sound_test_mix.wav), prints the checks
    ../.venv/bin/python make_sound_test.py --bench   # times a simulated 9-minute episode mix, prints peak memory

sound_test.wav = every ambience (4 s), every SFX, every music bed (8 s) at nominal level, then a mastered
30 s mini-mix (radio -> power cut -> match -> counting -> whisper -> riser + sting) that shows the ducking.
"""
import os
import resource
import sys
import time
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from house import sound as S  # noqa: E402

VOICE_DIR = os.environ.get('HOUSE_DEMO_VOICE_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'voice'))


def load_voice(name):
    """A preview take, trimmed and levelled exactly like an episode voice line (voice.load_take)."""
    from house import voice
    return voice.load_take(os.path.join(VOICE_DIR, name + '_48k.wav'))


def dbfs(v):
    return 20 * np.log10(v + 1e-12)


def describe(name, x):
    assert x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == 2, name
    assert np.isfinite(x).all(), name + ': NaN/inf'
    assert np.abs(x).max() < 1.0, name + ': clips'
    assert abs(float(x.mean())) < 0.01, name + ': DC offset'
    print('  %-16s %6.2f s   rms %6.1f   peak %6.1f   %6.1f LUFS' % (
        name, len(x) / S.SR, dbfs(np.sqrt((x ** 2).mean())), dbfs(np.abs(x).max()), S.loudness(x)))


def tour():
    gap = np.zeros((int(0.3 * S.SR), 2), np.float32)
    parts, t = [], 0.0
    for title, reg, make in (('AMBIENCE (4 s each)', S.AMBIENCE, lambda f: f(4.0, seed=3)),
                             ('SFX', S.SFX, lambda f: f(seed=3)),
                             ('MUSIC (8 s each)', S.MUSIC, lambda f: f(8.0, seed=3))):
        print(title)
        for name, fn in reg.items():
            x = make(fn)
            describe('%s @%.1f' % (name, t), x)
            parts += [x, gap]
            t += (len(x) + len(gap)) / S.SR
    describe("count_ting wrong", S.count_ting(wrong=True))
    return np.concatenate(parts)


def mini_mix():
    m = S.Mixer(30.0)
    m.amb('room_night', 0, 30)
    m.amb('radio', 0, 9.05, fade=0.03)
    m.voice(2.0, load_voice('n2'), fx='narrator')
    m.sfx('switch_click', 9.0)
    m.sfx('thump', 9.05)
    m.amb('clock_tick', 9.6, 30, gain_db=3)
    m.amb('drone', 12, 27.0, fade=3.0, intensity=0.6)
    m.sfx('match_strike', 11.0)
    m.sfx('flame_puff', 11.0 + S.MATCH_FLARE_AT + 0.5)
    m.amb('lantern_hiss', 11.8, 30)
    for k in range(4):
        m.sfx('count_ting', 13.0 + 0.8 * k, step=k, pan=-0.5 + 0.3 * k)
    m.sfx('count_ting', 16.4, wrong=True, pan=0.6)
    m.voice(18.5, load_voice('thakuma'), gain_db=-3, fx='room')
    m.sfx('riser', 24.5, dur=2.5)
    m.sfx('sting', 27.0)
    m.sfx('heartbeat', 27.6, gain_db=-4, n=3)
    return m.mixdown()


def ducking_depth():
    """RMS of a steady bed while words are spoken vs before the speech (the voice bus is subtracted out)."""
    from scipy.ndimage import maximum_filter1d
    v = load_voice('n1')[:int(8 * S.SR)]
    bed = np.random.default_rng(0).standard_normal((int(16 * S.SR), 2)).astype(np.float32) * 0.03
    a, b = S.Mixer(16.0), S.Mixer(16.0)
    a.amb(bed, 0, 16, fade=0.0)
    for mx in (a, b):
        mx.voice(6.0, v)
    ducked = a.mixdown(duck_db=-10.0) - b.mixdown()
    spoken = np.zeros(len(ducked), bool)
    spoken[int(6 * S.SR):int(6 * S.SR) + len(v)] = maximum_filter1d(np.abs(v), int(0.1 * S.SR)) > 0.05
    spoken[:int(6.5 * S.SR)] = False                         # skip the attack
    before = ducked[int(1 * S.SR):int(5 * S.SR)]
    return dbfs(np.sqrt((before ** 2).mean())) - dbfs(np.sqrt((ducked[spoken] ** 2).mean()))


def bench():
    dur = 9 * 60.0
    t0 = time.time()
    m = S.Mixer(dur)
    rng = np.random.default_rng(5)
    beds = ['night', 'room_night', 'radio', 'clock_tick', 'drone', 'wind', 'pond', 'day_village', 'lantern_hiss', 'sub', 'fire']
    m.amb('night', 0, dur, gain_db=-6)                       # one bed under the whole episode
    for k in range(16):
        a = rng.uniform(0, dur - 70)
        m.amb(beds[k % len(beds)], a, a + rng.uniform(20, 70))
    for k, name in enumerate(['nostalgia', 'nostalgia_sad', 'dread', 'tension_pulse', 'dread', 'nostalgia', 'dread', 'end_card']):
        a = k * dur / 8
        m.music(name, a, a + rng.uniform(15, 60))
    names = list(S.SFX)
    for k in range(80):
        m.sfx(names[k % len(names)], rng.uniform(0, dur - 6), seed=k)
    lines = [load_voice(n) for n in ('n1', 'n2', 'n3', 'thakuma')]
    t = 3.0
    k = 0
    while t < dur - 30:
        m.voice(t, lines[k % 4], fx=('narrator', 'narrator', 'room', 'ghost')[k % 4])
        t += len(lines[k % 4]) / S.SR + rng.uniform(0.5, 6)
        k += 1
    t1 = time.time()
    mix = m.mixdown()
    t2 = time.time()
    stats = S.master(mix, '/tmp/claude_sound_bench.wav', inplace=True)
    t3 = time.time()
    print('9-minute mix: build %.1f s, mixdown %.1f s, master %.1f s, total %.1f s' % (t1 - t0, t2 - t1, t3 - t2, t3 - t0))
    print('voice lines %d, master %s' % (k, stats))
    print('peak RSS %.0f MB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))


if __name__ == '__main__':
    if '--bench' in sys.argv:
        bench()
        sys.exit()
    tour_ = tour()
    mix_path = os.path.join(HERE, 'sound_test_mix.wav')
    stats = S.master(mini_mix(), mix_path)
    print('mini-mix mastered:', stats)
    assert abs(stats['I'] + 16) <= 0.5 and stats['TP'] < -1.0, stats
    with wave.open(mix_path) as w:
        mastered = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).astype(np.float32) / 32768
    S._write_wav(os.path.join(HERE, 'sound_test.wav'), np.concatenate([tour_, mastered]))
    print('tour %.1f s + mini-mix %.1f s -> sound_test.wav' % (len(tour_) / S.SR, len(mastered) / S.SR))
    print('ducking depth under speech: %.1f dB' % ducking_depth())
