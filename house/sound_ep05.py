"""sound_ep05.py - sounds added for episode 5 «ঢেঁকিঘর» (registered on import, like sound_ep03.py).

SFX   'dhenki_thump'  the husking pedal's head landing in its mortar: a dead, NON-tonal impact (band-limited
                      noise: a short weight 70-180 Hz, dull timber 250-900 Hz, a 0.9-2.4 kHz contact) plus a
                      granular crunch of husks; tonal modes were tried first and read as a synthetic drum.  Peak -8 dBFS (same level as 'thump').
      'dhenki_creak'  the beam turning on its pivot peg as the head lifts: a short dry wood-on-wood rub
                      (~0.3 s), quiet.  Peak -20 dBFS.  Not used by ep05 (read as a hinge squeak).
"""
from __future__ import annotations

import numpy as np

from . import sound as S
from .sound import SR, _edges, _pan, _peak, _place, _rng, _t, bp, hp, lp


def dhenki_thump(seed=0, hard=1.0):
    rng = _rng(seed, 'dhenki')
    t = _t(0.45)
    att = np.minimum(1, t / 0.0025)
    # non-tonal on purpose (tonal modes read as a drum): a dense, dead timber impact into grain and earth
    n1, n2, n3 = (rng.standard_normal(len(t)) for _ in range(3))
    weight = bp(n1, 70, 180) * np.exp(-t * 55) * 0.3                    # the mass landing: short, no boom
    timber = bp(n2, 250, 900) * np.exp(-t * 40) * 1.0 * hard              # the dull wood body
    contact = bp(n3, 900, 2400) * np.exp(-t * 90) * 0.6 * hard            # the first touch: a woody clack
    crunch = hp(rng.standard_normal(len(t)), 3000) * np.exp(-t * 30) * 0.18
    crunch = lp(crunch * (rng.random(len(t)) < 0.25), 6500) * 0.7        # husks crushed: grains, not hiss
    damp = 0.25 * np.sin(2 * np.pi * (185 + 20 * rng.random()) * t) * np.exp(-t * 60)
    x = (weight + timber + contact + damp) * att + crunch
    return _peak(_pan(_edges(x.astype(np.float32), 0.0003, 0.05), 0.05 * (rng.random() - 0.5)), -8)


def dhenki_creak(seed=0, dur=0.32):
    rng = _rng(seed, 'dcreak')
    dur = dur * (0.85 + 0.3 * rng.random())
    t = _t(dur)
    # dry wood rubbing on a wooden peg: broadband friction 0.8-2.5 kHz, irregular grain, no pitch sweep
    n = rng.standard_normal(len(t))
    grain = np.abs(lp(rng.standard_normal(len(t)), 40))                  # slow irregular pressure
    x = bp(n, 800, 2500) * (0.3 + grain / (grain.max() + 1e-9))
    x += 0.4 * bp(n, 350, 700) * grain / (grain.max() + 1e-9)
    x *= np.sin(np.pi * t / dur) ** 1.2
    return _peak(_pan(x.astype(np.float32), 0.0), -20)


S.SFX.update(dhenki_thump=dhenki_thump, dhenki_creak=dhenki_creak)
