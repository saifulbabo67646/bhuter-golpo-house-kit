"""cast.py - the default cast (CharacterSpec presets) for 1990s rural West Bengal winter stories.

    from house.cast import CAST, villager
    tukai = CAST['tukai']
    mashi = CAST['ma'].but(name='mashi', bottom_col=(150, 90, 130), border_col=(230, 200, 120))
    crowd = [villager(i) for i in range(6)]

Family:  tukai (narrator as a boy, ~11), didi (elder girl cousin, ~14), bhai (little brother, ~7),
         ma, baba, thakuma (white sari, glasses), dadu.
Ghosts:  ghost_child (wet, pond weed), ghost_bride (veiled, red-border sari), shadow_man (tall thin
         silhouette with glowing eyes), eyes (only a pair of glowing eyes in the dark).
"""
from __future__ import annotations

from .gfx import hash01
from .rig import CharacterSpec

CAST = {
    'tukai': CharacterSpec('tukai', age='child', skin='wheat', hair='short', top='sweater', top_col=(198, 152, 62),
                           trim_col=(150, 96, 40), bottom='halfpant', bottom_col=(64, 74, 108), extras=('monkey_cap',),
                           cap_col=(58, 120, 92), seed=1),
    'didi': CharacterSpec('didi', age='teen', skin='fair', hair='braid', top='kameez', top_col=(192, 96, 124),
                          bottom='salwar', bottom_col=(236, 226, 210), orna=(240, 220, 150), shawl=None,
                          extras=('ribbons', 'bindi'), feet='sandal', seed=2),
    'bhai': CharacterSpec('bhai', age='tot', skin='wheat', hair='short', top='sweater', top_col=(188, 72, 60),
                          trim_col=(240, 226, 190), bottom='halfpant', bottom_col=(70, 60, 54), extras=('blush', 'muffler'),
                          seed=3),
    'ma': CharacterSpec('ma', age='adult', skin='wheat', hair='bun', top='blouse', top_col=(150, 44, 54), bottom='sari',
                        bottom_col=(64, 118, 124), border_col=(214, 170, 70), pallu=True, extras=('bindi', 'sindoor', 'bangles'),
                        seed=4),
    'baba': CharacterSpec('baba', age='adult', skin='brown', hair='side_part', top='shirt', top_col=(226, 222, 206),
                          bottom='lungi', bottom_col=(70, 110, 140), shawl=(124, 98, 72), extras=('moustache',), build=1.1,
                          feet='sandal', seed=5),
    'thakuma': CharacterSpec('thakuma', age='elder', skin='wheat', hair='bun', hair_col=(226, 224, 218), top='blouse',
                             top_col=(236, 232, 222), bottom='sari', bottom_col=(238, 234, 224), border_col=(170, 50, 48),
                             pallu=True, ghomta=0.5, extras=('glasses',), seed=6),
    'dadu': CharacterSpec('dadu', age='elder', skin='brown', hair='bald', hair_col=(214, 212, 206), top='kurta',
                          top_col=(232, 226, 208), bottom='dhuti', bottom_col=(240, 238, 230), border_col=(150, 60, 50),
                          shawl=(146, 112, 84), extras=('glasses', 'moustache'), feet='sandal', seed=7),
    # ---- ghosts
    'ghost_child': CharacterSpec('ghost_child', age='child', skin='ghost', hair='wet', hair_col=(18, 22, 30), top='frock',
                                 top_col=(176, 196, 204), trim_col=(120, 146, 160), bottom='skirt', bottom_col=(176, 196, 204),
                                 eyes='hollow', extras=('weed', 'drip'), outline=(30, 40, 58), self_light=(0.16, 0.22, 0.30),
                                 eye_glow=(200, 236, 255), seed=11),
    # the veiled bride: ghomta pulled down to the nose (eyes hidden, dark lips and chin showing in its shadow),
    # red border round the veil and the sari, loose hair over the chest, red-tipped fingers.  Her eyes are
    # there but dark: bride.set('glow', 1.0, at=t, dur=0.4) lights them through the veil for the scare.
    'ghost_bride': CharacterSpec('ghost_bride', age='adult', skin='pale', hair='long', hair_col=(16, 14, 20), top='blouse',
                                 top_col=(128, 20, 28), bottom='sari', bottom_col=(214, 212, 210), border_col=(170, 22, 28),
                                 pallu=True, ghomta=0.85, extras=('bangles', 'alta'), height=312, build=0.86, limb=1.08,
                                 outline=(40, 30, 40), self_light=(0.14, 0.17, 0.24), eye_glow=(255, 90, 60), glow=0.0, seed=12),
    'shadow_man': CharacterSpec('shadow_man', age='adult', height=390, build=0.62, limb=1.22, head=0.78, hair='bald',
                                top='bare', bottom='pajama', flat=(10, 9, 20), eyes='none', eye_glow=(255, 236, 190), seed=13),
    'eyes': CharacterSpec('eyes', age='adult', hair='bald', top='bare', bottom='pajama', flat=(0, 0, 0), alpha=0.0,
                          eyes='none', eye_glow=(255, 240, 200), seed=14),
}

_TOPS = [(170, 80, 60), (90, 120, 90), (200, 170, 110), (110, 100, 140), (160, 120, 80), (70, 110, 130), (190, 110, 120)]
_SHAWLS = [(120, 96, 70), (150, 60, 50), (90, 100, 80), (170, 150, 120), None, (100, 80, 110)]


def villager(i=0, kind=None) -> CharacterSpec:
    """A generic villager, varied by index.  kind: 'man' | 'woman' | 'boy' | 'girl' | 'oldman' | 'oldwoman' (default: cycles)."""
    kind = kind or ('man', 'woman', 'oldman', 'boy', 'woman', 'man', 'girl', 'oldwoman')[i % 8]
    r = lambda k: hash01(i, 100 + k)
    skin = ('wheat', 'brown', 'dark', 'fair')[int(r(1) * 4)]
    top = _TOPS[int(r(2) * len(_TOPS))]
    shawl = _SHAWLS[int(r(3) * len(_SHAWLS))]
    if kind == 'man':
        return CharacterSpec(f'villager{i}', age='adult', skin=skin, hair=('side_part', 'short')[int(r(4) * 2)], top=('shirt', 'kurta', 'vest')[int(r(5) * 3)],
                             top_col=(228, 222, 204) if r(6) < 0.5 else top, bottom=('lungi', 'dhuti')[int(r(7) * 2)],
                             bottom_col=(80 + 80 * r(8), 100 + 40 * r(9), 110 + 40 * r(10)) if r(7) < 0.5 else (236, 232, 222),
                             shawl=shawl, extras=(('moustache',) if r(11) < 0.6 else ()) + (('monkey_cap',) if r(12) < 0.25 else ()),
                             cap_col=(110, 70, 60), build=0.9 + 0.3 * r(13), seed=100 + i)
    if kind == 'woman':
        return CharacterSpec(f'villager{i}', age='adult', skin=skin, hair='bun', top='blouse', top_col=top, bottom='sari',
                             bottom_col=(120 + 100 * r(4), 90 + 90 * r(5), 90 + 80 * r(6)), border_col=(210, 170, 80) if r(7) < 0.5 else (150, 40, 40),
                             pallu=True, ghomta=0.5 if r(8) < 0.5 else 0.0, extras=('bindi', 'bangles'), seed=100 + i)
    if kind == 'oldman':
        return CharacterSpec(f'villager{i}', age='elder', skin=skin, hair='bald', hair_col=(214, 212, 206), top='kurta', top_col=(230, 224, 206),
                             bottom='dhuti', bottom_col=(238, 236, 228), shawl=shawl or (130, 104, 80), extras=('moustache',) + (('glasses',) if r(4) < 0.5 else ()),
                             seed=100 + i)
    if kind == 'oldwoman':
        return CharacterSpec(f'villager{i}', age='elder', skin=skin, hair='bun', hair_col=(222, 220, 214), top='blouse', top_col=(234, 230, 220),
                             bottom='sari', bottom_col=(236, 232, 222), border_col=(60, 60, 70), pallu=True, ghomta=0.5, seed=100 + i)
    if kind == 'girl':
        return CharacterSpec(f'villager{i}', age='child', skin=skin, hair='pigtails', top='frock', top_col=top, trim_col=(250, 244, 230),
                             bottom='skirt', bottom_col=top, extras=('blush',), seed=100 + i)
    return CharacterSpec(f'villager{i}', age='child', skin=skin, hair='short', top='sweater', top_col=top, bottom='halfpant',
                         bottom_col=(70, 70, 90), seed=100 + i)
