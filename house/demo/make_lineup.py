#!/usr/bin/env python
"""Reference sheet of the default cast: demo/cast_lineup.png.

    ../.venv/bin/python make_lineup.py

Bands, top to bottom: the family + villagers, turnarounds (front, 3/4, side, back), the ghosts, the pose /
gesture library (front and in other views), hand poses (palm side, back of the hand, holding props), facial
emotions and the lip-sync mouth shapes.  Flat lighting (no Renderer) so colours are the daylight albedo the
specs define.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from house.actor import Actor                                       # noqa: E402
from house.cast import CAST, villager                               # noqa: E402
from house.gfx import Canvas                                        # noqa: E402
from house.rig import EMOTIONS, HAND_POSES, SKIN, draw_hand         # noqa: E402
from house.stage import draw_prop                                   # noqa: E402
from house.text import put_text                                     # noqa: E402

WID, HEI = 2400, 3620
INK, PAPER = (52, 38, 34), (226, 208, 178)

cv = Canvas.new(WID, HEI, 1.0, alpha=False)
cv.clear(PAPER)


def band(y0, y1, title, fill=None, ink=INK):
    if fill is not None:
        cv.rect(0, y0, WID, y1 - y0, fill=fill)
    put_text(cv, title, 30, y0 + 30, 30, fill=ink, anchor='l')


def label(x, y, key, bn='', ink=INK, size=22):
    put_text(cv, key, x, y, size, fill=ink, bold=False)
    if bn:
        put_text(cv, bn, x, y + 28, 24, fill=ink)


def show(a, t=1.0, glow=True):
    a.draw(cv, t)
    if glow:
        a.draw_glow(cv, t)


# ------------------------------------------------------------------ 1. family + villagers
y = 470
band(0, 540, 'পরিবার ও গ্রামবাসী · family and villagers  (house.cast.CAST, villager(i, kind))')
cv.line([(0, y), (WID, y)], (150, 126, 100), 2)
family = [('tukai', 'টুকাই (১১)'), ('didi', 'দিদি (১৪)'), ('bhai', 'ভাই (৭)'), ('ma', 'মা'), ('baba', 'বাবা'), ('thakuma', 'ঠাকুমা'),
          ('dadu', 'দাদু')]
x = 130
for i, (k, bn) in enumerate(family):
    a = Actor(CAST[k], x, y)
    if k == 'tukai':
        a.gesture('wave', at=0, hold=None, side='r')
        a.emote('happy', 0)
    if k == 'didi':
        a.pose('hands_behind', at=0, dur=0)
        a.emote('happy', 0, smile=0.6)
    if k == 'ma':
        a.emote('happy', 0, smile=0.5)
    if k == 'baba':
        a.pose('hands_hips', at=0, dur=0)
    if k == 'thakuma':
        a.hold('lantern', 'r', lit=1.0, height=0.2)
    if k == 'dadu':
        a.gesture('point', at=0, hold=None, target=(x + 260, y - 330), side='r')
    show(a)
    label(x, y + 26, k, bn)
    x += 190
for j, kind in enumerate(('man', 'woman', 'oldman', 'boy', 'girl', 'oldwoman')):
    a = Actor(villager(j, kind), x + 20, y)
    show(a)
    label(x + 20, y + 26, f"villager({j}, '{kind}')", size=17)
    x += 152

# ------------------------------------------------------------------ 2. turnarounds
y0, y = 540, 990
band(y0, 1070, 'ঘুরে দাঁড়ানো · views: Actor(face=0 front, 0.5 three-quarter, 1 side, 2 back; negative = the other way), face_to() turns')
cv.line([(0, y), (WID, y)], (150, 126, 100), 2)
x = 105
for k in ('ma', 'tukai', 'dadu'):
    for fc, nm in ((0, 'front 0'), (0.5, '3/4  0.5'), (1, 'side 1'), (2, 'back 2')):
        a = Actor(CAST[k], x, y, face=fc)
        if k == 'dadu':
            a.hold('umbrella', 'r', height=0.15, swing=False)
        show(a)
        label(x, y + 26, f'{k} · {nm}', size=17)
        x += 176
    x += 100

# ------------------------------------------------------------------ 3. ghosts
y0, y = 1070, 1540
PALE = (214, 220, 240)
band(y0, 1610, 'ভূত · ghosts', fill=(22, 26, 48), ink=PALE)
cv.line([(0, y), (WID, y)], (60, 70, 104), 2)
x = 130
a = Actor(CAST['ghost_child'], x, y)
a.emote('blank', 0)
show(a)
label(x, y + 26, 'ghost_child', 'পুকুরের ছেলে', ink=PALE)
# the veiled bride: as she first appears (eyes dark), revealed (set('glow', 1)), and from the other sides
for dx, fc, glow, key, bn in ((235, 0, 0, 'ghost_bride', 'ঘোমটা-টানা বউ'), (450, 0.5, 1, "set('glow', 1)  · 3/4", 'চোখ জ্বলে'),
                              (650, 1, 0, 'side', ''), (850, 2, 0, 'back', '')):
    a = Actor(CAST['ghost_bride'], x + dx, y, face=fc)
    a.set('glow', float(glow), at=0, dur=0)
    if fc == 0.5:
        a.gesture('reach', at=0, hold=None, target=(x + dx + 190, y - 210), side='r', hand='open')
    show(a)
    label(x + dx, y + 26, key, bn, ink=PALE, size=20)
x = 1210
a = Actor(CAST['shadow_man'], x, y)
a.gesture('reach', at=0, hold=None, target=(x + 170, y - 250), side='r', hand='open')
show(a)
label(x, y + 26, 'shadow_man', 'লম্বা ছায়া', ink=PALE)
a = Actor(CAST['eyes'], x + 250, y)
show(a)
label(x + 250, y + 26, 'eyes', 'শুধু চোখ', ink=PALE)
a = Actor(CAST['ghost_child'], x + 470, y, pose='hug_knees')
show(a)
label(x + 470, y + 26, "pose='hug_knees'", ink=PALE, size=18)
a = Actor(CAST['shadow_man'], x + 620, y)
a.walk_to(x + 1500, at=0, sneak=True)
show(a, 1.4)
label(x + 760, y + 26, 'walk_to(..., sneak=True)', ink=PALE, size=18)
a = Actor(CAST['thakuma'], x + 1030, y)
a.react(0.0, source=(x + 700, y - 300))
show(a, 0.9)
label(x + 1030, y + 26, 'react(source=...)', 'ভয়!', ink=PALE, size=18)

# ------------------------------------------------------------------ 4. poses and gestures
y0 = 1610
band(y0, 2780, 'ভঙ্গি · poses (Actor.pose) and gestures (Actor.gesture / walk_to / hold / strike_match) - every one works in every view')
rows = [
    (1935, [('tukai', 'stand', {}, None, {}, 'stand'), ('ma', 'sit_cross', {}, None, {}, 'sit_cross'),
            ('didi', 'sit_cross', {'hands': 'lap'}, None, {}, "sit_cross(hands='lap')"), ('baba', 'sit_chair', {}, None, {}, 'sit_chair'),
            ('tukai', 'hug_knees', {}, None, {}, 'hug_knees'), ('didi', 'squat', {}, None, {}, 'squat'), ('ma', 'kneel', {}, None, {}, 'kneel'),
            ('bhai', 'hug_self', {}, None, {}, 'hug_self'), ('baba', 'arms_crossed', {}, None, {}, 'arms_crossed'),
            ('didi', 'stand_shy', {}, None, {}, 'stand_shy'), ('tukai', 'arms_up', {}, None, {}, 'arms_up'),
            ('dadu', 'hands_behind', {}, None, {}, 'hands_behind')]),
    (2325, [('tukai', 'stand', {}, 'point', {'target': (9999, 1300)}, 'point'), ('didi', 'stand', {}, 'wave', {}, 'wave'),
            ('ma', 'stand', {}, 'cover_mouth', {'both': True}, 'cover_mouth'), ('tukai', 'stand', {}, 'flinch', {'source': (9999, 1500)}, 'flinch'),
            ('didi', 'stand', {}, 'look_back', {'dir': -1}, 'look_back'), ('baba', 'stand', {}, 'rub_hands', {}, 'rub_hands'),
            ('thakuma', 'sit_cross', {}, 'talk', {}, 'talk'), ('tukai', 'sit_cross', {}, 'strike_match', {}, 'strike_match'),
            ('baba', 'stand', {}, 'hold', {}, "hold('lantern')"), ('didi', 'stand', {}, 'walk', {}, 'walk_to'),
            ('tukai', 'stand', {}, 'run', {}, 'walk_to(run=True)'), ('bhai', 'stand', {}, 'cling', {}, 'cling')]),
]
for y, items in rows:
    cv.line([(0, y), (WID, y)], (150, 126, 100), 2)
    for i, (who, pose, pkw, g, gkw, name) in enumerate(items):
        x = 110 + i * 192
        a = Actor(CAST[who], x, y, pose=pose, **pkw)
        t = 0.9
        if g == 'hold':
            a.hold('lantern', 'r', lit=1.0, height=0.6)
        elif g == 'strike_match':
            a.strike_match(at=0.0, box_side='r')
            t = 1.12
        elif g in ('walk', 'run'):
            a.pos.key(0, (x - 90, y), 0)
            a.walk_to(x + 600, at=0.0, run=(g == 'run'))
            t = 0.95 if g == 'walk' else 0.5
        elif g == 'cling':
            big = Actor(CAST['ma'], x + 62, y)
            big.look(a, 0)
            show(big, t)
            a.gesture('cling', at=0, hold=None, target=big, point='hip_l')
            a.emote('scared', 0)
        elif g:
            kw = dict(gkw)
            for k in ('target', 'source'):
                if k in kw:
                    kw[k] = (x + 300, y - 330)
            a.gesture(g, at=0.0, hold=None, **kw)
        show(a, t)
        label(x, y + 22, name, size=18)

# the same library seen from other sides
y = 2715
cv.line([(0, y), (WID, y)], (150, 126, 100), 2)


def cell(i):
    return 110 + i * 192


a = Actor(CAST['ma'], cell(0) - 100, y)                                  # profile walk
a.walk_to(cell(0) + 700, at=0.0)
show(a, 1.0)
label(cell(0), y + 22, 'walk_to: side view', size=18)
a = Actor(CAST['baba'], cell(1) - 10, y + 14)                            # walking away from the camera
a.walk_to(cell(1) + 30, y - 260, at=0.0)
show(a, 0.7)
label(cell(1), y + 22, 'walking away', size=18)
a = Actor(CAST['tukai'], cell(2) + 20, y - 150, scale=0.8)               # ... and toward it
a.walk_to(cell(2) - 10, y + 40, at=0.0)
show(a, 2.0)
label(cell(2), y + 22, 'walking toward', size=18)
a = Actor(CAST['thakuma'], cell(3), y, face=1, pose='sit_cross')
show(a)
label(cell(3), y + 22, 'sit_cross, face=1', size=18)
a = Actor(CAST['ma'], cell(4), y, face=1.7, pose='kneel')
show(a)
label(cell(4), y + 22, 'kneel, face=1.7', size=18)
a = Actor(CAST['didi'], cell(5), y, face=-1, pose='sit_chair')
show(a)
label(cell(5), y + 22, 'sit_chair, face=-1', size=18)
a = Actor(CAST['dadu'], cell(6), y, face=0.5)
a.hold('cup', 'r', height=0.4)
show(a)
label(cell(6), y + 22, "hold('cup')", size=18)
a = Actor(CAST['didi'], cell(7), y, face=-0.5)
a.hold('notebook', 'l', height=0.5)
show(a)
label(cell(7), y + 22, "hold('notebook')", size=18)
a = Actor(CAST['baba'], cell(8), y, face=1)
a.gesture('point', at=0, hold=None, target=(cell(8) + 300, y - 300), side='l')
show(a)
label(cell(8), y + 22, 'point, face=1', size=18)
a = Actor(CAST['tukai'], cell(9), y, face=2)
a.gesture('look_back', at=0, hold=None, dir=1)
show(a)
label(cell(9), y + 22, 'look_back, face=2', size=18)
a = Actor(CAST['thakuma'], cell(10), y)                                  # caught halfway through a turn
a.face_to(2, at=0.0, dur=0.8)
show(a, 0.55)
label(cell(10), y + 22, 'face_to(2), mid-turn', size=18)
a = Actor(CAST['ma'], cell(11), y, face=-1)
a.gesture('cover_mouth', at=0, hold=None)
a.emote('scared', 0)
show(a)
label(cell(11), y + 22, 'cover_mouth, face=-1', size=18)

# ------------------------------------------------------------------ 5. hands
y0 = 2780
band(y0, 3130, 'হাত · hand poses (rig.HAND_POSES): palm side, back of the hand, and props held at the grip point (Actor.hold)')
skin = SKIN['wheat']
for r, (y, back) in enumerate(((2920, False), (3070, True))):
    put_text(cv, 'back' if back else 'palm', 60, y - 30, 20, fill=INK, anchor='l')
    for i, hp in enumerate(HAND_POSES):
        x = 220 + i * 190
        cv.limb([(x, y + 40), (x, y - 8)], 34, skin)                    # forearm stub
        draw_hand(cv, hp, (x, y - 10), 180, 74, skin, 1.0, back=back)
        if not back:
            label(x + 78, y - 60, hp, size=22)


def held(x, prop, gy, hand='r', spec='didi', scale=2.0, **kw):
    """Close-up of a hand holding a prop: a framed cell centred on x with the grip point at height gy."""
    def make(px, py):
        a = Actor(CAST[spec], px, py, scale=scale)
        a.hold(prop, hand, swing=False, **kw)
        return a
    hx, hy = make(0, 0).point('grip_' + hand, 1.0)
    box = (x - 88, 2826, 176, 256)
    cv.rect(*box, fill=(236, 222, 196))
    with cv.clip(rect=box):
        show(make(x - hx, gy - hy), 1.0)
    cv.rect(*box, stroke=INK, lw=2)
    label(x, 3094, prop, size=20)


for i, (prop, gy, kw) in enumerate((('lantern', 2880, dict(lit=1.0, height=0.6)), ('match', 2990, dict(lit=1.0, height=0.6)),
                                    ('cup', 2990, dict(height=0.6)), ('notebook', 3010, dict(height=0.5)),
                                    ('kupi', 3000, dict(lit=1.0, height=0.6)))):
    held(1560 + i * 186, prop, gy, **kw)

# ------------------------------------------------------------------ 6. faces
y0 = 3130
band(y0, HEI, 'মুখ · emotions (Actor.emote), and the lip-sync mouth shapes voice.lip_track picks from the Bengali text of a line')


def face(spec, x, cy, name=None, viseme=None, scale=1.55, fc=0.0):
    """One head in a clipped cell centred on (x, cy)."""
    probe = Actor(spec, 0, 0, scale=scale, face=fc)
    hx, hy = probe.point('head', 2.0)
    a = Actor(spec, x - hx, cy - hy + 6, scale=scale, face=fc)
    if name:
        a.emote(name, 0, 0)
    if viseme:
        a.viseme(viseme, at=0.0, dur=0.0)
    with cv.clip(rect=(x - 68, cy - 82, 136, 160)):
        show(a, 2.0)


for i, e in enumerate(EMOTIONS):
    x = 105 + i * 140
    face(CAST['tukai' if i % 2 == 0 else 'didi'], x, 3258, name=e)
    label(x, 3350, e, size=20)
LIPS = (('closed', 'চুপ', 0), ('aa', 'আ', 0), ('i', 'ই', 0), ('u', 'উ', 0), ('e', 'এ', 0), ('o', 'ও', 0), ('mbp', 'প ফ ব ভ ম', 0),
        ('teeth', 'চ ছ জ ঝ স শ', 0), ('aa', 'আ · 3/4', 0.5), ('u', 'উ · 3/4', 0.5), ('mbp', 'ম · 3/4', 0.5), ('aa', 'আ · side', 1),
        ('u', 'উ · side', 1), ('teeth', 'স · side', 1))
for j, (nm, bn, fc) in enumerate(LIPS):
    x = 105 + j * 140
    face(CAST['ma'], x, 3470, viseme=nm, fc=fc, scale=1.7)
    put_text(cv, nm, x, 3560, 20, fill=INK, bold=False)
    put_text(cv, bn, x, 3588, 22, fill=INK)

out = os.path.join(HERE, 'cast_lineup.png')
cv.to_pil().save(out)
print(out)
