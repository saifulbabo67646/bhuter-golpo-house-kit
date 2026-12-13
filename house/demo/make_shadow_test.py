#!/usr/bin/env python
"""Shadow test sheet: demo/shadow_test.png  (wall shadows per plane + ground shadows).

    ../.venv/bin/python make_shadow_test.py            # the sheet
    ../.venv/bin/python make_shadow_test.py --time     # ms per frame with / without the new shadows

Each function stages one Scene by hand; copy-paste starting points for episodes:
  room_depths    auto size from depth: against the wall, mid-room, by the lamp, camera side
  room_bulb      a hanging bulb (Light with ground=): short shadows low on the wall
  courtyard      lantern in the yard: shadows on the house wall skip the windows
  lane_moon      moon shadows + a lantern on the ground, clear night
  ghat_fog       the same idea in fog: moon shadows nearly gone, lantern shadows stay
  yard_dusk      long sun shadows at dusk, short ones by day (right half)
"""
import os
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from house import CAST, Renderer, Scene, make_set   # noqa: E402


def room_depths():
    sc = Scene(make_set('tin_room', 'night', door_open=True))
    lamp = sc.prop('lantern', 640, 640, lit=1.0, handle_up=False)
    spots = (('ma', 330, 486), ('didi', 500, 560), ('baba', 800, 612), ('tukai', 960, 690))
    for name, x, y in spots:
        a = sc.actor(CAST[name], x, y)
        a.look(lamp, 0)
        sc.shadow(a, lamp)                     # k / spread / blur from the depths
    sc.actors[2].gesture('point', at=0, hold=None, target=(1100, 300), side='r')
    return sc, 1.0


def room_bulb():
    sc = Scene(make_set('tin_room', 'night'))
    bulb = sc.light(640, 120, radius=420, flicker_=0.3, ground=600)
    for name, x, y in (('thakuma', 420, 540), ('dadu', 700, 560), ('bhai', 900, 640)):
        a = sc.actor(CAST[name], x, y)
        sc.shadow(a, bulb)
    return sc, 1.0


def courtyard():
    sc = Scene(make_set('courtyard', 'night'))
    lamp = sc.prop('lantern', 800, 640, lit=1.0, handle_up=False)
    for name, x, y in (('ma', 1010, 540), ('didi', 520, 560), ('tukai', 700, 690)):
        a = sc.actor(CAST[name], x, y)
        a.look(lamp, 0)
        sc.shadow(a, lamp)
    sc.cam.cut(x=800, y=380, zoom=1.0)
    return sc, 1.0


def lane_moon():
    sc = Scene(make_set('village_lane', 'night'))
    cx, cy = sc.set.anchors['centre']
    sc.prop('lantern', cx - 40, cy + 30, lit=1.0, handle_up=False)
    for i, (name, dx, dy) in enumerate((('baba', -190, 10), ('tukai', 110, 40), ('dadu', 460, 0), ('didi', -520, 30))):
        sc.actor(CAST[name], cx + dx, cy + dy)
    sc.cam.cut(x=cx, y=400, zoom=1.0)
    return sc, 1.0


def ghat_fog():
    sc = Scene(make_set('pond_ghat', 'fog_night'))
    gx, gy = sc.set.anchors['ghat_top']
    sc.prop('lantern', gx - 330, gy + 70, lit=1.0, handle_up=False)
    sc.actor(CAST['tukai'], gx - 470, gy + 60)
    sc.actor(CAST['ma'], gx - 180, gy + 80)
    sc.actor(CAST['dadu'], gx + 240, gy + 70)
    sc.cam.cut(x=gx - 180, y=420, zoom=1.1)
    return sc, 1.0


def yard(mood):
    sc = Scene(make_set('mud_house', mood, house_scale=0.8))
    yx, yy = sc.set.anchors['yard']
    for name, dx, dy in (('ma', -260, -40), ('bhai', -60, 20), ('baba', 180, -20), ('thakuma', 420, 10)):
        sc.actor(CAST[name], yx + dx, yy + dy)
    sc.actors[1].walk_to(yx + 400, at=0.0, run=True)
    sc.cam.cut(x=yx, y=400, zoom=1.0)
    return sc, 0.6


SCENES = (room_depths, room_bulb, courtyard, lane_moon, ghat_fog, lambda: yard('dusk'), lambda: yard('day'))


def timing(r):
    """ms per 720p frame with everything on, without ground shadows, without any shadow."""
    for fn in (room_depths, lane_moon, ghat_fog):
        res = []
        for mode in ('all', 'no ground', 'none'):
            sc, t = fn()
            if mode != 'all':
                sc.ground_shadows = False
            if mode == 'none':
                sc.shadows = []
            r.frame(sc, t)
            best = 1e9
            for rep in range(4):                      # CPU time, best of 4: other jobs share this machine
                t0 = time.process_time()
                for i in range(6):
                    r.frame(sc, t + i / 24, i)
                best = min(best, (time.process_time() - t0) / 6 * 1000)
            res.append('%s %.0f ms' % (mode, best))
        print('%-12s' % fn.__name__, ' | '.join(res))


if __name__ == '__main__':
    r = Renderer(1280, 720)
    if '--time' in sys.argv:
        timing(r)
        sys.exit()
    frames = []
    for fn in SCENES:
        sc, t = fn()
        frames.append(r.still(sc, t))
    cols, tw, th = 2, 960, 540
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * tw, rows * th), (0, 0, 0))
    for i, im in enumerate(frames):
        sheet.paste(im.convert('RGB').resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
    out = os.path.join(HERE, 'shadow_test.png')
    sheet.save(out)
    print(out)
