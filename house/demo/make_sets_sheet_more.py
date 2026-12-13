"""Contact sheet of the sets in house.sets_more, through the real renderer (lamps, fog, bloom):

    .venv/bin/python demo/make_sets_sheet_more.py            # -> demo/sets_sheet_more.png
    .venv/bin/python demo/make_sets_sheet_more.py --time     # per-layer draw times at 1280x720
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from PIL import Image, ImageDraw            # noqa: E402

from house import Renderer, Scene, make_set  # noqa: E402
from house.gfx import Canvas, W, H          # noqa: E402

TW, TH = 640, 360
R = Renderer(TW, TH)


def tile(name, mood, cam_x, t=1.0, fog=None, lamps=True, label='', zoom=1.0, cam_y=360, **opts):
    st = make_set(name, mood, **opts)
    sc = Scene(st)
    if name == 'jatra_ground' and lamps:
        st.add_lamps(sc)
    if fog is not None:
        sc.fog(fog)
    sc.cam.cut(x=cam_x, y=cam_y, zoom=zoom)
    im = R.still(sc, t).copy()
    ImageDraw.Draw(im).text((8, 6), f'{name} / {mood} / cam {cam_x:.0f}' + (f' / {label}' if label else ''), fill=(255, 255, 255))
    return im


def sheet(rows, path):
    out = Image.new('RGB', (TW * max(len(r) for r in rows), TH * len(rows)))
    for j, row in enumerate(rows):
        for i, im in enumerate(row):
            out.paste(im, (i * TW, j * TH))
    out.save(path)
    print('wrote', path)


def sheets():
    rows = [
        [tile('jatra_ground', 'night', 640, t=0.0, label='t=0'), tile('jatra_ground', 'night', 640, t=3.0, label='t=sword_at+1'),
         tile('jatra_ground', 'night', 1280, t=3.0, label='the dark way out'), tile('jatra_ground', 'fog_night', 960, t=1.0, label='fog')],
        [tile('jatra_ground', 'night', 700, t=3.0, zoom=2.0, cam_y=330, label='zoom 2'),
         tile('jatra_ground', 'night', 640, t=1.0, lamps=False, label='no Lights added'),
         tile('jatra_ground', 'night', 960, t=1.0, crowd=False, banner=None, label='crowd=False'),
         tile('paved_road', 'day', 1280, label='day (reference)')],
        [tile('paved_road', 'fog_night', 640), tile('paved_road', 'fog_night', 1920), tile('paved_road', 'night', 900),
         tile('paved_road', 'night', 1500, t=0.65, zoom=1.6, cam_y=420, label='zoom 1.6, tower blink')],
        [tile('ground_top', 'day', 640), tile('ground_top', 'day', 960), tile('ground_top', 'day', 1180, zoom=1.8, label='zoom 1.8'),
         tile('ground_top', 'day', 960, gate_open=True, label='gate_open')],
    ]
    sheet(rows, os.path.join(HERE, 'sets_sheet_more.png'))


def timings():
    print(f'{"set":14s} {"layer":12s} {"kind":6s} {"static":6s}  ms')
    for n in ('jatra_ground', 'paved_road', 'ground_top'):
        s = make_set(n, 'night' if n != 'ground_top' else 'day')
        for L in s.layers():
            cv = Canvas.new(W, H, 1.0)
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                with cv.at(-(s.width - W) / 2, 0):
                    L.draw(cv, 1.0)
                best = min(best, time.perf_counter() - t0)
            print(f'{n:14s} {L.name:12s} {L.kind:6s} {str(L.static):6s} {best * 1000:6.1f}')


if __name__ == '__main__':
    timings() if '--time' in sys.argv else sheets()
