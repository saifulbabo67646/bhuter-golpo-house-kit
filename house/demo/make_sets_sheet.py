"""Contact sheets + timings of every set in house.sets (run from anywhere):

    .venv/bin/python demo/make_sets_sheet.py            # sheets -> demo/sets_sheet_*.png
    .venv/bin/python demo/make_sets_sheet.py --time     # per-layer draw times at 1280x720

Uses stage.quick_preview (flat ambient + one lamp pool indoors), not the full renderer.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from PIL import Image, ImageDraw            # noqa: E402

from house.gfx import Canvas, W, H          # noqa: E402
from house.sets import SETS, make_set       # noqa: E402
from house.stage import quick_preview       # noqa: E402

TW, TH = 640, 360
LAMP = (1.2, 0.8, 0.42)


def tile(name, mood, cam=0.5, t=1.0, **opts):
    """One 640x360 preview. cam: 0 = camera at the left end of the set, 1 = right end."""
    s = make_set(name, mood, **opts)
    cam_x = W / 2 + (s.width - W) * cam
    lights = [(s.anchors['mat'][0], s.anchors['mat'][1] - 60, 330, LAMP)] if s.indoor and s.mood.night else []
    im = quick_preview(s, t=t, scale=TW / W, cam_x=cam_x, lights=lights)
    ImageDraw.Draw(im).text((8, 6), f'{name} / {mood}' + (f' / cam {cam:.1f}' if cam != 0.5 else ''), fill=(255, 255, 255))
    return im


def sheet(rows, path):
    out = Image.new('RGB', (TW * max(len(r) for r in rows), TH * len(rows)))
    for j, row in enumerate(rows):
        for i, im in enumerate(row):
            out.paste(im, (i * TW, j * TH))
    out.save(path)
    print('wrote', path)


def sheets():
    names = list(SETS)
    moods = ('day', 'dusk', 'night', 'fog_night')
    for k in range(0, len(names), 3):
        rows = []
        for n in names[k:k + 3]:
            if SETS[n].indoor:
                rows.append([tile(n, 'day'), tile(n, 'night'), tile(n, 'night', door='right', door_open=True),
                             tile(n, 'dusk', door_open=True, width=1600, cam=0.0)])
            else:
                rows.append([tile(n, m) for m in moods])
        sheet(rows, os.path.join(HERE, f'sets_sheet_{k // 3 + 1}.png'))
    wide = [n for n in names if SETS[n].width > W]
    sheet([[tile(n, 'night', cam) for cam in (0.0, 0.5, 1.0)] for n in wide[:4]], os.path.join(HERE, 'sets_sheet_pan_a.png'))
    sheet([[tile(n, 'day', cam) for cam in (0.0, 0.5, 1.0)] for n in wide[4:]], os.path.join(HERE, 'sets_sheet_pan_b.png'))
    sheet([[tile('mud_house', 'night', house_scale=0.55), tile('mud_house', 'day', house_scale=1.0, roof='tin', door_open=True),
            tile('courtyard', 'dusk', clothesline=True, alpona=True, tulsi_lamp=True)],
           [tile('school_veranda', 'night', lit_window=True, flag=True), tile('railway_platform', 'fog_night', signal='green', cam=1.0),
            tile('village_lane', 'night', pole_lamp=True, cam=0.6)]], os.path.join(HERE, 'sets_sheet_options.png'))


def timings():
    print(f'{"set":18s} {"layer":12s} {"kind":6s} {"static":6s}  ms')
    for n in SETS:
        s = make_set(n, 'night')
        for L in s.layers():
            cv = Canvas.new(W, H, 1.0)
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                with cv.at(-(s.width - W) / 2, 0):
                    L.draw(cv, 1.0)
                best = min(best, time.perf_counter() - t0)
            print(f'{n:18s} {L.name:12s} {L.kind:6s} {str(L.static):6s} {best * 1000:6.1f}')


if __name__ == '__main__':
    timings() if '--time' in sys.argv else sheets()
