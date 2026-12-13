"""Render the props added for episode 1 «গুনতি» (and the new states of older ones) -> demo/props_sheet_2.png.

    cd <channel dir> && house/.venv/bin/python house/demo/make_props_sheet2.py

Same layout as make_props_sheet.py: day cells show the body painter alone, night cells body x (dim
ambient + the prop's own point light) + glow painter with bloom, the last rows are silhouettes.  A pink
ring marks the grip point of every prop a character can carry; the label names its carry mode.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from house import props  # noqa: E402,F401  (registers the painters)
from house.gfx import Canvas  # noqa: E402
from house.stage import PROPS, draw_prop  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CW, CH, COLS = 300, 270, 6
WALL, FLOOR = (176, 156, 132), (150, 96, 66)
EARTH = (197, 146, 101)

# (label, prop, state, night?, opts)   opts: s (scale), at (fx, fy) origin as a fraction of the cell, t, ground (True = all floor)
CELLS = [
    ('lantern old=1 unlit / new', 'lantern', dict(lit=0, old=1.0), False, dict(s=2.0)),
    ('lantern old=1 lit', 'lantern', dict(lit=1, old=1.0), True, dict(s=2.0)),
    ('lantern old=0.5', 'lantern', dict(lit=0, old=0.5, handle_up=False), False, dict(s=2.0)),
    ('ghoti / tip=0.5 / tip=1', 'ghoti', dict(), False, dict(s=1.8, dx=-80)),
    ('puddle size 0.4 / 1', 'puddle', dict(size=1.0), False, dict(s=1.2, at=(0.62, 0.86), ground=True)),
    ('khunti / twig / twig len=70', 'khunti', dict(), False, dict(s=2.0, dx=-70)),
    ('stick', 'stick', dict(), False, dict(s=1.25)),
    ('phone off', 'phone', dict(lit=0), False, dict(s=3.0)),
    ('phone lit', 'phone', dict(lit=1), True, dict(s=3.0)),
    ('pinwheel t=0 / t=.1', 'pinwheel', dict(), False, dict(s=1.8, dx=-60, t=0.0)),
    ('hen idle / peck / walk', 'hen', dict(), False, dict(s=1.7, dx=-92, t=0.9)),
    ('hen pecking close', 'hen', dict(), False, dict(s=3.4, t=0.42)),
    ('bamboo_gate open=0 + gate_post', 'bamboo_gate', dict(open=0.0), False, dict(s=1.0, at=(0.3, 0.6), ground=True)),
    ('bamboo_gate open=0.5', 'bamboo_gate', dict(open=0.5), False, dict(s=1.0, at=(0.3, 0.6), ground=True)),
    ('bamboo_gate open=1', 'bamboo_gate', dict(open=1.0), False, dict(s=1.0, at=(0.3, 0.6), ground=True)),
    ('gate_post + old lantern on the hook', 'gate_post', dict(), False, dict(s=1.5)),
    ('shutters open=1', 'shutters', dict(open=1.0), False, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters open=0.75', 'shutters', dict(open=0.75), False, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters open=0.5', 'shutters', dict(open=0.5), False, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters open=0.25', 'shutters', dict(open=0.25), False, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters open=0.08', 'shutters', dict(open=0.08), False, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters open=0', 'shutters', dict(open=0.0), False, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters shut, leak=1 (night)', 'shutters', dict(open=0.0, leak=1.0), True, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('shutters shut, leak=0.4 (night)', 'shutters', dict(open=0.0, leak=0.4), True, dict(s=0.95, at=(0.5, 0.42), window=True)),
    ('footprints top view: slipper l r, bare l r', 'footprint', dict(kind='slipper', side='l'), False, dict(s=3.0, at=(0.16, 0.5), ground=True)),
    ('footprints squash=.45: dir 90 trail', 'footprint', dict(kind='slipper', side='l', squash=0.45, dir=90), False,
     dict(s=1.6, at=(0.12, 0.45), ground=True)),
    ('pitha_plate n=3 / default', 'pitha_plate', dict(n=3), False, dict(s=1.7, dx=-66)),
    ('pitha_plate n=3 big', 'pitha_plate', dict(n=3, big=True, steam=0.6), False, dict(s=2.2)),
    ('pitha_plate n=4 / n=2', 'pitha_plate', dict(n=4), False, dict(s=1.7, dx=-66)),
    ('thala n=6 / bowl + pods', 'thala', dict(), False, dict(s=1.8, dx=-60)),
    ('bowl fill=1 / 0.5 / 0', 'bowl', dict(fill=1.0), False, dict(s=1.7, dx=-88, )),
    ('slate drawn 0 / .5 / 1', 'slate', dict(drawn=0.0), False, dict(s=1.9, dx=-94)),
    ('slate flat drawn=1 / marbles', 'slate', dict(drawn=1.0, flat=True), False, dict(s=2.4, dx=-50, ground=True, at=(0.5, 0.6))),
    ('slippers mud 0 / 0.5 / 1', 'slippers', dict(mud=0.0), False, dict(s=2.6, dx=-92)),
    ('bulb off', 'bulb', dict(lit=0), False, dict(s=2.2, at=(0.5, 0.12))),
    ('bulb lit', 'bulb', dict(lit=1), True, dict(s=2.2, at=(0.5, 0.12))),
]
EXTRA = {   # label -> [(prop, dx, dy, state, t)]  (offsets in cell pixels from the first prop's origin)
    'lantern old=1 unlit / new': [('lantern', 84, 0, dict(lit=0), None)],
    'ghoti / tip=0.5 / tip=1': [('ghoti', 66, 0, dict(tip=0.5), None), ('ghoti', 150, 0, dict(tip=1.0), None)],
    'puddle size 0.4 / 1': [('puddle', -120, -30, dict(size=0.4), None)],
    'khunti / twig / twig len=70': [('twig', 66, 0, dict(), None), ('twig', 130, 0, dict(len=70, col=(150, 120, 80)), None)],
    'pinwheel t=0 / t=.1': [('pinwheel', 120, 0, dict(), 0.1)],
    'hen idle / peck / walk': [('hen', 92, 0, dict(seed=3), 0.42), ('hen', 186, 0, dict(walk=1.0, peck=0.0, col=(236, 228, 210)), 0.13)],
    'bamboo_gate open=0 + gate_post': [('gate_post', 90, 90, dict(), None)],
    'bamboo_gate open=0.5': [('gate_post', 90, 90, dict(), None)],
    'bamboo_gate open=1': [('gate_post', 90, 90, dict(), None)],
    'gate_post + old lantern on the hook': [('lantern', 19 * 1.5, (19 - 128 + 86) * 1.5, dict(lit=0, old=1.0), None)],
    'footprints top view: slipper l r, bare l r': [('footprint', 66, 0, dict(kind='slipper', side='r'), None),
                                                   ('footprint', 140, 0, dict(kind='bare', side='l'), None),
                                                   ('footprint', 206, 0, dict(kind='bare', side='r'), None)],
    'footprints squash=.45: dir 90 trail': (
        [('footprint', 52 * i, 10 if i % 2 else -10, dict(kind='slipper', side='r' if i % 2 else 'l', squash=0.45, dir=90), None) for i in range(1, 5)]
        + [('footprint', 40 + 52 * i, 60 + (9 if i % 2 else -9), dict(kind='bare', side='r' if i % 2 else 'l', squash=0.45, dir=90, len=24), None)
           for i in range(4)]
        + [('footprint', 60 + 30 * i, 110 + 8 * i, dict(kind='bare', side='l' if i else 'r', squash=0.45, dir=180, len=24), None) for i in range(2)]),
    'pitha_plate n=3 / default': [('pitha_plate', 136, 0, dict(), None)],
    'pitha_plate n=4 / n=2': [('pitha_plate', 136, 0, dict(n=2), None)],
    'thala n=6 / bowl + pods': [('bowl', 140, 0, dict(), None)],
    'bowl fill=1 / 0.5 / 0': [('bowl', 88, 0, dict(fill=0.5, pods=False), None), ('bowl', 176, 0, dict(fill=0.0, pods=False), None)],
    'slate drawn 0 / .5 / 1': [('slate', 94, 0, dict(drawn=0.5), None), ('slate', 188, 0, dict(drawn=1.0), None)],
    'slate flat drawn=1 / marbles': [('marbles', 150, 10, dict(), None)],
    'slippers mud 0 / 0.5 / 1': [('slippers', 92, 0, dict(mud=0.5, n=1), None), ('slippers', 184, 0, dict(mud=1.0), None)],
}
SIL = ['ghoti', 'khunti', 'stick', 'phone', 'pinwheel', 'hen', 'bamboo_gate', 'gate_post', 'shutters', 'thala', 'bowl', 'slate']
SIL_STATE = {'shutters': dict(open=0.5)}


def placement(name, col, row, opts):
    d = PROPS[name]
    s = opts.get('s') or min(2.0 if max(d.w, d.h) < 70 else 1.0, (CW - 30) / d.w, (CH - 70) / d.h)
    floor = row * CH + CH - 52
    if 'at' in opts:
        return col * CW + CW * opts['at'][0] + opts.get('dx', 0), row * CH + CH * opts['at'][1], s, floor
    return col * CW + CW / 2 + opts.get('dx', 0), floor, s, floor


def build():
    rows = (len(CELLS) + COLS - 1) // COLS
    srows = (len(SIL) + COLS - 1) // COLS
    Wp, Hp = COLS * CW, (rows + srows) * CH
    body = Canvas.new(Wp, Hp, 1.0, alpha=False)
    glow = Canvas.new(Wp, Hp, 1.0, alpha=False)
    glow.clear((0, 0, 0))
    light = np.ones((Hp, Wp, 3), np.float32)
    yy, xx = np.mgrid[0:Hp, 0:Wp].astype(np.float32)
    labels = []
    for i, (label, name, state, night, opts) in enumerate(CELLS):
        c, r = i % COLS, i // COLS
        x, y, s, floor = placement(name, c, r, opts)
        t0 = opts.get('t', 0.37)
        with body.clip(rect=(c * CW, r * CH, CW, CH)), glow.clip(rect=(c * CW, r * CH, CW, CH)):
            if opts.get('ground'):
                body.rect(c * CW, r * CH, CW, CH, fill=EARTH)
            else:
                body.rect(c * CW, r * CH, CW, CH, fill=WALL)
                body.rect(c * CW, floor - 14, CW, r * CH + CH - floor + 14, fill=FLOOR)
            if opts.get('window'):                              # the opening as sets._barred_window paints it (no painted shutters)
                w_, h_ = 170 * s, 140 * s
                body.rect(x - w_ / 2, y - h_ / 2, w_, h_, fill=(40, 52, 96) if night else (168, 204, 226))
                for k in range(1, 6):
                    bx = x - w_ / 2 + w_ * k / 6
                    body.line([(bx, y - h_ / 2), (bx, y + h_ / 2)], (62, 52, 50), 5 * s, cap='butt')
                body.rect(x - w_ / 2 - 5 * s, y - h_ / 2 - 5 * s, w_ + 10 * s, h_ + 10 * s, stroke=(96, 60, 40), lw=10 * s)
                body.rect(x - w_ / 2 - 16 * s, y + h_ / 2 + 8 * s, w_ + 32 * s, 9 * s, fill=(96, 60, 40), stroke=True, lw=1.8)
            items = [(name, 0, 0, state, None)] + list(EXTRA.get(label, []))
            for (nm, dx, dy, st, tt) in items:
                tt = t0 if tt is None else tt
                draw_prop(body, nm, x + dx, y + dy, s, t=tt, **st)
                if night:
                    draw_prop(glow, nm, x + dx, y + dy, s, t=tt, glow=True, **st)
                if nm in props.HOLDABLE and not night:
                    gx, gy = x + dx + PROPS[nm].grip[0] * s, y + dy + PROPS[nm].grip[1] * s
                    body.ellipse(gx, gy, 4.5, stroke=(230, 40, 150), lw=1.6)
                    body.ellipse(gx, gy, 1.2, fill=(230, 40, 150))
        if night:
            cell = (slice(r * CH, (r + 1) * CH), slice(c * CW, (c + 1) * CW))
            L = PROPS[name].light
            lm = np.broadcast_to(np.array([0.26, 0.15, 0.09], np.float32), (CH, CW, 3)).copy()   # B, G, R ambient
            if L:
                k = float(state.get(L.get('state', 'lit'), 1.0))
                d2 = (xx[cell] - (x + L['dx'] * s)) ** 2 + (yy[cell] - (y + L['dy'] * s)) ** 2
                lm += (1 / (1 + d2 / (L['radius'] * s * 0.5) ** 2))[..., None] * np.array(L['color'][::-1], np.float32) * k
            light[cell] = lm
        carry = f'  [{PROPS[name].carry}]' if name in props.HOLDABLE and not night else ''
        labels.append((c * CW + 8, r * CH + CH - 24, f'{label}  x{s:.2g}' + carry))
    for i, name in enumerate(SIL):
        c, r = i % COLS, rows + i // COLS
        opts = next((o for (_, n, _, _, o) in CELLS if n == name), {})
        opts = {k: v for k, v in opts.items() if k in ('s', 'at')}
        x, y, s, floor = placement(name, c, r, opts)
        body.rect(c * CW, r * CH, CW, CH, fill=(196, 170, 130))
        body.sil = (44, 34, 40)
        with body.clip(rect=(c * CW, r * CH, CW, CH)):
            draw_prop(body, name, x, y, s, t=0.37, **SIL_STATE.get(name, {}))
            if name == 'bamboo_gate':
                draw_prop(body, 'gate_post', x + 90, y + 90, s)
        body.sil = None
        labels.append((c * CW + 8, r * CH + CH - 24, f'sil: {name}'))
    b = body.array()[..., :3].astype(np.float32) / 255
    g = glow.array()[..., :3].astype(np.float32) / 255
    gi = Image.fromarray((g[..., ::-1] * 255).astype(np.uint8))
    bloom = np.asarray(gi.filter(ImageFilter.GaussianBlur(9)), np.float32)[..., ::-1] / 255
    out = b * light + g + 0.8 * bloom
    im = Image.fromarray((np.clip(out[..., ::-1], 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype('/usr/share/fonts/noto/NotoSans-Regular.ttf', 15)
    for i in range(1, COLS):
        d.line([(i * CW, 0), (i * CW, Hp)], fill=(60, 44, 40), width=1)
    for j in range(1, rows + srows):
        d.line([(0, j * CH), (Wp, j * CH)], fill=(60, 44, 40), width=1)
    for (x, y, txt) in labels:
        d.text((x, y), txt, font=f, fill=(255, 250, 236), stroke_width=2, stroke_fill=(30, 22, 22))
    return im


if __name__ == '__main__':
    out = os.path.join(HERE, 'props_sheet_2.png')
    build().save(out)
    print('wrote', out)
