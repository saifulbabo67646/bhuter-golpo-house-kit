"""Render every prop (and its state variants) on a labelled grid -> demo/props_sheet.png.

    cd <channel dir> && house/.venv/bin/python house/demo/make_props_sheet.py [--time]

Day cells show the body painter alone.  Night cells show body x (dim ambient + the prop's own
point light) + glow painter with bloom, i.e. roughly what the renderer makes of a lit prop.
The last rows are silhouettes (Canvas.sil), the shapes props cast as wall shadows.
A pink ring marks the grip point of every prop a character can carry (props.HOLDABLE); the label
names its carry mode.
`--time` prints the cost of each painter.
"""
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from house import props  # noqa: E402,F401  (registers the painters)
from house.gfx import Canvas  # noqa: E402
from house.stage import PROPS, draw_prop  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CW, CH, COLS = 300, 270, 6
WALL, FLOOR = (176, 156, 132), (150, 96, 66)
CENTRED = {'clock': -0.12, 'calendar': 0.0, 'photo': 0.0, 'matchbox': 0.0, 'mat': 0.25, 'school_bell': -0.3,
           'match': 0.15}       # props whose origin is not the base: where to put the origin (fraction of cell)

# (label, prop, state, night?)
CELLS = [
    ('lantern unlit, handle down', 'lantern', dict(lit=0, handle_up=False), False),
    ('lantern lit', 'lantern', dict(lit=1), True),
    ('kupi unlit', 'kupi', dict(lit=0), False),
    ('kupi lit', 'kupi', dict(lit=1), True),
    ('match / lit+flare / matchbox', 'match', dict(lit=0), False),
    ('match lit', 'match', dict(lit=1, flare=0.6, burnt=0.3), True),
    ('oven cold + pot', 'oven', dict(lit=0, pot=True), False),
    ('oven lit', 'oven', dict(lit=1), True),
    ('tulsi', 'tulsi', dict(lit=0), False),
    ('tulsi lit', 'tulsi', dict(lit=1), True),
    ('mat', 'mat', dict(), False),
    ('quilt bumps=3', 'quilt', dict(w=420, bumps=(-130, 0, 130)), False),
    ('pillow', 'pillow', dict(), False),
    ('bed', 'bed', dict(), False),
    ('bed headboard=70', 'bed', dict(headboard=70), False),
    ('chair front', 'chair', dict(view='front'), False),
    ('chair side', 'chair', dict(view='side'), False),
    ('mora', 'mora', dict(), False),
    ('radio', 'radio', dict(on=0), False),
    ('radio on', 'radio', dict(on=1), True),
    ('tv shutter closed', 'tv', dict(shutter=0), False),
    ('tv shutter half', 'tv', dict(shutter=0.5), False),
    ('tv open, off, ghost reflection', 'tv', dict(shutter=1, ghost=1), False),
    ('tv on', 'tv', dict(shutter=1, on=1), True),
    ('tv on + ghost', 'tv', dict(shutter=1, on=1, ghost=1), True),
    ('clock 1:50', 'clock', dict(time=(1, 50)), False),
    ('clock 12:05 stopped', 'clock', dict(time=(12, 5), stopped=True), False),
    ('calendar', 'calendar', dict(), False),
    ('photo people=3', 'photo', dict(people=3), False),
    ('photo people=5 ghost=4 garland', 'photo', dict(people=5, ghost=4, garland=True, w=110), False),
    ('door closed + chain', 'door', dict(open=0), False),
    ('door padlock', 'door', dict(open=0, padlock=True), False),
    ('door open=0.5', 'door', dict(open=0.5), False),
    ('door open=1', 'door', dict(open=1), False),
    ('trunk', 'trunk', dict(), False),
    ('trunk open', 'trunk', dict(open=1), False),
    ('bicycle', 'bicycle', dict(), False),
    ('pitha_plate steam', 'pitha_plate', dict(steam=1), False),
    ('ras_pot', 'ras_pot', dict(froth=True), False),
    ('glass / bucket handle up', 'glass', dict(steam=1), False),
    ('cup + saucer / bhar', 'cup', dict(steam=1, saucer=True), False),
    ('notebook closed / open', 'notebook', dict(), False),
    ('slippers', 'slippers', dict(), False),
    ('haystack', 'haystack', dict(), False),
    ('umbrella furled', 'umbrella', dict(open=0), False),
    ('umbrella open=0.5', 'umbrella', dict(open=0.5), False),
    ('umbrella open', 'umbrella', dict(open=1), False),
    ('school_bell', 'school_bell', dict(), False),
]
EXTRA = {   # second prop sharing a cell: label -> [(prop, dx, state)]
    'match / lit+flare / matchbox': [('matchbox', 60, dict(open=0.5)), ('match', -60, dict(burnt=1.0))],
    'glass / bucket handle up': [('bucket', 80, dict(water=True, handle_up=True))],
    'cup + saucer / bhar': [('cup', 60, dict(kind='bhar', steam=0.6)), ('cup', -60, dict(tea=None))],
    'notebook closed / open': [('notebook', 88, dict(open=1.0)), ('notebook', -70, dict(col=(150, 96, 60), label=False))],
}
SIL = ['lantern', 'kupi', 'oven', 'tulsi', 'bed', 'chair', 'mora', 'radio', 'tv', 'clock', 'photo', 'door',
       'trunk', 'bicycle', 'ras_pot', 'bucket', 'haystack', 'umbrella']


def placement(name, col, row):
    """Origin position and scale of a prop inside cell (col, row)."""
    d = PROPS[name]
    s = min(2.0 if max(d.w, d.h) < 70 else 1.0, (CW - 30) / d.w, (CH - 70) / d.h)
    x = col * CW + CW / 2
    floor = row * CH + CH - 52
    if name in CENTRED:
        return x, row * CH + CH / 2 - 10 + CENTRED[name] * CH, s, floor
    return x, floor, s, floor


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
    for i, (label, name, state, night) in enumerate(CELLS):
        c, r = i % COLS, i // COLS
        x, y, s, floor = placement(name, c, r)
        body.rect(c * CW, r * CH, CW, CH, fill=WALL)
        body.rect(c * CW, floor - 14, CW, r * CH + CH - floor + 14, fill=FLOOR)
        items = [(name, 0, state)] + EXTRA.get(label, [])
        for (nm, dx, st) in items:
            draw_prop(body, nm, x + dx, y, s, t=0.37, **st)
            if night:
                draw_prop(glow, nm, x + dx, y, s, t=0.37, glow=True, **st)
            if nm in props.HOLDABLE and not night:                 # where a hand holds it (PropDef.grip)
                gx, gy = x + dx + PROPS[nm].grip[0] * s, y + PROPS[nm].grip[1] * s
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
        labels.append((c * CW + 8, r * CH + CH - 24, f'{label}' + (f'  x{s:.2g}' if abs(s - 1) > 0.01 else '') + carry))
    for i, name in enumerate(SIL):
        c, r = i % COLS, rows + i // COLS
        x, y, s, floor = placement(name, c, r)
        body.rect(c * CW, r * CH, CW, CH, fill=(196, 170, 130))
        body.sil = (44, 34, 40)
        draw_prop(body, name, x, y, s, t=0.37)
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


def timing():
    cv = Canvas.new(600, 400, 1.0)
    print(f'{"prop":14s} body ms  glow ms')
    for name, d in PROPS.items():
        res = []
        for glow in (False, True):
            if glow and d.glow is None:
                res.append(float('nan'))
                continue
            st = dict(lit=1, on=1)
            t0 = time.perf_counter()
            for k in range(100):
                draw_prop(cv, name, 300, 380, t=k / 24, glow=glow, **st)
            res.append((time.perf_counter() - t0) * 10)
        print(f'{name:14s} {res[0]:7.3f}  {res[1]:7.3f}')


if __name__ == '__main__':
    if '--time' in sys.argv:
        timing()
    else:
        out = os.path.join(HERE, 'props_sheet.png')
        build().save(out)
        print('wrote', out)
