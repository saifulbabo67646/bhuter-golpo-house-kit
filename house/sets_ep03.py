"""sets_ep03.py - sets added for episode 3 «অনুরোধের আসর», registered into house.sets.SETS (make_set finds them).

    post_office   a village sub-post office (ডাকঘর), seen from the public side: whitewashed wall with a
                  pigeonhole rack, a notice board, a wall clock and a red letter box; a heavy wooden counter
                  across the front (a 'front' layer: the clerk stands behind it, visible from the waist up),
                  a brass scale and a stamp pad on the counter.  Works in any mood; the 1962 flashback
                  grades it sepia.

Options: counter=True, letter_box=True.
Anchors: clerk (640, 560: behind the counter), customer (930, 690: in front, right), counter_top (640, 520: y of the
         top surface), rack (420, 230), clock (860, 150), box (1120, 470: base of the letter box).
Wall plane (0, 1280, 470, 60).  Feet: behind the counter y 540-580, in front y 640-710.
"""
from __future__ import annotations

from .gfx import shade
from .sets import PAD, SETS, WOOD, WOOD_DARK, Y0, Y1
from .stage import Layer, SetBase
from .trees import rnd


class PostOffice(SetBase):
    name = 'post_office'
    width = 1280
    indoor = True
    floor_y = 470
    walk = (540, 710)
    wall = (-200, 1480, 470, 60)
    anchors = {'clerk': (640, 560), 'customer': (930, 690), 'counter_top': (640, 520), 'rack': (420, 230),
               'clock': (860, 150), 'box': (1120, 470), 'centre': (640, 620)}

    def __init__(self, mood_='day', seed=0, **opts):
        super().__init__(mood_, seed, **opts)
        self.x0, self.x1 = -PAD, self.width + PAD

    def _room(self, cv, t):
        s = self.seed
        f = self.floor_y
        wall = (222, 212, 188)
        cv.rect(self.x0, Y0, self.x1 - self.x0, f - Y0, fill=wall)
        cv.rect(self.x0, f - 120, self.x1 - self.x0, 120, fill=(150, 160, 140))          # green dado
        cv.line([(self.x0, f - 120), (self.x1, f - 120)], shade(wall, 0.7), 3)
        for i in range(24):                                                               # damp stains
            cv.ellipse(rnd(s, i, self.x0, self.x1), rnd(s, i + 40, 60, f - 140), rnd(s, i + 80, 30, 110), rnd(s, i + 120, 16, 50),
                       fill=(*shade(wall, rnd(s, i + 160, 0.8, 0.95)), 0.35))
        cv.rect(self.x0, f, self.x1 - self.x0, Y1 - f, fill=(150, 132, 112))
        cv.rect(self.x0, Y0, self.x1 - self.x0, 50 - Y0, fill=(90, 70, 56))
        cv.rect(self.x0, 46, self.x1 - self.x0, 12, fill=WOOD, stroke=True, lw=1.4)
        # pigeonhole rack
        rx, ry = self.anchors['rack']
        cv.rect(rx - 170, ry - 110, 340, 220, fill=WOOD_DARK, stroke=True, lw=2)
        for r in range(4):
            for c in range(6):
                x, y = rx - 160 + c * 54, ry - 100 + r * 52
                cv.rect(x, y, 48, 46, fill=(70, 46, 34))
                if rnd(s, r * 9 + c + 300) < 0.6:                                         # letters in the holes
                    cv.rect(x + 6, y + 18 + rnd(s, r * 9 + c + 400, 0, 10), 36, 22, fill=(236, 228, 206), stroke=True, lw=0.8)
        # notice board with pinned forms
        cv.rect(640, 140, 150, 110, fill=(150, 112, 70), stroke=True, lw=2)
        for k, (x, y) in enumerate(((652, 152), (712, 160), (660, 198))):
            cv.rect(x, y, 52, 40, fill=(236, 230, 210), stroke=True, lw=0.8)
            cv.ellipse(x + 26, y + 4, 2.6, fill=(190, 40, 40))
        # wall clock
        cx, cy = self.anchors['clock']
        cv.ellipse(cx, cy, 38, fill=WOOD, stroke=True, lw=2)
        cv.ellipse(cx, cy, 30, fill=(240, 234, 216), stroke=True, lw=1.2)
        cv.line([(cx, cy), (cx, cy - 22)], (30, 30, 30), 2.4)
        cv.line([(cx, cy), (cx + 16, cy + 4)], (30, 30, 30), 2.4)
        # a sign board above (no words: a painted red band with a white post horn)
        cv.rect(260, 66, 760, 40, fill=(170, 40, 40), stroke=True, lw=2)
        cv.ellipse(640, 86, 22, 12, stroke=(240, 230, 210), lw=3)
        cv.line([(610, 86), (580, 80)], (240, 230, 210), 3)
        if self.opts.get('letter_box', True):
            bx, by = self.anchors['box']
            cv.rect(bx - 34, by - 230, 68, 110, fill=(196, 40, 36), stroke=True, r=8)
            cv.pie(bx, by - 230, 34, 20, 180, 360, fill=(212, 52, 46), stroke=True, lw=1.6)
            cv.rect(bx - 22, by - 208, 44, 7, fill=(30, 20, 20), r=3)
            cv.rect(bx - 16, by - 180, 32, 22, fill=(236, 210, 120), stroke=True, lw=1.0, r=2)

    def _counter(self, cv, t):
        if not self.opts.get('counter', True):
            return
        y = self.anchors['counter_top'][1]
        x0, x1 = 160, 1000
        cv.rect(x0, y, x1 - x0, 130, fill=WOOD, stroke=True, lw=2.2)
        for k in range(6):
            x = x0 + 20 + k * (x1 - x0 - 40) / 6
            cv.rect(x, y + 24, (x1 - x0 - 40) / 6 - 16, 92, fill=shade(WOOD, 0.85), stroke=shade(WOOD, 0.55), lw=1.4)
        cv.rect(x0 - 16, y - 14, x1 - x0 + 32, 18, fill=shade(WOOD, 1.15), stroke=True, lw=2)
        # stamp pad and a brass letter scale on the top
        cv.rect(300, y - 26, 60, 12, fill=(70, 70, 80), stroke=True, lw=1.2, r=2)
        cv.rect(304, y - 26, 52, 4, fill=(40, 40, 90))
        cv.rect(820, y - 20, 70, 8, fill=(202, 162, 78), stroke=True, lw=1.2)
        cv.line([(855, y - 20), (855, y - 64)], (202, 162, 78), 3)
        cv.ellipse(855, y - 66, 26, 5, fill=(214, 176, 90), stroke=True, lw=1.2)

    def layers(self):
        return [Layer('room', 'bg', self._room, 1.0), Layer('counter', 'front', self._counter, 1.0)]


SETS.update({PostOffice.name: PostOffice})
