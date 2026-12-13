"""camera.py - 2-D camera: pan, zoom, push-in, rack between subjects, shake.

The camera looks at world point (x, y) with a zoom factor; zoom 1 shows 1280x720 world units.
All moves are keyed on the shot clock and eased:

    cam.cut(x=640, y=360, zoom=1.0)                    # starting frame
    cam.move(x=900, zoom=1.4, at=2.0, dur=3.0)         # pan + zoom
    cam.push_in((980, 240), zoom=2.0, at=6.0, dur=2.5) # slow push towards a point
    cam.rack((300, 420), (900, 400), at=8.0)           # quick re-frame from subject A to subject B
    cam.shake(8, at=9.0, dur=0.6)                      # impact shake (world units), decays
    cam.drift(amount=4)                                # barely visible handheld float for static shots
"""
from __future__ import annotations

import math

from .actor import Track
from .gfx import W, H, clamp, vnoise, ease, ease_out


class Camera:
    def __init__(self, set_width=W, set_height=H, x=None, y=None, zoom=1.0):
        self.bounds = (float(set_width), float(set_height))
        self.x = Track(set_width / 2 if x is None else float(x))
        self.y = Track(set_height / 2 if y is None else float(y))
        self.zoom = Track(float(zoom))
        self.shakes = []            # (t0, dur, amount, decay)
        self.drift_amt = 0.0
        self.clamp = True

    def cut(self, x=None, y=None, zoom=None, at=0.0):
        """Jump to a framing."""
        return self.move(x, y, zoom, at, 0.0)

    def move(self, x=None, y=None, zoom=None, at=0.0, dur=2.0, ease_='ease'):
        """Ease to a framing; leave a value None to keep it."""
        if x is not None:
            self.x.key(at, float(x), dur, ease_)
        if y is not None:
            self.y.key(at, float(y), dur, ease_)
        if zoom is not None:
            self.zoom.key(at, float(zoom), dur, ease_)
        return at + dur

    def pan(self, x, y=None, at=0.0, dur=3.0, ease_='ease'):
        return self.move(x, y, None, at, dur, ease_)

    def push_in(self, target, zoom=1.8, at=0.0, dur=2.5, ease_='ease'):
        """Slow push towards a world point."""
        return self.move(target[0], target[1], zoom, at, dur, ease_)

    def rack(self, a, b, at=0.0, dur=0.55, zoom=None):
        """Re-frame quickly from subject a to subject b (world points), a 2-D stand-in for a rack focus."""
        self.x.key(at - 1e-3, float(a[0]), 0.0)
        self.y.key(at - 1e-3, float(a[1]), 0.0)
        return self.move(b[0], b[1], zoom, at, dur, 'ease')

    def shake(self, amount=8.0, at=0.0, dur=0.6, decay=True):
        """Shake by up to `amount` world units for dur seconds."""
        self.shakes.append((float(at), float(dur), float(amount), decay))
        return at + dur

    def drift(self, amount=3.0):
        """Slow handheld float, on for the whole shot."""
        self.drift_amt = float(amount)
        return self

    def max_zoom(self):
        return max([self.zoom.default] + [k[1] for k in self.zoom.keys])

    def state(self, t):
        """-> (cx, cy, zoom) with clamping to the set and shake applied."""
        z = max(0.2, self.zoom.value(t))
        cx, cy = self.x.value(t), self.y.value(t)
        if self.clamp:
            hw, hh = W / 2 / z, H / 2 / z
            bw, bh = self.bounds
            cx = clamp(cx, hw, bw - hw) if bw >= 2 * hw else bw / 2
            cy = clamp(cy, hh, bh - hh) if bh >= 2 * hh else bh / 2
        if self.drift_amt:
            cx += self.drift_amt * vnoise(t * 0.33, 71) / z
            cy += self.drift_amt * 0.7 * vnoise(t * 0.27, 72) / z
        for (t0, dur, amt, decay) in self.shakes:
            if t0 <= t < t0 + dur:
                k = (1 - (t - t0) / dur) ** 1.5 if decay else 1.0
                cx += amt * k * vnoise(t * 21.0, 5) / z
                cy += amt * k * vnoise(t * 23.0, 6) / z
        return cx, cy, z

    def end_time(self):
        return max([self.x.last_time(), self.y.last_time(), self.zoom.last_time()] + [s[0] + s[1] for s in self.shakes])


def framing(points, pad=70.0, min_zoom=0.8, max_zoom=3.0):
    """Camera (x, y, zoom) that frames a list of world points with `pad` world units of air."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    w = max(xs) - min(xs) + 2 * pad
    h = max(ys) - min(ys) + 2 * pad
    z = clamp(min(W / max(w, 1), H / max(h, 1)), min_zoom, max_zoom)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, z
