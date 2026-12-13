"""text.py - Bengali / English text with real shaping (Pillow + libraqm), subtitles, cards, count overlays.

Bengali is shaped by HarfBuzz through Pillow's RAQM layout engine, so conjuncts (ক্ষ, ন্দ্র, স্ত ...)
and vowel signs come out right.  Latin letters and the punctuation that Noto Sans Bengali lacks
fall back to Noto Sans automatically (mixed runs are laid out side by side on one baseline).

Low level:  text_image() -> PIL RGBA,  text_surface() -> cached cairo surface for Canvas.image().
High level: Subtitles (Bengali line + smaller English line, bottom or top safe zone),
            title_card / chapter_card / end_card painters, count_sprite (১ ২ ৩ ...).
"""
from __future__ import annotations

import os
from functools import lru_cache

import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

FONT_DIR = os.environ.get('HOUSE_FONT_DIR') or next(
    (d for d in ('/usr/share/fonts/noto/', '/usr/share/fonts/truetype/noto/', '/usr/share/fonts/google-noto/',
                 '/opt/homebrew/share/fonts/', os.path.expanduser('~/.local/share/fonts/'))
     if os.path.exists(os.path.join(d, 'NotoSansBengali-Regular.ttf'))), '/usr/share/fonts/noto/')
FONTS = {
    ('bn', False, False): 'NotoSansBengali-Regular.ttf',
    ('bn', True, False): 'NotoSansBengali-Bold.ttf',
    ('bn', False, True): 'NotoSerifBengali-Regular.ttf',
    ('bn', True, True): 'NotoSerifBengali-Bold.ttf',
    ('en', False, False): 'NotoSans-Regular.ttf',
    ('en', True, False): 'NotoSans-Bold.ttf',
    ('en', False, True): 'NotoSerif-Regular.ttf',
    ('en', True, True): 'NotoSerif-Bold.ttf',
}
HAVE_RAQM = features.check('raqm')
_LAYOUT = ImageFont.Layout.RAQM if HAVE_RAQM else ImageFont.Layout.BASIC

BN_DIGITS = '০১২৩৪৫৬৭৮৯'


def bn_num(n) -> str:
    """12 -> '১২'."""
    return ''.join(BN_DIGITS[int(ch)] if ch.isdigit() else ch for ch in str(n))


@lru_cache(maxsize=256)
def font(script='bn', size=32, bold=True, serif=False):
    name = FONTS[(script, bool(bold), bool(serif))]
    path = os.path.join(FONT_DIR, name)
    if not os.path.exists(path):                      # serif Latin may be missing: fall back to sans
        path = os.path.join(FONT_DIR, FONTS[(script, bool(bold), False)])
    return ImageFont.truetype(path, int(round(size)), layout_engine=_LAYOUT)


def _is_bn(ch):
    o = ord(ch)
    return 0x0980 <= o <= 0x09FF or o in (0x200C, 0x200D, 0x0964, 0x0965)


def split_runs(text):
    """Split into [(script, run)] where script is 'bn' or 'en'; spaces stick to the current run."""
    runs, cur, kind = [], '', None
    for ch in text:
        k = kind if ch == ' ' and kind else ('bn' if _is_bn(ch) else 'en')
        if k != kind and cur:
            runs.append((kind, cur))
            cur = ''
        kind = k
        cur += ch
    if cur:
        runs.append((kind, cur))
    return runs


def measure(text, size=32, bold=True, serif=False, en_scale=0.92):
    """Width in pixels of a mixed-script line."""
    w = 0.0
    for kind, run in split_runs(text):
        f = font(kind, size * (en_scale if kind == 'en' else 1), bold, serif)
        w += f.getlength(run)
    return w


def draw_text(d: ImageDraw.ImageDraw, x, y, text, size=32, fill=(255, 255, 255), bold=True, serif=False,
              stroke=0, stroke_fill=(8, 6, 14, 235), anchor='m', en_scale=0.92):
    """Draw one mixed-script line on a PIL draw.  y is the baseline; anchor 'l' | 'm' | 'r'."""
    runs = split_runs(text)
    fs = [font(k, size * (en_scale if k == 'en' else 1), bold, serif) for k, _ in runs]
    ws = [f.getlength(r) for f, (_, r) in zip(fs, runs)]
    total = sum(ws)
    x0 = x - total / 2 if anchor == 'm' else x - total if anchor == 'r' else x
    if stroke:                                           # stroke pass first so runs never eat each other
        xx = x0
        for f, (_, r), w in zip(fs, runs, ws):
            d.text((xx, y), r, font=f, fill=stroke_fill, anchor='ls', stroke_width=stroke, stroke_fill=stroke_fill)
            xx += w
    xx = x0
    for f, (_, r), w in zip(fs, runs, ws):
        d.text((xx, y), r, font=f, fill=fill, anchor='ls')
        xx += w
    return total


def text_image(text, size=32, fill=(255, 255, 255), bold=True, serif=False, stroke=0,
               stroke_fill=(8, 6, 14, 235), pad=None) -> Image.Image:
    """One line of text as a tight RGBA image (with padding for stroke and Bengali ascenders)."""
    pad = int(size * 0.5 + stroke * 2) if pad is None else pad
    w = int(measure(text, size, bold, serif)) + 2 * pad
    h = int(size * 1.9) + 2 * pad
    im = Image.new('RGBA', (max(2, w), h), (0, 0, 0, 0))
    draw_text(ImageDraw.Draw(im), pad, pad + size * 1.25, text, size, fill, bold, serif, stroke, stroke_fill, anchor='l')
    box = im.getbbox()
    return im.crop(box) if box else im


def to_surface(im: Image.Image) -> cairo.ImageSurface:
    """PIL RGBA -> cairo ARGB32 surface (premultiplied)."""
    a = np.asarray(im.convert('RGBA'), dtype=np.float32)
    al = a[..., 3:4] / 255.0
    out = np.empty(a.shape, np.uint8)
    out[..., 0] = (a[..., 2] * al[..., 0] + 0.5).astype(np.uint8)
    out[..., 1] = (a[..., 1] * al[..., 0] + 0.5).astype(np.uint8)
    out[..., 2] = (a[..., 0] * al[..., 0] + 0.5).astype(np.uint8)
    out[..., 3] = a[..., 3].astype(np.uint8)
    h, w = out.shape[:2]
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    buf = np.ndarray((h, w, 4), np.uint8, surf.get_data(), strides=(surf.get_stride(), 4, 1))
    buf[:] = out
    surf.mark_dirty()
    return surf


@lru_cache(maxsize=512)
def text_surface(text, size=32, fill=(255, 255, 255), bold=True, serif=False, stroke=0,
                 stroke_fill=(8, 6, 14, 235)) -> cairo.ImageSurface:
    """Cached cairo surface of a line of text, rendered at `size` px.  Paint it with
    Canvas.image(surf, x, y, w, h) (w/h in world units; keep the aspect surf.get_width()/get_height())."""
    return to_surface(text_image(text, size, fill, bold, serif, stroke, stroke_fill))


def put_text(cv, text, x, y, h, fill=(255, 255, 255), bold=True, serif=False, anchor='m', alpha=1.0,
             stroke=0, stroke_fill=(8, 6, 14, 235), res=2.0):
    """Paint a line of text on a Canvas, `h` world units tall (cap height ~ 0.6 h), centred on (x, y)
    (anchor 'm'), or with its left / right edge at x ('l' / 'r').  For signs, calendars, cards."""
    px = max(8, int(h * cv.scale * res))
    s = text_surface(text, px, tuple(fill), bold, serif, int(stroke * cv.scale * res), tuple(stroke_fill))
    k = h / px
    w_, h_ = s.get_width() * k, s.get_height() * k
    x0 = x - w_ / 2 if anchor == 'm' else x - w_ if anchor == 'r' else x
    cv.image(s, x0, y - h_ / 2, w_, h_, alpha)
    return w_

# ------------------------------------------------------------------ subtitles and overlays (screen space)

NARRATOR_COL = (255, 244, 214)
DIALOGUE_COL = (255, 214, 120)
GHOST_COL = (176, 226, 236)
SAFE = {'bottom': 598.0, 'top': 34.0}       # top of the subtitle block in each safe zone (frame is 1280x720)


def wrap_bn(text, size, max_w=1100.0):
    """Split a line in two at the space nearest the middle when it is wider than max_w."""
    if measure(text, size) <= max_w or ' ' not in text:
        return [text]
    words = text.split(' ')
    best, cut = None, 1
    for i in range(1, len(words)):
        a, b = ' '.join(words[:i]), ' '.join(words[i:])
        d = abs(measure(a, size) - measure(b, size))
        if best is None or d < best:
            best, cut = d, i
    return [' '.join(words[:cut]), ' '.join(words[cut:])]


class Subtitles:
    """Bengali line (bold) with a smaller English line under it, in a safe zone.

    add(t0, t1, bn, en, pos='bottom' | 'top', color=...).  Move a cue to the top when something
    important sits low in frame (hands on a match, feet, a prop on the floor)."""

    def __init__(self, size_bn=37.0, size_en=23.0):
        self.cues = []
        self.size_bn, self.size_en = size_bn, size_en

    def add(self, t0, t1, bn, en='', pos='bottom', color=NARRATOR_COL, quote=False):
        if quote:
            bn = '“' + bn + '”'
            en = ('“' + en + '”') if en else en
        # a subtitle that would still be up when the next one in the same zone starts ends there (no stacking)
        for i, c in enumerate(self.cues):
            if c[4] == pos and c[0] < t0 < c[1] + 0.10:
                self.cues[i] = (c[0], max(c[0] + 0.2, t0 - 0.12)) + c[2:]
        self.cues.append((float(t0), float(t1), bn, en, pos, tuple(color)))

    def draw(self, cv, t, scene=None):
        for (t0, t1, bn, en, pos, col) in self.cues:
            if not (t0 - 0.02 <= t < t1 + 0.10):
                continue
            a = min(1.0, (t - t0 + 0.02) / 0.10, (t1 + 0.10 - t) / 0.10)
            size = self.size_bn
            lines = wrap_bn(bn, size)
            while max(measure(l, size) for l in lines) > 1140 and size > 26:
                size -= 2
            lh = size * 1.32
            se = self.size_en
            while en and measure(en, se, False) > 1180 and se > 17:          # long English lines: shrink a little ...
                se -= 1
            ens = wrap_bn(en, se, 1180) if en and measure(en, se, False) > 1180 else ([en] if en else [])   # ... then wrap
            block = lh * len(lines) + se * 1.45 * len(ens)
            y = SAFE['top'] if pos == 'top' else min(SAFE['bottom'], 702.0 - block)
            wmax = max([measure(l, size) for l in lines] + [measure(e, se, False) for e in ens])
            cv.rect(640 - wmax / 2 - 26, y - 8, wmax + 52, block + 16, fill=(8, 6, 14, 0.36 * a), r=14)
            for i, l in enumerate(lines):
                put_text(cv, l, 640, y + lh * (i + 0.5), size, fill=col, stroke=2.2, alpha=a)
            for j, e in enumerate(ens):
                put_text(cv, e, 640, y + lh * len(lines) + se * (0.66 + 1.4 * j), se, fill=(222, 222, 230), bold=False,
                         stroke=1.8, alpha=a)


class Count:
    """A numeral that pops up at a world position (১ ২ ৩ ...), e.g. over each head or shadow being counted.

    fade      seconds of slow fade-in instead of the pop (a number that appears by itself in the fog)
    outline   True = a hollow numeral (the place of the number nobody said)
    pulse     Hz: the numeral breathes; pulse_slow > 0 makes the breathing slow down with time
    fill_at   time at which a hollow numeral fills with fill_color (over 0.6 s)
    out       fade-out seconds at t1
    """

    def __init__(self, text, pos, t0, t1, color=(255, 226, 150), size=64.0, fade=None, outline=False, pulse=0.0,
                 pulse_slow=0.0, fill_at=None, fill_color=None, out=0.25, glow=0.30):
        self.text, self.pos, self.t0, self.t1, self.color, self.size = text, pos, float(t0), float(t1), tuple(color), size
        self.fade, self.outline, self.pulse, self.pulse_slow = fade, outline, float(pulse), float(pulse_slow)
        self.fill_at, self.fill_color, self.out, self.glow = fill_at, tuple(fill_color or color), max(float(out), 1e-3), glow

    def draw(self, cv, t, scene):
        if not (self.t0 <= t < self.t1):
            return
        tau = t - self.t0
        if self.fade:
            pop = 1.0
            a = min(1.0, tau / self.fade, (self.t1 - t) / self.out)
        else:
            u = tau / 0.20
            pop = 1.0 if u >= 1 else 1 + 0.35 * (1 - u) * (1 - u) * 4 * u + (u - 1) * (1 - u)   # overshoot then settle
            pop = max(0.2, min(pop, 1.4)) if u < 1 else 1.0
            a = min(1.0, u * 2, (self.t1 - t) / self.out)
        filled = 0.0 if self.fill_at is None else min(1.0, max(0.0, (t - self.fill_at) / 0.6))
        if self.pulse and filled < 1.0:
            import math
            ph = self.pulse * (math.log1p(self.pulse_slow * tau) / self.pulse_slow if self.pulse_slow > 0 else tau)
            k = 0.62 + 0.38 * math.sin(2 * math.pi * ph)
            a *= k + (1 - k) * filled
        wx, wy = self.pos(t) if callable(self.pos) else self.pos
        cx, cy, z = scene.cam.state(t)
        sx, sy = (wx - cx) * z + 640, (wy - cy) * z + 360
        s = self.size * (0.75 + 0.25 * z) * pop
        sx, sy = min(max(sx, 0.7 * s), 1280 - 0.7 * s), min(max(sy, 0.75 * s), 720 - 0.75 * s)     # never cropped by the frame
        hollow = self.outline or self.fill_at is not None
        if not hollow:
            cv.glow(sx, sy, s * 1.1, self.color, self.glow * a)
            put_text(cv, self.text, sx, sy, s, fill=self.color, stroke=3, alpha=a)
            return
        cv.glow(sx, sy, s * 1.1, self.color, self.glow * 0.5 * a * (1 - filled))
        if filled < 1.0:
            put_text(cv, self.text, sx, sy, s, fill=(*self.color, 0), stroke=2.4, stroke_fill=(*self.color, 255), alpha=a * (1 - filled))
        if filled > 0.0:
            cv.glow(sx, sy, s * 1.3, self.fill_color, 0.45 * a * filled)
            put_text(cv, self.text, sx, sy, s, fill=self.fill_color, stroke=3, alpha=a * filled)


class Caption:
    """A small place / time caption (lower left by default): 'মাঘ মাস, ১৯৯৬' + English."""

    def __init__(self, bn, en='', t0=0.3, t1=3.5, pos=(70, 560)):
        self.bn, self.en, self.t0, self.t1, self.pos = bn, en, float(t0), float(t1), pos

    def draw(self, cv, t, scene=None):
        if not (self.t0 <= t < self.t1):
            return
        a = min(1.0, (t - self.t0) / 0.5, (self.t1 - t) / 0.5)
        x, y = self.pos
        slide = (1 - min(1.0, (t - self.t0) / 0.5)) * 14
        w = put_text(cv, self.bn, x - slide, y, 40, fill=(250, 232, 190), serif=True, anchor='l', stroke=2.5, alpha=a)
        cv.line([(x - slide, y + 30), (x - slide + w * min(1.0, (t - self.t0) / 0.8), y + 30)], (196, 52, 44, a), 3.0)
        if self.en:
            put_text(cv, self.en, x - slide, y + 52, 22, fill=(214, 216, 228), bold=False, anchor='l', stroke=1.8, alpha=a)
