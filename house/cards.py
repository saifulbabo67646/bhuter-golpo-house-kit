"""cards.py - full-screen cards: title, chapter, end card (subscribe button + next-story panel).

A Card is a tiny shot without a scene: Card(kind, dur, **params).draw(cv, t) paints a 1280x720
frame.  Episode.title_card / chapter / end_card create them for you.
"""
from __future__ import annotations

import math

from .gfx import Canvas, W, H, clamp, ease, ease_back, vnoise, hash01
from .text import put_text, measure

RED = (196, 44, 40)


def _backdrop(cv: Canvas, t, seed=0, tint=(16, 18, 40)):
    cv.rect_grad(0, 0, W, H, (8, 8, 20), tint)
    for i in range(7):                                    # slow drifting mist
        x = (hash01(i, seed) * 1500 + t * (10 + 14 * hash01(i, seed + 1))) % 1500 - 110
        y = 470 + 170 * hash01(i, seed + 2) + 14 * math.sin(t * 0.3 + i)
        cv.glow(x, y, 300, (70, 84, 130), 0.20, ry=70)
    cv.glow(640, 330, 620, (40, 48, 92), 0.40, ry=330)
    for (x, y) in ((0, 0), (W, 0), (0, H), (W, H)):
        cv.glow(x, y, 560, (0, 0, 0), 0.75)


def _fade(t, dur, fin=0.6, fout=0.6):
    return clamp(min(t / fin if fin > 0 else 1.0, (dur - t) / fout if fout > 0 else 1.0))


class Card:
    """kind: 'title' | 'chapter' | 'end' | 'black'.  params depend on the kind (see the painters)."""

    def __init__(self, kind, dur=3.5, **params):
        self.kind, self.dur, self.params = kind, float(dur), params
        self.name = params.get('name', kind)
        self.audio = []

    def sfx(self, name, at=0.0, gain_db=0.0, pan=0.0, **kw):
        self.audio.append(dict(kind='sfx', t=float(at), name=name, gain_db=gain_db, pan=pan, kw=kw))
        return self

    def music(self, name, gain_db=0.0, at=0.0, until=None, **kw):
        self.audio.append(dict(kind='music', t=float(at), until=until, name=name, gain_db=gain_db, kw=kw))
        return self

    def amb(self, name, gain_db=0.0, at=0.0, until=None, **kw):
        self.audio.append(dict(kind='amb', t=float(at), until=until, name=name, gain_db=gain_db, kw=kw))
        return self

    def draw(self, cv: Canvas, t):
        {'title': title_card, 'chapter': chapter_card, 'end': end_card, 'custom': custom_card, 'black': lambda cv, t, d, **k: cv.rect(0, 0, W, H, fill=(0, 0, 0))}[self.kind](
            cv, t, self.dur, **self.params)


def custom_card(cv, t, dur, draw=None, **kw):
    """A card painted by the episode: draw(cv, t, dur) on a 1280x720 canvas (Episode.card(draw, dur))."""
    cv.rect(0, 0, W, H, fill=(0, 0, 0))
    if draw is not None:
        draw(cv, t, dur)


def title_card(cv, t, dur, title='', subtitle='', en='', tag='ভূতের গল্প', **kw):
    """Episode title: big serif Bengali title, red rule, subtitle, English line, small channel tag."""
    _backdrop(cv, t, 3)
    a = _fade(t, dur)
    rise = (1 - ease(t / 0.9)) * 18
    size = 104
    while measure(title, size, True, True) > 1120 and size > 56:
        size -= 4
    put_text(cv, title, 640, 300 + rise, size, fill=(250, 228, 176), serif=True, stroke=3, alpha=a)
    w = min(520, measure(title, size, True, True) * 0.6) * ease((t - 0.3) / 0.8)
    cv.line([(640 - w / 2, 386), (640 + w / 2, 386)], (*RED, a), 4)
    if subtitle:
        put_text(cv, subtitle, 640, 430, 36, fill=(232, 160, 110), alpha=a * ease((t - 0.5) / 0.6))
    if en:
        put_text(cv, en, 640, 482, 24, fill=(196, 202, 222), bold=False, alpha=a * ease((t - 0.7) / 0.6))
    if tag:
        tw = measure(tag, 24) + 36
        cv.rect(W - 70 - tw, H - 86, tw, 42, stroke=(226, 226, 236, 0.8 * a), lw=1.6, r=6)
        put_text(cv, tag, W - 70 - tw / 2, H - 65, 24, fill=(236, 236, 244), alpha=a)
    cv.rect(0, 0, W, H, fill=(0, 0, 0, 1 - a))


def chapter_card(cv, t, dur, text='', sub='', en='', **kw):
    """Chapter / time-jump card: 'সেদিন বিকেলে', 'পরদিন সকাল', '৩০ বছর পর'."""
    _backdrop(cv, t, 11, tint=(12, 14, 34))
    a = _fade(t, dur, 0.45, 0.45)
    put_text(cv, text, 640, 330, 72, fill=(244, 238, 226), serif=True, stroke=2, alpha=a)
    w = 150 * ease((t - 0.2) / 0.6)
    cv.line([(640 - w, 392), (640 + w, 392)], (*RED, a), 3)
    if sub:
        put_text(cv, sub, 640, 428, 28, fill=(214, 190, 160), bold=False, alpha=a)
    if en:
        put_text(cv, en, 640, 466 if sub else 432, 22, fill=(170, 176, 200), bold=False, alpha=a)
    cv.rect(0, 0, W, H, fill=(0, 0, 0, 1 - a))


def _bell(cv, x, y, s, col, ring=0.0):
    with cv.at(x, y, rot=ring):
        cv.blob([(-0.55 * s, 0.35 * s), (-0.42 * s, -0.1 * s), (-0.22 * s, -0.5 * s), (0, -0.6 * s), (0.22 * s, -0.5 * s),
                 (0.42 * s, -0.1 * s), (0.55 * s, 0.35 * s)], fill=col)
        cv.rect(-0.62 * s, 0.30 * s, 1.24 * s, 0.14 * s, fill=col, r=0.07 * s)
        cv.ellipse(0, 0.55 * s, 0.14 * s, 0.12 * s, fill=col)


def end_card(cv, t, dur, title='', sub='', next_title='', next_label='পরের গল্প', button='সাবস্ক্রাইব করো',
             line='', en='', figure=None, thumb=None, **kw):
    """End card.  figure(cv, t): optional painter for a character on the left (world units, 1280x720);
    thumb(cv, t, x, y, w, h): optional painter for the next-story panel picture."""
    _backdrop(cv, t, 23)
    a = _fade(t, dur, 0.7, 0.5)
    if figure is not None:
        with cv.group(a):
            figure(cv, t)
    cx = 800 if figure is not None else 640
    put_text(cv, title, cx, 150, 66, fill=(250, 228, 176), serif=True, stroke=2.5, alpha=a)
    if sub:
        put_text(cv, sub, cx, 212, 28, fill=(226, 170, 128), alpha=a)
    # subscribe button (gentle pulse)
    pulse_ = 1 + 0.035 * math.sin(t * 5.0) * (1 if t > 1.0 else 0)
    bw, bh = (measure(button, 34) + 120) * pulse_, 68 * pulse_
    by = 292
    pop = ease_back(clamp((t - 0.5) / 0.4))
    if pop > 0.01:
        with cv.at(cx, by, 0, pop):
            cv.rect(-bw / 2, -bh / 2, bw, bh, fill=(*RED, a), r=14)
            put_text(cv, button, -22, 0, 34 * pulse_, fill=(255, 255, 255), alpha=a)
            _bell(cv, bw / 2 - 46, -2, 20 * pulse_, (255, 236, 170, a), ring=14 * math.sin(t * 9.0) * (1 if (t % 2.4) < 0.7 else 0))
    # next story panel
    pw, ph = 420, 236
    px, py = cx - pw / 2, 372 + (1 - ease((t - 0.8) / 0.6)) * 24
    an = a * ease((t - 0.8) / 0.6)
    if an > 0.01:
        with cv.group(an):
            cv.rect(px - 6, py - 6, pw + 12, ph + 12, fill=(226, 214, 190), r=10)
            cv.rect(px, py, pw, ph, fill=(14, 16, 34), r=6)
            if thumb is not None:
                with cv.clip(rect=(px, py, pw, ph)):
                    thumb(cv, t, px, py, pw, ph)
            else:
                cv.glow(px + pw / 2, py + ph / 2, 170, (60, 76, 130), 0.6)
                for sgn in (-1, 1):
                    cv.glow(px + pw / 2 + sgn * 26, py + ph / 2 - 8, 26, (255, 240, 200), 0.95 * (0.7 + 0.3 * math.sin(t * 2.1)))
                    cv.ellipse(px + pw / 2 + sgn * 26, py + ph / 2 - 8, 7, 8, fill=(255, 246, 214))
            cv.rect(px, py + ph - 64, pw, 64, fill=(8, 8, 20, 0.80))
            put_text(cv, next_label, px + 18, py + ph - 44, 20, fill=(232, 160, 110), anchor='l')
            put_text(cv, next_title, px + 18, py + ph - 20, 28, fill=(250, 240, 220), anchor='l')
    if line:
        put_text(cv, line, 640, 664, 26, fill=(214, 214, 226), bold=False, alpha=a)
    if en:
        put_text(cv, en, 640, 694, 18, fill=(160, 166, 190), bold=False, alpha=a)
    cv.rect(0, 0, W, H, fill=(0, 0, 0, 1 - a))


class EndOverlay:
    """End-card elements laid over a live shot (Shot.end_screen): a character on the left half of the frame
    speaks the call to action, the right half carries the title, the subscribe button and the
    "পরের গল্প" panel.  t0 = when the elements start to come in; x = centre of the column.
    thumb(cv, t, x, y, w, h) paints the next-story picture."""

    def __init__(self, t0=0.0, title='', sub='', next_title='', next_label='পরের গল্প', button='সাবস্ক্রাইব করো',
                 thumb=None, x=930.0, shade=0.45):
        self.t0, self.title, self.sub, self.next_title, self.next_label = float(t0), title, sub, next_title, next_label
        self.button, self.thumb, self.x, self.shade = button, thumb, float(x), shade

    def draw(self, cv, t, scene=None):
        t = t - self.t0
        if t <= 0:
            return
        a = clamp(t / 0.7)
        cx = self.x
        for i in range(8):                                    # soft dark panel behind the column
            cv.rect(cx - 300 + i * 12, 0, W - (cx - 300 + i * 12), H, fill=(6, 6, 16, self.shade * a / 8))
        if self.title:
            put_text(cv, self.title, cx, 112, 62, fill=(250, 228, 176), serif=True, stroke=2.5, alpha=a)
        if self.sub:
            put_text(cv, self.sub, cx, 170, 26, fill=(226, 170, 128), alpha=a)
        pulse_ = 1 + 0.035 * math.sin(t * 5.0) * (1 if t > 1.0 else 0)
        bw, bh = (measure(self.button, 32) + 116) * pulse_, 64 * pulse_
        pop = ease_back(clamp((t - 0.4) / 0.4))
        if pop > 0.01:
            with cv.at(cx, 248, 0, pop):
                cv.rect(-bw / 2, -bh / 2, bw, bh, fill=(*RED, a), r=14)
                put_text(cv, self.button, -22, 0, 32 * pulse_, fill=(255, 255, 255), alpha=a)
                _bell(cv, bw / 2 - 44, -2, 19 * pulse_, (255, 236, 170, a), ring=14 * math.sin(t * 9.0) * (1 if (t % 2.4) < 0.7 else 0))
        pw, ph = 400, 225
        px, py = cx - pw / 2, 322 + (1 - ease((t - 0.7) / 0.6)) * 24
        an = a * ease((t - 0.7) / 0.6)
        if an > 0.01:
            with cv.group(an):
                cv.rect(px - 6, py - 6, pw + 12, ph + 12, fill=(226, 214, 190), r=10)
                cv.rect(px, py, pw, ph, fill=(14, 16, 34), r=6)
                if self.thumb is not None:
                    with cv.clip(rect=(px, py, pw, ph)):
                        self.thumb(cv, t, px, py, pw, ph)
                cv.rect(px, py + ph - 62, pw, 62, fill=(8, 8, 20, 0.80))
                put_text(cv, self.next_label, px + 18, py + ph - 43, 20, fill=(232, 160, 110), anchor='l')
                put_text(cv, self.next_title, px + 18, py + ph - 19, 28, fill=(250, 240, 220), anchor='l')
