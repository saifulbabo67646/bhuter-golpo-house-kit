"""episode.py - the episode pipeline: an episode is a list of shots; shots auto-fit their voice lines.

    from house import *

    ep = Episode(__file__, title_bn='পাঁচ নম্বর ছায়া', title_en='The Fifth Shadow')   # reads voice/lines.json beside the file

    ep.title_card(dur=4)

    @ep.shot('room', set='tin_room', mood='night')
    def room(s):                                   # s is a Shot: a Scene plus a time cursor
        s.amb('room_night'); s.music('nostalgia', gain_db=-4)
        tukai = s.actor('tukai', 560, 620, pose='sit_cross')
        thakuma = s.actor('thakuma', 760, 620, pose='sit_cross')
        s.wait(0.6)
        c = s.say('t01')                           # places the voice, subtitles, lip-sync; cursor moves past the line
        thakuma.look(tukai, at=c.t0)
        s.say('th01', pause=0.6)
        s.sfx('sting', at=s.t - 0.3)

    ep.end_card(next_title='তালা-দেওয়া ঘর')
    if __name__ == '__main__':
        ep.main()                                  # CLI: --preview --timeline --requests --still --sheet --shots --jobs

A line id refers to voice/lines.json (id, speaker, voice, style, text_bn, text_en); its audio is
voice/<id>.wav.  A missing WAV gives an estimated duration and silence, so pictures can be cut first.
"""
from __future__ import annotations

import math
import os
import sys

from .actor import Actor, FPS
from .cards import Card
from .cast import CAST
from .rig import CharacterSpec
from .scene import Scene, Prop, WARM
from .sets import make_set
from .stage import SetBase
from .text import Subtitles, Count, Caption, NARRATOR_COL, DIALOGUE_COL, GHOST_COL, bn_num
from .voice import VoiceBank, lip_track, SR


class Cue:
    """Where a voice line landed on the shot clock."""

    def __init__(self, line, t0, t1):
        self.line, self.t0, self.t1 = line, t0, t1
        self.dur = t1 - t0

    def at(self, u):
        """Time at fraction u (0..1) of the line."""
        return self.t0 + self.dur * u


class Shot:
    """One shot: a Scene plus a time cursor `t` that say() / wait() advance.

    Staging calls (actor, prop, light, shadow, puppet, pool, tuck_in, fog, ambient, flash, framing) are
    passed through to the Scene; `cam` is its Camera.  Actions on actors take `at=` times on the shot clock -
    use `s.t` (the cursor) or the Cue returned by say()."""

    def __init__(self, ep, name, set_='tin_room', mood='night', **set_opts):
        self.ep, self.name = ep, name
        self.set = set_ if isinstance(set_, SetBase) else make_set(set_, mood, **set_opts)
        self.scene = Scene(self.set)
        self.cam = self.scene.cam
        self.t = 0.0
        self.subs = Subtitles()
        self.scene.ui.append(self.subs)
        self.sub_pos = 'bottom'            # default subtitle zone for this shot: 'bottom' | 'top'
        self.audio = []
        self.people = {}
        self.cues = []
        self.tail = 0.35
        self.dur = None
        self.start = 0.0
        self._fade_out = None
        self.dissolve = 0.0                # seconds of cross-dissolve from the previous shot (dissolve_in)
        self.prev = None

    def __getattr__(self, name):           # staging passthrough to the Scene
        if name in ('prop', 'light', 'shadow', 'puppet', 'pool', 'tuck_in', 'fog', 'ambient', 'flash', 'framing', 'fade_in',
                    'dip_to_black', 'add', 'grade', 'vapour', 'sparks'):
            return getattr(self.scene, name)
        raise AttributeError(name)

    # -- staging -----------------------------------------------------------------------
    def actor(self, who, x, y, face=0.0, pose='stand', scale=1.0, name=None, **pose_params) -> Actor:
        """Add a character: who = a name in the episode's cast or a CharacterSpec."""
        spec = who if isinstance(who, CharacterSpec) else self.ep.cast[who]
        a = self.scene.actor(spec, x, y, face, pose, scale, name or spec.name, **pose_params)
        self.people[a.name] = a
        return a

    def anchor(self, name):
        return self.set.anchor(name)

    # -- time ----------------------------------------------------------------------------
    def wait(self, dt):
        self.t += dt
        return self.t

    def at(self, t):
        self.t = float(t)
        return self.t

    def hold_until(self, t):
        self.t = max(self.t, t)
        return self.t

    # -- voice ----------------------------------------------------------------------------
    def say(self, line_id, who=None, at=None, pause=0.35, sub=None, fx=None, gain_db=0.0, gesture=False):
        """Speak a voice line at the cursor (or at=...).  Adds subtitles (sub: 'top' | 'bottom' | False,
        default = self.sub_pos), lip-sync on the speaking actor (who, or the actor named like the line's
        speaker), and moves the cursor to the end of the line + pause.  Returns a Cue."""
        ln = self.ep.voice.get(line_id)
        t0 = self.t if at is None else float(at)
        t1 = t0 + ln.dur
        narrator = ln.speaker in self.ep.narrators
        if who is None:
            who = self.people.get(ln.speaker)
        # mouth shapes from the Bengali text, timed on the WAV (or on the estimated duration while there is none)
        env = lip_track(ln.audio, ln.text_bn, FPS, dur=ln.dur)
        if who is not None and not narrator:
            who.say(t0, env)
            if gesture:
                who.gesture('talk', at=t0, hold=max(0.2, ln.dur - 0.5), env=who.talking, side=gesture if gesture in ('l', 'r') else 'r')
        if fx is None:
            fx = 'narrator' if narrator else ('ghost' if ln.speaker in self.ep.ghosts else 'room' if self.set.indoor else 'outdoor')
        pan = 0.0
        if who is not None and not narrator:
            pan = max(-0.35, min(0.35, (who.position(t0)[0] - self.cam.state(t0)[0]) / 900.0))
        self.audio.append(dict(kind='voice', t=t0, line=ln, fx=fx, gain_db=gain_db, pan=pan))
        pos = self.sub_pos if sub is None else sub
        if pos:
            col = NARRATOR_COL if narrator else GHOST_COL if ln.speaker in self.ep.ghosts else self.ep.colors.get(ln.speaker, DIALOGUE_COL)
            self.subs.add(t0, t1 + min(0.25, pause), ln.text_bn, ln.text_en, pos, col, quote=not narrator)
        cue = Cue(ln, t0, t1)
        self.cues.append(cue)
        if at is None:
            self.t = t1 + pause
        return cue

    # -- sound ----------------------------------------------------------------------------
    def sfx(self, name, at=None, gain_db=0.0, pan=0.0, **kw):
        """One-shot from sound.SFX at the cursor (or at=...).  Extra keywords go to the sound's generator
        (n=, interval=, dur=, hard= ...); space=0..1 sets its share of room reverb (default 0.1, 0 = dry)."""
        self.audio.append(dict(kind='sfx', t=self.t if at is None else float(at), name=name, gain_db=gain_db, pan=pan, kw=kw))

    def amb(self, name, gain_db=0.0, at=0.0, until=None, **kw):
        """Ambience bed from sound.AMBIENCE for the whole shot (or at..until).  The same bed in
        neighbouring shots plays through without a seam; a different bed in the next shot crossfades
        with this one around the cut.  fade= seconds of fade in / out (default 1.0) - give a long one to
        a drone that should creep in."""
        self.audio.append(dict(kind='amb', t=float(at), until=until, name=name, gain_db=gain_db, kw=kw))

    def music(self, name, gain_db=0.0, at=0.0, until=None, **kw):
        """Music bed from sound.MUSIC (ducked under speech), continuous across neighbouring shots."""
        self.audio.append(dict(kind='music', t=float(at), until=until, name=name, gain_db=gain_db, kw=kw))

    # -- overlays ---------------------------------------------------------------------------
    def count(self, n, pos, at=None, hold=2.0, color=(255, 226, 150), wrong=False, ting=True, size=64.0, text=None, **kw):
        """Pop a Bengali numeral at a world position (or a callable t -> (x, y)); wrong=True = the one too many.
        More keywords go to text.Count: fade= (slow fade-in), outline=True (hollow), pulse=, pulse_slow=,
        fill_at= / fill_color= (a hollow numeral that fills), out= (fade-out seconds)."""
        t0 = self.t if at is None else float(at)
        col = (255, 120, 90) if wrong else color
        c = Count(text or (bn_num(n) + ('?' if wrong else '')), pos, t0, t0 + hold, col, size, **kw)
        self.scene.ui.append(c)
        if ting:
            self.sfx('count_ting', at=t0, step=int(n) - 1, wrong=wrong)
        return c                                                 # set c.t1 later to keep it up until a cut

    def slide_row(self, counts, centre, gap=70.0, at=0.0, dur=0.9, stagger=0.08, lift=26.0):
        """Gather Count numerals into a tidy row without any of them crossing another on the way.
        Slots are given in the order the numerals stand on screen at `at` (left to right), so paths never
        cross; each one starts `stagger` s after its left neighbour and arcs up by `lift` (more for the
        far ones), so two numerals never sit on top of each other mid-slide.  centre = (x, y) world point of
        the row's middle (or t -> (x, y)).  Returns the list of slot positions."""
        from .gfx import ease as _ease
        n = len(counts)
        def p_at(c, t):
            return c.pos(t) if callable(c.pos) else c.pos
        order = sorted(counts, key=lambda c: p_at(c, at)[0])
        cpos = centre if callable(centre) else (lambda t, c=tuple(centre): c)
        slots = []
        for i, c in enumerate(order):
            src = p_at(c, at)
            off = (i - (n - 1) / 2.0) * gap
            t0 = at + i * stagger
            old = c.pos
            def fn(t, old=old, src=src, off=off, t0=t0, i=i):
                if t <= t0:
                    return old(t) if callable(old) else old
                cx, cy = cpos(t)
                u = _ease(min(1.0, (t - t0) / dur))
                dst = (cx + off, cy)
                arc = math.sin(math.pi * u) * lift * (1 + 0.35 * abs(i - (n - 1) / 2.0))
                return (src[0] + (dst[0] - src[0]) * u, src[1] + (dst[1] - src[1]) * u - arc)
            c.pos = fn
            slots.append((cpos(at + dur)[0] + off, cpos(at + dur)[1]))
        return slots

    def caption(self, bn, en='', at=0.3, dur=3.2, pos=(70, 560)):
        """Place / time caption."""
        self.scene.ui.append(Caption(bn, en, at, at + dur, pos))

    def fade_to_black(self, at=None, dur=0.5):
        """Fade the picture out inside the shot (subtitles stay): narration over black, dip to black."""
        return self.scene.fade_out(self.t if at is None else at, dur)

    def fade_out(self, dur=0.6):
        """Fade to black at the end of the shot (with fade_in on the next shot this is a dip to black)."""
        self._fade_out = dur

    def dissolve_in(self, dur=0.8):
        """Cross-dissolve into this shot from the last frame of the previous one (which is held still)."""
        self.dissolve = float(dur)

    def end_screen(self, at=None, **kw):
        """Lay the end-card elements (subscribe button, next-story panel, tag line) over this live shot, so a
        character can speak the call to action in the picture.  Keywords: see cards.EndOverlay."""
        from .cards import EndOverlay
        o = EndOverlay(self.t if at is None else float(at), **kw)
        self.scene.ui.insert(0, o)                       # under the subtitles
        return o

    def _finish(self):
        if self.dur is None:
            self.dur = max(self.t, self.scene.end_time(), max([c.t1 for c in self.cues], default=0.0)) + self.tail
        if self._fade_out:
            self.scene.fade_out(self.dur - self._fade_out, self._fade_out)
        self.nframes = max(1, int(round(self.dur * FPS)))
        self.dur = self.nframes / FPS

    def frame(self, renderer, t, n=0):
        if self.dissolve > 0 and t < self.dissolve and self.prev is not None:
            held = getattr(renderer, '_held', None)
            if held is None or held[0] is not self:                       # the previous shot's last frame, once per worker
                p = self.prev
                was, p.dissolve = p.dissolve, 0.0
                held = renderer._held = (self, p.frame(renderer, p.dur - 1.0 / FPS, p.nframes - 1).copy())
                p.dissolve = was
            a = renderer.frame(self.scene, t, n)
            u = t / self.dissolve
            u = u * u * (3 - 2 * u)
            a[..., :3] = (held[1][..., :3].astype('float32') * (1 - u) + a[..., :3].astype('float32') * u + 0.5).astype('uint8')
            return a
        return renderer.frame(self.scene, t, n)


class CardShot:
    """A full-screen card on the timeline."""

    def __init__(self, card: Card):
        self.card, self.name, self.dur = card, card.name, card.dur
        self.audio, self.cues = card.audio, []
        self.nframes = max(1, int(round(self.dur * FPS)))
        self.dur = self.nframes / FPS
        self.start = 0.0
        self.dissolve, self.prev = 0.0, None

    def frame(self, renderer, t, n=0):
        return renderer.card(self.card, t, n)


class Episode:
    def __init__(self, root, title_bn='', title_en='', cast=None, name=None, voice_dir=None, voice_tempo=None):
        """root: the episode folder (or its script's __file__).  voice/ and out/ live inside it;
        voice_dir = another folder that holds lines.json and the WAVs (e.g. ../../stories/ep01/voice);
        voice_tempo = factor or {speaker | line id | 'default': factor}: play the takes faster at the same pitch."""
        self.root = os.path.dirname(os.path.abspath(root)) if os.path.isfile(root) else os.path.abspath(root)
        self.name = name or os.path.basename(self.root)
        self.title_bn, self.title_en = title_bn, title_en
        self.cast = dict(CAST)
        if cast:
            self.cast.update(cast)
        self.voice = VoiceBank(os.path.abspath(voice_dir) if voice_dir else os.path.join(self.root, 'voice'), tempo=voice_tempo,
                               cache_dir=os.path.join(self.root, 'out', 'voice_cache') if voice_tempo else None)
        self.narrators = {'narrator'}
        self.ghosts = {'ghost', 'ghost_child', 'ghost_bride'}
        self.colors = {}                   # speaker -> subtitle colour
        self.items = []                    # ('shot', name, fn, set, mood, opts) | ('card', Card)
        self.shots = None

    # -- declaring ----------------------------------------------------------------------
    def shot(self, name, set='tin_room', mood='night', **set_opts):
        """Decorator: register a shot builder `fn(s: Shot)`."""
        def deco(fn):
            self.items.append(('shot', name, fn, set, mood, set_opts))
            return fn
        return deco

    def title_card(self, dur=4.0, title=None, subtitle='', en=None, **kw) -> Card:
        c = Card('title', dur, title=title or self.title_bn, subtitle=subtitle, en=self.title_en if en is None else en, **kw)
        self.items.append(('card', c))
        return c

    def chapter(self, text, sub='', en='', dur=2.6, **kw) -> Card:
        c = Card('chapter', dur, text=text, sub=sub, en=en, name='chapter:' + text, **kw)
        self.items.append(('card', c))
        return c

    def end_card(self, dur=6.0, next_title='', **kw) -> Card:
        kw.setdefault('title', self.title_bn)
        c = Card('end', dur, next_title=next_title, **kw)
        self.items.append(('card', c))
        return c

    def card(self, draw, dur=4.0, name='card') -> Card:
        """A full-screen card painted by `draw(cv, t, dur)` (a hand-made title card, a map, a letter)."""
        c = Card('custom', dur, draw=draw, name=name)
        self.items.append(('card', c))
        return c

    def black(self, dur=0.5) -> Card:
        c = Card('black', dur)
        self.items.append(('card', c))
        return c

    # -- building -------------------------------------------------------------------------
    def build(self, only=None):
        """Run the shot builders (once).  only = list of shot names to keep."""
        if self.shots is None:
            shots = []
            for it in self.items:
                if it[0] == 'card':
                    shots.append(CardShot(it[1]))
                else:
                    _, name, fn, set_, mood, opts = it
                    s = Shot(self, name, set_, mood, **opts)
                    fn(s)
                    s._finish()
                    shots.append(s)
            self.shots = shots
        if only:
            self.shots = [s for s in self.shots if s.name in only]
        f = 0
        for i, s in enumerate(self.shots):
            s.prev = self.shots[i - 1] if i else None
            s.f0 = f
            s.start = f / FPS
            f += s.nframes
        self.nframes = f
        self.duration = f / FPS
        return self.shots

    def locate(self, n):
        """Global frame number -> (shot, local time)."""
        for s in self.shots:
            if n < s.f0 + s.nframes:
                return s, (n - s.f0) / FPS
        s = self.shots[-1]
        return s, s.dur - 1 / FPS

    def timeline(self):
        """Human-readable cut list."""
        self.build()
        out = [f'{self.name}: {self.duration:.1f}s, {len(self.shots)} shots, {self.nframes} frames']
        for s in self.shots:
            out.append(f'  {s.start:7.2f}  {s.dur:6.2f}s  {s.name}')
            for c in s.cues:
                flag = ' (estimated, no WAV)' if c.line.estimated else ''
                out.append(f'      {s.start + c.t0:7.2f}-{s.start + c.t1:7.2f}  [{c.line.speaker}] {c.line.id}: {c.line.text_en or c.line.text_bn}{flag}')
        miss = self.voice.missing()
        out.append(f'voice lines: {len(self.voice.lines)}, missing WAVs: {len(miss)}' + (' -> ' + ' '.join(miss) if miss else ''))
        return '\n'.join(out)

    # -- audio ----------------------------------------------------------------------------
    def mix_audio(self, path, lufs=-16.0, tp=-1.0):
        """Build the whole soundtrack (voices, ambience, music with ducking, sfx) and master it to a WAV."""
        from . import sound
        self.build()
        mx = sound.Mixer(self.duration + 0.25)
        beds = {'amb': [], 'music': []}
        for s in self.shots:
            for ev in s.audio:
                k = ev['kind']
                if k == 'voice':
                    if ev['line'].audio is not None:
                        mx.voice(s.start + ev['t'], ev['line'].audio, ev['gain_db'], ev['pan'], ev['fx'])
                elif k == 'sfx':
                    mx.sfx(ev['name'], s.start + ev['t'], ev['gain_db'], ev['pan'], **ev['kw'])
                else:
                    t1 = s.dur if ev['until'] is None else min(ev['until'], s.dur)
                    beds[k].append([s.start + ev['t'], s.start + t1, ev['name'], ev['gain_db'], tuple(sorted(ev['kw'].items()))])
        for k, regs in beds.items():
            regs.sort(key=lambda r: (r[2], repr(r[4]), r[3], r[0]))
            merged = []
            for r in regs:
                if merged and merged[-1][2:] == r[2:] and r[0] <= merged[-1][1] + 0.06:
                    merged[-1][1] = max(merged[-1][1], r[1])
                else:
                    merged.append(list(r))
            for (t0, t1, name, gain, kw) in merged:
                kw = dict(kw)
                fade = kw.pop('fade', 1.0)
                fade = min(fade, (t1 - t0) / 1.6)
                t0, t1 = max(0.0, t0 - fade / 2), min(self.duration, t1 + fade / 2)      # crossfade centred on the cut
                (mx.amb if k == 'amb' else mx.music)(name, t0, t1, gain, fade=fade, **kw)
        stereo = mx.mixdown()
        return sound.master(stereo, path, lufs=lufs, tp=tp, inplace=True)

    # -- rendering ---------------------------------------------------------------------------
    def render(self, out=None, preview=False, jobs=3, only=None, audio=True):
        from .render import render_episode
        self.build(only)
        if out is None:
            os.makedirs(os.path.join(self.root, 'out'), exist_ok=True)
            out = os.path.join(self.root, 'out', self.name + ('_preview' if preview else '') + '.mp4')
        return render_episode(self, out, preview=preview, jobs=jobs, audio=audio)

    def still(self, t, path=None, size=(1280, 720)):
        """Render the frame at global time t (seconds) or 'shotname:local_t'.  Returns a PIL image."""
        from .scene import Renderer
        from .render import get_renderer
        self.build()
        if isinstance(t, str) and ':' in t:
            name, lt = t.rsplit(':', 1)
            s = next(x for x in self.shots if x.name == name)
            lt = float(lt)
        else:
            s, lt = self.locate(int(float(t) * FPS))
        from PIL import Image
        import numpy as np
        a = s.frame(get_renderer(*size), lt, int(lt * FPS))
        im = Image.fromarray(np.ascontiguousarray(a[..., 2::-1]))
        if path:
            im.save(path)
        return im

    def sheet(self, path, n=24, cols=6, size=(640, 360), times=None):
        """Contact sheet of n frames spread over the episode (or at the given global times)."""
        from PIL import Image
        self.build()
        times = times or [(i + 0.5) * self.duration / n for i in range(n)]
        rows = (len(times) + cols - 1) // cols
        sheet = Image.new('RGB', (cols * size[0], rows * size[1]))
        for i, t in enumerate(times):
            sheet.paste(self.still(t, size=size), ((i % cols) * size[0], (i // cols) * size[1]))
        sheet.save(path)
        return path

    def main(self, argv=None):
        """Command line for an episode script."""
        import argparse
        ap = argparse.ArgumentParser(description=f'{self.name}: render / inspect the episode')
        ap.add_argument('--preview', action='store_true', help='640x360, fast encode')
        ap.add_argument('--jobs', type=int, default=3, help='worker processes (max 3)')
        ap.add_argument('--shots', help='comma-separated shot names to render only those')
        ap.add_argument('--out', help='output mp4 path')
        ap.add_argument('--timeline', action='store_true', help='print the cut list and missing voices')
        ap.add_argument('--requests', action='store_true', help='write voice/REQUESTS.md')
        ap.add_argument('--still', help='render one frame: seconds or shot:seconds')
        ap.add_argument('--sheet', type=int, nargs='?', const=24, help='contact sheet with N frames')
        ap.add_argument('--no-audio', action='store_true')
        a = ap.parse_args(argv)
        only = a.shots.split(',') if a.shots else None
        if a.requests:
            print('wrote', self.voice.export_requests())
            return
        self.build(only)
        if a.timeline:
            print(self.timeline())
            return
        os.makedirs(os.path.join(self.root, 'out'), exist_ok=True)
        if a.still:
            p = a.out or os.path.join(self.root, 'out', 'still.png')
            self.still(a.still, p, (640, 360) if a.preview else (1280, 720))
            print('wrote', p)
            return
        if a.sheet:
            p = a.out or os.path.join(self.root, 'out', 'sheet.png')
            print('wrote', self.sheet(p, a.sheet))
            return
        stats = self.render(a.out, a.preview, min(3, max(1, a.jobs)), None, not a.no_audio)
        print(stats)
