"""scene.py - a staged shot (set + actors + props + lights + shadows + camera) and its renderer.

Picture model (see stage.py): everything is painted in daylight albedo, then

    frame = sky  (unlit)
          + bg  * (ambient * (1 - moon/sun ground shadows)   set layers, floor props, contact shadows
                   + lamps * (1 - that lamp's wall and ground shadows))
          ~ fog between background and actors
          + fg  * (ambient + lamps)                          actors and props sorted by depth, set 'front' layers
          + emissive + bloom                                 flames, lit windows, glowing eyes
          ~ light fog in front, vignette, fade, grain
          + UI                                               subtitles, count numerals, titles (unlit)

`Scene` holds the timeline objects; `Renderer` turns (scene, t) into pixels and owns all
per-process caches (set plates, grain, fog texture).  Frames are pure functions of t.
"""
from __future__ import annotations

import math

import cairo
import numpy as np
from PIL import Image, ImageFilter

from .actor import Actor, Puppet, Track
from .camera import Camera, framing
from .gfx import Canvas, W, H, clamp, flicker, hash01, vnoise
from .stage import PROPS, draw_prop, mood as get_mood

WARM = (1.22, 0.80, 0.42)        # hurricane-lantern light (multipliers added to the ambient)
COOL = (0.30, 0.38, 0.62)        # moonlight pool
TV_BLUE = (0.36, 0.48, 0.74)
FORE = 0.40                      # screen y per unit of ground depth (how flat the floor plane is seen)

# Colour grades applied to the finished picture (before subtitles): Scene.grade(name, amount, at, dur).
#   sat      how much of the original colour survives (0 = monochrome)        tint   (r, g, b) multipliers
#   lift     added to every channel (0..255: faded blacks)                    gain   contrast about mid grey
#   soft     0..1 pale haze creeping in from the edges of the frame (a remembered picture)
GRADES = {
    'sepia':  dict(sat=0.30, tint=(1.13, 0.96, 0.76), lift=36.0, gain=0.98, soft=0.5, haze=(214, 196, 160)),   # sixty years ago
    'memory': dict(sat=0.30, tint=(0.92, 0.98, 1.10), lift=10.0, gain=0.92, soft=0.3, haze=(150, 160, 190)),   # a flash of last night
    'cool':   dict(sat=0.78, tint=(0.90, 0.99, 1.12), lift=4.0, gain=1.04, soft=0.0, haze=(0, 0, 0)),          # the present day
    'warm':   dict(sat=1.06, tint=(1.06, 1.0, 0.92), lift=0.0, gain=1.0, soft=0.0, haze=(0, 0, 0)),            # golden morning
}


def _smooth(lo, hi, v):
    u = clamp((v - lo) / (hi - lo))
    return u * u * (3 - 2 * u)


def _shape_path(c, shapes, grow=0.0):
    """Add rects (x, y, w, h) / point lists to the current cairo path."""
    for sh in shapes:
        if len(sh) == 4 and not hasattr(sh[0], '__len__'):
            c.rectangle(sh[0] - grow, sh[1] - grow, sh[2] + 2 * grow, sh[3] + 2 * grow)
        else:
            c.move_to(*sh[0])
            for q in sh[1:]:
                c.line_to(*q)
            c.close_path()

# ------------------------------------------------------------------ scene objects

class Light:
    """A point light.  level and position can be keyed; follow=(actor, 'hand_r') or a callable t -> (x, y).
    ground: the ground line (y of the floor spot) under the light, a number or a callable t -> y.  It
    tells the shadow code how deep in the room the light is (a bulb at y=120 hanging over the mat:
    ground=600).  None = follow's actor, else guessed from y."""

    def __init__(self, x=640.0, y=400.0, color=WARM, radius=330.0, flicker_=1.0, level=1.0, follow=None, seed=0, ground=None):
        self.pos = Track((float(x), float(y)))
        self.color, self.radius, self.flicker, self.seed = color, radius, flicker_, seed
        self.level = Track(float(level))
        self.follow = follow
        self.ground = ground

    def set(self, level, at=0.0, dur=0.0):
        self.level.key(at, float(level), dur)
        return self

    def move_to(self, x, y, at=0.0, dur=1.0):
        self.pos.key(at, (float(x), float(y)), dur)
        return self

    def samples(self, t):
        lvl = self.level.value(t)
        if lvl <= 0.003:
            return []
        if self.follow is None:
            x, y = self.pos.value(t)
        elif callable(self.follow):
            x, y = self.follow(t)
        else:
            x, y = self.follow[0].point(self.follow[1], t)
        return [(x, y, tuple(c * lvl for c in self.color), self.radius, self.flicker, self.seed)]


class Prop:
    """A registered prop placed in the scene.  State (lit, open, on ...) and position can be keyed.

        lamp = scene.prop('lantern', 640, 640, lit=0.0)
        lamp.set('lit', 1.0, at=4.2, dur=0.5)
    layer: 'fg' (sorted with the actors by ground y) or 'bg' (flat on the floor / wall, behind every actor).
    """

    def __init__(self, name, x, y, s=1.0, rot=0.0, layer='fg', z=None, flip=False, **state):
        self.name = name
        self.d = PROPS[name]
        self.pos = Track((float(x), float(y)))
        self.rot = Track(float(rot))
        self.scale = Track(float(s))
        self.visible = Track(1.0)
        self.layer, self.z, self.flip = layer, z, flip
        self.casts_shadow = False       # True: this prop throws a ground shadow like an actor does
        st = dict(self.d.defaults)
        st.update(state)
        self.tracks = {k: Track(v) for k, v in st.items()}
        self.seed = int(x * 7 + y * 13) % 9973

    def set(self, key, value, at=0.0, dur=0.0):
        if key not in self.tracks:
            self.tracks[key] = Track(value)
        self.tracks[key].key(at, value, dur)
        return self

    def move_to(self, x, y, at=0.0, dur=0.5):
        self.pos.key(at, (float(x), float(y)), dur)
        return self

    def show(self, at=0.0):
        self.visible.key(at, 1.0, 0.0)
        return self

    def hide(self, at=0.0):
        self.visible.key(at, 0.0, 0.0)
        return self

    def state(self, t):
        return {k: tr.value(t) for k, tr in self.tracks.items()}

    def position(self, t):
        return self.pos.value(t)

    def point(self, name, t):
        """'base' = origin, 'light' = flame position, 'top' = top centre."""
        x, y = self.pos.value(t)
        s = self.scale.value(t)
        if name == 'light' and self.d.light:
            return (x + self.d.light.get('dx', 0) * s, y + self.d.light.get('dy', 0) * s)
        if name == 'top':
            return (x, y - self.d.h * s)
        if name in ('head', 'eyes'):                              # what an actor looks at
            return (x + self.d.light.get('dx', 0) * s, y + self.d.light.get('dy', 0) * s) if self.d.light else (x, y - self.d.h * s * 0.5)
        return (x, y)

    def draw(self, cv, t, glow=False):
        if self.visible.value(t) < 0.5:
            return
        if getattr(self, 'shadow_only', False) and cv.sil is None:
            return                                  # only its shadow is seen (ShadowPlay / ground shadows draw it as a silhouette)
        x, y = self.pos.value(t)
        draw_prop(cv, self.name, x, y, self.scale.value(t), self.rot.value(t), t, glow, self.flip, **self.state(t))

    def samples(self, t):
        L = self.d.light
        if L is None or self.visible.value(t) < 0.5:
            return []
        key = L.get('state', 'lit')
        lvl = self.tracks[key].value(t) if key in self.tracks else 0.0
        if 'flare' in self.tracks:
            lvl *= 1 + 1.5 * self.tracks['flare'].value(t)
        if lvl <= 0.003:
            return []
        x, y = self.point('light', t)
        return [(x, y, tuple(c * lvl for c in L['color']), L['radius'], L.get('flicker', 1.0), self.seed)]


class Shadow:
    """A shadow puppet on a wall of the set: the silhouette of `caster` thrown by `light`.

    caster: an Actor, a Puppet (a shadow with a will of its own) or a Prop.
    light:  the Light / Prop / Actor whose lamp throws it (the shadow dies with the lamp).
    k       size of the shadow relative to the caster.  None = from the depths (ground y) of lamp,
            caster and wall: about 1.05 for somebody standing against the wall, up to 2.2 close
            to the lamp.
    spread  how far the shadow slides sideways away from the lamp (None = follows k).
    strength 0..1, keyable: shadow.fade(0.0, at=t, dur=1.0).  On the wall the shadow is the
            absence of this lamp's light: darkest and crispest inside the bright pool, fainter
            and softer far from the lamp (Scene.shadow_falloff).
    blur    edge softness in world px (None = grows with the caster's distance from the wall).
    drop    extra offset of the shadow's foot below the wall base.
    dx      keyable sideways offset (shadow.dx.key(t, 40, 1.0): the shadow slides by itself).
    wall    index into the set's wall planes (None = the plane behind the caster).
    physical=False switches off the two physical rules: a caster on the camera side of its
            lamp throws no wall shadow, and a raised lamp pushes the shadow down the wall.
    Scene.shadow_point(shadow, 'head', t) tells where a point of the caster lands on the wall."""

    def __init__(self, caster, light, k=None, spread=None, strength=0.85, blur=None, drop=8.0, dx=0.0, wall=None, physical=True):
        self.caster, self.light = caster, light
        self.k, self.spread, self.blur, self.drop = k, spread, blur, drop
        self.wall, self.physical = wall, physical
        self.strength = Track(float(strength))
        self.dx = Track(float(dx))

    def fade(self, strength, at=0.0, dur=0.6):
        self.strength.key(at, float(strength), dur)
        return self


class Bedding:
    """A quilt with people under it (reference-style bed shot): bodies, then quilt, then hands on its edge."""

    def __init__(self, quilt: Prop, sleepers):
        self.quilt, self.sleepers = quilt, sleepers
        self.z = None

    def position(self, t):
        return self.quilt.position(t)

    def draw(self, cv, t):
        qx, qy = self.quilt.position(t)
        with cv.clip(rect=(qx - 4000, qy - 4000, 8000, 4000 - 2)):      # nothing of the sleepers shows below the quilt
            for a in self.sleepers:
                a.draw(cv, t, 'body')
        self.quilt.draw(cv, t)
        for a in self.sleepers:
            a.draw(cv, t, 'hands')


class Scene:
    def __init__(self, set_, mood=None):
        self.set = set_
        self.mood = get_mood(mood) if mood is not None else set_.mood
        self.cam = Camera(set_.width, set_.height)
        self.actors, self.props, self.lights, self.shadows = [], [], [], []
        self.extras = []            # things with draw(cv, t) and position(t): Bedding, custom drawables
        self.pools = []             # (draw_fn(cv, t), color, blur, level Track)
        self.glows = []             # fn(cv, t): extra emissive painting in world space
        self.ui = []                # objects with draw(cv, t, scene): subtitles, counts, titles (screen space)
        self.fx = {'fade': Track(1.0), 'flash': Track(0.0), 'fog': Track(float(self.mood.fog)), 'ambient': Track(1.0),
                   'vignette': Track(float(self.mood.vignette)), 'fog_front': Track(0.3)}
        self.contact_shadows = True
        self.ground_shadows = True          # actors throw shadows on the ground (from lamps, moon, sun)
        self.ground_shadow_strength = 1.0   # 0..1.3 overall darkness of those shadows
        self.sky_shadow = 'auto'            # moon / sun shadows: 'auto' (outdoors, from mood and the set's moon),
        #                                     None (off) or (dir_x, dir_z, length, strength), see sky_light()
        self.shadow_falloff = 0.45          # 0 = wall shadows equally dark everywhere, 1 = they fade out fast away from the lamp
        self.grades = {}                    # name -> Track(amount): see GRADES / grade()
        # exposure rolloff (ep02): light maps are soft-clipped above `knee` toward `limit` (per pixel, hue kept),
        # so a lantern next to a face lights it warmly instead of burning it to flat orange / white.
        self.light_knee = (0.78, 1.12)      # (knee, limit) for actors and props (front light map)
        self.wall_knee = (0.95, 1.45)       # (knee, limit) for the set (back light map)
        self.ghost_light = 0.55             # scales every self_light ghost's own glow (they read dim, not white)
        self.actor_fill = None              # extra front light on actors (r, g, b); None = a little moonlight at night outdoors
        self._managed = set()

    # -- staging ---------------------------------------------------------------------
    def actor(self, spec, x, y, face=0.0, pose='stand', scale=1.0, name=None, **pose_params) -> Actor:
        a = Actor(spec, x, y, face, pose, scale, name, **pose_params)
        self.actors.append(a)
        return a

    def add(self, actor) -> Actor:
        self.actors.append(actor)
        return actor

    def prop(self, name, x, y, s=1.0, rot=0.0, layer='fg', z=None, flip=False, **state) -> Prop:
        p = Prop(name, x, y, s, rot, layer, z, flip, **state)
        self.props.append(p)
        return p

    def light(self, x=640.0, y=400.0, color=WARM, radius=330.0, flicker_=1.0, level=1.0, follow=None, ground=None) -> Light:
        L = Light(x, y, color, radius, flicker_, level, follow, seed=len(self.lights) * 17 + 3, ground=ground)
        self.lights.append(L)
        return L

    def shadow(self, caster, light, **kw) -> Shadow:
        """Throw caster's shadow on the wall behind it (see Shadow; ground shadows are automatic).
        For a shadow that disobeys: pup = scene.puppet(actor); scene.shadow(pup, lamp) - then key
        gestures on pup."""
        s = Shadow(caster, light, **kw)
        self.shadows.append(s)
        return s

    def puppet(self, owner: Actor, spec=None) -> Puppet:
        """A shadow double of `owner` (not drawn itself).  Use it as the caster of a Shadow."""
        return Puppet(owner, spec)

    def pool(self, draw_fn, color=COOL, blur=10.0, level=1.0, moon=False):
        """A pool of light with any shape (moonlight through a window, a door's glow on the floor).
        draw_fn(cv, t) paints the lit area in world units (any colour).  Returns the level Track.
        moon=True: the pool is moonlight, so the moon / sky shadows on the ground darken it too (a moonlit road
        whose shadows stay crisp and dark instead of being washed over)."""
        tr = Track(float(level))
        self.pools.append((draw_fn, color, blur, tr, bool(moon)))
        return tr

    def tuck_in(self, quilt: Prop, sleepers, place=True) -> Bedding:
        """Put actors under a quilt prop: bodies are hidden by it, hands stay on its top edge.
        place=True slides each sleeper up or down so the quilt's top edge sits just under the chin
        (give them pose='lie_quilt' and any y; x decides where along the bed they lie)."""
        b = Bedding(quilt, list(sleepers))
        if place:
            st, k = quilt.state(0), quilt.scale.value(0)
            top = quilt.position(0)[1] - (st.get('h', 150) + (st.get('bump_h', 0) if st.get('bumps') else 0)) * k
            for a in sleepers:
                x, y = a.position(0)
                chin = 2 * a.point('head', 0)[1] - a.point('top', 0)[1]
                a.move_to(x, y + (top - 12 - chin), at=0.0, dur=0.0)
        self._managed.update(id(a) for a in sleepers)
        self._managed.add(id(quilt))
        self.extras.append(b)
        return b

    def lamp_pos(self, light, t):
        """World position of a light source (Light, lit Prop, or an Actor carrying a lamp)."""
        if isinstance(light, Prop):
            return light.point('light', t)
        if isinstance(light, Light):
            smp = light.samples(t)
            return (smp[0][0], smp[0][1]) if smp else light.pos.value(t)
        smp = light.lights(t)
        return (smp[0][0], smp[0][1]) if smp else light.position(t)

    def lamp_ground(self, light, t):
        """Ground line (y of the floor spot) under a light source = how deep in the set it is.
        None when unknown (a Light without ground= that follows nobody)."""
        if isinstance(light, Prop):
            x, y = light.position(t)
            if y >= self.set.floor_y - 2:
                return y
            for pl in self.wall_planes():                       # mounted on a wall (lamp niche, hook)
                if pl.x0 - pl.pad <= x <= pl.x1 + pl.pad and y <= pl.y_base:
                    return pl.depth + 1.0
            return float(self.set.floor_y)
        if isinstance(light, Light):
            g = light.ground
            if callable(g):
                return float(g(t))
            if g is not None:
                return float(g)
            if light.follow is not None and not callable(light.follow):
                return light.follow[0].position(t)[1]
            return None
        return light.position(t)[1]

    def wall_planes(self):
        if not hasattr(self, '_planes'):
            self._planes = self.set.wall_planes()
        return self._planes

    def shadow_geom(self, shadow: Shadow, t, lamp=None):
        """How a wall shadow is projected at time t (None when the set has no wall):
        {'plane', 'ax', 'ay', 'tx', 'base', 'k', 'blur', 'w'}.  A caster point (px, py) lands at
        (tx + (px - ax) * k, base + (py - ay) * k);  w (0..1) scales the strength."""
        planes = self.wall_planes()
        if not planes:
            return None
        ax, ay = shadow.caster.position(t)
        lx, ly = lamp if lamp is not None else self.lamp_pos(shadow.light, t)
        if shadow.wall is not None:
            plane = planes[shadow.wall]
        else:
            behind = [p for p in planes if p.depth <= ay + 6 and p.x0 - p.pad - 80 <= ax <= p.x1 + p.pad + 80]
            plane = max(behind, key=lambda p: p.depth) if behind else planes[0]
        dc = max(0.0, ay - plane.depth)                         # caster's distance from the wall (ground depth)
        k, spread, w, sink = shadow.k, shadow.spread, 1.0, 0.0
        gl = self.lamp_ground(shadow.light, t)
        if gl is not None:
            dl = max(gl - plane.depth, 1.0)
            gap = dl - dc                                       # > 0: the caster sits between lamp and wall
            if k is None:
                mag = dl / max(gap, 0.12 * dl)                  # true magnification, tamed below
                k = 1.05 + 1.15 * (1.0 - math.exp(-(mag - 1.0) / 1.6))
            if shadow.physical:
                w = _smooth(-14.0, 14.0, gap)                   # lamp behind the caster: the shadow falls toward the camera
                hc = max(ay - shadow.caster.point('top', t)[1], 1.0)
                sink = min(max(0.0, (gl - ly) - 0.3 * hc) * (k - 1.0), 0.5 * hc * k)     # a raised lamp throws shorter shadows
        if k is None:
            k = 1.5
        if spread is None:
            spread = 1.0 + 0.9 * (k - 1.0)
        blur = shadow.blur if shadow.blur is not None else 1.5 + 0.03 * dc * k
        return {'plane': plane, 'ax': ax, 'ay': ay, 'k': k, 'blur': blur, 'w': w,
                'tx': lx + (ax - lx) * spread + shadow.dx.value(t), 'base': plane.y_base + shadow.drop + sink, 'spread': spread, 'lx': lx}

    def shadow_point(self, shadow: Shadow, name='top', t=0.0, dy=0.0):
        """Where a point of the shadow's caster ('top', 'head', 'hand_r' ...) lands on the wall - for count
        numerals over shadows, glowing eyes in a shadow, camera targets."""
        g = self.shadow_geom(shadow, t)
        px, py = shadow.caster.point(name, t)
        return (g['tx'] + (px - g['ax']) * g['k'], g['base'] + (py - g['ay']) * g['k'] + dy)

    def sky_light(self, t=0.0):
        """Direction of the moon / sun shadows on the ground: (dir_x, dir_z, length, strength) or None.
        dir = where shadows point on the ground (x = screen right, z = toward the camera), length =
        shadow length / caster height.  'auto': outdoors only; away from the set's moon, long at
        dusk, short by day, faint in fog."""
        if self.sky_shadow != 'auto':
            return self.sky_shadow
        if self.set.indoor:
            return None
        m = self.mood
        moon = getattr(self.set, 'moon_xy', None)
        dx = clamp(-(moon[0] - self.set.width / 2) / 700.0, -0.8, 0.8) if moon else 0.45
        if abs(dx) < 0.25:
            dx = 0.25 if dx >= 0 else -0.25
        fogk = 1.0 - 0.8 * clamp(self.fx['fog'].value(t) / 0.55)
        if m.night:
            length, strength = 0.85, 0.6 * m.moon * fogk
        else:
            b = sum(m.ambient) / 3.0
            length, strength = clamp(0.5 + (0.97 - b) * 3.7, 0.45, 1.8), 0.5 * fogk
        if strength < 0.02:
            return None
        return (dx, math.sqrt(1.0 - dx * dx), length, strength)

    def framing(self, targets, t=0.0, pad=70.0, **kw):
        """Camera (x, y, zoom) framing actors (head to feet) and/or world points at time t."""
        pts = []
        for o in targets:
            if isinstance(o, Actor):
                pts += [o.point('top', t), o.point('feet', t)]
            elif hasattr(o, 'position'):
                pts.append(o.position(t))
            else:
                pts.append(o)
        return framing(pts, pad, **kw)

    # -- effects ---------------------------------------------------------------------
    def fade_in(self, dur=0.6, at=0.0):
        self.fx['fade'].key(at - 1e-3, 0.0, 0.0)
        self.fx['fade'].key(at, 1.0, dur)

    def fade_out(self, at, dur=0.6):
        self.fx['fade'].key(at, 0.0, dur)
        return at + dur

    def dip_to_black(self, at, dur=0.5, hold=0.2):
        """Fade out, hold black, fade back in (use across a time jump inside one shot)."""
        self.fx['fade'].key(at, 0.0, dur)
        self.fx['fade'].key(at + dur + hold, 1.0, dur)
        return at + 2 * dur + hold

    def flash(self, at, amount=0.8, dur=0.35):
        """White flash (lightning, jump scare)."""
        self.fx['flash'].key(at, float(amount), 0.03)
        self.fx['flash'].key(at + 0.04, 0.0, dur)

    def fog(self, density, at=0.0, dur=0.0):
        self.fx['fog'].key(at, float(density), dur)

    def fog_drift(self, speed, at=0.0, dur=0.0):
        """How fast the fog layers drift (1 = normal, 0 = the fog stands still), keyable:
        fog_drift(0, at=12, dur=1.5) lets the fog stop moving, fog_drift(1, at=20, dur=3) lets it go again."""
        if 'fog_drift' not in self.fx:
            self.fx['fog_drift'] = Track(1.0)
        self.fx['fog_drift'].key(at, float(speed), dur)
        self._fog_clock = None
        return self

    def fog_clock(self, t):
        """The fog's own time: the integral of fog_drift (plain t when it was never keyed)."""
        tr = self.fx.get('fog_drift')
        if tr is None:
            return t
        tab = getattr(self, '_fog_clock', None)
        if tab is None:
            acc, tab = 0.0, [0.0]
            for i in range(int(max(self.end_time(), 1.0) * 10) + 40):
                acc += 0.1 * tr.value(i * 0.1 + 0.05)
                tab.append(acc)
            self._fog_clock = tab
        u = max(0.0, t) * 10.0
        i = min(int(u), len(tab) - 2)
        return tab[i] + (tab[i + 1] - tab[i]) * min(u - i, 1.0)

    def ambient(self, k, at=0.0, dur=0.0):
        """Scale the mood's ambient light (power cut: ambient(0.3, at=4)); 1 = normal."""
        self.fx['ambient'].key(at, float(k), dur)

    def grade(self, name, amount=1.0, at=0.0, dur=0.0):
        """Colour-grade the finished picture: a name from GRADES ('sepia' flashback, 'memory', 'cool'
        present day, 'warm'), amount 0..1, keyable (grade('sepia', 1.0, at=4, dur=1.5) fades it in)."""
        assert name in GRADES, name
        self.grades.setdefault(name, Track(0.0)).key(at, float(amount), dur)

    def vapour(self, actor, at=0.0, n=1, every=2.6, strength=1.0, until=None, life=1.7, point='mouth', dir=None):
        """Breath in cold air: soft pale puffs leave `actor`'s mouth (or any skeleton point) at `at`, then every
        `every` seconds, n times (n=None: until `until`).  They drift the way the head faces (dir=+-1 to
        force it), rise and fade.  Returns the list of puff times."""
        times, k = [], 0
        while (n is None and at + k * every < (until if until is not None else at + 60.0)) or (n is not None and k < n):
            times.append(at + k * every)
            k += 1
        seed = actor.seed

        def draw(cv, t):
            for i, t0 in enumerate(times):
                u = (t - t0) / life
                if not (0.0 <= u < 1.0) or actor.ch['visible'].value(t0) < 0.5:
                    continue
                sk = actor._skel(t0)
                x, y = sk.point(point)
                d = dir if dir is not None else (1.0 if math.sin((sk.face + sk.P['yaw']) * math.pi / 2) >= 0 else -1.0)
                if abs(math.sin((sk.face + sk.P['yaw']) * math.pi / 2)) < 0.3 and dir is None:
                    d *= 0.25                                         # facing the camera: the puff mostly rises
                a = 0.20 * strength * (1 - u) ** 1.4 * min(1.0, u / 0.12)
                H = sk.H
                for j in range(3):
                    uu = max(0.0, u - 0.06 * j)
                    px = x + d * (0.05 + 0.20 * uu) * H * (1 + 0.25 * j) + 0.02 * H * vnoise(t * 0.9 + j, seed + i)
                    py = y - (0.02 + 0.10 * uu) * H * (1 + 0.3 * j)
                    cv.glow(px, py, (0.045 + 0.11 * uu) * H * (1 + 0.2 * j), (188, 200, 226), a)
        self.glows.append(draw)
        return times

    def sparks(self, origins, at=0.0, n=36, dur=3.5, color=(255, 214, 130), spread=150.0, rise=90.0, size=3.0):
        """Fireflies: n glowing motes leave the world points `origins` at `at`, drift apart, rise, twinkle
        and die over `dur` seconds (numerals breaking into sparks, embers from a blown lamp)."""
        origins = list(origins)

        def draw(cv, t):
            u = (t - at) / dur
            if not (0.0 <= u < 1.0):
                return
            for i in range(n):
                ox, oy = origins[i % len(origins)]
                a0 = hash01(i, 71) * 6.283
                r = spread * (0.25 + 0.75 * hash01(i, 72)) * (1 - (1 - u) ** 2)
                x = ox + math.cos(a0) * r + 14 * vnoise(t * 0.8 + i, 73)
                y = oy + math.sin(a0) * r * 0.45 - rise * u * (0.4 + hash01(i, 74)) + 8 * vnoise(t * 0.7 + i, 75)
                life = 0.55 + 0.45 * hash01(i, 76)
                a = clamp(1 - u / life) * (0.6 + 0.4 * math.sin(t * (5 + 6 * hash01(i, 77)) + i)) * min(1.0, u / 0.08)
                if a > 0.02:
                    cv.glow(x, y, size * 4.0, color, 0.5 * a)
                    cv.ellipse(x, y, size * 0.55, fill=(*color, a))
        self.glows.append(draw)

    def rain(self, amount=1.0, at=0.0, dur=0.0, angle=8.0, color=(196, 210, 228), seed=0):
        """Falling rain over the whole frame (screen-sized streak field that moves with the camera),
        keyable like fog: rain(1.0) from the start, rain(0.0, at=8, dur=2) lets it stop.  amount 0..1
        sets how many streaks and how visible; angle (degrees) slants them (wind)."""
        if 'rain' not in self.fx:
            self.fx['rain'] = Track(0.0)

            def draw(cv, t):
                a = self.fx['rain'].value(t)
                if a <= 0.01:
                    return
                cx, cy = self.cam.x.value(t), self.cam.y.value(t)
                n = int(260 * a)
                sl = math.tan(math.radians(angle))
                for i in range(n):
                    sp = 900 + 500 * hash01(i, seed + 81)
                    ln = 18 + 22 * hash01(i, seed + 82)
                    x = cx - 900 + (hash01(i, seed + 83) * 1800 + sl * sp * t) % 1800
                    y = cy - 560 + (hash01(i, seed + 84) * 1100 + sp * t) % 1100
                    cv.line([(x, y), (x - sl * ln, y - ln)], (*color, 0.45 * a * (0.5 + 0.5 * hash01(i, seed + 85))), 1.2)
            self.glows.append(draw)
        self.fx['rain'].key(at, float(amount), dur)
        return self

    def end_time(self):
        ts = [a.end_time() for a in self.actors] + [self.cam.end_time()]
        return max(ts) if ts else 0.0

# ------------------------------------------------------------------ renderer

def _rolloff(L, knee, limit):
    """Soft-clip a light map in place: per pixel, the brightest channel above `knee` is compressed so that it
    approaches `limit` asymptotically; all three channels are scaled together (the light keeps its hue)."""
    if limit <= knee:
        return L
    m = L.max(axis=2)
    if float(m.max()) <= knee:
        return L
    over = m > knee
    mo = m[over]
    span = limit - knee
    k = (knee + span * (1.0 - np.exp(-(mo - knee) / span))) / mo
    sc = np.ones_like(m)
    sc[over] = k
    L *= sc[..., None]
    return L


def _np(surf):
    return np.ndarray((surf.get_height(), surf.get_width(), 4), np.uint8, surf.get_data(), strides=(surf.get_stride(), 4, 1))


def _np8(surf):
    return np.ndarray((surf.get_height(), surf.get_width()), np.uint8, surf.get_data(), strides=(surf.get_stride(), 1))


def _fbm_tile(w, h, seed=7):
    """Horizontally tileable soft noise 0..1 (fog texture)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(4):
        gw, gh = 4 * 2 ** o, 2 * 2 ** o
        g = rng.random((gh + 1, gw)).astype(np.float32)
        g = np.concatenate([g, g[:, :1]], axis=1)
        im = Image.fromarray(g, 'F').resize((w + w // gw, h), Image.BICUBIC)
        out += np.asarray(im)[:, :w] * amp
        tot += amp
        amp *= 0.5
    out /= tot
    return np.clip((out - 0.25) / 0.5, 0, 1)


STRIP = 48          # rows composited at a time (1280 x 48 x 3 floats = 0.7 MB: fits the L2 cache)


class Renderer:
    """Renders scenes at a fixed output size.  One per process."""

    def __init__(self, w=W, h=H):
        self.w, self.h = int(w), int(h)
        self.k = self.w / W
        mk = lambda fmt: cairo.ImageSurface(fmt, self.w, self.h)
        self.s_sky, self.s_bg, self.s_fg, self.s_em, self.s_out = (mk(cairo.FORMAT_RGB24), mk(cairo.FORMAT_ARGB32),
                                                                 mk(cairo.FORMAT_ARGB32), mk(cairo.FORMAT_RGB24), mk(cairo.FORMAT_RGB24))
        self.a_sky, self.a_bg, self.a_fg, self.a_em, self.a_out = map(_np, (self.s_sky, self.s_bg, self.s_fg, self.s_em, self.s_out))
        self.lw, self.lh = self.w // 2, self.h // 2
        self.s_mask = cairo.ImageSurface(cairo.FORMAT_A8, self.lw, self.lh)
        self.a_mask = _np8(self.s_mask)
        yy, xx = np.mgrid[0:self.lh, 0:self.lw].astype(np.float32)
        self.X = (xx + 0.5) * (W / self.lw)
        self.Y = (yy + 0.5) * (H / self.lh)
        r2 = ((self.X - W / 2) / (W * 0.62)) ** 2 + ((self.Y - H * 0.48) / (H * 0.62)) ** 2
        self.vig = np.clip(r2, 0, 1.4).astype(np.float32)          # 0 centre .. >1 corners (strength applied per frame)
        self.vig_full = np.asarray(Image.fromarray(self.vig, 'F').resize((self.w, self.h), Image.BILINEAR)).copy()
        self._strip = np.empty((STRIP, self.w, 3), np.float32)     # work buffers of the strip compositor (frame())
        self._tmp = np.empty((STRIP, self.w, 3), np.float32)
        rng = np.random.default_rng(1234)
        # film grain: soft half-resolution noise (x264 spends far fewer bits on it than on per-pixel noise)
        gs = [rng.normal(0, 0.7, (self.h // 2 + 1, self.w // 2 + 1)).astype(np.float32) for _ in range(3)]
        self.grain = [np.asarray(Image.fromarray(g, 'F').resize((self.w, self.h), Image.BILINEAR))[..., None].copy() for g in gs]
        self.fog_tex = _fbm_tile(1024, 256)
        self.qh, self.qw = self.h // 4, self.w // 4
        self.fy = np.linspace(0, H, self.qh, dtype=np.float32)[:, None]
        self.plates = {}
        self.plate_owner = None
        self.out_canvas = Canvas(self.s_out, self.k)
        self.times = {}
        self._silc, self._z = {}, 1.0

    # -- helpers ---------------------------------------------------------------------
    def _canvas(self, surf, cam, parallax=1.0, ref=640.0, clear=None):
        cv = Canvas(surf, self.k)
        if clear is not None:
            cv.clear(clear if clear != 'transparent' else None)
        cx, cy, z = cam
        c = cv.ctx
        c.translate(W / 2, H / 2)
        c.scale(z, z)
        c.translate(-(ref + (cx - ref) * parallax), -(H / 2 + (cy - H / 2) * parallax))
        return cv

    def _plate(self, set_, i, layer, q, opaque=False):
        if self.plate_owner != id(set_):
            self.plates.clear()
            self.plate_owner = id(set_)
        key = (i, q)
        hit = self.plates.get(key)
        if hit is None:
            extra = max(0.0, (set_.width / 2 - W / 2) * (layer.parallax - 1)) + 170
            x0, x1, y0, y1 = -extra, set_.width + extra, -100.0, H + 100.0
            while (x1 - x0) * (y1 - y0) * q * q > 14e6 and q > self.k:
                q -= 0.25 * self.k
            cv = Canvas.new(x1 - x0, y1 - y0, q, alpha=not opaque)     # only the backmost sky plate is opaque
            if layer.kind == 'glow':
                cv.clear((0, 0, 0, 0.0))
            with cv.at(-x0, -y0):
                layer.draw(cv, 0.0)
            hit = (cv.surface, x0, y0, x1 - x0, y1 - y0)
            self.plates[key] = hit
        return hit

    def _layers(self, scene, kinds, surf, cam, t, q, clear, add=False):
        """Paint all set layers of the given kinds onto surf."""
        set_ = scene.set
        ref = set_.width / 2
        first = True
        for i, L in enumerate(scene._layers):
            if L.kind not in kinds:
                continue
            cv = self._canvas(surf, cam, L.parallax, ref, clear if first else None)
            opaque = first and L.kind == 'sky'
            first = False
            if add:
                cv.ctx.set_operator(cairo.OPERATOR_ADD)
            if L.static:
                s, x0, y0, w_, h_ = self._plate(set_, i, L, q, opaque)
                cv.image(s, x0, y0, w_, h_)
            else:
                cv.t = t
                L.draw(cv, t)
        if first and clear is not None:
            Canvas(surf, self.k).clear(clear if clear != 'transparent' else None)
        return not first

    def _up(self, a, box=None):
        """Light map (lh, lw, 3) float32 -> three bilinear float32 planes at output size; box = (x0, y0, x1, y1)
        in output pixels: only that part (planes of shape (y1 - y0, x1 - x0))."""
        if box is None:
            return [np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c]), 'F').resize((self.w, self.h), Image.BILINEAR))
                    for c in range(3)]
        x0, y0, x1, y1 = box
        fx, fy = self.w // self.lw, self.h // self.lh
        # the same samples as the full map: scale a source box that is a few map pixels larger, then crop
        sx0, sy0 = max(0, x0 // fx - 2), max(0, y0 // fy - 2)
        sx1, sy1 = min(self.lw, -(-x1 // fx) + 2), min(self.lh, -(-y1 // fy) + 2)
        size = ((sx1 - sx0) * fx, (sy1 - sy0) * fy)
        out = []
        for c in range(3):
            im = Image.fromarray(np.ascontiguousarray(a[sy0:sy1, sx0:sx1, c]), 'F')
            if sx0 > 0 or sy0 > 0 or sx1 < self.lw or sy1 < self.lh:
                im = Image.fromarray(np.ascontiguousarray(a[..., c]), 'F').resize(size, Image.BILINEAR, box=(sx0, sy0, sx1, sy1))
            else:
                im = im.resize(size, Image.BILINEAR)
            out.append(np.asarray(im)[y0 - sy0 * fy:y1 - sy0 * fy, x0 - sx0 * fx:x1 - sx0 * fx])
        return out

    def _bloom(self):
        """Glow around everything on the emissive surface: (float32 image, x0, y0, x1, y1) covering the part of
        the frame that has any, or None.  Two blurs at quarter size, summed and scaled up once."""
        em32 = self.a_em.view(np.uint32)[..., 0]
        if not (em32[::4, ::4] & 0xFFFFFF).any() and not (em32 & 0xFFFFFF).any():
            return None
        small = Image.frombuffer('RGBX', (self.w, self.h), self.a_em.tobytes(), 'raw', 'RGBX', 0, 1).reduce(4)
        b1 = np.asarray(small.filter(ImageFilter.GaussianBlur(2.5 * self.k)), np.float32)[..., :3]
        b2 = np.asarray(small.filter(ImageFilter.GaussianBlur(9.0 * self.k)), np.float32)[..., :3]
        sm = b1 * np.float32(0.8) + b2 * np.float32(0.9)
        nz = sm.max(axis=2) > 0.2
        ys, xs = np.flatnonzero(nz.any(axis=1)), np.flatnonzero(nz.any(axis=0))
        if not len(ys):
            return None
        qh, qw = sm.shape[:2]
        qy0, qy1, qx0, qx1 = max(0, ys[0] - 2), min(qh, ys[-1] + 3), max(0, xs[0] - 2), min(qw, xs[-1] + 3)
        fx, fy = self.w / qw, self.h / qh
        x0, y0, x1, y1 = int(qx0 * fx), int(qy0 * fy), int(round(qx1 * fx)), int(round(qy1 * fy))
        bm = np.empty((y1 - y0, x1 - x0, 3), np.float32)
        for c in range(3):
            im = Image.fromarray(np.ascontiguousarray(sm[..., c]), 'F')
            bm[..., c] = np.asarray(im.resize((x1 - x0, y1 - y0), Image.BILINEAR, box=(qx0, qy0, qx1, qy1)))
        return bm, x0, y0, x1, y1

    def _mask(self, draw, cam, blur, soft=None):
        """Run draw(cv) with a silhouette canvas on the half-res mask; return float32 0..1 (blurred).
        soft: a second, wider blur radius - then (sharp, soft) is returned."""
        self.s_mask.flush()
        self.a_mask[:] = 0
        self.s_mask.mark_dirty()
        cv = Canvas(self.s_mask, self.k * self.lw / self.w, sil=(255, 255, 255))
        cx, cy, z = cam
        c = cv.ctx
        c.translate(W / 2, H / 2)
        c.scale(z, z)
        c.translate(-cx, -cy)
        draw(cv)
        self.s_mask.flush()
        im = Image.fromarray(self.a_mask.copy(), 'L')
        r = blur * z * self.k * 0.5
        if r > 0.3:
            im = im.filter(ImageFilter.GaussianBlur(r))
        sharp = np.asarray(im, np.float32) * (1 / 255.0)
        if soft is None:
            return sharp
        r2 = math.sqrt(max((soft * z * self.k * 0.5) ** 2 - r * r, 0.0))
        if r2 > 1.0:                                             # wide blur: at half size, it is smooth anyway
            im = im.reduce(2).filter(ImageFilter.GaussianBlur(r2 * 0.5)).resize(im.size, Image.BILINEAR)
        return sharp, np.asarray(im, np.float32) * (1 / 255.0)

    # -- shadows ---------------------------------------------------------------------
    def _ground_casters(self, scene, actors, t, cam):
        """[(drawable, x, y, height, alpha)] of everything that throws a ground shadow and is near the view."""
        cx, cy, z = cam
        hw, hh = W / 2 / z, H / 2 / z
        out = []
        for a in actors:
            sp = a.spec
            if (sp.flat is not None or sp.self_light is not None or sp.alpha < 0.5 or id(a) in scene._managed
                    or not getattr(a, 'casts_shadow', True)):
                continue                                         # ghosts, sleepers under a quilt, opt-outs
            al = a.ch['alpha'].value(t)
            if al < 0.05:
                continue
            x, y = a.position(t)
            hgt = a._skel(t).H
            out.append((a, x, y, hgt, al))
        for p in scene.props:
            if getattr(p, 'casts_shadow', False) and p.visible.value(t) > 0.5 and id(p) not in scene._managed:
                x, y = p.position(t)
                out.append((p, x, y, p.d.h * p.scale.value(t), 1.0))
        reach = 2.4
        return [e for e in out if abs(e[1] - cx) < hw + e[3] * reach and abs(e[2] - cy) < hh + e[3] * reach]

    def _sil(self, obj, t):
        """obj's silhouette as a small A8 bitmap, drawn once per frame and stamped for every shadow
        it throws.  Returns (surface, x0, y0, pixels per world unit)."""
        hit = self._silc.get(id(obj))
        if hit is None:
            x, y = obj.position(t)
            if hasattr(obj, '_skel'):
                hgt = obj._skel(t).H
                x0, y0, w_, h_ = x - 1.15 * hgt, y - 1.32 * hgt, 2.3 * hgt, 1.62 * hgt
            else:                                                # a Prop
                k = obj.scale.value(t)
                w_, h_ = obj.d.w * k + 60, obj.d.h * k + 50
                x0, y0 = x - w_ / 2, y - h_ + 25
            sc = self.k * 0.7 * self._z
            sc = min(sc, math.sqrt(4.5e5 / (w_ * h_)))
            surf = cairo.ImageSurface(cairo.FORMAT_A8, max(2, int(w_ * sc)), max(2, int(h_ * sc)))
            cv = Canvas(surf, sc, sil=(255, 255, 255))
            cv.t = t
            cv.ctx.translate(-x0, -y0)
            obj.draw(cv, t)
            surf.flush()
            hit = self._silc[id(obj)] = (surf, x0, y0, sc)
        return hit

    def _stamp(self, cvm, obj, t, alpha=1.0, source=None):
        """Paint obj's cached silhouette under the canvas' current transform (source: a cairo pattern
        whose alpha shapes it, else a flat alpha)."""
        surf, x0, y0, sc = self._sil(obj, t)
        c = cvm.ctx
        c.save()
        if source is None:
            c.set_source_rgba(1, 1, 1, clamp(alpha))
        else:
            c.set_source(source)
        c.translate(x0, y0)
        c.scale(1 / sc, 1 / sc)
        c.mask_surface(surf, 0, 0)
        c.restore()

    def _ground_shadow(self, cvm, obj, t, x, y, hgt, dx, dz, length, alpha):
        """Paint obj's silhouette laid flat on the ground from its feet (x, y) toward (dx, dz):
        dx = screen right, dz = toward the camera (unit vector); length = shadow length / height."""
        c = cvm.ctx
        sgn = 1.0 if dz >= 0 else -1.0
        c.save()
        c.translate(x, y)
        # local (u, v): u = sideways from the feet, v = up (negative).  The height runs along the
        # light direction; the body's width keeps some thickness when the light comes from the side.
        c.transform(cairo.Matrix(max(abs(dz), 0.35), -0.8 * FORE * dx * sgn, -length * dx, -length * dz * FORE, 0.0, 0.0))
        c.translate(-x, -y)
        g = cairo.LinearGradient(x, y, x, y - 1.05 * hgt)        # fades toward the head end
        g.add_color_stop_rgba(0.0, 1, 1, 1, alpha)
        g.add_color_stop_rgba(1.0, 1, 1, 1, alpha * 0.35)
        self._stamp(cvm, obj, t, source=g)
        c.restore()

    def _lamp_shadows(self, scene, owner, lamp, fall, gcast, t, cam):
        """Shadow mask (lh, lw) 0..1 of one lamp: wall shadows of scene.shadows + ground shadows, or None."""
        lx, ly, col, rad, flk, seed = lamp
        cx, cy, z = cam
        total = None
        # ---- on the walls: per plane, clipped, openings punched out, fading with the lamp's pool
        walls = []
        for sh in scene.shadows:
            if sh.light is not owner:
                continue
            st = sh.strength.value(t)
            if st <= 0.01:
                continue
            g = scene.shadow_geom(sh, t, (lx, ly))
            if g is not None and st * g['w'] > 0.01:
                walls.append((sh, g, st * g['w']))
        if walls:
            wob = 1 + 0.012 * flk * vnoise(t * 7.0, seed)        # the flame dances: so do the shadows
            near = np.clip((fall - 0.10) * (1 / 0.35), 0.0, 1.0)  # 1 inside the bright pool, 0 far out
            groups = {}
            for it in walls:
                groups.setdefault(min(int(it[1]['blur'] // 4), 1), []).append(it)    # crisp ones / soft ones
            wall_m = None
            for items in groups.values():
                blur = sum(it[1]['blur'] for it in items) / len(items)

                def draw(cvm, items=items):
                    for sh, g, st in items:
                        pl = g['plane']
                        with cvm.clip(rect=(pl.x0 - pl.pad, pl.y_top - pl.pad, pl.x1 - pl.x0 + 2 * pl.pad, pl.y_base - pl.y_top + pl.pad)):
                            tx = g['lx'] + (g['ax'] - g['lx']) * g['spread'] * wob + sh.dx.value(t)
                            with cvm.at(tx, g['base'], 0, g['k'] * wob):
                                with cvm.at(-g['ax'], -g['ay']):
                                    self._stamp(cvm, sh.caster, t, st)
                sharp, soft = self._mask(draw, cam, blur, soft=blur * 2.4 + 2.0)
                mk = soft + (sharp - soft) * near                # penumbra widens away from the lamp
                wall_m = mk if wall_m is None else wall_m + mk - wall_m * mk
            fo = clamp(scene.shadow_falloff)
            wall_m *= (1.0 - fo * (1.0 - near ** 0.7)) * (1.0 + 0.08 * near)
            np.minimum(wall_m, 0.97, out=wall_m)
            holes = [o for pl in {id(it[1]['plane']): it[1]['plane'] for it in walls}.values() for o in pl.openings]
            if holes:
                def draw_holes(cvm):
                    c = cvm.ctx
                    c.new_path()
                    _shape_path(c, holes, 1.0)
                    c.set_source_rgba(1, 1, 1, 1)
                    c.fill()
                wall_m *= 1.0 - self._mask(draw_holes, cam, 0.0)
            total = wall_m
        # ---- on the ground: silhouettes laid flat, pointing away from the lamp
        if scene.ground_shadows and gcast and scene.ground_shadow_strength > 0.01:
            gl = scene.lamp_ground(owner, t)
            if gl is None:                                       # a bare Light: near the floor, or hung up at the back
                gl = ly + 20.0 if ly >= scene.set.floor_y else scene.set.floor_y + 40.0
            hl = max(gl - ly, 10.0)                              # lamp height above the ground
            feet = {}                                            # casters whose shadow goes on up a wall
            for sh, g, st in walls:
                for o in (sh.caster, getattr(sh.caster, 'owner', None)):
                    if o is not None:
                        feet[id(o)] = (g['tx'], g['plane'].y_base, _smooth(0.05, 0.5, st))
            items = []
            for (obj, x, y, hgt, al) in gcast:
                if obj is owner and not isinstance(owner, Actor):
                    continue                                     # a lamp does not shadow itself
                vx, vz = x - lx, (y - gl) / FORE
                own = 1.0
                if obj is owner:                                 # carried lamp: thrown to the far side of the body
                    vz = 0.0
                    own = 0.6 * clamp((abs(vx) - 4.0) / 16.0)
                    if own <= 0.0:
                        continue
                dist = math.hypot(vx, vz)
                reach = 1.0 / (1.0 + (dist * dist + (hl - 0.4 * hgt) ** 2) / (rad * rad))   # this lamp's light at the caster
                if reach < 0.035 or dist < 1.0:
                    continue
                length = clamp((0.4 + dist / 380.0) * 170.0 / (hl + 130.0), 0.3, 1.6)
                dx, dz = vx / dist, vz / dist
                foot = feet.get(id(obj))
                if foot is not None and foot[1] < y - 2.0:       # run across the floor to the foot of the wall shadow
                    sx, sy, wgt = foot[0] - x, foot[1] - y, foot[2]
                    n = math.hypot(sx, sy / FORE)
                    ex, ez = sx / n, sy / FORE / n
                    hs = max(y - obj.point('top', t)[1], 0.25 * hgt)
                    need = clamp(1.15 * math.hypot(sx, sy) / (hs * math.hypot(ex, ez * FORE)), length, 3.0)
                    dx, dz, length = dx + (ex - dx) * wgt, dz + (ez - dz) * wgt, length + (need - length) * wgt
                    n = math.hypot(dx, dz) or 1.0
                    dx, dz = dx / n, dz / n
                a = 0.8 * al * scene.ground_shadow_strength * clamp(reach * 6.0) * own
                items.append((obj, x, y, hgt, dx, dz, length, clamp(a)))
            if items:
                area = scene.set.ground_area() if not hasattr(scene, '_ground') else scene._ground
                scene._ground = area

                def draw_ground(cvm):
                    c = cvm.ctx
                    c.new_path()
                    _shape_path(c, area)
                    c.clip()
                    for it in items:
                        self._ground_shadow(cvm, it[0], t, *it[1:])
                gm = self._mask(draw_ground, cam, 4.5)
                total = gm if total is None else total + gm - total * gm
        return total

    # -- the frame -------------------------------------------------------------------
    def frame(self, scene: Scene, t: float, n: int = 0):
        """Render scene at time t.  Returns the output array (h, w, 4) uint8 B, G, R, X (valid until the next call)."""
        set_ = scene.set
        m = scene.mood
        if not hasattr(scene, '_layers'):
            scene._layers = set_.layers()
            scene._has_sky = any(L.kind == 'sky' for L in scene._layers)
            zq = clamp(math.ceil(scene.cam.max_zoom() * 4 - 1e-6) / 4, 1.0, 2.5)
            scene._q = self.k * zq
        cam = scene.cam.state(t)
        cx, cy, z = cam
        q = scene._q
        self._silc, self._z = {}, z          # per-frame silhouette cache (shadows)
        # ---- albedo passes
        if scene._has_sky:
            self._layers(scene, ('sky',), self.s_sky, cam, t, q, (0, 0, 0))
        self._layers(scene, ('bg',), self.s_bg, cam, t, q, 'transparent' if scene._has_sky else (0, 0, 0))
        cv = self._canvas(self.s_bg, cam)
        cv.t = t
        ents = []
        for p in scene.props:
            if id(p) in scene._managed:
                continue
            if p.layer == 'bg':
                p.draw(cv, t)
            else:
                ents.append((p.z if p.z is not None else p.position(t)[1], 1, p))
        actors = [a for a in scene.actors if a.ch['visible'].value(t) > 0.5]
        if scene.contact_shadows:
            for a in actors:
                if (a.spec.flat is not None or a.spec.self_light is not None or id(a) in scene._managed
                        or getattr(a, 'shadow_only', False)):
                    continue
                sk = a._skel(t)
                wd = (0.20 if sk.P['pelvis'] > 0.6 else 0.30) * sk.H
                al = 0.30 * a.ch['alpha'].value(t)
                cv.glow(sk.x + sk.P['root_dx'] * sk.H, sk.y + 3, wd, (10, 6, 12), al, ry=wd * 0.22)
        drawn = [a for a in actors if not getattr(a, 'shadow_only', False)]     # shadow_only: casts shadows, is never drawn
        for a in drawn:
            if id(a) not in scene._managed:
                ents.append((a.z if a.z is not None else a.position(t)[1], 2, a))
        for e in scene.extras:
            ents.append((e.z if e.z is not None else e.position(t)[1], 0, e))
        ents.sort(key=lambda e: (e[0], e[1]))
        cv = self._canvas(self.s_fg, cam, clear='transparent')
        cv.t = t
        for _, _, e in ents:
            e.draw(cv, t)
        self._layers(scene, ('front',), self.s_fg, cam, t, q, None)
        # ---- emissive
        self._layers(scene, ('glow',), self.s_em, cam, t, q, (0, 0, 0), add=True)
        cv = Canvas(self.s_em, 1.0)                        # actors and props hide the set's glows behind them
        cv.ctx.set_operator(cairo.OPERATOR_DEST_OUT)
        cv.ctx.set_source_surface(self.s_fg, 0, 0)
        cv.ctx.paint()
        cv = self._canvas(self.s_em, cam)
        cv.t = t
        cv.ctx.set_operator(cairo.OPERATOR_ADD)
        for p in scene.props:
            if p.d.glow is not None:
                p.draw(cv, t, glow=True)
        for a in drawn:
            a.draw_glow(cv, t)
        for g in scene.glows:
            g(cv, t)
        for s in (self.s_sky, self.s_bg, self.s_fg, self.s_em):
            s.flush()
        # ---- light maps (half res, B G R order)
        amb_k = scene.fx['ambient'].value(t)
        amb = np.array((m.indoor if set_.indoor else m.ambient)[::-1], np.float32) * amb_k
        Lb = np.empty((self.lh, self.lw, 3), np.float32)
        Lb[:] = amb
        Lf = np.empty_like(Lb)
        Lf[:] = amb * 1.12
        gcast = self._ground_casters(scene, actors, t, cam) if scene.ground_shadows else []
        sky = scene.sky_light(t) if gcast else None
        skym = None
        if sky is not None and scene.ground_shadow_strength > 0.01:      # moon / sun shadows: part of the ambient is blocked
            area = scene.set.ground_area()

            def draw_sky(cvm):
                c = cvm.ctx
                c.new_path()
                _shape_path(c, area)
                c.clip()
                for (obj, x, y, hgt, al) in gcast:
                    self._ground_shadow(cvm, obj, t, x, y, hgt, sky[0], sky[1], sky[2], al)
            skym = (1.0 - self._mask(draw_sky, cam, 3.5) * min(sky[3] * scene.ground_shadow_strength, 0.9))[..., None]
            Lb *= skym
        sources = []
        for o in list(scene.lights) + list(scene.props):
            for smp in o.samples(t):
                sources.append((o, smp))
        for a in actors:
            for smp in a.lights(t):
                sources.append((a, smp + (a.seed,)))
        for owner, (lx, ly, col, rad, flk, seed) in sources:
            sx, sy = (lx - cx) * z + W / 2, (ly - cy) * z + H / 2
            d2 = (self.X - sx) ** 2 + (self.Y - sy) ** 2
            fall = 1.0 / (1.0 + d2 / (rad * z) ** 2)
            c = np.array(col[::-1], np.float32) * flicker(t, seed, flk)
            lamp = fall[..., None] * c
            Lf += lamp * 0.96
            mask = self._lamp_shadows(scene, owner, (lx, ly, col, rad, flk, seed), fall, gcast, t, cam)
            if mask is not None:                                # a shadow = this lamp's light taken away
                lamp = lamp * (1.0 - mask)[..., None]
            Lb += lamp
        for pl in scene.pools:
            fn, col, blur, lvl = pl[:4]
            v = lvl.value(t)
            if v > 0.003:
                mask = self._mask(lambda cvm: fn(cvm, t), cam, blur)[..., None] * (np.array(col[::-1], np.float32) * v)
                Lf += mask * 0.7
                if len(pl) > 4 and pl[4] and skym is not None:          # moonlight: the moon shadows fall in it too
                    mask = mask * skym
                Lb += mask
        fill = scene.actor_fill
        if fill is None and m.night and not set_.indoor:
            fill = tuple(0.16 * v * amb_k for v in m.ambient)           # a little moonlight on faces
        if fill is not None and max(fill) > 0:
            Lf += np.array(fill[::-1], np.float32)
        for a in actors:
            sl, lm = a.spec.self_light, a.ch['light'].value(t)
            if sl is not None or abs(lm - 1) > 0.01:
                mask = self._mask(lambda cvm: a.draw(cvm, t), cam, 1.0)[..., None]
                if abs(lm - 1) > 0.01:
                    Lf *= 1 + mask * (lm - 1)
                if sl is not None:
                    Lf += mask * (np.array(sl[::-1], np.float32) * np.float32(scene.ghost_light))
        _rolloff(Lf, *scene.light_knee)
        _rolloff(Lb, *scene.wall_knee)
        # ---- composite (float32, 0..255), in horizontal strips: every pass then stays inside the CPU cache,
        #      which matters more than anything else at 1280x720 with three workers sharing the memory bus
        w, h = self.w, self.h
        lb = self._up(Lb)
        ys = np.flatnonzero(self.a_fg[..., 3].max(axis=1))
        if len(ys):
            fy0, fy1 = int(ys[0]), int(ys[-1]) + 1
            xs = np.flatnonzero(self.a_fg[fy0:fy1, :, 3].max(axis=0))
            fx0, fx1 = int(xs[0]), int(xs[-1]) + 1
            lf = self._up(Lf, (fx0, fy0, fx1, fy1))
        else:
            fy0 = fy1 = fx0 = fx1 = 0
        fog = scene.fx['fog'].value(t)
        ff = scene.fx['fog_front'].value(t)
        fa = None
        if fog > 0.004:
            fa = self._fog(scene, t, cam, fog)
            fc = np.array(m.fog_col[::-1], np.float32) * (0.75 + 0.25 * amb_k)
        bloom = self._bloom()
        em32 = self.a_em.view(np.uint32)[..., 0]
        vg = scene.fx['vignette'].value(t)
        fade = scene.fx['fade'].value(t)
        fl = scene.fx['flash'].value(t)
        g = None
        if m.grain > 0:
            k = n // 2                                            # grain changes "on twos"
            g = self.grain[k % 3]
            if (k // 3) % 2:
                g = g[::-1]
            if (k // 6) % 2:
                g = g[:, ::-1]
            gk = np.float32(m.grain * 255.0 * (0.55 + 0.45 * fade))
        grades = []
        for gname, gtr in scene.grades.items():
            ga = gtr.value(t)
            if ga > 0.004:
                G = GRADES[gname]
                grades.append((np.float32(ga), np.float32(G['sat']), np.array(G['tint'][::-1], np.float32), np.float32(G['lift']),
                               np.float32(G['gain']), np.float32(G['soft']), np.array(G['haze'][::-1], np.float32)))
        self.s_out.flush()
        tmp_all = self._tmp
        for y0 in range(0, h, STRIP):
            y1 = min(h, y0 + STRIP)
            sl = slice(y0, y1)
            o, tmp = self._strip[:y1 - y0], tmp_all[:y1 - y0]
            bg = self.a_bg[sl]
            for c in range(3):
                np.multiply(bg[..., c], lb[c][sl], out=o[..., c])
            if scene._has_sky and bg[..., 3].min() < 255:
                inv = (255.0 - bg[..., 3:4].astype(np.float32)) * (1 / 255.0)
                np.multiply(self.a_sky[sl, :, :3], inv, out=tmp)
                o += tmp
            if fa is not None:
                np.subtract(fc, o, out=tmp)
                tmp *= fa[sl]
                o += tmp
            a0, a1 = max(y0, fy0), min(y1, fy1)
            if a1 > a0:                                           # actors and props, lit by the front light map
                f = self.a_fg[a0:a1, fx0:fx1]
                sub = o[a0 - y0:a1 - y0, fx0:fx1]
                sub *= (255.0 - f[..., 3:4].astype(np.float32)) * (1 / 255.0)
                for c in range(3):
                    sub[..., c] += f[..., c] * lf[c][a0 - fy0:a1 - fy0]
            if bloom is not None:
                bm, bx0, by0, bx1, by1 = bloom
                if (em32[sl] & 0xFFFFFF).any():
                    o += self.a_em[sl, :, :3]
                a0, a1 = max(y0, by0), min(y1, by1)
                if a1 > a0:
                    o[a0 - y0:a1 - y0, bx0:bx1] += bm[a0 - by0:a1 - by0]
            if fa is not None and ff > 0.01:
                np.subtract(fc, o, out=tmp)
                tmp *= fa[sl] * np.float32(ff)
                o += tmp
            for (ga, gsat, gtint, glift, ggain, gsoft, ghaze) in grades:
                luma = o[..., 0:1] * np.float32(0.114) + o[..., 1:2] * np.float32(0.587) + o[..., 2:3] * np.float32(0.299)
                np.subtract(o, luma, out=tmp)
                tmp *= gsat
                tmp += luma
                tmp -= 118.0
                tmp *= ggain
                tmp += 118.0 + glift
                tmp *= gtint
                if gsoft > 0:
                    edge = np.clip(self.vig_full[sl] * 1.25 - 0.2, 0.0, 1.0)[..., None] * gsoft
                    tmp += (ghaze - tmp) * edge
                tmp -= o
                tmp *= ga
                o += tmp
            if m.night and m.toe < 0.999:                        # deepen the darks, keep lamps and moonlight
                np.multiply(o, np.float32((1.0 - m.toe) / 255.0), out=tmp)
                tmp += np.float32(m.toe)
                o *= tmp
            o *= (np.float32(fade) - np.float32(vg * fade) * self.vig_full[sl])[..., None]
            if fl > 0.003:
                np.subtract(255.0, o, out=tmp)
                tmp *= np.float32(fl)
                o += tmp
            if g is not None:
                np.multiply(g[sl], gk, out=tmp[..., :1])
                o += tmp[..., :1]
            np.clip(o, 0, 255, out=o)
            self.a_out[sl, :, :3] = o
        self.s_out.mark_dirty()
        # ---- UI
        if scene.ui:
            cvu = self.out_canvas
            cvu.t = t
            for u in scene.ui:
                u.draw(cvu, t, scene)
            self.s_out.flush()
        return self.a_out

    def _fog(self, scene, t, cam, density):
        """Fog alpha (h, w, 1): two drifting noise layers, thickest in a band above the ground line."""
        cx, cy, z = cam
        t = scene.fog_clock(t)
        T = self.fog_tex
        th, tw = T.shape
        acc = np.zeros((self.qh, self.qw), np.float32)
        for (speed, par, sc, wgt, seed) in ((9.0, 0.7, 0.42, 0.6, 0.0), (-17.0, 1.1, 0.7, 0.4, 311.0)):
            wx = (np.arange(self.qw, dtype=np.float32) * (W / self.qw) - W / 2) / z + cx * par + t * speed + seed
            wy = (np.arange(self.qh, dtype=np.float32) * (H / self.qh) - H / 2) / z + cy
            xi = np.mod(wx * sc, tw).astype(np.intp) % tw        # float32 mod can return tw itself
            yi = np.clip(wy * sc * 0.5 + 40, 0, th - 1).astype(np.intp)
            acc += T[yi][:, xi] * wgt
        band = scene.set.floor_y
        wy = (self.fy - H / 2) / z + cy
        prof = 0.35 + 0.65 * np.exp(-((wy - band) / 170.0) ** 2)
        a = np.clip(density * (0.35 + 1.1 * acc) * prof, 0, 0.92).astype(np.float32)
        return np.asarray(Image.fromarray(a, 'F').resize((self.w, self.h), Image.BILINEAR))[..., None]

    def still(self, scene, t, n=0):
        """Render one frame as a PIL image."""
        a = self.frame(scene, t, n)
        return Image.fromarray(np.ascontiguousarray(a[..., 2::-1]))
