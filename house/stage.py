"""stage.py - the contracts between sets, props and the renderer: Mood, Layer, SetBase, prop registry.

Colour model (important): sets, props and characters are painted in their *daylight* colours
(albedo).  The renderer multiplies lit layers by light = mood ambient + lamp pools, so the
same set works for day, dusk, night and foggy night, and a lantern carried through a night
lane makes a warm pool by itself.  Only 'sky' layers (unlit backdrop) and 'glow' layers
(emissive: flames, lit windows, moon, eyes) carry the mood's own colours.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

from .gfx import Canvas, W, H

# ------------------------------------------------------------------ moods (palettes)

@dataclass
class Mood:
    """A time-of-day palette.  ambient multiplies lit layers; sky_* are painted unlit."""
    name: str
    sky_top: tuple
    sky_bot: tuple
    ambient: tuple                 # light multiplier (r, g, b) outdoors, 1.0 = full daylight
    indoor: tuple                  # light multiplier indoors (before lamps)
    fog_col: tuple = (108, 120, 164)
    fog: float = 0.0               # 0..1 default density of drifting fog
    stars: float = 0.0             # 0..1
    moon: float = 0.0              # 0..1 (0 = no moon)
    haze: tuple = (0, 0, 0)        # colour that far layers fade towards (aerial perspective)
    vignette: float = 0.35
    grain: float = 0.016
    night: bool = False
    toe: float = 0.80              # night only: darks are multiplied down to this (brights stay), 1 = off

    def but(self, **kw):
        """A copy with some fields changed, e.g. MOODS['night'].but(fog=0.3)."""
        return replace(self, **kw)


MOODS = {
    'day': Mood('day', (150, 196, 226), (226, 232, 222), (1.0, 0.98, 0.94), (0.86, 0.80, 0.72),
                fog_col=(226, 230, 232), fog=0.0, haze=(214, 226, 230), vignette=0.22, grain=0.012),
    'dusk': Mood('dusk', (70, 62, 110), (236, 142, 86), (0.80, 0.60, 0.56), (0.50, 0.40, 0.40),
                 fog_col=(190, 140, 130), fog=0.08, stars=0.15, haze=(214, 140, 110), vignette=0.32),
    # nights were deepened for episode 2 (they read as dusk in episode 1): lower ambient, darker sky; the
    # renderer also lays a dark toe over night frames (Mood.toe) so lamps and moonlit patches stand out.
    'night': Mood('night', (6, 9, 28), (24, 32, 72), (0.155, 0.195, 0.39), (0.05, 0.068, 0.155),
                  fog_col=(80, 92, 134), fog=0.10, stars=1.0, moon=1.0, haze=(22, 30, 66),
                  vignette=0.46, grain=0.018, night=True),
    # added for episode 2: grey winter dawn, mist on the ground, the light flat and cool before the sun is up
    'dawn': Mood('dawn', (120, 136, 170), (226, 206, 196), (0.62, 0.64, 0.72), (0.40, 0.40, 0.46),
                 fog_col=(200, 206, 216), fog=0.30, stars=0.0, haze=(190, 196, 210), vignette=0.30, grain=0.014),
    'fog_night': Mood('fog_night', (12, 15, 36), (46, 56, 96), (0.20, 0.24, 0.43), (0.055, 0.074, 0.16),
                      fog_col=(98, 110, 150), fog=0.55, stars=0.25, moon=0.7, haze=(54, 66, 108),
                      vignette=0.48, grain=0.02, night=True),
}


def mood(m) -> Mood:
    return m if isinstance(m, Mood) else MOODS[m]

# ------------------------------------------------------------------ set layers

@dataclass
class Layer:
    """One parallax layer of a set.

    kind:  'sky'   unlit backdrop painted in the mood's colours (sky, stars, moon disc, far haze)
           'bg'    lit, behind the actors; receives wall shadows
           'front' lit, in front of the actors (door frames, foreground trunks, bed foot ...)
           'glow'  emissive, added after lighting with bloom (lit windows, lamp flames, moon halo)
    parallax: 1.0 = moves with the action plane, <1 = far (moves less on pans), >1 = near.
    static: True when draw() does not depend on time - the renderer caches it as a bitmap plate.
    draw(cv, t): paints in world units; must cover x in [-160, width+160], y in [-90, 810]
                 for full-frame layers so camera shake / zoom-out never shows a hole.
    """
    name: str
    kind: str
    draw: Callable
    parallax: float = 1.0
    static: bool = True


@dataclass
class Wall:
    """A vertical plane of a set that receives cast shadows (world units, y down).

    x0..x1 and y_top..y_base bound the plane on screen (y_base = its foot).
    ground_y: the ground line the plane stands on, i.e. its depth - a caster with feet at a
              larger y stands in front of it (default y_base; a house wall behind a raised
              veranda has its foot above the yard, so give the yard-side ground line here).
    pad:      overdraw sideways and upwards (full-width interior walls that run out of frame).
    openings: rects (x, y, w, h) or point lists that show what lies beyond the wall (window
              openings, open doorways).  No shadow is painted inside them."""
    x0: float
    x1: float
    y_base: float
    y_top: float
    ground_y: Optional[float] = None
    pad: float = 0.0
    openings: tuple = ()

    @property
    def depth(self):
        return self.y_base if self.ground_y is None else self.ground_y


class SetBase:
    """Base class of every set.  Subclasses fill in geometry attributes and layers()."""
    name = 'set'
    width = W                  # world width (>1280 allows pans)
    height = H
    indoor = False
    floor_y = 500              # wall/floor join (interiors) or top of walkable ground (exteriors)
    walk = (520, 690)          # y range where feet may stand
    wall = None                # (x0, x1, y_base, y_top) of the main wall that can receive cast shadows
    openings = ()              # windows / open doorways of `wall`: rects (x, y, w, h) or point lists
    walls = None               # explicit list of Wall planes (overrides wall + openings)
    ground = None              # where ground shadows may fall: rects (x, y, w, h) / point lists;
    #                            None = everything below floor_y
    anchors: dict = {}         # named points: 'door', 'window', 'lamp_niche', 'ghat_top', ...

    def __init__(self, mood_='night', seed=0, **opts):
        self.mood = mood(mood_)
        self.seed = seed
        self.opts = opts
        self.anchors = dict(type(self).anchors)

    def layers(self) -> list:
        raise NotImplementedError

    def anchor(self, name):
        return self.anchors[name]

    def wall_planes(self) -> list:
        """The planes that receive wall shadows, as Wall objects (the renderer asks once per scene)."""
        if self.walls is not None:
            return list(self.walls)
        if self.wall is None:
            return []
        x0, x1, yb, yt = self.wall
        full = x0 <= 0 and x1 >= self.width           # a wall that runs out of frame on both sides
        return [Wall(x0, x1, yb, yt, pad=200.0 if full else 0.0, openings=tuple(self.openings))]

    def ground_area(self) -> list:
        """Shapes (rects or point lists) of the ground that receives cast shadows."""
        if self.ground is not None:
            return list(self.ground)
        return [(-4000.0, float(self.floor_y), 8000.0 + self.width, 4000.0)]

# ------------------------------------------------------------------ props registry

@dataclass
class PropDef:
    name: str
    draw: Callable                       # draw(cv, t=0.0, **state): body, origin = base centre on the ground
    w: float = 40.0                      # natural size in world units (for layout / lineup sheets)
    h: float = 40.0
    glow: Optional[Callable] = None      # glow(cv, t=0.0, **state): emissive parts, same origin
    light: Optional[dict] = None         # {'dx','dy','color','radius','flicker'}: point light when state lit>0
    hang: Optional[tuple] = None         # = grip for props that hang from the hand / a hook, else None
    defaults: dict = field(default_factory=dict)
    # -- how a hand holds it (Actor.hold) --
    grip: tuple = (0.0, 0.0)             # the point of the prop that sits in the hand, relative to the origin
    carry: str = 'upright'               # 'hang' | 'rigid' | 'upright' (see prop())
    hand: str = 'grip'                   # hand pose while holding: 'grip' | 'pinch' | 'flat' ...
    arm: str = 'side'                    # arm style of the 'hold' gesture: 'hang' | 'side' | 'up' | 'chest'
    held: dict = field(default_factory=dict)   # state overrides while carried, e.g. bucket handle_up=True


PROPS: dict = {}
CARRY_MODES = ('hang', 'rigid', 'upright')


def prop(name, w=40, h=40, light=None, hang=None, grip=None, carry=None, hand='grip', arm=None, held=None, **defaults):
    """Decorator registering a prop body painter.  The painter draws with its origin (0, 0)
    at the base centre resting on the ground and y going up as negative values.

    Holding (used by Actor.hold): `grip=(dx, dy)` is the point of the prop that sits in the hand and
    `carry` says how the prop follows the hand:
      'hang'    hangs under the grip point and swings as a pendulum (lantern, bucket, pot on a rope)
      'rigid'   turns with the hand, its up-axis along the fingers (match, matchbox, a stick)
      'upright' stays vertical whatever the wrist does (cup, glass, kupi, plate, notebook, umbrella)
    `hang=(dx, dy)` is the older spelling of grip + carry='hang'.  `hand` is the hand pose that holds it,
    `arm` the arm style of the 'hold' gesture ('hang' down by the thigh, 'side' held out, 'up' fist
    beside the shoulder, 'chest' in front of the chest) and `held` state overrides that apply while it
    is carried."""
    if grip is None:
        grip = hang if hang is not None else (0.0, 0.0)
        if hang is not None and carry is None:
            carry = 'hang'
    carry = carry or 'upright'
    assert carry in CARRY_MODES, carry

    def deco(fn):
        PROPS[name] = PropDef(name, fn, w, h, None, light, tuple(grip) if carry == 'hang' else None, defaults,
                              tuple(grip), carry, hand, arm or ('hang' if carry == 'hang' else 'side'), dict(held or {}))
        return fn
    return deco


def prop_glow(name):
    """Decorator registering the emissive painter of an already registered prop."""
    def deco(fn):
        PROPS[name].glow = fn
        return fn
    return deco


def draw_prop(cv: Canvas, name, x, y, s=1.0, rot=0.0, t=0.0, glow=False, flip=False, anchor='base', **state):
    """Paint a registered prop with its base centre at (x, y) - or, with anchor='grip', with its grip /
    hang point there (a lantern on a nail, anything in a hand); rot then turns it about that point."""
    d = PROPS[name]
    fn = d.glow if glow else d.draw
    if fn is None:
        return
    st = dict(d.defaults)
    st.update(state)
    with cv.at(x, y, rot, -s if flip else s, s):
        if anchor == 'grip' and (d.grip[0] or d.grip[1]):
            with cv.at(-d.grip[0], -d.grip[1]):
                fn(cv, t=t, **st)
        else:
            fn(cv, t=t, **st)

# ------------------------------------------------------------------ quick previews (for building sets/props)

def quick_preview(set_, t=0.0, scale=1.0, cam_x=None, lights=(), extra=None):
    """Cheap flat-lit still of a set: sky + lit layers * ambient (+ simple lamp pools) + glow.
    Returns a PIL image.  lights = [(x, y, radius, (r, g, b) multipliers)], extra(cv) draws actors/props.
    The real renderer (light.py) is richer; this exists so sets can be judged on their own."""
    from PIL import Image, ImageFilter
    m = set_.mood
    cam_x = set_.width / 2 if cam_x is None else cam_x
    ref = set_.width / 2

    def run(kinds, alpha):
        cv = Canvas.new(W, H, scale, alpha=alpha)
        cv.t = t
        if not alpha:
            cv.clear((0, 0, 0))
        for L in set_.layers():
            if L.kind in kinds:
                with cv.at(-(ref + (cam_x - ref) * L.parallax) + W / 2, 0):
                    L.draw(cv, t)
            if extra is not None and L.kind == 'bg' and 'bg' in kinds and L is [l for l in set_.layers() if l.kind == 'bg'][-1]:
                with cv.at(-cam_x + W / 2, 0):
                    extra(cv)
        return cv.array().astype(np.float32) / 255

    sky = run(('sky',), False)[..., :3]
    lit = run(('bg', 'front'), True)
    glow = run(('glow',), False)[..., :3]
    h, w = sky.shape[:2]
    amb = np.array((m.indoor if set_.indoor else m.ambient)[::-1], np.float32)
    light = np.broadcast_to(amb, (h, w, 3)).copy()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / scale
    for (lx, ly, rad, col) in lights:
        d2 = (xx - (lx - cam_x + W / 2)) ** 2 + (yy - ly) ** 2
        light += (1 / (1 + d2 / rad ** 2))[..., None] * np.array(col[::-1], np.float32)
    out = sky * (1 - lit[..., 3:4]) + lit[..., :3] * light
    gi = Image.fromarray((np.clip(glow, 0, 1) * 255).astype(np.uint8))
    out += glow + 0.8 * np.asarray(gi.filter(ImageFilter.GaussianBlur(10 * scale)), np.float32) / 255
    return Image.fromarray((np.clip(out[..., ::-1], 0, 1) * 255).astype(np.uint8))
