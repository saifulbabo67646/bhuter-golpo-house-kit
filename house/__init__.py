"""house - the animation toolkit of the ভূতের গল্প channel (see README.md).

    from house import *        # Episode, CAST, CharacterSpec, Actor, make_set, WARM ...
"""
from . import props as _props  # registers the props
from . import props_more as _props_more  # ep02 props (cycle, fish ...)
from .actor import Actor, Puppet, Track
from .camera import Camera, framing
from .cards import Card
from .cast import CAST, villager
from .episode import Episode, Shot, Cue
from .gfx import Canvas, W, H, FPS, ease, lerp, clamp
from .poses import POSES, CLIPS, pose, clip, mirror
from .rig import CharacterSpec, EMOTIONS, HAND_POSES, VISEMES
from .scene import Scene, Renderer, Light, Prop, Shadow, WARM, COOL, TV_BLUE
from .sets import SETS, make_set
from . import sets_more as _sets_more  # registers more sets
from . import sets_extra as _sets_extra  # ep02 sets (bamboo_lane, haat, kitchen ...)
from .staging import walk_together, walk_behind, Arrivals
from .stage import MOODS, Mood, PROPS, SetBase, Layer, prop, prop_glow, draw_prop
from .text import bn_num, put_text
from .voice import VoiceBank
from . import sound_more as _sound_more  # ep02 sounds + 'mecho' voice fx

__all__ = [n for n in dir() if not n.startswith('_')]
