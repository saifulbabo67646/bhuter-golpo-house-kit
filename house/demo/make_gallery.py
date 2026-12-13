#!/usr/bin/env python
"""Stills of situations the demo reel does not cover: demo/gallery.png.

    ../.venv/bin/python make_gallery.py

Each function stages one Scene by hand (no Episode, no voices) - handy as copy-paste starting points:
bed + quilt, ghosts in lit scenes, outdoor sets in every mood, a disobedient shadow (Puppet), title cards.
"""
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from house import CAST, COOL, Renderer, Scene, make_set, villager   # noqa: E402
from house.cards import Card                                        # noqa: E402
from house.gfx import Canvas                                        # noqa: E402


def bed_scene():
    """Two children under a quilt, a kupi in the wall niche, something at the door."""
    sc = Scene(make_set('tin_room', 'night', door_open=True))
    bx, by = sc.set.anchors['bed']
    sc.prop('bed', bx - 150, by + 40, layer='bg', w=560)
    for dx in (-90, 60):
        sc.prop('pillow', bx - 150 + dx, by - 82, layer='bg')
    quilt = sc.prop('quilt', bx - 150, by + 10, w=480, h=118, bumps=(-90, 60))
    tukai = sc.actor(CAST['tukai'].but(extras=()), bx - 240, by + 10, pose='lie_quilt')
    bhai = sc.actor(CAST['bhai'], bx - 90, by + 26, pose='lie_quilt')
    sc.tuck_in(quilt, [tukai, bhai])
    kupi = sc.prop('kupi', *sc.set.anchors['niche'], layer='bg', lit=0.8)
    sc.prop('lantern', bx - 470, by + 96, lit=0.45, handle_up=False)            # turned low for the night
    ghost = sc.actor(CAST['ghost_child'], 190, 520)
    ghost.look(tukai, 0)
    tukai.emote('terrified', 0).look(ghost, 0)
    bhai.emote('asleep', 0)
    door = sc.set.anchors['door']
    sc.pool(lambda cv, t: cv.poly([(door[0] - 80, door[1]), (door[0] + 80, door[1]), (door[0] + 260, 700), (door[0] - 30, 700)],
                                  fill=(255, 255, 255)), color=COOL, blur=16, level=0.6)
    sc.shadow(ghost, kupi, k=1.3, spread=1.1)
    sc.cam.cut(x=600, y=400, zoom=1.12)
    return sc, 1.0


def ghat_scene():
    """Foggy pond ghat: the wet child on the steps, Tukai with a lantern, frozen."""
    sc = Scene(make_set('pond_ghat', 'fog_night'))
    gx, gy = sc.set.anchors['ghat_top']
    ghost = sc.actor(CAST['ghost_child'], gx + 30, gy - 20)
    tukai = sc.actor(CAST['tukai'], gx - 420, gy + 60)
    tukai.hold('lantern', 'l', lit=0.9, height=0.5)
    tukai.react(0.2, source=ghost)
    ghost.look(tukai, 0)
    ghost.gesture('reach', at=0, hold=None, target=(gx - 120, gy - 150), side='l', hand='open')
    sc.cam.cut(x=gx - 180, y=420, zoom=1.2)
    return sc, 1.2


def grove_scene():
    """Bamboo grove at night: Baba pushes on with a lantern, the tall shadow waits between the stems."""
    sc = Scene(make_set('bamboo_grove', 'night'))
    cx, cy = sc.set.anchors['centre']
    baba = sc.actor(CAST['baba'], cx - 360, cy + 10)
    baba.hold('lantern', 'r', lit=1.0, height=0.2)
    baba.walk_to(cx + 300, at=0.0, carry='r')
    baba.gesture('look_back', at=0.6, hold=None, dir=-1)
    baba.emote('scared', 0.6)
    man = sc.actor(CAST['shadow_man'], cx + 230, cy - 60)
    man.look(baba, 0)
    eyes = sc.actor(CAST['eyes'], cx - 560, cy - 90)
    eyes.look(baba, 0)
    sc.cam.cut(x=cx - 60, y=400, zoom=1.1)
    return sc, 1.6


def courtyard_scene():
    """Dusk in the courtyard: Thakuma lights the tulsi lamp, Ma at the clay oven, Didi watches."""
    sc = Scene(make_set('courtyard', 'dusk'))
    ox, oy = sc.set.anchors['oven']
    tx, ty = sc.set.anchors['tulsi']
    ma = sc.actor(CAST['ma'], ox + 120, oy + 50, face=-0.6, pose='squat')
    ma.gesture('reach', at=0, hold=None, target=(ox + 30, oy - 40), side='l', hand='flat')
    sc.prop('pitha_plate', ox + 210, oy + 70)
    th = sc.actor(CAST['thakuma'], tx - 110, ty + 40, face=0.7)
    th.hold('kupi', 'r', lit=1.0, height=0.75, swing=False)
    didi = sc.actor(CAST['didi'], 760, 650)
    didi.gesture('wave', at=0, hold=None, side='l')
    didi.emote('happy', 0)
    bhai = sc.actor(CAST['bhai'], 600, 660)
    bhai.walk_to(1400, at=0.0, run=True)
    sc.cam.cut(x=800, y=400, zoom=1.0)
    return sc, 0.8


def platform_scene():
    """Last train gone: Dadu under an umbrella, a veiled woman at the far end of the platform."""
    sc = Scene(make_set('railway_platform', 'fog_night'))
    bx, by = sc.set.anchors['bench_floor']
    dadu = sc.actor(CAST['dadu'], bx - 260, by + 24)
    dadu.hold('umbrella', 'r', height=0.7, open=1.0)
    dadu.gesture('head_turn', at=0, hold=None, yaw=0.7)
    dadu.emote('suspicious', 0)
    bride = sc.actor(CAST['ghost_bride'], bx + 330, by + 16)
    sc.cam.cut(x=bx, y=360, zoom=1.0)
    return sc, 1.0


def veranda_scene():
    """Day: school veranda, a crowd of villagers and children (2-6 people interacting)."""
    sc = Scene(make_set('school_veranda', 'day'))
    yx, yy = sc.set.anchors['yard']
    teacher = sc.actor(villager(2, 'oldman'), yx - 60, yy - 30)
    teacher.gesture('point', at=0, hold=None, target=sc.set.anchors['bell'], side='l')
    kids = [sc.actor(villager(3 + i, kind), yx + 110 + i * 92, yy - 10 + (i % 2) * 26) for i, kind in enumerate(('boy', 'girl', 'boy'))]
    for i, k in enumerate(kids):
        k.look(teacher, 0)
        k.emote(('happy', 'surprised', 'sleepy')[i], 0)
    kids[0].gesture('wave', at=0, hold=None, side='r')
    late = sc.actor(CAST['tukai'].but(extras=()), yx - 620, yy + 20)
    late.walk_to(yx - 200, at=0.0, run=True)
    woman = sc.actor(villager(1, 'woman'), yx + 520, yy + 10, face=-0.7)
    woman.look(late, 0)
    sc.cam.cut(x=yx, y=400, zoom=1.0)
    return sc, 0.7


def puppet_scene():
    """A shadow that disobeys: Didi sits still, her shadow (a Puppet) stands up and waves."""
    sc = Scene(make_set('tin_room', 'night'))
    lamp = sc.prop('lantern', 330, 600, lit=1.0, handle_up=False)
    didi = sc.actor(CAST['didi'], 480, 590, pose='hug_knees')      # left of the window: no shadow is painted inside an opening
    didi.emote('scared', 0)
    pup = sc.puppet(didi)
    pup.release(0.0)
    pup.pose('stand', at=0.0, dur=0.6)
    pup.gesture('wave', at=0.3, hold=None, side='r')
    sc.shadow(pup, lamp, k=1.25, spread=1.3)
    sc.cam.cut(x=560, y=400, zoom=1.15)
    return sc, 1.6


def card(kind, t, **kw):
    cv = Canvas.new(1280, 720, 1.0, alpha=False)
    Card(kind, kw.pop('dur', 4.0), **kw).draw(cv, t)
    return cv.to_pil()


if __name__ == '__main__':
    r = Renderer(1280, 720)
    frames = []
    for fn in (bed_scene, ghat_scene, grove_scene, courtyard_scene, platform_scene, veranda_scene, puppet_scene):
        sc, t = fn()
        frames.append(r.still(sc, t))
    frames.append(card('title', 2.2, title='তালা-দেওয়া ঘর', subtitle='পর্ব ২', en='The Locked Room'))
    frames.append(card('chapter', 1.4, dur=2.6, text='সেই রাতে', sub='দ্বিতীয় অধ্যায়', en='That night'))
    cols, tw, th = 3, 800, 450
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * tw, rows * th), (0, 0, 0))
    for i, im in enumerate(frames):
        sheet.paste(im.convert('RGB').resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
    out = os.path.join(HERE, 'gallery.png')
    sheet.save(out)
    print(out)
