#!/usr/bin/env python
"""Demo reel of the house toolkit: "পাঁচ নম্বর ছায়া" in about 75 seconds.

    ../.venv/bin/python make_demo.py              # -> demo.mp4 (1280x720)
    ../.venv/bin/python make_demo.py --preview    # quick 640x360 check
    ../.venv/bin/python make_demo.py --timeline | --sheet 24 | --still room:9.2 | --requests

It is also the reference example of an episode script: a title-less cold open (exterior), a courtyard
scene (profile walks, a turn to the back, a sari sit-down, a whispered line, walking away from the camera),
one long interior shot staged with camera cuts, and an end card.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))          # the channel folder that contains house/

from house import *                                                 # noqa: E402
from house.actor import Actor                                       # noqa: E402

ep = Episode(HERE, title_bn='পাঁচ নম্বর ছায়া', title_en='The Fifth Shadow', name='demo')


# ---------------------------------------------------------------- 1. cold open: the house in the fog
@ep.shot('house', set='mud_house', mood='fog_night', house_scale=0.8)
def house(s):
    s.fade_in(0.8)
    s.amb('night', gain_db=2)
    s.amb('wind', gain_db=-11, strength=0.3)
    s.music('nostalgia', gain_db=-3, seed=4, fade=2.4)              # the same call in the next shot lets it ring out over the cut
    s.cam.cut(x=760, y=372, zoom=1.0)
    s.cam.move(x=820, y=384, zoom=1.16, at=0.0, dur=6.0, ease_='linear')
    s.caption('মাঘ মাস, ১৯৯৬', 'A winter night, 1996', at=0.5, dur=3.6, pos=(930, 520))
    # a villager hurries home past the house with a lantern: moving light pool, planted-foot walk
    man = s.actor(villager(0, 'man'), 250, 668)
    man.hold('lantern', 'r', lit=0.9, height=0.15)
    man.walk_to(1500, at=0.0, speed=165)
    s.sfx('owl', at=0.0, gain_db=8, pan=0.4)                        # featured sounds stay clear of the narration
    s.sfx('steps', at=1.0, n=7, interval=0.52, gain_db=-3, pan=-0.3)
    s.wait(0.9)
    s.say('n01', pause=0.3)
    s.say('n02', pause=0.5)
    s.dur = s.t                                                     # cut while he is still walking
    s.fade_out(0.35)



# ---------------------------------------------------------------- 2. the courtyard: side and back views, cloth, a whisper
@ep.shot('yard', set='courtyard', mood='night')
def yard(s):
    sc = s.scene
    s.fade_in(0.4)
    s.music('nostalgia', gain_db=-3, seed=4, fade=2.4, until=2.6)
    s.amb('night', gain_db=0)                                       # has its own light wind; more wind muddies a whisper
    tulsi, ledge = s.anchor('tulsi'), s.anchor('tulsi_lamp')
    steps, door = s.anchor('steps'), s.anchor('door')

    # -- Ma crosses the yard in profile with the evening lamp, turns her back to us and kneels at the tulsi
    ma = s.actor('ma', 800, 640, face=1)
    lamp = ma.hold('kupi', 'l', lit=0.9, height=0.55)             # `l` = her right hand, the near one while she walks right
    spot = (tulsi[0] - 66, 622)
    t_arr = ma.walk_to(*spot, at=0.2, carry='l', then_face=1.72)   # ... the last step turns her to the mancha
    s.sfx('steps', at=0.4, n=6, interval=0.36, gain_db=-5, pan=0.1)
    s.sfx('cloth_rustle', at=0.6, gain_db=-2)
    ma.look((ledge[0], ledge[1]), at=t_arr - 0.6, head=0.8)
    t_kneel = ma.pose('kneel', at=t_arr + 0.15, dur=0.9)
    s.sfx('cloth_rustle', at=t_arr + 0.3, gain_db=1, pan=0.4)
    t_put = t_kneel + 0.55
    ma.gesture('reach', at=t_put - 0.5, hold=0.3, fade_in=0.4, fade_out=0.5, target=(ledge[0] - 6, ledge[1] - 6), side='l', aim=150)
    lamp.release(t_put)
    pradip = s.prop('kupi', ledge[0], ledge[1] + 4, lit=0.0).hide(0)
    pradip.show(t_put).set('lit', 0.95, t_put)
    ma.set('nod', 0.35, at=t_put + 0.5, dur=0.6)                    # head bowed
    s.cam.cut(x=900, y=430, zoom=1.15)
    s.cam.move(x=1060, y=456, zoom=1.45, at=0.2, dur=t_put, ease_='ease')

    # -- the children cross behind her; something watches from the fence
    didi = s.actor('didi', 390, 664, face=1)
    tukai = s.actor('tukai', 290, 672, face=1)
    t_kids = 0.5
    stop_d, stop_t = (668, 664), (566, 670)
    t_stop = max(didi.walk_to(*stop_d, at=t_kids, speed=105, then_face=0.55), tukai.walk_to(*stop_t, at=t_kids + 0.15, speed=105, then_face=0.7))
    s.sfx('steps', at=t_kids + 0.3, n=7, interval=0.42, gain_db=-8, pan=-0.4)
    didi.emote('scared', at=t_kids, mouth_open=0.0)
    tukai.emote('scared', at=t_kids)
    tukai.look(didi, at=t_kids)
    eyes_at = (300, 428)                                            # between the fence pickets, left of the veranda
    watcher = s.actor('eyes', eyes_at[0], eyes_at[1] + 236, scale=0.9)   # an actor's y is its feet: the eyes are 236 higher
    watcher.set('glow', 0.0, 0)

    # -- CUT: three-quarter two-shot.  Didi whispers without turning her head (text-driven lip-sync)
    t_two = max(t_stop + 0.2, t_put + 0.8)
    s.cam.cut(x=588, y=516, zoom=2.0, at=t_two)
    s.cam.move(x=578, y=510, zoom=2.12, at=t_two, dur=4.5, ease_='linear')
    watcher.set('glow', 1.0, at=t_two + 0.9, dur=1.2)
    s.amb('drone', gain_db=-4, at=t_two + 0.3, until=t_two + 5.2, intensity=0.5, fade=1.2)
    didi.look((1500, 560), at=t_two - 0.2, head=0.2)                # eyes ahead ...
    didi.look((300, 560), at=t_two + 0.7, dur=0.2, head=0.0)        # ... a glance back out of the corner of her eye
    didi.look((1500, 560), at=t_two + 1.3, dur=0.2, head=0.2)
    tukai.look(didi, at=t_two - 0.2)
    tukai.gesture('cling', at=t_two + 0.3, hold=None, fade_in=0.35, target=didi, point='el_l')
    tukai.tremble(0.5, at=t_two + 0.4)
    s.at(t_two + 0.75)
    c = s.say('d02', who=didi, pause=0.3, fx='outdoor', gain_db=2)
    didi.tremble(0.3, at=c.t0)
    tukai.gesture('nod', at=c.t1 - 0.5, hold=0.6)

    # -- CUT wide: they hurry to the house, away from the camera; at the door Didi turns round
    t_go = s.t
    s.cam.cut(x=780, y=400, zoom=1.08, at=t_go)
    s.cam.move(x=800, y=372, zoom=1.5, at=t_go + 0.2, dur=3.2)
    tukai.stop('cling', at=t_go - 0.15, fade_out=0.2)
    tukai.tremble(0.0, at=t_go)
    didi.tremble(0.0, at=t_go)
    t_d = didi.walk_to(door[0] - 30, door[1] + 42, at=t_go + 0.1, via=[(steps[0] - 40, steps[1] + 40)], then_face=0.0, speed=190)
    t_t = tukai.walk_to(door[0] + 56, door[1] + 44, at=t_go + 0.3, via=[(steps[0] + 30, steps[1] + 50)], then_face=0.0, run=True)
    s.sfx('steps', at=t_go + 0.3, n=8, interval=0.26, gain_db=-5)
    didi.look('camera', at=t_d - 0.3)
    tukai.look(eyes_at, at=t_t - 0.1)
    didi.emote('suspicious', at=t_d - 0.2, mouth_open=0.0)
    s.at(max(t_d, t_t) + 0.1)
    c = s.say('d01', who=didi, pause=0.35, gesture='r', fx='outdoor')
    didi.gesture('point', at=c.at(0.62), hold=0.5, target=(tukai, 'head'), side='l', lean=False)
    tukai.look(didi, at=c.at(0.6))
    watcher.set('glow', 0.0, at=c.t0, dur=0.8)
    s.fade_out(0.35)

# ---------------------------------------------------------------- 3. the room: one staged shot with camera cuts
@ep.shot('room', set='tin_room', mood='night', door_open=True)
def room(s):
    sc = s.scene
    s.fade_in(0.35)
    s.amb('room_night', gain_db=0)
    mx, my = s.anchor('mat')
    door = s.anchor('door')
    spot = (668.0, 588.0)                                           # where the lantern will stand (clear of the subtitle zone)
    s.prop('mat', mx + 14, my - 44, layer='bg', w=700, depth=118)
    s.prop('calendar', *s.anchor('calendar'), layer='bg')
    s.prop('clock', *s.anchor('clock'), layer='bg', time=(9, 40))
    s.prop('photo', *s.anchor('photo'), layer='bg', people=4)
    s.prop('radio', s.anchor('shelf')[0], s.anchor('shelf')[1], layer='bg', s=0.8)
    # moonlight through the open door falls on the floor
    s.pool(lambda cv, t: cv.poly([(door[0] - 80, door[1]), (door[0] + 80, door[1]), (door[0] + 250, 700), (door[0] - 40, 700)], fill=(255, 255, 255)),
           color=COOL, blur=16, level=0.55)

    lamp = s.prop('lantern', *spot, lit=0.0, handle_up=False).hide(0)

    seats = {'thakuma': (548, 554), 'ma': (410, 540), 'tukai': (768, 562), 'didi': (900, 542)}
    P = {name: s.actor(name, door[0], door[1] + 6, scale=0.92) for name in ('thakuma', 'didi', 'ma', 'tukai')}
    th, ma, tukai, didi = P['thakuma'], P['ma'], P['tukai'], P['didi']

    # -- walk in: Thakuma leads with the lantern.  walk_together() spaces the departures so nobody bunches up
    #    in the doorway, slows whoever would catch up and bends paths round those already in place.
    carried = th.hold('lantern', 'r', at=0.0, lit=0.95, height=0.3)
    arr = walk_together([(th, seats['thakuma'], dict(carry='r')), (didi, seats['didi'], dict(speed=200)),
                         (ma, seats['ma']), (tukai, seats['tukai'], dict(run=True))],
                        at=0.3, order=[th, didi, tukai, ma], stagger=0.4, then_face=0, scale_to=1.0)
    enter = {name: arr.depart[a] for name, a in P.items()}
    arrive = {name: arr[a] for name, a in P.items()}
    for name, a in P.items():
        a.set('alpha', 0.0, 0).set('alpha', 1.0, enter[name], 0.3)   # steps out of the dark doorway
    for name, a in P.items():
        s.sfx('steps', at=enter[name] + 0.2, n=5 if name != 'tukai' else 6, interval=0.5 if name != 'tukai' else 0.26, gain_db=-5,
              pan=-0.25)
        a.look((mx + 200, 470), at=enter[name])
    didi.look(th, at=1.9)
    # -- sit down on the mat, one after another
    sit = {}
    for name, a in P.items():
        sit[name] = a.pose('sit_cross', at=arrive[name] + 0.1, dur=0.7, hands='lap' if name in ('ma',) else 'knees')
        s.sfx('cloth_rustle', at=arrive[name] + 0.2, gain_db=0)
        a.look(lamp, at=sit[name])
    # Thakuma sets the lantern down in the middle
    t_put = sit['thakuma'] + 0.75
    th.stop('hold', at=t_put - 0.55, fade_out=0.2)
    th.gesture('reach', at=t_put - 0.6, hold=0.35, fade_in=0.45, fade_out=0.5, target=(spot[0] - 8, spot[1] - 92), side='r', aim=10)
    carried.release(t_put)
    lamp.show(t_put).set('lit', 0.95, t_put)
    s.sfx('thump', at=t_put, gain_db=-10, hard=0.2)                       # the lantern set down on the mat
    ma.emote('happy', at=sit['ma'], smile=0.7)
    tukai.emote('happy', at=arrive['tukai'])
    tukai.look(didi, at=sit['tukai'] + 0.2)
    didi.look(tukai, at=sit['tukai'] + 0.3)
    didi.emote('happy', at=sit['tukai'] + 0.3)
    s.cam.cut(x=560, y=404, zoom=1.14)
    s.cam.move(x=655, y=420, zoom=1.20, at=1.2, dur=4.6)
    s.music('nostalgia', gain_db=-3, seed=4, until=7.4)

    s.at(max(sit.values()) - 0.9)
    c = s.say('n03', pause=0.5)
    for a in P.values():
        a.look(lamp, at=c.t0 + 0.8)

    # -- a cold draught kills the flame
    t_gust = s.t
    s.sfx('blow_out', at=t_gust - 0.1, gain_db=0)
    s.sfx('whoosh', at=t_gust - 0.25, gain_db=-8, dur=0.9)
    lamp.set('lit', 0.5, t_gust, 0.12).set('lit', 0.75, t_gust + 0.14, 0.06).set('lit', 0.0, t_gust + 0.24, 0.22)
    for i, a in enumerate(P.values()):
        a.emote('surprised', at=t_gust + 0.25 + 0.05 * i)
        a.gesture('flinch', at=t_gust + 0.2 + 0.05 * i, hold=0.5, strength=0.5, away=0, arms=False)
    s.cam.shake(3, at=t_gust, dur=0.5)

    # -- CUT: close on Tukai's hands.  He strikes a match and lights the lantern.
    t_cu = t_gust + 1.25
    s.cam.cut(x=712, y=486, zoom=2.2, at=t_cu)
    s.cam.move(x=704, y=494, zoom=2.4, at=t_cu, dur=4.0, ease_='linear')
    tukai.emote('neutral', at=t_cu - 0.3, brow_y=-0.2, smile=0.0)
    for a in (th, ma, didi):
        a.emote('neutral', at=t_cu)
        a.look(tukai, at=t_cu - 0.2)
    wick = lamp.point('light', 0)
    cue = tukai.strike_match(at=t_cu + 0.2, light_at=wick, box_side='r')
    tukai.look((tukai.position(t_cu)[0] - 20, 520), at=t_cu, head=0.9)
    tukai.look(lamp, at=cue['flare'] + 0.45, head=0.9)
    s.sfx('match_strike', at=cue['strike1'] - 0.02, gain_db=-9)                    # first stroke: no luck
    s.sfx('match_strike', at=cue['strike2'], gain_db=4)                            # second: it flares
    tukai.emote('happy', at=cue['flare'] + 0.1, smile=0.5, eye_open=1.1)
    lamp.set('lit', 0.35, cue['touch'], 0.15).set('lit', 1.0, cue['touch'] + 0.2, 0.7)
    s.sfx('flame_puff', at=cue['touch'], gain_db=2)
    s.amb('lantern_hiss', gain_db=0, at=cue['touch'])

    # -- CUT wide: big shadows on the tin wall (plus one too many)
    t_wide = cue['done'] - 0.15
    s.at(t_wide + 0.2)
    c = s.say('n04', sub='top', pause=0.35)                 # the family and the lantern sit low in frame: subtitles go to the top
    s.cam.cut(x=640, y=372, zoom=1.0, at=t_wide)
    s.cam.move(x=660, y=356, zoom=1.10, at=t_wide, dur=7.5)
    sh = {n: s.shadow(a, lamp, k=1.42, spread=1.5) for n, a in P.items()}
    fifth = Actor(CAST['ghost_bride'].but(ghomta=0.0, hair='long'), 985, 560, pose='sit_cross', name='fifth')   # only ever seen as a shadow
    sh5 = s.shadow(fifth, lamp, k=1.42, spread=1.5, strength=0.0)
    sh5.fade(1.0, at=cue['touch'] + 0.2, dur=0.5)
    sc.shadow_falloff = 0.25                                        # it sits far from the lamp: keep it readable
    for a in P.values():
        a.look(lamp, at=t_wide - 0.5)
        a.emote('neutral', at=t_wide - 0.5)
    tukai.look((880, 250), at=c.t0 + 1.4)
    tukai.emote('happy', at=c.t0 + 1.4, smile=0.6)
    c = s.say('n05', sub='top', pause=0.3)
    s.music('tension_pulse', gain_db=-13, at=c.t0)

    # -- Tukai counts the shadows: pointing, numerals, lip-sync; the camera racks from shadow to shadow
    order = ['ma', 'thakuma', 'tukai', 'didi']
    heads = [lambda t, n=n: sc.shadow_point(sh[n], 'head', t) for n in order] + [lambda t: sc.shadow_point(sh5, 'head', t)]
    cam_x = lambda i, t: min(max(heads[i](t)[0] + (150 if i < 2 else -90), 492), 800)
    t_count = s.t
    s.cam.move(x=cam_x(0, t_count), y=372, zoom=1.3, at=t_count - 0.5, dur=0.6)
    last, nums = None, []
    for i in range(5):
        c = s.say(f't0{i + 1}', who=tukai, sub='top', pause=0.22 if i < 4 else 0.9, gain_db=4)
        tgt = heads[i](c.t0)
        nums.append(s.count(i + 1, heads[i], at=c.t0 + 0.05, wrong=(i == 4)))      # the numeral lands on the shadow's head
        tukai.gesture('point', at=c.t0 - 0.15, hold=c.dur + (0.1 if i < 4 else 0.5), fade_in=0.16, fade_out=0.22, target=tgt,
                      side='l' if i < 2 else 'r')
        tukai.look(tgt, at=c.t0 - 0.15, dur=0.2)
        if i:
            s.cam.rack((cam_x(i - 1, c.t0), 372), (cam_x(i, c.t0), 372 if i < 4 else 366), at=c.t0 - 0.12, dur=0.5,
                       zoom=1.3 if i < 4 else 1.38)
        last = c
    tukai.emote('scared', at=last.t0 + 0.25)
    s.sfx('heartbeat', at=last.t1, n=5, bpm=92, gain_db=-4)
    s.amb('drone', gain_db=-3, at=last.t0, intensity=0.7, fade=1.5)
    for i, a in enumerate((didi, ma, th)):
        a.look(tukai, at=t_count + 0.4 + 0.2 * i)
        a.look(heads[4](last.t1), at=last.t1 + 0.1 + 0.12 * i)
        a.emote('suspicious' if a is ma else 'scared', at=last.t1 + 0.2 + 0.12 * i)

    # -- CUT: two-shot.  Thakuma warns him (lip-sync + hand beat), Tukai listens.
    t_two = s.t
    for n in nums:
        n.t1 = t_two                                                               # numerals stay up until the cut
    s.cam.cut(x=655, y=500, zoom=2.0, at=t_two)
    s.cam.move(x=648, y=496, zoom=2.14, at=t_two, dur=6.0, ease_='linear')
    th.look(tukai, at=t_two - 0.3)
    th.emote('scared', at=t_two - 0.2, eye_open=1.05, brow_tilt=0.75)
    tukai.look(th, at=t_two + 0.5, dur=0.25)
    c = s.say('th01', who=th, pause=0.25, gesture='r', gain_db=2)
    th.gesture('shake_head', at=c.t0 + 0.1, hold=0.9, amount=0.35)
    tukai.emote('scared', at=c.at(0.5), mouth_open=0.0)
    tukai.tremble(0.5, at=c.at(0.5))

    # -- CUT wide: behind their backs the fifth shadow turns its head, all by itself
    t_move = s.t
    eyes_at = lambda t: sc.shadow_point(sh5, 'eyes', t)
    s.cam.cut(x=700, y=360, zoom=1.0, at=t_move)
    s.cam.move(x=760, y=350, zoom=1.12, at=t_move, dur=1.6, ease_='linear')
    fifth.gesture('head_turn', at=t_move + 0.25, hold=None, fade_in=0.8, yaw=-0.9, tilt=-8)
    for a in P.values():
        a.look(lamp, at=t_move - 0.05, dur=0.2)
        a.emote('scared' if a in (tukai, th) else 'neutral', at=t_move - 0.05)
    didi.look(eyes_at(t_move), at=t_move + 0.9, dur=0.15)
    didi.emote('terrified', at=t_move + 1.0)

    # -- CUT medium on the family: Didi points, everyone turns and reacts
    t_med = t_move + 1.35
    source = (1230, 300)
    s.cam.cut(x=690, y=476, zoom=1.62, at=t_med)
    s.cam.move(x=700, y=470, zoom=1.7, at=t_med, dur=3.0, ease_='linear')
    didi.gesture('point', at=t_med + 0.05, hold=None, fade_in=0.14, target=(1200, 250), side='r')
    s.sfx('gasp_breath', at=t_med, gain_db=0, pan=0.3)
    didi.viseme('O', at=t_med + 0.05, dur=0.1)                                     # a gasp, no words
    didi.viseme('closed', at=t_med + 0.6, dur=0.2)
    t_react = t_med + 0.75
    for i, a in enumerate((tukai, ma, th)):
        a.react(t_react + 0.08 * i, source=source, strength=1.0 if a is tukai else 0.8)
    didi.gesture('flinch', at=t_react, hold=None, fade_in=0.04, source=source, strength=0.7, arms=False)
    didi.tremble(0.8, at=t_react + 0.2)
    ma.gesture('cover_mouth', at=t_react + 0.3, hold=None, fade_in=0.18, both=True)
    tukai.move_to(seats['tukai'][0] + 58, seats['tukai'][1] - 6, at=t_react + 0.3, dur=0.45)      # scoots over and clings to Didi
    tukai.gesture('cling', at=t_react + 0.45, hold=None, fade_in=0.3, target=didi, point='sh_l')
    s.sfx('gasp_breath', at=t_react, gain_db=2, pan=-0.2)
    lamp.set('lit', 0.8, t_react + 0.3, 0.1).set('lit', 1.05, t_react + 0.5, 0.1).set('lit', 0.7, t_react + 1.2, 0.3)
    # the shadow disobeys: it rises on its knees and reaches for Didi's shadow
    fifth.pose('kneel', at=t_react + 0.2, dur=1.6)
    fifth.gesture('reach', at=t_react + 0.5, hold=None, fade_in=1.4, target=(fifth.position(0)[0] - 150, fifth.position(0)[1] - 215),
                  side='l', hand='open', lean=False)

    # -- CUT to the wall and push in on the shadow; two eyes open in the dark shape
    t_push = t_react + 1.75
    t_sting = t_push + 1.5
    ex, ey = eyes_at(t_sting)
    s.cam.cut(x=ex - 170, y=ey + 150, zoom=1.15, at=t_push)
    s.cam.push_in((ex - 20, ey + 40), zoom=2.0, at=t_push, dur=1.9)
    s.sfx('riser', at=t_push - 1.2, dur=2.7, gain_db=2)

    def shadow_eyes(cv, t):                                                        # emissive: drawn after the lighting pass
        k = min(1.0, (t - t_sting) / 0.12)
        if k <= 0:
            return
        x, y = eyes_at(t)
        for sg in (-1, 1):
            cv.glow(x + sg * 15, y, 22, (255, 236, 190), k)
            cv.ellipse(x + sg * 15, y, 5.5, 7.5, fill=(255, 244, 214, k))
    sc.glows.append(shadow_eyes)
    s.sfx('sting', at=t_sting, gain_db=2)
    s.cam.shake(9, at=t_sting, dur=0.7)
    s.flash(t_sting, 0.22, 0.3)
    # -- dip to black; the narrator's last word over black
    s.at(t_sting + 1.15)
    s.fade_to_black(dur=0.45)
    s.amb('sub', gain_db=-8, at=s.t)
    s.wait(0.9)
    s.say('n06', pause=0.7)
    s.tail = 0.0


# ---------------------------------------------------------------- 4. end card
end = ep.end_card(dur=6.0, sub='হাউস টুলকিট · ডেমো', next_title='তালা-দেওয়া ঘর', line='আজ রাতে ছায়া গুনো না।',
                  en="Don't count the shadows tonight.")
end.music('end_card', gain_db=0)


def _figure(cv, t):
    a = _figure.actor
    a.draw(cv, t)
    a.draw_glow(cv, t)


_figure.actor = Actor(CAST['thakuma'], 250, 640, scale=1.25)
_figure.actor.hold('lantern', 'r', lit=1.0, height=0.5)
_figure.actor.gesture('wave', at=1.2, hold=2.2, side='l')
_figure.actor.emote('happy', 1.0)
_figure.actor.look('camera', 0)
end.params['figure'] = _figure

if __name__ == '__main__':
    if len(sys.argv) == 1 or sys.argv[1:] == ['--preview']:
        pv = '--preview' in sys.argv
        print(ep.render(os.path.join(HERE, 'demo_preview.mp4' if pv else 'demo.mp4'), preview=pv))
    else:
        ep.main()
