# house — the animation toolkit of the ভূতের গল্প channel

Flat 2-D vector cartoons of 1990s rural West Bengal winter nights: full-body characters drawn from every side
(front, three-quarter, profile, back) that walk on planted feet, turn, sit, point, strike matches and talk with
text-driven lip-sync; cloth that sways and trails; lantern light with wall and ground shadows that can disobey;
fog, grain, Bengali subtitles; a synthesised sound bed; and a shot-list pipeline that renders an episode to
1280x720 H.264.

Everything is plain Python (pycairo + numpy + Pillow + scipy, ffmpeg for encoding). CPU only.

```
house/                 this folder IS the package
  gfx.py      Canvas (cairo wrapper), colours, easing, noise           stage.py   moods, Layer, SetBase, prop registry
  rig.py      CharacterSpec, turntable skeleton solver, hands, face    sets.py    9 parametric sets   (trees.py: flora)
  head.py     head drawing in any view (face, hair, veil, mouth)       props.py   30 props
  body.py     torso, limbs, cloth (sari, lungi, dhuti, shawl, frock)   stage.py   moods, Layer, SetBase, Wall, prop registry
  poses.py    pose library, gesture clips, footfall walk planner       scene.py   Scene, lights, shadows, Renderer
  actor.py    Actor: timeline of poses, walks, gestures, face, props   camera.py  2-D camera
  staging.py  walk_together / walk_behind (groups that do not bunch)   cards.py   title / chapter / end cards
  cast.py     default cast + villager()                                sound.py   ambience, SFX, music, mixer, mastering
  text.py     Bengali text, subtitles, count numerals, captions        render.py  parallel chunk renderer
  voice.py    lines.json, WAV loading, text-driven lip-sync, REQUESTS.md
  episode.py  Episode / Shot pipeline + CLI
  demo/       make_demo.py (demo.mp4), make_lineup.py (cast_lineup.png), make_gallery.py (gallery.png),
              sheets of every set and prop, a shadow test, a sound test
```

## Setup

```
cd house && uv venv .venv --python 3.12 && uv pip install -p .venv numpy pillow pycairo scipy pyyaml
```

Pillow must have raqm (Bengali conjuncts): `python -c "from PIL import features; print(features.check('raqm'))"`.
Fonts: Noto Sans/Serif Bengali + Noto Sans (system fonts, looked up in `text.py`). ffmpeg must be on PATH.

An episode lives in a folder next to `house/`:

```
bhuter-golpo/
  house/
  ep01-panch-nombor-chhaya/
    episode.py            the shot list (below)
    voice/lines.json      the script
    voice/<id>.wav        voices, dropped in as they are generated
```

## An episode in 30 lines

```python
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                    # the channel folder that contains house/
from house import *

ep = Episode(HERE, title_bn='পাঁচ নম্বর ছায়া', title_en='The Fifth Shadow')     # reads voice/lines.json
ep.title_card(dur=4)

@ep.shot('room', set='tin_room', mood='night')
def room(s):                                      # s is a Shot: a Scene + a time cursor (s.t)
    s.fade_in(0.5)
    s.amb('room_night'); s.music('nostalgia', gain_db=-4)
    lamp = s.prop('lantern', 660, 590, lit=1.0, handle_up=False)
    tukai = s.actor('tukai', 770, 560, pose='sit_cross')         # names come from CAST
    thakuma = s.actor('thakuma', 550, 555, pose='sit_cross')
    s.shadow(tukai, lamp); s.shadow(thakuma, lamp)               # shadows on the tin wall
    s.cam.cut(x=640, y=380, zoom=1.0); s.cam.push_in((660, 480), zoom=1.5, at=0, dur=8)
    s.wait(0.8)
    c = s.say('t01', gesture=True)                # voice + subtitles + lip-sync; the cursor moves past the line
    thakuma.look(tukai, at=c.t0)
    c = s.say('th01', pause=0.6)
    tukai.react(c.t1, source=(1150, 260))         # flinch + terrified face + look + tremble
    s.sfx('sting', at=c.t1)
    s.fade_out(0.5)

ep.chapter('সেই রাতে', en='That night')
ep.end_card(next_title='তালা-দেওয়া ঘর')

if __name__ == '__main__':
    ep.main()
```

```
python episode.py                 # -> out/<name>.mp4   1280x720, 24 fps, H.264 CRF 20 + AAC 192k
python episode.py --preview       # 640x360, ~3x faster
python episode.py --timeline      # cut list with times, which voice lines are still missing
python episode.py --sheet 32      # contact sheet out/sheet.png      --still room:9.2  one frame out/still.png
python episode.py --shots room    # render only some shots           --jobs 2 | --no-audio | --out x.mp4
python episode.py --requests      # write voice/REQUESTS.md
```

`demo/make_demo.py` is the complete worked example (exterior walk; a courtyard scene with a profile walk, a
turn to the back, a kneel in a sari, a whispered two-shot and a walk away from the camera; the family walking in
together and sitting, match and lantern, counting with numerals and camera racks, two-shot dialogue, the shadow
that moves, push-in, sting, dip to black, end card). `demo/make_gallery.py` stages single stills with the bare `Scene` API (bed and quilt,
ghosts, every kind of set, a Puppet shadow, title cards).

## Coordinates and time

* World units: the frame is 1280x720 at camera zoom 1, y grows downward. Sets are 1280–2560 wide and 720 high.
  An actor's (x, y) is the point on the ground under the pelvis; a prop's is the middle of its base.
  Put feet inside the set's `walk` band (`set.walk`, e.g. 520..700); larger y = nearer to the camera = drawn in front.
* Every animation call takes `at=` (seconds from the start of the shot) and usually `dur=`. Nothing is simulated:
  a frame is a pure function of t, which is what lets chunks render in parallel.
* Colours are (r, g, b) 0–255 **daylight albedo**. The renderer multiplies by the mood's ambient light and adds the
  lamp pools, so the same cast works by day, at dusk, at night and in fog.
* **Views.** Body `face` is a turntable angle in quarter turns: 0 front, ±0.5 three-quarter, ±1 profile (looking
  screen right / left), ±1.5 three-quarter back, ±2 back to the camera. Any value in between is drawn, so a turn
  passes through every view. Head yaw (`head_turn`, `look`) uses the same unit relative to the body (1 = 90°).
* **Poses are authored in body space**, as the character seen from the front: angle 0 = pointing down, +90 = toward
  the `_r` side, 180 = up; `_l`/`_r` = the limb on screen left/right *of the front view* (`_l` is the character's own
  right). The solver turns the whole body, so a pose or gesture written once works in every view.

## Characters

### Defining a cast

```python
from house import CAST, CharacterSpec, villager

tukai = CAST['tukai']                                  # tukai didi bhai ma baba thakuma dadu
mashi = CAST['ma'].but(name='mashi', bottom_col=(150, 90, 130), border_col=(230, 200, 120), ghomta=0.5)
postman = CharacterSpec('postman', age='adult', build=0.9, skin='brown', hair='side_part',
                        top='shirt', top_col=(186, 170, 120), bottom='pajama', bottom_col=(110, 100, 80),
                        shawl=(120, 60, 50), extras=('moustache', 'glasses'), feet='sandal')
crowd = [villager(i) for i in range(6)]                # or villager(i, 'man'|'woman'|'boy'|'girl'|'oldman'|'oldwoman')
ep = Episode(HERE, cast={'mashi': mashi, 'postman': postman})   # merged over CAST; s.actor('mashi', ...) then works
```

`CharacterSpec` fields: `age` tot|child|teen|adult|elder (height and head/body proportion), `height`, `build`
(width), `limb`, `head`, `skin` fair|wheat|brown|dark|ghost|pale or rgb, `hair` short|side_part|bun|braid|long|
pigtails|bald|wet + `hair_col`, `top` sweater|shirt|vest|kurta|blouse|frock|kameez|bare + `top_col`/`trim_col`/
`sleeves`, `bottom` halfpant|pajama|salwar|lungi|dhuti|sari|skirt + `bottom_col`/`border_col`, `pallu`, `ghomta`
0..1 (veil over the head; 1 hides the face), `shawl` colour or None, `orna`, `feet` bare|sandal|shoe,
`extras` (glasses, monkey_cap, moustache, beard, bindi, sindoor, muffler, ribbons, bangles, alta, weed, drip,
blush), `cap_col`, ghost options `eyes` normal|hollow|none, `eye_glow`, `glow` (how lit the eyes are at the start,
0..1), `flat` (single-colour silhouette), `outline`, `self_light` (stays visible in the dark), `alpha`.

Ghosts in `CAST`: `ghost_child` (wet, pond weed, hollow glowing eyes), `ghost_bride` (blood-red blouse, white sari
with a red border, the veil pulled down to the nose with its own red border, the lower face in shadow with dark
lips, loose hair locks, red alta fingertips; her eyes are dark until you reveal them:
`bride.set('glow', 1.0, at=t, dur=0.4)`), `shadow_man` (tall thin silhouette, glowing eyes), `eyes` (only the
eyes). See `demo/cast_lineup.png`: the cast, turnarounds, poses in several views, hands, emotions, mouth shapes.

### Acting (`Actor`)

```python
a = s.actor('didi', 400, 620)                          # or s.actor(spec, x, y, face=0, pose='stand', scale=1.0)
a.walk_to(820, 600, at=0.5)                            # feet are planted; returns the arrival time
a.walk_to(300, at=6, run=True)   # also sneak=True, speed=px/s, dur=, then_face=0, carry='r' (arm stays on its prop)
a.walk_to(800, 470, at=9, via=[(700, 560)])            # through waypoints; up the screen = away: back view, shrinking
a.face_to(2, at=12, dur=0.7)                           # turn on the spot through 3/4 and profile to the back
t = a.pose('sit_cross', at=3.2, dur=0.7)               # eased, with overlapping action; returns the end time
a.gesture('point', at=4, hold=1.5, target=(1100, 260)) # layered on the pose; hold=None = until a.stop('point', at)
a.look(tukai, at=4.2)                                  # eyes + head; target: Actor | Prop | (x, y) | 'camera' | None
a.emote('scared', at=4.3)                              # + tweaks: emote('happy', at, smile=0.5, brow_y=-0.2)
a.react(5.0, source=(1150, 260))                       # jump-scare in one call
a.tremble(0.8, at=5.2); a.move_to(430, at=7, dur=0.4)  # glide without a walk cycle
lantern = a.hold('lantern', 'r', lit=0.9, height=0.3)  # hanging props swing with the walk and light the scene
lantern.set('lit', 0.0, at=8, dur=0.2); lantern.release(9)
cup = a.hold('cup', 'l', height=0.6)                   # also notebook, kupi, match, glass, umbrella(open=1.0) ...
cue = a.strike_match(at=10, light_at=lamp.point('light', 0))   # -> {'strike1','strike2','flare','touch','done'} times
```

* Poses (`POSES`): stand, stand_shy, hands_behind, hands_hips, arms_crossed, hug_self, arms_up, squat, kneel,
  sit_cross (`hands='knees'|'lap'`), sit_chair (`seat=`; `sit_side` is the same pose - set `face=±1` for a bed
  edge seen from the side), hug_knees, lie_quilt (with `Scene.tuck_in`), lie_flat (with `a.set('rot', 90)`).
  Sitting down and standing up (`a.pose('sit_cross', at, dur=0.8)`) blend joint positions, feet stay where they
  are, and long cloth settles into a pool on the floor.
* Gesture clips (`CLIPS`): point, wave, hold, reach (`target`, `hand`), cover_mouth (`both=True`), flinch
  (`source`, `strength`), cling (`target=other_actor, point='sh_l'`), look_back, head_turn (`yaw` 0.5 = 3/4, 1 =
  over the shoulder; `tilt`), nod, shake_head, rub_hands, talk (follows the voice), strike_match. Gestures with a
  target (point, reach, cling, hold, strike_match) solve the arm in screen space, so they hit the target from any
  body view.
* Emotions (`EMOTIONS`): neutral, happy, scared, terrified, sad, suspicious, sleepy, angry, surprised, asleep,
  blank. Blinks are automatic.
* Channels for `a.set(name, value, at, dur)`: scale, alpha, rot, light, tremble, glow, visible, breath.
* New poses/clips: `@pose('name')` returns a dict of joint values (see `rig.POSE_DEFAULTS`); `@clip('name')` is
  `fn(actor, u, P, ctx) -> dict` evaluated every frame (u = seconds since it started). `poses.py` has ~25 examples.
  Besides the angles (`sh_l`, `el_l`, `th_l`, `kn_l` ...) a limb has `fs_*` (length factor in the frontal plane:
  < 1 = pointing out of it, toward the camera in the front view), `ph_*` (swing forward/backward, what a walk
  does) and `arm_*_z` ('auto' | 'front' | 'back' of the body). Check a new pose with
  `Actor(spec, x, y, face=f, pose='mine')` for f in 0, 0.5, 1, 2 before using it.

### Views, turns and walking

* `face=` on the actor, `a.face_to(f, at, dur)` to turn (short way round, about 0.35 s per quarter turn looks
  natural; the feet shuffle round, hair and cloth trail), `then_face=` on a walk. The head is drawn as a ball with
  a face plane: in 3/4 the far cheek narrows, in profile there is a nose, one eye, jaw and ear, from behind the
  hair, bun, braid, cap or veil. `a.look(target)` turns head and eyes relative to the body and gives up gracefully
  when the target is behind it.
* **Walking** is planned footfall by footfall (`poses.WalkPlan`): a half step out of the stance, full steps, a
  closing step into the stance at the target. A foot on the ground keeps its world point - also during the first
  and last step (measured slide 0.00 px; the ankle of the 2-bone leg lands within 2 px of the plan). The body
  faces along the path: ±1 across the screen, 0 toward the camera, 2 away from it, 3/4 views on diagonals.
  Moving down the screen makes the character grow (`a.depth_scale`, 0.0016 per world unit; `scale_to=` forces
  the arrival scale, `depth=False` keeps it); actors are depth-sorted by ground y, so overlap changes by itself.
* **Groups** (`house.staging`):

  ```python
  arr = walk_together([(ma, (470, 590)), (didi, (800, 600)), (tukai, (640, 610))], at=0.3,
                      stagger=0.4, then_face=0)       # single file, nobody closer than a gap; lane=60 for side by side
  s.at(arr.last)                                      # arr[actor] = arrival time, arr.depart[actor] = departure
  walk_behind(bhai, ma, at=0.3)                       # follow along the leader's path, one gap behind
  ```

  Whoever has furthest to go leaves first (or give `order=[...]`), paths bend round people in `avoid=[...]` and
  round the goals of those already seated, a faster walker is slowed behind a slower one.

### Cloth

Skirts (sari, lungi, dhuti, frock, skirt, kameez) are rebuilt every frame from the hips, knees and ankles: the hem
follows the legs in a stride, sways with the step, lags behind a walk or a turn and overshoots when the body stops
(`Actor` measures the recent motion; nothing to key). The sari border, pleats, lungi checks and dhuti folds ride
on the same hem points; the pallu wraps round the torso and reads from the side and the back; shawls, braids and
long hair trail too. Sitting poses spread long cloth on the floor around the knees.

### Hands and things in them

`HAND_POSES`: open, flat, wave, fist (tight ball: knuckle bumps, thumb locked across), grip (hollow hand: a gap for
the handle, fingers curled over it, thumb opposing), point, pinch. Each has a palm side and a back.

`a.hold(prop, 'l'|'r', at, until, height=0..1, style=, carry=, rot=, **state)` pins the prop's **grip point**
(`PropDef.grip`) to the hand's attach point (`Skel.grip(k, pose)`, also `a.point('grip_r', t)`) and draws the prop
between palm and fingers, so the fingers close over the handle. How it follows the hand: `carry='hang'` (lantern,
bucket, ras_pot, radio: a pendulum that swings with the walk), `'rigid'` (match, matchbox: turns with the wrist),
`'upright'` (cup, glass, kupi, plate, notebook, umbrella: stays vertical). Arm styles: 'hang' (down by the thigh),
'side' (held out to light the way), 'up' (fist by the shoulder), 'chest' (in front of the chest; `height=1` = at the
mouth). `pose=False` leaves the arm to your own gestures. A new carryable prop:
`@prop('tiffin', w=40, h=50, grip=(0, -50), carry='hang', arm='hang', hand='grip')`.

### Lip-sync

`s.say()` calls `voice.lip_track(wav, text_bn)`: the Bengali text of the line decides **which** shapes the mouth
makes, the WAV decides **when**.

* `bn_visemes(text)` walks the Bengali script (conjuncts, vowel signs, inherent vowels, hasanta, numerals) into
  sounds with a mouth shape each: আ wide-open jaw, ই spread with teeth, উ small and pursed, এ half-open spread,
  ও round, অ open-mid; lips pressed together for প ফ ব ভ ম; teeth together for চ ছ জ ঝ স শ ষ; other consonants
  take their shape from the neighbouring vowels.
* `speech_segments(wav)` finds the voiced stretches; words are dealt out over them (long pauses land on
  punctuation), sounds are spread inside each stretch and nudged onto loud / quiet / hissy parts, the jaw opening
  is scaled by loudness (silence = closed), lip closures always get at least a frame, the mouth leads the sound by
  40 ms, and the track is smoothed.
* The mouth is drawn from four numbers per frame - jaw `open`, `wide` (-1 pursed .. +1 spread), `teeth`, `press` -
  in every head view. `a.viseme('aa'|'i'|'u'|'e'|'o'|'mbp'|'teeth'|'closed'|'O'..., at)` forces a shape.
* Lines without a WAV get the same shapes timed from the text alone; a line without text falls back to the
  amplitude envelope (`mouth_track`). Debug a line: `python -m house.voice lips voice/n01.wav "বাংলা লাইন"`.

## Sets, props, moods

```python
s = make_set('tin_room', 'night', door_open=True)       # or @ep.shot('name', set='tin_room', mood='night', door_open=True)
s.anchors['mat'], s.walk, s.wall, s.width
```

| set | width | anchors | options |
|---|---|---|---|
| tin_room (indoor, has a wall for shadows) | 1280 | mat bed trunk door door_out hasp window niche shelf clock calendar photo hook_l hook_r bulb | door='left'/'right'/None, door_open, window, niche, shelf, width |
| mud_house | 1600 | door step window yard haystack path | house_scale, house_x, lit_window, roof, door_open, haystack, foreground |
| courtyard (উঠোন; wall for shadows) | 1600 | tulsi tulsi_lamp oven door veranda steps window centre line_l line_r | lit_window, tulsi_lamp, oven, clothesline, alpona |
| pond_ghat | 1920 | ghat_top step water_near water_mid far_bank tree bank_left bank_right | reeds, far_hut |
| bamboo_grove | 1920 | gap1 gap2 gap3 path_left path_right centre banana | banana, foreground |
| village_lane | 2560 | pole pole_lamp shiuli khejur ras_pot lane_left lane_right centre hut1_door hut2_door hut3_door | lit_windows, pole_lamp, foreground |
| paddy_field | 2560 | aal_left aal_right centre scarecrow haystack far_lamp cross_aal | haystacks, scarecrow, far_lamp, foreground |
| railway_platform | 2560 | board bench bench_floor lamp lamp_base signal door ticket edge track platform_left platform_right | lamps, signal='red'/'green' |
| school_veranda (wall) | 1920 | door1-3 window1-2 bell steps veranda flagpole yard board | tree, flag, lit_window |

Outdoor sets also take `moon=(dx, y)` or `None` and `clouds`. Moods (`MOODS`): `day`, `dusk`, `night`,
`fog_night`. Pictures of all of them: `demo/sets_sheet_*.png`.

Props (`PROPS`, pictures in `demo/props_sheet.png`): lantern, kupi, match, matchbox, oven, tulsi, mat, quilt,
pillow, bed, chair, mora, radio, tv, clock, calendar, photo, door, trunk, bicycle, pitha_plate, ras_pot, glass,
cup (`steam`, `kind`, `saucer`, `tea`), notebook (`open`, `col`, `lines`, `label`), bucket, slippers, haystack,
umbrella, school_bell. A pink ring on the sheet marks each carryable prop's grip point.

```python
lamp = s.prop('lantern', 660, 590, lit=1.0, handle_up=False)   # layer='fg' (sorted with actors) | 'bg' (flat, behind)
lamp.set('lit', 0.0, at=5.0, dur=0.25)                         # every state key is animatable
tv = s.prop('tv', 300, 560, shutter=0.0, on=0.0); tv.set('shutter', 1.0, at=2, dur=1.2); tv.set('on', 1.0, at=3.4)
door = s.prop('door', *s.anchor('door'), layer='bg', padlock=True); door.set('open', 0.6, at=7, dur=1.5)
lamp.hide(3); lamp.show(4); lamp.move_to(700, 600, at=4, dur=0.5); lamp.point('light', t)
```

State keys are the keyword arguments of each prop function in `props.py` (e.g. clock `time=(9, 40)`, calendar,
photo `people=4`, quilt `w, h, bumps`, trunk/door/umbrella `open`, `padlock`). Props that give light (lantern,
kupi, match, oven, tulsi, tv) light the scene by their `lit` / `on` state, held in a hand or standing.
New prop: `@prop('name', w=, h=, light={...}, grip=(x, y), carry=, arm=, hand=)` on a function
`fn(cv, t=0, **state)` drawing around (0, 0) = base centre, y up negative.

Bed scene: `quilt = s.prop('quilt', ...)`, actors with `pose='lie_quilt'`, then `s.tuck_in(quilt, [a, b])` — bodies
go under the quilt, heads and fists stay above its edge.

## Light, shadow, weather

```python
s.light(900, 300, color=WARM, radius=280)              # a free light (bulb, fire); .set(level, at, dur)
s.pool(lambda cv, t: cv.poly([...], fill=(255, 255, 255)), color=COOL, blur=16, level=0.55)   # moonlight patch
sh = s.shadow(tukai, lamp)                             # tukai's shadow on the wall behind him, thrown by the lamp
sh.fade(0.0, at=9, dur=0.4)                            # a shadow that vanishes ...
pup = s.puppet(didi); pup.release(4.0)                 # ... or disobeys: a double that stops following its owner
pup.pose('stand', at=4.2, dur=0.8); pup.gesture('wave', at=5, hold=None)
s.shadow(pup, lamp)
extra = Actor(CAST['ghost_bride'], 985, 560, pose='sit_cross'); s.shadow(extra, lamp)   # a shadow nobody casts
ex, ey = s.scene.shadow_point(sh, 'eyes', t)           # where a caster's point lands on the wall (numerals, eyes, camera)
s.fog(0.8, at=3, dur=4); s.ambient(0.3, at=6, dur=0.1) # fog rolls in; power cut
s.flash(12.0, 0.25, 0.3); s.fade_in(0.5); s.fade_to_black(dur=0.5); s.dip_to_black(at=8)
s.scene.glows.append(lambda cv, t: cv.glow(x, y, 22, (255, 236, 190), 1.0))   # custom emissive painting
```

Lamps flicker by themselves; a lamp at `lit=0` throws no light and no shadows. Characters are lit by the same
pools as the set (unlit = dark blue silhouettes with readable faces). Grain and vignette come from the mood.

**Wall shadows** are projected per wall plane. A set lists its planes as `Wall(x0, x1, y_base, y_top, ground_y,
pad, openings)` (`set.wall_planes()`; tin_room, courtyard, school_veranda, mud_house, railway_platform have them).

* Size and slide come from the geometry: the shadow grows as the caster nears the lamp (`k=None`; about 1.05
  against the wall, up to 2.2 beside the lamp) and leans away from the lamp; `k=`, `spread=`, `dx` (keyable),
  `drop=`, `wall=index` override. `physical=False` lets a caster on the camera side of its lamp throw one anyway.
* A shadow is the absence of its lamp's light: darkest and crispest inside the bright pool, fainter and softer
  toward the dark end of the wall. `scene.shadow_falloff` (0.45; 0 = equally dark everywhere) sets how fast.
  For a shadow that must read across the whole wall (a scare), lower the falloff or raise `strength`.
* Nothing is painted inside a wall's `openings` (window openings, open doorways): the night outside stays the
  night. Sets fill them in; add your own with `s.set.openings += ((x, y, w, h),)`.

**Ground shadows** are automatic for every actor (`scene.ground_shadows = True`; `actor.casts_shadow = False` or
`prop.casts_shadow = True` per object): each lamp throws a sheared silhouette along the ground away from itself,
longer and fainter with distance; outdoors the moon (or the sun by day) throws directional shadows from the mood
and the set's moon position (`scene.sky_shadow = 'auto' | None | (dx, dz, length, strength)`).
`scene.ground_shadow_strength` (0..1.3) scales them all. `demo/shadow_test.png` shows each rule.

## Camera and editing

```python
s.cam.cut(x=640, y=372, zoom=1.0, at=0)                 # hard cut inside a shot
s.cam.move(x=700, y=360, zoom=1.2, at=0, dur=6)         # eased move; pan(x, y, at, dur) too
s.cam.push_in((1150, 260), zoom=1.9, at=10, dur=2)
s.cam.rack(a_xy, b_xy, at=4, dur=0.5, zoom=1.4)         # quick re-frame between two subjects
s.cam.shake(9, at=12, dur=0.7); s.cam.drift(3)          # impact shake; slow handheld float
x, y, z = s.framing([tukai, thakuma], t=3, pad=80)      # camera that frames these actors / points
```

The camera is clamped to the set. Cards: `ep.title_card()`, `ep.chapter(text, sub, en)`, `ep.black(0.5)`,
`ep.end_card(next_title=..., line=..., en=..., sub=...)` (subscribe button with a bell, "পরের গল্প" panel; give
`figure=fn(cv, t)` / `thumb=fn(cv, t, x, y, w, h)` to paint a character or a preview). Cards take `.music()`, `.sfx()`.
Overlays inside shots: `s.count(3, pos)` (৩ pops at a world position or `t -> (x, y)`; `wrong=True` for the one
too many; returns the object, set `.t1` to keep it up), `s.caption('মাঘ মাস, ১৯৯৬', 'A winter night, 1996')`.

## Subtitles

`s.say()` adds a Bengali line with a smaller English line under it, inside the title-safe zone, wrapped to two
lines at most. Narrator lines are white, dialogue is warm yellow in quotes, ghosts pale blue (`ep.colors[speaker]`
overrides). **When something important sits low in the frame, move them up**: `s.say('n04', sub='top')` for one
line, `s.sub_pos = 'top'` for the whole shot, `sub=False` for none. Conjuncts (ক্ষ, ন্দ্র, স্ত, স্ক্র ...) are
shaped by raqm; mixed Bengali/Latin text falls back to Noto Sans per run.

## Voices

`voice/lines.json` is a list of `{id, speaker, voice, style, text_bn, text_en}`; the audio of a line is
`voice/<id>.wav` (any sample rate, mono or stereo).

1. Write `lines.json`, build the pictures. **A line without a WAV still works**: its length is estimated
   (2.6 Bengali words/s + pauses for punctuation), the mouth makes the shapes of its text, the track is silent.
   `--timeline` lists what is missing.
2. `python episode.py --requests` writes `voice/REQUESTS.md`: lines grouped per speaker with voice and style notes,
   ready to paste into the Google AI Studio speech playground.
3. Save each result as `voice/<id>.wav`. A whole speaker recorded in one take can be cut at the pauses:
   `python -m house.voice split take.wav n01 n02 n03` (run in the episode folder; check the cuts by ear).
   On loading, every line is trimmed (gate about -32 dB under its loudest 20 ms, 60 ms of air before and 160 ms
   after, longer fades where the take starts or stops mid-sound so nothing clicks) and levelled by the loudness of
   its active speech, not by its peak, so lines cut from one take, shouts and whispers sit level; unvoiced
   whispers get a few dB more. `s.say(..., gain_db=)` trims a single line by hand.
4. Render again: shot lengths re-fit to the real durations (every `at=` that was derived from a `Cue` moves with it,
   so stage against `c.t0`, `c.t1`, `c.at(0.5)` rather than literal seconds).

Speakers in `ep.narrators` (default `{'narrator'}`) get the dry close narrator sound and no lip-sync; others are
placed in the room / outdoors (`fx='room'|'outdoor'|'radio'|'ghost'|'dry'` overrides) and panned by position.

## Sound

Everything is synthesised (`sound.py`), nothing sampled, no existing melodies.

* Ambience (`s.amb(name, gain_db, at, until)`): night, crickets, wind, room_night, day_village, pond, fire,
  clock_tick, lantern_hiss, radio, train_far, drone, sub.
* SFX (`s.sfx(name, at, gain_db, pan)`): sting, sting_soft, riser, whoosh, heartbeat, gasp_breath, steps, wet_steps,
  water_lap, splash, door_creak, door_slam, match_strike, flame_puff, lantern_flicker, blow_out, owl, dog_far,
  clock_chime, count_ting, conch, bicycle_bell, switch_click, tv_static, cloth_rustle, thump.
* Music (`s.music(name, gain_db, at, until)`): nostalgia, nostalgia_sad (plucked strings), dread, tension_pulse,
  end_card.

The mixer ducks ambience + music about 10 dB under speech (SFX 3 dB), then the master is normalised to
-16 LUFS integrated with true peak under -1 dBTP and checked with ffmpeg `ebur128`. The render masters to -2.0 dBTP (`render.AAC_TP`): the AAC encode adds ~0.6 dB of overshoot, so the delivered file measures about -1.4. Beds and music continue across
shots only if each shot asks for them; default gains are tuned so `gain_db=0` sits right under a voice.
`python demo/make_sound_test.py` writes an audition reel of every sound (`sound_test.wav`) and a short mixed
scene (`sound_test_mix.wav`).

One-shots get a little shared room reverb (`s.sfx(..., space=0.1)` by default, `space=0` = dry) so they sit in the
same place as the voices; beds of neighbouring shots crossfade around the cut (`fade=` seconds, default 1.0;
repeat the same `s.music(...)` call with `until=` in the next shot to let music ring out over a cut).

**Checked by ear** (`listen.py` (from the animated-story-series skill), a model listening to a 16 kHz mono downmix - a
fallible critic: use it to find problems, then confirm with numbers). What it taught, and what the demo now does:

* Quiet detail sits far lower than it meters: steps -3..-8, cloth_rustle 0, thump -10 with `hard=0.2` for things
  set down on a mat, owl +8 on an exterior. A second wind bed under a whisper makes the line muddy.
* A hit that is all sub-bass is silent on phone speakers; `sting` keeps about a third of its energy above
  150 Hz. Its peak in the demo is -4 dBFS, the same as the voices.
* Steady low sine tones read as mains hum; `drone` is built from wandering noise bands instead.
* Fast wide pitch sweeps read as a sci-fi zap; `riser` is a string-like cluster that climbs a minor third.
* Still weak when heard blind: `match_strike` (taken for an electronic blip without the picture), `gasp_breath`,
  `dog_far`, `conch`. Most other sounds were never auditioned one by one - listen before relying on one.

## Rendering and speed

`Episode.render()` splits the episode into 120-frame chunks, renders them in up to 3 forked worker processes that
stream raw frames into ffmpeg (libx264, CRF 20, preset medium, yuv420p, 24 fps), concatenates the chunks and
muxes the mastered audio as AAC 192 kb/s stereo. It prints speed and the peak resident memory of the whole
process tree.

Measured on the demo (72.7 s, 4-5 characters with cloth, 5 wall shadows + ground shadows, fog; 3 workers on a
12-thread laptop CPU, i7-1255U, in a 4 GB cgroup):

| | time | speed | peak RSS (all processes) |
|---|---|---|---|
| 1280x720 | 155 s | 128 s per minute of video (12.1 fps) | 1.84 GB |
| `--preview` 640x360 | 50 s | 41 s per minute of video (44 fps) | 0.97 GB |

So a 9-minute episode takes about 19 minutes at 720p (budget: 30) and about 6 minutes as a preview. One frame
costs about 115 ms in one process (was 186 ms before the compositor was rewritten): the lighting composite
works in 48-row strips that stay inside the CPU cache, the front light map is only scaled up where actors are,
and bloom is computed once at quarter size. What is left is mostly vector drawing: every character is drawn
once for the picture and once more as a silhouette if it throws shadows; close-ups with high zoom and scenes
with many shadows are the slow ones; static set layers are cached per camera position. Three workers run at
about half the single-process speed each on this CPU (2 fast cores), so more workers would not help.
The demo is 39 MB (about 4.3 Mb/s; the film grain is most of that - `Mood.grain` scales it).

## Added for episode 1 «গুনতি» (reusable)

Everything below was built for episode 1 (`episodes/ep01-gunti/`, the best worked example of all of it) and is
general-purpose. Pictures: render the episode's `peek.py` sheets.

**Sets** (`sets_more.py`, also via `make_set`):

| set | what | notes |
|---|---|---|
| jatra_ground | night jatra stage from behind the audience: canopy, curtain, pressure lamps, two performer silhouettes, a mat | anchors `mat`, `sword_at`; `add_lamps` |
| paved_road | `paddy_field` sixty years on: asphalt road, dead street lamps on poles, a blinking mobile tower | same anchors as paddy_field |
| ground_top | top-down plate of the wet ridge at the gate, for footprints / a counting finger | lanes y 290/345/400/455, gate at x 1400 |

Set options: `courtyard(field=True)` - the courtyard with the open field and a bamboo gate at the left (anchors
`gate_far`, `gate_near`, `gate`, `window_l`; width 2400). `tin_room(window_x=, shutters=, door_view='kitchen')`.
`paddy_field(far_lamp=False, scarecrow=False)`.

**Props**: `lantern(old=0..1)` (rusted), `bamboo_gate(open)` + `gate_post` (hook for a lantern: give the hanging
lantern `z=post_y + 2` so it sorts in front of the near fence), `shutters(open, leak)`, `stick` (walking stick),
`twig`, `khunti`, `ghoti`, `puddle(size)`, `phone(torch)`, `pinwheel`, `hen`, `footprint`, `thala`, `bowl`, `slate`,
`marbles`, `bulb(lit)`, `glasses` (held / put down; pair with the rig key `no_glasses=1` to take a character's
glasses off), `hand_top` (a top-down hand for inserts, origin = fingertip), `crop_bloom(w, depth, density, size,
bloom, col)` (a strip of flowering mustard over a field).

**Characters**: tops `jacket`, extra `hood`; `flat=(r,g,b)` draws a character as a flat silhouette (the unseen
ghost), `self_light` + `outline` a glowing one. `actor.shadow_only = True` - the actor is not drawn, only its ground
shadow (a shadow that walks with nobody). Clips: `tuck` (hands inside the shawl), `raise_hand` (side, height, hand,
wag: a warning finger, a number shown on fingers), `measure` (hands showing a size), hold style `'high'` (a lantern
lifted over the head; `height=` may be a number, a `Track` or `t -> value`, so the arm can lower). Gesture targets
can be `(x, y)`, an Actor, `(Actor, point)` or a callable `t -> (x, y)` (scrubbing, carrying). Two actors must not
target each other at once (A clings to B while B reaches for A recurses) - give one of them a fixed point.

**Picture**: `s.grade('sepia'|'memory'|'cool'|'warm', amount, at, dur)` (flashback, memory flash, present day),
`s.vapour(actor, at, n, every)` (cold breath), `s.sparks(points, at)` (numerals breaking into fireflies),
`s.scene.fog_drift(speed, at, dur)` (0 = the fog stands still), `s.scene.rain(amount, at, dur)` (rain streaks,
keyable), `s.dissolve_in(dur)`, `s.count(..., outline=True, pulse=, pulse_slow=, fill_at=, fill_color=, fade=)`
(a hollow numeral that breathes, then fills), `s.end_screen(title=, next_title=, thumb=)` (end-card elements over a
live shot, so a character can speak the call to action), `ep.card(draw, dur, name)` (a custom full-frame card).
Subtitles shrink and wrap a long English line to two lines.

**Sound**: ambience `jatra` (far jatra music bed, original), `sizzle`, `pinwheel`, `rain`; SFX `rooster`,
`brass_clang`, `latch`, `shutter_creak`, `bamboo_clatter`, `stick_tap`, `bare_step`, `shoe_steps`, `tink`,
`lantern_squeak`, `giggle`, `crowd_aah`, `pea_drop`, `utensil_clatter`, `breath_cold`, `pluck` (degree=),
`low_hit`, `drum_hit`, `knock_wood`, `radio_cut`; music `held_note` (sad=), `nostalgia_full`. Voice FX
(`s.say(..., fx=)`): `hollow`, `hollow_soft`, `muffled`, `memory`, `field_call`. Beds merge across shots when name,
gain and keywords match; `until=` does not break the merge.

**Voices**: `Episode(..., voice_tempo=1.08 or {speaker: k})` plays takes faster at the same pitch (rubberband,
cached in `out/voice_cache`); episode 1 ended up not using it.

## Added for episode 2 «ভাগ» (reusable)

**Riding** (`house/ride.py`): `bike = Bike(s, x, y, fish=6)` is the `cycle` prop that travels (`go`, `coast_to`),
rolls its wheels from the distance covered and sinks on its tyres (`sink(1, at, dur)`: someone heavy climbed on).
`bike.mount(actor, 'saddle' | 'bar' | 'carrier', dx=, lean=)` seats a rider for the rest of the shot: the clip
`pedal` keeps the feet on the cranks, `perch` lets legs hang (Moyna side-saddle on the front rod, a hand on the
stem); `bike.pt(name, t)` gives saddle, grip, stem, bar_seat, carrier, bell, hang (the fish hook), pedals, lamp.
Wheeling a bike: `bike.go(...)` + `actor.walk_to(...)` on the same timing + a `reach` gesture to `bike.pt('grip')`.

**ShadowPlay** (`house/shadowplay.py`): a long, readable, *group* cast shadow laid on the ground (or stood up on a
wall behind, `dz=-1, fore=1`), stamped from the silhouettes of actors / props. Casters may be `shadow_only`
(never drawn, only their shadow: the third rider), may have their own opacity `(obj, Track)`, and `more=[fn]`
adds world-space silhouette painters (an impossibly long arm, a tall man standing up from a carrier). Layouts that
read: light behind the action (`dx 0.2, dz 0.97`) in side views; `dx 0, dz -1, fore 1` on the top-down `road_top`
plate. `Prop.shadow_only` works like the actor flag. Use `s.pool(..., moon=True)` under it so the moonlit road
stays bright round a dark shadow.

**Sets** (`house/sets_extra.py`): `bamboo_lane` (3200 wide moonlit lane along a bamboo grove, road band y 522-676,
`road_pool` for the moon pool, options `stripes`, `foreground`, `far_lamp`, `moon`), `road_top` (top-down road
plate for shadow inserts), `haat` (dusk market: stalls, fish baskets, crowd silhouettes, kupi glows,
`add_lamps(stage, keys)`), `kitchen` (mud kitchen with chula, soot, door opening; `door_glow`), `town_street`
(night shops, flats, cables, sodium lamps, `add_lamps`), `town_flat` (window on city lights, table, sofa).
`courtyard` gained `tulsi=False` (a water pitcher on a stand and a bush instead: a Muslim household).

**Props** (`house/props_more.py`): `cycle` (state fish, stand, lock, ring, sink, roll, wet, drip), `koi`,
`fish_bunch`, `fish_string` (n loops, wet, wriggle), `fish`, `fish_bones`, `fish_basket`, `fishing_rod` (state
length, bend, line, slide: a held rod drawn up out of the hand along its own axis), `banana_leaf` (boal, gill),
`balance`, `chain_lock`, `shopping_bag` (with a hilsa tail); `footprint(kind='long')`; head accessory `tupi`
(fez cap).

**Moods and light**: new mood `dawn`; night moods are deeper (a dark toe, `Mood.toe`, that keeps lamps and moon
pools bright). Lamps no longer wash out faces: actors/props and the set go through a soft highlight roll-off
(`scene.light_knee`, `scene.wall_knee`). Self-lit ghosts are dimmed (`scene.ghost_light`) and pulled toward grey
(`actor.GHOST_DESAT`). `scene.actor_fill` adds a touch of moonlight on faces at night outdoors.

**Acting**: a new `idle` channel (default on) adds a slow trunk sway and head drift, stronger when seated; elders
lean and nod more, with softer elbows. `sit_cross` is less stiff (pelvis drop, lean, shrug). New gesture clips
`pedal` and `perch` (riding).

**Editing**: `Shot.slide_row(counts, centre, gap, at, dur, stagger, lift)` gathers a row of numerals into
place without them crossing or overlapping. `Subs.add` trims an earlier cue in the same zone that would still
be on screen (no stacked subtitles).

**Sound** (`house/sound_more.py`): beds `haat`, `bamboo` (creak and rustle), `freewheel(rate, heavy)`,
`drip(rate)`, `city`; one-shots `fish_flap`, `chew`, `bike_creak`, `chain_lock`, `kickstand`, `rod_whoosh`,
`phone_buzz`, `drip_one`, `slurp`; voice FX `mecho` (nasal, wet, slowed whisper of the fish-ghost) and
`mecho_muffled` (the same through a wall). Applied in the mix only; source takes stay clean.

## Known weak spots

* **Views.** The rig is a turntable of flat parts, not a 3-D model: cross-legged sitting in pure profile is
  approximate, an ear or a hand can flip sides at one angle during a turn, the back of a `fist` and of a `grip`
  look alike, and a face seen from 3/4 behind is only hair. Check unusual poses in the view you need.
* **Walking.** Cadence is on the brisk side; there are no backward or sideways steps (turn first), and stairs
  are walked as flat ground (use `via=` points and `scale_to=`). `walk_together` spaces people out but lets them
  cross behind someone who has already arrived.
* **Cloth.** A skirt is a convex hull that sways and trails: no ripples, no wind, no separate front and back
  panel; a sari in a wide profile stride is pulled in rather than draped.
* **Shadows.** Wall shadows are flat projections (no bending round corners or over furniture); ground shadows are
  sheared silhouettes that do not climb walls. A caster's shadow that falls on a window opening disappears there
  by design - stage important shadows on plain wall.
* **Lip-sync** follows the text and the loudness of the take, it does not recognise phonemes: inherent vowels are
  guessed from spelling, a take that departs from the text drifts until the next pause, and fully unvoiced
  whispers were not available to test.
* **Sound.** See "Checked by ear" above: the listener is unreliable (it called the same clean hit "clean" once
  and "clipped" another time), so levels and character were settled by measurement plus a few passes of it,
  never by human ears. `match_strike`, `gasp_breath`, `dog_far` and `conch` are the least convincing.
* **Voices in the demo** are takes from the preview and from episode 1; Tukai's and Thakuma's are not their
  final voices, and the first consonant of Didi's whispered line is soft in the take itself.
* Sets' near layers extend a little past `width` for parallax; `bamboo_grove` is very dark at night without a lamp.

## Added for episode 3 «অনুরোধের আসর» (reusable)

New modules only (nothing shared was rewritten). They register themselves on import; `house/__init__` does
not import them, so an episode imports what it needs: `from house import props_ep03, sets_ep03, sound_ep03`.

- **`props_ep03.py`**
  - `transistor`: a 1990s transistor radio in a stitched leather case with a strap. State: `on` (dial lamp,
    a real light), `tune` 0..1.25 (needle; > 1 = past the last station), `case`, `back=True` (seen from behind,
    `batt_open` 0..1, `batteries` 0..2, `hollow` = a glow inside the empty battery bay), `col`. Carry style
    `hang` (grip on the strap); with `case=True` the strap top is the hook point, so it can hang from a branch.
  - `batteries` (n), `postcard` (ink 0..1 = writing fades away, stamp, yellow, seed, lines; origin at centre),
    `postcard_bundle` (n, tied 0..1, yellow, ink, fan), `torch`, `tamarind` (tree, `TAMARIND_HOOK` offset for
    something hanging from its low branch), `phone_flat` (a phone face-up on a table: screen = a faint cold
    sheen on a black screen, led, cable), `rubber_stamp`, `stamp_pad`, `letter_box`.
- **`sets_ep03.py`**: `post_office` (1960s village post office: pigeon-hole rack, notice board, clock, a long
  counter as a FRONT layer x 160-1000 with top y 520 - stand customers past x 1000 or they are hidden;
  anchors clerk, customer, counter_top, rack, clock, box).
- **`sound_ep03.py`**
  - ambience `carrier` (an empty radio carrier: hum + hiss, for a set that should be dead).
  - sfx `radio_on`, `radio_off`, `static_burst`, `stick_fall`, `trunk_lid(shut=)`, `key_lock`, `paper(n, interval)`.
  - voice fx (chained over `S.voice_fx`): `nishi_radio` (a voice through a small speaker with carrier
    underneath), `nishi_trunk` (same, muffled inside a box), `phone`, `radio_far` (a set across the lane),
    `next_room` (behind a wall/door).
- Patterns in `episodes/ep03-anurodh/` worth copying: `moon()` window-light pool to keep night faces readable
  (sc10), `card_insert()` full-frame inserts lit by an off-frame lamp (sc09), a seam of light under a box lid
  (`seam()` in sc10), sitting up inside a quilt (`sit_up()` in common.py).

## Added for episode 4 «পাঁচ নম্বর টিকিট» (reusable)

New modules only (nothing shared was rewritten). They register themselves on import; `house/__init__` does
not import them: `import house.ep04_kit` (props, sets, the `Van` rig) and `import house.sound_ep04`.

- **`ep04_kit.py` – props**
  - `coach(n, lit, doors, roll, tail, wear)`: Eastern Railway local-train coaches in side view, origin at rail
    level under the middle, 1120 px per coach (doors at both ends: x0+30 and x0+w-120 of each coach).
    `coach_end(lamp)`: the rear face with a red tail-lamp glow, for a train going away down the track.
  - `ticket`: an Edmondson card ticket, origin at its centre (60x34): `col` 'buff'/'yellow', `frm`, `to`,
    `back` (date side), `punched` 0..1 (the hole), `old`, `date`, `flutter` (rocks in wind), `flat` 0..1
    (lying on the ground). Carry 'rigid', pinch grip. Pass `back=False` at creation if you key `back` later.
  - `ticket_fan(n, odd, spread, col)`: tickets fanned in a hand, `odd` = the index of the yellow one.
  - `ticket_gate(open)`: a halt's exit gate (two brick posts, swing gate, «বাহির» board).
  - `van`: a van-rickshaw (state `roll`, `load`). Use it through **`Van(shot, x, y)`** (a `Bike` subclass):
    `go`/`coast_to` like the bicycle, `mount(actor, 'saddle')` for the puller, `mount(actor, 'seat', k=0..4)` for
    riders sitting on the platform with legs dangling, `pt('lamp'|'seat_k'|'saddle'|..., t)`; it carries a kupi
    under the platform.
  - `tin_box(open, doll, col, dust)` (carry 'hang'), `doll` (a cloth doll in a red sari), `mosquito_net(w, h,
    depth, a)` (use `layer='front'` over a bed), `pencil_box(open, ticket, warm)` (warm = heat shimmer),
    `drawing` (a child's crayon drawing of a man with a box), `thonga` (jhalmuri cone), `tube_light(lit)` (a
    present-day halt light with a real cold light), `shoeprint` (city-shoe print, same conventions as
    `footprint`).
- **`ep04_kit.py` – sets**: `train_in` (inside a local-train compartment, 1600 wide: wooden benches, barred
  windows; `speed` scrolls the outside, `fog_win` fills the windows with fog; anchors seat_0..seat_4, window_0..2,
  door; feet of seated people at y 548 with `seat=82`), `bil_side` (the far side of the line: embankment with
  rails at y 380, reeds, marsh water; anchors rail, water, foot), `track_fog` (looking down the track into fog,
  vanishing point anchor `vp`), `halt` (`railway_platform` with `station=` / `station_en=` instead of `name`,
  default কদমতলি / KADAMTOLI; `name` clashes with `make_set`'s own argument).
- **`sound_ep04.py`**: ambience `train_in(rate)` (compartment rumble, rate 0 = standing), `van_ride`; sfx
  `train_depart` (~9.5 s pull-out), `punch` (ticket punch click; it peaks near 0 dBFS, use about -8 dB),
  `paper_flick`.
- Patterns in `episodes/ep04-tiket/` worth copying: lights that `follow=` a held lantern so faces stay lit
  in fog (`yard_group` in sc09, `van_party` in sc05); a line split across a cut with `resub()` (s08_search →
  s08_leave); top-view shadow plates painted with `paint()` (s05_legs); a full-frame insert with its own
  backdrop painter (s09_punch); a ghost as a flat silhouette actor (`flat=` colour, `alpha`) with a separate
  self-lit face variant for the one close-up.

## Added for episode 5 «ঢেঁকিঘর» (reusable)

New modules only (nothing shared was rewritten). They register themselves on import; `house/__init__` does
not import them: `from house import props_ep05, sets_ep05`.

- **`props_ep05.py`**
  - `dhenki`: the husking pedal in side view (log beam on a forked pivot post, pestle with an iron ring, a clay
    mortar hole, a bamboo hand-rail over the foot end). Origin = the floor under the pivot. State `lift` 0..1
    (0 = head down in the hole), `puff` (a flour cloud at the hole), `flour`, `rail`. `pound(prop, t0, t1,
    period, shot=)` keys a steady pounding (head up, hang, hard drop, puff) and puts a `thump` sfx on every
    landing; `dhenki_pt('head'|'foot'|'hole'|'rail'|'pivot', lift)` gives points in prop units.
  - `handprint(kind)`: a rice-flour handprint on a wall, fingers up, origin = wrist; kinds `small` (a girl of
    ten), `broad` (plump elder), `slim` (young woman), `chubby` (boy of eight), `long` (long thin fingers).
    `palm_top(kind)`: an insert hand (palm or `back=True`) with exactly the same outline, so a hand laid on its
    print with the same x, y, rot and scale *fits* it; `ghost=1` pale and faintly glowing, `curl` (fingers
    bend: pleating), `floury`, `bangles`, `sleeve`, `reach`. `HANDS` / `hand_geom()` hold the shapes.
  - `puli` (দুধপুলি, top view: `pleats`, `done` 0..1 pinches them one by one, `fine` = lace-thin, `open` = a flat
    round of dough, `split`), `puli_tray` (a brass or steel thala with `n` countable puli; `odd` = index of the
    finer one, `glow_odd`), `chaluni` (sieve, `dust` = flour falling through; carry upright), `kulo`
    (winnowing fan, standing or `lying`), `hanri` (clay pot of soaking rice), `dough` (a ball, or `heap=True`),
    `sari_heap` (an empty white sari slumped on the floor: `vis`, `rise`), `mixer` (mixer-grinder),
    `paper_boat` (`crumpled`).
- **`sets_ep05.py`**
  - `dhenki_ghar`: the husking shed (1600 wide): mud wall, thatch underside, a low doorway at the left
    (opening; `door=False` to animate the `jhap` bamboo-mat door prop instead, `door_open` for a static one),
    a barred window high on the right (moon glow at night), winnowing fans, sacks; a clean stretch of wall at
    anchor `prints`; the dhenki prop goes at anchor `dhenki` (760, 590).
  - `flat_kitchen`: present-day town kitchen (tiles, granite counter, stove, window on the city, doorway at
    the right).  `pithe_top`: a top-down palm-leaf mat on a mud floor for hand inserts (`mat=False`: bare floor).
- Patterns in `episodes/ep05-dhenki/` worth copying: `hands_fit()` (common.py: hands rise into frame and lie
  on their prints, the count-check by touch), `moon_shaft()` (a window beam laid on the floor where the action
  is, so a night interior stays readable), `face_light()` (a soft fill that follows a head), the pleating
  insert with numerals per pinch (sc08 `s08_pleat`), a ghost who leaves only her veil (`s08_dawn`).

## Added for episode 6 «ওম» (reusable)

New modules only (nothing shared was rewritten). They register themselves on import; `house/__init__` does
not import them: `from house import ep06_kit, sound_ep06`.

- **`ep06_kit.py` – mood, clip**: mood `predawn` (a dawn variant: deep blue ambient, light fog - the hour
  before sunrise, faces still readable without a lamp). Clip `warm_hands` (both palms held out to a fire:
  `target`, `spread`, `wiggle` = fingers flexing in the heat) - works standing and in `pose='squat'`.
- **`ep06_kit.py` – props**
  - `gur_chula`: the long date-sap hearth with the big flat pan (state `lit`, `steam`, `boil`, `gur` 0..1 =
    sap to dark gur); its fire mouth (and light) is at the RIGHT end so it does not glow over people standing
    left of it. `pata_fire` (a warming fire of leaves and twigs on the ground: `lit`, `size`, `ash`),
    `broken_oven` (a cracked clay oven: `lit`, `coal` = a dead black coal inside, `coal_glow`), `ember_shell`
    (a live coal in a coconut shell, carry upright, a real light), `brand` (a burning stick; `big=1` for the
    elder's log; carry rigid, a real light), `fire_top` (a small fire seen from above, for inserts).
  - `leaf_strip` (a date-leaf strip with hot gur: `gur`, `hard` = set stone-hard, `steam`; carry rigid pinch),
    `stone`, `frost` (a white rime patch: `a`, `w`, `h`, `melt` 0..1), `dog` (lying: `head` up, `whine`,
    `tail`), `tea_stall` (a roadside stall with a clay oven, a real light), `ladle`.
  - `hand_warm`: a top-down hand held to a fire for overhead inserts (`small`, `skin`, `sleeve`, `wiggle`;
    `ghost` 0..1 = an ash-grey, faintly self-lit hand that warms back to skin when keyed to 0).
- **`ep06_kit.py` – sets**: `gur_hearth` (2000 wide: a gur-making yard by a bamboo grove; anchors chula,
  fire, stone, bamboo_path, post, lantern_hook; option `frost=True` rimes the yard), `pora_bhite` (1600 wide:
  a burnt homestead - plinth, a long scorched back wall usable for shadows (Wall x 360-1240), charred posts;
  anchors oven, corner, gate, centre), `fire_top` (top-down plate round a fire; `oven=True` = a tea-stall
  oven rim).
- **`sound_ep06.py`**: ambience `gur_boil` (a big pan simmering: hiss + plops), `dawn_birds`; sfx `dog_whine`,
  `ember_blow` (blowing on coals), `fire_catch` (a fire taking with a whoomph).
- Patterns in `episodes/ep06-om/` worth copying: a ghost who takes no light from the fire (`cold()`: actor
  channel `light=0` + the spec's cold `self_light`) and his warm return by cross-fading to a `self_light=None`
  twin (sc10 `s10_warm`); an unseen woman shown only as her wall shadow (`shadow_only` actor + `s.shadow` with
  a keyed `fade`, sc10 `s10_shadow`); the overhead ring of hands with one grey pair (sc01 `hand_ring`); a
  numeral tally over a walk with a following camera (sc08 `s08_doors`).
- **`sound_ep05.py`** (imported by `props_ep05`): SFX `dhenki_thump`, the pedal's head landing in its mortar. It is a
  dead, non-tonal impact built from band-limited noise (short weight, dull timber 250-900 Hz, a woody contact) plus a
  granular husk crunch. `pound()` uses it on every landing. Lesson from auditioning: tonal wood modes and a
  pitched low body both read as "a synthetic kick drum", so keep impacts noise-based and short (< 50 ms to -20 dB).
  `dhenki_creak` exists but is unused (it read as a hinge squeak). A sharp thump landing on a plosive can make
  Deepgram mishear it (পা→বা), so ep05 ducks thumps that land on voiced words (`sc01.s01_gap`).
- Fix: the `dhenki` prop's beam had rotated the wrong way (the head sank with `lift`); corrected in 6fbb0ba.

## Added for episode 7 «এক পায়ের খেলা» (reusable)

New modules only (nothing shared was rewritten). They register themselves on import; `house/__init__` does
not import them: `from house import ep07_kit, sound_ep07`.

- **`ep07_kit.py` – the hopscotch court**: prop `kitkit` (a কিতকিত court lying on the ground). `rows` is a
  string of squares, `S` single, `P` a double (pair) square, `H` the round home ('SSSPSPH' real court,
  'SSSSSSSH' a court with no pairs); `L`, `w`, `squash` (0.3 side view, 1.0 top-down inserts); `style`
  scratch | charcoal | flour | chalk; `drawn` 0..1 draws the lines stroke by stroke; `erase` rubs it out;
  `stone` = index of the square holding the black stone, `stone_split` 0..1 cracks it; `shine` = a cold glow
  on the lines; `flip`. Helper `court_pt(row, rows, L, w, squash, half)` gives a square's centre (prop units;
  `half` 0/1 for the two squares of a pair) - multiply by the prop scale and add its position. Prop `ghunti`
  (the throwing stone, `split`).
- **`ep07_kit.py` – hopping**: pose `hop` and clip `hop` (standing on one leg; `period`, `n`, `height`,
  `pairs` = hops that land on both feet); `hop_across(actor, xs, at, period, pairs, y, height, then)` keys the
  clip and the glide from point to point, returns the last landing.
- **`ep07_kit.py` – the একানড়ে**: prop `ekanore` (a very tall, thin one-legged figure; states `hop`, `bend`,
  `sway` (degrees), `reach` (the near hand comes down to the ground `reach_dx` ahead), `arms`, `crouch`
  (folded up in a palm crown), `face` ±1, `eyes` (ember glow via prop_glow), `alpha`, `rim`, `shadow=True` =
  a flat shadow version for walls). `hop_keys(prop, xs, at, period, y)` keys a run of hops. NB: pass every
  state you will key later (hop/bend/sway/reach/arms) to `s.prop(...)` with its start value - a state that is
  first created by `.set()` holds its first key from t=0.
- **`ep07_kit.py` – other props**: `talgach` (a palmyra palm as a prop: `h`, `rattle`, `thrash`, `lean`;
  `crown(h, lean)` = the crown point), `medal`, `kite` (`string=(dx, dy)`, `flutter`), `water_tank` (black
  tank on a brick stand), `chalk_stick`, `jhata` (broom, carry rigid).
- **`ep07_kit.py` – sets**: `taltola` (2200 wide: a lone palm at the field edge with a bare play patch;
  anchors palm, court, path, centre), `city_roof` (1600: present-day town roof at dusk, parapet, clothesline,
  town lights; anchors tank, court, door), `court_top` (top-down plate for court inserts; `surface` earth |
  veranda | roof | threshold).
- **`sound_ep07.py`**: SFX `dry_clap`, `palm_rattle(dur)`, `tin_hop(n, interval)` (something hopping on a tin
  roof), `scratch(n, kind, stroke, gap)` (lines drawn on earth / chalk), `stone_drop`, `stone_crack`,
  `gust(dur)`; voice fx `'ekanore'` (dry, papery, slowed whisper; chains the existing voice fx).

## Added for episode 8 «আট নম্বর খাতা» (reusable)

New modules `ep08_kit.py` and `sound_ep08.py` (they register on import: `from house import ep08_kit`, which also
imports `sound_ep08`). One small shared change: head extra **`tiki`** (a Brahmin's tuft on a bald crown, drawn
when there is no cap/veil) in `head.py` (commit b21e460) - add `'tiki'` to a spec's extras.

- **Sets**: `school_puja` (SchoolVeranda subclass with a puja pandal and an old bel tree in the yard;
  options `decor` (paper chains, marigold strings), `bel`, `fruits`, `modern` (present-day: tube light, fairy
  lights), `school=False` (an open field with only the bel tree, for flashbacks), `lit_window`; anchors bel,
  under, stool, pandal, veranda_l, veranda_r), `classroom` (1600 wide, night classroom with blackboard
  anchor, door and window openings, `win_glow`), `khata_top` (insert plate for notebooks; `ground` cloth | mat).
- **Puja props** (respectful framing): `pandal` - the goddess drawn from the lotus at her feet and the veena up,
  the canopy frill hides the face by design; swan, dais, red stand, fruit plate, garlands; `modern=1` fairy
  lights; glows. `alpona(done, petals)` rice-paste lotus drawn stroke by stroke. `pidim(lit)` clay lamp that
  gives light.
- **Notebooks**: `khata_pile(n, yellow, shine, pencil)` (exercise-book stack; `yellow` puts the handmade yellow
  one tied with red thread on top), `khata(open, thread, shine)` carried upright (hold with `style='hang'` or a
  small `scale` so it does not cover the face), `khata_open(lines, verdict, own, own_lines, r0..r2, k0..k2,
  leave, shine)` the open-book insert: `lines` reveal r0..r2, strike-throughs k0..k2, `verdict` red text,
  `own=True` a ruled exercise book whose letters `leave` in reading order.
- **Other props**: `inkpot` (brass), `reed_pen(broken, fresh, tilt)` (NB: state is `tilt`, `rot` is reserved),
  `khorom(flip)` wooden sandals, `pidi` low stool, `brass_glass(level)`, `broom`, `bel` fruit, `cow(head)`,
  `jhola` cloth school bag. Bel tree helper `bel_tree(cv, x, y, h)`, `bel_fruit_pos(i)`.
- **Helpers**: `khorom_walk(shot, path, t0, step, lift, sfx, soft_from, gain_db, scale, alpha)` - empty sandals
  walking by themselves with খট sounds, returns (feet, t_end); `chalk_writer(text, x, y, h, t0, dur, rub)` -
  chalk writing itself on a blackboard, optionally rubbed out.
- **`sound_ep08.py`**: SFX `khorom(n, interval, soft)`, `bel_fall(soft)` (a ripe bel thudding down), `reed_snap`,
  `chalk(dur)`, `duster(dur)`, `puja_bell(n, interval)`; ambience `puja_morning` (birds, far conch and bell).
- Gotchas found: prop state names `glow` and `rot` clash with draw_prop arguments - use `shine` / `tilt`.
  Sleepers in `lie_quilt` report their standing head point; frame close-ups from the mat (see ep08 common.py
  `sleeper_head`).
