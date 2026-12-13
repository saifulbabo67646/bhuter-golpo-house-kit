# bhuter-golpo-house-kit

The animation toolkit ("house kit") behind an 8-episode Bengali horror-cartoon season (ভূতের গল্প): flat 2-D vector cartoons of 1990s rural Bengal winter nights, drawn entirely in Python — no image or video assets.

- **Characters:** full-body rigs viewable from any angle (front, ¾, profile, back), walking on planted feet, sitting, kneeling, pointing, carrying props; 11 facial expressions; hands; sari / lungi / dhuti / shawl cloth that sways; text-driven lip-sync. Each character is one data spec in `cast.py`, so it looks identical in every shot.
- **Sets & props:** mud and tin houses, courtyards, pond ghat, station, school, bamboo grove, fields; lanterns, radio, bicycle, ঢেঁকি and 30+ more.
- **Light & mood:** day / dusk / night / fog moods, lantern pools, wall and ground shadows that can move on their own, grain, sepia flashbacks.
- **Text & camera:** Bengali + English subtitles, title / chapter / end cards, counting numerals, 2-D camera moves.
- **Sound:** ambience, SFX and music synthesised in code, mixed and mastered to −16 LUFS.
- **Pipeline:** a shot list in Python → parallel chunk render → 1280x720 H.264 (`--preview` for 640x360).

![cast](docs/cast_lineup.png)
![sets](docs/sets_sheet_1.png)

## Setup

```bash
git clone https://github.com/saifulbabo67646/bhuter-golpo-house-kit
cd bhuter-golpo-house-kit/house
python3.12 -m venv .venv && .venv/bin/pip install -r ../requirements.txt
```

Needs `ffmpeg` on PATH, Pillow with raqm (`python -c "from PIL import features; print(features.check('raqm'))"`) and Noto Sans / Serif Bengali + Noto Sans fonts (auto-detected; or set `HOUSE_FONT_DIR`). CPU only.

## Try it

```bash
cd examples/ep00-test
../../house/.venv/bin/python episode.py --preview --out test.mp4     # a grandmother by a lantern, with her shadow
```

The example adds the repo root to `sys.path` to import `house`; for your own series keep the layout
`my-series/house/` + `my-series/ep01-.../episode.py` (copy or symlink `house/`).

`house/README.md` is the full API (coordinates, views, poses, actors, shots, sound, rendering, performance).
`house/demo/make_demo.py` is the complete worked example.

Rendering: about 2 minutes per minute of 720p video with 3 workers, ~2.8 GB peak RAM.

## With the skill

This kit is the starter toolkit for the Claude Code skill
[animated-story-series](https://github.com/saifulbabo67646/animated-story-series), which covers the full pipeline
(series bible, scripts, voices with a Deepgram word check, character consistency, verification, YouTube packaging).
For a different look, keep the pipeline (`episode.py`, `scene.py`, `render.py`, `sound.py`, `text.py`, `voice.py`)
and replace the drawing modules (`head.py`, `body.py`, `sets*.py`, `props*.py`).

Notes: `*_ep0N.py` / `ep0N_kit.py` modules are per-episode additions (sets, props, sounds) kept for reuse.
Voice files and the demo renders are not included.
