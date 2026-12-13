"""render.py - parallel chunk renderer: raw frames -> ffmpeg (H.264) per chunk, concat, mux AAC audio.

Final:   1280x720, 24 fps, libx264 CRF 20 preset medium yuv420p + AAC 192k stereo.
Preview: 640x360, CRF 26 preset veryfast (about 3-4x faster).

At most 3 worker processes (the machine shares a ~4 GB memory cgroup with ffmpeg and other
jobs).  Shots are built once in the parent; workers are forked so they share them
copy-on-write.  Each worker keeps one Renderer per output size and writes its chunk straight
into its own ffmpeg, so no frames are held in memory.  Peak resident memory of the whole
process tree is sampled while rendering and reported together with the speed.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from .actor import FPS
from .gfx import Canvas, W, H
from .scene import Renderer

CHUNK = 120                    # frames per chunk (5 s)
_R = {}
_EP = None


def get_renderer(w=W, h=H) -> Renderer:
    r = _R.get((w, h))
    if r is None:
        r = _R[(w, h)] = Renderer(w, h)
    return r


def _card(self, card, t, n=0):
    """Paint a full-screen card into the output buffer."""
    cv = self.out_canvas
    cv.t = t
    cv.clear((0, 0, 0))
    card.draw(cv, t)
    self.s_out.flush()
    return self.a_out


Renderer.card = _card


def _encoder(path, w, h, preview, threads=3):
    q = ['-crf', '26', '-preset', 'veryfast'] if preview else ['-crf', '20', '-preset', 'medium']
    return subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr0', '-s', f'{w}x{h}', '-r', str(int(FPS)),
                             '-i', '-', '-c:v', 'libx264', *q, '-pix_fmt', 'yuv420p', '-g', '48', '-threads', str(threads),
                             '-video_track_timescale', '12288', path], stdin=subprocess.PIPE)


def _work(job):
    idx, f0, f1, path, w, h, preview = job
    r = get_renderer(w, h)
    enc = _encoder(path, w, h, preview)
    for n in range(f0, f1):
        shot, t = _EP.locate(n)
        enc.stdin.write(shot.frame(r, t, n).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f'ffmpeg failed on chunk {idx}')
    return idx, f1 - f0


def _tree_rss(pid):
    """Resident memory (bytes) of a process and all its descendants."""
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        try:
            with open(f'/proc/{p}/statm') as f:
                total += int(f.read().split()[1]) * 4096
            for tid in os.listdir(f'/proc/{p}/task'):
                with open(f'/proc/{p}/task/{tid}/children') as f:
                    stack += [int(c) for c in f.read().split()]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return total


AAC_TP = -2.0      # master true-peak ceiling: AAC 192k overshoots a -1.0 dBTP master by ~0.6 dB, so -2.0 keeps the file under -1


def render_episode(ep, out, preview=False, jobs=3, audio=True, quiet=False):
    """Render a built Episode to `out`.  Returns stats: frames, seconds, s_per_min (render seconds per
    minute of video), peak_rss_mb (whole process tree), loudness."""
    global _EP
    _EP = ep
    jobs = max(1, min(3, jobs))
    w, h = (640, 360) if preview else (W, H)
    tmp = tempfile.mkdtemp(prefix='render_', dir=os.path.dirname(os.path.abspath(out)))
    t_start = time.time()
    stats = {'frames': ep.nframes, 'duration': ep.duration, 'size': f'{w}x{h}'}
    try:
        wav = None
        if audio:
            wav = os.path.join(tmp, 'audio.wav')
            ta = time.time()
            stats['audio'] = ep.mix_audio(wav, tp=AAC_TP)
            stats['audio_s'] = round(time.time() - ta, 1)
        chunks = []
        for s in ep.shots:                                  # never split across a shot change mid-GOP
            f = s.f0
            while f < s.f0 + s.nframes:
                e = min(f + CHUNK, s.f0 + s.nframes)
                chunks.append((len(chunks), f, e, os.path.join(tmp, f'c{len(chunks):05d}.mp4'), w, h, preview))
                f = e
        peak = [0]
        stop = threading.Event()

        def sample():
            while not stop.is_set():
                peak[0] = max(peak[0], _tree_rss(os.getpid()))
                stop.wait(0.5)
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        tv = time.time()
        done = 0
        if jobs == 1:
            for c in chunks:
                done += _work(c)[1]
        else:
            with mp.get_context('fork').Pool(jobs, maxtasksperchild=40) as pool:
                for idx, nfr in pool.imap_unordered(_work, chunks):
                    done += nfr
                    if not quiet:
                        el = time.time() - tv
                        print(f'\r  {done}/{ep.nframes} frames  {done / el:5.1f} fps  eta {(ep.nframes - done) / max(done / el, 1e-6):5.0f}s ', end='', flush=True)
        if not quiet:
            print()
        stop.set()
        th.join()
        stats['video_s'] = round(time.time() - tv, 1)
        lst = os.path.join(tmp, 'list.txt')
        with open(lst, 'w') as f:
            f.writelines(f"file '{c[3]}'\n" for c in chunks)
        cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', lst]
        if wav:
            cmd += ['-i', wav, '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-ac', '2', '-shortest']
        else:
            cmd += ['-c:v', 'copy']
        subprocess.run(cmd + ['-movflags', '+faststart', out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = time.time() - t_start
    stats.update(seconds=round(total, 1), s_per_min=round(total / max(ep.duration / 60, 1e-6), 1),
                 fps=round(ep.nframes / max(stats['video_s'], 1e-6), 1), peak_rss_mb=round(peak[0] / 2 ** 20), jobs=jobs, out=out)
    return stats
