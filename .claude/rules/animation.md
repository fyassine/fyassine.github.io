---
paths:
  - "animations/**"
  - "media/**"
---
# Animation rules (explainer videos)

Programmatic explainers: Python (PIL + numpy, matplotlib in ad_thesis) → frames piped
to ffmpeg → H.264 mp4 + webp poster. All five scripts share one visual language; a new or
edited scene must look like it came from the same script.

## Run
```
MPLCONFIGDIR=/tmp/mpl /tmp/recurr-viz/venv/bin/python animations/<name>_anim.py --test-frames   # stills → /tmp/<name>-viz/out
MPLCONFIGDIR=/tmp/mpl /tmp/recurr-viz/venv/bin/python animations/<name>_anim.py                 # mp4 + poster (minutes; background)
CRF=26 …                                                                                       # shrink if too big
```
`/tmp/recurr-viz/venv/bin/python` already has the full package set for all 10 scripts
(`numpy`, `scipy`, `PIL`, `cv2`, `imageio`, `imageio_ffmpeg`, `fontTools`, `brotli`,
`matplotlib`, `nibabel`, `nilearn`, `librosa`, `soundfile`). System `python3` has none of
these. `imageio_ffmpeg.get_ffmpeg_exe()` provides `ffmpeg` only (**there is no `ffprobe`**).
Note `ad_thesis_anim.py` uses `--work /tmp/ad-viz --site . --test` (not `--test-frames`).
Extra stills: import the module and call `frame(B[i] + t, speed=False).save(...)` (or
`frame(t)` / `render_frame(t)` / `draw(c, k, tl)` per index below).

## Frame and format
- 1280×960 (4:3), 30 fps, supersample S = 2 then downscale, H.264 yuv420p, `+faststart`,
  no audio track, CRF from env (default per script, 21–25). Target ≤ ~2.5 MB
  (hard ceiling ~2.8 MB); raise CRF rather than cut content.
- Poster: `media/<name>-poster.webp`, quality 80, the most informative frame
  (`POSTER_T`); check it still points at the intended scene after timing changes.
- Never overwrite source photos (`liver-lab-photo.webp`) or other files in `animations/assets/`.

## Visual language
- White/paper background (PAPER 251,250,247 or white) — like RecurrSens. INK 17,17,17;
  MUTED 116,114,108; RULE 217,214,206; accent ACC 43,75,255 (ML blue); robotics stream
  colours are desaturated and fixed per stream across all scenes. Warm red `#ff4f1a`
  only for "failing/declining". Perceptual colormaps (viridis/magma/inferno) for data.
- Fonts from `fonts/*.woff2` via fontTools (DM Mono for tags/labels/topic names, DM Sans
  for captions). Only glyphs the font has (no `→` in DM Mono banners: use `/`, `·`, `>`).
- Every scene: numbered tag top-left `cv.tag('N · short label')` (DM Mono ~30, bordered
  PAPER box at ~(40,36)); optional `cv.note('real photo' | 'illustrative')` top-right in
  MUTED; one plain-language DM Sans caption near the bottom (~y 880, ~32 px).
- Minimum text 26–28 px at 1280 wide (it is watched ~380 px wide on phones). One short
  line of text per element; lots of whitespace; thin RULE outlines; flat, no gradients
  or shadows.
- Nothing touches the frame edge, the tag banner or another label: keep a safe margin
  (tiles crop with object-fit), check label boxes for overlap (e.g. tf frame names).
- Physically plausible: robot arms stay within joint limits and link lengths (no
  stretching), probes touch the surface, sensors/cables/arrows go to the right device.

## Story and content
- Walk the pipeline one idea per scene: real scene/input → sensors/processing → model →
  output → result/why. Start from the real thing (photo, MRI, recording) when one exists.
- Use real repo data/figures/topic names wherever possible (clone the repo to
  `/tmp/<name>-viz/repo`); mark the rest illustrative. Docstring keeps the
  "What is real vs. illustrative" section current.
- Every input stream that exists must appear in every scene that shows streams (e.g.
  liver: joints, 2 cameras, B-mode **and microphone/audio**).
- Animate transformations (sweep, wipe, build-up, flow) instead of cutting. An overlay
  is shown being laid over its base and the caption says so.
- Comparisons: labelled grid (columns = states, rows = representation), arrow between
  states, lettered callouts A/B/C with a one-line legend.
- Before a new example or illustrative case, an intro beat so it isn't sprung mid-flow.
- A closing "why" scene may be purely illustrative: people, probes, sketched networks,
  no words except the scene tag.

## Pacing
- Err slow. `SPEED = 0.8` global; per-scene `RATE[i]` for dense scenes (on-screen
  length = `T[i] / (SPEED * RATE[i])`). `seg(u, a, b)` timings are in scene time, so
  rates stretch them for free.
- Each element gets appear → act → result slots; never several new things in the same
  second; hold each scene's final state ~1–2 s, longer after dense scenes, ~0.8 s before
  the loop fade.

## Transitions (the usual source of artifacts)
- Draw each scene at full strength, then fade the **finished frame** to white as one
  image. Never per-element alpha for scene fades (leaves ghost text).
- Sequential only: old scene fully out, then new scene in. No cross-fading two layouts.
- Clean loop: last scene fades fully to white before scene 1 fades in.
- Deterministic randomness only (seeded by frame/time): frames render in parallel.

## Verify before reporting
1. `--test-frames`; view every changed scene mid-way and at its end, plus a mid-fade
   frame and the loop seam. Look for overlap, ghosting, clipping, missing glyphs, text
   too small, empty areas, implausible geometry. Fix and re-check.
2. Full render; report duration, size, CRF. Extract 3–4 frames from the mp4 to confirm.
3. If timing/scene count changed: update page captions, `.vcap`, `aria-label`s, and the
   docstring on every page that embeds the video (grep the media filename).

## Quick Index (skip reading full 410–1033-line scripts)

### 10-script matrix
| Script (~lines) | `media/` outputs | Default CRF | Scenes & render fn | CLI & stills dir | Inputs / gotchas |
|---|---|---|---|---|---|
| `liver_anim.py` (1033) | `liver{.mp4,-poster.webp}` | env `24` | 7 (`1 · the lab`..`7 · dataset`), `T/SPEED/RATE`, `Cv`, `frame(t, speed=True)` | `--test-frames` → `/tmp/liver-viz/out` | reads `animations/assets/liver-lab-photo.webp` |
| `liver_simple_anim.py` (628) | `liver-simple{.mp4,-poster.webp}` | env `23` | 3 (`1 · the problem`/`2 · the solution`/`3 · the impact`), `Cv`, `frame(t)` | `--test-frames` → `/tmp/liver-simple-viz/out` | reads `liver-lab-photo.webp` |
| `hri_anim.py` (834) | `hri-explainer{.mp4,-poster.webp}` | env `26` | 6 (`1 · the task`..`6 · real robot`), `TS/SPEED/RATE`, `Cv`, `frame(t)` | `--test-frames` → `/tmp/hri-viz/out` | reads `animations/assets/hri-footage.mp4` + RViz `cubes.webm` from `$HRI_REPO` (`/tmp/hri-viz/repo`) |
| `hri_simple_anim.py` (652) | `hri-simple{.mp4,-poster.webp}` | env `25` | 3 (`1 · the problem`/`2 · the solution`/`3 · real proof`), `Cv`, `frame(t)` | `--test-frames` → `/tmp/hri-simple-viz/out` | reads `hri-footage.mp4` |
| `ad_thesis_anim.py` (692) | **GOTCHA** writes `/tmp/ad-viz/out/ad-thesis{.mp4,-poster.webp}` | `--crf 27` | 6 (`scene1`..`scene6`), `DUR/SPEED`, matplotlib `Ctx`/`View`, `draw(c,k,tl)`/`render(c,T)` | `--work /tmp/ad-viz --site . --test` or `--poster-only` (**NOT `--test-frames`**) | copy outputs to `media/` manually; caches `/tmp/ad-viz/cache.npz`; set `MPLCONFIGDIR=/tmp/mpl` |
| `ad_thesis_simple_anim.py` (786) | `ad-thesis-simple{.mp4,-poster.webp}` | `--crf` / env `23` | 3 (`1 · the problem`/`2 · the solution`/`3 · the impact`), `Cv`, `render_frame(t_global)` | `--test-frames` → `/tmp/ad-simple-viz/out` | reads `/tmp/ad-viz/cache.npz` |
| `recurrsens_anim.py` (678) | `recurrsens{.mp4,-poster.webp}` | env `21` | 5 (`1 · input`..`5 · before / after`), `T1..T5/SPEED`, `Cv`, `frame(t)` | `--test-frames` → `/tmp/recurr-viz/out` | reads `animations/assets/recurrsens-gradcam.webp`; needs `librosa` + `matplotlib` |
| `recurrsens_simple_anim.py` (573) | `recurrsens-simple{.mp4,-poster.webp}` | env `23` | 3 (`1 · the problem`/`2 · the solution`/`3 · the proof`), `Cv`, `frame(t)` | `--test-frames` → `/tmp/recurrsens-simple-viz/out` | reads `recurrsens-gradcam.webp` |
| `face_anim.py` (724) | `face{.mp4,-poster.webp}` | env `24` | 9 (`1 · input`..`9 · result`), `T/SPEED/RATE`, `Cv`, `frame(t, speed=True)` | `--test-frames` → `/tmp/face-viz/out` (`--prep <src>`) | reads `animations/assets/face-*.webp` |
| `face_simple_anim.py` (410) | `face-simple{.mp4,-poster.webp}` | env `24` | 3 (`1 · the problem`/`2 · the solution`/`3 · the result`), `Cv`, `frame(t)` | `--test-frames` → `/tmp/face-simple-viz/out` | reads `animations/assets/face-*.webp` |

### Fast inspection recipes
- Locate scenes/timing before slicing:
  `git grep -nE "^(class |def (scene|frame|render|main)|T\s*=|TS\s*=|DUR\s*=|RATE\s*=|SPEED\s*=|POSTER_T\s*=)" -- animations/<script>.py`
- Video size/duration/frames without `ffprobe` (absent):
  `/tmp/recurr-viz/venv/bin/python -c "import imageio_ffmpeg, os; p='media/<name>.mp4'; n,s=imageio_ffmpeg.count_frames_and_secs(p); print(p, f'{os.path.getsize(p)/1e6:.2f}MB', f'{s:.2f}s', f'{n}f')"`
