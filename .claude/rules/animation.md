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
/tmp/recurr-viz/venv/bin/python animations/<name>_anim.py --test-frames   # stills → /tmp/<name>-viz/out
/tmp/recurr-viz/venv/bin/python animations/<name>_anim.py                 # mp4 + poster (minutes; background)
CRF=26 …                                                                  # shrink if too big
```
If the venv is missing, recreate it from the script's docstring (numpy scipy pillow
opencv-python-headless imageio imageio-ffmpeg fonttools brotli [+ matplotlib nibabel
nilearn for ad_thesis]). System python has none of these. ffmpeg/ffprobe come from
`imageio_ffmpeg.get_ffmpeg_exe()`. Extra stills: import the module and call
`frame(B[i] + t, speed=False).save(...)` for the exact moments you need.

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
