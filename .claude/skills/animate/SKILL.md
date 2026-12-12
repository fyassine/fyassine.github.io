---
name: animate
description: Create or rework a looping explainer animation (mp4 + poster) for a project on this site and wire it into the pages. Use when asked to animate a project, add scenes, or brief agents to build an animation.
---
# Build a project explainer animation

Follow `.claude/rules/animation.md` (format, style, pacing, transitions, verification)
and `.claude/rules/content.md` (facts, honesty). This file is the procedure.

## 1. Gather (cheaply)
- Project facts: `content.md`, then the project's repo (`git clone --depth 1
  https://github.com/fyassine/<repo> /tmp/<name>-viz/repo`): README, figures, notebooks,
  sample data, real topic/frame names, real numbers. Reuse its graphics; don't redraw
  what exists.
- Infrastructure: copy from the closest existing script (`animations/liver_anim.py` or
  `recurrsens_anim.py`): Cv canvas class (rect/line/text/tag/note/arrow/image), font
  loading, `ease/seg/mix`, `T`/`RATE`/`SPEED`/`B`, `SCENES`, whole-frame fades,
  multiprocessing render, ffmpeg pipe, `--test-frames`, poster export. Read it by
  ranges (`grep -n "^def \|^class \|^[A-Z_]* = "` first).

## 2. Storyboard before code
Write a numbered scene list: tag label, what moves, caption (one line), real vs
illustrative, duration. Typical arc (6–8 scenes, 45–80 s on screen):
`1 · real scene/input` → `2 · sensors/signal` → `3 · calibration/transform` →
`4 · process in action` → `5 · core mechanism (slow, detailed)` → `6 · output/file` →
`7 · result/dataset/explanation` → `8 · why` (wordless, illustrative).
If the user asked for "/plan", stop here and present it.

## 3. Build → stills → fix loop
Implement scene by scene; `--test-frames`; view changed stills downscaled; fix overlap,
clipping, ghosting, glyphs, geometry, pacing. Only then do the full render (background).

## 4. Wire into the site
`grep -rn "<name>" --include=*.html .` and update every embed: `<video … data-inview>`
(see design rules), `aria-label`, ≤ 2-sentence caption, `.vcap`, real/illustrative chip.
Verify pages per design rules.

## 5. Delegating to agents (when the user asks)
One agent per animation (or per animation vs. HTML). Each brief must be standalone:
goal + audience; exact files it may edit and must not touch; "do not commit"; the facts
and repo paths above; which existing script to copy and the style rules (paste the key
bullets of animation.md); the storyboard; the verify loop; final report format (scene
list, duration, size/CRF, poster time, real vs illustrative, suggested aria-label and
caption, open issues). After they finish, view their stills/frames yourself before
reporting to the user.
