# yassinelakhal.tech — portfolio of Fraj Yassine Lakhal

Static HTML/CSS/JS site on GitHub Pages (no build step, no framework, no package.json).
Audience: hiring managers for **robotics** and **clinical ML** roles. Every project has a
looping, programmatically rendered explainer video.

This file is shared by Claude (`.claude/CLAUDE.md`) and Gemini (`.gemini` → `.claude`,
`GEMINI.md` → this file). The repo is **public and served as-is** (dotfiles included):
never write hostnames, emails, keys or other private details into any file here.

## Read only what the task needs
| Task touches | Read first |
|---|---|
| any `.html` / `assets/` | `.claude/rules/design.md` |
| page copy, numbers, captions | `.claude/rules/content.md` |
| `animations/` or `media/` | `.claude/rules/animation.md` |
| preview, commit, push, deploy | `.claude/rules/workflow.md` |

Claude loads these automatically by path; other models: open the matching file yourself.
For a brand-new explainer use the `/animate` skill (`.claude/skills/animate/SKILL.md`).

## Structure
```
index.html            HOME = all 5 projects as a zigzag of <article class="row">:
                      .flip swaps sides, .ml = blue accent. Groups in this order:
                      Robotics (01 liver, 02 safety) · Clinical ML (03 alzheimers,
                      04 recurrsens) · Computer vision (05 face). footer#contact has the
                      click-to-reveal email (never in page source) + LinkedIn/GitHub.
robotics/index.html   role page: hero + tiles + <dialog class="sheet" id="d-…"> details
ml/index.html         role page (body.ml, blue accent), same pattern. Tile href="#x"
                      opens dialog #d-x; hash is deep-linkable, Esc/Back closes.
vision/index.html     role page (computer vision), same pattern
work/index.html       meta-refresh redirect to / (keeps old links alive)
projects.html         meta-refresh redirect to / (keeps old links alive)
assets/work.css       design tokens + all layout (tiles, rows, dialog, KPIs, bars)
assets/work.js        stage() canvas helper, schematics (sync / brain via
                      canvas[data-schematic]), bar grow-in, video[data-inview] autoplay,
                      dialogs + hash routing; respects prefers-reduced-motion
animations/*.py       renderers → media/*.mp4 + *-poster.webp (liver, hri, ad_thesis,
                      recurrsens, face). Docstring = setup + "real vs illustrative".
animations/assets/    source material: liver-lab-photo.webp (real lab photo, shown
                      unretouched), hri-footage.mp4 (real demo), recurrsens-gradcam.webp,
                      face-*.webp (real report figures, imported by face_anim.py --prep)
media/                rendered videos + posters only
fonts/                self-hosted DM Sans (variable) + DM Mono 400/500 woff2
CNAME .nojekyll       custom domain; do not touch
```
Project → media: liver → `liver.mp4` · safety shield → `hri-explainer.mp4` ·
Alzheimer's → `ad-thesis.mp4` · RecurrSens → `recurrsens.mp4` · 3D face → `face.mp4`.

Relative paths: root pages use `media/…`, `assets/…`; subfolder pages use `../media/…`.

## Token discipline (follow always)
- Never open binaries (`.mp4`, `.webp`, `.woff2`). Size/duration: `ls -l`, or
  `ffprobe` from imageio-ffmpeg (see animation rules).
- Big files: `animations/*.py` are 700–1100 lines. `grep -n` for
  `def sceneN`, `T = `, `RATE = `, an id or a phrase, then read only that range.
- Copy is duplicated across `index.html` and `robotics|ml|vision/index.html` (tile + dialog).
  `grep -rn "<phrase>" --include=*.html .` once, then change every hit in
  one pass (sed or a short script), instead of reading each page.
- To check an animation, render `--test-frames` stills and view only the scenes you
  changed, downscaled (e.g. 640 px wide). Full renders take minutes: run them in the
  background, once, after the stills are right.
- Screenshots for your own checks: deviceScaleFactor 1, crop to the element.
- Don't re-read files you just edited; don't dump `git diff` of `media/`.
- Don't read past session transcripts; everything durable is in these rules.

## How the user works
- Short imperative requests, often several fixes in one message, sometimes with a
  screenshot. Do every item; list each as done / not done in the reply.
- "/plan" or "plan first" → write a thorough, file-and-line-specific plan, change nothing.
- Often asks to "spawn N Sonnet medium agents": write self-contained briefs (files each
  agent may touch, files it must not, no commits, facts + sources, verification steps,
  report format), run them in parallel, then **verify their output yourself** before
  reporting. Agents get disjoint files (e.g. one animation script, one for HTML).
- "push" usually means: make it live on yassinelakhal.tech (commit + push to `main`).
  If it could mean the tailnet preview instead, the preview already reflects edits.
- Keep the established style unless explicitly asked to change it.

## Open work (as of 2026-12-12)
Uncommitted in the tree: liver scene 8 "why" (wordless), scene 6 at rate 0.75, and the
goal-focused liver copy in index/robotics/projects. Requested but not done yet for the
liver animation: microphone/audio stream (`rear_mic_recorder` package in the ROS repo)
as an input in every scene incl. scene 1 arrow + label; scene 3 tf labels overlap; scene 4
audio panel right of the B-mode (doctor's voice) and robot reach within joint limits;
scene 8 as two stacked scenarios (probe guides a trainee / autonomous scan).
Update or delete this section when that work lands.
