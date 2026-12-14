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
                      The same file holds the detail sheets <dialog class="sheet" id="d-…">
                      (d-ultrasound, d-safety, d-thesis, d-recurrsens, d-face), opened by
                      "Details →" or the #d-… hash; close/Esc/Back returns to the same spot.
                      There are no subpages.
work/index.html       meta-refresh redirect to / (keeps old links alive)
projects.html         meta-refresh redirect to / (keeps old links alive)
assets/work.css       design tokens + all layout (rows, dialog, KPIs, bars, tabs, mode bar)
assets/work.js        stage() canvas helper, schematics (sync/brain), bars, video[data-inview]
                      controls, figure[data-modes] toggle, tabs, dialogs + hash routing,
                      visitor bar, and cookieless session telemetry
tools/bump-assets.sh  rewrites the ?v=<hash> on work.css/work.js in index.html (run before committing asset changes)
animations/*.py       10 renderers (detailed <name>_anim.py + simplified <name>_simple_anim.py)
                      → media/*.mp4 + *-poster.webp (liver, hri, ad_thesis, recurrsens, face)
animations/assets/    source material: liver-lab-photo.webp (unretouched), hri-footage.mp4
                      (real demo), recurrsens-gradcam.webp, face-*.webp (report figures)
docs/                 project PDFs: liver-report, hri-report, hri-poster, ad-thesis, face-paper
media/                rendered videos/posters + cv.pdf
fonts/                self-hosted DM Sans (variable) + DM Mono 400/500 woff2
CNAME .nojekyll       custom domain; do not touch
```
Project → media: liver → `liver[-simple].mp4` · safety → `hri-explainer.mp4`/`hri-simple.mp4` ·
Alzheimer's → `ad-thesis[-simple].mp4` · RecurrSens → `recurrsens[-simple].mp4` · face → `face[-simple].mp4`.

Relative paths: `media/…`, `assets/…`, `docs/…`.

## Token & search discipline (follow always)
- Prefer built-in Grep/Glob or `git grep -In -- <paths>` (`.rgignore` filters binaries and `__pycache__`; `rg` is not installed).
- **Never read full files** (`work.js` ~700L, `work.css` ~320L, `animations/*.py` 410–1033L, HTML 110–232L): check the Quick Index in `.claude/rules/{design,animation}.md` first, `git grep -n` the anchor/symbol, then read only 30–100-line slices.
- **Never open binaries** (`.mp4`, `.pdf`, `.woff2`, `.pyc`; blocked in `.claude/settings.json`). Video size/duration: `ls -lh` + `imageio_ffmpeg.count_frames_and_secs(path)` (there is **no `ffprobe`**).
- Copy is duplicated within `index.html` (row + dialog + `data-simple`/`data-detailed` attrs): `git grep -n "<phrase>" -- "*.html"` once and edit every hit in one pass.
- Animation checks: render `--test-frames` (`--test` for `ad_thesis_anim.py`) stills and view only changed scenes downscaled (≤ 640 px). Run full renders in the background once stills pass. Browser checks: `deviceScaleFactor: 1`, cropped.
- Scope git commands (`git status -sb -- <paths>`, `git diff -- <paths>`); never dump diffs of `media/` or `docs/`; don't re-read files just edited; don't read past transcripts.

## WSL2 tool availability (don't waste turns probing)
- **Absent from PATH**: `rg`, `node`, `npm`, `npx`, `ffmpeg`, `ffprobe`, `pdffonts`, `pdftoppm`, `pdfinfo`, `gs`, `mutool`, `chromium`, `google-chrome`, `playwright`.
- **System**: `git`, `grep`, `curl`, `ss`, `python3` (stdlib only — no third-party packages).
- **Animation venv** (`/tmp/recurr-viz/venv/bin/python`): `numpy`, `scipy`, `PIL`, `cv2`, `imageio`, `imageio_ffmpeg` (`ffmpeg` via `get_ffmpeg_exe()`, **no `ffprobe`**), `fontTools`, `brotli`, `matplotlib` (set `MPLCONFIGDIR=/tmp/mpl`), `nibabel`, `nilearn`, `librosa`, `soundfile`. Runs all 10 animation scripts. (`pypdf`, `playwright`, `weasyprint` are NOT installed in system `python3` or `/tmp/recurr-viz/venv`.)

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
