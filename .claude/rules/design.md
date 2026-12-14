---
paths:
  - "**/*.html"
  - "assets/**"
---
# Design rules (site)

Style: **Swiss / editorial minimalism**, professional, "not AI slop". When asked for a
content or layout change, keep the existing style exactly; restyle only when asked.

## Tokens (assets/work.css `:root`, reuse — never hard-code new colours)
| token | value | use |
|---|---|---|
| `--bg` | `#f4f3ef` | page background |
| `--paper` | `#fbfaf7` | tags, sheets |
| `--well` | `#e9e7e1` | media boxes |
| `--ink` | `#111111` | headings, buttons |
| `--text` | `#2c2c2a` | body |
| `--muted` | `#74726c` | metadata |
| `--rule` | `#d9d6ce` | 1 px rules |
| `--accent` | `#ff4f1a` robotics/default, `#2b4bff` ML (`body.ml` or `.row.ml`), `#0a7d5c` computer vision (`.vision`) | one flat accent per context |

Fonts: DM Sans (text, 600 for headings, tight negative tracking) and DM Mono
(metadata: year, lab, stack, tags, buttons, nav). Self-hosted only, no Google Fonts/CDNs.

## Do
- Visible grid, 1 px `--rule` lines, square corners, generous whitespace, `--pad`.
- Overview = scannable in seconds: media + title + one-line hook + one headline number +
  year/lab in mono. Long text (Problem / Approach / Outcome, KPIs, stack, charts,
  Code/Poster buttons) lives in the click-to-open `<dialog class="sheet">`.
- Hover: media scales ~1.035, accent underline grows under the title.
- Videos: `<video src poster width="1280" height="960" muted loop playsinline
  preload="none" data-inview aria-label="Animation: …">`. work.js plays them in view.
  Descriptive `aria-label` that matches what the animation now shows.
- Figure captions under videos: ≤ 2 sentences, plus a mono `.vcap` line like
  `lab → calibration → sync → MCAP → why` · `real photo · illustrative views`.
- Mobile first-class: check 390×844 and 1440×900; no horizontal overflow, captions
  stack ≤ 640 px, tags never collide with the video's own scene tags.
- New behaviour goes in `assets/work.js` (vanilla JS, IIFE, no libraries); new styles in
  `assets/work.css`. Respect `prefers-reduced-motion`; animate only while visible.
- Each page keeps its own `<title>`, meta description and canonical URL.

## Don't
- Gradients, glows, drop shadows, blurred blobs, particle/network backgrounds, emoji,
  rounded "cards", gradient headline text, eyebrow dots, stat banners like "<10 s …".
- Frameworks, build tools, external JS/CSS, trackers.
- Text-heavy overviews. Putting the email address in HTML source.
- Characters the fonts lack (check arrows and symbols actually render).

## Verify a page change
Serve the repo (see workflow rules), then verify in a real browser (load at 390×844 and
1440×900, no console errors, no 404s, videos reach `readyState >= 2` when scrolled into
view, dialogs open from tiles and by hash; screenshots at `deviceScaleFactor: 1`).
Note: `playwright` and `chromium` are **not** installed in WSL2 system `python3` or
`/tmp/recurr-viz/venv` (don't waste turns probing them there).

## Quick Index (skip reading full HTML/CSS/JS)

### Pages & anchors (`git grep -n` before slicing)
| File | ~Lines | Anchors / sections |
|---|---|---|
| `index.html` | 232 | hero + CV download (`cv_download`) → `#work` tabs (`#robotics`, `#ml`, `#vision`) → rows `#ultrasound` (`liver[-simple].mp4`, `docs/liver-report.pdf`), `#safety` (`.flip`, `hri-explainer.mp4`/`hri-simple.mp4`, `docs/hri-{report,poster}.pdf`), `#alzheimers` (`.ml`, `ad-thesis[-simple].mp4`, `docs/ad-thesis.pdf`), `#recurrsens` (`.flip.ml`, `recurrsens[-simple].mp4`), `#face` (`face[-simple].mp4`, `docs/face-paper.pdf`) → `.visitor-bar` → `footer#contact` (`#email` click-to-reveal inline `<script>` at bottom; never put email in HTML) |
| `robotics/index.html` | 186 | tiles `#ultrasound`, `#safety` → `<dialog>` `#d-ultrasound`, `#d-safety` (+ inline redirect `#face` → `../vision/#face`) |
| `ml/index.html` | 183 | `body.ml`; tiles `#recurrsens`, **`#thesis`** (**gotcha**: uses `#thesis`/`#d-thesis`, NOT `#alzheimers`) → `<dialog>` `#d-recurrsens`, `#d-thesis` |
| `vision/index.html` | 110 | tile `#face` → `<dialog>` `#d-face` |
| `work/index.html`, `projects.html` | 10 | meta-refresh redirects to `/` |

### Simplified / detailed toggle contract
- `<figure class="fig white" data-modes …>` holds `data-{simple,detailed}-{src,poster,aria,cap,note}`.
- Paired `.lede[data-simple][data-detailed]` swaps text; `.mode-bar` slider uses `0` = simplified, `1` = detailed (default `1`).

### `assets/work.css` (~317 lines) section map
- `:root` (L5), `body.ml` (L19) · `/* ---------- top bar ---------- */` (L32) · `/* ---------- hero ---------- */` (L39) · `/* ---------- project tiles ---------- */` (L54) · `/* ---------- detail sheet ---------- */` & `.mode-bar` (L90–178) · `/* latency pipeline */` (L179) · `/* bar chart */` (L191) · `/* ---------- responsive ---------- */` (L205) · `/* ---------- all work: zigzag rows ---------- */`, `.tabs`, `.vid-controls`, `.visitor-bar` (L239–317).

### `assets/work.js` (~698 lines) symbol map
- `hexRgb`/`rgba`/`rng`/`stage(canvas, draw)` (L6–38): canvas DPR + visibility RAF loop
- `sync(canvas)` (L40) / `brain(canvas)` (L88): `canvas[data-schematic]` renderers
- `.bars` grow-in (L126): `[data-v]` bar widths
- `videoKey`/`syncBtn`/`syncSpeed` (L136–259): `video[data-inview]` autoplay + play/pause/speed controls
- `figure[data-modes]` / `apply(mode, userTriggered)` (L260–338): simplified/detailed slider + hint
- `[role="tab"]` (L339–380): area tabs + hash routing
- `dialog.sheet` / `route()` (L381–414): modal sheets + hash deep-linking
- `.visitor-bar` / `ssGet`/`lsGet` helpers (L415–440): visitor context role bar
- `pulse()` (L441–698): cookieless session telemetry (`data-track`, `buildVideoSeconds`, `calcScrollPct`, `recordDialog`, `deriveClickKey`, `flush`; respects `?me`, `yl_ignore`, `navigator.webdriver`)
