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
| `--accent` | `#ff4f1a` robotics/default, `#2b4bff` ML (`body.ml` or `.row.ml`) | one flat accent per context |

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
Serve the repo (see workflow rules), then a short Playwright script: load the page at
390×844 and 1440×900, no console errors, no 404s, videos reach readyState ≥ 2 when
scrolled into view, dialogs open from tiles and by hash. Screenshots at
deviceScaleFactor 1 for your own check.
