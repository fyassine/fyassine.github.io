# Workflow: preview, git, deploy

## Environment
- Work runs in **WSL on Windows**. Tailscale runs on the Windows host
  (`"/mnt/c/Program Files/Tailscale/tailscale.exe"`), not in WSL.
- Preview: `tailscale serve` maps **port 8443** of the machine's tailnet name to
  `127.0.0.1:8765`. Port 443 proxies another app (8796): never touch it.
- Start the preview only if nothing listens: `ss -ltn | grep -q 8765 ||
  (python3 -m http.server 8765 --bind 127.0.0.1 &)` from the repo root. Edits show up
  immediately; nothing to "push" for the preview. One page: `/`.
- The tailnet name does not resolve inside WSL; test it with
  `/mnt/c/Windows/System32/curl.exe`. Get the name from `tailscale.exe serve status`;
  never write it into the repo.
- Opening HTML via file:// breaks fonts; always use the server.

## Git and deploy
- Remote `git@github.com:fyassine/fyassine.github.io.git` — **SSH only**, never HTTPS.
- Commit author email must be the GitHub noreply address already in `git config
  user.email` (GitHub rejects pushes that expose the private address). Check before
  committing.
- Before committing any change to `assets/work.css` or `assets/work.js`, run
  `tools/bump-assets.sh` and commit `index.html` with it (Pages caches 10 min; the
  `?v=` hash forces fresh JS/CSS).
- Branch `main` is what GitHub Pages serves at https://yassinelakhal.tech (CNAME).
  Live ~30 s–2 min after push. Verify with `curl -s https://yassinelakhal.tech/<path> |
  grep <new text>`. If the user still sees old content it is cache (max-age 600):
  Safari hard reload is Cmd+Option+R.
- Commit messages: one imperative summary line describing the visible change.
- Commit media and the script that produced it together.
- Always scope `git status -sb -- <paths>` and `git diff -- <paths>` (never dump diffs over `media/` or `docs/`).
- Don't commit: `.claude/settings.local.json`, `__pycache__/`, scratch output, the
  user's untracked notes unless asked.

## Before saying "done"
- Page edits: served page checked (design rules → Verify). Animation edits: stills
  checked (animation rules → Verify).
- Reply with what changed, what was verified, what was not, and whether it is
  committed / pushed / live.
