"""Simplified 3D face reconstruction explainer -> media/face-simple.mp4 + media/face-simple-poster.webp

Reproduce (from the repo root)
------------------------------
    python3 -m venv /tmp/recurr-viz/venv
    /tmp/recurr-viz/venv/bin/pip install numpy scipy pillow opencv-python-headless \\
        imageio imageio-ffmpeg fonttools brotli
    /tmp/recurr-viz/venv/bin/python animations/face_simple_anim.py           # env CRF=24 default
    (--test-frames writes PNG stills to /tmp/face-simple-viz/out instead)

Project: github.com/fyassine/3d-face-reconstruction (TUM 3D Scanning & Motion
Capture, winter 24/25; Leo Keber, Neli Shahapuni, Fraj Yassine Lakhal). Both people
shown agreed to appear.

What is real vs. illustrative
-----------------------------
REAL (all 3 scenes): every face image is real pipeline output from the team's report
(animations/assets/face-*.webp): colour frame, raw back-projected 3D depth scan,
Basel Face Model rendered in MeshLab after alignment / geometry fit / texture mapping
(same camera, so stages wipe cleanly into each other), and the final textured 3D
meshes overlaid onto both subjects' real frames. The MeshLab background gradient is
keyed out; nothing inside the faces is edited.

ILLUSTRATIVE: the left-to-right and top-to-bottom wipe animations between stages.
"""
import argparse
import os
import subprocess
import tempfile
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ASSETS = os.path.join(ROOT, 'animations', 'assets')
W, H, FPS, S = 1280, 960, 30, 2

WHITE = (255, 255, 255)
PAPER = (251, 250, 247)
INK = (17, 17, 17)
MUTED = (116, 114, 108)
RULE = (217, 214, 206)
ACC = (43, 75, 255)

# ------------------------------------------------------------------ timing
#       1: the problem   2: the solution   3: the result
T = [3.8, 4.6, 4.4]
B = [0.0]
for _dur in T:
    B.append(B[-1] + _dur)
TOTAL = B[-1]      # 12.8 s
FADE = 0.40        # full-frame fade-to-white at scene start and end


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def appear(u, t0, d=0.45):
    return seg(u, t0, t0 + d)


# ------------------------------------------------------------------ fonts
FONT_FILES = None
_fc = {}


def _fonts():
    d = tempfile.mkdtemp(prefix='fonts-simple-')
    from fontTools import ttLib
    out = {}
    for key, n in [('mono', 'dm-mono-latin-400-normal'), ('sans', 'dm-sans-latin-wght-normal')]:
        f = ttLib.TTFont(os.path.join(ROOT, 'fonts', n + '.woff2'))
        f.flavor = None
        p = os.path.join(d, n + '.ttf')
        f.save(p)
        out[key] = p
    return out


def font(kind, size):
    global FONT_FILES
    if FONT_FILES is None:
        FONT_FILES = _fonts()
    k = (kind, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONT_FILES[kind], int(size * S))
    return _fc[k]


# ------------------------------------------------------------------ assets
def _load(name):
    return Image.open(os.path.join(ASSETS, name + '.webp')).convert('RGB')


def key_meshlab(im):
    """Alpha-key the MeshLab vertical gradient: a pixel is background when it matches
    the left-edge colour of its row and is connected to the border."""
    a = np.asarray(im).astype(int)
    bg = np.abs(a - a[:, 2:3, :]).max(-1) <= 10
    lab, _ = nd.label(bg)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    face = nd.binary_fill_holes(~np.isin(lab, list(border)))
    face = nd.binary_erosion(nd.binary_opening(face, iterations=2), iterations=1)
    al = (nd.gaussian_filter(face.astype(float), 0.7) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a.astype(np.uint8), al]), 'RGBA'), face


A = {}


def load_assets():
    if A:
        return
    for k in ['input', 'backprojection', 'overlay-texture', 'input-2', 'overlay-texture-2']:
        A[k] = _load('face-' + k)
    for k in ['procrustes', 'dense-geometry', 'texture']:
        A['mesh-' + k], A['mask-' + k] = key_meshlab(_load('face-mesh-' + k))


# ------------------------------------------------------------------ canvas
class Cv:
    def __init__(self):
        self.im = Image.new('RGBA', (W * S, H * S), WHITE + (255,))
        self.d = ImageDraw.Draw(self.im, 'RGBA')

    @staticmethod
    def c(col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a)))),)

    def line(self, pts, col=INK, w=2, a=1.0):
        if a <= 0.01:
            return
        self.d.line([(x * S, y * S) for x, y in pts], fill=self.c(col, a),
                    width=max(1, int(w * S)), joint='curve')

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0):
        if a <= 0.01:
            return
        self.d.rectangle(
            [x * S, y * S, (x + w) * S, (y + h) * S],
            fill=self.c(fill, a) if fill else None,
            outline=self.c(outline, a) if outline else None,
            width=int(lw * S),
        )

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if a <= 0.01:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def tlen(self, s, kind='mono', size=28):
        return font(kind, size).getlength(s) / S

    def image(self, im, x, y, w, h, a=1.0, frame=True):
        """Paste RGB or RGBA image scaled to w x h; optional thin RULE frame."""
        if a <= 0.01:
            return
        im = im.convert('RGBA').resize((int(round(w * S)), int(round(h * S))), Image.LANCZOS)
        if a < 1:
            al = np.asarray(im)[..., 3].astype(float) * a
            im.putalpha(Image.fromarray(al.astype(np.uint8)))
        self.im.alpha_composite(im, (int(round(x * S)), int(round(y * S))))
        if frame:
            self.rect(x - 1, y - 1, w + 2, h + 2, outline=RULE, lw=1.5, a=a)

    def tag(self, s):
        w = self.tlen(s, size=30)
        self.rect(40, 36, w + 28, 52, outline=RULE, fill=PAPER, lw=2)
        self.text(54, 62, s, size=30, col=INK, anchor='lm')

    def note(self, s):
        self.text(W - 40, 62, s, size=28, col=MUTED, anchor='rm')

    def caption(self, s, size=33):
        self.text(W / 2, 886, s, 'sans', size, INK, anchor='mm')

    def arrow(self, x0, y0, x1, y1, col=MUTED, a=1.0, w=3):
        if a <= 0.01:
            return
        self.line([(x0, y0), (x1, y1)], col, w, a)
        v = np.array([x1 - x0, y1 - y0], float)
        v /= np.hypot(*v)
        n = np.array([-v[1], v[0]])
        p = np.array([x1, y1], float)
        self.d.polygon(
            [tuple(p * S), tuple((p - 16 * v + 8 * n) * S), tuple((p - 16 * v - 8 * n) * S)],
            fill=self.c(col, a),
        )

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


def wipe(im_a, im_b, p):
    """Left fraction p shows im_b, the rest im_a (same size, RGBA)."""
    if p <= 0:
        return im_a
    if p >= 1:
        return im_b
    out = im_a.copy()
    x = int(round(im_a.size[0] * p))
    if x > 0:
        out.paste(im_b.crop((0, 0, x, im_b.size[1])), (0, 0))
    return out


def wipe_line(cv, x, y, w, h, p, mask=None):
    """Accent sweep line at fraction p, clipped to the mask's rows when given."""
    if not 0 < p < 1:
        return
    xx = x + w * p
    y0, y1 = y, y + h
    if mask is not None:
        col = min(mask.shape[1] - 1, int(mask.shape[1] * p))
        rows = np.nonzero(mask[:, col])[0]
        if len(rows):
            y0 = y + rows.min() * h / mask.shape[0] - 14
            y1 = y + rows.max() * h / mask.shape[0] + 14
    cv.line([(xx, y0), (xx, y1)], ACC, 3)


# ------------------------------------------------------------------ scenes
def scene1(cv, u):
    cv.tag('1 · the problem')
    cv.note('real outputs')

    pw, ph = 464, 580
    gap = 112
    x1 = (W - (2 * pw + gap)) / 2
    x2 = x1 + pw + gap
    y = 198

    # Left: camera photo
    cv.text(x1 + pw / 2, 160, 'Camera photo', size=28, col=INK, anchor='mm')
    cv.image(A['input'], x1, y, pw, ph)

    # Arrow between photo and bumpy 3D scan
    cv.arrow(x1 + pw + 22, y + ph / 2, x2 - 22, y + ph / 2, col=MUTED, a=appear(u, 0.50, 0.35))

    # Right: bumpy, incomplete 3D scan sweeping top-to-bottom
    cv.text(x2 + pw / 2, 160, 'Bumpy, incomplete 3D scan', size=28, col=INK, anchor='mm')
    cv.rect(x2, y, pw, ph, outline=None, fill=PAPER)
    p = seg(u, 0.65, 1.95)
    if p > 0:
        bp = A['backprojection']
        h_px = int(round(bp.size[1] * p))
        if h_px > 0:
            cv.image(bp.crop((0, 0, bp.size[0], h_px)), x2, y, pw, ph * h_px / bp.size[1], frame=False)
        if p < 1:
            cv.line([(x2 - 6, y + ph * p), (x2 + pw + 6, y + ph * p)], ACC, 3)
    cv.rect(x2 - 1, y - 1, pw + 2, ph + 2, outline=RULE, lw=1.5)

    cv.caption("Everyday 3D cameras capture bumpy, hole-filled scans of a person's face.", size=30)


def scene2(cv, u):
    cv.tag('2 · the solution')
    cv.note('real outputs')

    p1 = seg(u, 0.90, 2.00)
    p2 = seg(u, 2.35, 3.45)
    cur = 0 if p1 < 0.35 else (1 if p2 < 0.35 else 2)

    # 3-step indicator centered above the face
    steps = ['Rough 3D head', 'Clean 3D shape', 'Lifelike 3D face']
    pad_x = 20
    sep_w = 40
    widths = [cv.tlen(s, size=28) + 2 * pad_x for s in steps]
    total_w = sum(widths) + 2 * sep_w
    sx = (W - total_w) / 2
    sy = 148
    for i, (label, bw) in enumerate(zip(steps, widths)):
        active = i == cur
        done = i < cur
        border = ACC if active else RULE
        col = ACC if active else (INK if done else MUTED)
        cv.rect(sx, sy - 24, bw, 48, outline=border, fill=PAPER, lw=2.5 if active else 1.5)
        cv.text(sx + bw / 2, sy, label, size=28, col=col, anchor='mm')
        sx += bw
        if i < 2:
            cv.text(sx + sep_w / 2, sy, '·', size=28, col=MUTED, anchor='mm')
            sx += sep_w

    # Centered large 3D face wiping from rough head to clean shape to lifelike face
    sc = 1.15
    w, h = 410 * sc, 515 * sc
    x = (W - w) / 2
    y = 205

    im = wipe(A['mesh-procrustes'], A['mesh-dense-geometry'], p1)
    if p2 > 0:
        im = wipe(im, A['mesh-texture'], p2)
    cv.image(im, x, y, w, h, frame=False)
    wipe_line(cv, x, y, w, h, p1, A['mask-dense-geometry'])
    wipe_line(cv, x, y, w, h, p2, A['mask-texture'])

    cv.caption("Our software reshapes a 3D face model to match the person's exact look and expression.", size=28)


ROW_CROP = [(110, 110, 470, 560), (130, 150, 450, 550)]


def scene3(cv, u):
    cv.tag('3 · the result')
    cv.note('real outputs')

    pw, ph = 464, 580
    gap = 72
    x0 = (W - (2 * pw + gap)) / 2
    y = 198

    panels = [
        ('Person 1', 'input', 'overlay-texture', ROW_CROP[0], seg(u, 0.80, 2.05)),
        ('Person 2', 'input-2', 'overlay-texture-2', ROW_CROP[1], seg(u, 1.25, 2.50)),
    ]
    for i, (label, ki, kt, crop, p) in enumerate(panels):
        xx = x0 + i * (pw + gap)
        cv.text(xx + pw / 2, 160, label, size=28, col=INK, anchor='mm')
        base = A[ki].crop(crop).convert('RGBA')
        over = A[kt].crop(crop).convert('RGBA')
        cv.image(wipe(base, over, p), xx, y, pw, ph)
        if 0 < p < 1:
            cv.line([(xx + pw * p, y), (xx + pw * p, y + ph)], ACC, 3)

    cv.caption('Lifelike 3D faces ready for digital avatars, tracking, or animation.', size=31)


SCENES = [scene1, scene2, scene3]


def frame(t):
    load_assets()
    t = t % TOTAL
    for i, fn in enumerate(SCENES):
        if B[i] <= t < B[i + 1]:
            u = t - B[i]
            dur = T[i]
            a = min(ease(u / FADE), ease((dur - u) / FADE))
            cv = Cv()
            fn(cv, u)
            img = cv.out()
            if a < 1:
                img = Image.blend(Image.new('RGB', img.size, WHITE), img, a)
            return img


def at(i, u):
    return B[i] + u


def _worker(i):
    return frame(i / FPS).tobytes()


# Poster: Scene 2 mid-second-wipe (half clean 3D shape, half lifelike 3D face)
POSTER_T = at(1, 2.90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()

    outdir = '/tmp/face-simple-viz/out'
    os.makedirs(outdir, exist_ok=True)
    if args.test_frames:
        for i in range(len(SCENES)):
            for name, u in [('early', 0.8), ('mid', T[i] * 0.52), ('end', T[i] - FADE - 0.15)]:
                frame(at(i, u)).save(f'{outdir}/s{i + 1}_{name}.png')
        frame(at(0, 0.2)).save(f'{outdir}/fade_in.png')
        frame(at(len(SCENES) - 1, T[-1] - 0.15)).save(f'{outdir}/fade_loop.png')
        frame(POSTER_T).save(f'{outdir}/poster_preview.png')
        print('scene lengths', T, 'total', round(TOTAL, 2))
        return

    import imageio_ffmpeg
    n = int(round(TOTAL * FPS))
    mp4 = os.path.join(ROOT, 'media', 'face-simple.mp4')
    crf = os.environ.get('CRF', '24')
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
        '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', crf,
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool() as pool:
        for b in pool.imap(_worker, range(n), chunksize=4):
            p.stdin.write(b)
    p.stdin.close()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg exited with {p.returncode}')

    poster = os.path.join(ROOT, 'media', 'face-simple-poster.webp')
    frame(POSTER_T).save(poster, quality=80, method=6)
    print('wrote', mp4, f'{os.path.getsize(mp4) / 1e6:.2f} MB', round(n / FPS, 2), 's', f'CRF={crf}')
    print('wrote', poster, f'{os.path.getsize(poster) / 1e3:.1f} KB')


if __name__ == '__main__':
    main()
