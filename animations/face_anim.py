"""3D face reconstruction explainer -> media/face.mp4 + media/face-poster.webp

Reproduce (from the repo root)
------------------------------
    python3 -m venv /tmp/recurr-viz/venv
    /tmp/recurr-viz/venv/bin/pip install numpy scipy pillow opencv-python-headless \\
        imageio imageio-ffmpeg fonttools brotli
    /tmp/recurr-viz/venv/bin/python animations/face_anim.py           # env CRF=24 default
    (--test-frames writes PNG stills to /tmp/face-viz/out instead)

One-time asset import (already done; the results are in animations/assets/face-*.webp):
    animations/face_anim.py --prep <unzipped report source>/Ressources
copies the team's report figures as unretouched crops. ffmpeg comes bundled with
imageio-ffmpeg. Fonts are read from fonts/*.woff2.

Project: github.com/fyassine/3d-face-reconstruction (TUM 3D Scanning & Motion
Capture, winter 24/25; Leo Keber, Neli Shahapuni, Fraj Yassine Lakhal). Both people
shown agreed to appear.

What is real vs. illustrative
-----------------------------
REAL (scenes 1-9): every face image is real pipeline output from the team's report:
RealSense D415 colour frame, back-projected depth, the dlib 68-point detection, the
Basel Face Model rendered in MeshLab after Procrustes / sparse / dense (geometry) /
dense (albedo + light) / texture mapping (one camera, so the stages are wiped into
each other), the geometric (0-5 mm) and photometric (0-1 px) error grid, and the model
rendered back onto the input frames. The MeshLab background gradient is keyed out;
nothing inside the faces is edited. Dense cost values are read off the repo's
optimization_cost_visualization.png (5 blocks of 3 Levenberg-Marquardt steps,
3292 -> 276.42). Landmark use follows the code: indices 18..67 (50 of 68) feed
Procrustes and the sparse fit (BaselFaceModel.cpp, Optimizer.cpp). Parameter counts
(199 shape, 100 expression, 199 albedo, 27 SH lighting) come from Optimizer.cpp.

ILLUSTRATIVE: the motion of the Procrustes alignment (start pose is invented, the end
pose is the real render), the camera icon, the sampled-vertex / outlier dots in scene
6, the wipe progress, and scene 10 (re-enactment / dubbing, the motivation in the
report; wordless).
"""
import sys, os, tempfile, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ASSETS = os.path.join(ROOT, 'animations', 'assets')
W, H, FPS, S = 1280, 960, 30, 2
INK, MUTED, RULE, PAPER, ACC = (17, 17, 17), (116, 114, 108), (217, 214, 206), (251, 250, 247), (43, 75, 255)
RED = (255, 79, 26)
WHITE = (255, 255, 255)

# ------------------------------------------------------------------ prep (one-time)
MESH_CROP = (150, 215, 560, 730)          # same camera for all five MeshLab renders
PREP = [  # (source png, asset name, crop or None, lossless)
    ('Input.png', 'face-input', None, False),
    ('Backprojection00.png', 'face-backprojection', None, False),
    ('output_corrected.png', 'face-landmarks', None, True),
    ('MeanModel03.png', 'face-mesh-procrustes', MESH_CROP, True),
    ('Sparse02.png', 'face-mesh-sparse', MESH_CROP, True),
    ('DenseWithoutColor01.png', 'face-mesh-dense-geometry', MESH_CROP, True),
    ('Dense04.png', 'face-mesh-dense-color', MESH_CROP, True),
    ('TextureMap05.png', 'face-mesh-texture', MESH_CROP, True),
    ('ErrorTerms.png', 'face-error-grid', None, True),
    ('Dense.png', 'face-overlay-dense', None, False),
    ('TextureMap.png', 'face-overlay-texture', None, False),
    ('SourceNeli.png', 'face-input-2', None, False),
    ('DenseFace.png', 'face-overlay-dense-2', None, False),
    ('TextureMapNeli.png', 'face-overlay-texture-2', None, False),
]


def prep(src):
    for f, name, crop, lossless in PREP:
        out = os.path.join(ASSETS, name + '.webp')
        if os.path.exists(out):
            print('exists, kept', out)
            continue
        im = Image.open(os.path.join(src, f)).convert('RGB')
        if crop:
            im = im.crop(crop)
        if lossless:
            im.save(out, lossless=True, method=6)
        else:
            im.save(out, quality=92, method=6)
        print('wrote', out, os.path.getsize(out))


# ------------------------------------------------------------------ timing
#           1    2    3    4    5    6    7    8    9    10
T = [4.6, 5.2, 6.4, 6.6, 5.2, 8.6, 7.0, 7.0, 6.6, 5.8]     # scene time (s)
RATE = [1, 1, 1, 0.9, 1, 0.85, 1, 0.9, 1, 1]
SPEED = 0.8
LEN = [t / (SPEED * r) for t, r in zip(T, RATE)]           # on-screen seconds
B = [0.0]
for l in LEN:
    B.append(B[-1] + l)
TOTAL = B[-1]
FADE = 0.45                                                # scene time


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def _fonts():
    d = tempfile.mkdtemp(prefix='fonts-')
    from fontTools import ttLib
    out = {}
    for key, n in [('mono', 'dm-mono-latin-500-normal'), ('sans', 'dm-sans-latin-wght-normal')]:
        f = ttLib.TTFont(os.path.join(ROOT, 'fonts', n + '.woff2'))
        f.flavor = None
        p = os.path.join(d, n + '.ttf')
        f.save(p)
        out[key] = p
    return out


FONT_FILES = None
_fc = {}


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
    lab, n = nd.label(bg)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    face = nd.binary_fill_holes(~np.isin(lab, list(border)))
    face = nd.binary_erosion(nd.binary_opening(face, iterations=2), iterations=1)
    al = (nd.gaussian_filter(face.astype(float), 0.7) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([a.astype(np.uint8), al]), 'RGBA'), face


A = {}
DOTS = {}


def load_assets():
    if A:
        return
    for k in ['input', 'backprojection', 'landmarks', 'error-grid', 'overlay-dense', 'overlay-texture',
              'input-2', 'overlay-dense-2', 'overlay-texture-2']:
        A[k] = _load('face-' + k)
    for k in ['procrustes', 'sparse', 'dense-geometry', 'dense-color', 'texture']:
        A['mesh-' + k], A['mask-' + k] = key_meshlab(_load('face-mesh-' + k))
    # landmark dots: the exact colours dlib's drawing used (FacialLandmarks.h)
    import cv2
    a = np.asarray(A['landmarks']).astype(int)
    groups = [('jaw', (255, 0, 0)), ('brows', (255, 255, 0)), ('nose', (0, 0, 255)),
              ('eyes', (0, 255, 255)), ('mouth', (0, 255, 0))]
    allm = np.zeros(a.shape[:2], bool)
    for g, c in groups:
        m = np.abs(a - np.array(c)).max(-1) < 90
        m = nd.binary_opening(m, iterations=1)
        DOTS[g] = nd.binary_dilation(m, iterations=1)
        allm |= DOTS[g]
    # dlib index 17 (first eyebrow point, leftmost in the image) is also unused (code uses 18..67)
    lab, n = nd.label(DOTS['brows'])
    cms = nd.center_of_mass(DOTS['brows'], lab, range(1, n + 1))
    first = 1 + int(np.argmin([c[1] for c in cms]))
    DOTS['brow17'] = lab == first
    DOTS['brows'] = DOTS['brows'] & ~DOTS['brow17']
    base = cv2.inpaint(np.asarray(A['landmarks']), nd.binary_dilation(allm, iterations=2).astype(np.uint8) * 255, 4, cv2.INPAINT_TELEA)
    A['landmarks-base'] = Image.fromarray(base)
    ys, xs = np.nonzero(allm)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 40
    DOTS['box'] = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    DOTS['colors'] = dict(groups)


# dense cost per LM step, read off optimization_cost_visualization.png (last value from its label)
COST = [3292, 2771, 1757, 695, 695, 623, 485, 338, 338, 328, 310, 287, 287, 287, 282, 280, 280, 280, 280, 276.42]


# ------------------------------------------------------------------ canvas
class Cv:
    def __init__(self):
        self.im = Image.new('RGBA', (W * S, H * S), WHITE + (255,))
        self.d = ImageDraw.Draw(self.im, 'RGBA')

    @staticmethod
    def c(col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a)))),)

    def line(self, p, col=INK, w=2, a=1.0):
        if a <= 0.01:
            return
        self.d.line([(x * S, y * S) for x, y in p], fill=self.c(col, a), width=max(1, int(w * S)), joint='curve')

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0):
        if a <= 0.01:
            return
        self.d.rectangle([x * S, y * S, (x + w) * S, (y + h) * S], fill=self.c(fill, a) if fill else None,
                         outline=self.c(outline, a) if outline else None, width=int(lw * S))

    def circle(self, x, y, r, outline=INK, fill=None, lw=2, a=1.0):
        if a <= 0.01:
            return
        self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=self.c(fill, a) if fill else None,
                       outline=self.c(outline, a) if outline else None, width=int(lw * S))

    def ellipse(self, x, y, rx, ry, outline=INK, lw=2, a=1.0, fill=None):
        if a <= 0.01:
            return
        self.d.ellipse([(x - rx) * S, (y - ry) * S, (x + rx) * S, (y + ry) * S], outline=self.c(outline, a),
                       fill=self.c(fill, a) if fill else None, width=int(lw * S))

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if a <= 0.01:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def tlen(self, s, kind='mono', size=28):
        return font(kind, size).getlength(s) / S

    def vtext(self, x, y, s, size=26, col=MUTED, a=1.0):
        f = font('mono', size)
        l, t, r, b = f.getbbox(s)
        tmp = Image.new('L', (r - l + 4, b - t + 4), 0)
        ImageDraw.Draw(tmp).text((2 - l, 2 - t), s, font=f, fill=int(255 * a))
        tmp = tmp.rotate(90, expand=True)
        self.im.paste(Image.new('RGBA', tmp.size, tuple(col[:3]) + (255,)),
                      (int(x * S - tmp.size[0] / 2), int(y * S - tmp.size[1] / 2)), tmp)

    def image(self, im, x, y, w, h, a=1.0, frame=True):
        """paste RGB or RGBA image scaled to w x h; optional 1px RULE frame"""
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
        self.rect(40, 36, w + 28, 50, outline=RULE, fill=PAPER, lw=2)
        self.text(54, 61, s, size=30, anchor='lm')

    def note(self, s):
        self.text(W - 40, 61, s, size=26, col=MUTED, anchor='rm')

    def caption(self, s, a=1.0):
        self.text(W / 2, 895, s, 'sans', 34, INK, a, anchor='mm')

    def chip(self, x, y, s, col=INK, a=1.0, border=RULE, size=26, anchor='l'):
        w = self.tlen(s, size=size) + 24
        if anchor == 'm':
            x -= w / 2
        self.rect(x, y - 21, w, 42, outline=border, fill=PAPER, lw=2, a=a)
        self.text(x + 12, y, s, size=size, col=col, a=a, anchor='lm')
        return w

    def arrow(self, x0, y0, x1, y1, col=MUTED, a=1.0, w=3):
        if a <= 0.01:
            return
        self.line([(x0, y0), (x1, y1)], col, w, a)
        v = np.array([x1 - x0, y1 - y0], float)
        v /= np.hypot(*v)
        n = np.array([-v[1], v[0]])
        p = np.array([x1, y1], float)
        self.d.polygon([tuple(p * S), tuple((p - 16 * v + 8 * n) * S), tuple((p - 16 * v - 8 * n) * S)], fill=self.c(col, a))

    def letter(self, x, y, ch, a=1.0):
        self.circle(x, y, 20, outline=INK, fill=PAPER, lw=2, a=a)
        self.text(x, y + 1, ch, size=26, a=a, anchor='mm')

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


def wipe(im_a, im_b, p):
    """left fraction p shows im_b, the rest im_a (same size, RGBA)"""
    if p <= 0:
        return im_a
    if p >= 1:
        return im_b
    out = im_a.copy()
    x = int(round(im_a.size[0] * p))
    out.paste(im_b.crop((0, 0, x, im_b.size[1])), (0, 0))
    return out


def wipe_line(cv, x, y, w, h, p, mask=None):
    """accent sweep line at fraction p, clipped to the mask's rows when given"""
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


def appear(u, t0, d=0.5):
    return seg(u, t0, t0 + d)


# ------------------------------------------------------------------ scenes
def scene1(cv, u):
    cv.tag('1 · input')
    cv.note('real frame')
    cv.image(A['input'], 100, 130, 544, 680)
    # camera (icon)
    a = appear(u, 0.3, 0.6)
    cx, cy = 760, 190
    cv.rect(cx, cy, 400, 92, outline=INK, lw=3, a=a)
    for k, r in [(60, 20), (150, 14), (250, 14), (340, 24)]:
        cv.circle(cx + k, cy + 46, r, outline=INK, lw=3, a=a)
    cv.text(cx + 200, cy + 126, 'Intel RealSense D415', size=28, a=a, anchor='mm')
    for i, (s, col) in enumerate([('color', INK), ('depth', ACC), ('intrinsics', MUTED)]):
        t0 = 1.1 + 0.5 * i
        y = 430 + 84 * i
        aa = appear(u, t0)
        cv.chip(800, y, s, col=col, a=aa, border=col if col != MUTED else RULE)
        cv.arrow(790, y, 664, y, col=col if col != MUTED else MUTED, a=appear(u, t0 + 0.25))
    cv.text(800, 690, 'read from a .bag file', size=26, col=MUTED, a=appear(u, 2.8))
    cv.caption('A RealSense D415 records colour and depth of a face.', appear(u, 0.4))


BP_W, BP_H = 512, 640


def scene2(cv, u):
    cv.tag('2 · depth')
    cv.note('real output')
    cv.text(90, 168, 'color', size=26, col=MUTED)
    cv.image(A['input'], 90, 210, 360, 450)
    cv.arrow(470, 435, 560, 435, a=appear(u, 0.4))
    x, y = 600, 150
    cv.text(x, 108, 'depth, back-projected to 3D', size=26, col=MUTED, a=appear(u, 0.4))
    p = seg(u, 0.6, 2.4)
    if p > 0:
        bp = A['backprojection']
        h = int(round(bp.size[1] * p))
        if h > 0:
            cv.image(bp.crop((0, 0, bp.size[0], h)), x, y, BP_W, BP_H * h / bp.size[1], frame=False)
        if p < 1:
            cv.line([(x - 6, y + BP_H * p), (x + BP_W + 6, y + BP_H * p)], ACC, 3)
    cv.rect(x - 1, y - 1, BP_W + 2, BP_H + 2, outline=RULE, lw=1.5)
    # callouts (positions in the 736x920 source)
    sx, sy = BP_W / 736, BP_H / 920
    pts = [('A', 650, 420), ('B', 300, 130), ('C', 45, 330)]
    for i, (ch, px, py) in enumerate(pts):
        cv.letter(x + px * sx, y + py * sy, ch, a=appear(u, 2.7 + 0.45 * i, 0.35))
    for i, s in enumerate(['A  holes', 'B  stair-step depth', 'C  background mixed in']):
        cv.text(90, 700 + 42 * i, s, size=26, col=INK, a=appear(u, 2.7 + 0.45 * i, 0.35))
    cv.caption('Back-projected depth is noisy and full of holes.', appear(u, 0.4))


def dots_layer(scale_box, size, groups_alpha, base=None):
    """RGBA crop of the landmark image (box) with per-group dot alpha; base = photo or None"""
    x0, y0, x1, y1 = scale_box
    if base is not None:
        out = base.crop(scale_box).convert('RGBA')
    else:
        out = Image.new('RGBA', (x1 - x0, y1 - y0), PAPER + (255,))
    arr = np.asarray(out).astype(float)
    for g, a in groups_alpha.items():
        if a <= 0:
            continue
        m = DOTS[g][y0:y1, x0:x1]
        col = DOTS['colors']['brows' if g == 'brow17' else g]
        if base is None:   # on paper: slightly darker so yellow/cyan read on white
            col = tuple(int(v * 0.85) for v in col)
        arr[m, :3] = arr[m, :3] * (1 - a) + np.array(col) * a
    return Image.fromarray(arr.astype(np.uint8), 'RGBA').resize(size, Image.LANCZOS)


GROUP_N = [('jaw', 17), ('brows', 10), ('nose', 9), ('eyes', 12), ('mouth', 20)]


def scene3(cv, u):
    cv.tag('3 · landmarks')
    cv.note('real output')
    box = DOTS['box']
    # full frame left, with the zoom box
    fx, fy, fs = 70, 160, 400
    cv.image(A['landmarks-base'], fx, fy, fs, fs)
    k = fs / A['landmarks'].size[0]
    cv.rect(fx + box[0] * k, fy + box[1] * k, (box[2] - box[0]) * k, (box[3] - box[1]) * k, outline=ACC, lw=2)
    cv.line([(fx + box[2] * k, fy + box[1] * k), (620, 130)], ACC, 1.5, 0.6)
    cv.line([(fx + box[2] * k, fy + box[3] * k), (620, 690)], ACC, 1.5, 0.6)
    ga = {}
    drop = seg(u, 4.2, 4.9)
    for i, (g, n) in enumerate(GROUP_N):
        ga[g] = appear(u, 0.6 + 0.55 * i, 0.4)
    ga['brow17'] = ga['brows']
    ga['jaw'] *= 1 - 0.75 * drop
    ga['brow17'] *= 1 - 0.75 * drop
    cv.image(dots_layer(box, (560 * S, 560 * S), ga, base=A['landmarks-base']), 620, 130, 560, 560)
    # legend
    x = 70
    for i, (g, n) in enumerate(GROUP_N):
        a = appear(u, 0.6 + 0.55 * i, 0.4)
        col = tuple(int(v * 0.85) for v in DOTS['colors'][g])
        dim = 1 - 0.6 * drop if g == 'jaw' else 1
        yl = 600 + 40 * i
        cv.circle(x + 8, yl, 8, outline=None, fill=col, a=a * dim)
        s = f'{g:<6}{n:>3}'
        cv.text(x + 26, yl, s, size=26, col=INK, a=a * dim, anchor='lm')
        if g == 'jaw':
            cv.line([(x - 4, yl + 2), (x + 34 + cv.tlen(s, size=26), yl + 2)], RED, 3, drop)
    cv.text(620, 735, '68 found', size=30, a=appear(u, 3.4) * (1 - seg(u, 4.2, 4.55)))
    cv.text(620, 735, '50 used', size=30, col=ACC, a=seg(u, 4.55, 4.9))
    cv.text(620, 780, '17 jaw + 1 brow point dropped', size=26, col=MUTED, a=drop)
    cv.caption('dlib finds 68 landmarks; the unreliable jaw is dropped, 50 are kept.', appear(u, 0.4))


def scene4(cv, u):
    cv.tag('4 · Procrustes')
    cv.note('real render · motion illustrative')
    box = DOTS['box']
    ga = {g: 1.0 for g, _ in GROUP_N}
    ga['jaw'] = 0.0
    ga['brow17'] = 0.0
    cv.text(80, 150, 'landmarks, lifted to 3D', size=26, col=MUTED)
    cv.image(dots_layer(box, (420 * S, 420 * S), ga), 80, 180, 420, 420)
    cv.arrow(520, 390, 600, 390, a=appear(u, 0.3))
    # target outline (final, real pose) and moving mean face
    mx, my, sc = 650, 130, 1.2
    mw, mh = 410 * sc, 515 * sc
    mask = A['mask-procrustes']
    edge = mask ^ nd.binary_erosion(mask, iterations=3)
    ol = np.zeros(mask.shape + (4,), np.uint8)
    ol[edge] = ACC + (150,)
    cv.image(Image.fromarray(ol, 'RGBA'), mx, my, mw, mh, a=appear(u, 0.3), frame=False)
    r, s_, t_ = seg(u, 0.9, 2.1), seg(u, 2.3, 3.5), seg(u, 3.7, 4.9)
    ang = -24 * (1 - r)
    scl = 0.62 + 0.38 * s_
    dx, dy = -110 * (1 - t_), 95 * (1 - t_)
    mesh = A['mesh-procrustes'].resize((int(mw * S * scl), int(mh * S * scl)), Image.LANCZOS)
    mesh = mesh.rotate(ang, resample=Image.BICUBIC, expand=True)
    cx, cy = mx + mw / 2 + dx, my + mh / 2 + dy
    cv.im.alpha_composite(mesh, (int(cx * S - mesh.size[0] / 2), int(cy * S - mesh.size[1] / 2)))
    cxp = 80
    for i, (s, k) in enumerate([('R rotate', r), ('s scale', s_), ('t shift', t_)]):
        col = ACC if 0 < k < 1 else (INK if k >= 1 else MUTED)
        cxp += 14 + cv.chip(cxp, 690, s, col=col, border=ACC if 0 < k < 1 else RULE, a=appear(u, 0.6))
    cv.text(80, 760, 'one rigid transform from the 50 pairs', size=26, col=MUTED, a=appear(u, 0.6))
    cv.caption('Rotate, scale and shift the average face onto the landmarks.', appear(u, 0.4))


def scene5(cv, u):
    cv.tag('5 · sparse fit')
    cv.note('real output')
    cv.text(90, 200, 'after Procrustes', size=26, col=MUTED)
    cv.image(A['mesh-procrustes'], 90, 230, 287, 360, frame=False)
    cv.arrow(410, 410, 500, 410, a=appear(u, 0.3))
    x, y, sc = 560, 130, 1.25
    w, h = 410 * sc, 515 * sc
    p = seg(u, 1.0, 3.2)
    cv.image(wipe(A['mesh-procrustes'], A['mesh-sparse'], p), x, y, w, h, frame=False)
    wipe_line(cv, x, y, w, h, p, A['mask-sparse'])
    cv.text(x + w / 2, y + h + 22, 'after sparse fit', size=26, col=MUTED, anchor='mt', a=seg(u, 3.0, 3.4))
    for i, s in enumerate(['50 landmarks', '199 shape', '100 expression']):
        cv.chip(90, 660 + 58 * i, s, col=ACC if i else INK, a=appear(u, 0.6 + 0.3 * i))
    cv.caption('Shape and expression bend the model toward the landmarks.', appear(u, 0.4))


def scene6(cv, u):
    cv.tag('6 · dense fit')
    cv.note('real output · sampling illustrative')
    # left: geometry
    x, y, sc = 60, 140, 1.05
    w, h = 410 * sc, 515 * sc
    prog = seg(u, 0.9, 6.6) * 19                       # step index along the curve
    k = int(prog)
    c = COST[min(19, k)] + (COST[min(19, k + 1)] - COST[min(19, k)]) * (prog - k)
    p = (COST[0] - c) / (COST[0] - COST[-1])
    cv.image(wipe(A['mesh-sparse'], A['mesh-dense-geometry'], p), x, y, w, h, frame=False)
    # sampled vertices: new random subset every block (illustrative)
    blk = min(4, int(prog / 4))
    if 0.9 < u < 6.9:
        m = A['mask-dense-geometry']
        ys, xs = np.nonzero(nd.binary_erosion(m, iterations=12))
        rs = np.random.RandomState(100 + blk)
        idx = rs.choice(len(xs), 120, replace=False)
        fa = min(seg(u, 0.9, 1.2), 1 - seg(u, 6.6, 6.9))
        for j, i in enumerate(idx):
            px, py = x + xs[i] * w / m.shape[1], y + ys[i] * h / m.shape[0]
            if j % 15 == 0:
                cv.line([(px - 6, py - 6), (px + 6, py + 6)], RED, 2.5, fa)
                cv.line([(px - 6, py + 6), (px + 6, py - 6)], RED, 2.5, fa)
            else:
                cv.circle(px, py, 3.5, outline=None, fill=ACC, a=fa * 0.9)
    lx = 60
    cv.circle(lx + 8, 715, 5, outline=None, fill=ACC, a=appear(u, 1.0))
    cv.text(lx + 22, 715, 'sampled vertex', size=26, a=appear(u, 1.0), anchor='lm')
    cv.line([(lx + 254, 709), (lx + 266, 721)], RED, 2.5, appear(u, 1.0))
    cv.line([(lx + 254, 721), (lx + 266, 709)], RED, 2.5, appear(u, 1.0))
    cv.text(lx + 278, 715, 'outlier', size=26, a=appear(u, 1.0), anchor='lm')
    for i, s in enumerate(['point-to-point', 'point-to-plane', 'colour']):
        cv.chip([60, 300, 540][i], 785, s, a=appear(u, 0.4 + 0.25 * i))
    # right: real cost curve
    px0, py0, pw, ph = 640, 150, 560, 460
    cv.line([(px0, py0), (px0, py0 + ph), (px0 + pw, py0 + ph)], INK, 2)
    for v in (0, 1000, 2000, 3000):
        yy = py0 + ph - ph * v / 3500
        cv.line([(px0 - 8, yy), (px0, yy)], MUTED, 2)
        cv.text(px0 - 14, yy, f'{v}', size=26, col=MUTED, anchor='rm')
        if v:
            cv.line([(px0 + 2, yy), (px0 + pw, yy)], RULE, 1)
    cv.vtext(px0 - 105, py0 + ph / 2, 'cost', size=26)

    def P(i, v):
        return px0 + 24 + (pw - 48) * i / 19, py0 + ph - ph * v / 3500
    for b in range(5):
        bx0, bx1 = P(4 * b, 0)[0], P(4 * b + 3, 0)[0]
        cv.text((bx0 + bx1) / 2, py0 + ph + 16, str(b + 1), size=26, col=MUTED, anchor='mt')
        if b:
            xx = (P(4 * b - 1, 0)[0] + bx0) / 2
            cv.line([(xx, py0 + 8), (xx, py0 + ph)], RULE, 1.5)
    cv.text(px0 + pw / 2, py0 + ph + 58, 'Ceres LM block (3 steps each)', size=26, col=MUTED, anchor='mt')
    n = int(prog) + 1 if u > 0.9 else 0
    for i in range(min(20, n)):
        if i and i % 4:
            cv.line([P(i - 1, COST[i - 1]), P(i, COST[i])], ACC, 3)
        cv.circle(*P(i, COST[i]), 6, outline=None, fill=ACC)
    if n < 20 and 0 < n:
        i = n
        f = prog - int(prog)
        if i % 4:
            a0, a1 = P(i - 1, COST[i - 1]), P(i, COST[i])
            cv.line([a0, (a0[0] + (a1[0] - a0[0]) * f, a0[1] + (a1[1] - a0[1]) * f)], ACC, 3)
    fa = seg(u, 6.7, 7.1)
    lp = P(19, COST[19])
    cv.text(lp[0], lp[1] - 22, '276.42', size=26, col=INK, a=fa, anchor='rb')
    cv.text(P(0, COST[0])[0] + 16, P(0, COST[0])[1], '3292', size=26, col=INK, a=appear(u, 1.0), anchor='lm')
    cv.caption('Every vertex is pulled onto the depth; cost falls block by block.', appear(u, 0.4))


def scene7(cv, u):
    cv.tag('7 · colour')
    cv.note('real output')
    x, y, sc = 110, 135, 1.25
    w, h = 410 * sc, 515 * sc
    p1, p2 = seg(u, 1.0, 2.6), seg(u, 3.9, 5.5)
    im = wipe(A['mesh-dense-geometry'], A['mesh-dense-color'], p1)
    if p2 > 0:
        im = wipe(im, A['mesh-texture'], p2)
    cv.image(im, x, y, w, h, frame=False)
    wipe_line(cv, x, y, w, h, p1, A['mask-dense-color'])
    wipe_line(cv, x, y, w, h, p2, A['mask-texture'])
    cur = 0 if p1 < 0.5 else (1 if p2 < 0.5 else 2)
    rows = [('mesh-dense-geometry', 'geometry', '199 shape · 100 expr.'),
            ('mesh-dense-color', 'albedo + light', '199 albedo · 27 SH'),
            ('mesh-texture', 'texture', 'pixels projected on')]
    for i, (k, s1, s2) in enumerate(rows):
        yy = 160 + 205 * i
        on = i == cur
        a = appear(u, 0.4 + 0.3 * i)
        cv.image(A[k], 720, yy, 136, 171, a=a * (1 if on else 0.45), frame=False)
        cv.rect(706, yy, 4, 171, outline=None, fill=ACC, a=a if on else 0)
        cv.text(876, yy + 62, s1, size=28, col=INK if on else MUTED, a=a, anchor='lm')
        cv.text(876, yy + 104, s2, size=26, col=MUTED, a=a, anchor='lm')
    cv.caption('Albedo and lighting are fitted, then the real texture is projected on.', appear(u, 0.4))


# ErrorTerms.png cells (825x473 source)
ERR_COLS = [(75, 246), (262, 433), (443, 614), (626, 797)]
ERR_GEO_Y, ERR_PHO_Y = (30, 232), (236, 408)
ERR_BAR = [(13, 84, 42, 188), (13, 267, 42, 376)]


def scene8(cv, u):
    cv.tag('8 · error')
    cv.note('real output')
    g = A['error-grid']
    sc = 1.26
    cw = (ERR_COLS[0][1] - ERR_COLS[0][0]) * sc
    gh = (ERR_GEO_Y[1] - ERR_GEO_Y[0]) * sc
    phh = (ERR_PHO_Y[1] - ERR_PHO_Y[0]) * sc
    x0, gap, y0 = 250, 26, 160
    y1 = y0 + gh + 18
    # row labels + real colour bars
    for (bx0, by0, bx1, by1), yy, hh, title, hi, lo in [(ERR_BAR[0], y0, gh, 'geometric', '5 mm', '0 mm'),
                                                         (ERR_BAR[1], y1, phh, 'photometric', '1 px', '0 px')]:
        cv.text(40, yy + 10, title, size=26, col=INK, anchor='la')
        bh = (by1 - by0) * sc
        cv.image(g.crop((bx0, by0, bx1, by1)), 60, yy + 56, (bx1 - bx0) * sc, bh, frame=False)
        cv.text(110, yy + 56, hi, size=26, col=MUTED, anchor='lt')
        cv.text(110, yy + 56 + bh, lo, size=26, col=MUTED, anchor='lb')
    names = ['Procrustes', 'sparse', 'dense', 'texture']
    for i, ((cx0, cx1), nm) in enumerate(zip(ERR_COLS, names)):
        a = appear(u, 0.5 + 0.9 * i, 0.45)
        xx = x0 + i * (cw + gap)
        cv.text(xx + cw / 2, 132, nm, size=26, col=INK, a=a, anchor='mm')
        if i:
            cv.text(xx - gap / 2, 132, '>', size=26, col=MUTED, a=a, anchor='mm')
        cv.image(g.crop((cx0, ERR_GEO_Y[0], cx1, ERR_GEO_Y[1])), xx, y0, cw, gh, a=a, frame=False)
        cv.image(g.crop((cx0, ERR_PHO_Y[0], cx1, ERR_PHO_Y[1])), xx, y1, cw, phh, a=a, frame=False)
    xs = x0 + 1 * (cw + gap)
    ca = appear(u, 4.6, 0.4)
    cv.letter(xs + cw * 0.14, y0 + gh * 0.80, 'A', a=ca)
    xd = x0 + 2 * (cw + gap)
    cv.letter(xd + cw * 0.86, y0 + gh * 0.30, 'B', a=appear(u, 5.1, 0.4))
    cv.text(250, 800, 'A  outer face off: no jaw landmarks    B  dense pulls it in',
            size=26, a=ca)
    cv.caption('Geometric and photometric error fall at every stage.', appear(u, 0.4))


ROW_CROP = [(110, 110, 470, 560), (130, 150, 450, 550)]   # same crop for the 3 images of a row


def scene9(cv, u):
    cv.tag('9 · result')
    cv.note('real output')
    rows = [('input', 'overlay-dense', 'overlay-texture'), ('input-2', 'overlay-dense-2', 'overlay-texture-2')]
    ph, gap = 345, 30
    for r, (ki, kd, kt) in enumerate(rows):
        cb = ROW_CROP[r]
        pw = ph * (cb[2] - cb[0]) / (cb[3] - cb[1])
        x0 = (W - 3 * pw - 2 * gap) / 2
        y = 140 + r * (ph + 20)
        base = A[ki].crop(cb).convert('RGBA')
        for c, (k, t0) in enumerate([(None, 0), (kd, 0.8), (kt, 2.6)]):
            xx = x0 + c * (pw + gap)
            if r == 0:
                cv.text(xx + pw / 2, 116, ['input frame', 'dense fit', 'texture mapped'][c], size=26,
                        col=MUTED, anchor='mm', a=appear(u, 0.3 + (t0 if c else 0)))
            if k is None:
                cv.image(base, xx, y, pw, ph)
            else:
                p = seg(u, t0 + 0.3 * r, t0 + 0.3 * r + 1.4)
                cv.image(wipe(base, A[k].crop(cb).convert('RGBA'), p), xx, y, pw, ph)
                if 0 < p < 1:
                    cv.line([(xx + pw * p, y), (xx + pw * p, y + ph)], ACC, 3)
    cv.caption('The fitted model, rendered back onto the video frame.', appear(u, 0.4))


def _face(cv, x, y, s, mouth, col=INK, hair=0, a=1.0):
    cv.ellipse(x, y, 82 * s, 104 * s, outline=col, lw=3, a=a)
    if hair == 1:
        cv.line([(x - 80 * s, y - 30 * s), (x - 60 * s, y - 92 * s), (x, y - 110 * s), (x + 60 * s, y - 92 * s), (x + 80 * s, y - 30 * s)], col, 3, a)
    if hair == 2:
        cv.line([(x - 84 * s, y + 40 * s), (x - 92 * s, y - 60 * s), (x - 40 * s, y - 112 * s), (x + 40 * s, y - 112 * s), (x + 92 * s, y - 60 * s), (x + 84 * s, y + 40 * s)], col, 3, a)
    for dx in (-30, 30):
        cv.circle(x + dx * s, y - 20 * s, 6 * s, outline=None, fill=col, a=a)
    cv.line([(x, y - 8 * s), (x - 8 * s, y + 18 * s), (x + 4 * s, y + 20 * s)], col, 2.5, a)
    cv.ellipse(x, y + 52 * s, 26 * s, max(2.5, 3 + 16 * mouth) * s, outline=col, lw=3, a=a)


def scene10(cv, u):
    cv.tag('10 · why')
    cv.note('illustrative')
    def m(t):
        return max(0.0, np.sin(t * 7.0)) * (0.5 + 0.5 * np.sin(t * 2.3))
    a1, a2, a3 = appear(u, 0.3), appear(u, 1.0), appear(u, 1.7)
    _face(cv, 210, 470, 1.6, m(u), INK, 1, a1)
    for k in range(3):     # speech arcs
        r = 46 + 30 * k
        cv.d.arc([(315 - r) * S, (553 - r) * S, (315 + r) * S, (553 + r) * S], -35, 35,
                 fill=cv.c(MUTED, a1 * (0.4 + 0.6 * m(u - 0.1 * k))), width=int(3 * S))
    cv.arrow(420, 470, 500, 470, a=a2)
    # fitted mesh (sketch)
    mx, my, rx, ry = 640, 470, 120, 160
    for k in range(1, 7):
        cv.ellipse(mx, my, rx * k / 6, ry, outline=ACC, lw=1.5, a=a2 * 0.7)
    for k in range(-5, 6):
        yy = my + ry * k / 6
        half = rx * np.sqrt(max(0, 1 - (k / 6) ** 2))
        cv.line([(mx - half, yy), (mx + half, yy)], ACC, 1.5, a2 * 0.7)
    mm = m(u - 0.18)
    cv.ellipse(mx, my + 80, 38, 4 + 24 * mm, outline=ACC, lw=3.5, a=a2, fill=PAPER)
    cv.arrow(780, 470, 860, 470, a=a3)
    # target on a screen
    sx, sy = 890, 270
    cv.rect(sx, sy, 330, 380, outline=INK, lw=3, a=a3)
    cv.line([(sx + 165, sy + 380), (sx + 165, sy + 430)], INK, 3, a3)
    cv.line([(sx + 100, sy + 430), (sx + 230, sy + 430)], INK, 3, a3)
    _face(cv, sx + 165, sy + 195, 1.35, m(u - 0.32), INK, 2, a3)


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8, scene9, scene10]


def frame(t, speed=True):
    """t = on-screen seconds (speed=True) or scene-time seconds from B (speed=False uses same)"""
    load_assets()
    t = t % TOTAL
    for i, fn in enumerate(SCENES):
        if B[i] <= t < B[i + 1]:
            u = (t - B[i]) * SPEED * RATE[i]
            dur = T[i]
            a = min(ease(u / FADE), ease((dur - u) / FADE))
            cv = Cv()
            fn(cv, u)
            img = cv.out()
            if a < 1:
                img = Image.blend(Image.new('RGB', img.size, WHITE), img, a)
            return img


def at(i, u):
    """on-screen time of scene i at scene time u"""
    return B[i] + u / (SPEED * RATE[i])


def _worker(i):
    return frame(i / FPS).tobytes()


POSTER = (6, 6.2)      # scene 7, texture finished


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    ap.add_argument('--prep', metavar='RESSOURCES_DIR')
    args = ap.parse_args()
    if args.prep:
        prep(args.prep)
        return
    outdir = '/tmp/face-viz/out'
    os.makedirs(outdir, exist_ok=True)
    if args.test_frames:
        for i in range(len(SCENES)):
            for name, u in [('mid', T[i] * 0.45), ('end', T[i] - FADE - 0.1)]:
                frame(at(i, u)).save(f'{outdir}/s{i + 1}_{name}.png')
        frame(at(0, 0.2)).save(f'{outdir}/fade.png')
        print('scene lengths', [round(l, 1) for l in LEN], 'total', round(TOTAL, 1))
        return
    import imageio_ffmpeg, subprocess
    from multiprocessing import Pool
    n = int(round(TOTAL * FPS))
    mp4 = os.path.join(ROOT, 'media', 'face.mp4')
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', os.environ.get('CRF', '24'), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool() as pool:
        for b in pool.imap(_worker, range(n), chunksize=4):
            p.stdin.write(b)
    p.stdin.close()
    p.wait()
    frame(at(*POSTER)).save(os.path.join(ROOT, 'media', 'face-poster.webp'), quality=80, method=6)
    print('wrote', mp4, os.path.getsize(mp4) / 1e6, 'MB', round(n / FPS, 1), 's')


if __name__ == '__main__':
    main()
