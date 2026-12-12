"""Simplified, jargon-free explainer animation for Project 03: Early Alzheimer's Prediction.

Renders media/ad-thesis-simple.mp4 and media/ad-thesis-simple-poster.webp.

Reproduce (from the repo root)
------------------------------
    /tmp/ad-viz/venv/bin/python animations/ad_thesis_simple_anim.py --test-frames
    /tmp/ad-viz/venv/bin/python animations/ad_thesis_simple_anim.py        # CRF=23 default

Data sources & honesty (Real vs. Illustrative)
----------------------------------------------
REAL (public data, cached in /tmp/ad-viz/cache.npz; no patient / ADNI / DELCODE imaging):
  * MNI152 T1 template axial brain MRI slice & brain mask outline (2 mm, MNI/ICBM license).
  * Schaefer 2018 200-region cortical parcellation centroids & Yeo 7-network labels.
  * Public nilearn development fMRI sample (OpenNeuro ds000228, CC0) for real parcel coordinates
    and resting/task correlation structure.
  * Model-level thesis test metrics: 0.878 ROC-AUC, +0.21 over Brain-TokenGT baseline (0.667),
    14x fewer parameters. No per-patient risk score is ever shown.

ILLUSTRATIVE:
  * Scene 1 activity waves are smooth stylized BOLD-like curves synchronized for two linked
    regions and out-of-phase for an unlinked region to make temporal synchrony legible at
    thumbnail size.
  * Scene 2 subsamples ~20 representative Schaefer centroids and draws a clean sparse network
    for visual clarity.
  * Scene 3 progressive visit-to-visit weakening of key connections (warm red #ff4f1a) is
    illustrative of early default-mode disconnection across visits.
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter1d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2

WHITE = (255, 255, 255)
PAPER = (251, 250, 247)
WELL = (244, 242, 237)
INK = (17, 17, 17)
MUTED = (116, 114, 108)
LIGHT_MUTED = (176, 173, 166)
RULE = (217, 214, 206)
ACC = (43, 75, 255)       # ML blue accent
ACC_SOFT = (214, 222, 255)
RED = (255, 79, 26)       # #ff4f1a warm red, ONLY for weakening/declining links

# 4 scenes, ~15.2 s total
DUR = [3.6, 3.6, 4.2, 3.8]
B = [0.0]
for _d in DUR:
    B.append(B[-1] + _d)
TOTAL = B[-1]
FADE = 0.32               # sequential full-frame fade to/from white

# Most informative frame for poster: Scene 3 full reveal (3 visits side-by-side)
POSTER_T = B[2] + 3.45


def ease(x):
    x = min(1.0, max(0.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def lerp_col(c0, c1, t):
    t = min(1.0, max(0.0, float(t)))
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))


# ---------------------------------------------------------------------- fonts
def _load_fonts():
    d = tempfile.mkdtemp(prefix='ad-simple-fonts-')
    from fontTools import ttLib
    out = {}
    for key, name in [
        ('mono', 'dm-mono-latin-400-normal'),
        ('sans', 'dm-sans-latin-wght-normal'),
    ]:
        src = os.path.join(ROOT, 'fonts', name + '.woff2')
        f = ttLib.TTFont(src)
        f.flavor = None
        dst = os.path.join(d, name + '.ttf')
        f.save(dst)
        out[key] = dst
    return out


_FONT_PATHS = None
_FONT_CACHE = {}


def get_font(kind, size):
    global _FONT_PATHS
    if _FONT_PATHS is None:
        _FONT_PATHS = _load_fonts()
    k = (kind, size)
    if k not in _FONT_CACHE:
        _FONT_CACHE[k] = ImageFont.truetype(_FONT_PATHS[kind], int(round(size * S)))
    return _FONT_CACHE[k]


# ------------------------------------------------------------ brain data prep
def _extract_outline(mask2d):
    """Extract a smooth closed polyline around a 2D axial binary mask (nx, ny).
    Returns normalized points (u, v) in [-1, 1] with front (anterior) at v < 0 (top).
    """
    nx, ny = mask2d.shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    xs, ys = np.where(mask2d)
    # Center on mask centroid
    cx = float(xs.mean())
    cy = float(ys.mean())
    # Trace outer boundary by angular ray-cast from centroid
    n_ang = 180
    angles = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    radii = np.zeros(n_ang)
    dx = xs - cx
    dy = ys - cy
    ang_pts = np.arctan2(dy, dx) % (2 * np.pi)
    rad_pts = np.hypot(dx, dy)
    da = 2 * np.pi / n_ang
    for i, a in enumerate(angles):
        diff = np.abs(((ang_pts - a + np.pi) % (2 * np.pi)) - np.pi)
        sel = diff < da * 1.4
        radii[i] = rad_pts[sel].max() if sel.any() else 0.0
    # Smooth radii circularly
    radii = gaussian_filter1d(radii, sigma=2.2, mode='wrap')
    px = cx + radii * np.cos(angles)
    py = cy + radii * np.sin(angles)
    # Normalize to [-1, 1] using max span, flip y so anterior (larger y) is up (negative v)
    rx = max(px.max() - cx, cx - px.min())
    ry = max(py.max() - cy, cy - py.min())
    scale = max(rx, ry)
    u = (px - cx) / scale
    v = -(py - cy) / scale
    return np.stack([u, v], axis=1), (cx, cy, scale)


def load_brain_data(cache_path='/tmp/ad-viz/cache.npz'):
    """Load real MNI152 axial MRI slice, brain outline, and representative network nodes."""
    has_real = os.path.exists(cache_path)
    if has_real:
        d = np.load(cache_path, allow_pickle=True)
        t1 = d['T1']             # (99, 117, 95), x=L->R, y=P->A, z=I->S
        mask = d['mask']
        aff = d['tplaff']
        cuts = d['cuts']         # (200, 3) MNI mm
        nets = d['nets']
        R = d['R']

        # Axial slice at z = +22 mm (shows clear cortex, ventricles, front-back anatomy)
        iz = int(round((22.0 - aff[2, 3]) / aff[2, 2]))
        sl = t1[:, :, iz].astype(np.float32)
        msl = mask[:, :, iz]
        # Cleanly crop around brain mask with small margin
        xs, ys = np.where(msl)
        x0, x1 = max(0, xs.min() - 4), min(sl.shape[0], xs.max() + 5)
        y0, y1 = max(0, ys.min() - 4), min(sl.shape[1], ys.max() + 5)
        sl_crop = sl[x0:x1, y0:y1]
        msl_crop = msl[x0:x1, y0:y1]
        # Soft tissue normalization on white background (anterior at top -> transpose + flipud)
        vals = sl_crop[msl_crop]
        lo, hi = np.percentile(vals, [2, 99])
        norm = np.clip((sl_crop - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        # Editorial grayscale range [32..232] inside brain, pure white outside
        gray = np.full(sl_crop.shape, 255.0, dtype=np.float32)
        gray[msl_crop] = 38.0 + 190.0 * norm[msl_crop]
        # Subtle crisp 1-px edge border around brain slice
        border = binary_dilation(msl_crop, iterations=1) & (~msl_crop)
        gray[border] = 205.0
        # Orient: rows = anterior(top)->posterior(bottom), cols = left->right
        mri_u8 = np.flipud(gray.T).astype(np.uint8)
        mri_img = Image.fromarray(mri_u8, mode='L').convert('RGB')

        # Axial whole-brain outline from mask projection
        mproj = mask.any(axis=2)
        outline, (cx, cy, scale) = _extract_outline(mproj)

        # Select 20 clean, well-spaced real cortical centroids (8 DMN + 12 other)
        # Convert MNI mm -> voxel index in T1 -> normalized (u, v)
        inv_aff = np.linalg.inv(aff)
        vox = (cuts @ inv_aff[:3, :3].T) + inv_aff[:3, 3]
        uv_all = np.stack([(vox[:, 0] - cx) / scale, -(vox[:, 1] - cy) / scale], axis=1)

        # Pick 8 well-spaced Default Mode nodes (classic frontal, posterior, lateral parietal/temporal)
        dmn_idx = np.where(nets == 'Default')[0]
        # Seed with anterior frontal midline & posterior midline
        picked_dmn = []
        targets_dmn = [
            (-0.14, -0.72), (0.14, -0.70),   # left/right medial prefrontal
            (-0.12, 0.42), (0.12, 0.42),     # left/right PCC / precuneus
            (-0.56, 0.46), (0.56, 0.46),     # left/right angular gyrus / parietal
            (-0.62, -0.14), (0.62, -0.14),   # left/right lateral temporal/frontal
        ]
        for tu, tv in targets_dmn:
            best = min(
                (i for i in dmn_idx if i not in picked_dmn),
                key=lambda i: (uv_all[i, 0] - tu) ** 2 + (uv_all[i, 1] - tv) ** 2,
            )
            picked_dmn.append(int(best))

        # Pick 12 well-spaced background nodes from other networks
        other_idx = np.where(nets != 'Default')[0]
        targets_other = [
            (-0.46, -0.56), (0.46, -0.56),
            (-0.32, -0.26), (0.32, -0.26),
            (-0.70, 0.16), (0.70, 0.16),
            (-0.36, 0.08), (0.36, 0.08),
            (-0.36, 0.72), (0.36, 0.72),
            (-0.14, 0.84), (0.14, 0.84),
        ]
        picked_other = []
        for tu, tv in targets_other:
            best = min(
                (i for i in other_idx if i not in picked_other),
                key=lambda i: (uv_all[i, 0] - tu) ** 2 + (uv_all[i, 1] - tv) ** 2,
            )
            picked_other.append(int(best))

        nodes_idx = picked_dmn + picked_other
        nodes_uv = uv_all[nodes_idx].copy()
        # Keep nodes comfortably inside the outline (scale slightly by 0.90)
        nodes_uv *= 0.88
        is_core = np.array([True] * len(picked_dmn) + [False] * len(picked_other))

        # Build clean, readable edges:
        # Core edges (between the 8 DMN nodes): long-range anterior-posterior & cross-hemisphere
        core_edges = [
            (0, 1, 1.0), (2, 3, 1.0),
            (0, 2, 0.95), (1, 3, 0.95),
            (0, 4, 0.80), (1, 5, 0.80),
            (2, 4, 0.90), (3, 5, 0.90),
            (0, 6, 0.75), (1, 7, 0.75),
            (4, 6, 0.72), (5, 7, 0.72),
            (2, 5, 0.70), (3, 4, 0.70),
        ]
        # Background edges: nearest-neighbor sparse cortical links
        bg_edges = []
        for i in range(len(picked_dmn), len(nodes_idx)):
            dists = np.linalg.norm(nodes_uv - nodes_uv[i], axis=1)
            dists[i] = 999.0
            for j in np.argsort(dists)[:2]:
                e = (min(i, int(j)), max(i, int(j)))
                if e not in bg_edges and (e[0], e[1]) not in [(a, b) for a, b, _ in core_edges]:
                    bg_edges.append(e)

        # Scene 1 marker positions on the cropped MRI slice (fractional 0..1 of mri_img)
        # Region A (anterior frontal), Region B (posterior midline), Region C (left lateral)
        mri_markers = [
            ('A', 0.42, 0.24, ACC),
            ('B', 0.56, 0.71, ACC),
            ('C', 0.21, 0.51, MUTED),
        ]

        return dict(
            has_real=True,
            mri_img=mri_img,
            outline=outline,
            nodes_uv=nodes_uv,
            is_core=is_core,
            core_edges=core_edges,
            bg_edges=bg_edges,
            mri_markers=mri_markers,
        )

    # Fallback schematic outline if cache is absent
    ang = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rx = 0.78 * (1.0 + 0.08 * np.cos(2 * ang))
    ry = 0.96 * (1.0 - 0.05 * np.sin(ang))
    outline = np.stack([rx * np.cos(ang), ry * np.sin(ang)], axis=1)
    nodes_uv = np.array([
        (-0.14, -0.62), (0.14, -0.60), (-0.12, 0.36), (0.12, 0.36),
        (-0.48, 0.40), (0.48, 0.40), (-0.52, -0.12), (0.52, -0.12),
        (-0.40, -0.48), (0.40, -0.48), (-0.28, -0.22), (0.28, -0.22),
        (-0.58, 0.14), (0.58, 0.14), (-0.30, 0.08), (0.30, 0.08),
        (-0.30, 0.64), (0.30, 0.64), (-0.12, 0.74), (0.12, 0.74),
    ])
    is_core = np.array([True] * 8 + [False] * 12)
    core_edges = [
        (0, 1, 1.0), (2, 3, 1.0), (0, 2, 0.95), (1, 3, 0.95),
        (0, 4, 0.80), (1, 5, 0.80), (2, 4, 0.90), (3, 5, 0.90),
        (0, 6, 0.75), (1, 7, 0.75), (4, 6, 0.72), (5, 7, 0.72),
        (2, 5, 0.70), (3, 4, 0.70),
    ]
    bg_edges = [(8, 0), (9, 1), (10, 6), (11, 7), (12, 4), (13, 5), (14, 2), (15, 3), (16, 4), (17, 5), (18, 16), (19, 17)]
    mri_img = Image.new('RGB', (160, 200), PAPER)
    mri_markers = [('A', 0.42, 0.24, ACC), ('B', 0.56, 0.71, ACC), ('C', 0.21, 0.51, MUTED)]
    return dict(
        has_real=False, mri_img=mri_img, outline=outline, nodes_uv=nodes_uv,
        is_core=is_core, core_edges=core_edges, bg_edges=bg_edges, mri_markers=mri_markers,
    )


DATA = None


def get_data():
    global DATA
    if DATA is None:
        DATA = load_brain_data()
    return DATA


# --------------------------------------------------------------- canvas class
class Cv:
    def __init__(self):
        self.im = Image.new('RGBA', (W * S, H * S), WHITE + (255,))
        self.d = ImageDraw.Draw(self.im, 'RGBA')

    @staticmethod
    def _rgba(col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a)))),)

    def line(self, pts, col=INK, w=2.0, a=1.0):
        if a <= 0.01 or len(pts) < 2:
            return
        self.d.line([(x * S, y * S) for x, y in pts], fill=self._rgba(col, a), width=max(1, int(round(w * S))), joint='curve')

    def dashed_line(self, p0, p1, col=MUTED, w=2.0, dash=10.0, gap=8.0, a=1.0):
        if a <= 0.01:
            return
        x0, y0 = p0
        x1, y1 = p1
        dist = float(np.hypot(x1 - x0, y1 - y0))
        if dist < 1e-3:
            return
        ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash)
            self.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], col=col, w=w, a=a)
            pos += dash + gap

    def polygon(self, pts, fill=None, outline=None, lw=2.0, a=1.0):
        if a <= 0.01:
            return
        sp = [(x * S, y * S) for x, y in pts]
        if fill is not None:
            self.d.polygon(sp, fill=self._rgba(fill, a))
        if outline is not None:
            self.d.line(sp + [sp[0]], fill=self._rgba(outline, a), width=max(1, int(round(lw * S))), joint='curve')

    def rect(self, x, y, w, h, outline=None, fill=None, lw=2.0, a=1.0, r=0):
        if a <= 0.01:
            return
        box = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(
            fill=self._rgba(fill, a) if fill is not None else None,
            outline=self._rgba(outline, a) if outline is not None else None,
            width=max(1, int(round(lw * S))),
        )
        if r > 0:
            self.d.rounded_rectangle(box, radius=r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def circle(self, cx, cy, r, fill=None, outline=None, lw=2.0, a=1.0):
        if a <= 0.01 or r <= 0:
            return
        box = [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S]
        self.d.ellipse(
            box,
            fill=self._rgba(fill, a) if fill is not None else None,
            outline=self._rgba(outline, a) if outline is not None else None,
            width=max(1, int(round(lw * S))),
        )

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if a <= 0.01:
            return
        self.d.text((x * S, y * S), s, font=get_font(kind, size), fill=self._rgba(col, a), anchor=anchor)

    def text_w(self, s, kind='mono', size=28):
        return get_font(kind, size).getlength(s) / S

    def image(self, im, x, y, w, h, resample=Image.LANCZOS):
        resized = im.convert('RGB').resize((int(round(w * S)), int(round(h * S))), resample)
        self.im.paste(resized, (int(round(x * S)), int(round(y * S))))

    def tag(self, s):
        tw = self.text_w(s, 'mono', 30)
        self.rect(40, 36, tw + 30, 52, outline=RULE, fill=PAPER, lw=2)
        self.text(55, 62, s, kind='mono', size=30, col=INK, anchor='lm')

    def note(self, s):
        self.text(W - 40, 62, s, kind='mono', size=28, col=MUTED, anchor='rm')

    def caption(self, s, size=32):
        # Auto-shrink slightly only if needed to keep 56 px side margins
        while size > 28 and self.text_w(s, 'sans', size) > W - 112:
            size -= 1
        self.text(W / 2, 886, s, kind='sans', size=size, col=INK, anchor='mm')

    def arrow_head(self, x0, y0, x1, y1, col=MUTED, w=3.0, head=14.0, a=1.0):
        if a <= 0.01:
            return
        self.line([(x0, y0), (x1, y1)], col=col, w=w, a=a)
        vx, vy = x1 - x0, y1 - y0
        ln = float(np.hypot(vx, vy))
        if ln < 1e-3:
            return
        vx, vy = vx / ln, vy / ln
        nx, ny = -vy, vx
        pts = [
            (x1 * S, y1 * S),
            ((x1 - head * vx + head * 0.52 * nx) * S, (y1 - head * vy + head * 0.52 * ny) * S),
            ((x1 - head * vx - head * 0.52 * nx) * S, (y1 - head * vy - head * 0.52 * ny) * S),
        ]
        self.d.polygon(pts, fill=self._rgba(col, a))

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


# ----------------------------------------------------------- helper: brain map
def draw_brain_outline(cv, cx, cy, rx, ry, outline_uv):
    pts = [(cx + u * rx, cy + v * ry) for u, v in outline_uv]
    cv.polygon(pts, fill=PAPER, outline=RULE, lw=2.8)
    # Subtle longitudinal fissure midline
    cv.dashed_line((cx, cy - ry * 0.88), (cx, cy + ry * 0.88), col=RULE, w=1.6, dash=7, gap=7)


def map_nodes(nodes_uv, cx, cy, rx, ry):
    return [(cx + u * rx, cy + v * ry) for u, v in nodes_uv]


# ------------------------------------------------------------------ Scene 1
def _wave_val(kind, s):
    """Smooth stylized brain activity waves in [-1, 1] over normalized time s in [0, 1]."""
    if kind == 'A':
        return (
            0.55 * np.sin(2 * np.pi * 2.0 * s - 0.4)
            + 0.30 * np.sin(2 * np.pi * 3.3 * s + 0.5)
            + 0.15 * np.cos(2 * np.pi * 1.1 * s)
        )
    if kind == 'B':
        # Tightly in sync with A (slight natural variation)
        return (
            0.52 * np.sin(2 * np.pi * 2.0 * s - 0.34)
            + 0.31 * np.sin(2 * np.pi * 3.3 * s + 0.56)
            + 0.14 * np.cos(2 * np.pi * 1.1 * s + 0.15)
        )
    # Region C: independent rhythm
    return (
        0.52 * np.cos(2 * np.pi * 1.55 * s + 1.1)
        - 0.32 * np.sin(2 * np.pi * 2.85 * s - 0.7)
        + 0.14 * np.sin(2 * np.pi * 0.9 * s + 2.0)
    )


def scene1(cv, t):
    D = get_data()
    cv.tag('1 · brain scan')
    cv.note('real public MRI' if D['has_real'] else 'illustrative')
    cv.caption('Brain scans track which regions work together over time.')

    # Left: real axial MNI152 MRI slice
    mri = D['mri_img']
    mw_src, mh_src = mri.size
    box_h = 560.0
    box_w = box_h * (mw_src / mh_src)
    mx0 = 78.0 + (440.0 - box_w) / 2.0
    my0 = 190.0
    cv.image(mri, mx0, my0, box_w, box_h)

    # Subtle anatomy orientation cues (front / back)
    cv.text(mx0 + box_w / 2, my0 - 24, 'front', kind='mono', size=28, col=MUTED, anchor='mm')
    cv.text(mx0 + box_w / 2, my0 + box_h + 28, 'back', kind='mono', size=28, col=MUTED, anchor='mm')

    # Time sweep along waves
    sweep = seg(t, 0.25, 2.95)
    # Instantaneous wave values drive soft pulsing on the MRI
    s_now = 0.08 + 0.88 * sweep

    for name, fx, fy, col in D['mri_markers']:
        px = mx0 + fx * box_w
        py = my0 + fy * box_h
        val = float(_wave_val(name, s_now))
        pulse = 0.5 + 0.5 * np.clip(val, -1.0, 1.0)
        # Soft outer pulse ring
        ring_r = 22.0 + 14.0 * pulse
        cv.circle(px, py, ring_r, fill=None, outline=col, lw=2.5, a=0.25 + 0.55 * pulse)
        # Core region dot
        cv.circle(px, py, 18.0, fill=col, outline=WHITE, lw=2.5, a=0.95)
        cv.text(px, py + 1, name, kind='mono', size=28, col=WHITE, anchor='mm')

    # Right: synchronized activity waves
    wx0, wx1 = 595.0, 1175.0
    ww = wx1 - wx0
    cv.text(wx0, 146, 'region activity over time', kind='mono', size=28, col=MUTED, anchor='la')

    tracks = [
        ('A', 'Region A', ACC, 290.0),
        ('B', 'Region B', ACC, 472.0),
        ('C', 'Region C', MUTED, 668.0),
    ]
    n_pts = 180
    xs_grid = np.linspace(0.0, 1.0, n_pts)
    cur_n = max(2, int(round(s_now * (n_pts - 1))) + 1)

    for key, label, col, cy in tracks:
        # Subtle baseline
        cv.rect(wx0, cy - 54, ww, 108, outline=RULE, fill=PAPER, lw=1.6, r=8)
        cv.dashed_line((wx0 + 12, cy), (wx1 - 12, cy), col=RULE, w=1.4, dash=6, gap=6)
        # Track label cleanly above top-left of box
        cv.text(wx0, cy - 64, label, kind='mono', size=28, col=col, anchor='ls')

        # Wave polyline up to current sweep
        ys_vals = _wave_val(key, xs_grid[:cur_n])
        pts = [(wx0 + 18 + (ww - 36) * float(xs_grid[i]), cy - 38.0 * float(ys_vals[i])) for i in range(cur_n)]
        cv.line(pts, col=col, w=4.0)
        # Leading dot
        lx, ly = pts[-1]
        cv.circle(lx, ly, 7.5, fill=col, outline=WHITE, lw=2.0)

    # Sync bracket connecting Region A and Region B once waves have drawn past halfway
    sync_a = seg(t, 1.45, 2.05)
    if sync_a > 0.01:
        bx = wx1 + 14
        cv.line([(bx, 290), (bx + 14, 290), (bx + 14, 472), (bx, 472)], col=ACC, w=3.0, a=sync_a)
        # Crisp pill badge cleanly above Track A box
        pill_txt = 'in sync'
        pw = cv.text_w(pill_txt, 'mono', 28) + 26
        cv.rect(wx1 - pw, 290 - 98, pw, 38, outline=ACC, fill=ACC_SOFT, lw=2.0, a=sync_a, r=6)
        cv.text(wx1 - pw / 2, 290 - 79, pill_txt, kind='mono', size=28, col=ACC, a=sync_a, anchor='mm')

        cv.text(wx1, 668 - 64, 'out of sync', kind='mono', size=28, col=MUTED, a=sync_a, anchor='rs')

    # Time axis arrow below Track C
    cv.arrow_head(wx0, 756, wx1, 756, col=MUTED, w=2.2, head=12)
    cv.text(wx1, 782, 'time', kind='mono', size=28, col=MUTED, anchor='ra')


# ------------------------------------------------------------------ Scene 2
def scene2(cv, t):
    D = get_data()
    cv.tag('2 · brain network')
    cv.note('real sample · illustrative')
    cv.caption("Regions that stay in sync form a map of the brain's network.")

    cx, cy = 505.0, 480.0
    rx, ry = 315.0, 315.0
    draw_brain_outline(cv, cx, cy, rx, ry, D['outline'])
    pts = map_nodes(D['nodes_uv'], cx, cy, rx, ry)
    is_core = D['is_core']

    # 1. Background edges draw in smoothly
    bg_prog = seg(t, 0.55, 1.65)
    if bg_prog > 0.01:
        for idx, (i, j) in enumerate(D['bg_edges']):
            e_p = seg(t, 0.55 + 0.05 * idx, 1.15 + 0.05 * idx)
            if e_p <= 0.01:
                continue
            x0, y0 = pts[i]
            x1, y1 = pts[j]
            cv.line([(x0, y0), (x0 + (x1 - x0) * e_p, y0 + (y1 - y0) * e_p)], col=RULE, w=2.2)

    # 2. Core synchronized edges draw in smoothly in ML blue
    for idx, (i, j, wgt) in enumerate(D['core_edges']):
        e_p = seg(t, 0.95 + 0.08 * idx, 1.65 + 0.08 * idx)
        if e_p <= 0.01:
            continue
        x0, y0 = pts[i]
        x1, y1 = pts[j]
        xe = x0 + (x1 - x0) * e_p
        ye = y0 + (y1 - y0) * e_p
        # Subtle pulse once full network is formed
        pulse = 0.0
        if t > 2.2:
            pulse = 0.5 + 0.5 * np.sin(2 * np.pi * (t - 2.2) * 1.1 - idx * 0.35)
        lw = 3.2 + 2.0 * wgt + 0.8 * pulse
        cv.line([(x0, y0), (xe, ye)], col=ACC, w=lw, a=0.88)

    # 3. Nodes appear cleanly (background first, then core blue nodes)
    node_p = seg(t, 0.25, 0.85)
    for i, (x, y) in enumerate(pts):
        if is_core[i]:
            continue
        r = 7.5 * node_p
        if r > 0.5:
            cv.circle(x, y, r, fill=LIGHT_MUTED, outline=WHITE, lw=2.0)

    core_p = seg(t, 0.40, 1.00)
    for i, (x, y) in enumerate(pts):
        if not is_core[i]:
            continue
        r = 12.5 * core_p
        if r > 0.5:
            cv.circle(x, y, r, fill=ACC, outline=WHITE, lw=2.5)

    # Right-side clean editorial legend (plenty of whitespace)
    lx = 875.0
    leg_a = seg(t, 1.35, 1.95)
    if leg_a > 0.01:
        cv.rect(lx, 310, 345, 310, outline=RULE, fill=PAPER, lw=2.0, a=leg_a, r=10)
        cv.text(lx + 28, 355, 'network map', kind='mono', size=28, col=MUTED, a=leg_a, anchor='lm')
        cv.line([(lx + 28, 384), (lx + 317, 384)], col=RULE, w=1.6, a=leg_a)

        # Item 1: core region
        cv.circle(lx + 46, 434, 11, fill=ACC, outline=WHITE, lw=2.0, a=leg_a)
        cv.text(lx + 78, 434, 'key region', kind='sans', size=29, col=INK, a=leg_a, anchor='lm')

        # Item 2: synced link
        cv.line([(lx + 30, 500), (lx + 62, 500)], col=ACC, w=4.5, a=leg_a)
        cv.text(lx + 78, 500, 'in-sync link', kind='sans', size=29, col=INK, a=leg_a, anchor='lm')

        # Item 3: other regions
        cv.circle(lx + 46, 566, 8, fill=LIGHT_MUTED, outline=WHITE, lw=1.8, a=leg_a)
        cv.text(lx + 78, 566, 'other region', kind='sans', size=29, col=MUTED, a=leg_a, anchor='lm')


# ------------------------------------------------------------------ Scene 3
def _draw_visit_panel(cv, x0, y0, pw, ph, title, subtitle, sub_col, visit_stage, reveal, D):
    """Draw one visit panel (visit_stage in {0, 1, 2})."""
    if reveal <= 0.01:
        return
    cv.rect(x0, y0, pw, ph, outline=RULE, fill=WHITE, lw=2.0, r=10)
    # Panel header
    cv.text(x0 + pw / 2, y0 + 38, title, kind='mono', size=30, col=INK, anchor='mm')
    cv.text(x0 + pw / 2, y0 + 76, subtitle, kind='mono', size=28, col=sub_col, anchor='mm')
    cv.line([(x0 + 22, y0 + 104), (x0 + pw - 22, y0 + 104)], col=RULE, w=1.5)

    cx = x0 + pw / 2
    cy = y0 + 104 + (ph - 104) / 2
    rx, ry = 166.0, 166.0
    draw_brain_outline(cv, cx, cy, rx, ry, D['outline'])
    pts = map_nodes(D['nodes_uv'], cx, cy, rx, ry)
    is_core = D['is_core']

    # Background edges (always subtle)
    for i, j in D['bg_edges']:
        cv.line([pts[i], pts[j]], col=RULE, w=1.5)

    # Which core edges weaken at visit 2 and visit 3 (long-range front-back & cross-hemi)
    # core_edges has 14 edges: indices 2,3,4,5,6,7,12,13 are the long-range / parietal links
    weaken_v2 = {2, 3, 4, 5, 12, 13}
    broken_v3 = {2, 3, 4, 5, 6, 7, 12, 13}

    for idx, (i, j, wgt) in enumerate(D['core_edges']):
        p0, p1 = pts[i], pts[j]
        if visit_stage == 0:
            cv.line([p0, p1], col=ACC, w=3.2 + 1.2 * wgt, a=0.90)
        elif visit_stage == 1:
            if idx in weaken_v2:
                # Morph from blue to warm red and thin slightly as panel reveals
                c = lerp_col(ACC, RED, reveal)
                lw = (3.4 - 0.8 * reveal)
                cv.line([p0, p1], col=c, w=lw, a=0.88)
            else:
                cv.line([p0, p1], col=ACC, w=3.0 + 1.0 * wgt, a=0.85)
        else:
            if idx in broken_v3:
                # Dashed warm red weakening/lost links
                cv.dashed_line(p0, p1, col=RED, w=2.6, dash=8, gap=8, a=0.85 * reveal + 0.15)
            else:
                # Remaining intact links slightly muted blue
                cv.line([p0, p1], col=ACC, w=2.8, a=0.65)

    # Nodes
    for i, (x, y) in enumerate(pts):
        if not is_core[i]:
            cv.circle(x, y, 4.5, fill=LIGHT_MUTED, outline=WHITE, lw=1.2)
            continue
        if visit_stage == 0:
            cv.circle(x, y, 7.5, fill=ACC, outline=WHITE, lw=1.8)
        elif visit_stage == 1:
            affected = i in {0, 1, 2, 3}
            col = lerp_col(ACC, RED, 0.65 * reveal) if affected else ACC
            cv.circle(x, y, 7.5, fill=col, outline=WHITE, lw=1.8)
        else:
            affected = i in {0, 1, 2, 3, 4, 5}
            if affected:
                cv.circle(x, y, 10.5, fill=None, outline=RED, lw=2.0, a=0.75 * reveal)
                cv.circle(x, y, 7.0, fill=RED, outline=WHITE, lw=1.8)
            else:
                cv.circle(x, y, 7.0, fill=ACC, outline=WHITE, lw=1.8)


def scene3(cv, t):
    D = get_data()
    cv.tag('3 · across visits')
    cv.note('illustrative')
    cv.caption('Tracking how connections weaken across visits reveals early decline.')

    pw, ph = 354.0, 520.0
    gap = 52.0
    x0 = (W - (3 * pw + 2 * gap)) / 2.0
    y0 = 152.0

    r1 = seg(t, 0.25, 0.85)
    r2 = seg(t, 1.10, 1.95)
    r3 = seg(t, 2.05, 2.95)

    _draw_visit_panel(cv, x0, y0, pw, ph, 'Visit 1', 'intact', ACC, 0, r1, D)
    if r2 > 0.01:
        ax = x0 + pw + 10
        cv.arrow_head(ax, y0 + ph / 2, ax + gap - 20, y0 + ph / 2, col=MUTED, w=3.2, head=13, a=r2)
        _draw_visit_panel(cv, x0 + pw + gap, y0, pw, ph, 'Visit 2', 'weakening', RED, 1, r2, D)
    if r3 > 0.01:
        ax = x0 + 2 * pw + gap + 10
        cv.arrow_head(ax, y0 + ph / 2, ax + gap - 20, y0 + ph / 2, col=MUTED, w=3.2, head=13, a=r3)
        _draw_visit_panel(cv, x0 + 2 * (pw + gap), y0, pw, ph, 'Visit 3', 'links lost', RED, 2, r3, D)

    # Compact bottom legend bar above caption
    leg_a = seg(t, 1.40, 2.00)
    if leg_a > 0.01:
        ly = 744.0
        # Blue solid line: strong link
        cv.line([(330, ly), (382, ly)], col=ACC, w=4.5, a=leg_a)
        cv.text(398, ly, 'strong link', kind='mono', size=28, col=INK, a=leg_a, anchor='lm')
        # Warm red dashed line: weakening / lost
        cv.dashed_line((648, ly), (700, ly), col=RED, w=3.5, dash=9, gap=7, a=leg_a)
        cv.text(716, ly, 'weakening / lost', kind='mono', size=28, col=RED, a=leg_a, anchor='lm')


# ------------------------------------------------------------------ Scene 4
def scene4(cv, t):
    cv.tag('4 · early prediction')
    cv.note('illustrative')
    cv.caption('Modeling change between visits reaches 0.878 AUC (+0.21 over baseline).')

    # Clean horizontal bar comparison on an honest 0.0 .. 1.0 ROC-AUC scale
    bx0 = 110.0
    bw = 860.0        # x = 110..970 represents 0.00..1.00
    y_top = 232.0
    y_bot = 640.0

    cv.text(bx0, 162, 'early conversion prediction (test ROC-AUC)', kind='mono', size=28, col=MUTED, anchor='la')

    # Baseline axis & 0.50 chance reference line
    cv.line([(bx0, y_top - 14), (bx0, y_bot)], col=RULE, w=2.2)
    cv.line([(bx0, y_bot), (bx0 + bw, y_bot)], col=RULE, w=2.2)

    x_chance = bx0 + 0.50 * bw
    cv.dashed_line((x_chance, y_top - 14), (x_chance, y_bot), col=RULE, w=2.0, dash=8, gap=8)
    cv.text(bx0, y_bot + 26, '0.0', kind='mono', size=28, col=MUTED, anchor='ma')
    cv.text(x_chance, y_bot + 26, '0.50 chance', kind='mono', size=28, col=MUTED, anchor='ma')
    cv.text(bx0 + bw, y_bot + 26, '1.0', kind='mono', size=28, col=MUTED, anchor='ma')

    # Bar animations
    p_base = seg(t, 0.35, 1.35)
    p_ours = seg(t, 0.65, 1.75)
    p_diff = seg(t, 1.75, 2.35)

    # Bar 1: Change-over-time model (0.878 AUC)
    y1 = 286.0
    bh = 72.0
    cv.text(bx0, y1 - 22, 'Change-over-time model', kind='sans', size=32, col=INK, anchor='ls')
    w1 = 0.878 * bw * p_ours
    if w1 > 1:
        cv.rect(bx0, y1, w1, bh, fill=ACC, outline=None, r=6)
    if p_ours > 0.15:
        val1 = 0.878 * p_ours
        cv.text(bx0 + w1 + 20, y1 + bh / 2, f'{val1:.3f} AUC', kind='mono', size=32, col=ACC, anchor='lm')

    # Bar 2: Brain-TokenGT baseline (0.667 AUC)
    y2 = 524.0
    cv.text(bx0, y2 - 22, 'Brain-TokenGT baseline', kind='sans', size=32, col=MUTED, anchor='ls')
    w2 = 0.667 * bw * p_base
    if w2 > 1:
        cv.rect(bx0, y2, w2, bh, fill=LIGHT_MUTED, outline=None, r=6)
    if p_base > 0.15:
        val2 = 0.667 * p_base
        cv.text(bx0 + w2 + 20, y2 + bh / 2, f'{val2:.3f} AUC', kind='mono', size=32, col=MUTED, anchor='lm')

    # +0.21 AUC callout spanning between 0.667 and 0.878
    if p_diff > 0.01:
        xa = bx0 + 0.667 * bw
        xb = bx0 + 0.878 * bw
        ym = 446.0
        # Thin vertical guide lines from bar ends
        cv.dashed_line((xa, ym - 10), (xa, y2 - 6), col=ACC, w=1.8, dash=6, gap=6, a=0.7 * p_diff)
        cv.dashed_line((xb, y1 + bh + 6), (xb, ym + 10), col=ACC, w=1.8, dash=6, gap=6, a=0.7 * p_diff)
        # Arrow from baseline tip to our tip
        cv.arrow_head(xa + 4, ym, xb - 4, ym, col=ACC, w=3.2, head=13, a=p_diff)
        # Clean pill label cleanly separated from both the blue bar and the arrow
        txt = '+0.21 AUC'
        tw = cv.text_w(txt, 'mono', 30) + 28
        xm = (xa + xb) / 2.0
        cv.rect(xm - tw / 2, ym - 58, tw, 42, outline=ACC, fill=ACC_SOFT, lw=2.0, a=p_diff, r=8)
        cv.text(xm, ym - 37, txt, kind='mono', size=30, col=ACC, a=p_diff, anchor='mm')

        # Secondary efficiency fact (real thesis number)
        eff = '14× fewer parameters'
        ew = cv.text_w(eff, 'mono', 28) + 32
        cv.rect(bx0, 726, ew, 48, outline=RULE, fill=PAPER, lw=2.0, a=p_diff, r=8)
        cv.text(bx0 + ew / 2, 750, eff, kind='mono', size=28, col=INK, a=p_diff, anchor='mm')


SCENES = [scene1, scene2, scene3, scene4]
WHITE_IMG = Image.new('RGB', (W, H), WHITE)


def render_frame(t_global):
    """Render one RGB frame (W x H) at global time t_global with sequential fade-to-white."""
    t_global = float(t_global) % TOTAL
    k = 0
    for i in range(len(DUR)):
        if t_global < B[i + 1]:
            k = i
            break
    u = t_global - B[k]
    dur = DUR[k]

    # Sequential full-frame fade: pure white at u=0 and u=dur, full strength in between
    alpha = 1.0
    if u < FADE:
        alpha = min(alpha, ease(u / FADE))
    if dur - u < FADE:
        alpha = min(alpha, ease((dur - u) / FADE))

    if alpha <= 0.004:
        return WHITE_IMG.copy()

    cv = Cv()
    SCENES[k](cv, u)
    img = cv.out()
    if alpha < 0.996:
        img = Image.blend(WHITE_IMG, img, alpha)
    return img


def _worker(idx):
    im = render_frame(idx / FPS)
    return idx, im.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true', help='Render inspection stills to /tmp/ad-simple-viz/out')
    ap.add_argument('--crf', type=int, default=int(os.environ.get('CRF', '23')))
    args = ap.parse_args()

    get_data()  # warm cache before forking

    if args.test_frames:
        out_dir = '/tmp/ad-simple-viz/out'
        os.makedirs(out_dir, exist_ok=True)
        samples = [
            ('s1_mid', B[0] + 1.6),
            ('s1_end', B[0] + 3.0),
            ('s1_fade', B[0] + DUR[0] - 0.16),
            ('s2_mid', B[1] + 1.5),
            ('s2_end', B[1] + 3.0),
            ('s3_mid', B[2] + 1.8),
            ('s3_end', B[2] + 3.45),
            ('s4_mid', B[3] + 1.4),
            ('s4_end', B[3] + 3.2),
            ('loop_seam', TOTAL - 0.02),
        ]
        for name, tg in samples:
            im = render_frame(tg)
            # Save full-res and 640px preview
            im.save(os.path.join(out_dir, f'{name}.png'))
        print(f'Wrote {len(samples)} test frames to {out_dir}')
        return

    import imageio_ffmpeg
    mp4_path = os.path.join(ROOT, 'media', 'ad-thesis-simple.mp4')
    poster_path = os.path.join(ROOT, 'media', 'ad-thesis-simple-poster.webp')
    os.makedirs(os.path.dirname(mp4_path), exist_ok=True)

    n_frames = int(round(TOTAL * FPS))
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        '-y',
        '-f', 'rawvideo',
        '-pix_fmt', 'rgb24',
        '-s', f'{W}x{H}',
        '-r', str(FPS),
        '-i', '-',
        '-an',
        '-c:v', 'libx264',
        '-preset', 'slow',
        '-crf', str(args.crf),
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with mp.Pool(min(8, os.cpu_count() or 4)) as pool:
        for _, raw in pool.imap(_worker, range(n_frames), chunksize=4):
            proc.stdin.write(raw)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f'ffmpeg exited with code {ret}')

    render_frame(POSTER_T).save(poster_path, quality=80)
    print(f'Rendered {mp4_path} ({n_frames} frames, {TOTAL:.2f}s, CRF={args.crf}) and {poster_path}')


if __name__ == '__main__':
    main()
