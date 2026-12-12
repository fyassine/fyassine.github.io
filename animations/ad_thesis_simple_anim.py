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
  * Public nilearn development fMRI sample (OpenNeuro ds000228, CC0) for real parcel coordinates.
  * Model-level thesis outcomes: outperforms leading AI methods on early conversion prediction
    while using a 14x smaller model (14x fewer parameters). No per-patient risk score is ever shown.

ILLUSTRATIVE:
  * Scene 1 silent-phase timeline and gentle regional change cues on the MNI152 MRI illustrate
    that Alzheimer's brain changes begin years before memory symptoms appear.
  * Scene 2 subsamples 20 representative Schaefer centroids and illustrates progressive
    visit-to-visit fading of key connections (warm red #ff4f1a) across follow-up visits.
  * Scene 3 summarizes the two thesis outcomes side-by-side with schematic visuals (the 14x
    area comparison is geometrically proportional to 14x fewer parameters).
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
RED_SOFT = (255, 234, 227)

# 3 scenes (Problem -> Solution -> Impact), 12.4 s total
DUR = [3.6, 4.8, 4.0]
B = [0.0]
for _d in DUR:
    B.append(B[-1] + _d)
TOTAL = B[-1]
FADE = 0.32               # sequential full-frame fade to/from white

# Most informative frame for poster: Scene 2 full reveal (3 visits side-by-side)
POSTER_T = B[1] + 3.95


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
def scene1(cv, t):
    D = get_data()
    cv.tag('1 · the problem')
    cv.note('real public MRI · illustrative' if D['has_real'] else 'illustrative')
    cv.caption("Alzheimer's begins quietly in the brain years before symptoms appear.")

    # Left: real axial MNI152 MRI slice
    mri = D['mri_img']
    mw_src, mh_src = mri.size
    box_h = 528.0
    box_w = box_h * (mw_src / mh_src)
    mx0 = 76.0 + (440.0 - box_w) / 2.0
    my0 = 194.0
    cv.image(mri, mx0, my0, box_w, box_h)

    # Subtle anatomy orientation cues (front / back)
    cv.text(mx0 + box_w / 2, my0 - 24, 'front', kind='mono', size=28, col=MUTED, anchor='mm')
    cv.text(mx0 + box_w / 2, my0 + box_h + 28, 'back', kind='mono', size=28, col=MUTED, anchor='mm')

    # Subtle quiet-change indicators over vulnerable frontal & posterior midline regions
    p_quiet = seg(t, 0.45, 2.20)
    if p_quiet > 0.01:
        pA = (mx0 + 0.44 * box_w, my0 + 0.25 * box_h)
        pB = (mx0 + 0.54 * box_w, my0 + 0.70 * box_h)
        cv.dashed_line(pA, pB, col=RED, w=2.4, dash=9, gap=8, a=0.55 * p_quiet)
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * t * 1.05)
        for px, py in (pA, pB):
            cv.circle(px, py, 18.0 + 13.0 * pulse, fill=None, outline=RED, lw=2.4, a=(0.25 + 0.45 * pulse) * p_quiet)
            cv.circle(px, py, 10.0, fill=RED, outline=WHITE, lw=2.2, a=0.90 * p_quiet)

    # Right: clean silent-phase timeline ("years before symptoms")
    tx0, tx1 = 590.0, 1190.0
    tw = tx1 - tx0
    ty = 382.0

    # Prominent pill header
    p_hdr = seg(t, 0.20, 0.75)
    if p_hdr > 0.01:
        pill = 'years before symptoms'
        pw = cv.text_w(pill, 'mono', 28) + 34
        cv.rect(tx0, 212, pw, 48, outline=RED, fill=RED_SOFT, lw=2.0, a=p_hdr, r=8)
        cv.text(tx0 + pw / 2, 236, pill, kind='mono', size=28, col=RED, a=p_hdr, anchor='mm')

    # Full timeline track background
    cv.rect(tx0, ty - 10, tw, 20, outline=RULE, fill=WELL, lw=1.8, r=10)

    # Silent brain changes segment sweeping across the left ~68% of the timeline
    x_sym = tx0 + 0.68 * tw
    p_bar = seg(t, 0.40, 2.05)
    bar_w = (x_sym - tx0) * p_bar
    if bar_w > 4:
        cv.rect(tx0, ty - 10, bar_w, 20, outline=None, fill=RED, r=10)

    p_lbl = seg(t, 0.55, 1.15)
    if p_lbl > 0.01:
        cv.text(tx0, ty - 34, 'silent brain changes', kind='mono', size=28, col=RED, a=p_lbl, anchor='ls')

    # Symptoms milestone marker
    p_sym = seg(t, 1.65, 2.25)
    if p_sym > 0.01:
        cv.dashed_line((x_sym, ty - 28), (x_sym, ty + 50), col=MUTED, w=2.0, dash=6, gap=6, a=p_sym)
        cv.circle(x_sym, ty, 12.0, fill=WHITE, outline=INK, lw=3.0, a=p_sym)
        cv.text(x_sym, ty + 76, 'symptoms', kind='mono', size=28, col=INK, a=p_sym, anchor='mm')

    # Plain-English editorial callout card
    p_card = seg(t, 1.15, 1.85)
    if p_card > 0.01:
        cv.rect(tx0, 528, tw, 166, outline=RULE, fill=PAPER, lw=2.0, a=p_card, r=10)
        cv.rect(tx0 + 22, 558, 6, 106, outline=None, fill=RED, a=p_card, r=3)
        cv.text(tx0 + 50, 586, 'Brain networks start fading early', kind='sans', size=31, col=INK, a=p_card, anchor='lm')
        cv.text(tx0 + 50, 638, 'Long before memory loss is obvious', kind='sans', size=29, col=MUTED, a=p_card, anchor='lm')


# ------------------------------------------------------------------ Scene 2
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

    # Which core edges fade at visit 2 and visit 3 (long-range front-back & cross-hemi)
    weaken_v2 = {2, 3, 4, 5, 12, 13}
    broken_v3 = {2, 3, 4, 5, 6, 7, 12, 13}

    for idx, (i, j, wgt) in enumerate(D['core_edges']):
        p0, p1 = pts[i], pts[j]
        if visit_stage == 0:
            cv.line([p0, p1], col=ACC, w=3.2 + 1.2 * wgt, a=0.90)
        elif visit_stage == 1:
            if idx in weaken_v2:
                c = lerp_col(ACC, RED, reveal)
                lw = 3.4 - 0.8 * reveal
                cv.line([p0, p1], col=c, w=lw, a=0.88)
            else:
                cv.line([p0, p1], col=ACC, w=3.0 + 1.0 * wgt, a=0.85)
        else:
            if idx in broken_v3:
                cv.dashed_line(p0, p1, col=RED, w=2.6, dash=8, gap=8, a=0.85 * reveal + 0.15)
            else:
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


def scene2(cv, t):
    D = get_data()
    cv.tag('2 · the solution')
    cv.note('illustrative')
    cv.caption('Instead of one snapshot, our AI tracks how brain connections fade across visits.')

    pw, ph = 354.0, 520.0
    gap = 52.0
    x0 = (W - (3 * pw + 2 * gap)) / 2.0
    y0 = 152.0

    r1 = seg(t, 0.25, 1.00)
    r2 = seg(t, 1.25, 2.25)
    r3 = seg(t, 2.45, 3.45)

    _draw_visit_panel(cv, x0, y0, pw, ph, 'Visit 1', 'intact', ACC, 0, r1, D)
    if r2 > 0.01:
        ax = x0 + pw + 10
        cv.arrow_head(ax, y0 + ph / 2, ax + gap - 20, y0 + ph / 2, col=MUTED, w=3.2, head=13, a=r2)
        _draw_visit_panel(cv, x0 + pw + gap, y0, pw, ph, 'Visit 2', 'fading', RED, 1, r2, D)
    if r3 > 0.01:
        ax = x0 + 2 * pw + gap + 10
        cv.arrow_head(ax, y0 + ph / 2, ax + gap - 20, y0 + ph / 2, col=MUTED, w=3.2, head=13, a=r3)
        _draw_visit_panel(cv, x0 + 2 * (pw + gap), y0, pw, ph, 'Visit 3', 'links lost', RED, 2, r3, D)

    # Compact bottom legend bar above caption
    leg_a = seg(t, 1.50, 2.15)
    if leg_a > 0.01:
        ly = 744.0
        cv.line([(345, ly), (397, ly)], col=ACC, w=4.5, a=leg_a)
        cv.text(413, ly, 'strong link', kind='mono', size=28, col=INK, a=leg_a, anchor='lm')
        cv.dashed_line((663, ly), (715, ly), col=RED, w=3.5, dash=9, gap=7, a=leg_a)
        cv.text(731, ly, 'fading / lost', kind='mono', size=28, col=RED, a=leg_a, anchor='lm')


# ------------------------------------------------------------------ Scene 3
def scene3(cv, t):
    cv.tag('3 · the impact')
    cv.note('illustrative')
    cv.caption('Watching change over time spots early decline better—with a 14x smaller model.')

    cw, ch = 540.0, 530.0
    gap = 48.0
    y0 = 192.0
    x_left = (W - (2 * cw + gap)) / 2.0
    x_right = x_left + cw + gap

    # ---- Left Card: Stronger early detection ----
    p1 = seg(t, 0.25, 1.00)
    v1 = seg(t, 0.45, 1.50)
    if p1 > 0.01:
        cx1 = x_left + cw / 2.0
        cv.rect(x_left, y0, cw, ch, outline=RULE, fill=PAPER, lw=2.2, a=p1, r=12)
        cv.rect(x_left + 28, y0, cw - 56, 6, outline=None, fill=ACC, a=p1, r=3)

        # Visual motif: 3 follow-up visits feeding into an early-detection check badge
        vy = 352.0
        cv.text(x_left + 190, 276, 'across visits', kind='mono', size=28, col=MUTED, a=p1, anchor='mm')

        n_xs = [x_left + 96, x_left + 190, x_left + 284]
        n_cols = [ACC, lerp_col(ACC, RED, 0.55), RED]
        for idx, (nx, col) in enumerate(zip(n_xs, n_cols)):
            np_a = seg(t, 0.45 + 0.18 * idx, 0.85 + 0.18 * idx)
            if np_a <= 0.01:
                continue
            if idx > 0:
                cv.arrow_head(n_xs[idx - 1] + 24, vy, nx - 24, vy, col=MUTED, w=2.8, head=10, a=np_a)
            cv.circle(nx, vy, 19.0, fill=col, outline=WHITE, lw=2.5, a=np_a)

        # Arrow to check-circle
        p_chk = seg(t, 1.00, 1.55)
        if p_chk > 0.01:
            cv.arrow_head(n_xs[-1] + 26, vy, x_left + 394, vy, col=ACC, w=3.2, head=12, a=p_chk)
            bx = x_left + 444
            cv.circle(bx, vy, 38.0, fill=ACC, outline=None, a=p_chk)
            # Crisp white checkmark
            cv.line([(bx - 16, vy + 2), (bx - 4, vy + 14), (bx + 18, vy - 12)], col=WHITE, w=5.2, a=p_chk)

        cv.line([(x_left + 36, 466), (x_left + cw - 36, 466)], col=RULE, w=1.6, a=p1)

        cv.text(cx1, 534, 'Stronger early detection', kind='sans', size=38, col=INK, a=p1, anchor='mm')
        cv.text(cx1, 606, 'Outperforms leading', kind='sans', size=29, col=MUTED, a=p1, anchor='mm')
        cv.text(cx1, 648, 'AI methods', kind='sans', size=29, col=MUTED, a=p1, anchor='mm')

    # ---- Right Card: 14x smaller ----
    p2 = seg(t, 1.05, 1.80)
    v2 = seg(t, 1.25, 2.25)
    if p2 > 0.01:
        cx2 = x_right + cw / 2.0
        cv.rect(x_right, y0, cw, ch, outline=RULE, fill=PAPER, lw=2.2, a=p2, r=12)
        cv.rect(x_right + 28, y0, cw - 56, 6, outline=None, fill=ACC, a=p2, r=3)

        # Honest geometric 14x area comparison (196x112 = 21,952 vs 40x40 = 1,600 => 13.7x)
        big_x, big_y, big_w, big_h = x_right + 62, 294.0, 196.0, 112.0
        cv.rect(big_x, big_y, big_w, big_h, outline=MUTED, fill=WHITE, lw=2.2, a=p2, r=8)
        cv.text(big_x + big_w / 2, big_y + big_h / 2, 'typical AI', kind='mono', size=28, col=MUTED, a=p2, anchor='mm')

        if v2 > 0.01:
            ay = big_y + big_h / 2
            cv.arrow_head(big_x + big_w + 22, ay, big_x + big_w + 94, ay, col=ACC, w=3.5, head=13, a=v2)
            # Compact solid blue square (40x40)
            sq = 40.0
            sx = big_x + big_w + 136
            sy = ay - sq / 2
            cv.rect(sx, sy, sq, sq, outline=None, fill=ACC, a=v2, r=6)
            cv.text(sx + sq / 2, sy + sq + 32, 'ours', kind='mono', size=28, col=ACC, a=v2, anchor='mm')

        cv.line([(x_right + 36, 466), (x_right + cw - 36, 466)], col=RULE, w=1.6, a=p2)

        cv.text(cx2, 534, '14x smaller', kind='sans', size=44, col=ACC, a=p2, anchor='mm')
        cv.text(cx2, 606, 'Lightweight, faster', kind='sans', size=29, col=MUTED, a=p2, anchor='mm')
        cv.text(cx2, 648, 'to run in clinics', kind='sans', size=29, col=MUTED, a=p2, anchor='mm')


SCENES = [scene1, scene2, scene3]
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
            ('s1_mid', B[0] + 1.5),
            ('s1_end', B[0] + 3.0),
            ('s1_fade', B[0] + DUR[0] - 0.16),
            ('s2_mid', B[1] + 2.0),
            ('s2_end', B[1] + 3.95),
            ('s3_mid', B[2] + 1.5),
            ('s3_end', B[2] + 3.2),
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
