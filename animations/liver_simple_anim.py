"""Simplified robotic liver ultrasound explainer -> media/liver-simple.mp4 + media/liver-simple-poster.webp

Reproduce (from the repo root)
------------------------------
    /tmp/recurr-viz/venv/bin/python animations/liver_simple_anim.py --test-frames
    /tmp/recurr-viz/venv/bin/python animations/liver_simple_anim.py
    # env CRF=23 default; raise to shrink. --test-frames writes stills to /tmp/liver-simple-viz/out

What is real vs. illustrative
-----------------------------
REAL: Scene 2 shows the unretouched lab photo animations/assets/liver-lab-photo.webp
(robot arm, ultrasound probe, two cameras, and doctor's microphone).
ILLUSTRATIVE: Scenes 1 and 3 use schematic drawings and procedural ultrasound speckle
(no patient data) to explain the problem (ultrasound quality depends on rare experts)
and the impact (training AI to guide new doctors and automate routine exams).
"""
import os
import tempfile
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- rendering
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2
INK = (17, 17, 17)
MUTED = (116, 114, 108)
RULE = (217, 214, 206)
PAPER = (251, 250, 247)
ACC = (43, 75, 255)
WARN = (255, 79, 26)
WHITE = (255, 255, 255)

# Desaturated stream colours (consistent across scenes)
JOINT = (72, 118, 108)
CAM = (178, 124, 62)
BMODE = (160, 76, 88)
AUDIO = (52, 128, 168)
SKIN = (238, 218, 202)

T = [3.5, 4.5, 4.2]               # scene durations (s), total 12.2 s
B = [0.0]
for _d in T:
    B.append(B[-1] + _d)
TOTAL = B[-1]
FADE = 0.36                       # sequential full-frame fade-to-white


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def mix(c, a):
    return tuple(int(round(255 + (v - 255) * a)) for v in c)


def _fonts():
    d = tempfile.mkdtemp(prefix='fonts-simple-')
    from fontTools import ttLib
    out = {}
    for key, name in [
        ('mono', 'dm-mono-latin-400-normal'),
        ('sans', 'dm-sans-latin-wght-normal'),
    ]:
        f = ttLib.TTFont(os.path.join(ROOT, 'fonts', name + '.woff2'))
        f.flavor = None
        p = os.path.join(d, name + '.ttf')
        f.save(p)
        out[key] = p
    return out


FONT_FILES = _fonts()
_fc = {}


def font(kind, size):
    k = (kind, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONT_FILES[kind], int(size * S))
    return _fc[k]


class Cv:
    def __init__(self, a=1.0):
        self.im = Image.new('RGB', (W * S, H * S), WHITE)
        self.d = ImageDraw.Draw(self.im, 'RGBA')
        self.a = a

    def c(self, col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a * self.a)))),)

    def line(self, p, col=INK, w=2, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        self.d.line([(x * S, y * S) for x, y in p], fill=self.c(col, a), width=int(w * S), joint='curve')

    def dline(self, p0, p1, col=RULE, w=2, a=1.0, dash=10, gap=8, frac=1.0):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        dist = np.hypot(*(p1 - p0))
        L = dist * frac
        if L < 1 or dist < 1e-6:
            return
        v = (p1 - p0) / dist
        s = 0.0
        while s < L:
            e = min(L, s + dash)
            self.line([tuple(p0 + v * s), tuple(p0 + v * e)], col, w, a)
            s += dash + gap

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0, r=0):
        if self.c(INK, a)[3] < 3:
            return
        box = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(
            fill=self.c(fill, a) if fill else None,
            outline=self.c(outline, a) if outline else None,
            width=int(lw * S),
        )
        if r:
            self.d.rounded_rectangle(box, radius=r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def ell(self, cx, cy, rx, ry, outline=INK, fill=None, lw=2, a=1.0):
        if self.c(INK, a)[3] < 3:
            return
        self.d.ellipse(
            [(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S],
            fill=self.c(fill, a) if fill else None,
            outline=self.c(outline, a) if outline else None,
            width=int(lw * S),
        )

    def poly(self, pts, outline=INK, fill=None, lw=2, a=1.0):
        if self.c(INK, a)[3] < 3:
            return
        P = [(x * S, y * S) for x, y in pts]
        if fill:
            self.d.polygon(P, fill=self.c(fill, a))
        if outline:
            self.d.line(P + [P[0]], fill=self.c(outline, a), width=int(lw * S), joint='curve')

    def dot(self, x, y, r=7, col=ACC, a=1.0):
        self.ell(x, y, r + 2.5, r + 2.5, outline=None, fill=WHITE, a=a)
        self.ell(x, y, r, r, outline=None, fill=col, a=a)

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if self.c(col, a)[3] < 3:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def image(self, arr_or_im, x, y, w, h, a=1.0, resample=Image.BILINEAR):
        im = arr_or_im if isinstance(arr_or_im, Image.Image) else Image.fromarray(arr_or_im)
        im = im.convert('RGB').resize((int(w * S), int(h * S)), resample)
        box = (int(x * S), int(y * S))
        aa = a * self.a
        if aa < 1:
            bg = self.im.crop((box[0], box[1], box[0] + im.size[0], box[1] + im.size[1])).convert('RGB')
            im = Image.blend(bg, im.convert('RGB'), aa)
        self.im.paste(im, box)

    def tag(self, s):
        f = font('mono', 30)
        w = f.getlength(s) / S
        self.rect(40, 34, w + 30, 52, outline=RULE, fill=PAPER, lw=2)
        self.text(55, 60, s, kind='mono', size=30, col=INK, anchor='lm')

    def note(self, s, a=1.0):
        self.text(W - 40, 60, s, kind='mono', size=28, col=MUTED, a=a, anchor='rm')

    def caption(self, s, a=1.0):
        size = 30
        self.text(W / 2, 886, s, kind='sans', size=size, col=INK, a=a, anchor='mm')

    def arrow(self, x0, y0, x1, y1, col=MUTED, a=1.0, w=3, head=15):
        if self.c(col, a)[3] < 3:
            return
        self.line([(x0, y0), (x1, y1)], col, w, a)
        self.head(x0, y0, x1, y1, col, a, head)

    def head(self, x0, y0, x1, y1, col, a=1.0, head=15):
        v = np.array([x1 - x0, y1 - y0], float)
        nrm = np.hypot(*v)
        if nrm < 1e-6:
            return
        v /= nrm
        n = np.array([-v[1], v[0]])
        p = np.array([x1, y1], float)
        self.d.polygon(
            [
                tuple(p * S),
                tuple((p - head * v + head * 0.5 * n) * S),
                tuple((p - head * v - head * 0.5 * n) * S),
            ],
            fill=self.c(col, a),
        )

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


# ------------------------------------------------------------------ assets
def load_photo(path, width=960):
    im = Image.open(path).convert('RGB')
    return im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)


PHOTO = load_photo(os.path.join(ROOT, 'animations', 'assets', 'liver-lab-photo.webp'))  # 960 x 770
PW, PH_ = PHOTO.size

# ---- schematic rig (side view, local coordinates 640 x 400, table at y=330)
TABLE_Y = 330
SHOULDER = np.array([95.0, 222.0])
L1, L2, PROBE_L = 200.0, 190.0, 100.0


def surf_y(x):
    return TABLE_Y - 62 * np.sqrt(max(1.0 - ((x - 330.0) / 105.0) ** 2, 0.0))


def tip_at(tx):
    x = 255.0 + 150.0 * tx
    return np.array([x, surf_y(x)])


def arm_pts(tip):
    Wp = tip - np.array([0.0, PROBE_L])
    dv = Wp - SHOULDER
    d = min(np.hypot(*dv), L1 + L2 - 1.0)
    ang = np.arctan2(dv[1], dv[0])
    beta = np.arccos((L1 ** 2 + d ** 2 - L2 ** 2) / (2.0 * L1 * d))
    E = SHOULDER + L1 * np.array([np.cos(ang - beta), np.sin(ang - beta)])
    return Wp, E


_REACH = max(np.hypot(*(tip_at(x) - (0.0, PROBE_L) - SHOULDER)) for x in np.linspace(0, 1, 101)) / (L1 + L2)
assert _REACH <= 0.82, f'arm overstretched: {_REACH:.2f}'


def draw_rig(cv, ox, oy, k, tx=0.5, a=1.0, show_cams=True, show_mic=True, arm_col=INK):
    P = lambda p: (ox + p[0] * k, oy + p[1] * k)
    tip = tip_at(tx)
    Wp, E = arm_pts(tip)

    # table + liver phantom
    cv.line([P((0, TABLE_Y)), P((640, TABLE_Y))], INK, 3, a)
    for x in (30, 610):
        cv.line([P((x, TABLE_Y)), P((x, TABLE_Y + 42))], RULE, 3, a)
    ph = [P((330 + 105 * np.cos(t), TABLE_Y - 62 * np.sin(t))) for t in np.linspace(0, np.pi, 40)]
    cv.poly(ph, INK, SKIN, 2, a)

    # base camera on tripod
    if show_cams:
        for lx in (556, 590, 624):
            cv.line([P((590, 205)), P((lx, TABLE_Y))], MUTED, 3, a)
        cv.line([P((590, 192)), P((590, 207))], MUTED, 7, a)
        cv.rect(*P((545, 158)), 86 * k, 34 * k, outline=INK, fill=mix(CAM, 0.4), lw=2, a=a)
        cv.ell(*P((545, 175)), 7 * k, 11 * k, outline=INK, fill=WHITE, lw=2, a=a)
        cv.dline(P((538, 175)), P((420, 285)), RULE, 2, a, 8, 8)
        cv.dline(P((538, 175)), P((250, 300)), RULE, 2, a, 8, 8)

    # robot base + links
    cv.rect(*P((65, 292)), 60 * k, 38 * k, outline=INK, fill=PAPER, lw=2, a=a)
    cv.rect(*P((78, 222)), 34 * k, 70 * k, outline=INK, fill=PAPER, lw=2, a=a)
    cv.line([P((78, 258)), P((112, 258))], INK, 2, a)
    for p, q in ((SHOULDER, E), (E, Wp)):
        cv.line([P(p), P(q)], arm_col, 19 * k, a)
        cv.line([P(p), P(q)], WHITE, 13 * k, a)
    for p in (SHOULDER, E):
        cv.ell(*P(p), 12 * k, 12 * k, outline=arm_col, fill=PAPER, lw=2, a=a)

    # probe + flange
    cv.rect(*P((Wp[0] - 11, Wp[1] + 10)), 22 * k, (tip[1] - Wp[1] - 18) * k,
            outline=INK, fill=WHITE, lw=2, a=a, r=4)
    cv.poly(
        [
            P((tip[0] - 11, tip[1] - 9)),
            P((tip[0] + 11, tip[1] - 9)),
            P((tip[0] + 6, tip[1])),
            P((tip[0] - 6, tip[1])),
        ],
        INK, MUTED, 2, a,
    )
    cv.rect(*P((Wp[0] - 15, Wp[1] - 4)), 30 * k, 14 * k, outline=INK, fill=PAPER, lw=2, a=a)

    # eye-in-hand camera on flange
    if show_cams:
        hand = (Wp[0] + 38, Wp[1] + 4)
        cv.line([P((Wp[0] + 12, Wp[1])), P((hand[0] - 20, hand[1]))], INK, 2, a)
        cv.rect(*P((hand[0] - 22, hand[1] - 11)), 50 * k, 22 * k,
                outline=INK, fill=mix(CAM, 0.4), lw=2, a=a)
        cv.ell(*P((hand[0] - 22, hand[1])), 5 * k, 8 * k, outline=INK, fill=WHITE, lw=2, a=a)

    # small microphone unit on probe holder
    if show_mic:
        mic = (Wp[0] - 22, Wp[1] + 24)
        cv.line([P((Wp[0] - 11, Wp[1] + 24)), P(mic)], INK, 2, a)
        cv.ell(*P(mic), 7 * k, 7 * k, outline=INK, fill=mix(AUDIO, 0.55), lw=2, a=a)

    return dict(P=P, tip=P(tip), flange=P(Wp))


# ---- procedural ultrasound speckle (illustrative, deterministic)
BW_, BH_, BWIN = 1000, 270, 380
_rng = np.random.default_rng(7)
_SP = gaussian_filter(_rng.normal(size=(BH_, BW_)), (1.5, 2.4))
_SQ = gaussian_filter(_rng.normal(size=(BH_, BW_)), (1.5, 2.4))
_SPK = np.hypot(_SP, _SQ)
_SPK /= _SPK.mean()
_yy, _xx = np.mgrid[0:BH_, 0:BW_]
_TISS = 1.0 + 0.35 * gaussian_filter(_rng.normal(size=(BH_, BW_)), 25) * 8.0
_MASK = np.ones((BH_, BW_))
for _vx, _vy, _rx, _ry in [(300, 120, 46, 26), (610, 95, 30, 20), (860, 150, 52, 30)]:
    _r = np.hypot((_xx - _vx) / _rx, (_yy - _vy) / _ry)
    _MASK *= 1.0 - 0.95 * np.clip((1.25 - _r) * 3.0, 0.0, 1.0)
    _MASK *= 1.0 + 0.5 * (np.abs(_xx - _vx) < _rx * 1.1) * (_yy > _vy) * np.exp(-np.clip(_yy - _vy - _ry, 0.0, None) / 50.0)
_GAIN = np.exp(-_yy / BH_ * 0.9)
_bc = {}


def ultrasound_img(w, h, tx, fr, blurry=False):
    key = (round(tx, 3), fr, blurry)
    if key not in _bc:
        off = int(np.clip(tx, 0.0, 1.0) * (BW_ - BWIN))
        r = np.random.default_rng(fr)
        tmp = gaussian_filter(r.normal(size=(BH_, BWIN)), (1.5, 2.4)) * 0.45
        sl = slice(off, off + BWIN)
        env = (_SPK[:, sl] + tmp).clip(0.02) * _TISS[:, sl].clip(0.4) * _MASK[:, sl] * _GAIN[:, sl]
        img = np.clip((20.0 * np.log10(env + 1e-3) + 34.0) / 40.0, 0.0, 1.0)
        img[:8] = np.maximum(img[:8], np.linspace(0.95, 0.4, 8)[:, None])
        if blurry:
            # Simulate poor probe angle/contact: heavy blur, washed-out contrast, dark shadow band
            img = gaussian_filter(img, (8.0, 10.0))
            xs = np.linspace(0.0, 1.0, BWIN)[None, :]
            shadow = 1.0 - 0.72 * np.exp(-((xs - 0.68) / 0.24) ** 2)
            noise = gaussian_filter(r.normal(size=(BH_, BWIN)), (2.0, 3.0)) * 0.14
            img = np.clip(img * shadow * 0.75 + 0.12 + noise, 0.04, 0.72)
        if len(_bc) > 64:
            _bc.clear()
        _bc[key] = Image.fromarray((img ** 1.5 * 215).astype(np.uint8)).convert('RGB')
    return np.asarray(_bc[key].resize((w, h), Image.LANCZOS))


def draw_person(cv, x, y, s=1.0, col=INK, fill=PAPER, a=1.0):
    """Simple torso + head icon; (x, y) = bottom centre."""
    cv.rect(x - 26 * s, y - 74 * s, 52 * s, 74 * s, outline=col, fill=fill, lw=2.5, a=a, r=18 * s)
    cv.ell(x, y - 96 * s, 19 * s, 19 * s, outline=col, fill=fill, lw=2.5, a=a)


# ------------------------------------------------------------------ scenes

# Scene 1: The problem — trainee (unclear) vs expert (clear) ultrasound
def scene1(cv, u):
    cv.tag('1 · the problem')
    cv.note('illustrative')

    fr = int(u * 8)

    def draw_card(cx0, a, title, badge, badge_col, is_expert):
        cw, ch = 564, 668
        cy0 = 136
        cv.rect(cx0, cy0, cw, ch, outline=RULE, fill=PAPER, lw=2, a=a, r=10)

        # Card header: role on left, status badge on right
        cv.text(cx0 + 32, cy0 + 46, title, kind='sans', size=34, col=INK, a=a, anchor='lm')
        bw = font('mono', 28).getlength(badge) / S + 28
        cv.rect(cx0 + cw - 32 - bw, cy0 + 24, bw, 44, outline=badge_col, fill=WHITE, lw=2, a=a, r=8)
        cv.text(cx0 + cw - 32 - bw / 2, cy0 + 46, badge, kind='mono', size=28, col=badge_col, a=a, anchor='mm')
        cv.line([(cx0 + 28, cy0 + 84), (cx0 + cw - 28, cy0 + 84)], RULE, 2, a)

        # Top half: person holding ultrasound probe over patient/phantom
        ty = cy0 + 286
        cv.line([(cx0 + 48, ty), (cx0 + cw - 48, ty)], INK, 3, a)
        ph_cx = cx0 + 356
        ph_pts = [(ph_cx + 82 * np.cos(t), ty - 48 * np.sin(t)) for t in np.linspace(0, np.pi, 36)]
        cv.poly(ph_pts, INK, SKIN, 2, a)

        draw_person(cv, cx0 + 188, ty, s=0.95, col=INK, fill=WHITE, a=a)

        if is_expert:
            # Steady, well-aligned probe gently gliding over the surface
            sweep = 0.25 + 0.35 * seg(u, 1.0, 3.1)
            dx = (sweep - 0.42) * 56.0
            tilt = 0.04 * np.sin(u * 1.6)
            tip = np.array([ph_cx + dx, ty - 48.0 * np.sqrt(max(1.0 - (dx / 82.0) ** 2, 0.2))])
        else:
            # Unsteady, tilted probe hunting for the right angle
            tilt = 0.42 + 0.14 * np.sin(u * 5.2)
            tip = np.array([ph_cx - 10.0 + 14.0 * np.sin(u * 3.1), ty - 46.5])

        top = tip + np.array([-np.sin(tilt) * 58.0, -np.cos(tilt) * 58.0])
        grip = tip + np.array([-np.sin(tilt) * 34.0, -np.cos(tilt) * 34.0])

        # Arm reaching naturally to probe grip
        shoulder = (cx0 + 210, ty - 54)
        elbow = (cx0 + 260, ty - 46)
        cv.line([shoulder, elbow, (grip[0] - 6, grip[1])], INK, 5.5, a)
        cv.ell(grip[0] - 5, grip[1], 6, 6, outline=INK, fill=WHITE, lw=2, a=a)

        # Probe body + transducer tip
        cv.line([tuple(top), tuple(tip)], INK, 14, a)
        cv.line([tuple(top), tuple(tip)], WHITE, 8, a)
        cv.ell(*top, 7, 7, outline=INK, fill=PAPER, lw=2, a=a)
        cv.dot(*tip, 5, badge_col, a)

        if not is_expert:
            # Subtle wobble arc showing probe angle uncertainty
            arc_pts = [
                (tip[0] + 74 * np.cos(th), tip[1] - 74 * np.sin(th))
                for th in np.linspace(np.pi * 0.72, np.pi * 0.48, 14)
            ]
            cv.line(arc_pts, WARN, 2.5, a * 0.85)
            cv.head(*arc_pts[-2], *arc_pts[-1], WARN, a * 0.85, 10)
            cv.head(*arc_pts[1], *arc_pts[0], WARN, a * 0.85, 10)

        # Arrow down to ultrasound screen
        cv.arrow(cx0 + cw / 2, ty + 20, cx0 + cw / 2, cy0 + 356, MUTED, a, 3, 13)

        # Bottom half: ultrasound screen
        ux, uy, uw, uh = cx0 + 40, cy0 + 372, cw - 80, 256
        tx_us = 0.25 + 0.35 * seg(u, 1.0, 3.1) if is_expert else 0.12 + 0.06 * np.sin(u * 2.5)
        img = ultrasound_img(uw, uh, tx_us, fr, blurry=(not is_expert))
        cv.image(img, ux, uy, uw, uh, a=a)
        cv.rect(ux, uy, uw, uh, outline=badge_col, lw=3, a=a)

    # Left card: Trainee (appears first)
    a1 = seg(u, 0.15, 0.65)
    draw_card(56, a1, 'Trainee', 'unclear', WARN, is_expert=False)

    # Right card: Expert (appears next)
    a2 = seg(u, 0.85, 1.40)
    draw_card(660, a2, 'Expert', 'clear', ACC, is_expert=True)

    cv.caption('Ultrasound quality depends heavily on having a rare expert hold the probe.', seg(u, 0.2, 0.7))


# Scene 2: The solution — real lab photo + 3 plain-English callouts
def scene2(cv, u):
    cv.tag('2 · the solution')
    cv.note('real photo')

    # Unretouched lab photo on the left
    phx, phy, phs = 40, 118, 0.85
    pw, ph = PW * phs, PH_ * phs   # ~816 x 654 -> right edge 856, bottom 772
    cv.image(PHOTO, phx, phy, pw, ph, resample=Image.LANCZOS)
    cv.rect(phx, phy, pw, ph, outline=RULE, lw=2)

    # 3 clean plain-English callouts on the right (x = 910), ordered top-to-bottom
    # Photo pixel coordinates (in 960x770 space):
    #   base camera: (888, 221), hand camera: (413, 456)
    #   robot arm: (154, 216), ultrasound probe: (323, 566)
    #   doctor's mic: (357, 610)
    ex = 910
    items = [
        # (t0, label, color, [(px, py), ...], ly)
        (0.45, 'Cameras', CAM, [(888, 221), (413, 456)], 225),
        (1.15, 'Robot arm + probe', JOINT, [(154, 216), (323, 566)], 420),
        (1.85, "Doctor's mic", AUDIO, [(357, 610)], 605),
    ]
    for t0, label, col, pts, ly in items:
        g = seg(u, t0, t0 + 0.42)
        if g <= 0:
            continue
        ax, ay = ex - 16, ly
        for px, py in pts:
            tx_, ty_ = phx + px * phs, phy + py * phs
            mx = tx_ + (ax - tx_) * g
            my = ty_ + (ay - ty_) * g
            cv.line([(tx_, ty_), (mx, my)], WHITE, 6, 0.9)
            cv.line([(tx_, ty_), (mx, my)], col, 3, 1.0)
            cv.dot(tx_, ty_, 7, col, 1.0)
        lt = seg(u, t0 + 0.25, t0 + 0.65)
        cv.ell(ex + 8, ly, 6, 6, outline=None, fill=col, a=lt)
        cv.text(ex + 24, ly, label, kind='mono', size=28, col=INK, a=lt, anchor='lm')

    # Clean summary pill reinforcing "everything in one go"
    pa = seg(u, 2.55, 3.05)
    cv.rect(ex, 696, 330, 56, outline=ACC, fill=PAPER, lw=2, a=pa, r=8)
    cv.text(ex + 165, 724, 'recorded together', kind='mono', size=28, col=ACC, a=pa, anchor='mm')

    cv.caption('We built a setup that records every move, image, and spoken cue from expert scans.', seg(u, 0.2, 0.7))


# Scene 3: The impact — two clean stacked scenarios (guide trainees / automate routine scans)
def scene3(cv, u):
    cv.tag('3 · the impact')
    cv.note('illustrative')

    # --- Top card: Guide trainees ---
    a1 = seg(u, 0.15, 0.7)
    x0, w0, h0 = 56, 1168, 304
    y1 = 144
    cv.rect(x0, y1, w0, h0, outline=RULE, fill=PAPER, lw=2, a=a1, r=10)

    # Sketch inside left half of top card (x = 80..620)
    ty = y1 + 238
    cv.line([(120, ty), (560, ty)], INK, 3, a1)
    ph1 = [(380 + 82 * np.cos(t), ty - 48 * np.sin(t)) for t in np.linspace(0, np.pi, 36)]
    cv.poly(ph1, INK, SKIN, 2, a1)

    # Trainee standing left of phantom, holding probe naturally
    draw_person(cv, 258, ty, s=0.95, col=INK, fill=WHITE, a=a1)
    tilt = 0.35 * (1.0 - seg(u, 0.7, 2.35))
    tip1 = np.array([380.0, ty - 48.0])
    top1 = tip1 + np.array([-np.sin(tilt) * 56.0, -np.cos(tilt) * 56.0])
    grip1 = tip1 + np.array([-np.sin(tilt) * 34.0, -np.cos(tilt) * 34.0])
    shoulder1 = (280, ty - 54)
    elbow1 = (324, ty - 46)
    cv.line([shoulder1, elbow1, (grip1[0] - 6, grip1[1])], INK, 5.5, a1)
    cv.ell(grip1[0] - 5, grip1[1], 6, 6, outline=INK, fill=WHITE, lw=2, a=a1)
    cv.line([tuple(top1), tuple(tip1)], INK, 14, a1)
    cv.line([tuple(top1), tuple(tip1)], WHITE, 8, a1)
    cv.ell(*top1, 7, 7, outline=INK, fill=PAPER, lw=2, a=a1)
    cv.dot(*tip1, 5, BMODE, a1)

    # AI guidance arrow nudging probe to the right angle
    ga = seg(u, 0.55, 1.0) * a1
    cv.rect(470, y1 + 42, 118, 52, outline=ACC, fill=WHITE, lw=2.5, a=ga, r=8)
    cv.text(529, y1 + 68, 'AI', kind='mono', size=30, col=ACC, a=ga, anchor='mm')
    cv.arrow(468, y1 + 80, top1[0] + 18, top1[1] - 4, ACC, ga, 3, 14)

    # Curved guidance indicator above probe
    arc_pts = [
        (tip1[0] + 72 * np.cos(th), tip1[1] - 72 * np.sin(th))
        for th in np.linspace(np.pi * 0.68, np.pi * 0.44, 16)
    ]
    cv.line(arc_pts, ACC, 3, ga)
    cv.head(*arc_pts[-2], *arc_pts[-1], ACC, ga, 12)

    # Right text for top card
    cv.text(660, y1 + 122, 'Guide trainees', kind='sans', size=36, col=INK, a=a1, anchor='lm')
    cv.text(660, y1 + 174, 'Live probe guidance', kind='sans', size=28, col=MUTED, a=a1, anchor='lm')
    cv.text(660, y1 + 212, 'learned from expert scans', kind='sans', size=28, col=MUTED, a=a1, anchor='lm')

    # --- Bottom card: Automate routine scans ---
    a2 = seg(u, 1.0, 1.6)
    y2 = 482
    cv.rect(x0, y2, w0, h0, outline=RULE, fill=PAPER, lw=2, a=a2, r=10)

    # Sketch inside left half of bottom card: robot arm smoothly sweeping
    sweep2 = 0.2 + 0.6 * seg(u, 1.45, 3.45)
    rig_k2 = 0.68
    pts2 = draw_rig(cv, 118, y2 + 24, rig_k2, tx=sweep2, a=a2, show_cams=False, show_mic=False, arm_col=ACC)
    arc2 = [pts2['P']((255 + 150 * s, surf_y(255 + 150 * s) - 3)) for s in np.linspace(0.2, sweep2, 20)]
    if len(arc2) > 1:
        cv.line(arc2, BMODE, 3.5, a2)
    cv.dot(*pts2['tip'], 5, BMODE, a2)

    # Right text for bottom card
    cv.text(660, y2 + 122, 'Automate routine scans', kind='sans', size=36, col=INK, a=a2, anchor='lm')
    cv.text(660, y2 + 174, 'Consistent results with', kind='sans', size=28, col=MUTED, a=a2, anchor='lm')
    cv.text(660, y2 + 212, 'less burden on medical staff', kind='sans', size=28, col=MUTED, a=a2, anchor='lm')

    cv.caption('Those recordings train AI to guide new doctors and automate routine exams.', seg(u, 0.25, 0.75))


SCENES = (scene1, scene2, scene3)


def frame(t):
    t %= TOTAL
    for i, fn in enumerate(SCENES):
        if B[i] <= t < B[i + 1]:
            u = t - B[i]
            dur = B[i + 1] - B[i]
            a = min(ease(u / FADE), ease((dur - u) / FADE))
            cv = Cv()
            fn(cv, u)
            im = cv.out()
            return im if a >= 1.0 else Image.blend(Image.new('RGB', im.size, WHITE), im, a)
    return Image.new('RGB', (W, H), WHITE)


def _worker(i):
    return frame(i / FPS).tobytes()


POSTER_T = B[1] + 3.4  # Scene 2: real lab photo with 3 plain-English callouts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()
    outdir = '/tmp/liver-simple-viz/out'
    os.makedirs(outdir, exist_ok=True)
    if args.test_frames:
        for i in range(len(T)):
            for nm, f in (('a', 0.45), ('b', 0.85)):
                frame(B[i] + T[i] * f).save(f'{outdir}/s{i + 1}{nm}.png')
        # Also save a mid-fade frame and the loop seam
        frame(B[1] - FADE * 0.5).save(f'{outdir}/fade_1_2.png')
        frame(0.0).save(f'{outdir}/loop_seam.png')
        frame(POSTER_T).save(f'{outdir}/poster_preview.png')
        print('wrote test frames to', outdir)
        return

    import imageio_ffmpeg
    import subprocess
    from multiprocessing import Pool

    n = int(round(TOTAL * FPS))
    mp4 = os.path.join(ROOT, 'media', 'liver-simple.mp4')
    crf = os.environ.get('CRF', '23')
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
    poster = os.path.join(ROOT, 'media', 'liver-simple-poster.webp')
    frame(POSTER_T).save(poster, quality=80, method=6)
    print(f'wrote {mp4} ({os.path.getsize(mp4) / 1e6:.2f} MB, {n / FPS:.2f} s, CRF={crf}) and {poster}')


if __name__ == '__main__':
    main()
