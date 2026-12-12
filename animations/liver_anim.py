"""Robotic liver ultrasound explainer animation -> media/liver.mp4 + media/liver-poster.webp

Reproduce (from the repo root)
------------------------------
    python3 -m venv /tmp/recurr-viz/venv
    /tmp/recurr-viz/venv/bin/pip install numpy scipy pillow opencv-python-headless imageio imageio-ffmpeg fonttools brotli
    /tmp/recurr-viz/venv/bin/python animations/liver_anim.py     # env CRF=24 default; raise to shrink
    (--test-frames writes one PNG still per scene to /tmp/liver-viz/out instead)

ffmpeg comes bundled with imageio-ffmpeg. Fonts are read from fonts/*.woff2.
animations/assets/liver-lab-photo.webp (the lab photo) is read, never written, and shown unretouched.

What is real vs. illustrative
-----------------------------
REAL (from the repo): frames.pdf (view_frames tf dump) confirms the frame chain world > iiwa_link_0 >
iiwa_link_ee > hand_camera_camera_base and iiwa_link_0 > base_camera_camera_base, and a
measured iiwa joint-state rate of 62.8 Hz (the 63 Hz in scenes 2/5); the README software-
architecture figure shows the MCAP -> LeRobot converter, Foxglove Studio and Rerun.io used in
scene 7. The repo contains no sample B-mode, RGB-D or MCAP data, so all frames shown are
synthesized (see below).

REAL: scene 1 is the lab photo animations/assets/liver-lab-photo.webp (KUKA LBR iiwa 7, Clarius probe holder,
two Azure Kinects). Topic and frame names, the hardware list, the 0.25 m
static probe-tip transform, easy_handeye + ArUco marker calibration, the 7 recorded
MCAP channels, the Clarius 10 fps request rate and the recorder's behaviour
(log_time = receive time, publish_time = header.stamp) are taken from
github.com/fyassine/liver_ultrasound_ros (README, TECHNICAL.md, record_mcap.py,
publish_dual_inside_moveit.launch, publish_probe_tip_tf.launch).

ILLUSTRATIVE: the doctor's voice is drawn as an 8th MCAP channel (/audio/audio) next to the
others. The repo records it as a separate WAV (rear_mic_recorder runs arecord: 44.1 kHz,
stereo, rear_mic_<time>.wav), not inside the MCAP. The waveform, chunk rate and spoken words are
synthesized. Scene 8 (why) is fully schematic, in two rows fed by the same model: a guided
trainee, and an autonomous scan started by voice. Scene 6 plays at rate 0.75 and scene 5 at 0.5 so the text can be read.
Also illustrative: the schematic robot/camera drawings, every camera view and the
B-mode image (procedural speckle with dark vessel shapes, no patient data), the
joint-angle bars, all message timestamps and jitter in scene 5, the camera frame
rate (the launch file default is 5 fps; the driver also allows 15/30), the
B-mode/camera timestamps, the +-60 ms matching tolerance, and the scan_XXX.mcap file name
(the recorder writes mcap_dataset_<time>.mcap by default). The repo does not
synchronize live: it stores every message with its own timestamps in one MCAP, and
the nearest-neighbour matching in scene 5 is what a downstream
conversion step would do (the repo does not contain that code).
"""
import sys, os, tempfile, argparse
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- rendering
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2           # S = supersampling factor
INK, MUTED, RULE, PAPER, ACC = (17, 17, 17), (116, 114, 108), (217, 214, 206), (251, 250, 247), (43, 75, 255)
WHITE = (255, 255, 255)
# desaturated stream colours (consistent across scenes)
JOINT, BASE, HAND, BMODE = (72, 118, 108), (178, 124, 62), (130, 96, 152), (160, 76, 88)
AUDIO = (52, 128, 168)
SKIN = (238, 218, 202)

T = [5.6, 6.2, 5.6, 6.6, 10.8, 5.4, 6.4, 8.0]       # scene durations (s)
SPEED = 0.8                                          # playback speed (0.8 = 25% slower)
RATE = [1, 1, 1, 1, 0.5, 0.75, 1, 1]                # extra per-scene playback rate  # scenes 5/6 slowed, to read
B = [0.0]
for d_ in T:
    B.append(B[-1] + d_)
TOTAL = B[-1]
FADE = 0.45


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def mix(c, a):
    return tuple(int(round(255 + (v - 255) * a)) for v in c)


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


FONT_FILES = _fonts()
_fc = {}


def font(kind, size):
    k = (kind, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONT_FILES[kind], int(size * S))
    return _fc[k]


class Cv:
    def __init__(self, a=1.0):
        self.im = Image.new('RGB', (W * S, H * S), WHITE)   # RGB so that RGBA draws blend
        self.d = ImageDraw.Draw(self.im, 'RGBA')
        self.a = a

    def c(self, col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a * self.a)))),)

    def line(self, p, col=INK, w=2, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        self.d.line([(x * S, y * S) for x, y in p], fill=self.c(col, a), width=int(w * S), joint='curve')

    def dline(self, p0, p1, col=RULE, w=2, a=1.0, dash=10, gap=8, frac=1.0):
        """dashed line, drawn up to fraction frac of its length"""
        p0, p1 = np.array(p0, float), np.array(p1, float)
        L = np.hypot(*(p1 - p0)) * frac
        if L < 1:
            return
        v = (p1 - p0) / np.hypot(*(p1 - p0))
        s = 0.0
        while s < L:
            e = min(L, s + dash)
            self.line([tuple(p0 + v * s), tuple(p0 + v * e)], col, w, a)
            s += dash + gap

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0, r=0):
        if self.c(INK, a)[3] < 3:
            return
        box = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(fill=self.c(fill, a) if fill else None, outline=self.c(outline, a) if outline else None, width=int(lw * S))
        if r:
            self.d.rounded_rectangle(box, radius=r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def ell(self, cx, cy, rx, ry, outline=INK, fill=None, lw=2, a=1.0):
        if self.c(INK, a)[3] < 3:
            return
        self.d.ellipse([(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S],
                       fill=self.c(fill, a) if fill else None, outline=self.c(outline, a) if outline else None, width=int(lw * S))

    def poly(self, pts, outline=INK, fill=None, lw=2, a=1.0):
        if self.c(INK, a)[3] < 3:
            return
        P = [(x * S, y * S) for x, y in pts]
        if fill:
            self.d.polygon(P, fill=self.c(fill, a))
        if outline:
            self.d.line(P + [P[0]], fill=self.c(outline, a), width=int(lw * S), joint='curve')

    def dot(self, x, y, r=6, col=ACC, a=1.0):
        self.ell(x, y, r + 2, r + 2, outline=None, fill=WHITE, a=a)
        self.ell(x, y, r, r, outline=None, fill=col, a=a)

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if self.c(col, a)[3] < 3:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def vtext(self, x, y, s, size=28, col=MUTED, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        f = font('mono', size)
        l, t, r, b = f.getbbox(s)
        tmp = Image.new('L', (r - l + 4, b - t + 4), 0)
        ImageDraw.Draw(tmp).text((2 - l, 2 - t), s, font=f, fill=255)
        tmp = tmp.rotate(90, expand=True)
        k = min(1.0, max(0.0, a * self.a))
        tmp = tmp.point(lambda v: int(v * k))
        self.im.paste(Image.new('RGB', tmp.size, tuple(col[:3])), (int(x * S - tmp.size[0] / 2), int(y * S - tmp.size[1] / 2)), tmp)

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
        self.rect(40, 36, w + 28, 50, outline=RULE, fill=PAPER, lw=2)
        self.text(54, 61, s, size=30, anchor='lm')

    def note(self, s, a=1.0):
        self.text(W - 40, 61, s, size=26, col=MUTED, anchor='rm', a=a)

    def caption(self, s, a=1.0):
        self.text(W / 2, 880, s, 'sans', 32, INK, a, anchor='mm')

    def arrow(self, x0, y0, x1, y1, col=MUTED, a=1.0, w=3, head=16):
        if self.c(col, a)[3] < 3:
            return
        self.line([(x0, y0), (x1, y1)], col, w, a)
        self.head(x0, y0, x1, y1, col, a, head)

    def head(self, x0, y0, x1, y1, col, a=1.0, head=16):
        v = np.array([x1 - x0, y1 - y0], float)
        v /= np.hypot(*v)
        n = np.array([-v[1], v[0]])
        p = np.array([x1, y1], float)
        self.d.polygon([tuple(p * S), tuple((p - head * v + head / 2 * n) * S), tuple((p - head * v - head / 2 * n) * S)], fill=self.c(col, a))

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


# ------------------------------------------------------------------ assets
def load_photo(path, width=960):
    """the lab photo, used as is (no retouching), scaled to `width` px"""
    im = Image.open(path).convert('RGB')
    return im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)


PHOTO = load_photo(os.path.join(ROOT, 'animations', 'assets', 'liver-lab-photo.webp'))   # 960 x 770
PW, PH_ = PHOTO.size


def RT(u):
    """real (playback-independent) seconds from scene seconds: rates below are quoted in real time"""
    return u * SPEED


# ---- schematic rig (side view). local coordinates 640 x 400, y down, table at y=330
TABLE_Y = 330
SHOULDER = np.array([95.0, 222.0])
L1, L2, PROBE_L = 200.0, 190.0, 100.0


def surf_y(x):
    return TABLE_Y - 62 * np.sqrt(max(1 - ((x - 330) / 105) ** 2, 0))


def tip_at(tx):
    x = 255 + 150 * tx
    return np.array([x, surf_y(x)])


def arm_pts(tip):
    Wp = tip - np.array([0, PROBE_L])
    dv = Wp - SHOULDER
    d = min(np.hypot(*dv), L1 + L2 - 1)
    ang = np.arctan2(dv[1], dv[0])
    beta = np.arccos((L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d))
    E = SHOULDER + L1 * np.array([np.cos(ang - beta), np.sin(ang - beta)])
    return Wp, E


# the arm must never look stretched: the elbow stays clearly bent over the whole sweep
_REACH = max(np.hypot(*(tip_at(x) - (0, PROBE_L) - SHOULDER)) for x in np.linspace(0, 1, 101)) / (L1 + L2)
assert _REACH <= 0.82, 'arm overstretched: %.2f of L1+L2' % _REACH


def joint_vals(tx):
    return [0.25 * np.sin(2.5 * tx), 0.6 - 0.35 * tx, 0.1 * np.cos(3 * tx), -0.8 + 0.3 * tx,
            0.2 * np.sin(2 * tx + 1), 0.5 - 0.2 * tx, 0.35 * tx - 0.1]


def rig(cv, ox, oy, k, tx=0.5, a=1.0, fov=True, hl=None):
    """draw the schematic setup; returns canvas coordinates of the interesting points.
    hl = set of parts to draw in ACC: 'arm'."""
    hl = hl or ()
    P = lambda p: (ox + p[0] * k, oy + p[1] * k)
    tip = tip_at(tx)
    Wp, E = arm_pts(tip)
    # table + phantom
    cv.line([P((0, TABLE_Y)), P((640, TABLE_Y))], INK, 3, a)
    for x in (30, 610):
        cv.line([P((x, TABLE_Y)), P((x, TABLE_Y + 44))], RULE, 3, a)
    ph = [P((330 + 105 * np.cos(t), TABLE_Y - 62 * np.sin(t))) for t in np.linspace(0, np.pi, 40)]
    cv.poly(ph, INK, SKIN, 2, a)
    # base camera tripod + camera
    cam = (590, 175)
    for lx in (556, 590, 624):
        cv.line([P((590, 205)), P((lx, TABLE_Y))], MUTED, 3, a)
    cv.line([P((590, 192)), P((590, 207))], MUTED, 7, a)              # head: camera sits on the tripod
    cv.rect(*P((545, 158)), 86 * k, 34 * k, outline=INK, fill=mix(BASE, .35), lw=2, a=a)
    cv.ell(*P((545, 175)), 7 * k, 11 * k, outline=INK, fill=WHITE, lw=2, a=a)
    if fov:
        cv.dline(P((538, 175)), P((420, 285)), RULE, 2, a, 8, 8)
        cv.dline(P((538, 175)), P((250, 300)), RULE, 2, a, 8, 8)
    # robot
    cv.rect(*P((65, 292)), 60 * k, 38 * k, outline=INK, fill=PAPER, lw=2, a=a)
    cv.rect(*P((78, 222)), 34 * k, 70 * k, outline=INK, fill=PAPER, lw=2, a=a)
    cv.line([P((78, 258)), P((112, 258))], INK, 2, a)
    ac = ACC if 'arm' in hl else INK
    for p, q in ((SHOULDER, E), (E, Wp)):
        cv.line([P(p), P(q)], ac, 19 * k, a)
        cv.line([P(p), P(q)], WHITE, 13 * k, a)
    for p in (SHOULDER, E):
        cv.ell(*P(p), 12 * k, 12 * k, outline=ac, fill=PAPER, lw=2, a=a)
    # probe + flange + eye-in-hand camera
    cv.rect(*P((Wp[0] - 11, Wp[1] + 10)), 22 * k, (tip[1] - Wp[1] - 18) * k, outline=INK, fill=WHITE, lw=2, a=a, r=4)
    cv.poly([P((tip[0] - 11, tip[1] - 9)), P((tip[0] + 11, tip[1] - 9)), P((tip[0] + 6, tip[1])), P((tip[0] - 6, tip[1]))], INK, MUTED, 2, a)
    cv.rect(*P((Wp[0] - 15, Wp[1] - 4)), 30 * k, 14 * k, outline=INK, fill=PAPER, lw=2, a=a)
    hand = (Wp[0] + 38, Wp[1] + 4)
    cv.line([P((Wp[0] + 12, Wp[1])), P((hand[0] - 20, hand[1]))], INK, 2, a)
    cv.rect(*P((hand[0] - 22, hand[1] - 11)), 50 * k, 22 * k, outline=INK, fill=mix(HAND, .35), lw=2, a=a)
    cv.ell(*P((hand[0] - 22, hand[1])), 5 * k, 8 * k, outline=INK, fill=WHITE, lw=2, a=a)
    return dict(P=P, tip=P(tip), flange=P(Wp), hand=P(hand), cam=P(cam), base=P((95, 292)), world=P((30, 345)),
                tipl=tip, Wp=Wp, E=E, camx=P((545, 175)), handl=hand)


def frame_axes(cv, x, y, s=26, col=INK, a=1.0, w=3):
    """small x (right) / z (up) axes"""
    cv.arrow(x, y, x + s, y, col, a, w, 10)
    cv.arrow(x, y, x, y - s, col, a, w, 10)
    cv.ell(x, y, 4, 4, outline=None, fill=col, a=a)


def badge(cv, x, y, n, a=1.0, col=ACC):
    cv.rect(x - 15, y - 15, 30, 30, outline=None, fill=col, a=a, r=4)
    cv.text(x, y + 1, str(n), size=26, col=WHITE, a=a, anchor='mm')


# ---- procedural views (illustrative) --------------------------------------
def view_eob(w, h, tx):
    s = 2
    im = Image.new('RGB', (w * s, h * s), (236, 234, 228)); d = ImageDraw.Draw(im)
    f = lambda x, y: (x * w * s, y * h * s)
    d.polygon([f(0, .5), f(1, .46), f(1, 1), f(0, 1)], fill=(248, 247, 243), outline=RULE)
    d.ellipse([*f(.34, .6), *f(.7, .8)], fill=(226, 198, 178))
    tipx, tipy = .42 + .2 * tx, .66
    pts = [f(.04, .62), f(.1, .12), f(.28, .1), f(tipx, tipy - .22)]
    d.line(pts, fill=(196, 194, 190), width=int(.055 * w * s), joint='curve')
    d.line([f(tipx, tipy - .22), f(tipx, tipy)], fill=(70, 70, 70), width=int(.03 * w * s))
    return np.asarray(im.resize((w, h), Image.LANCZOS))


def view_eih(w, h, tx):
    s = 2
    im = Image.new('RGB', (w * s, h * s), (246, 244, 240)); d = ImageDraw.Draw(im)
    cx = w * (1.05 - 0.95 * tx)
    d.ellipse([(cx - .62 * w) * s, .18 * h * s, (cx + .62 * w) * s, .95 * h * s], fill=(228, 202, 184))
    for i in range(-6, 12):
        x = ((i * .14 - tx * .7) % 1.5 - .2) * w
        d.line([(x * s, 0), (x * s, h * s)], fill=(238, 236, 230), width=s * 2)
    d.rectangle([.44 * w * s, .62 * h * s, .56 * w * s, h * s], fill=(70, 70, 70))
    d.rectangle([.47 * w * s, .62 * h * s, .53 * w * s, .7 * h * s], fill=(160, 160, 160))
    return np.asarray(im.resize((w, h), Image.LANCZOS))


BW_, BH_, BWIN = 1000, 270, 380
_rng = np.random.default_rng(7)
_SP = gaussian_filter(_rng.normal(size=(BH_, BW_)), (1.5, 2.4))
_SQ = gaussian_filter(_rng.normal(size=(BH_, BW_)), (1.5, 2.4))
_SPK = np.hypot(_SP, _SQ)
_SPK /= _SPK.mean()
_yy, _xx = np.mgrid[0:BH_, 0:BW_]
_TISS = 1 + 0.35 * gaussian_filter(_rng.normal(size=(BH_, BW_)), 25) / 0.02 * 0.02 * 8
_MASK = np.ones((BH_, BW_))
for vx, vy, rx, ry in [(300, 120, 46, 26), (610, 95, 30, 20), (860, 150, 52, 30)]:
    r = np.hypot((_xx - vx) / rx, (_yy - vy) / ry)
    _MASK *= 1 - 0.95 * np.clip((1.25 - r) * 3, 0, 1)
    _MASK *= 1 + 0.5 * (np.abs(_xx - vx) < rx * 1.1) * (_yy > vy) * np.exp(-np.clip(_yy - vy - ry, 0, None) / 50)
_GAIN = np.exp(-_yy / BH_ * 0.9)
_bc = {}


def bmode(w, h, tx, fr):
    key = (round(tx, 3), fr)
    if key not in _bc:
        off = int(tx * (BW_ - BWIN))
        r = np.random.default_rng(fr)
        tmp = gaussian_filter(r.normal(size=(BH_, BWIN)), (1.5, 2.4)) * 0.5
        sl = slice(off, off + BWIN)
        env = (_SPK[:, sl] + tmp).clip(0.02) * _TISS[:, sl].clip(.4) * _MASK[:, sl] * _GAIN[:, sl]
        img = np.clip((20 * np.log10(env + 1e-3) + 34) / 40, 0, 1)
        img[:8] = np.maximum(img[:8], np.linspace(.95, .4, 8)[:, None])          # skin line
        _bc.clear() if len(_bc) > 64 else None
        _bc[key] = Image.fromarray((img ** 1.5 * 215).astype(np.uint8)).convert('RGB')
    return np.asarray(_bc[key].resize((w, h), Image.LANCZOS))


def joint_bars(cv, x, y, w, h, q, a=1.0, labels=True, col=JOINT):
    n = len(q)
    rh = h / n
    for i, v in enumerate(q):
        yy = y + rh * (i + .5)
        bx0 = x + (46 if labels else 0)
        bw = w - (46 if labels else 0)
        cv.rect(bx0, yy - rh * .3, bw, rh * .6, outline=RULE, lw=1.5, a=a)
        cv.line([(bx0 + bw / 2, yy - rh * .3), (bx0 + bw / 2, yy + rh * .3)], MUTED, 1.5, a)
        e = bx0 + bw / 2 + v * bw / 2.4
        cv.rect(min(e, bx0 + bw / 2), yy - rh * .3, abs(e - bx0 - bw / 2), rh * .6, outline=None, fill=col, a=a)
        if labels:
            cv.text(x, yy, 'a%d' % (i + 1), size=26, col=MUTED, a=a, anchor='lm')


def speech_env(t):
    """deterministic speech loudness at real time t: phrases, pauses and syllables (illustrative)"""
    phrase = np.clip((np.sin(2 * np.pi * 0.85 * t + 0.9) + 0.55 * np.sin(2 * np.pi * 2.1 * t + 2.0) + 0.45) * 1.6, 0, 1)
    syl = 0.35 + 0.65 * np.abs(np.sin(2 * np.pi * 3.7 * t + 1.3 * np.sin(5.1 * t)))
    return 0.05 + 0.95 * phrase * syl


def waveform(cv, x, y, w, h, t0, t1, col=AUDIO, a=1.0, hl=None, reveal=None):
    """symmetric waveform of [t0, t1] around the mid-line y; hl = (ta, tb) slice drawn in ACC"""
    cv.line([(x, y), (x + w, y)], col, 1.5, a * .5)
    for i in range(int(w // 4) + 1):
        t = t0 + (t1 - t0) * i * 4 / w
        if reveal is not None and t > reveal:
            break
        amp = speech_env(t) * (0.55 + 0.45 * abs(np.sin(231 * t + 1.7 * np.sin(97 * t))))
        hh = max(1.0, amp * h / 2)
        inside = hl is not None and hl[0] <= t <= hl[1]
        cv.line([(x + i * 4, y - hh), (x + i * 4, y + hh)], ACC if inside else col, 2.2, a)


def mic(cv, x, y, s=1.0, col=AUDIO, a=1.0, arcs=1):
    """microphone glyph centred on the capsule; arcs = +1 right, -1 left, 0 none"""
    cv.rect(x - 8 * s, y - 16 * s, 16 * s, 28 * s, outline=col, fill=mix(col, .35), lw=2.5, a=a, r=8 * s)
    cv.line([(x + 15 * s * np.cos(t), y + 4 * s + 15 * s * np.sin(t)) for t in np.linspace(0, np.pi, 16)], col, 2.5, a)
    cv.line([(x, y + 19 * s), (x, y + 29 * s)], col, 2.5, a)
    cv.line([(x - 10 * s, y + 29 * s), (x + 10 * s, y + 29 * s)], col, 2.5, a)
    if arcs:
        for rr in (25, 35):
            cv.line([(x + arcs * rr * s * np.cos(t), y - 2 * s + rr * s * np.sin(t)) for t in np.linspace(-.6, .6, 10)], col, 2, a * .8)


def chip(cv, x, y, s, a=1.0, col=AUDIO):
    """speech bubble with a spoken word, centred on (x, y)"""
    w = font('sans', 26).getlength(s) / S + 32
    cv.rect(x - w / 2, y - 22, w, 44, outline=col, fill=PAPER, lw=2, a=a, r=22)
    cv.text(x, y, s, 'sans', 26, INK, a, anchor='mm')


def mini(cv, kind, x, y, w, h, tx, fr, a=1.0):
    if kind == 'audio':
        cv.rect(x, y, w, h, outline=RULE, lw=2, a=a)
        t1 = fr / 10.0 + 1.0
        waveform(cv, x + 8, y + h / 2, w - 16, h * .7, t1 - 1.6, t1, AUDIO, a)
        return
    if kind == 'joint':
        cv.rect(x, y, w, h, outline=RULE, lw=2, a=a)
        joint_bars(cv, x + 8, y + 6, w - 16, h - 12, joint_values(tx), a, labels=False)
        return
    arr = {'base': lambda: view_eob(w, h, tx), 'hand': lambda: view_eih(w, h, tx), 'bmode': lambda: bmode(w, h, tx, fr)}[kind]()
    cv.image(arr, x, y, w, h, a)
    cv.rect(x, y, w, h, outline=RULE, lw=2, a=a)


joint_values = joint_vals
COL = dict(joint=JOINT, base=BASE, hand=HAND, bmode=BMODE, audio=AUDIO)


# ------------------------------------------------------------------ scenes
# scene 1/2: callouts on the real photo
PHX, PHY, PHS = 40, 110, 0.9
CALL = [  # name, sub, target in photo px, label y
    ('KUKA LBR iiwa', '7-DoF arm, ROS + MoveIt', (154, 216), 190),
    ('eye-on-base Kinect', 'fixed RGB-D view', (888, 221), 300),
    ('eye-in-hand Kinect', 'RGB-D on the flange', (413, 456), 410),
    ('Clarius probe', 'wireless B-mode', (323, 566), 520),
]


MIC_PX = (357, 610)                                    # black unit on the probe holder, photo px


def photo(cv, rect, a=1.0):
    cv.image(PHOTO, *rect, a=a, resample=Image.LANCZOS)
    cv.rect(*rect, outline=RULE, lw=2, a=a)


def callouts(cv, u0, a=1.0, t=None):
    for i, (nm, sub, (px, py), ly) in enumerate(CALL):
        t0 = 1.0 + 0.6 * i if t is None else t
        g = seg(t if t is not None else u0, t0, t0 + 0.45) if t is None else 1
        g = seg(u0, t0, t0 + 0.45)
        tx_, ty_ = PHX + px * PHS, PHY + py * PHS
        ex, ey = 940, ly
        if g <= 0:
            continue
        cv.line([(tx_, ty_), (tx_ + (ex - tx_) * g, ty_ + (ey - ty_) * g)], WHITE, 5, a * .8)
        cv.line([(tx_, ty_), (tx_ + (ex - tx_) * g, ty_ + (ey - ty_) * g)], ACC, 2.5, a)
        cv.dot(tx_, ty_, 7, ACC, a)
        lt = seg(u0, t0 + 0.3, t0 + 0.8) * a
        cv.text(ex + 14, ey - 14, nm, size=26, a=lt, anchor='lm')
        cv.text(ex + 14, ey + 18, sub, 'sans', 26, MUTED, lt, anchor='lm')
    # microphone on the probe holder
    g = seg(u0, 3.4, 3.9)
    if g > 0:
        tx_, ty_ = PHX + MIC_PX[0] * PHS, PHY + MIC_PX[1] * PHS
        end = (tx_ + (916 - tx_) * g, ty_ + (646 - ty_) * g)
        cv.line([(tx_, ty_), end], WHITE, 5, a * .8)
        cv.line([(tx_, ty_), end], ACC, 2.5, a)
        cv.dot(tx_, ty_, 7, ACC, a)
        lt = seg(u0, 3.7, 4.2) * a
        mic(cv, 940, 646, 1.0, AUDIO, lt, arcs=0)
        cv.text(976, 636, 'microphone', size=26, a=lt, anchor='lm')
        cv.text(976, 668, "the doctor's voice", 'sans', 26, MUTED, lt, anchor='lm')


def scene1(cv, u):
    cv.tag('1 · the lab')
    photo(cv, (PHX, PHY, PW * PHS, PH_ * PHS), seg(u, 0.1, 0.8))
    callouts(cv, u)
    cv.caption('A robot arm scans, two RGB-D cameras watch, a microphone records the doctor.', seg(u, 3.9, 4.6))
    cv.note('real photo', seg(u, 0.3, 0.8))


LANES = [  # key, topic, rate label, real rate Hz, phase, jitter
    ('joint', '/iiwa/state/JointPosition', '63 Hz', 62.8, 0.003, 0.0004),
    ('base', '/base_camera/rgb/image_raw', '5 fps', 5, 0.071, 0.004),
    ('hand', '/hand_camera/rgb/image_raw', '5 fps', 5, 0.10, 0.004),
    ('bmode', '/clarius/bmode', '10 fps, Wi-Fi', 10, 0.021, 0.012),
    ('audio', '/audio/audio', '44.1 kHz', 20, 0.013, 0.001),      # 20 chunks/s, illustrative
]


def ticks(key, t0, t1, seed=3):
    """deterministic tick times of a lane in [t0, t1] (real seconds)"""
    _, _, _, rate, ph, jit = [l for l in LANES if l[0] == key][0]
    n0, n1 = int(np.floor((t0 - ph) * rate)) - 1, int(np.ceil((t1 - ph) * rate)) + 1
    out = []
    for n in range(n0, n1 + 1):
        r = np.random.default_rng(1000 * (list('jbhma').index(key[0])) + n % 100000 + 7)
        t = ph + n / rate + r.uniform(-jit, jit)
        if t0 <= t <= t1:
            out.append(t)
    return out


def scene2(cv, u):
    cv.tag('2 · sensors')
    e = seg(u, 0.1, 1.5)                                  # photo -> schematic morph
    big = (PHX, PHY, PW * PHS, PH_ * PHS)
    small = (40, 250, 544, round(544 * PH_ / PW))
    rect = tuple(b0 + (b1 - b0) * e for b0, b1 in zip(big, small))
    photo(cv, rect, 1 - seg(u, 0.6, 1.5))
    callouts(cv, 99, 1 - seg(u, 0.0, 0.5))
    cap1 = 1 - seg(u, 0.0, 0.4)
    cv.caption('A robot arm scans, two RGB-D cameras watch, a microphone records the doctor.', cap1)
    cv.note('real photo to schematic', 1 - seg(u, 0.6, 1.0))
    ra = seg(u, 0.9, 1.7)
    tx = 0.5
    r = rig(cv, 46, 300, 0.84, tx, ra)
    cv.text(46, 230, 'the same setup, as a sketch', 'sans', 28, MUTED, ra)
    person(cv, 150, 750, 0.7, INK, PAPER, ra)
    mic(cv, 232, 700, 1.0, AUDIO, ra, arcs=-1)
    cv.text(272, 712, "the doctor's voice", 'sans', 26, MUTED, ra, anchor='lm')
    srcs = {'joint': r['P'](SHOULDER), 'base': r['camx'], 'hand': r['hand'], 'bmode': r['tip'], 'audio': (232, 696)}
    laneY = [130, 262, 394, 526, 658]
    LX = 640
    for i, (key, topic, rate, hz, ph, jit) in enumerate(LANES):
        t0 = 1.6 + 0.55 * i
        g = seg(u, t0, t0 + 0.5)
        if g <= 0:
            continue
        y = laneY[i]
        col = COL[key]
        sx, sy = srcs[key]
        cv.dot(sx, sy, 7, col, g)
        mini(cv, key, LX, y + 4, 110, 76, 0.5, int(RT(u) * 10), g)
        cv.rect(LX, y + 4, 110, 76, outline=col, lw=2.5, a=g)
        cv.text(LX + 126, y + 18, topic, size=26, col=INK, a=g, anchor='lm')
        cv.text(1240, y + 46, rate, 'sans', 26, col, g, anchor='rm')
        # moving tick strip (0.6 s window)
        sx0, sx1 = LX + 126, 1240
        tn = RT(u)
        if key == 'audio':
            waveform(cv, sx0, y + 74, sx1 - sx0, 26, tn - 2.0, tn, col, g)
            continue
        cv.line([(sx0, y + 80), (sx1, y + 80)], RULE, 2, g)
        win = 0.6
        for t in ticks(key, tn - win, tn):
            xx = sx1 - (tn - t) / win * (sx1 - sx0)
            hh = 8 if key == 'joint' else 16
            cv.line([(xx, y + 80), (xx, y + 80 - hh)], col, 2.5 if key != 'joint' else 1.5, g)
    cv.caption('Two cameras, a probe, 7 joints and a voice: five clocks, five rates.', seg(u, 1.8, 2.6))


def tree_rows():
    return [('world', 'static', 0), ('iiwa_link_0', 'robot base', 0), ('iiwa_link_ee', 'forward kinematics', 1),
            ('clarius_probe_tip', 'static, +0.25 m', 2), ('hand_camera_camera_base', 'hand-eye, eye-in-hand', 2),
            ('base_camera_camera_base', 'hand-eye, eye-on-base', 1)]


def inset(cv, r, ra):
    """zoom on the flange: frames 3, 4, 5 each get their own side"""
    a = ra[2]
    if a <= 0:
        return
    fx, fy = r['flange'][0] + 20, r['flange'][1] + 2
    X, Y, Wd, Ht = 380, 100, 392, 222
    cv.ell(fx, fy, 50, 50, outline=MUTED, lw=2, a=a)
    cv.line([(fx - 36, fy - 36), (X, Y + Ht)], RULE, 2, a)
    cv.line([(fx + 45, fy - 22), (X + Wd, Y + Ht)], RULE, 2, a)
    cv.rect(X, Y, Wd, Ht, outline=MUTED, fill=WHITE, lw=2, a=a, r=10)
    # probe, flange and eye-in-hand camera, about 2.5x
    cv.rect(483, 188, 54, 90, outline=INK, fill=WHITE, lw=2, a=a, r=8)
    cv.poly([(483, 278), (537, 278), (525, 298), (495, 298)], INK, MUTED, 2, a)
    cv.rect(472, 152, 76, 36, outline=INK, fill=PAPER, lw=2, a=a)
    cv.line([(548, 170), (600, 170)], INK, 3, a)
    cv.rect(600, 144, 110, 54, outline=INK, fill=mix(HAND, .35), lw=2, a=a)
    cv.ell(600, 171, 11, 19, outline=INK, fill=WHITE, lw=2, a=a)
    frame_axes(cv, 500, 176, 30, ACC, a)
    badge(cv, 448, 170, 3, a)
    g = ra[3]
    if g > 0:
        pts = [(478, 188), (464, 204), (464, 298), (488, 298)]
        cv.line(pts, ACC, 3, g)
        cv.head(*pts[-2], *pts[-1], ACC, g, 12)
        cv.text(454, 250, '+0.25 m', size=26, col=ACC, a=g, anchor='rm')
        frame_axes(cv, 510, 296, 30, ACC, g)
        badge(cv, 564, 298, 4, g)
    g = ra[4]
    if g > 0:
        pts = [(528, 152), (528, 126), (652, 126), (652, 142)]
        cv.line(pts, ACC, 3, g)
        cv.head(*pts[-2], *pts[-1], ACC, g, 12)
        frame_axes(cv, 650, 176, 30, ACC, g)
        badge(cv, 740, 171, 5, g)


def scene3(cv, u):
    cv.tag('3 · calibration')
    k = 1.0
    ox, oy = 22, 250
    r = rig(cv, ox, oy, k, 0.5, 1.0)
    P = r['P']
    rows = tree_rows()
    ra = [seg(u, 0.5 + 0.5 * i, 0.9 + 0.5 * i) for i in range(6)]
    # frame positions (canvas); frames 3-5 are detailed in the inset
    pos = [P((38, 346)), P((95, 296)), r['flange'], r['tip'], r['hand'], r['camx']]
    if ra[1] > 0:
        pts = [(pos[0][0] + 10, pos[0][1]), (pos[1][0] - 10, pos[0][1]), (pos[1][0] - 10, pos[1][1] + 8)]
        cv.line(pts, ACC, 3, ra[1])
        cv.head(*pts[-2], *pts[-1], ACC, ra[1], 14)
    if ra[2] > 0:
        cv.line([P(SHOULDER), P(r['E']), P(r['Wp'])], ACC, 3.5, ra[2])
    if ra[5] > 0:
        yb = P((0, 372))[1]
        cv.line([(pos[1][0] - 8, pos[1][1] + 10), (pos[1][0] - 8, yb), (pos[5][0] + 60, yb), (pos[5][0] + 60, pos[5][1] + 20)], ACC, 3, ra[5])
        cv.head(pos[5][0] + 60, pos[5][1] + 50, pos[5][0] + 60, pos[5][1] + 22, ACC, ra[5], 14)
    for i, (bx, by) in ((0, (-6, 26)), (1, (-34, -6)), (5, (72, -38))):
        if ra[i] > 0:
            frame_axes(cv, pos[i][0], pos[i][1], 26, ACC, ra[i])
            badge(cv, pos[i][0] + bx, pos[i][1] + by, i + 1, ra[i])
    inset(cv, r, ra)
    # tree
    tx0, ty0 = 800, 180
    cv.text(tx0, ty0 - 40, 'tf chain', size=26, col=MUTED, a=seg(u, 0.3, 0.8), anchor='lm')
    for i, (nm, sub, ind) in enumerate(rows):
        y = ty0 + 22 + i * 66
        a = ra[i]
        x = tx0 + 28 * ind
        badge(cv, x + 15, y, i + 1, a)
        cv.text(x + 40, y - 2, nm, size=26, a=a, anchor='lm')
        cv.text(x + 40, y + 28, sub, 'sans', 26, MUTED, a, anchor='lm')
        if ind:
            cv.line([(tx0 + 28 * (ind - 1) + 15, y - 40), (tx0 + 28 * (ind - 1) + 15, y), (x, y)], RULE, 2, a)
    ma = seg(u, 3.4, 3.9)
    mic(cv, tx0 + 15, ty0 + 22 + 6 * 66, 0.75, AUDIO, ma, arcs=0)
    cv.text(tx0 + 40, ty0 + 20 + 6 * 66, 'microphone', size=26, col=MUTED, a=ma, anchor='lm')
    cv.text(tx0 + 40, ty0 + 50 + 6 * 66, 'no pose, time stamps only', 'sans', 26, MUTED, ma, anchor='lm')
    # steps
    st = ['marker pose in camera', 'robot pose from FK', 'solve  AX = XB']
    sx = [40, 460, 880]
    for i, s in enumerate(st):
        a = seg(u, 3.3 + 0.35 * i, 3.8 + 0.35 * i)
        cv.rect(sx[i], 700, 360, 64, outline=RULE, fill=PAPER, lw=2, a=a, r=6)
        cv.text(sx[i] + 180, 733, s, 'sans', 30, INK, a, anchor='mm')
        if i:
            cv.arrow(sx[i] - 52, 732, sx[i] - 8, 732, MUTED, a, 3, 12)
    cv.text(40, 800, 'easy_handeye · ArUco marker 582 (8.3 cm) · MoveIt', size=26, col=MUTED, a=seg(u, 3.8, 4.4))
    cv.caption('Hand-eye calibration puts every sensor into one common frame.', seg(u, 3.4, 4.1))
    cv.note('real frame names', seg(u, 0.3, 0.8))


def scene4(cv, u):
    cv.tag('4 · scanning')
    tx = seg(u, 0.7, 5.5)
    fr = int(RT(u) * 10)                         # 10 B-mode frames per real second
    k = 0.8
    r = rig(cv, 50, 130, k, tx, 1.0)
    P = r['P']
    # trail
    xs = np.linspace(0, tx, 30)
    if tx > 0.02:
        cv.line([P(tip_at(x)) for x in xs], ACC, 4)
    cv.dline(P(tip_at(0)), P(tip_at(1)), RULE, 2, 0.0)
    cv.text(50, 436, 'MoveIt path along the phantom', 'sans', 26, MUTED, anchor='lm')
    # joint panel
    jx, jy = 690, 128
    cv.text(jx, jy, '/iiwa/state/JointPosition', size=26, a=1, anchor='lm')
    cv.rect(jx, jy + 24, 550, 280, outline=RULE, lw=2)
    joint_bars(cv, jx + 14, jy + 36, 520, 256, joint_vals(tx))
    cv.text(jx + 550, jy + 318, 'joint angle (rad)', size=26, col=MUTED, anchor='rm')
    # the doctor dictates while scanning
    person(cv, 606, P((0, TABLE_Y))[1], 0.85, INK, PAPER)
    mic(cv, 660, 292, 0.9, AUDIO, seg(u, 0.4, 0.9), arcs=-1)
    # views
    pw, ph = 280, 210
    labs = [('eye-on-base', 'base', BASE), ('eye-in-hand', 'hand', HAND), ('B-mode · 10 fps', 'bmode', BMODE),
            ('voice · 44.1 kHz', 'audio', AUDIO)]
    for i, (lab, key, col) in enumerate(labs):
        x = 40 + 306 * i
        cv.text(x, 518, lab, size=26, a=1, anchor='lm')
        if key == 'audio':
            tn = RT(u)
            waveform(cv, x + 10, 540 + ph / 2, pw - 20, 150, tn - 1.0, tn + 1.0, AUDIO, reveal=tn)
            cv.line([(x + pw / 2, 552), (x + pw / 2, 540 + ph - 12)], ACC, 2.5)
        else:
            mini(cv, key, x, 540, pw, ph, tx, fr)
        cv.rect(x, 540, pw, ph, outline=col, lw=3)
    cv.text(652 + pw, 776, 'synthetic speckle', size=26, col=MUTED, anchor='rm')
    for word, t0, t1 in (('right lobe', 1.1, 2.6), ('hold still', 2.8, 4.2), ('next view', 4.4, 6.2)):
        chip(cv, 958 + pw / 2, 784, word, seg(u, t0, t0 + 0.25) * (1 - seg(u, t1 - 0.2, t1)))
    cv.caption('The robot sweeps the probe while every stream keeps recording.', seg(u, 1.0, 1.8))
    cv.note('illustrative')


# ---- scene 5: synchronization timeline
TOL = 0.06
X0, PXS = 500, 740.0
LY = {'joint': 200, 'base': 300, 'hand': 400, 'bmode': 500, 'audio': 600}
REFKEY = 'hand'


def sync_data():
    ts = {k: ticks(k, 0.0, 1.0) for k in LY}
    ts['bmode'] = [t for t in ts['bmode'] if not (0.60 < t < 0.78)]        # Wi-Fi drop-out
    refs = ticks('hand', 0.04, 0.97)
    res = []
    for tr in refs:
        row = {}
        for k in LY:
            if k == REFKEY:
                row[k] = (tr, 0.0)
                continue
            j = int(np.argmin(np.abs(np.array(ts[k]) - tr)))
            row[k] = (ts[k][j], ts[k][j] - tr)
        ok = all(abs(v[1]) <= TOL for v in row.values())
        res.append((tr, row, ok))
    return ts, res


SYNC_TS, SYNC_RES = sync_data()
tX = lambda t: X0 + t * PXS


def scene5(cv, u):
    cv.tag('5 · synchronization')
    La = seg(u, 0.2, 0.8)
    for key, topic, rate, *_ in LANES:
        y = LY[key]
        col = COL[key]
        cv.text(40, y - 16, topic, size=26, a=La, anchor='lm')
        lab = rate + (' · reference clock' if key == REFKEY else '')
        cv.text(40, y + 20, lab, 'sans', 26, col, La, anchor='lm')
        cv.line([(X0, y), (X0 + PXS, y)], RULE, 2, La)
    # time axis
    ya = 650
    cv.line([(X0, ya), (X0 + PXS, ya)], MUTED, 2, La)
    for i in range(0, 11):
        t = i / 10
        cv.line([(tX(t), ya), (tX(t), ya + (10 if i % 2 == 0 else 6))], MUTED, 2, La)
        if i % 2 == 0:
            cv.text(tX(t), ya + 14, '%g' % t, size=26, col=MUTED, a=La, anchor='ma')
    cv.text(40, ya + 4, 'ROS time (s)', size=26, col=MUTED, a=La, anchor='lm')
    # phase A: scan line populates ticks
    sw = seg(u, 0.9, 3.3)
    tscan = sw
    m0 = 3.7
    nref = len(SYNC_RES)
    step = 1.2
    # phase B: matching one reference at a time
    cur = -1
    for i in range(nref):
        if u >= m0 + i * step:
            cur = i
    if cur >= 0:
        loc = u - (m0 + cur * step)
        tref = SYNC_RES[cur][0]
        prev = SYNC_RES[cur - 1][0] if cur > 0 else 0.0
        tscan = prev + (tref - prev) * seg(loc, 0, 0.45) if cur > 0 else tref * seg(loc, 0, 0.45) + 0 * 0
        if cur == 0:
            tscan = 1.0 + (tref - 1.0) * seg(loc, 0, 0.45)
    for key in LY:
        y = LY[key]
        col = COL[key]
        if key == 'audio':
            waveform(cv, X0, y, PXS, 46, 0.0, 1.0, col, reveal=tscan if cur < 0 else None)
            if cur >= 0 and u >= m0 + cur * step + 0.45 and SYNC_RES[cur][2]:
                tr = SYNC_RES[cur][0]
                waveform(cv, X0, y, PXS, 46, 0.0, 1.0, col, hl=(tr - TOL, tr + TOL))
                right = tr < 0.5
                cv.text(tX(tr + TOL) + 8 if right else tX(tr - TOL) - 8, y - 36, 'audio slice', size=26, col=ACC,
                        anchor='lm' if right else 'rm')
            continue
        for t in SYNC_TS[key]:
            a = seg(tscan if (cur < 0) else 1.0, t, t + 0.02) if cur < 0 else 1.0
            if a <= 0:
                continue
            hh = 12 if key == 'joint' else 30
            ln = 1.5 if key == 'joint' else 3.5
            matched = False
            cv.line([(tX(t), y - hh / 2), (tX(t), y + hh / 2)], col, ln, a)
    # stamp note
    if u < m0 - 0.2:
        cv.text(40, 760, 'every message is stamped with ROS time (header.stamp) on arrival', 'sans', 30, INK, seg(u, 1.0, 1.6) * (1 - seg(u, m0 - 0.6, m0 - 0.2)))
    # finished samples
    for i, (tr, row, ok) in enumerate(SYNC_RES):
        t0 = m0 + i * step
        if u < t0 + 0.45:
            continue
        done = u >= t0 + step or i < cur
        a_pick = seg(u, t0 + 0.45, t0 + 0.8)
        col = ACC if ok else RULE
        if i == cur:
            cv.rect(tX(tr - TOL), 168, 2 * TOL * PXS, 462, outline=col if ok else MUTED, fill=ACC if ok else MUTED, lw=2, a=0.10 * seg(u, t0 + .3, t0 + .6) if False else 0.10)
        elif not ok:
            cv.rect(tX(tr - TOL), 168, 2 * TOL * PXS, 462, outline=MUTED, fill=MUTED, lw=1.5, a=0.05)
        ys = [LY[k] for k in LY]
        xs = []
        for key in LY:
            if key == 'audio':
                continue
            tm, dt = row[key]
            inside = abs(dt) <= TOL
            c2 = ACC if (ok and inside) else (MUTED if not inside else ACC)
            if not ok:
                c2 = MUTED
            y = LY[key]
            hh = 20 if key == 'joint' else 40
            cv.rect(tX(tm) - 9, y - hh / 2 - 4, 18, hh + 8, outline=c2, lw=3, a=a_pick if inside or True else 0)
            if not inside and i == cur:
                cv.text(tX(tm), y + 30, '%+d ms' % round(dt * 1000), size=26, col=MUTED, a=a_pick, anchor='ma')
            xs.append(tX(tm))
        if ok:
            cv.line([(tX(tr), LY['joint']), (tX(tr), LY['audio'])], ACC, 3, a_pick * .8)
            for key in LY:
                tm, dt = row[key]
                if key not in (REFKEY, 'joint', 'audio'):
                    cv.text(tX(tm) + (14 if (dt >= 0 and tX(tm) < 1110) else -14), LY[key] + 34, '%+d ms' % round(dt * 1000), size=26, col=ACC, a=a_pick, anchor='lm' if (dt >= 0 and tX(tm) < 1110) else 'rm') if i == cur else None
        else:
            cv.text(tX(tr), LY['bmode'] + 64, '✗', size=26, col=MUTED, a=a_pick, anchor='ma') if False else None
    # scan line
    if tscan < 1.0 or cur >= 0:
        sa = 1.0
        cv.line([(tX(tscan), 168), (tX(tscan), 630)], ACC, 3, sa)
    # status box
    if cur >= 0:
        tr, row, ok = SYNC_RES[cur]
        loc = u - (m0 + cur * step)
        a = seg(loc, 0.5, 0.9)
        cv.text(40, 752, 'sample %d · reference stamp %.2f s · window ±%d ms' % (cur + 1, tr, int(TOL * 1000)), size=28, a=1, anchor='lm')
        if ok:
            txt = 'nearest neighbour in every lane within ±%d ms  :  matched tuple' % int(TOL * 1000)
        else:
            txt = 'no B-mode frame within ±%d ms (Wi-Fi gap)  :  sample dropped' % int(TOL * 1000)
        cv.text(40, 800, txt, 'sans', 30, ACC if ok else MUTED, a, anchor='lm')
        nm = sum(1 for j, r_ in enumerate(SYNC_RES) if j <= cur and (j < cur or loc > 0.8) and r_[2])
        cv.text(1240, 752, 'matched %d / %d' % (nm, cur + 1 if loc > 0.8 else cur), size=28, col=INK, anchor='rm')
    cv.caption('Match each message to the nearest reference frame within a time window.', seg(u, 3.5, 4.2))
    cv.note('illustrative timing')


# ---- scene 6: recording into one MCAP
CH = [('/iiwa/state/JointPosition', 'joint'), ('/iiwa/state/JointPosition_standard', 'joint'),
      ('/base_camera/rgb/image_raw', 'base'), ('/base_camera/depth_to_rgb/image_raw', 'base'),
      ('/hand_camera/rgb/image_raw', 'hand'), ('/hand_camera/depth_to_rgb/image_raw', 'hand'),
      ('/clarius/bmode', 'bmode'), ('/audio/audio', 'audio')]
RATES = {'joint': 100, 'base': 5, 'hand': 5, 'bmode': 10}


def scene6(cv, u):
    cv.tag('6 · recording')
    FX, FY, FW, FH = 790, 160, 450, 522
    ra = seg(u, 0.2, 0.8)
    cv.text(FX + FW / 2, 128, 'scan_XXX.mcap', size=30, a=ra, anchor='mm')
    cv.rect(FX, FY, FW, FH, outline=INK, fill=PAPER, lw=3, a=ra, r=8)
    cv.rect(FX + 20, FY + 22, FW - 40, 40, outline=RULE, lw=2, a=ra)
    cv.text(FX + FW / 2, FY + 43, 'MCAP header', size=26, col=MUTED, a=ra, anchor='mm')
    # chunks
    nch = 5
    prog = seg(u, 1.0, 4.2) * nch
    for c in range(nch):
        cx = FX + 20 + c * 82
        cv.rect(cx, FY + 84, 72, 172, outline=RULE, lw=2, a=ra)
        f = min(1, max(0, prog - c))
        for b, (_, key) in enumerate(CH):
            by = FY + 90 + b * 20.5
            cv.rect(cx + 4, by, 64 * f, 16, outline=None, fill=COL[key], a=ra * .9)
    cv.text(FX + 20, FY + 278, 'data: chunks of messages', 'sans', 26, MUTED, ra * seg(u, 1.2, 1.8), anchor='lm')
    sa = seg(u, 4.0, 4.8)
    parts = [('chunk + message index', 310), ('schemas · channels · stats', 368), ('footer', 426)]
    for s, y in parts:
        cv.rect(FX + 20, FY + y, FW - 40, 44, outline=ACC, lw=2.5, a=sa)
        cv.text(FX + FW / 2, FY + y + 23, s, 'sans', 28, INK, sa, anchor='mm')
    cv.text(FX + FW / 2, FY + 482, 'indexed: seek to any time', 'sans', 26, ACC, sa, anchor='mm') if False else None
    # channel rows + flowing messages
    tn = RT(u)
    for i, (topic, key) in enumerate(CH):
        a = seg(u, 0.1 + 0.12 * i, 0.5 + 0.12 * i)
        y = 170 + i * 66
        cv.dot(48, y, 7, COL[key], a)
        cv.text(70, y, topic, size=26, a=a, anchor='lm')
        x0, x1 = 640, FX
        cv.line([(x0, y), (x1, y)], RULE, 2, a)
        cv.line([(x1, y), (x1 + 0, y)], RULE, 2, a)
        for t in ticks(key, tn - 0.5, tn):
            xx = x1 - (tn - t) / 0.5 * (x1 - x0)
            if key == 'joint':
                if int(t * 100) % 2:
                    continue
            cv.line([(xx, y - 9), (xx, y + 9)], COL[key], 2.5, a * seg(u, 0.8, 1.2) * (1 - seg(u, 4.2, 4.6)))
    cv.text(40, 700, 'each message: topic · log_time (receive) · publish_time (header.stamp)', size=26, col=MUTED, a=seg(u, 2.8, 3.4))
    cv.text(40, 756, 'ROS Noetic · mcap_ros1 writer · python', size=26, col=MUTED, a=seg(u, 3.2, 3.8)) if False else None
    cv.caption('Everything lands in one indexed, self-describing file per scan.', seg(u, 3.4, 4.2))
    cv.note('real topics · audio channel illustrative', seg(u, 0.3, 0.8))


def scene7(cv, u):
    cv.tag('7 · dataset')
    ra = seg(u, 0.1, 0.6)
    TX0, TX1 = 100, 1180
    cv.text(TX0, 126, 'scan_XXX.mcap', size=26, a=ra, anchor='lm')
    cv.text(TX1, 126, 'replay timeline', 'sans', 26, MUTED, ra, anchor='rm')
    keys = ['joint', 'base', 'hand', 'bmode', 'audio']
    for i, key in enumerate(keys):
        y = 160 + i * 28
        cv.line([(TX0, y), (TX1, y)], RULE, 2, ra)
        if key == 'audio':
            waveform(cv, TX0, y, TX1 - TX0, 24, 0.0, 9.0, COL[key], ra)
            continue
        dens = {'joint': 260, 'base': 40, 'hand': 40, 'bmode': 80}[key]
        r = np.random.default_rng(i)
        for t in np.sort(r.uniform(0, 1, dens)):
            cv.line([(TX0 + t * (TX1 - TX0), y - 8), (TX0 + t * (TX1 - TX0), y + 8)], COL[key], 1.5, ra * .8)
    sx = TX0 + (TX1 - TX0) * (0.26 + 0.2 * seg(u, 0.6, 2.0))
    cv.line([(sx, 140), (sx, 300)], ACC, 3, ra)
    cv.dot(sx, 140, 6, ACC, ra)
    cv.text(sx + 14, 124, 't = %.1f s' % (62 * (0.26 + 0.2 * seg(u, 0.6, 2.0))), size=26, col=ACC, a=ra, anchor='lm')
    ca = seg(u, 2.0, 2.7)
    cx, cw = 70, 1140
    cv.line([(sx, 300), (cx + 40, 340)], ACC, 2, ca * .6)
    cv.line([(sx, 300), (cx + cw - 40, 340)], ACC, 2, ca * .6)
    cv.rect(cx, 340, cw, 330, outline=ACC, fill=PAPER, lw=3, a=ca, r=8)
    cv.text(cx + 24, 366, 'one synchronized sample', 'sans', 30, INK, ca, anchor='lm')
    cv.text(cx + cw - 24, 366, 'aligned to the same timestamp', 'sans', 26, MUTED, ca, anchor='rm')
    pw, ph = 200, 188
    items = [('joint', 'iiwa pose'), ('base', 'eye-on-base'), ('hand', 'eye-in-hand'), ('bmode', 'B-mode'), ('audio', 'voice')]
    for i, (key, lab) in enumerate(items):
        a = seg(u, 2.3 + 0.25 * i, 2.8 + 0.25 * i)
        x = cx + 26 + i * (pw + 22)
        mini(cv, key, x, 402, pw, ph, 0.45, 36, a)
        cv.rect(x, 402, pw, ph, outline=COL[key], lw=3, a=a)
        cv.text(x + pw / 2, 622, lab, size=26, a=a, anchor='mm')
    fa = seg(u, 3.5, 4.1)
    cv.line([(W / 2, 672), (W / 2, 716)], MUTED, 2.5, fa)
    cv.text(W / 2 + 16, 694, 'MCAP converter', 'sans', 26, MUTED, fa, anchor='lm')
    chips = [('Foxglove Studio', 'replay'), ('Rerun.io', 'visualize'), ('LeRobot dataset', 'train')]
    cxs = [230, 640, 1050]
    cv.line([(cxs[0], 716), (cxs[2], 716)], MUTED, 2.5, fa)
    for i, (s_, sub) in enumerate(chips):
        a = seg(u, 3.9 + 0.3 * i, 4.4 + 0.3 * i)
        cv.arrow(cxs[i], 716, cxs[i], 764, MUTED, a, 2.5, 12)
        cv.rect(cxs[i] - 150, 770, 300, 60, outline=INK, lw=2.5, a=a, r=6)
        cv.text(cxs[i], 800, s_, size=26, a=a, anchor='mm')
    cv.caption('Each scan becomes one replayable, synchronized dataset.', seg(u, 3.4, 4.1))
    cv.note('real pipeline · illustrative frames', ra)


def person(cv, x, y, s=1.0, col=INK, fill=PAPER, a=1.0):
    """standing person (circle head + rounded torso); (x, y) = bottom centre"""
    cv.rect(x - 27 * s, y - 76 * s, 54 * s, 76 * s, outline=col, fill=fill, lw=3, a=a, r=20 * s)
    cv.ell(x, y - 98 * s, 19 * s, 19 * s, outline=col, fill=fill, lw=3, a=a)


# scene 8 geometry (motivation, fully schematic)
S8_RX, S8_RY = 150, 80


def s8_dome_y(cx, ty, x):
    return ty - S8_RY * np.sqrt(max(1 - ((x - cx) / S8_RX) ** 2, 0))


def s8_jit(tx):
    return 0.5 * np.sin(29 * tx + 2), 0.6 * np.sin(37 * tx) + 0.4 * np.sin(83 * tx + 1) - 1.0


def s8_pos(cx, ty, tx, amp=0.0):
    x = cx - 115 + 230 * tx
    dx, dy = s8_jit(tx)
    return np.array([x + amp * dx, s8_dome_y(cx, ty, x) + amp * dy])


def s8_probe(cv, tip, col=INK, a=1.0, body=WHITE):
    top = (tip[0], tip[1] - 95)
    cv.line([(tip[0], tip[1] - 12), top], col, 16, a)
    cv.line([(tip[0], tip[1] - 12), (top[0], top[1] + 3)], body, 11, a)
    cv.poly([(tip[0] - 9, tip[1] - 12), (tip[0] + 9, tip[1] - 12), (tip[0] + 5, tip[1]), (tip[0] - 5, tip[1])], col, MUTED, 2, a)
    return top


def s8_station(cv, cx, ty, pcol, a):
    """trainee standing behind the table and phantom; returns their shoulder point"""
    px = cx - 95
    person(cv, px, ty, 1.5, pcol, PAPER, a)
    cv.line([(cx - 190, ty), (cx + 190, ty)], INK, 3, a)
    for x in (cx - 170, cx + 170):
        cv.line([(x, ty), (x, ty + 34)], RULE, 3, a)
    ph = [(cx + S8_RX * np.cos(t), ty - S8_RY * np.sin(t)) for t in np.linspace(0, np.pi, 50)]
    cv.poly(ph, INK, SKIN, 2, a)
    return np.array([px + 36, ty - 100])


def s8_panel(cv, x, y, w, h, tx, fr, sharp, a):
    """B-mode panel: blurry/low contrast (sharp=0) -> crisp (sharp=1)"""
    if a <= 0:
        return
    crisp = bmode(w, h, tx, fr)
    if sharp < 1:
        arr = gaussian_filter(crisp.astype(float), (4, 4, 0))
        m = arr.mean()
        arr = np.clip(m + (arr - m) * 0.5, 0, 255).astype(np.uint8)
        cv.image(arr, x, y, w, h, a)
    if sharp > 0:
        cv.image(crisp, x, y, w, h, a * sharp)
    cv.rect(x, y, w, h, outline=RULE, lw=2, a=a)


def check(cv, x, y, g, a=1.0):
    """tick mark drawn in two strokes"""
    if g <= 0:
        return
    cv.line([(x - 14, y), (x - 4, y + 11)], ACC, 5, a * min(1, g * 2))
    cv.line([(x - 4, y + 11), (x + 16, y - 12)], ACC, 5, a * max(0, g * 2 - 1))


def s8_net(cv, cx0, cy0, a, pulse):
    cols = [(-56, 3), (0, 4), (56, 3)]
    nodes = [[(cx0 + dx, cy0 + (j - (n - 1) / 2) * 28) for j in range(n)] for dx, n in cols]
    cv.rect(cx0 - 90, cy0 - 66, 180, 132, outline=RULE, fill=PAPER, lw=2, a=a, r=12)
    for c in range(2):
        for p in nodes[c]:
            for q in nodes[c + 1]:
                cv.line([p, q], RULE, 1.5, a)
    for c, col_ in enumerate(nodes):
        g = min(1.0, max(0.0, pulse * 3 - c))
        for p in col_:
            cv.ell(p[0], p[1], 7, 7, outline=MUTED if g < .5 else ACC, fill=ACC if g > .5 else PAPER, lw=2, a=a)


def s8_mcap(cv, x, y, a):
    cv.rect(x - 28, y - 36, 56, 72, outline=INK, fill=PAPER, lw=2.5, a=a, r=5)
    for i, key in enumerate(('joint', 'base', 'hand', 'bmode', 'audio')):
        cv.rect(x - 18, y - 28 + i * 12, 36, 7, outline=None, fill=COL[key], a=a)


def scene8(cv, u):
    cv.tag('8 · why')
    fr = int(RT(u) * 10)
    NX, NY, BY = 150, 480, 780                      # model centre; table height of the autonomous row
    # expert recordings -> model
    mv = seg(u, 0.3, 1.0)
    s8_mcap(cv, NX, 260 + 170 * mv, seg(u, 0.0, 0.3) * (1 - seg(u, 0.85, 1.1)))
    s8_net(cv, NX, NY, seg(u, 0.1, 0.6), seg(u, 0.9, 1.7))

    # ---- top: the model guides a trainee
    ra = seg(u, 1.1, 1.6)
    cx, ty = 560, 400
    if ra > 0:
        cv.text(300, 140, 'guided trainee', size=28, a=ra, anchor='lm')
        cv.arrow(NX, NY - 70, 268, 330, ACC, seg(u, 1.5, 2.0), 3, 14)
        trail = seg(u, 1.4, 2.9)
        e = seg(u, 3.2, 4.3)                        # trainee eases onto the target pose
        txn = trail if u < 3.2 else 1.0 + (0.55 - 1.0) * e
        sh = s8_station(cv, cx, ty, MUTED, ra)
        if trail > 0.01:
            cv.line([tuple(s8_pos(cx, ty, x, 14)) for x in np.linspace(0, trail, 90)], MUTED, 3, ra * (1 - 0.7 * e))
        ga = seg(u, 2.8, 3.2) * (1 - e * 0.6)
        if ga > 0:
            top = s8_probe(cv, s8_pos(cx, ty, 0.55), ACC, ga * 0.4)
            cv.dline((272, 322), (top[0] - 14, top[1]), ACC, 3, ga, 12, 9)
            cv.head(272, 322, top[0] - 14, top[1], ACC, ga, 14)
        topn = s8_probe(cv, s8_pos(cx, ty, txn, 14 * (1 - e)), INK, ra)
        elbow = ((sh[0] + topn[0]) / 2, max(sh[1], topn[1]) + 22)
        cv.line([tuple(sh), elbow, (topn[0], topn[1] + 24)], MUTED, 7, ra)
        s8_panel(cv, 880, 230, 340, 190, txn, fr, seg(u, 3.5, 4.3), ra)
        if e > 0:
            cv.rect(880, 230, 340, 190, outline=ACC, lw=3, a=e)
        check(cv, 1190, 195, seg(u, 4.3, 4.7))

    # ---- bottom: the robot scans on its own, started by voice
    rb = seg(u, 3.0, 3.5)
    if rb > 0:
        cv.line([(300, 480), (1240, 480)], RULE, 2, rb)
        cv.text(300, 520, 'autonomous scan', size=28, a=rb, anchor='lm')
        cv.arrow(NX, NY + 70, 268, 640, ACC, seg(u, 3.3, 3.8), 3, 14)
        tx = seg(u, 4.4, 6.5)
        k = 0.7
        r = rig(cv, 290, BY - TABLE_Y * k, k, tx, rb, fov=False, hl=('arm',) if u > 4.3 else ())
        if tx > 0.02:
            cv.line([r['P'](tip_at(x)) for x in np.linspace(0, tx, 30)], ACC, 4, rb)
        person(cv, 806, BY, 1.0, INK, PAPER, rb)
        mic(cv, 756, 700, 0.8, AUDIO, seg(u, 3.6, 4.0), arcs=0)
        chip(cv, 790, 622, 'start scan', seg(u, 3.8, 4.2))
        s8_panel(cv, 880, BY - 190, 340, 190, tx, fr, 1.0, rb)
        check(cv, 1190, 555, seg(u, 6.5, 6.9))
    cv.caption('Expert scans train a model that guides a trainee, or scans on its own.', seg(u, 5.4, 6.1))


SCENES = (scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8)
FADES = [(True, False), (False, True)] + [(True, True)] * 6


REAL = [T[i] / (SPEED * RATE[i]) for i in range(len(T))]   # real seconds per scene
RTOTAL = sum(REAL)


def frame(t, speed=True):
    if speed:                     # real time -> scene time, honouring per-scene rates
        t %= RTOTAL
        for i in range(len(T)):
            if t < REAL[i]:
                t = B[i] + t * SPEED * RATE[i]
                break
            t -= REAL[i]
        else:
            t = B[-1] - 1e-6
    t %= TOTAL
    for i, fn in enumerate(SCENES):
        if B[i] <= t < B[i + 1]:
            u, dur = t - B[i], B[i + 1] - B[i]
            fi, fo = FADES[i]
            a = 1.0
            if fi:
                a = min(a, ease(u / FADE))
            if fo:
                a = min(a, ease((dur - u) / FADE))
            cv = Cv()                       # draw at full strength, fade the finished frame
            fn(cv, u)
            im = cv.out()
            return im if a >= 1 else Image.blend(Image.new('RGB', im.size, WHITE), im, a)


def _worker(i):
    return frame(i / FPS).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()
    outdir = '/tmp/liver-viz/out'
    os.makedirs(outdir, exist_ok=True)
    if args.test_frames:
        for i in range(len(T)):
            for nm, f in (('a', 0.45), ('b', 0.92)):
                frame(B[i] + T[i] * f, speed=False).save(f'{outdir}/s{i + 1}{nm}.png')
        return
    import imageio_ffmpeg, subprocess
    from multiprocessing import Pool
    n = int(round(RTOTAL * FPS))
    mp4 = os.path.join(ROOT, 'media', 'liver.mp4')
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', os.environ.get('CRF', '24'), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool() as pool:
        for b in pool.imap(_worker, range(n), chunksize=4):
            p.stdin.write(b)
    p.stdin.close(); p.wait()
    frame(POSTER_T, speed=False).save(os.path.join(ROOT, 'media', 'liver-poster.webp'), quality=80, method=6)
    print('wrote', mp4, os.path.getsize(mp4) / 1e6, 'MB', n / FPS, 's')


POSTER_T = B[6] + 5.7          # synchronized sample fanning out to formats (scene time)

if __name__ == '__main__':
    main()
