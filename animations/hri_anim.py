"""Human-robot safety-shield explainer -> media/hri-explainer.mp4 + media/hri-explainer-poster.webp

Reproduce (from the repo root)
------------------------------
    python3 -m venv /tmp/recurr-viz/venv
    /tmp/recurr-viz/venv/bin/pip install numpy pillow imageio imageio-ffmpeg fonttools brotli
    /tmp/recurr-viz/venv/bin/python animations/hri_anim.py     # env CRF=26 default; raise to shrink
    (--test-frames writes one or two PNG stills per scene to /tmp/hri-viz/out instead)

ffmpeg comes bundled with imageio-ffmpeg. Fonts are read from fonts/*.woff2.
Scene 6 reads animations/assets/hri-footage.mp4 (the real lab footage), which must stay in place.
Scene 3 reads the real RViz screencast from a clone of the project repo (default /tmp/hri-viz/repo, override
with env HRI_REPO):  git clone --depth 1 https://github.com/fyassine/Human-Robot-Interaction /tmp/hri-viz/repo

What is real vs. illustrative
-----------------------------
REAL DATA
  scene 3: right-hand inset = cropped real RViz screencast (Screencasts/cubes.webm from the repo:
           red = human reach capsules, green = robot reach capsules, brown = table).
  scene 6: an unedited 7.8-second segment of animations/assets/hri-footage.mp4 (lab camera on the left, RViz on the right).
Numbers taken from the project repo (github.com/fyassine/Human-Robot-Interaction) and
poster: Vicon 9-point skeleton (head, collar, torso, L/R shoulder, elbow, hand) at 100 Hz
(`human_motion_tracker` timer; the poster says 50 Hz), UDP latency < 1 ms, topic
/human_measurements (27 floats), `safety_shield_node` C++ at sample_time 0.001 s (1 kHz),
safety response < 10 ms (human detected -> shield active), shield types PFL/SSM/OFF.

ILLUSTRATIVE (scenes 1-5): the line drawing of the cell, the robot motion, the steady
9-point human posture/reach, the reach-set geometry (nested capsules around limbs, swept robot poses), the overlap test and
the failsafe retreat are a hand-written 2D side-view schematic, NOT output of the SaRA
shield. Capsule radii, prediction steps and the robot's pick-and-place path are made up
to explain the idea. In scene 5 only the two bounds (< 1 ms UDP, < 10 ms total) are
measured values; how the remaining budget splits across ROS 2 / shield / command is not
published and is drawn as one block.
"""
import sys, os, tempfile, argparse, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2           # S = supersampling factor
INK, MUTED, RULE, PAPER, ACC = (17, 17, 17), (116, 114, 108), (217, 214, 206), (251, 250, 247), (43, 75, 255)
RED, GREEN = (178, 84, 72), (78, 140, 98)  # unsafe / intersection ; verified safe
WHITE = (255, 255, 255)

# scene durations (scene-time s) and pacing
T1, T2, T3, T4, T5, T6 = 6.5, 9.0, 9.0, 19.2, 8.0, 7.8
TS = (T1, T2, T3, T4, T5, T6)
SPEED = 0.85
RATE = (1.0, 0.9, 1.0, 1.0, 0.88, 1.0 / SPEED)   # scene 6 real footage stays 1.0x
DUR = [t / (SPEED * r) for t, r in zip(TS, RATE)]
B = [0.0]
for _d in DUR:
    B.append(B[-1] + _d)
TOTAL = B[-1]
FADE = 0.45
POSTER_T = B[3] + 3.95 / (SPEED * RATE[3])       # scene 4: overlap detected & failsafe triggered
VID0, VIDFPS = 0.7, 29.97                # real footage: start (s) in hri-footage.mp4
REPO = os.environ.get('HRI_REPO', '/tmp/hri-viz/repo')
SCREEN = os.path.join(REPO, 'safety_demo/src/human_motion_tracker/human_motion_tracker/Screencasts/cubes.webm')
RV0 = 24.0                               # RViz screencast start (s) for scene 3


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def mix(c, a):
    a = min(1.0, max(0.0, a))
    return tuple(int(round(255 + (v - 255) * a)) for v in c)


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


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
        self.im = Image.new('RGBA', (W * S, H * S), WHITE + (255,))
        self.d = ImageDraw.Draw(self.im, 'RGBA')
        self.a = a

    def c(self, col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a * self.a)))),)

    def line(self, p, col=INK, w=2, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        self.d.line([(x * S, y * S) for x, y in p], fill=self.c(col, a), width=int(w * S), joint='curve')

    def dashed(self, p0, p1, col=MUTED, w=2, a=1.0, dash=10, gap=8):
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if L < 1e-6:
            return
        n = int(L // (dash + gap)) + 1
        for i in range(n):
            s0 = i * (dash + gap) / L
            s1 = min(1.0, (i * (dash + gap) + dash) / L)
            if s0 < 1:
                self.line([lerp(p0, p1, s0), lerp(p0, p1, s1)], col, w, a)

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0, r=0):
        if self.c(INK, a)[3] < 3:
            return
        box = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(fill=self.c(fill, a) if fill else None, outline=self.c(outline, a) if outline else None, width=int(lw * S))
        if r:
            self.d.rounded_rectangle(box, radius=r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def disc(self, x, y, r, fill=None, outline=None, lw=2, a=1.0):
        self.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
                       fill=self.c(fill, a) if fill else None, outline=self.c(outline, a) if outline else None, width=int(lw * S))

    def caps(self, cl, edge, fill, lw=2.5, grow=0.0):
        """opaque capsules [(p0, p1, r)] drawn as ONE union with outline (screen px)."""
        for col, dr in ((edge, grow), (fill, grow - lw)):
            if col is None:
                continue
            c = tuple(col[:3]) + (255,)
            for p0, p1, r in cl:
                rr = r + dr
                if rr <= 0:
                    continue
                if p0 != p1:
                    self.d.line([(p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S)], fill=c, width=int(2 * rr * S))
                for p in (p0, p1):
                    self.d.ellipse([(p[0] - rr) * S, (p[1] - rr) * S, (p[0] + rr) * S, (p[1] + rr) * S], fill=c)

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if self.c(col, a)[3] < 3:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def image(self, arr_or_im, x, y, w, h, a=1.0, resample=Image.BILINEAR):
        alpha = min(1.0, max(0.0, a * self.a))
        if alpha < 0.01:
            return
        im = arr_or_im if isinstance(arr_or_im, Image.Image) else Image.fromarray(arr_or_im)
        im = im.convert('RGB').resize((int(w * S), int(h * S)), resample)
        if alpha >= 0.999:
            self.im.paste(im, (int(x * S), int(y * S)))
        else:
            m = Image.new('L', im.size, int(round(255 * alpha)))
            self.im.paste(im, (int(x * S), int(y * S)), m)

    def tag(self, s):
        f = font('mono', 30)
        w = f.getlength(s) / S
        self.rect(40, 36, w + 28, 50, outline=RULE, fill=PAPER, lw=2)
        self.text(54, 61, s, size=30, anchor='lm')

    def note(self, s):
        self.text(W - 40, 61, s, size=26, col=MUTED, anchor='rm')

    def caption(self, s, a=1.0):
        self.text(W / 2, 892, s, 'sans', 32, INK, a, anchor='mm')

    def arrow(self, x0, y0, x1, y1, col=MUTED, a=1.0, w=3):
        if self.c(col, a)[3] < 3:
            return
        self.line([(x0, y0), (x1, y1)], col, w, a)
        v = np.array([x1 - x0, y1 - y0], float)
        v /= np.hypot(*v)
        n = np.array([-v[1], v[0]])
        p = np.array([x1, y1], float)
        self.d.polygon([tuple((p * S)), tuple(((p - 16 * v + 8 * n) * S)), tuple(((p - 16 * v - 8 * n) * S))], fill=self.c(col, a))

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


# ------------------------------------------------------------ the shared cell (side view)
SC = 0.8                                   # world -> screen scale; cell sits in the left 2/3, panel on the right


def T(p):
    return (40 + (p[0] - 150) * SC, 170 + (p[1] - 180) * SC)


FLOOR, TABLE = 850, 610
SH = (270, 520)                            # robot shoulder (world)
L1 = L2 = 170
RET = (235, 259)                           # failsafe retreat: gripper tip (arm swings up, away)
AH, AL, BH, BL = (420, 440), (420, 590), (560, 440), (560, 550)
# nominal pick-and-place cycle: (duration, from, to, cube mode)  cube modes: A rests at A, B at B, C carried
SEGS = [(0.9, AH, AL, 'A'), (0.3, AL, AL, 'A'), (0.8, AL, AH, 'C'), (1.3, AH, BH, 'C'), (0.8, BH, BL, 'C'), (0.3, BL, BL, 'B'),
        (0.8, BL, BH, 'B'), (0.6, BH, BH, 'B'), (0.8, BH, BL, 'B'), (0.3, BL, BL, 'B'), (0.8, BL, BH, 'C'), (1.3, BH, AH, 'C'),
        (0.8, AH, AL, 'C'), (0.3, AL, AL, 'A'), (0.8, AL, AH, 'A'), (0.6, AH, AH, 'A')]
CYC = sum(s[0] for s in SEGS)


def nominal(phi):
    t = phi % CYC
    for d, p0, p1, m in SEGS:
        if t < d:
            return lerp(p0, p1, ease(t / d)), m
        t -= d
    return AH, 'A'


def ik(s, tg, l1, l2, sgn=-1):
    dx, dy = tg[0] - s[0], tg[1] - s[1]
    d = min(math.hypot(dx, dy), l1 + l2 - 1e-3)
    a = math.atan2(dy, dx)
    b = math.acos(max(-1, min(1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))))
    th = a + sgn * b
    e = (s[0] + l1 * math.cos(th), s[1] + l1 * math.sin(th))
    return e, (s[0] + d * math.cos(a), s[1] + d * math.sin(a))


def robot_pose(ee):
    wr = (ee[0], ee[1] - 54)
    e, wr = ik(SH, wr, L1, L2)
    return dict(S=SH, E=e, Wr=wr, ee=ee)


def robot_caps(ee, r=22):
    p = robot_pose(ee)
    return [(T(p['S']), T(p['E']), r * SC), (T(p['E']), T(p['Wr']), r * SC), (T(p['Wr']), T(p['ee']), 28 * SC)]


def robot_set(phi, taus=(0, 0.25, 0.5, 0.75, 1.0)):
    cl = []
    for tau in taus:
        cl += robot_caps(nominal(phi + tau)[0], 24)
    return cl


def human(r, t=0.0, target=(602, 558), max_lean=72.0):
    """9 Vicon joints (world px). Steady legs/hip; gentle upper-body/arm motion; r = right-hand reach (0..1)."""
    r = max(0.0, min(1.0, r))
    lean = max_lean * r
    breath = 2.0 * math.sin(1.2 * t)
    cx = 942 - lean
    j = dict(
        head=(cx - 4, 318 + breath * 0.6),
        collar=(cx, 390 + breath),
        Rs=(cx - 10, 398 + breath),
        Ls=(cx + 12, 394 + breath),
    )
    hip = (945 - lean * 0.16, 572)
    idle = 1.0 - r
    # Resting right hand stays relaxed near the table edge; left hand hangs calmly at the side
    rh = lerp((892, 608), target, r)
    j['Rh'] = (rh[0] + 4.0 * math.sin(1.1 * t) * idle, rh[1] + 3.0 * math.sin(1.5 * t + 0.8) * idle)
    j['Lh'] = (944 - lean * 0.35 + 2.5 * math.sin(0.9 * t + 1.8), 626 + 2.0 * math.sin(1.3 * t))
    j['Re'] = ik(j['Rs'], j['Rh'], 138, 138, sgn=-1)[0]
    j['Le'] = ik(j['Ls'], j['Lh'], 138, 138, sgn=-1)[0]
    j['hip'] = hip
    return j


BONES = [('head', 'collar'), ('collar', 'hip'), ('collar', 'Rs'), ('collar', 'Ls'), ('Rs', 'Re'), ('Re', 'Rh'), ('Ls', 'Le'), ('Le', 'Lh')]
JOINTS = ['head', 'collar', 'hip', 'Rs', 'Re', 'Rh', 'Ls', 'Le', 'Lh']


def human_caps(j, grow=0.0):
    g = grow
    return [(T(j['Rs']), T(j['Re']), (12 + g) * SC), (T(j['Re']), T(j['Rh']), (12 + g) * SC),
            (T(j['Ls']), T(j['Le']), (12 + g) * SC), (T(j['Le']), T(j['Lh']), (12 + g) * SC),
            (T(j['collar']), T(j['hip']), (30 + g) * SC), (T(j['head']), T(j['head']), (30 + g) * SC)]


def mask(cl, sc=S):
    im = Image.new('L', (int(W * sc), int(H * sc)), 0)
    d = ImageDraw.Draw(im)
    for p0, p1, r in cl:
        if p0 != p1:
            d.line([(p0[0] * sc, p0[1] * sc), (p1[0] * sc, p1[1] * sc)], fill=255, width=int(2 * r * sc))
        for p in (p0, p1):
            d.ellipse([(p[0] - r) * sc, (p[1] - r) * sc, (p[0] + r) * sc, (p[1] + r) * sc], fill=255)
    return np.asarray(im) > 0


GROW = 17.0     # per prediction step (world px); 3 steps


def overlap(j, phi, sc=0.25):
    return mask(human_caps(j, 3 * GROW), sc) & mask(robot_set(phi), sc)


# ---- scene-4 closed loop: human reach schedule -> overlap test -> failsafe weight w -> robot progress phi
PHI4 = 1.7


def human4(u):
    """Scene 4 human motion: (1) unsafe reach into robot's stack B, then (2) safe reach & grab on person's side."""
    if u < 10.8:
        r = seg(u, 1.5, 4.6) - seg(u, 7.2, 9.8)
        return human(r, u, target=(602, 558), max_lean=72.0)
    r_safe = seg(u, 11.8, 13.8) - seg(u, 14.4, 16.8)
    return human(r_safe, u, target=(680, 582), max_lean=42.0)


def sim4():
    dt = 1 / 60
    n = int(T4 / dt) + 2
    phi, w, flag = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    p, ww, hold = PHI4, 0.0, 0.0
    for i in range(n):
        u = i * dt
        phi[i], w[i] = p, ww
        f = bool(overlap(human4(u), p).sum() > 6)
        flag[i] = f
        hold = 0.5 if f else max(0.0, hold - dt)
        tgt = 1.0 if (f or hold > 0) else 0.0
        ww += max(-dt / 1.1, min(dt / 0.55, tgt - ww))
        p += dt * (1 - ease(ww))
    return phi, w, flag


PHI, WTS, FLAG = sim4()


def at4(u):
    i = min(len(PHI) - 1, max(0, int(round(u * 60))))
    return PHI[i], WTS[i], bool(FLAG[i])


# ---- drawing the cell
def draw_cell(cv, phi, ee=None, human_j=None, body_col=INK, a=1.0):
    ft = lambda p: T(p)
    cv.line([ft((60, FLOOR)), ft((1040, FLOOR))], RULE, 2)
    for x in (190, 810):
        cv.line([ft((x, TABLE + 16)), ft((x, FLOOR))], MUTED, 2.5)
    x0, y0 = T((150, TABLE))
    cv.rect(x0, y0, 700 * SC, 16 * SC, outline=INK, fill=WHITE, lw=2.5)
    # cubes
    def cube(c, col, fill):
        x, y = T((c[0] - 20, c[1] - 20))
        cv.rect(x, y, 40 * SC, 40 * SC, outline=col, fill=fill, lw=2.5)
    cube((560, 590), MUTED, WHITE)
    pose_ee, mode = nominal(phi)
    ee = ee or pose_ee
    cube({'A': (420, 590), 'B': (560, 550), 'C': ee}[mode], ACC, mix(ACC, .14))
    # human (behind robot sets is not needed: drawn first)
    if human_j is not None:
        draw_human(cv, human_j, body_col)
    # robot
    p = robot_pose(ee)
    bx, by = T((232, TABLE - 16))
    cv.rect(bx, by, 76 * SC, 16 * SC, outline=INK, fill=WHITE, lw=2.5)
    cv.caps([(T((270, TABLE - 16)), T(SH), 22 * SC)], INK, WHITE)
    cv.caps([(T(p['S']), T(p['E']), 17 * SC), (T(p['E']), T(p['Wr']), 17 * SC)], INK, WHITE)
    for q in (p['S'], p['E'], p['Wr']):
        cv.disc(*T(q), 6, fill=INK)
    g = lambda dx, dy: T((ee[0] + dx, ee[1] + dy))
    cv.line([T(p['Wr']), g(0, -30)], INK, 3)
    cv.line([g(-24, -30), g(24, -30)], INK, 3)
    cv.line([g(-24, -30), g(-24, -4)], INK, 3)
    cv.line([g(24, -30), g(24, -4)], INK, 3)
    return p


def draw_human(cv, j, col=INK):
    hx, hy = j['hip']
    legs = [(T((hx - 10, hy)), T((934, FLOOR - 6)), 17 * SC), (T((hx + 12, hy)), T((964, FLOOR - 6)), 17 * SC)]
    arm = lambda a, b: (T(j[a]), T(j[b]), 11 * SC)
    cv.caps([arm('Ls', 'Le'), arm('Le', 'Lh')], col, WHITE, 2.5)
    cv.caps(legs, col, WHITE, 2.5)
    cv.caps([(T(j['head']), T(j['collar']), 8 * SC), (T(j['collar']), T(j['hip']), 30 * SC)], col, WHITE, 2.5)
    cv.caps([(T(j['head']), T(j['head']), 30 * SC)], col, WHITE, 2.5)
    cv.caps([arm('Rs', 'Re'), arm('Re', 'Rh')], col, WHITE, 2.5)
    for x in (934, 964):
        cv.line([T((x - 22, FLOOR)), T((x + 14, FLOOR))], col, 3)


def draw_skeleton(cv, j, a=1.0, reveal_u=None):
    """Draw the 9 tracked Vicon points. If reveal_u is set, fade & pulse each point one by one."""
    if reveal_u is None:
        ja = [1.0] * 9
        jp = [0.0] * 9
    else:
        ja, jp = [], []
        for i in range(9):
            t0 = 1.0 + i * 0.40
            ja.append(seg(reveal_u, t0, t0 + 0.35))
            dt = reveal_u - t0
            jp.append(dt / 0.55 if 0.0 < dt < 0.55 else 0.0)
    idx = {n: i for i, n in enumerate(JOINTS)}
    for b0, b1 in BONES:
        ba = min(ja[idx[b0]], ja[idx[b1]])
        if ba > 0.01:
            cv.line([T(j[b0]), T(j[b1])], mix(ACC, 0.55), 2.2, a * ba)
    for i, n in enumerate(JOINTS):
        if ja[i] <= 0.01:
            continue
        x, y = T(j[n])
        cv.disc(x, y, 8.5, fill=ACC, outline=WHITE, lw=2, a=a * ja[i])
        if jp[i] > 0.0:
            cv.disc(x, y, 8.5 + 15 * jp[i], outline=ACC, lw=2, a=a * (1.0 - jp[i]))


def draw_reach_human(cv, j, e=(1, 1, 1), a=1.0):
    for k in (3, 2, 1):
        ek = e[k - 1]
        if ek <= 0:
            continue
        g = k * GROW * ek
        cv.caps(human_caps(j, g), mix(RED, .75 * a), mix(RED, (.05 + .05 * (3 - k)) * a), 2.5)


def draw_reach_robot(cv, phi, a=1.0, ee_override=None):
    cl = robot_caps(ee_override, 24) if ee_override is not None else robot_set(phi)
    cv.caps(cl, mix(GREEN, .85 * a), mix(GREEN, .12 * a), 2.5)


def draw_overlap(cv, j, phi, a=1.0):
    m = mask(human_caps(j, 3 * GROW), S) & mask(robot_set(phi), S)
    if not m.any():
        return None
    ml = Image.fromarray((m * int(255 * a)).astype(np.uint8))
    cv.im.paste(Image.new('RGB', cv.im.size, RED), (0, 0), ml)
    ys, xs = np.nonzero(m)
    return xs.mean() / S, ys.mean() / S, ys.min() / S


def panel_label(cv, x, y, s, col=INK, a=1.0, size=28, kind='mono'):
    cv.text(x, y, s, kind, size, col, a, anchor='lm')


# ------------------------------------------------------------------ scenes
def scene1(cv, u):
    cv.tag('1 · the task')
    phi = 0.3 + u
    # Calm standing posture at the table with a small, gentle hand adjustment near the edge
    r1 = 0.08 * (seg(u, 2.2, 3.6) - seg(u, 4.4, 5.8))
    draw_cell(cv, phi, human_j=human(r1, u))
    # leader labels
    a1 = seg(u, 1.0, 1.6)
    p = T((300, 330))
    cv.text(p[0] - 10, p[1] - 12, 'robot arm', size=28, col=MUTED, a=a1, anchor='ls')
    cv.text(T((820, 330))[0], T((820, 330))[1], 'person', size=28, col=MUTED, a=seg(u, 1.6, 2.2), anchor='rs')
    ca = seg(u, 2.2, 2.8)
    cv.line([T((560, 632)), T((560, 650))], MUTED, 2, ca)
    cv.text(T((560, 660))[0], T((560, 660))[1], 'cubes', size=28, col=MUTED, a=ca, anchor='ma')
    cv.text(T((720, 700))[0], T((720, 700))[1], 'table', size=28, col=MUTED, a=ca, anchor='ma')
    # right panel
    x = 850
    rows = [('robot', 'stacks cubes,', 'pick and place', 1.4), ('person', 'works at the same table,', 'no fence, no cage', 2.2)]
    for k, (lab, l1, l2, t0) in enumerate(rows):
        a = seg(u, t0, t0 + 0.7)
        y = 230 + k * 210
        cv.line([(x, y - 12), (x, y + 130)], RULE, 3, a)
        cv.text(x + 26, y, lab, size=28, col=ACC, a=a)
        cv.text(x + 26, y + 46, l1, 'sans', 34, INK, a)
        cv.text(x + 26, y + 92, l2, 'sans', 34, MUTED, a)
    cv.caption('The robot works alongside a person.', seg(u, 0.5, 1.2))
    cv.note('illustrative')


def box(cv, x, y, w, h, title, sub=None, a=1.0, col=INK, fill=None, lw=3, tsize=28):
    cv.rect(x, y, w, h, outline=col, fill=fill, lw=lw, a=a, r=10)
    if sub:
        cv.text(x + w / 2, y + h / 2 - 17, title, size=tsize, col=col, a=a, anchor='mm')
        cv.text(x + w / 2, y + h / 2 + 18, sub, size=26, col=MUTED, a=a, anchor='mm')
    else:
        cv.text(x + w / 2, y + h / 2, title, size=tsize, col=col, a=a, anchor='mm')


def camera(cv, x, y, target, a=1.0, act=0.0):
    """Small Vicon camera at (x, y) oriented toward target (tx, ty)."""
    vx, vy = target[0] - x, target[1] - y
    L = math.hypot(vx, vy) or 1.0
    ux, uy = vx / L, vy / L
    nx, ny = -uy, ux
    pt = lambda f, s: ((x + f * ux + s * nx) * S, (y + f * uy + s * ny) * S)
    # lens hood pointing toward target
    cv.d.polygon([pt(14, -7), pt(28, -12), pt(28, 12), pt(14, 7)],
                 outline=cv.c(INK, a), fill=cv.c(WHITE, a), width=int(2.5 * S))
    # camera body
    cv.d.polygon([pt(-22, -13), pt(14, -13), pt(14, 13), pt(-22, 13)],
                 outline=cv.c(INK, a), fill=cv.c(WHITE, a), width=int(2.5 * S))
    lx, ly = x - 10 * ux, y - 10 * uy
    cv.disc(lx, ly, 4, fill=ACC, a=a * (0.3 + 0.7 * act))


def scene2(cv, u):
    cv.tag('2 · motion capture')
    j = human(0.0, T1 + u)
    draw_cell(cv, 2.0 + u, human_j=j, body_col=RULE)
    # overhead Vicon cameras looking down into the cell
    cams = [(320, 152), (530, 146), (735, 152)]
    tgts = [T(j['collar']), T(j['hip']), T(j['head'])]
    ca = seg(u, 0.2, 1.0)
    for k, ((cx, cy), tgt) in enumerate(zip(cams, tgts)):
        cv.dashed((cx, cy), tgt, RULE, 2, ca)
        camera(cv, cx, cy, tgt, ca, 0.5 + 0.5 * math.sin(u * 6 + k))
    cv.text(530, 118, 'Vicon cameras', size=26, col=MUTED, a=ca, anchor='mb')
    # skeleton appears smoothly one joint at a time (0.4 s apart)
    draw_skeleton(cv, j, 1.0, reveal_u=u)
    # right panel: Vicon -> UDP -> ROS 2 -> shield
    px, pw = 850, 380
    box(cv, px, 130, pw, 100, 'Vicon', '9 body points · 100 Hz', seg(u, 2.6, 3.3))
    wa = ca * seg(u, 2.8, 3.6)
    cv.line([(cams[0][0], 130), (822, 130), (822, 180), (px - 4, 180)], RULE, 2, wa)
    for cx, cy in cams:
        cv.line([(cx, cy - 14), (cx, 130)], RULE, 2, wa)
    ax = px + 120
    fa = seg(u, 3.6, 4.2)
    cv.arrow(ax, 234, ax, 368, MUTED, fa)
    cv.text(ax + 24, 300, 'UDP', size=28, col=INK, a=fa, anchor='lm')
    cv.text(ax + 100, 300, '< 1 ms', size=28, col=ACC, a=seg(u, 4.4, 5.0), anchor='lm')
    # packets flow down the arrow
    for q in range(40):
        tp = u - 3.9 - q * 0.55
        if 0 <= tp < 0.9:
            y = 240 + 118 * ease(tp / 0.9)
            cv.rect(ax - 9, y - 9, 18, 18, outline=None, fill=ACC, a=min(1, tp * 5, (0.9 - tp) * 5))
    box(cv, px, 376, pw, 150, '', None, seg(u, 4.0, 4.7))
    cv.text(px + pw / 2, 412, 'ROS 2 Jazzy', size=28, a=seg(u, 4.0, 4.7), anchor='mm')
    ra = seg(u, 4.4, 5.1)
    cv.text(px + pw / 2, 458, '/human_measurements', size=26, col=MUTED, a=ra, anchor='mm')
    cv.text(px + pw / 2, 494, '27 floats · 100 Hz', size=26, col=MUTED, a=ra, anchor='mm')
    ha = seg(u, 6.0, 6.8)
    cv.arrow(ax, 530, ax, 600, MUTED, ha)
    box(cv, px, 608, pw, 100, 'safety_shield_node', 'C++ · SaRA · 1 kHz', ha, tsize=26)
    cv.caption('Vicon tracks 9 body points and streams them over UDP into ROS 2.', seg(u, 0.6, 1.4))
    cv.note('illustrative')


def scene3(cv, u):
    cv.tag('3 · reachable sets')
    j = human(0.06 * (seg(u, 2.5, 4.5) - seg(u, 6.0, 8.0)), T1 + T2 + u)
    phi = 6.0 + u
    ea = tuple(seg(u, 0.8 + 0.6 * i, 2.2 + 0.6 * i) for i in range(3))
    # sets first (opaque painter), body and robot on top
    ra = seg(u, 3.6, 5.0)
    if ra > 0:
        draw_reach_robot(cv, phi, ra)
    draw_reach_human(cv, j, ea)
    draw_cell(cv, phi, human_j=j)
    draw_skeleton(cv, j, 0.85)
    # panel legend
    x = 850
    la = seg(u, 1.4, 2.2)
    for i, k in enumerate((3, 2, 1)):
        cv.rect(x + 2 + i * 6, 134 + i * 6, 90 - i * 12, 64 - i * 12, outline=mix(RED, .75), fill=mix(RED, .05 + .05 * (3 - k)), lw=2.5, a=la, r=30 - i * 6)
    cv.text(x + 122, 152, 'human reach', size=28, a=la, anchor='lm')
    cv.text(x + 122, 186, 'per limb, t + dt', size=26, col=MUTED, a=la, anchor='lm')
    lb = seg(u, 4.0, 4.8)
    cv.rect(x + 2, 244, 90, 64, outline=mix(GREEN, .85), fill=mix(GREEN, .12), lw=2.5, a=lb, r=30)
    cv.text(x + 122, 262, 'robot reach', size=28, a=lb, anchor='lm')
    cv.text(x + 122, 296, 'path + braking', size=26, col=MUTED, a=lb, anchor='lm')
    lc = seg(u, 5.6, 6.4)
    k = min(len(RV) - 1, int(u * FPS))
    cv.image(RV[k], x, 392, 390, 253, lc)
    cv.rect(x, 392, 390, 253, outline=RULE, lw=2, a=lc)
    cv.text(x, 672, 'real RViz output:', size=26, col=MUTED, a=lc, anchor='lm')
    cv.text(x, 704, 'red human, green robot', size=26, col=MUTED, a=lc, anchor='lm')
    cv.caption('Predicted reach sets: where could the person and the robot be?', seg(u, 0.5, 1.2))
    cv.note('real data + illustrative')


def tick_icon(cv, cx, cy, col, a=1.0, w=5):
    cv.line([(cx - 14, cy), (cx - 4, cy + 11), (cx + 15, cy - 12)], col, w, a)


def cross_icon(cv, cx, cy, col, a=1.0, w=5):
    cv.line([(cx - 12, cy - 12), (cx + 12, cy + 12)], col, w, a)
    cv.line([(cx - 12, cy + 12), (cx + 12, cy - 12)], col, w, a)


def scene4(cv, u):
    cv.tag('4 · verify @ 1 kHz')
    phi, w, flag = at4(u)
    j = human4(u)
    ew = ease(w)
    ee = lerp(nominal(phi)[0], RET, ew)
    ia = seg(u, 0.3, 0.9)
    # While retreating, fade the rejected nominal reach set and show the safe retreating robot capsule
    if ew > 0.05:
        draw_reach_robot(cv, phi, ia * max(0.22, 1.0 - 0.78 * ew))
        draw_reach_robot(cv, phi, ia * min(1.0, ew * 1.4), ee_override=ee)
    else:
        draw_reach_robot(cv, phi, ia)
    draw_reach_human(cv, j, (1, 1, 1), ia)
    pt = None
    if flag:
        ov_a = 0.55 * max(0.35, 1.0 - 0.65 * ew)
        pt = draw_overlap(cv, j, phi, ov_a)
    draw_cell(cv, phi, ee=ee, human_j=j)
    # Object on the person's side of the table: grabbed safely once the robot is on the left
    obj_pos = (680, 590) if u < 14.0 else (j['Rh'][0] - 6, j['Rh'][1] + 4)
    ox, oy = T((obj_pos[0] - 18, obj_pos[1] - 18))
    cv.rect(ox, oy, 36 * SC, 36 * SC, outline=INK, fill=PAPER, lw=2.5)
    draw_skeleton(cv, j, 0.85)
    if flag and pt and ew < 0.75:
        cv.text(pt[0], pt[2] - 22, 'overlap', size=28, col=RED, a=1.0 - max(0.0, (ew - 0.4) / 0.35), anchor='ms')
    # --- shield loop panel
    x, pw = 850, 380
    fa = seg(u, 0.4, 1.0)
    box(cv, x, 126, pw, 80, 'next robot action', None, fa)
    cv.arrow(x + pw / 2, 208, x + pw / 2, 262, MUTED, fa)
    cv.text(x + pw / 2 + 20, 235, 'every 1 ms', size=26, col=MUTED, a=fa, anchor='lm')
    box(cv, x, 268, pw, 110, 'reach sets overlap?', None, fa)
    gap = 14
    bw = (pw - gap) / 2
    cxL, cxR = x + bw / 2, x + bw + gap + bw / 2
    cv.line([(cxL, 380), (cxL, 400)], MUTED, 3, fa)
    cv.line([(cxR, 380), (cxR, 400)], MUTED, 3, fa)
    cv.arrow(cxL, 398, cxL, 438, MUTED, fa)
    cv.arrow(cxR, 398, cxR, 438, MUTED, fa)
    ok = 0.0 if flag else 1.0
    for bxx, lab, sub, col, on, ic in ((x, 'safe', 'execute', GREEN, ok, tick_icon), (x + bw + gap, 'unsafe', 'failsafe', RED, 1 - ok, cross_icon)):
        c = col if on > 0.5 else RULE
        box(cv, bxx, 444, bw, 150, '', None, fa, col=c, fill=mix(col, 0.12) if on > 0.5 else None, lw=4 if on > 0.5 else 3)
        ic(cv, bxx + bw / 2, 488, c if on > 0.5 else RULE, fa)
        cv.text(bxx + bw / 2, 535, lab, size=28, col=c if on > 0.5 else MUTED, a=fa, anchor='mm')
        cv.text(bxx + bw / 2, 568, sub, size=26, col=MUTED if on > 0.5 else RULE, a=fa, anchor='mm')
    if flag:
        s1, sc = 'rejected: brake, move away', RED
    elif w > 0.12:
        s1, sc = 'clear: resuming the task', GREEN
    elif 12.2 <= u <= 16.8:
        s1, sc = 'no overlap: safe to grab', GREEN
    else:
        s1, sc = 'intended motion runs', GREEN
    cv.text(x + pw / 2, 636, s1, 'sans', 30, sc, fa, anchor='mm')
    # --- 1 kHz tick strip (scrolling log of verify cycles, slowed down)
    sa = seg(u, 0.8, 1.6)
    x0, x1 = 60, 1220
    dx = (x1 - x0) / 40
    rate = 24.0
    nnow = u * rate
    cv.text(x0, 742, 'mocap · 100 Hz', size=26, col=MUTED, a=sa, anchor='ls')
    cv.text(x1, 742, 'last 40 ms, slowed down', size=26, col=MUTED, a=sa, anchor='rs')
    for n in range(int(nnow) - 42, int(nnow) + 1):
        xx = x1 - (nnow - n) * dx
        if xx < x0 - 1 or xx > x1 + 1:
            continue
        edge_a = sa * max(0.0, min(1.0, (xx - x0) / 30))
        tu = max(0.0, n / rate)
        fg = at4(tu)[2]
        col = RED if fg else GREEN
        if n % 10 == 0:
            cv.line([(xx, 752), (xx, 776)], INK, 3, edge_a)
        cv.line([(xx, 812), (xx, 842)], col, 4, edge_a)
    cv.text(x0, 800, 'shield · 1 kHz', size=26, col=MUTED, a=sa, anchor='ls')
    cv.caption('Every millisecond: do the two reach sets overlap?', seg(u, 0.5, 1.2))
    cv.note('illustrative')


def scene5(cv, u):
    cv.tag('5 · latency')
    X0, PX = 150, 94.0                          # 1 ms = 94 px (150..1090, balanced margins)
    xm = lambda ms: X0 + ms * PX
    sweep = seg(u, 1.0, 5.2) * 10
    # event flags
    a0 = seg(u, 0.2, 0.8)
    cv.line([(xm(0), 175), (xm(0), 300)], INK, 3, a0)
    cv.text(xm(0) + 14, 160, 'hand enters the workspace', size=28, a=a0, anchor='lm')
    # budget bracket
    ab = seg(u, 5.0, 6.0)
    cv.line([(xm(0), 255), (xm(10), 255)], ACC, 3, ab)
    cv.line([(xm(0), 245), (xm(0), 265)], ACC, 3, ab)
    cv.line([(xm(10), 245), (xm(10), 265)], ACC, 3, ab)
    cv.text(xm(5), 222, 'human detected to shield active: < 10 ms', size=30, col=ACC, a=ab, anchor='mm')
    # bar: UDP block + rest
    by, bh = 300, 90
    cv.rect(xm(0), by, xm(10) - xm(0), bh, outline=RULE, lw=2)
    s_u = min(1, sweep / 1.0)
    cv.rect(xm(0), by, PX * s_u, bh, outline=None, fill=ACC)
    s_r = max(0, min(1, (sweep - 1) / 9))
    cv.rect(xm(1), by, (xm(10) - xm(1)) * s_r, bh, outline=None, fill=mix(ACC, .14))
    cv.rect(xm(0), by, xm(10) - xm(0), bh, outline=RULE, lw=2)
    ua = seg(u, 1.5, 2.3)
    cv.line([(xm(.5), by + bh), (xm(.5), by + bh + 38)], MUTED, 2, ua)
    cv.text(xm(0) + 4, by + bh + 60, 'UDP bridge  < 1 ms', size=28, col=ACC, a=ua, anchor='lm')
    cv.text((xm(1) + xm(10)) / 2, by + bh / 2, 'ROS 2 · shield verify · command', size=28, col=INK, a=seg(u, 3.0, 3.8), anchor='mm')
    # tick rows (synchronized with sweep)
    la = seg(u, 0.5, 1.1)
    cv.text(xm(0), 506, 'shield verify ticks · 1 kHz  (every 1 ms)', size=28, col=MUTED, a=la, anchor='lm')
    for i in range(11):
        ta = ease((sweep - i + 0.35) / 0.7) if u > 0.9 else 0.0
        cv.line([(xm(i), 524), (xm(i), 556)], GREEN, 4, ta)
    cv.text(xm(0), 610, 'mocap frames · 100 Hz  (every 10 ms)', size=28, col=MUTED, a=la, anchor='lm')
    for i in (0, 10):
        ta = ease((sweep - i + 0.35) / 0.7) if u > 0.9 else 0.0
        cv.line([(xm(i), 628), (xm(i), 660)], INK, 4, ta)
    # axis
    ay = 710
    cv.line([(xm(0), ay), (xm(10), ay)], MUTED, 2)
    for i in range(11):
        cv.line([(xm(i), ay), (xm(i), ay + 10)], MUTED, 2)
        cv.text(xm(i), ay + 16, str(i), size=26, col=MUTED, anchor='ma')
    cv.text(xm(10) + 22, ay, 'ms', size=26, col=MUTED, anchor='lm')
    # sweeping playhead (confined to bar and axis so it never cuts across text labels)
    if u > 1.0:
        cx = xm(min(sweep, 10))
        ca_ = 0.7 * (1 - seg(u, 5.2, 5.8))
        cv.line([(cx, by - 12), (cx, by + bh + 12)], INK, 2.5, ca_)
        cv.line([(cx, ay - 16), (cx, ay)], INK, 2.5, ca_)
    fin = seg(u, 5.2, 6.0)
    cv.text(xm(10), ay + 62, 'shield active', size=28, col=GREEN, a=fin, anchor='rm')
    cv.caption('From the hand entering to the shield reacting: under 10 ms.', seg(u, 0.4, 1.0))
    cv.note('illustrative split · measured bounds')


FRAMES = {}
RV = []


def load_rviz():
    if not os.path.exists(SCREEN):
        raise FileNotFoundError(f'Missing RViz screencast at {SCREEN}. Clone https://github.com/fyassine/Human-Robot-Interaction to {REPO} (or set HRI_REPO).')
    import imageio_ffmpeg, subprocess
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-ss', str(RV0), '-i', SCREEN, '-t', str(T3), '-vf',
           'fps=%d,crop=1000:650:880:420,scale=780:506' % FPS, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (780 * 506 * 3)
    if n == 0:
        raise RuntimeError(f'Failed to decode frames from {SCREEN}')
    for i in range(n):
        RV.append(Image.fromarray(np.frombuffer(raw, np.uint8, 780 * 506 * 3, i * 780 * 506 * 3).reshape(506, 780, 3)))


def load_video(times):
    """decode animations/assets/hri-footage.mp4 once, keep only the source frames we need (resized to 1200x675)."""
    import imageio_ffmpeg
    need = sorted({vidx(u) for u in times})
    g = imageio_ffmpeg.read_frames(os.path.join(ROOT, 'animations', 'assets', 'hri-footage.mp4'))
    next(g)
    want = set(need)
    for i, b in enumerate(g):
        if i in want:
            FRAMES[i] = Image.fromarray(np.frombuffer(b, np.uint8).reshape(720, 1280, 3)).resize((1200, 675), Image.LANCZOS)
        if i >= need[-1]:
            break


def vidx(u):
    return int(round((VID0 + u) * VIDFPS))


def scene6(cv, u):
    cv.tag('6 · real robot')
    if vidx(u) not in FRAMES:
        load_video([u])
    vx, vy, vw, vh = 40, 112, 1200, 675
    cv.image(FRAMES[vidx(u)], vx, vy, vw, vh)
    cv.rect(vx, vy, vw, vh, outline=RULE, lw=2)
    cv.text(vx + vw * 0.25, vy + vh + 28, 'lab view', size=26, col=MUTED, anchor='mm')
    cv.text(vx + vw * 0.75, vy + vh + 28, 'RViz: red = human, green = robot', size=26, col=MUTED, anchor='mm')
    cv.caption('Validated on a real robot: cube stacking with a person in the loop.')
    cv.note('real footage')


SCENES = (scene1, scene2, scene3, scene4, scene5, scene6)


def frame(t):
    t = t % TOTAL
    for i, fn in enumerate(SCENES):
        if B[i] <= t < B[i + 1]:
            ds, dur = t - B[i], B[i + 1] - B[i]
            u = ds * SPEED * RATE[i]
            a = min(ease(ds / FADE), ease((dur - ds) / FADE))
            cv = Cv(1.0)
            fn(cv, u)
            im = cv.out()
            return im if a >= 0.999 else Image.blend(Image.new('RGB', (W, H), WHITE), im, a)


def _worker(i):
    return frame(i / FPS).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()
    outdir = '/tmp/hri-viz/out'
    os.makedirs(outdir, exist_ok=True)
    sc = lambda i, u: B[i] + u / (SPEED * RATE[i])
    if args.test_frames:
        tests = [('s1a', sc(0, 2.5)), ('s1b', sc(0, 5.5)),
                 ('s2a', sc(1, 2.5)), ('s2b', sc(1, 4.6)), ('s2c', sc(1, 7.5)),
                 ('s3a', sc(2, 2.5)), ('s3b', sc(2, 5.0)), ('s3c', sc(2, 8.0)),
                 ('s4a', sc(3, 1.0)), ('s4b', sc(3, 4.4)), ('s4c', sc(3, 6.0)), ('s4d', sc(3, 8.5)), ('s4e', sc(3, 12.0)),
                 ('s5a', sc(4, 3.0)), ('s5b', sc(4, 6.8)),
                 ('s6a', sc(5, 1.0)), ('s6b', sc(5, 4.0)),
                 ('fade', B[1] - 0.22), ('loop', TOTAL - 0.15)]
        load_video([(t - B[5]) * SPEED * RATE[5] for _, t in tests if t >= B[5] and t < B[6]])
        load_rviz()
        for name, t in tests:
            frame(t).save(f'{outdir}/{name}.png')
        return
    import imageio_ffmpeg, subprocess
    from multiprocessing import Pool
    n = int(round(TOTAL * FPS))
    load_rviz()
    load_video([(k / FPS - B[5]) * SPEED * RATE[5] for k in range(n) if B[5] <= (k / FPS) < B[6]])
    mp4 = os.path.join(ROOT, 'media', 'hri-explainer.mp4')
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', os.environ.get('CRF', '26'), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool() as pool:
        for b in pool.imap(_worker, range(n), chunksize=4):
            p.stdin.write(b)
    p.stdin.close(); p.wait()
    frame(POSTER_T).save(os.path.join(ROOT, 'media', 'hri-explainer-poster.webp'), quality=80, method=6)
    print('wrote', mp4, os.path.getsize(mp4) / 1e6, 'MB', n / FPS, 's')


if __name__ == '__main__':
    main()
