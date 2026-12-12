"""Simplified human-robot safety-shield explainer -> media/hri-simple.mp4 + media/hri-simple-poster.webp

Reproduce (from the repo root)
------------------------------
    python3 -m venv /tmp/recurr-viz/venv
    /tmp/recurr-viz/venv/bin/pip install numpy pillow imageio imageio-ffmpeg fonttools brotli
    /tmp/recurr-viz/venv/bin/python animations/hri_simple_anim.py     # env CRF=25 default; raise to shrink
    (--test-frames writes PNG stills per scene to /tmp/hri-simple-viz/out instead)

ffmpeg comes bundled with imageio-ffmpeg. Fonts are read from fonts/*.woff2.
Scene 3 reads animations/assets/hri-footage.mp4 (the real lab footage), which must stay in place.

What is real vs. illustrative
-----------------------------
REAL DATA
  scene 3: an unedited 5.0-second segment of animations/assets/hri-footage.mp4
           (lab camera on the left, live 3D safety shield on the right).
  Measured safety response from github.com/fyassine/Human-Robot-Interaction:
  < 10 ms (over 10x faster than a ~100-150 ms human eye blink).

ILLUSTRATIVE (scenes 1-2)
  The 2D side-view drawing of the robot arm, table, dashed safety cage, person,
  green/red safety bubbles, overlap highlight, and smooth pull-back retreat are a
  simplified schematic for a non-technical audience.
"""
import os
import math
import tempfile
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2

INK = (17, 17, 17)
MUTED = (116, 114, 108)
RULE = (217, 214, 206)
PAPER = (251, 250, 247)
RED = (178, 84, 72)      # person / unsafe overlap
GREEN = (78, 140, 98)    # verified safe robot zone
WHITE = (255, 255, 255)

# Scene durations in seconds (13.0 s total)
T1, T2, T3 = 3.2, 4.8, 5.0
TS = (T1, T2, T3)
B = [0.0]
for _d in TS:
    B.append(B[-1] + _d)
TOTAL = B[-1]
FADE = 0.42
POSTER_T = B[1] + 2.35   # scene 2: safety bubbles touch, < 10 ms badge active, robot backing away

VID0, VIDFPS = 3.8, 29.97   # unedited 5.0 s clip in animations/assets/hri-footage.mp4
FRAMES = {}


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def mix(c, a):
    a = min(1.0, max(0.0, a))
    return tuple(int(round(255 + (v - 255) * a)) for v in c)


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _fonts():
    d = tempfile.mkdtemp(prefix='hri-simple-fonts-')
    from fontTools import ttLib
    out = {}
    for key, name in [('mono', 'dm-mono-latin-400-normal'), ('sans', 'dm-sans-latin-wght-normal')]:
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
        self.im = Image.new('RGBA', (W * S, H * S), WHITE + (255,))
        self.d = ImageDraw.Draw(self.im, 'RGBA')
        self.a = a

    def c(self, col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a * self.a)))),)

    def line(self, pts, col=INK, w=2, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        self.d.line([(x * S, y * S) for x, y in pts], fill=self.c(col, a), width=int(w * S), joint='curve')

    def dashed_line(self, p0, p1, col=INK, w=2.5, dash=14, gap=10, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < 1e-3:
            return
        ux, uy = dx / L, dy / L
        pos = 0.0
        c = self.c(col, a)
        while pos < L:
            e = min(L, pos + dash)
            q0 = ((p0[0] + ux * pos) * S, (p0[1] + uy * pos) * S)
            q1 = ((p0[0] + ux * e) * S, (p0[1] + uy * e) * S)
            self.d.line([q0, q1], fill=c, width=int(w * S))
            pos += dash + gap

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0, r=0):
        if self.c(INK, a)[3] < 3:
            return
        bx = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(
            fill=self.c(fill, a) if fill else None,
            outline=self.c(outline, a) if outline else None,
            width=int(lw * S),
        )
        if r:
            self.d.rounded_rectangle(bx, radius=r * S, **kw)
        else:
            self.d.rectangle(bx, **kw)

    def disc(self, x, y, r, fill=None, outline=None, lw=2, a=1.0):
        self.d.ellipse(
            [(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
            fill=self.c(fill, a) if fill else None,
            outline=self.c(outline, a) if outline else None,
            width=int(lw * S),
        )

    def caps(self, cl, edge, fill, lw=2.5, grow=0.0):
        """Opaque union of capsules [(p0, p1, r)] with clean outline."""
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
        self.text(54, 61, s, kind='mono', size=30, col=INK, anchor='lm')

    def note(self, s):
        self.text(W - 40, 61, s, kind='mono', size=28, col=MUTED, anchor='rm')

    def caption(self, s, size=32):
        self.text(W / 2, 888, s, kind='sans', size=size, col=INK, anchor='mm')

    def out(self):
        return self.im.convert('RGB').resize((W, H), Image.LANCZOS)


# ------------------------------------------------------------ shared workspace cell (side view)
SC = 0.84


def T(p):
    return (54 + (p[0] - 150) * SC, 195 + (p[1] - 180) * SC)


FLOOR, TABLE = 850, 610
SH = (270, 520)
L1 = L2 = 170
RET = (235, 259)   # safe retreat pose: arm lifted smoothly up and away
AH, AL, BH, BL = (420, 440), (420, 590), (560, 440), (560, 550)
SEGS = [
    (0.9, AH, AL, 'A'), (0.3, AL, AL, 'A'), (0.8, AL, AH, 'C'), (1.3, AH, BH, 'C'),
    (0.8, BH, BL, 'C'), (0.3, BL, BL, 'B'), (0.8, BL, BH, 'B'), (0.6, BH, BH, 'B'),
    (0.8, BH, BL, 'B'), (0.3, BL, BL, 'B'), (0.8, BL, BH, 'C'), (1.3, BH, AH, 'C'),
    (0.8, AH, AL, 'C'), (0.3, AL, AL, 'A'), (0.8, AL, AH, 'A'), (0.6, AH, AH, 'A'),
]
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
    b = math.acos(max(-1.0, min(1.0, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))))
    th = a + sgn * b
    e = (s[0] + l1 * math.cos(th), s[1] + l1 * math.sin(th))
    return e, (s[0] + d * math.cos(a), s[1] + d * math.sin(a))


def robot_pose(ee):
    wr = (ee[0], ee[1] - 54)
    e, wr = ik(SH, wr, L1, L2)
    return dict(S=SH, E=e, Wr=wr, ee=ee)


def robot_caps(ee, r=22):
    p = robot_pose(ee)
    return [
        (T(p['S']), T(p['E']), r * SC),
        (T(p['E']), T(p['Wr']), r * SC),
        (T(p['Wr']), T(p['ee']), 28 * SC),
    ]


def robot_set(phi, taus=(0.0, 0.25, 0.5, 0.75, 1.0)):
    cl = []
    for tau in taus:
        cl += robot_caps(nominal(phi + tau)[0], 24)
    return cl


def human(r, t=0.0, step_dx=0.0):
    """Side-view person standing by the table; r = right-hand reach (0..1), step_dx = horizontal offset."""
    r = max(0.0, min(1.0, r))
    lean = 72 * r
    breath = 2.0 * math.sin(1.2 * t)
    cx = 942 + step_dx - lean
    j = dict(
        head=(cx - 4, 318 + breath * 0.6),
        collar=(cx, 390 + breath),
        Rs=(cx - 10, 398 + breath),
        Ls=(cx + 12, 394 + breath),
        footL=934 + step_dx,
        footR=964 + step_dx,
    )
    hip = (945 + step_dx - lean * 0.16, 572)
    idle = 1.0 - r
    rh = lerp((892 + step_dx, 608), (602 + step_dx * 0.4, 558), r)
    j['Rh'] = (rh[0] + 3.5 * math.sin(1.1 * t) * idle, rh[1] + 2.5 * math.sin(1.5 * t + 0.8) * idle)
    j['Lh'] = (944 + step_dx - lean * 0.35 + 2.0 * math.sin(0.9 * t + 1.8), 626 + 2.0 * math.sin(1.3 * t))
    j['Re'] = ik(j['Rs'], j['Rh'], 138, 138, sgn=-1)[0]
    j['Le'] = ik(j['Ls'], j['Lh'], 138, 138, sgn=-1)[0]
    j['hip'] = hip
    return j


def human_caps(j, grow=0.0):
    g = grow
    return [
        (T(j['Rs']), T(j['Re']), (12 + g) * SC),
        (T(j['Re']), T(j['Rh']), (12 + g) * SC),
        (T(j['Ls']), T(j['Le']), (12 + g) * SC),
        (T(j['Le']), T(j['Lh']), (12 + g) * SC),
        (T(j['collar']), T(j['hip']), (30 + g) * SC),
        (T(j['head']), T(j['head']), (30 + g) * SC),
    ]


def mask(cl, sc=S):
    im = Image.new('L', (int(W * sc), int(H * sc)), 0)
    d = ImageDraw.Draw(im)
    for p0, p1, r in cl:
        if p0 != p1:
            d.line([(p0[0] * sc, p0[1] * sc), (p1[0] * sc, p1[1] * sc)], fill=255, width=int(2 * r * sc))
        for p in (p0, p1):
            d.ellipse([(p[0] - r) * sc, (p[1] - r) * sc, (p[0] + r) * sc, (p[1] + r) * sc], fill=255)
    return np.asarray(im) > 0


GROW = 17.0


def overlap_mask(j, phi, sc=0.25):
    return mask(human_caps(j, 3 * GROW), sc) & mask(robot_set(phi), sc)


# ---- scene 2 closed-loop simulation: person reaches in -> bubbles touch -> < 10 ms retreat & safe stop
PHI2_0 = 2.0


def reach2(u):
    return 0.18 + 0.82 * seg(u, 0.75, 2.35)


def sim2():
    dt = 1.0 / 60.0
    n = int(T2 / dt) + 2
    phi = np.zeros(n)
    w = np.zeros(n)
    flag = np.zeros(n, bool)
    p, ww = PHI2_0, 0.0
    triggered = False
    for i in range(n):
        u = i * dt
        phi[i], w[i] = p, ww
        f = bool(overlap_mask(human(reach2(u), u), p).sum() > 6)
        if f:
            triggered = True
        flag[i] = triggered
        tgt = 1.0 if triggered else 0.0
        ww += max(-dt / 0.9, min(dt / 0.70, tgt - ww))
        p += dt * (1.0 - ease(ww))
    return phi, w, flag


PHI2, WTS2, FLAG2 = sim2()


def at2(u):
    i = min(len(PHI2) - 1, max(0, int(round(u * 60.0))))
    return PHI2[i], WTS2[i], bool(FLAG2[i])


def draw_human(cv, j, col=INK):
    hx, hy = j['hip']
    fL, fR = j['footL'], j['footR']
    legs = [
        (T((hx - 10, hy)), T((fL, FLOOR - 6)), 17 * SC),
        (T((hx + 12, hy)), T((fR, FLOOR - 6)), 17 * SC),
    ]
    arm = lambda a, b: (T(j[a]), T(j[b]), 11 * SC)
    cv.caps([arm('Ls', 'Le'), arm('Le', 'Lh')], col, WHITE, 2.5)
    cv.caps(legs, col, WHITE, 2.5)
    cv.caps([(T(j['head']), T(j['collar']), 8 * SC), (T(j['collar']), T(j['hip']), 30 * SC)], col, WHITE, 2.5)
    cv.caps([(T(j['head']), T(j['head']), 30 * SC)], col, WHITE, 2.5)
    cv.caps([arm('Rs', 'Re'), arm('Re', 'Rh')], col, WHITE, 2.5)
    for fx in (fL, fR):
        cv.line([T((fx - 22, FLOOR)), T((fx + 14, FLOOR))], col, 3)


def draw_cell(cv, phi, ee=None, human_j=None, cube_col=GREEN):
    cv.line([T((135, FLOOR)), T((1045, FLOOR))], RULE, 2)
    for x in (190, 810):
        cv.line([T((x, TABLE + 16)), T((x, FLOOR))], MUTED, 2.5)
    x0, y0 = T((150, TABLE))
    cv.rect(x0, y0, 700 * SC, 16 * SC, outline=INK, fill=WHITE, lw=2.5)

    def cube(c, col, fill):
        cx, cy = T((c[0] - 20, c[1] - 20))
        cv.rect(cx, cy, 40 * SC, 40 * SC, outline=col, fill=fill, lw=2.5)

    cube((560, 590), MUTED, WHITE)
    pose_ee, mode = nominal(phi)
    ee = ee or pose_ee
    cube({'A': (420, 590), 'B': (560, 550), 'C': ee}[mode], cube_col, mix(cube_col, 0.14))

    if human_j is not None:
        draw_human(cv, human_j, INK)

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


def draw_reach_human(cv, j, a=1.0):
    for k in (3, 2, 1):
        g = k * GROW
        cv.caps(human_caps(j, g), mix(RED, 0.72 * a), mix(RED, (0.05 + 0.05 * (3 - k)) * a), 2.5)


def draw_reach_robot(cv, phi, a=1.0, ee_override=None):
    cl = robot_caps(ee_override, 24) if ee_override is not None else robot_set(phi)
    cv.caps(cl, mix(GREEN, 0.85 * a), mix(GREEN, 0.12 * a), 2.5)


def draw_overlap(cv, j, phi, a=1.0):
    m = mask(human_caps(j, 3 * GROW), S) & mask(robot_set(phi), S)
    if not m.any():
        return None
    ml = Image.fromarray((m * int(255 * a)).astype(np.uint8))
    cv.im.paste(Image.new('RGB', cv.im.size, RED), (0, 0), ml)
    ys, xs = np.nonzero(m)
    return xs.mean() / S, ys.mean() / S, ys.min() / S


def draw_cage(cv, a=1.0, show_label=True):
    """Dashed industrial safety cage enclosing the robot workspace."""
    if a < 0.01:
        return
    x0, y0 = T((150, 248))
    x1, y1 = T((740, FLOOR))
    # Subtle warm-paper tint inside the fenced area
    cv.rect(x0, y0, x1 - x0, y1 - y0, outline=None, fill=mix(RULE, 0.22), lw=0, a=a)
    # Subtle vertical fence posts inside the cage
    for wx in (298, 446, 594):
        px = T((wx, 248))[0]
        cv.dashed_line((px, y0 + 6), (px, y1 - 4), col=RULE, w=2, dash=10, gap=14, a=0.85 * a)
    # Crisp dashed outer cage walls (left, top, right barrier)
    cv.dashed_line((x0, y1), (x0, y0), col=MUTED, w=3.5, dash=14, gap=10, a=a)
    cv.dashed_line((x0, y0), (x1, y0), col=MUTED, w=3.5, dash=14, gap=10, a=a)
    cv.dashed_line((x1, y0), (x1, y1), col=RED, w=4.0, dash=14, gap=10, a=a)
    if show_label:
        cv.text((x0 + x1) / 2, y0 - 16, 'safety cage', kind='mono', size=28, col=RED, a=a, anchor='ms')


# ------------------------------------------------------------------ scenes
def scene1(cv, u):
    cv.tag('1 · the problem')
    cv.note('illustrative')

    phi = 0.5 + 1.10 * u
    j = human(0.0, u, step_dx=22.0)

    draw_cage(cv, a=1.0, show_label=True)
    draw_cell(cv, phi, human_j=j, cube_col=MUTED)

    # Subtle scene labels
    cv.text(T((275, 322))[0], T((275, 322))[1], 'robot', kind='mono', size=28, col=MUTED, anchor='ms')
    cv.text(T((j['head'][0], 248))[0], T((j['head'][0], 248))[1], 'person', kind='mono', size=28, col=MUTED, anchor='ms')

    # Clean right-hand editorial summary (plain English, no jargon)
    x = 890
    y = 265
    a0 = seg(u, 0.25, 0.75)
    cv.line([(x, y - 14), (x, y + 132)], RULE, 3, a0)
    cv.text(x + 24, y, 'physical barrier', kind='mono', size=28, col=INK, a=a0)
    cv.text(x + 24, y + 48, 'keeps people out', kind='sans', size=30, col=MUTED, a=a0)
    cv.text(x + 24, y + 88, 'of the robot area', kind='sans', size=30, col=MUTED, a=a0)

    y2 = 475
    a1 = seg(u, 1.0, 1.55)
    cv.line([(x, y2 - 14), (x, y2 + 132)], RED, 3, a1)
    cv.text(x + 24, y2, 'no teamwork', kind='mono', size=28, col=RED, a=a1)
    cv.text(x + 24, y2 + 48, 'robots and people', kind='sans', size=30, col=MUTED, a=a1)
    cv.text(x + 24, y2 + 88, "can't work side by side", kind='sans', size=30, col=MUTED, a=a1)

    cv.caption('Industrial robots usually need cages to keep people safely away.', size=31)


def scene2(cv, u):
    cv.tag('2 · the solution')
    cv.note('illustrative')

    phi, w, flag = at2(u)
    ew = ease(w)
    j = human(reach2(u), u)
    ee = lerp(nominal(phi)[0], RET, ew)

    # Physical cage fades away as virtual safety bubbles appear
    cage_a = 1.0 - seg(u, 0.10, 0.60)
    if cage_a > 0.01:
        draw_cage(cv, a=cage_a, show_label=False)

    za = seg(u, 0.30, 0.85)
    if ew > 0.05:
        draw_reach_robot(cv, phi, za * max(0.22, 1.0 - 0.78 * ew))
        draw_reach_robot(cv, phi, za * min(1.0, ew * 1.4), ee_override=ee)
    else:
        draw_reach_robot(cv, phi, za)
    draw_reach_human(cv, j, za)

    pt = None
    if flag:
        ov_a = 0.65 * max(0.42, 1.0 - 0.55 * ew)
        pt = draw_overlap(cv, j, phi, ov_a)

    draw_cell(cv, phi, ee=ee, human_j=j, cube_col=GREEN)

    if flag and pt and ew < 0.80:
        lbl_a = 1.0 - max(0.0, (ew - 0.45) / 0.35)
        ly_lbl = 312
        cv.line([(pt[0], ly_lbl + 8), (pt[0], pt[2] - 8)], RED, 2, lbl_a)
        cv.text(pt[0], ly_lbl, 'too close', kind='mono', size=28, col=RED, a=lbl_a, anchor='ms')

    # Right-hand clean shield card (plain English, no jargon)
    px, pw = 870, 370

    # Safety bubble legend (top)
    ly = 215
    cv.rect(px, ly - 12, 24, 24, outline=GREEN, fill=mix(GREEN, 0.18), lw=2.5, a=za)
    cv.text(px + 38, ly, 'robot bubble', kind='mono', size=28, col=INK, a=za, anchor='lm')
    cv.rect(px, ly + 46 - 12, 24, 24, outline=RED, fill=mix(RED, 0.18), lw=2.5, a=za)
    cv.text(px + 38, ly + 46, 'person bubble', kind='mono', size=28, col=INK, a=za, anchor='lm')

    # Shield status / < 10 ms alert badge
    by, bh = 322, 268
    if not flag:
        cv.rect(px, by, pw, bh, outline=GREEN, fill=mix(GREEN, 0.09), lw=3, r=8)
        cv.text(px + pw / 2, by + 68, 'safe · clear', kind='mono', size=30, col=GREEN, anchor='mm')
        cv.line([(px + 28, by + 124), (px + pw - 28, by + 124)], mix(GREEN, 0.35), 2)
        cv.text(px + pw / 2, by + 172, 'virtual shield on', kind='mono', size=28, col=INK, anchor='mm')
        cv.text(px + pw / 2, by + 220, 'robot keeps working', kind='sans', size=28, col=MUTED, anchor='mm')
    else:
        cv.rect(px, by, pw, bh, outline=RED, fill=mix(RED, 0.10), lw=3.5, r=8)
        cv.text(px + pw / 2, by + 50, '< 10 ms', kind='mono', size=44, col=RED, anchor='mm')
        cv.text(px + pw / 2, by + 104, 'over 10× faster', kind='sans', size=28, col=INK, anchor='mm')
        cv.text(px + pw / 2, by + 138, 'than a blink', kind='sans', size=28, col=INK, anchor='mm')
        cv.line([(px + 28, by + 176), (px + pw - 28, by + 176)], mix(RED, 0.35), 2)
        sub = 'robot backs away' if ew < 0.85 else 'safe stop held'
        cv.text(px + pw / 2, by + 220, sub, kind='sans', size=28, col=RED, anchor='mm')

    cv.caption('Our virtual safety shield spots a person reaching in and backs off in under 10 ms.', size=29)


def vidx(u):
    return int(round((VID0 + u) * VIDFPS))


def load_video(times):
    """Decode animations/assets/hri-footage.mp4 once, keeping only needed frames (1160x652)."""
    import imageio_ffmpeg
    need = sorted({vidx(u) for u in times})
    if not need:
        return
    g = imageio_ffmpeg.read_frames(os.path.join(ROOT, 'animations', 'assets', 'hri-footage.mp4'))
    next(g)
    want = set(need)
    for i, b in enumerate(g):
        if i in want:
            FRAMES[i] = Image.fromarray(np.frombuffer(b, np.uint8).reshape(720, 1280, 3)).resize((1160, 652), Image.LANCZOS)
        if i >= need[-1]:
            break


def scene3(cv, u):
    cv.tag('3 · real proof')
    cv.note('real footage')

    idx = vidx(u)
    if idx not in FRAMES:
        load_video([u])
    vx, vy, vw, vh = 60, 114, 1160, 652
    cv.image(FRAMES[idx], vx, vy, vw, vh)
    cv.rect(vx, vy, vw, vh, outline=RULE, lw=2)
    cv.text(vx + vw * 0.25, vy + vh + 32, 'lab camera', kind='mono', size=28, col=MUTED, anchor='mm')
    cv.text(vx + vw * 0.75, vy + vh + 32, 'live safety shield', kind='mono', size=28, col=MUTED, anchor='mm')
    cv.caption('Real lab demo: the robot yields smoothly the moment a person reaches in.', size=30)


SCENES = (scene1, scene2, scene3)


def frame(t):
    t = t % TOTAL
    for i, fn in enumerate(SCENES):
        if B[i] <= t < B[i + 1]:
            ds, dur = t - B[i], B[i + 1] - B[i]
            a = min(ease(ds / FADE), ease((dur - ds) / FADE))
            cv = Cv(1.0)
            fn(cv, ds)
            im = cv.out()
            return im if a >= 0.999 else Image.blend(Image.new('RGB', (W, H), WHITE), im, a)
    return Image.new('RGB', (W, H), WHITE)


def _worker(i):
    return frame(i / FPS).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()
    outdir = '/tmp/hri-simple-viz/out'
    os.makedirs(outdir, exist_ok=True)

    if args.test_frames:
        tests = [
            ('s1a', B[0] + 0.9),
            ('s1b', B[0] + 2.4),
            ('s2a', B[1] + 1.0),
            ('s2b', POSTER_T),
            ('s2c', B[1] + 4.0),
            ('s3a', B[2] + 1.2),
            ('s3b', B[2] + 3.6),
            ('fade', B[1] - 0.20),
            ('loop', TOTAL - 0.15),
        ]
        load_video([t - B[2] for _, t in tests if B[2] <= t < B[3]])
        for name, t in tests:
            frame(t).save(f'{outdir}/{name}.png')
        print('wrote test frames to', outdir)
        return

    import subprocess
    import imageio_ffmpeg
    from multiprocessing import Pool

    n = int(round(TOTAL * FPS))
    load_video([k / FPS - B[2] for k in range(n) if B[2] <= (k / FPS) < B[3]])
    mp4 = os.path.join(ROOT, 'media', 'hri-simple.mp4')
    crf = os.environ.get('CRF', '25')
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
    poster = os.path.join(ROOT, 'media', 'hri-simple-poster.webp')
    frame(POSTER_T).save(poster, quality=80, method=6)
    print('wrote', mp4, f'{os.path.getsize(mp4) / 1e6:.3f} MB', f'{n / FPS:.2f} s', f'CRF={crf}')
    print('wrote', poster, f'{os.path.getsize(poster) / 1e3:.1f} KB')


if __name__ == '__main__':
    main()
