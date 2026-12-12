"""RecurrSens simplified explainer animation -> media/recurrsens-simple.mp4 + media/recurrsens-simple-poster.webp

Reproduce (from the repo root)
------------------------------
    /tmp/recurr-viz/venv/bin/python animations/recurrsens_simple_anim.py --test-frames
    /tmp/recurr-viz/venv/bin/python animations/recurrsens_simple_anim.py   # env CRF=23 default; raise to shrink

ffmpeg comes bundled with imageio-ffmpeg. Fonts are read from fonts/*.woff2.

What is real vs. illustrative
-----------------------------
ILLUSTRATIVE (scenes 1-2): the sustained /a:/ voices are synthesized with a
source-filter model (jittered glottal pulse train + /a/ formants; the nerve-damage
version adds breathy aspiration noise, jitter, shimmer, and pitch instability)
and converted to sound maps (log-mel spectrograms) via librosa. No patient audio
is used.

REAL (scene 3): panels are direct crops of animations/assets/recurrsens-gradcam.webp,
showing real RecurrSens model highlight outputs on a patient with vocal-cord
nerve damage (before surgery and day 2 after surgery). The model was tested on
836 unseen people.
"""
import argparse
import os
import subprocess
import tempfile
from multiprocessing import Pool

import librosa
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import lfilter

# ------------------------------------------------------------------ audio synth
SR = 16000
DUR = 2.0
N_FFT = 1024
WIN = 512
HOP = 160
N_MELS = 96
FMAX = 8000
DBMIN = -70.0


def _res(f, bw, fs=SR):
    r = np.exp(-np.pi * bw / fs)
    th = 2 * np.pi * f / fs
    return [1 - r], [1, -2 * r * np.cos(th), r * r]


def voice(paresis, seed):
    rng = np.random.default_rng(seed)
    n = int(SR * DUR)
    jit, shim, hnr_noise, tilt, f0_drift = (
        (0.028, 0.11, 0.42, 0.93, 0.05) if paresis else (0.004, 0.03, 0.03, 0.80, 0.0)
    )
    t = 0.05
    times, amps = [], []
    k = 0
    drift = 0.0
    while t < DUR - 0.05:
        vib = 0.012 * np.sin(2 * np.pi * 5.2 * t)
        drift = 0.97 * drift + rng.normal(0, 0.018) * f0_drift if paresis else 0.0
        f0 = 148 * (1 + vib + drift + 0.03 * np.sin(2 * np.pi * 0.7 * t) * (1 if paresis else 0.2))
        per = (1 / f0) * (1 + rng.normal(0, jit))
        a = 1 + rng.normal(0, shim)
        if paresis and k % 2:
            a *= 0.8
        times.append(t)
        amps.append(max(a, 0.2))
        t += per
        k += 1
    src = np.zeros(n)
    for ti, a in zip(times, amps):
        i = ti * SR
        i0 = int(i)
        fr = i - i0
        if i0 + 1 < n:
            src[i0] += a * (1 - fr)
            src[i0 + 1] += a * fr
    src = lfilter([1], [1, -2 * 0.96, 0.96**2], src)
    src = lfilter([1 - tilt], [1, -tilt], src)
    noise = np.diff(rng.normal(0, 1, n), prepend=0)
    sig = src / (np.std(src) + 1e-9) + hnr_noise * noise / (np.std(noise) + 1e-9)
    out = sig
    for f, bw in [(730, 90), (1090, 110), (2440, 160), (3400, 200), (4500, 250)]:
        b, a = _res(f, bw)
        out = lfilter(b, a, out)
    out = lfilter([1, -1], [1, -0.995], out)
    env = np.minimum(1, np.minimum(np.arange(n) / (0.12 * SR), (n - np.arange(n)) / (0.15 * SR)))
    out = out * env
    return (out / np.abs(out).max() * 0.9).astype(np.float32)


def mel_power(y):
    return librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, win_length=WIN, hop_length=HOP,
        n_mels=N_MELS, fmin=0, fmax=FMAX, power=2.0, window='hann',
    )


def build_data():
    yt = voice(False, 3)
    yp = voice(True, 7)
    st, sp = mel_power(yt), mel_power(yp)
    ref = max(st.max(), sp.max())
    to_db = lambda s: np.clip(librosa.power_to_db(s, ref=ref, top_db=None), DBMIN, 0.0)
    return yt, yp, to_db(st), to_db(sp)


# ------------------------------------------------------------------ rendering
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2

WHITE = (255, 255, 255)
PAPER = (251, 250, 247)
INK = (17, 17, 17)
MUTED = (116, 114, 108)
RULE = (217, 214, 206)
ACC = (43, 75, 255)
WARN = (255, 79, 26)
CMAP = colormaps['magma']

# Scene durations (seconds) — 12.6 s loop (Problem -> Solution -> Proof)
T = [3.6, 4.4, 4.6]
B = [0.0, T[0], T[0] + T[1], sum(T)]
TOTAL = B[-1]
FADE = 0.40
POSTER_T = B[3] - FADE - 0.8


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def _fonts():
    d = tempfile.mkdtemp(prefix='fonts-rs-')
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


# Precomputed illustrative spectrograms + real Grad-CAM panels
YT, YP, DT, DP = build_data()
MELF = librosa.mel_frequencies(n_mels=N_MELS, fmin=0, fmax=FMAX)


def spec_rgb(d):
    norm = (d - DBMIN) / -DBMIN
    return (np.flipud(CMAP(norm)[..., :3]) * 255).astype(np.uint8)


SPEC_T = spec_rgb(DT)
SPEC_P = spec_rgb(DP)


def freq_y(f):
    i = int(np.argmin(np.abs(MELF - f)))
    return (i + 0.5) / N_MELS


def wave_minmax(sig, w):
    idx = np.linspace(0, len(sig), w + 1).astype(int)
    lo = np.array([sig[i:j].min() for i, j in zip(idx[:-1], idx[1:])])
    hi = np.array([sig[i:j].max() for i, j in zip(idx[:-1], idx[1:])])
    return lo, hi


WAVE_LO, WAVE_HI = wave_minmax(YT, 296)
WAVE_T_LO, WAVE_T_HI = wave_minmax(YT, 460)
WAVE_P_LO, WAVE_P_HI = wave_minmax(YP, 460)

# Real Grad-CAM crops from animations/assets/recurrsens-gradcam.webp
_fig = Image.open(os.path.join(ROOT, 'animations', 'assets', 'recurrsens-gradcam.webp')).convert('RGB')
_cols = {'pre_lm': (3, 230), 'pre_gc': (243, 471), 'd2_lm': (485, 712), 'd2_gc': (726, 953)}
PANEL = {}
PW_REAL = 530
PH_REAL = int(round(PW_REAL * 169 / 228))  # 393
for _k, (_x0, _x1) in _cols.items():
    PANEL[_k] = _fig.crop((_x0, 29, _x1 + 1, 198)).resize((PW_REAL * S, PH_REAL * S), Image.LANCZOS)


class Cv:
    def __init__(self):
        self.im = Image.new('RGBA', (W * S, H * S), WHITE + (255,))
        self.d = ImageDraw.Draw(self.im, 'RGBA')

    def c(self, col, a=1.0):
        return tuple(col[:3]) + (int(round(255 * min(1.0, max(0.0, a)))),)

    def line(self, pts, col=INK, w=2, a=1.0):
        if a <= 0.01:
            return
        self.d.line([(x * S, y * S) for x, y in pts], fill=self.c(col, a), width=max(1, int(round(w * S))), joint='curve')

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0, r=0):
        if a <= 0.01:
            return
        box = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(
            fill=self.c(fill, a) if fill is not None else None,
            outline=self.c(outline, a) if outline is not None else None,
            width=max(1, int(round(lw * S))),
        )
        if r:
            self.d.rounded_rectangle(box, radius=r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if a <= 0.01:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def vtext(self, x, y, s, size=28, col=MUTED, a=1.0):
        if a <= 0.01:
            return
        f = font('mono', size)
        l, t, r, b = f.getbbox(s)
        tmp = Image.new('L', (r - l + 4, b - t + 4), 0)
        ImageDraw.Draw(tmp).text((2 - l, 2 - t), s, font=f, fill=255)
        tmp = tmp.rotate(90, expand=True)
        if a < 1.0:
            tmp = tmp.point(lambda v: int(v * a))
        self.im.paste(
            Image.new('RGB', tmp.size, tuple(col[:3])),
            (int(x * S - tmp.size[0] / 2), int(y * S - tmp.size[1] / 2)),
            tmp,
        )

    def image(self, arr_or_im, x, y, w, h, a=1.0, resample=Image.BILINEAR):
        if a <= 0.01:
            return
        im = arr_or_im if isinstance(arr_or_im, Image.Image) else Image.fromarray(arr_or_im)
        tw, th = int(round(w * S)), int(round(h * S))
        if im.size != (tw, th):
            im = im.convert('RGB').resize((tw, th), resample)
        else:
            im = im.convert('RGB')
        box = (int(round(x * S)), int(round(y * S)))
        if a < 0.999:
            bg = self.im.crop((box[0], box[1], box[0] + tw, box[1] + th)).convert('RGB')
            im = Image.blend(bg, im, a)
        self.im.paste(im, box)

    def tag(self, s):
        f = font('mono', 30)
        w = f.getlength(s) / S
        self.rect(40, 36, w + 30, 52, outline=RULE, fill=PAPER, lw=2)
        self.text(55, 62, s, kind='mono', size=30, col=INK, anchor='lm')

    def note(self, s):
        self.text(W - 40, 62, s, kind='mono', size=28, col=MUTED, anchor='rm')

    def caption(self, s, size=32):
        self.text(W / 2, 882, s, kind='sans', size=size, col=INK, anchor='mm')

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


# ------------------------------------------------------------------ scenes
def scene1(cv, u):
    """1 · the problem — nerve damage changes the voice; hospital exam vs phone check."""
    cv.tag('1 · the problem')
    cv.note('illustrative')

    # Left card: After throat surgery -> nerve damage changes the voice
    lx, ly, lw, lh = 60, 156, 536, 590
    cv.rect(lx, ly, lw, lh, outline=RULE, fill=PAPER, lw=2)
    cv.text(lx + 36, ly + 36, 'After throat surgery', kind='sans', size=34, col=INK, anchor='la')
    cv.text(lx + 36, ly + 82, 'nerve damage changes the voice', kind='sans', size=28, col=WARN, anchor='la')

    # Two voice waves inside left card (steady vs shaky)
    wx = lx + 38
    ww = 460
    wh = 136
    w_prog = seg(u, 0.28, 1.20)
    n_px = int(w_prog * ww)
    amp = (wh / 2) * 0.84

    # Steady voice strip
    y1 = ly + 188
    cv.text(wx, y1 - 14, 'Steady voice', kind='mono', size=28, col=ACC, anchor='ls')
    cv.rect(wx, y1, ww, wh, outline=RULE, fill=WHITE, lw=2)
    ym1 = y1 + wh / 2
    cv.line([(wx, ym1), (wx + ww, ym1)], RULE, 1.5)
    for i in range(n_px):
        cv.line([(wx + i + 0.5, ym1 - WAVE_T_HI[i] * amp), (wx + i + 0.5, ym1 - WAVE_T_LO[i] * amp - 0.8)], ACC, 1.3)

    # Shaky voice strip
    y2 = ly + 402
    cv.text(wx, y2 - 14, 'Shaky voice', kind='mono', size=28, col=WARN, anchor='ls')
    cv.rect(wx, y2, ww, wh, outline=RULE, fill=WHITE, lw=2)
    ym2 = y2 + wh / 2
    cv.line([(wx, ym2), (wx + ww, ym2)], RULE, 1.5)
    for i in range(n_px):
        cv.line([(wx + i + 0.5, ym2 - WAVE_P_HI[i] * amp), (wx + i + 0.5, ym2 - WAVE_P_LO[i] * amp - 0.8)], WARN, 1.3)

    if 0.01 < w_prog < 0.99:
        cv.line([(wx + n_px, y1), (wx + n_px, y1 + wh)], ACC, 3)
        cv.line([(wx + n_px, y2), (wx + n_px, y2 + wh)], WARN, 3)

    # Transition arrow to contrast cards
    arr_a = seg(u, 1.10, 1.45)
    cv.arrow(612, ly + lh / 2, 668, ly + lh / 2, col=MUTED, a=arr_a, w=3.5)

    # Right side: Hospital throat exam (Today) vs Quick phone check (Goal)
    rx, rw = 684, 536

    # Top box: Today — Hospital exam (invasive throat check)
    a_hosp = seg(u, 1.35, 1.85)
    if a_hosp > 0:
        hy, hh = 156, 260
        cv.rect(rx, hy, rw, hh, outline=WARN, fill=PAPER, lw=2.5, a=a_hosp)
        cv.rect(rx, hy, 10, hh, outline=None, fill=WARN, a=a_hosp)
        # Minimalist hospital cross icon
        ix, iy, isz = rx + 42, hy + 88, 84
        cv.rect(ix, iy, isz, isz, outline=WARN, fill=WHITE, lw=3, a=a_hosp, r=14)
        cv.rect(ix + 34, iy + 18, 16, 48, outline=None, fill=WARN, a=a_hosp)
        cv.rect(ix + 18, iy + 34, 48, 16, outline=None, fill=WARN, a=a_hosp)
        # Labels
        tx = rx + 156
        cv.text(tx, hy + 56, 'TODAY', kind='mono', size=28, col=WARN, a=a_hosp, anchor='lm')
        cv.text(tx, hy + 124, 'Hospital exam', kind='sans', size=36, col=INK, a=a_hosp, anchor='lm')
        cv.text(tx, hy + 182, 'invasive throat check', kind='sans', size=28, col=MUTED, a=a_hosp, anchor='lm')

    # Divider 'vs.'
    a_vs = seg(u, 1.75, 2.15)
    cv.text(rx + rw / 2, ly + lh / 2, 'vs.', kind='mono', size=28, col=MUTED, a=a_vs, anchor='mm')

    # Bottom box: Goal — Quick phone check
    a_phone = seg(u, 1.85, 2.35)
    if a_phone > 0:
        py, ph = 486, 260
        cv.rect(rx, py, rw, ph, outline=ACC, fill=PAPER, lw=2.5, a=a_phone)
        cv.rect(rx, py, 10, ph, outline=None, fill=ACC, a=a_phone)
        # Minimalist phone icon
        px, piy, pw, pih = rx + 50, py + 72, 68, 116
        cv.rect(px, piy, pw, pih, outline=ACC, fill=WHITE, lw=3, a=a_phone, r=12)
        cv.line([(px + 22, piy + 14), (px + 46, piy + 14)], ACC, 3, a=a_phone)
        cv.d.ellipse(
            [(px + 28) * S, (piy + 92) * S, (px + 40) * S, (piy + 104) * S],
            outline=cv.c(ACC, a_phone),
            width=2 * S,
        )
        # Labels
        tx = rx + 156
        cv.text(tx, py + 56, 'OUR GOAL', kind='mono', size=28, col=ACC, a=a_phone, anchor='lm')
        cv.text(tx, py + 124, 'Quick phone check', kind='sans', size=36, col=INK, a=a_phone, anchor='lm')
        cv.text(tx, py + 182, 'simple test at home', kind='sans', size=28, col=MUTED, a=a_phone, anchor='lm')

    cv.caption('Checking vocal-cord nerve damage after surgery usually needs a hospital exam.', size=30)


def scene2(cv, u):
    """2 · the solution — phone -> steady 'ahhh' wave -> bright sound map."""
    cv.tag('2 · the solution')
    cv.note('illustrative')

    # Phone outline (left)
    px, py, pw, ph = 56, 290, 138, 266
    cv.rect(px, py, pw, ph, outline=INK, fill=PAPER, lw=4, r=22)
    cv.line([(px + 48, py + 24), (px + 90, py + 24)], INK, 4)
    cv.d.ellipse(
        [(px + 59) * S, (py + 226) * S, (px + 79) * S, (py + 246) * S],
        outline=cv.c(INK),
        width=3 * S,
    )
    cv.text(px + pw / 2, py + 126, '"ahhh"', kind='sans', size=30, col=ACC, anchor='mm')
    cv.text(px + pw / 2, py + ph + 32, 'at home', kind='mono', size=28, col=MUTED, anchor='ma')

    # Animated sound arcs from right edge of phone
    for i, r in enumerate((24, 42, 60)):
        al = 0.28 + 0.72 * (0.5 + 0.5 * np.sin(2 * np.pi * (u * 1.5 - i * 0.22)))
        cx = px + pw + 4
        cy = py + ph / 2
        cv.d.arc(
            [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
            -46, 46,
            fill=cv.c(ACC, al),
            width=4 * S,
        )

    # Waveform panel (middle)
    wx, wy, ww, wh = 278, 325, 296, 200
    cv.text(wx, wy - 16, 'voice wave', kind='mono', size=28, col=MUTED, anchor='ls')
    cv.rect(wx, wy, ww, wh, outline=RULE, fill=WHITE, lw=2)
    ym = wy + wh / 2
    cv.line([(wx, ym), (wx + ww, ym)], RULE, 1.5)

    w_prog = seg(u, 0.35, 2.15)
    n_px = int(w_prog * ww)
    amp = (wh / 2) * 0.86
    for i in range(n_px):
        cv.line([(wx + i + 0.5, ym - WAVE_HI[i] * amp), (wx + i + 0.5, ym - WAVE_LO[i] * amp - 0.8)], INK, 1.2)
    if 0.01 < w_prog < 0.99:
        cv.line([(wx + n_px, wy), (wx + n_px, wy + wh)], ACC, 3)

    # Arrow from waveform to sound map
    arr_a = seg(u, 0.65, 1.15)
    cv.arrow(592, ym, 646, ym, col=ACC, a=arr_a, w=3.5)

    # Sound map (right)
    sx, sy, sw, sh = 708, 225, 512, 400
    cv.text(sx, sy - 16, 'sound map', kind='mono', size=28, col=INK, anchor='ls')
    cv.rect(sx, sy, sw, sh, outline=RULE, fill=PAPER, lw=2)

    s_prog = seg(u, 0.80, 2.75)
    vis_w = int(round(s_prog * sw))
    if vis_w > 2:
        full_spec = Image.fromarray(SPEC_T).resize((sw * S, sh * S), Image.BILINEAR)
        crop = full_spec.crop((0, 0, vis_w * S, sh * S))
        cv.im.paste(crop, (int(sx * S), int(sy * S)))
        if s_prog < 0.99:
            cv.line([(sx + vis_w, sy), (sx + vis_w, sy + sh)], ACC, 3)
    cv.rect(sx, sy, sw, sh, outline=RULE, fill=None, lw=2)

    cv.vtext(sx - 28, sy + sh / 2, 'pitch', size=28, col=MUTED)
    cv.text(sx + sw / 2, sy + sh + 28, 'time', kind='mono', size=28, col=MUTED, anchor='ma')

    cv.caption("With our app, patients simply record a quick 'ahhh' on their own phone.", size=32)


def scene3(cv, u):
    """3 · the proof — real model highlight panels + plain-English impact badge."""
    cv.tag('3 · the proof')
    cv.note('real model output')

    y0 = 185
    x_left, x_right = 80, 670
    pw, ph = PW_REAL, PH_REAL  # 530 x 393

    specs = [
        (x_left, 'Before surgery', 'pre_gc', 0.35, 1.20),
        (x_right, 'Day 2 after surgery', 'd2_gc', 0.85, 1.70),
    ]
    for xx, title, k_gc, t0, t1 in specs:
        cv.text(xx, y0 - 16, title, kind='mono', size=28, col=INK, anchor='ls')
        cv.text(xx + pw, y0 - 16, 'flagged', kind='mono', size=28, col=WARN, anchor='rs')
        cv.rect(xx, y0, pw, ph, outline=RULE, fill=PAPER, lw=2)
        prog = seg(u, t0, t1)
        w_px = int(round(prog * pw * S))
        if w_px > 2:
            cv.im.paste(PANEL[k_gc].crop((0, 0, w_px, ph * S)), (int(xx * S), int(y0 * S)))
            if prog < 0.99:
                cv.line([(xx + w_px / S, y0), (xx + w_px / S, y0 + ph)], ACC, 3)
        cv.rect(xx, y0, pw, ph, outline=RULE, fill=None, lw=2)

    # Plain-English proof badge aligned with the two panels (x=80..1200)
    ba = seg(u, 1.85, 2.45)
    if ba > 0:
        bx, by, bw, bh = 80, 636, 1120, 128
        cv.rect(bx, by, bw, bh, outline=ACC, fill=PAPER, lw=2.5, a=ba)
        cv.rect(bx, by, 10, bh, outline=None, fill=ACC, a=ba)
        # Left half: tested on 836 people
        cv.text(bx + 56, by + 64, '836', kind='mono', size=54, col=ACC, a=ba, anchor='lm')
        cv.text(bx + 196, by + 64, 'people tested', kind='sans', size=34, col=INK, a=ba, anchor='lm')
        # Vertical rule
        cv.line([(bx + 530, by + 24), (bx + 530, by + bh - 24)], RULE, w=2, a=ba)
        # Right half: explains why to doctors
        cv.text(bx + 574, by + 44, 'Shows doctors why', kind='sans', size=34, col=INK, a=ba, anchor='lm')
        cv.text(bx + 574, by + 90, 'bright zones = AI clue', kind='mono', size=28, col=MUTED, a=ba, anchor='lm')

    cv.caption('AI flags vocal-cord nerve damage and highlights the exact clue for doctors.', size=31)


def frame(t):
    t = t % TOTAL
    for i, fn in enumerate((scene1, scene2, scene3)):
        if B[i] <= t < B[i + 1]:
            u = t - B[i]
            dur = B[i + 1] - B[i]
            a = min(ease(u / FADE), ease((dur - u) / FADE))
            cv = Cv()
            fn(cv, u)
            img = cv.out()
            if a < 1.0:
                img = Image.blend(Image.new('RGB', img.size, WHITE), img, a)
            return img
    return Image.new('RGB', (W, H), WHITE)


def _worker(i):
    return frame(i / FPS).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()
    outdir = '/tmp/recurrsens-simple-viz/out'
    os.makedirs(outdir, exist_ok=True)
    if args.test_frames:
        stills = [
            ('s1_mid', B[0] + 1.5),
            ('s1_end', B[0] + 2.8),
            ('s1_fade', B[1] - 0.2),
            ('s2_mid', B[1] + 1.8),
            ('s2_end', B[1] + 3.4),
            ('s3_wipe', B[2] + 1.3),
            ('s3_end', POSTER_T),
            ('loop_seam', TOTAL - 0.05),
        ]
        for name, t in stills:
            im = frame(t)
            im.save(os.path.join(outdir, f'{name}.png'))
        print('wrote test frames to', outdir)
        return

    import imageio_ffmpeg
    n = int(round(TOTAL * FPS))
    mp4 = os.path.join(ROOT, 'media', 'recurrsens-simple.mp4')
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
    if p.returncode != 0:
        raise RuntimeError(f'ffmpeg failed with code {p.returncode}')

    poster = os.path.join(ROOT, 'media', 'recurrsens-simple-poster.webp')
    frame(POSTER_T).save(poster, quality=80, method=6)
    print(f'wrote {mp4} ({os.path.getsize(mp4) / 1e6:.2f} MB, {n / FPS:.1f} s, CRF={crf})')
    print(f'wrote {poster} ({os.path.getsize(poster) / 1e3:.1f} KB)')


if __name__ == '__main__':
    main()
