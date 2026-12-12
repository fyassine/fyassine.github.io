"""RecurrSens simplified explainer animation -> media/recurrsens-simple.mp4 + media/recurrsens-simple-poster.webp

Reproduce (from the repo root)
------------------------------
    /tmp/recurr-viz/venv/bin/python animations/recurrsens_simple_anim.py --test-frames
    /tmp/recurr-viz/venv/bin/python animations/recurrsens_simple_anim.py   # env CRF=23 default; raise to shrink

ffmpeg comes bundled with imageio-ffmpeg. Fonts are read from fonts/*.woff2.

What is real vs. illustrative
-----------------------------
ILLUSTRATIVE (scenes 1-2): the sustained /a:/ voices are synthesized with a
source-filter model (jittered glottal pulse train + /a/ formants; the paresis
version adds breathy aspiration noise, jitter, shimmer, and pitch instability)
and converted to log-mel spectrograms via librosa. No patient audio is used.

REAL (scene 3): panels are direct crops of animations/assets/recurrsens-gradcam.webp,
showing real RecurrSens model inputs and Grad-CAM overlays (pre-op P = 0.92,
day 2 P = 0.99, both paresis). The headline 0.938 ROC-AUC is the real test
result on unseen speakers (836 speakers).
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

# Scene durations (seconds) — exact 14.0 s loop
T = [4.0, 5.0, 5.0]
B = [0.0, T[0], T[0] + T[1], sum(T)]
TOTAL = B[-1]
FADE = 0.40
POSTER_T = B[3] - FADE - 0.6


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
    """1 · record — minimalist phone -> sustained 'ahhh' wave -> sound picture."""
    cv.tag('1 · record')
    cv.note('illustrative')

    # Phone outline (left)
    px, py, pw, ph = 56, 295, 134, 260
    cv.rect(px, py, pw, ph, outline=INK, fill=PAPER, lw=4, r=22)
    cv.line([(px + 48, py + 24), (px + 86, py + 24)], INK, 4)
    cv.d.ellipse(
        [(px + 57) * S, (py + 220) * S, (px + 77) * S, (py + 240) * S],
        outline=cv.c(INK),
        width=3 * S,
    )
    cv.text(px + pw / 2, py + 124, '"ahhh"', kind='sans', size=30, col=ACC, anchor='mm')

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

    w_prog = seg(u, 0.40, 2.25)
    n_px = int(w_prog * ww)
    amp = (wh / 2) * 0.86
    for i in range(n_px):
        cv.line([(wx + i + 0.5, ym - WAVE_HI[i] * amp), (wx + i + 0.5, ym - WAVE_LO[i] * amp - 0.8)], INK, 1.2)
    if 0.01 < w_prog < 0.99:
        cv.line([(wx + n_px, wy), (wx + n_px, wy + wh)], ACC, 3)

    # Arrow from waveform to spectrogram
    arr_a = seg(u, 0.65, 1.15)
    cv.arrow(592, ym, 646, ym, col=ACC, a=arr_a, w=3.5)

    # Sound picture (spectrogram, right)
    sx, sy, sw, sh = 708, 225, 512, 400
    cv.text(sx, sy - 16, 'sound picture', kind='mono', size=28, col=INK, anchor='ls')
    cv.rect(sx, sy, sw, sh, outline=RULE, fill=PAPER, lw=2)

    s_prog = seg(u, 0.75, 2.65)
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

    cv.caption("A patient holds a steady 'ahhh' sound into their own phone.", size=33)


def scene2(cv, u):
    """2 · healthy vs. paresis — side-by-side spectrograms + 2 simple callouts."""
    cv.tag('2 · healthy vs. paresis')
    cv.note('illustrative')

    pw, ph = 520, 390
    y0 = 195
    x_left, x_right = 84, 676

    cv.text(x_left, y0 - 16, 'Typical voice', kind='sans', size=34, col=INK, anchor='ls')
    cv.text(x_right, y0 - 16, 'Vocal-cord paresis', kind='sans', size=34, col=WARN, anchor='ls')

    # Sweep both spectrograms in cleanly
    reveal = seg(u, 0.35, 1.25)
    vis_w = int(round(reveal * pw))
    for xx, arr in ((x_left, SPEC_T), (x_right, SPEC_P)):
        cv.rect(xx, y0, pw, ph, outline=RULE, fill=PAPER, lw=2)
        if vis_w > 2:
            im = Image.fromarray(arr).resize((pw * S, ph * S), Image.BILINEAR)
            cv.im.paste(im.crop((0, 0, vis_w * S, ph * S)), (int(xx * S), int(y0 * S)))
        cv.rect(xx, y0, pw, ph, outline=RULE, fill=None, lw=2)

    cv.vtext(46, y0 + ph / 2, 'pitch', size=28, col=MUTED)
    cv.text(x_left + pw, y0 + ph + 16, 'time', kind='mono', size=28, col=MUTED, anchor='ra')
    cv.text(x_right + pw, y0 + ph + 16, 'time', kind='mono', size=28, col=MUTED, anchor='ra')

    def fy(f):
        return y0 + ph * (1.0 - freq_y(f))

    # Callout 1: Steady tone (left)
    a1 = seg(u, 1.35, 1.95)
    if a1 > 0:
        bx, by, bw, bh = x_left + 44, fy(2500), pw - 88, fy(450) - fy(2500)
        cv.rect(bx, by, bw, bh, outline=WHITE, fill=None, lw=3, a=a1)
        cx = x_left + pw / 2
        cy_box = 672
        cv.line([(cx, by + bh), (cx, cy_box)], ACC, w=3, a=a1)
        cv.rect(x_left + 70, cy_box, pw - 140, 68, outline=ACC, fill=PAPER, lw=2.5, a=a1)
        cv.rect(x_left + 70, cy_box, 10, 68, outline=None, fill=ACC, a=a1)
        cv.text(cx + 6, cy_box + 34, 'Steady tone', kind='sans', size=32, col=INK, a=a1, anchor='mm')

    # Callout 2: Breathy noise (right)
    a2 = seg(u, 2.05, 2.65)
    if a2 > 0:
        bx, by, bw, bh = x_right + 44, fy(4600), pw - 88, fy(1200) - fy(4600)
        cv.rect(bx, by, bw, bh, outline=WHITE, fill=None, lw=3, a=a2)
        cx = x_right + pw / 2
        cy_box = 672
        cv.line([(cx, by + bh), (cx, cy_box)], WARN, w=3, a=a2)
        cv.rect(x_right + 70, cy_box, pw - 140, 68, outline=WARN, fill=PAPER, lw=2.5, a=a2)
        cv.rect(x_right + 70, cy_box, 10, 68, outline=None, fill=WARN, a=a2)
        cv.text(cx + 6, cy_box + 34, 'Breathy noise', kind='sans', size=32, col=INK, a=a2, anchor='mm')

    cv.caption('Healthy vocal cords make steady bands; weakened cords scatter the sound.', size=32)


def scene3(cv, u):
    """3 · explainable AI — real Grad-CAM overlays + 0.938 ROC-AUC metric badge."""
    cv.tag('3 · explainable AI')
    cv.note('real model output')

    y0 = 185
    x_left, x_right = 80, 670
    pw, ph = PW_REAL, PH_REAL  # 530 x 393

    specs = [
        (x_left, 'Pre-op · paresis', 'pre_gc', 0.40, 1.25),
        (x_right, 'Day 2 · paresis', 'd2_gc', 0.85, 1.70),
    ]
    for xx, title, k_gc, t0, t1 in specs:
        cv.text(xx, y0 - 16, title, kind='mono', size=28, col=INK, anchor='ls')
        cv.rect(xx, y0, pw, ph, outline=RULE, fill=PAPER, lw=2)
        prog = seg(u, t0, t1)
        w_px = int(round(prog * pw * S))
        if w_px > 2:
            cv.im.paste(PANEL[k_gc].crop((0, 0, w_px, ph * S)), (int(xx * S), int(y0 * S)))
            if prog < 0.99:
                cv.line([(xx + w_px / S, y0), (xx + w_px / S, y0 + ph)], ACC, 3)
        cv.rect(xx, y0, pw, ph, outline=RULE, fill=None, lw=2)

    # Crisp 0.938 ROC-AUC metric badge aligned with the two panels (x=80..1200)
    ba = seg(u, 1.85, 2.45)
    if ba > 0:
        bx, by, bw, bh = 80, 636, 1120, 128
        cv.rect(bx, by, bw, bh, outline=ACC, fill=PAPER, lw=2.5, a=ba)
        cv.rect(bx, by, 10, bh, outline=None, fill=ACC, a=ba)
        # Left half: metric value + label
        cv.text(bx + 56, by + 64, '0.938', kind='mono', size=54, col=ACC, a=ba, anchor='lm')
        cv.text(bx + 272, by + 64, 'ROC-AUC', kind='mono', size=30, col=INK, a=ba, anchor='lm')
        # Vertical rule
        cv.line([(bx + 472, by + 24), (bx + 472, by + bh - 24)], RULE, w=2, a=ba)
        # Right half: context
        cv.text(bx + 516, by + 44, 'unseen speakers (836)', kind='sans', size=32, col=INK, a=ba, anchor='lm')
        cv.text(bx + 516, by + 88, 'bright zones = model focus', kind='mono', size=28, col=MUTED, a=ba, anchor='lm')

    cv.caption('The model flags paresis (0.938 AUC) and highlights why for clinicians.', size=32)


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
            ('s1_mid', 1.6),
            ('s1_end', 3.2),
            ('s1_fade', 3.8),
            ('s2_mid', 5.8),
            ('s2_end', 7.8),
            ('s3_wipe', 10.2),
            ('s3_end', POSTER_T),
            ('loop_seam', 13.95),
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
