"""RecurrSens explainer animation -> media/recurrsens.mp4 + media/recurrsens-poster.webp

Reproduce (from the repo root)
------------------------------
    python3 -m venv /tmp/recurr-viz/venv
    /tmp/recurr-viz/venv/bin/pip install numpy scipy matplotlib pillow librosa \\
        soundfile imageio imageio-ffmpeg fonttools brotli
    /tmp/recurr-viz/venv/bin/python animations/recurrsens_anim.py   # env CRF=21 default; raise to shrink
    (--test-frames writes a few PNG stills to /tmp/recurr-viz/out instead)

ffmpeg comes bundled with imageio-ffmpeg. Fonts are read from fonts/*.woff2.

What is real vs. synthesized
----------------------------
SYNTHESIZED / ILLUSTRATIVE (scenes 1-3): the "voices" are generated here with a
source-filter model (jittered glottal pulse train, /a/ formants 730/1090/2440 Hz;
the paresis version adds aspiration noise, jitter ~2.8 %, shimmer ~11 %, steeper
spectral tilt and F0 instability). The DSP applied to them (Hann window, FFT,
mel filterbank, dB) is real librosa code, but the analysis parameters (16 kHz,
32 ms Hann, 10 ms hop, 96 mels, fmax 8 kHz) are illustrative: the public
RecurrSens repo does not publish its preprocessing parameters. No patient
audio is used.

REAL (scene 4): panels are crops of animations/assets/recurrsens-gradcam.webp, a figure of actual
model output (row 1: pre-op P = 0.92, day 2 P = 0.99; the numbers are drawn
inside those cropped panels). The network block is only a schematic.
"""
import sys, os, io, tempfile, argparse
import numpy as np, librosa
from scipy.signal import lfilter
from PIL import Image, ImageDraw, ImageFont
from matplotlib import colormaps
SR=16000; DUR=2.0
N_FFT=1024; WIN=512; HOP=160; N_MELS=96; FMAX=8000

def _res(f, bw, fs=SR):
    r=np.exp(-np.pi*bw/fs); th=2*np.pi*f/fs
    a=[1,-2*r*np.cos(th),r*r]; b=[1-r]  # gain-ish
    return b,a

def voice(paresis, seed):
    rng=np.random.default_rng(seed)
    n=int(SR*DUR)
    jit,shim,hnr_noise,tilt,f0_drift = (0.028,0.11,0.42,0.93,0.05) if paresis else (0.004,0.03,0.03,0.80,0.0)
    # cycle times
    t=0.05; times=[]; amps=[]; k=0
    drift=0.0
    while t<DUR-0.05:
        vib=0.012*np.sin(2*np.pi*5.2*t)
        drift=0.97*drift+rng.normal(0,0.018)*f0_drift/0.05*0.05 if paresis else 0
        f0=148*(1+vib+drift+0.03*np.sin(2*np.pi*0.7*t)*(1 if paresis else 0.2))
        per=(1/f0)*(1+rng.normal(0,jit))
        a=1+rng.normal(0,shim)
        if paresis and k%2: a*=0.8   # mild alternating cycles (diplophonia-like)
        times.append(t); amps.append(max(a,0.2)); t+=per; k+=1
    src=np.zeros(n)
    for ti,a in zip(times,amps):
        i=ti*SR; i0=int(i); fr=i-i0
        src[i0]+=a*(1-fr); src[i0+1]+=a*fr
    # glottal pulse shaping: two-pole lowpass ~ -12 dB/oct, plus tilt
    src=lfilter([1],[1,-2*0.96,0.96**2],src)
    src=lfilter([1-tilt],[1,-tilt],src)
    src=np.diff(src,prepend=0)*1.0 if False else src
    # aspiration noise (amplitude-modulated by cycle, high-pass-ish)
    noise=rng.normal(0,1,n); noise=np.diff(noise,prepend=0)
    sm=np.abs(src); 
    sig=src/ (np.std(src)+1e-9) + hnr_noise*noise/np.std(noise)*(0.5+0.5*sm/ (sm.max()+1e-9)*0+0.5)
    # vocal tract formants /a/
    out=sig
    for f,bw in [(730,90),(1090,110),(2440,160),(3400,200),(4500,250)]:
        b,a=_res(f,bw); out=lfilter(b,a,out)*1.0
    out=lfilter([1,-1],[1,-0.995],out)  # DC blocker
    env=np.minimum(1,np.minimum(np.arange(n)/(0.12*SR),(n-np.arange(n))/(0.15*SR)))
    out=out*env
    return (out/np.abs(out).max()*0.9).astype(np.float32)

def mel_power(y):
    return librosa.feature.melspectrogram(y=y,sr=SR,n_fft=N_FFT,win_length=WIN,hop_length=HOP,n_mels=N_MELS,fmin=0,fmax=FMAX,power=2.0,window='hann')

def build():
    yt=voice(False,3); yp=voice(True,7)
    St,Sp=mel_power(yt),mel_power(yp)
    ref=max(St.max(),Sp.max())
    dB=lambda S: np.clip(librosa.power_to_db(S,ref=ref,top_db=None),-70,0)
    return yt,yp,St,Sp,ref,dB(St),dB(Sp)


# ---------------------------------------------------------------- rendering
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
W, H, FPS, S = 1280, 960, 30, 2           # S = supersampling factor
INK, MUTED, RULE, PAPER, ACC = (17, 17, 17), (116, 114, 108), (217, 214, 206), (251, 250, 247), (43, 75, 255)
WHITE = (255, 255, 255)
CMAP = colormaps['cividis']

# scene boundaries (seconds)
T1, T2, T3, T4, T5 = 3.4, 5.6, 4.2, 15.5, 12.0
SPEED = 0.8                              # playback speed (0.8 = 25% slower)
B = [0, T1, T1 + T2, T1 + T2 + T3, T1 + T2 + T3 + T4, T1 + T2 + T3 + T4 + T5]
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


def hann_frame_(y, j):
    yy = np.pad(y, WIN // 2)
    return yy[j * HOP:j * HOP + WIN] * np.hanning(WIN)


# precomputed data -----------------------------------------------------------
YT, YP, ST, SP, REF, DT, DP = build()
NCOL = DT.shape[1]
MELF = librosa.mel_frequencies(n_mels=N_MELS, fmin=0, fmax=FMAX)
MELFB = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=FMAX)
DBMIN = -70.0
SPMAX = max(np.abs(np.fft.rfft(hann_frame_(YT, jj), N_FFT)).max() for jj in range(NCOL))


def lin_norm(Sx):
    return np.clip(Sx / ST.max(), 0, 1) ** 0.5     # linear magnitude (sqrt of power)


def db_norm(D):
    return (D - DBMIN) / -DBMIN


def spec_rgb(Sx, D, m):
    """cividis image, mixing linear power (m=0) and dB (m=1). low freq at bottom."""
    a = CMAP(lin_norm(Sx))[..., :3]
    b = CMAP(db_norm(D))[..., :3]
    return (np.flipud((1 - m) * a + m * b) * 255).astype(np.uint8)


def freq_y(f):
    i = int(np.argmin(np.abs(MELF - f)))
    return (i + 0.5) / N_MELS      # fraction from bottom


# real figure panels ----------------------------------------------------------
_fig = Image.open(os.path.join(ROOT, 'animations', 'assets', 'recurrsens-gradcam.webp')).convert('RGB')
_cols = {'pre_lm': (3, 230), 'pre_gc': (243, 471), 'd2_lm': (485, 712), 'd2_gc': (726, 953)}
PANEL = {}
for k, (x0, x1) in _cols.items():
    PANEL[k] = _fig.crop((x0, 29, x1 + 1, 198)).resize((560 * S, int(560 * S * 169 / 228)), Image.LANCZOS)
PH = PANEL['pre_gc'].size[1] // S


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

    def rect(self, x, y, w, h, outline=INK, fill=None, lw=2, a=1.0, r=0):
        if self.c(INK, a)[3] < 3:
            return
        box = [x * S, y * S, (x + w) * S, (y + h) * S]
        kw = dict(fill=self.c(fill, a) if fill else None, outline=self.c(outline, a) if outline else None, width=int(lw * S))
        if r:
            self.d.rounded_rectangle(box, radius=r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def text(self, x, y, s, kind='mono', size=28, col=INK, a=1.0, anchor='la'):
        if self.c(col, a)[3] < 3:
            return
        self.d.text((x * S, y * S), s, font=font(kind, size), fill=self.c(col, a), anchor=anchor)

    def vtext(self, x, y, s, size=28, col=MUTED, a=1.0):
        if self.c(col, a)[3] < 3:
            return
        """text rotated 90deg ccw, centred on (x, y)"""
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

    def note(self, s):
        self.text(W - 40, 61, s, size=26, col=MUTED, anchor='rm')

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


def scene_alpha(u, dur, fade_in=True, fade_out=True):
    a = 1.0
    if fade_in:
        a = min(a, ease(u / FADE))
    if fade_out:
        a = min(a, ease((dur - u) / FADE))
    return a


def spec_axes(cv, x, y, w, h, xt=(0, .5, 1, 1.5, 2), a=1.0, xlabel=True, ylabel=True, size=26):
    cv.rect(x, y, w, h, outline=RULE, lw=2, a=a)
    for f, lab in [(128, '128'), (512, '512'), (2000, '2k'), (8000, '8k')]:
        yy = y + h * (1 - freq_y(f)) if f < 8000 else y + 2
        cv.line([(x - 8, yy), (x, yy)], MUTED, 2, a)
        cv.text(x - 12, yy, lab, size=size, col=MUTED, a=a, anchor='rm')
    for t in xt:
        xx = x + w * t / DUR
        cv.line([(xx, y + h), (xx, y + h + 8)], MUTED, 2, a)
        cv.text(xx, y + h + 12, ('%g' % t), size=size, col=MUTED, a=a, anchor='ma')
    if xlabel:
        cv.text(x + w / 2, y + h + 44, 'time (s)', size=28, col=MUTED, a=a, anchor='ma')
    if ylabel:
        cv.vtext(x - 82, y + h / 2, 'mel frequency (Hz)', size=28, a=a)


def wave_px(sig, w, h):
    n = len(sig)
    idx = np.linspace(0, n, w + 1).astype(int)
    lo = np.array([sig[i:j].min() for i, j in zip(idx[:-1], idx[1:])])
    hi = np.array([sig[i:j].max() for i, j in zip(idx[:-1], idx[1:])])
    return lo, hi


# ------------------------------------------------------------------ scenes
WX0, WX1 = 130, 1130   # shared time axis for scenes 1-2


def scene1(cv, u):
    cv.tag('1 · input')
    # phone icon
    px, py = 48, 215
    cv.rect(px, py, 130, 250, outline=INK, lw=4, r=22)
    cv.line([(px + 48, py + 24), (px + 82, py + 24)], INK, 4)
    cv.d.ellipse([(px + 55) * S, (py + 214) * S, (px + 75) * S, (py + 234) * S], outline=cv.c(INK), width=3 * S)
    # sound arcs from mouth side
    for i, r in enumerate((26, 44, 62)):
        al = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * np.pi * (u * 1.6 - i * 0.18)))
        cv.d.arc([(px + 130 - r + 6) * S, (py + 125 - r) * S, (px + 130 + r + 6) * S, (py + 125 + r) * S], -50, 50, fill=cv.c(ACC, al), width=4 * S)
    # waveform panel
    x0, x1, y0, y1 = 300, 1210, 190, 520
    cv.rect(x0, y0, x1 - x0, y1 - y0, outline=RULE, lw=2)
    ym = (y0 + y1) / 2
    cv.line([(x0, ym), (x1, ym)], RULE, 1.5)
    wpx = x1 - x0
    lo, hi = wave_px(YT, wpx, 1)
    prog = seg(u, 0.5, 2.9)
    n = int(prog * wpx)
    amp = (y1 - y0) / 2 * 0.92
    for i in range(n):
        cv.line([(x0 + i + .5, ym - hi[i] * amp), (x0 + i + .5, ym - lo[i] * amp - 0.8)], INK, 1.0)
    if 0 < prog < 1:
        cv.line([(x0 + n, y0), (x0 + n, y1)], ACC, 3)
    for t in (0, .5, 1, 1.5, 2):
        xx = x0 + wpx * t / DUR
        cv.line([(xx, y1), (xx, y1 + 8)], MUTED, 2)
        cv.text(xx, y1 + 12, '%g' % t, size=26, col=MUTED, anchor='ma')
    cv.text((x0 + x1) / 2, y1 + 44, 'time (s)', size=28, col=MUTED, anchor='ma')
    cv.vtext(x0 - 26, ym, 'amplitude', size=28)
    a2 = seg(u, 0.3, 1.0)
    cv.text(x0, y0 - 18, 'sustained /a:/ · 16 kHz phone recording', size=28, col=INK, a=a2, anchor='ls')
    # caption
    a3 = seg(u, 1.4, 2.2)
    cv.text(70, 690, 'Hold one vowel, “aaah”, for a few seconds.', 'sans', 44, INK, a3)
    cv.text(70, 760, 'A phone microphone is all it takes.', 'sans', 44, MUTED, seg(u, 2.0, 2.8))
    cv.note('illustrative signal · synthesized')


def colorbar(cv, x, y, w, h, m, a=1.0):
    g = np.linspace(1, 0, 256)[:, None]
    arr = (CMAP(np.repeat(g, 4, 1))[..., :3] * 255).astype(np.uint8)
    cv.image(arr, x, y, w, h, a)
    cv.rect(x, y, w, h, outline=RULE, lw=2, a=a)
    if m < 0.5:
        labs = [('1', 0), ('0', 1)]
        title = 'mag.'
    else:
        labs = [('0', 0), ('-70', 1)]
        title = 'dB'
    for s, f in labs:
        cv.text(x + w + 8, y + f * h, s, size=26, col=MUTED, a=a, anchor='lm' if 0 < f < 1 else ('lt' if f == 0 else 'lb'))
    cv.text(x, y - 14, title, size=28, col=MUTED, a=a, anchor='ls')


def hann_frame(y, j):
    c = j * HOP
    seg_ = np.zeros(WIN)
    lo = c - WIN // 2
    for k in range(WIN):
        if 0 <= lo + k < len(y):
            seg_[k] = y[lo + k]
    return seg_ * np.hanning(WIN), seg_


def scene2(cv, u):
    cv.tag('2 · log-mel')
    SX0, SX1, SY1 = 130, 1130, 880
    SY0 = 600 - 250 * seg(u, 4.1, 4.9)
    sw, sh = SX1 - SX0, int(SY1 - SY0)
    sweep = seg(u, 0.5, 3.9)
    j = int(sweep * (NCOL - 1))
    m = seg(u, 4.2, 5.1)
    # waveform strip
    wy0, wy1 = 152, 262
    cv.rect(SX0, wy0, sw, wy1 - wy0, outline=RULE, lw=2)
    ym = (wy0 + wy1) / 2
    lo, hi = wave_px(YT, sw, 1)
    for i in range(sw):
        cv.line([(SX0 + i + .5, ym - hi[i] * 48), (SX0 + i + .5, ym - lo[i] * 48 - 0.8)], INK if (i / sw * DUR) <= j * HOP / SR else RULE, 1.2)
    # sliding window
    wa = 1 - seg(u, 4.0, 4.3)
    if wa > 0:
        cx = SX0 + sw * (j * HOP / SR) / DUR
        ww = max(10, sw * (WIN / SR) / DUR)
        cv.rect(cx - ww / 2, wy0 - 6, ww, wy1 - wy0 + 12, outline=ACC, lw=3, a=wa)
    cv.text(SX0, wy0 - 12, 'waveform · 32 ms Hann window, 10 ms hop', size=28, col=MUTED, anchor='ls')
    # middle row
    my0, my1 = 335, 512
    if wa > 0:
        fr, raw = hann_frame(YT, j)
        # (a) windowed frame
        ax0, ax1 = 130, 410
        cv.rect(ax0, my0, ax1 - ax0, my1 - my0, outline=RULE, lw=2, a=wa)
        mm = (my0 + my1) / 2
        xs = np.linspace(ax0, ax1, WIN)
        cv.line(list(zip(xs, mm - np.hanning(WIN) * 70)), RULE, 1.5, wa)
        cv.line(list(zip(xs, mm - raw * 70)), MUTED, 1.5, wa)
        cv.line(list(zip(xs, mm - fr * 70)), INK, 2, wa)
        cv.text(ax0, my0 - 12, 'window × Hann', size=28, col=MUTED, a=wa, anchor='ls')
        cv.arrow(ax1 + 8, mm, 470, mm, MUTED, wa)
        # (b) spectrum + mel filters
        bx0, bx1 = 480, 850
        cv.rect(bx0, my0, bx1 - bx0, my1 - my0, outline=RULE, lw=2, a=wa)
        sp = np.abs(np.fft.rfft(fr, N_FFT))
        sp = sp / SPMAX
        fq = np.arange(len(sp)) * SR / N_FFT
        keep = fq <= FMAX
        xs = bx0 + (bx1 - bx0) * fq[keep] / FMAX
        for k in range(2, N_MELS, 8):
            fb = MELFB[k] / MELFB[k].max()
            cv.line(list(zip(xs, my1 - 6 - fb[keep] * (my1 - my0 - 16) * 0.55)), ACC, 1.5, wa * 0.55)
        ys = my1 - 6 - np.clip(sp[keep], 0, 1) * (my1 - my0 - 20)
        cv.line(list(zip(xs, ys)), INK, 2, wa)
        cv.text(bx0, my0 - 12, '|FFT| · mel filters', size=28, col=MUTED, a=wa, anchor='ls')
        cv.text(bx1, my1 + 6, '0 – 8 kHz', size=24, col=MUTED, a=wa, anchor='ra')
        cv.arrow(bx1 + 8, mm, 910, mm, MUTED, wa)
        # (c) one column
        mcol = spec_rgb(ST[:, j:j + 1], DT[:, j:j + 1], 0)
        cv.image(mcol, 920, my0, 56, my1 - my0, wa, Image.NEAREST)
        cv.rect(920, my0, 56, my1 - my0, outline=ACC, lw=3, a=wa)
        cv.text(920, my0 - 12, 'one column', size=28, col=MUTED, a=wa, anchor='ls')
        # link to spectrogram column
        cx = SX0 + sw * j / (NCOL - 1)
        cv.line([(948, my1 + 4), (948, 548), (cx, 548), (cx, SY0)], ACC, 2, wa * 0.7)
    # spectrogram building
    img = spec_rgb(ST, DT, m)
    vis = np.full_like(img, 255)
    k = NCOL if m > 0 else j + 1
    vis[:, :k] = img[:, :k]
    full = np.array(Image.fromarray(vis).resize((sw * S, sh * S), Image.NEAREST if m == 0 else Image.BILINEAR))
    # white where not yet built (blend bilinear edge cleanly)
    cv.image(full, SX0, SY0, sw, sh)
    spec_axes(cv, SX0, SY0, sw, sh)
    colorbar(cv, 1170, SY0, 26, sh, m)
    lab = 'mel magnitude (linear)' if m < 0.5 else 'log-mel · dB scale'
    cv.text(SX0, SY0 - 14, lab, size=28, col=INK, anchor='ls')
    cv.note('illustrative signal · synthesized')


def scene3(cv, u):
    cv.tag('3 · what paresis changes')
    pw, ph = 500, 400
    xs = (110, 700)
    y0 = 180
    titles = ['typical voice', 'vocal-fold paresis']
    for xx, D, Sx, t in zip(xs, (DT, DP), (ST, SP), titles):
        cv.text(xx, y0 - 16, t, size=32, anchor='ls')
        cv.image(spec_rgb(Sx, D, 1), xx, y0, pw, ph)
        spec_axes(cv, xx, y0, pw, ph, xt=(0, 1, 2), xlabel=False, ylabel=False, size=26)
    cv.text(xs[0] + pw / 2, y0 + ph + 44, 'time (s)', size=28, col=MUTED, anchor='ma')
    cv.vtext(30, y0 + ph / 2, 'mel frequency (Hz)', size=28)
    # callouts on the paresis panel
    px = xs[1]
    def fy(f):
        return y0 + ph * (1 - freq_y(f))
    items = [
        ('A', 'upper harmonics weaker, blurred', (px + .08 * pw, fy(5200), .84 * pw, fy(2600) - fy(5200)), 0.4),
        ('B', 'noise between harmonics (breathiness)', (px + .08 * pw, fy(2300), .84 * pw, fy(800) - fy(2300)), 1.2),
        ('C', 'irregular cycles: jitter, shimmer, unstable F0', (px + .08 * pw, fy(700), .84 * pw, fy(100) - fy(700)), 2.0),
    ]
    for i, (L, txt, (bx, by, bw, bh), t0) in enumerate(items):
        a = seg(u, t0, t0 + 0.5)
        if a > 0:
            cv.rect(bx, by, bw, bh, outline=(255, 255, 255), lw=3, a=a)
            cv.rect(bx - 2, by - 2, 38, 38, outline=None, fill=ACC, a=a)
            cv.text(bx + 17, by + 17, L, size=28, col=WHITE, a=a, anchor='mm')
            ty = 690 + i * 62
            cv.rect(80, ty - 4, 38, 42, outline=None, fill=ACC, a=a)
            cv.text(99, ty + 17, L, size=28, col=WHITE, a=a, anchor='mm')
            cv.text(138, ty + 17, txt, 'sans', 36, INK, a, anchor='lm')
    cv.note('illustrative signals · synthesized')


def row_panels(cv, a_pre, a_post, x_pre, x_post, y, labels_a=1.0):
    pass


def scene4(cv, u):
    cv.tag('4 · model + Grad-CAM')
    py = 235
    LX, RX = 60, 660
    tA = seg(u, 10.6, 11.4)            # grid fades in only after the old content is gone            # transition to final layout
    # titles/captions
    block_a = (1 - seg(u, 9.8, 10.4)) * seg(u, 0.2, 0.8)
    # --- input panel (day 2 log-mel -> Grad-CAM); fades out as the 2x2 comparison appears
    gcm = seg(u, 6.8, 9.2)
    fo = 1 - seg(u, 9.8, 10.4)
    px = LX
    pa = seg(u, 0.0, 0.5)
    lm, gc = PANEL['d2_lm'], PANEL['d2_gc']
    comp = lm.copy()
    xs_ = int(lm.size[0] * gcm)
    if xs_ > 0:
        comp.paste(gc.crop((0, 0, xs_, gc.size[1])), (0, 0))      # wipe: overlay sweeps across the spectrogram
    cv.image(comp, px, py, 560, PH, pa * fo)
    if 0 < gcm < 1:
        cv.line([(px + 560 * gcm, py - 6), (px + 560 * gcm, py + PH + 6)], ACC, 4, fo)
    cv.rect(px, py, 560, PH, outline=RULE, lw=2, a=pa * fo)
    cv.text(LX, py - 16, 'day 2 · log-mel input' if gcm < 0.02 else ('day 2 · Grad-CAM overlay' if gcm > 0.98 else 'log-mel  +  Grad-CAM heatmap'), size=30, a=fo * pa, anchor='ls')
    # --- network block (fades with 1-tA)
    if block_a > 0:
        a = block_a
        bx, by, bw, bh = 700, 235, 520, 190
        cv.rect(bx, by, bw, bh, outline=INK, lw=3, a=a, r=10)
        # schematic stages
        heights = (110, 90, 70, 52, 36)
        x = bx + 30
        act = seg(u, 2.2, 4.4)
        for i, hgt in enumerate(heights):
            wd = 62
            lit = ease(act * 6 - i)   # sweep of activation through stages
            cv.rect(x, by + 24 + (110 - hgt) / 2, wd, hgt, outline=INK, fill=mixc(ACC, lit), lw=2, a=a)
            x += wd + 16
        cv.text(bx + bw / 2, by + bh - 28, 'ResNet-50 · log-mel input', size=28, a=a, anchor='mm')
        # arrows
        flow = seg(u, 1.4, 2.4)
        cv.arrow(628, py + 100, bx - 8, by + 90, MUTED, a * flow)
        cv.arrow(bx + bw / 2, by + bh + 6, bx + bw / 2, 500, MUTED, a * seg(u, 4.0, 4.6))
        # output bar
        fill = seg(u, 4.6, 5.8) * 0.99
        oy = 520
        cv.text(bx, oy - 14, 'P(paresis)', size=30, a=a, anchor='ls')
        cv.rect(bx, oy, bw, 48, outline=INK, lw=3, a=a)
        cv.rect(bx, oy, bw * fill, 48, outline=None, fill=ACC, a=a)
        cv.text(bx + bw, oy - 14, '%.2f' % fill, size=34, a=a * seg(u, 4.6, 5.0), anchor='rs')
    # captions
    def cap(s, a, y=725, col=INK):
        cv.text(60, y, s, 'sans', 40, col, a)
    c1 = seg(u, 0.4, 1.0) * (1 - seg(u, 2.2, 2.6))
    c2 = seg(u, 2.4, 2.9) * (1 - seg(u, 4.2, 4.6))
    c2b = seg(u, 4.8, 5.3) * (1 - seg(u, 6.4, 6.8))
    c3 = seg(u, 7.0, 7.5) * (1 - seg(u, 9.6, 10.0))
    c4 = seg(u, 11.5, 12.0)
    cap('Real day-2 recording, as a log-mel spectrogram', c1)
    cap('A ResNet-50 turns the spectrogram into features...', c2)
    cap('...and outputs a score: P(paresis) = 0.99', c2b)
    cap('Grad-CAM is an overlay: a heatmap drawn on top of the same', c3, 725)
    cap('spectrogram, showing which regions pushed the score up', c3, 775)
    # --- final 2x2 comparison: columns = before / after surgery, rows = input / Grad-CAM
    if tA > 0:
        gw = 400
        gh = int(gw * 169 / 228)
        cx = (170, 710)
        ry = (205, 205 + gh + 40)
        cv.text(cx[0] + gw / 2, 162, 'BEFORE surgery (pre-op)', size=30, a=tA, anchor='ms')
        cv.text(cx[1] + gw / 2, 162, 'AFTER surgery (day 2)', size=30, a=tA, anchor='ms')
        cv.text(cx[0] + gw / 2, 192, 'P(paresis) = 0.92', 'sans', 28, MUTED, tA, anchor='ms')
        cv.text(cx[1] + gw / 2, 192, 'P(paresis) = 0.99', 'sans', 28, MUTED, tA, anchor='ms')
        ry = (215, 215 + gh + 28)
        keys = (('pre_lm', 'd2_lm'), ('pre_gc', 'd2_gc'))
        for r in range(2):
            for c in range(2):
                cv.image(PANEL[keys[r][c]], cx[c], ry[r], gw, gh, tA)
                cv.rect(cx[c], ry[r], gw, gh, outline=RULE, lw=2, a=tA)
        cv.vtext(80, ry[0] + gh / 2, 'log-mel input', size=28, col=INK, a=tA)
        cv.vtext(80, ry[1] + gh / 2, 'Grad-CAM: model focus', size=28, col=INK, a=tA)
        cv.arrow(cx[0] + gw + 14, ry[0] + gh / 2, cx[1] - 14, ry[0] + gh / 2, MUTED, tA)
        cv.text((cx[0] + gw + cx[1]) / 2, ry[0] + gh / 2 - 20, 'surgery', size=24, col=MUTED, a=tA, anchor='ms')
    cv.text(W / 2, 900, 'Same patient, before and after surgery: the model still flags paresis.', 'sans', 34, INK, c4, anchor='mm')
    cv.note('real model outputs · schematic network')


from scipy.ndimage import gaussian_filter
_YT2 = voice(False, 11)
_DT2 = (lambda S: np.clip(librosa.power_to_db(S, ref=REF, top_db=None), -70, 0))(mel_power(_YT2))
_HP = gaussian_filter(np.abs(DP - DT), 5)
_HP = _HP / _HP.max()
_HT = gaussian_filter(np.abs(_DT2 - DT), 5)
_HT = np.clip(_HT / (np.abs(DP - DT).max() * 0.35 * 1.0), 0, 1) * 0.25 + 0.0
VIR = colormaps['viridis']


def overlay_rgb(D, Sx, H_, k):
    base = spec_rgb(Sx, D, 1).astype(float)
    heat = (VIR(np.flipud(H_))[..., :3] * 255)
    return (base * (1 - 0.6 * k) + heat * 0.6 * k).astype(np.uint8)


def scene5(cv, u):
    cv.tag('5 · before / after')
    # intro card, then the content after a pause
    ia = seg(u, 0.5, 1.2) * (1 - seg(u, 3.0, 3.6))
    cv.text(W / 2, 430, 'Now take a patient whose voice', 'sans', 50, INK, ia, anchor='mm')
    cv.text(W / 2, 500, 'was healthy before the operation.', 'sans', 50, INK, ia, anchor='mm')
    if u > 3.6:
        scene5_main(cv, u - 3.6)


def scene5_main(cv, u):
    gw, gh = 420, 300
    cx = (160, 700)
    ry = (215, 215 + gh + 30)
    al = seg(u, 0.2, 0.9)
    cv.text(cx[0] + gw / 2, 162, 'BEFORE surgery', size=30, a=al, anchor='ms')
    cv.text(cx[1] + gw / 2, 162, 'AFTER surgery', size=30, a=al, anchor='ms')
    pa = seg(u, 1.0, 1.6)
    cv.text(cx[0] + gw / 2, 192, 'P(paresis) = 0.08 · no paresis', 'sans', 28, MUTED, pa, anchor='ms')
    cv.text(cx[1] + gw / 2, 192, 'P(paresis) = 0.93 · new paresis', 'sans', 28, MUTED, pa, anchor='ms')
    k = seg(u, 2.4, 4.0)
    for c, (D, Sx, H_) in enumerate(((DT, ST, _HT), (DP, SP, _HP))):
        cv.image(spec_rgb(Sx, D, 1), cx[c], ry[0], gw, gh, al)
        cv.rect(cx[c], ry[0], gw, gh, outline=RULE, lw=2, a=al)
        cv.image(overlay_rgb(D, Sx, H_, 1.0), cx[c], ry[1], gw, gh, k)
        cv.image(spec_rgb(Sx, D, 1), cx[c], ry[1], gw, gh, al * (1 - k))
        cv.rect(cx[c], ry[1], gw, gh, outline=RULE, lw=2, a=al)
    cv.vtext(80, ry[0] + gh / 2, 'log-mel input', size=28, col=INK, a=al)
    cv.vtext(80, ry[1] + gh / 2, 'Grad-CAM overlay', size=28, col=INK, a=al)
    cv.arrow(cx[0] + gw + 14, ry[0] + gh / 2, cx[1] - 14, ry[0] + gh / 2, MUTED, al)
    cv.text((cx[0] + gw + cx[1]) / 2, ry[0] + gh / 2 - 20, 'surgery', size=24, col=MUTED, a=al, anchor='ms')
    px = cx[1]
    def fy(f):
        return ry[1] + gh * (1 - freq_y(f))
    items = [('A', (px + .08 * gw, fy(5200), .84 * gw, fy(2600) - fy(5200)), 4.4),
             ('B', (px + .08 * gw, fy(2300), .84 * gw, fy(800) - fy(2300)), 5.0),
             ('C', (px + .08 * gw, fy(700), .84 * gw, fy(100) - fy(700)), 5.6)]
    for L, (bx, by, bw, bh), t0 in items:
        a = seg(u, t0, t0 + 0.5)
        cv.rect(bx, by, bw, bh, outline=WHITE, lw=3, a=a)
        cv.rect(bx - 2, by - 2, 38, 38, outline=None, fill=ACC, a=a)
        cv.text(bx + 17, by + 17, L, size=28, col=WHITE, a=a, anchor='mm')
    c1 = seg(u, 1.0, 1.5) * (1 - seg(u, 2.2, 2.6))
    c2 = seg(u, 2.8, 3.3) * (1 - seg(u, 4.2, 4.6))
    c3 = seg(u, 4.6, 5.2)
    cv.text(W / 2, 895, 'A patient with no paresis before the operation...', 'sans', 36, INK, c1, anchor='mm')
    cv.text(W / 2, 895, 'Grad-CAM stays quiet before, and lights up after.', 'sans', 36, INK, c2, anchor='mm')
    cv.text(W / 2, 895, 'A weak upper harmonics · B breathy noise · C irregular cycles', 'sans', 34, INK, c3, anchor='mm')
    cv.note('illustrative · synthesized')


def mixc(c, t):
    return tuple(int(255 + (v - 255) * t * 0.55) for v in c) if t > 0 else WHITE


def frame(t):
    t = (t * SPEED) % TOTAL
    for i, fn in enumerate((scene1, scene2, scene3, scene4, scene5)):
        if B[i] <= t < B[i + 1]:
            u, dur = t - B[i], B[i + 1] - B[i]
            a = 1.0
            if i == 0 and False:
                pass
            a = min(ease(u / FADE), ease((dur - u) / FADE)) if True else 1
            cv = Cv(1.0)
            fn(cv, u)
            img = cv.out()
            if a < 1:      # scene fade: blend the whole finished frame toward white (per-element alpha left stray text)
                img = Image.blend(Image.new('RGB', img.size, WHITE), img, a)
            return img


def _worker(i):
    return frame(i / FPS).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-frames', action='store_true')
    args = ap.parse_args()
    outdir = '/tmp/recurr-viz/out'
    os.makedirs(outdir, exist_ok=True)
    if args.test_frames:
        for name, t in [('s1', 2.2), ('s2a', 5.5), ('s2b', 8.5), ('s2c', 8.9), ('s3', 12.6), ('s4a', 14.9), ('s4b', 16.8), ('s4c', 18.4), ('s4', 19.2), ('s4end', 24.0), ('s4w', 26.5), ('s4net', 21.0), ('s5a', 39.3), ('s5b', 42.1)]:
            frame(t).save(f'{outdir}/{name}.png')
        return
    import imageio_ffmpeg, subprocess
    from multiprocessing import Pool
    n = int(round(TOTAL / SPEED * FPS))
    mp4 = os.path.join(ROOT, 'media', 'recurrsens.mp4')
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', os.environ.get('CRF', '21'), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool() as pool:
        for k, b in enumerate(pool.imap(_worker, range(n), chunksize=4)):
            p.stdin.write(b)
    p.stdin.close(); p.wait()
    # poster: final Grad-CAM comparison frame
    frame((B[4] - FADE - 0.2) / SPEED).save(os.path.join(ROOT, 'media', 'recurrsens-poster.webp'), quality=80, method=6)
    print('wrote', mp4, os.path.getsize(mp4) / 1e6, 'MB', n / FPS, 's')


if __name__ == '__main__':
    main()
