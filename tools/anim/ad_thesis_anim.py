"""
Explainer animation for the Alzheimer's-prediction thesis (media/ad-thesis.mp4 + poster).

Storyboard (1280x960, 30 fps, ~22 s loop):
  1 voxel -> 2 BOLD -> 3 regions (Schaefer-200, correlation matrix) -> 4 graph -> 5 visits + model

REPRODUCE
  python3 -m venv /tmp/ad-viz/venv
  /tmp/ad-viz/venv/bin/pip install numpy scipy matplotlib pillow nibabel nilearn imageio \
        imageio-ffmpeg fonttools brotli
  # DM Sans / DM Mono: woff2 files in ../../fonts are converted to TTF (fontTools) into WORK/fonts
  /tmp/ad-viz/venv/bin/python tools/anim/ad_thesis_anim.py --work /tmp/ad-viz --site .
  (--poster-only writes just the poster; --test renders one frame per scene to WORK/out/)
  Nothing downloaded or rendered is committed (data and frames stay in WORK).

DATA SOURCES AND LICENSES (all public; no patient data, no ADNI/DELCODE imaging)
  * MNI152 T1 template (nilearn.datasets.load_mni152_template, 2 mm): MNI/ICBM license, free use.
  * Schaefer 2018 atlas, 200 parcels / 7 Yeo networks (CC-BY-style, github.com/ThomasYeoLab/CBIG).
  * nilearn development fMRI sample (nilearn.datasets.fetch_development_fmri, n_subjects=1; OpenNeuro
    ds000228, CC0, Richardson et al. 2018): a real 4D BOLD run, 4 mm voxels, TR = 2 s, 168 volumes.
    NOTE: this sample is movie-watching, not resting state, and is NOT the thesis data.

REAL vs ILLUSTRATIVE
  Real (public sample): MRI slice, fMRI volumes, single-voxel BOLD trace (detrended, 0.01-0.1 Hz band
    pass, % change), parcel mean time series, Pearson correlation matrix (global signal regressed,
    Fisher z), 200 parcel centroids, edge list.
  Method taken from the thesis repo README/figure (graph_construction_pipeline.png): 200 Schaefer nodes,
    Fisher-z correlation, symmetrised top-k by |C_ij| (thesis k = 16; the animation draws k = 4 for legibility).
  Illustrative: the visit-to-visit weakening in step 5 (simulated on top of the real connectome, in the
    default-mode network, following the literature on DMN disconnection in AD; it is NOT a result of
    the thesis - the repo's own DMN-overlap test is not significant), the GNN / LSTM boxes and the risk
    bar (no per-patient value is shown). The only thesis number shown is the model-level test AUC 0.878.
"""
import argparse, glob, os, subprocess, sys
import numpy as np

W, H = 1280, 960
FPS = 30
BG, PAPER, WELL, INK, MUTED, RULE = '#f4f3ef', '#fbfaf7', '#e9e7e1', '#111111', '#74726c', '#d9d6ce'
ACC, RED = '#2b4bff', '#ff4f1a'
NET_COL = {'Vis': '#a48ad6', 'SomMot': '#4fb0c6', 'DorsAttn': '#6fb56f', 'SalVentAttn': '#d8b84a',
           'Limbic': '#c58fb8', 'Cont': '#9aa0a6', 'Default': ACC}
DUR = [3.8, 3.8, 4.4, 3.6, 6.3]
FADE = 0.4
TAGS = ['1 · voxel', '2 · BOLD', '3 · regions', '4 · graph', '5 · visits + model']
CAPS = ['a 3D image is made of voxels',
        'neural activity → blood oxygen → BOLD',
        'average voxels per region, then correlate',
        'connectome → sparse graph G_t (top-k)',
        'DMN weakens (illustrative) · test AUC 0.878']
TR = 2.0
PCC = (0.0, -52.0, 26.0)


def hexrgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


# ---------------------------------------------------------------- data prep
def prep(work):
    cache = os.path.join(work, 'cache.npz')
    if os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=True))
    import nibabel as nib
    from nilearn import datasets, image, signal
    from nilearn.plotting import find_parcellation_cut_coords
    dd = os.path.join(work, 'data')
    tpl = datasets.load_mni152_template(resolution=2)
    mask = datasets.load_mni152_brain_mask(resolution=2).get_fdata() > 0
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7, data_dir=dd)
    labs = [l.decode() if isinstance(l, bytes) else l for l in sch.labels if (l.decode() if isinstance(l, bytes) else l) != 'Background']
    nets = np.array([l.split('_')[2] for l in labs])           # 7Networks_LH_Default_PCC_1
    names = np.array(labs)
    func = datasets.fetch_development_fmri(n_subjects=1, data_dir=dd).func[0]
    f = nib.load(func)
    data = f.get_fdata(dtype=np.float32)
    aff = f.affine
    mean = data.mean(-1)
    # voxel containing PCC
    ijk = np.round(np.linalg.inv(aff) @ np.array([*PCC, 1]))[:3].astype(int)
    raw = data[tuple(ijk)]
    pc = (raw / raw.mean() - 1) * 100
    pc = signal.clean(pc[:, None], detrend=True, standardize=False, low_pass=0.1, high_pass=0.01, t_r=TR)[:, 0]
    # atlas
    atl = nib.load(sch.maps)
    A1 = atl.get_fdata().astype(int)
    atl_f = image.resample_to_img(atl, f, interpolation='nearest', force_resample=True, copy_header=True).get_fdata().astype(int)
    ts = np.zeros((200, data.shape[-1]))
    for l in range(1, 201):
        m = atl_f == l
        if m.sum() == 0:                                      # tiny parcel lost at 4 mm: use 1 mm centroid voxel
            c = np.round(np.linalg.inv(aff) @ np.append(find_parcellation_cut_coords(atl)[l - 1], 1))[:3].astype(int)
            m = np.zeros_like(m); m[tuple(np.clip(c, 0, np.array(m.shape) - 1))] = True
        ts[l - 1] = data[m].mean(0)
    ts = (ts / ts.mean(1, keepdims=True) - 1) * 100
    ts = signal.clean(ts.T, detrend=True, standardize=False, low_pass=0.1, high_pass=0.01, t_r=TR).T
    gs = ts.mean(0)
    tsr = ts - np.outer(ts @ gs / (gs @ gs), gs)              # global signal regression
    R = np.corrcoef(tsr)
    np.fill_diagonal(R, 0)
    Z = np.arctanh(np.clip(R, -0.999, 0.999))
    # symmetrised top-k by |Z|, k = 16 (thesis README: graph_construction_pipeline)
    k = 4   # drawn sparsity; the thesis uses k = 16 (too dense to read at this size)
    A = np.zeros((200, 200), bool)
    for i in range(200):
        A[i, np.argsort(-np.abs(Z[i]))[:k]] = True
    A = A | A.T
    cuts = find_parcellation_cut_coords(atl)
    Tt = tpl.get_fdata()
    out = dict(T1=Tt.astype(np.float32), mask=mask, A1=A1.astype(np.int16), a1aff=atl.affine, tplaff=tpl.affine,
               fmean=mean, fsl=data[ijk[0]].astype(np.float32), faff=aff, ijk=ijk, pc=pc, ts=ts, R=R, Z=Z, A=A,
               cuts=cuts, nets=nets, names=names)
    np.savez_compressed(cache, **out)
    return out


# ------------------------------------------------------------------ drawing
class Ctx:
    pass


def setup(work, site):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for p in glob.glob(os.path.join(work, 'fonts', '*.ttf')):
        fm.fontManager.addfont(p)
    c = Ctx()
    c.plt = plt
    c.D = prep(work)
    D = c.D
    plt.rcParams['font.family'] = ['DM Sans 9pt', 'DejaVu Sans']
    c.mono = fm.FontProperties(family=['DM Mono', 'DejaVu Sans Mono'])
    c.sans = fm.FontProperties(family=['DM Sans 9pt', 'DejaVu Sans'], weight=500)
    c.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    c.ax = c.fig.add_axes([0, 0, 1, 1])
    # sagittal slice x = 0
    t1 = D['T1']; ia = int(round((0 - D['tplaff'][0, 3]) / 2))
    s = t1[ia].T[::-1]                                         # rows: z descending; cols: y (anterior right)
    c.t1s = s / 0.95
    nz = np.argwhere(D['T1'][ia] > 0.05)
    c.bbox = (nz[:, 0].min(), nz[:, 0].max(), nz[:, 1].min(), nz[:, 1].max())   # c range, z range (index)
    # fMRI native slice (x = 0 -> index ijk[0]), 59 x 50, shown with z up
    fs = D['fsl']                                              # (59,50,T)
    m = D['fmean'][D['ijk'][0]]
    thr = 0.25 * np.percentile(m, 99)
    c.fmask = m > thr
    c.fvmax = np.percentile(m[c.fmask], 99.5)
    c.fvol = fs
    # atlas slice at 1mm
    aff = D['a1aff']; i1 = int(round((0 - aff[0, 3]) / aff[0, 0]))
    c.lab1 = D['A1'][i1]
    n1 = c.lab1.shape
    c.a1ext_c = ((aff[1, 1] * -0.5 + aff[1, 3] + 134) / 2, (aff[1, 1] * (n1[0] - 0.5) + aff[1, 3] + 134) / 2)
    c.a1ext_z = ((aff[2, 2] * -0.5 + aff[2, 3] + 72) / 2, (aff[2, 2] * (n1[1] - 0.5) + aff[2, 3] + 72) / 2)
    nets = D['nets']
    netcol = np.array([hexrgb(NET_COL[n]) for n in nets])
    c.netcol = netcol
    ov = np.zeros(c.lab1.shape + (4,))
    lab = c.lab1
    nn = np.zeros_like(lab, bool)
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        nn |= (np.roll(lab, (dx, dy), (0, 1)) != lab)
    for l in range(1, 201):
        ov[lab == l, :3] = netcol[l - 1]
    ov[lab > 0, 3] = 0.62
    ov[nn & (lab > 0)] = [1, 1, 1, 0.95]
    c.ov = ov[:, ::-1].transpose(1, 0, 2)                       # -> (z desc, y) ... (n_y, n_z) -> (n_z rows, n_y cols)
    c.ov = np.transpose(ov, (1, 0, 2))[::-1]
    # parcels visible in the slice: pick showcase parcels
    ids = [l for l in np.unique(lab) if l > 0]
    cnt = {l: (lab == l).sum() for l in ids}
    pcc_lab = int(lab[int(round((PCC[1] - aff[1, 3]) / aff[1, 1])), int(round((PCC[2] - aff[2, 3]) / aff[2, 2]))])
    pick = [pcc_lab]
    for nname in ['Vis', 'SomMot', 'Cont', 'Default', 'DorsAttn', 'SalVentAttn']:
        cand = [l for l in ids if nets[l - 1] == nname and l not in pick]
        if cand:
            pick.append(max(cand, key=lambda l: cnt[l]))
    c.pick = pick[:5]
    # network order for matrix
    c.order = np.argsort(np.array([list(NET_COL).index(n) for n in nets]), kind='stable')
    # glass brain outline (axial, x vs y)
    c.mproj = D['mask'].any(2)
    c.dmn = nets == 'Default'
    rng = np.random.RandomState(3)
    ii, jj = np.where(np.triu(D['A'], 1))
    c.ei, c.ej = ii, jj
    c.ew = np.abs(D['Z'][ii, jj])
    c.eorder = np.argsort(-c.ew)
    c.touch = c.dmn[ii] | c.dmn[jj]
    c.u = rng.rand(len(ii))
    from matplotlib.colors import LinearSegmentedColormap
    c.cmap = LinearSegmentedColormap.from_list('div', ['#7a5c3e', PAPER, ACC])
    return c


def px(v):
    return v * 0.72


def label(c, x, y, s, size=28, color=INK, ha='left', va='center', mono=True, weight=None, alpha=1, zorder=20):
    c.ax.text(x, y, s, fontsize=px(size), color=color, ha=ha, va=va, fontproperties=None,
              family=['DM Mono', 'DejaVu Sans Mono'] if mono else ['DM Sans 9pt', 'DejaVu Sans'],
              alpha=alpha, zorder=zorder)


def tag_caption(c, k, a=1.0):
    from matplotlib.patches import Rectangle
    r = Rectangle((44, 36), 12 + 17.2 * len(TAGS[k]) + 12, 52, fc=PAPER, ec=RULE, lw=1.5, zorder=19, alpha=a)
    c.ax.add_patch(r)
    label(c, 56, 62, TAGS[k], 28)
    label(c, 640, 880, CAPS[k], 32, ha='center', mono=False)


def rect(c, x0, y0, x1, y1, fc, ec='none', lw=0, z=1, alpha=1):
    from matplotlib.patches import Rectangle
    r = Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha)
    c.ax.add_patch(r)
    return r


class View:
    """index-coordinate (c, zi) -> pixel mapping for a panel"""
    def __init__(s, panel, cen, hw):
        s.X0, s.Y0, s.X1, s.Y1 = panel
        s.Wp, s.Hp = s.X1 - s.X0, s.Y1 - s.Y0
        s.cen, s.hw = cen, hw
        s.hh = hw * s.Hp / s.Wp

    def x(s, cc): return s.X0 + (cc - (s.cen[0] - s.hw)) / (2 * s.hw) * s.Wp
    def y(s, zz): return s.Y1 - (zz - (s.cen[1] - s.hh)) / (2 * s.hh) * s.Hp


def show(c, v, arr, ext_c, ext_z, cmap=None, vmin=None, vmax=None, alpha=1, z=2, rgba=False):
    # arr rows: z descending (top = high z)
    clip = rect(c, v.X0, v.Y0, v.X1, v.Y1, 'none', z=0)
    kw = {} if rgba else dict(cmap=cmap or 'gray', vmin=vmin, vmax=vmax)
    im = c.ax.imshow(arr, extent=(v.x(ext_c[0]), v.x(ext_c[1]), v.y(ext_z[0]), v.y(ext_z[1])), origin='upper',
                     interpolation='nearest', aspect='auto', alpha=alpha, zorder=z, **kw)
    im.set_clip_path(clip)
    return im


T1EXT = ((-0.5, 116.5), (-0.5, 94.5))
FEXT = ((0, 118), (-4, 96))


def fslice(c, t):
    a = c.fvol[:, :, int(t)].T[::-1]
    return np.where(c.fmask.T[::-1], a, 0)


def pcc_idx():
    return (PCC[1] + 134) / 2, (PCC[2] + 72) / 2


def panel_dark(c, p):
    rect(c, *p, INK, z=0.5)


# --------------------------------------------------------------- scene 1
def scene1(c, t):
    P = (60, 120, 1220, 780)
    panel_dark(c, P)
    b = c.bbox
    cen0 = ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2)
    asp = (P[2] - P[0]) / (P[3] - P[1])
    hw0 = max((b[1] - b[0]) / 2 * 1.06, (b[3] - b[2]) / 2 * 1.06 * asp)
    pc = pcc_idx()
    hw1 = 9.6
    z = seg(t, 0.5, 2.5)
    z = z * z * (3 - 2 * z)
    hw = np.exp((1 - z) * np.log(hw0) + z * np.log(hw1))
    cen = ((1 - z) * cen0[0] + z * pc[0], (1 - z) * cen0[1] + z * pc[1])
    v = View(P, cen, hw)
    show(c, v, c.t1s, *T1EXT, vmin=0, vmax=1)
    fa = seg(t, 1.3, 2.2)
    if fa > 0:
        show(c, v, fslice(c, 40) , *FEXT, vmin=0, vmax=c.fvmax, alpha=fa, z=3)
    # voxel grid
    ga = seg(t, 2.0, 2.7)
    if ga > 0:
        from matplotlib.collections import LineCollection
        segs = []
        for cc in np.arange(0, 119, 2):
            segs.append([(v.x(cc), v.Y0), (v.x(cc), v.Y1)])
        for zz in np.arange(-4, 97, 2):
            segs.append([(v.X0, v.y(zz)), (v.X1, v.y(zz))])
        lc = LineCollection(segs, colors=[(1, 1, 1, 0.28 * ga)], linewidths=1.2, zorder=4)
        c.ax.add_collection(lc)
    ha = seg(t, 2.4, 3.0)
    if ha > 0:
        x0, x1 = v.x(pc[0] - 1), v.x(pc[0] + 1)
        y0, y1 = v.y(pc[1] + 1), v.y(pc[1] - 1)
        rect(c, x0, y0, x1, y1, ACC, z=5, alpha=0.35 * ha)
        rect(c, x0, y0, x1, y1, 'none', ec=ACC, lw=4, z=6, alpha=ha)
        lx, ly = x0 - 70 - 462, y0 - 70
        c.ax.plot([x0, lx + 462], [y0, ly + 26], color=PAPER, lw=3, alpha=ha, zorder=7)
        rect(c, lx, ly - 26, lx + 462, ly + 26, PAPER, z=8, alpha=ha)
        label(c, lx + 14, ly, '1 voxel = 4×4×4 mm', 28, alpha=ha)
    # full-view cue: zoom target marker
    ma = 1 - seg(t, 0.2, 0.9)
    if t > 0.45 and z < 0.1:
        pass
    tag_caption(c, 0)
    label(c, 60, 810, 'MNI152 T1 + public fMRI sample', 28, color=MUTED, alpha=1)


# --------------------------------------------------------------- scene 2
def scene2(c, t):
    ntile = 4
    tw, th, gap = 270, 225, 26
    x0 = (W - (ntile * tw + (ntile - 1) * gap)) / 2
    nvol = 45                                                     # first 90 s
    prog = seg(t, 0.3, 3.4)
    cur = int(prog * (nvol - 1))
    ci = pcc_idx()
    for k in range(ntile):
        vi = min(cur + k - (ntile - 1), nvol - 1)
        vi = max(vi, 0)
        X0 = x0 + k * (tw + gap)
        P = (X0, 124, X0 + tw, 124 + th)
        panel_dark(c, P)
        v = View(P, (63, 44), 48)
        show(c, v, fslice(c, vi), *FEXT, vmin=0, vmax=c.fvmax)
        bx0, bx1 = v.x(ci[0] - 1), v.x(ci[0] + 1)
        by0, by1 = v.y(ci[1] + 1), v.y(ci[1] - 1)
        rect(c, bx0, by0, bx1, by1, 'none', ec=ACC, lw=3.5, z=6)
        label(c, X0 + tw / 2, 124 + th + 28, f't = {int(vi * TR)} s', 28, ha='center')
    # trace panel
    P = (60, 400, 1220, 800)
    rect(c, *P, PAPER, ec=RULE, lw=1.5, z=0.5)
    ax0, ax1, ay0, ay1 = 150, 1120, 460, 760
    pc = c.D['pc'][:nvol]
    tt = np.arange(nvol) * TR
    ymax = 3.0
    def X(tv): return ax0 + tv / (nvol - 1) / TR * (ax1 - ax0)
    def Y(yv): return (ay0 + ay1) / 2 - yv / ymax * (ay1 - ay0) / 2
    c.ax.plot([ax0, ax1], [Y(0)] * 2, color=RULE, lw=2, zorder=1)
    for tv in (0, 30, 60, 90):
        c.ax.plot([X(tv)] * 2, [ay1, ay1 + 8], color=MUTED, lw=2)
        label(c, X(tv), ay1 + 26, str(tv), 28, ha='center', color=MUTED)
    label(c, X(90) + 2, ay1 + 26 + 0, '', 28)
    label(c, 80, 428, 'BOLD, % change', 28, color=MUTED)
    label(c, ax1, 428, 'time (s)', 28, color=MUTED, ha='right')
    n = max(2, cur + 1)
    c.ax.plot(tt[:n] * 1.0 / TR / (nvol - 1) * (ax1 - ax0) / 1 * 0 + X(tt[:n]), Y(np.clip(pc[:n], -ymax, ymax)), color=ACC, lw=4, zorder=3,
              solid_capstyle='round', solid_joinstyle='round')
    c.ax.plot([X(tt[n - 1])], [Y(pc[n - 1])], 'o', color=ACC, ms=px(24), zorder=4)
    tag_caption(c, 1)


# --------------------------------------------------------------- scene 3
def scene3(c, t):
    P = (50, 250, 650, 635)
    panel_dark(c, P)
    b = c.bbox
    asp = (P[2] - P[0]) / (P[3] - P[1])
    hw = max((b[1] - b[0]) / 2 * 1.04, (b[3] - b[2]) / 2 * 1.04 * asp)
    v = View(P, ((b[0] + b[1]) / 2, (b[2] + b[3]) / 2), hw)
    show(c, v, c.t1s, *T1EXT, vmin=0, vmax=1)
    oa = seg(t, 0.2, 1.1)
    show(c, v, c.ov, c.a1ext_c, c.a1ext_z, rgba=True, alpha=oa, z=3)
    D = c.D
    # right: traces then matrix
    tr = seg(t, 1.0, 1.4) * (1 - seg(t, 2.4, 2.8))
    mt = seg(t, 2.4, 2.8)
    pcc_lab = c.pick[0]
    if tr > 0:
        n_sh = len(c.pick)
        rect(c, 690, 200, 1230, 700, PAPER, ec=RULE, lw=1.5, z=1, alpha=tr)
        nt = 56
        for r, l in enumerate(c.pick):
            yc = 270 + r * 92
            if r > (t - 1.0) * 6: continue
            col = c.netcol[l - 1]
            x = np.linspace(710, 1210, nt)
            y = D['ts'][l - 1, :nt]
            y = np.clip(y / 2.0, -1, 1) * 36
            c.ax.plot(x, yc - y, color=col * 0.85, lw=4, alpha=tr, zorder=3)
            # outline parcel
            msk = (c.lab1 == l)
            yy, zz = np.where(msk)
            # parcel centroid in slice
            cc_ = c.a1ext_c[0] + (yy.mean() + 0.5) / msk.shape[0] * (c.a1ext_c[1] - c.a1ext_c[0])
            zz_ = c.a1ext_z[0] + (zz.mean() + 0.5) / msk.shape[1] * (c.a1ext_z[1] - c.a1ext_z[0])
            c.ax.plot([v.x(cc_), 690], [v.y(zz_), yc], color=col * 0.85, lw=2, alpha=0.6 * tr * oa, zorder=4)
            c.ax.plot([v.x(cc_)], [v.y(zz_)], 'o', color=PAPER, mec=col * 0.7, mew=3, ms=px(18), alpha=tr * oa, zorder=5)
    if mt > 0:
        order = c.order
        Zs = D['Z'][np.ix_(order, order)]
        rowprog = seg(t, 2.6, 3.9)
        nrow = int(200 * rowprog)
        rgba = c.cmap((np.clip(Zs, -0.7, 0.7) / 0.7 + 1) / 2)
        rgba[nrow:] = [*hexrgb(WELL), 1]
        im = c.ax.imshow(rgba, extent=(710, 1210, 700, 200), origin='upper', interpolation='nearest', aspect='auto', alpha=mt, zorder=3)
        rect(c, 710, 200, 1210, 700, 'none', ec=RULE, lw=2, z=4, alpha=mt)
        label(c, 960, 160, 'Pearson r · 200 × 200', 28, ha='center', alpha=mt)
    tag_caption(c, 2)


# --------------------------------------------------------------- glass brain
def gb_map(box, scale=None):
    """axial projection: x (left->right), y (posterior->anterior up) -> px"""
    X0, Y0, X1, Y1 = box
    xr, yr = (-72, 72), (-108, 72)
    s = min((X1 - X0) / (xr[1] - xr[0]), (Y1 - Y0) / (yr[1] - yr[0]))
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    return (lambda x: cx + (x + 0) * s), (lambda y: cy - (y + 18) * s), s


def glass(c, box, alpha=1, z=1):
    fx, fy, s = gb_map(box)
    from scipy.ndimage import gaussian_filter
    m = gaussian_filter(c.mproj.astype(float), 1.0)
    aff = c.D['tplaff']
    xs = aff[0, 0] * np.arange(m.shape[0]) + aff[0, 3]
    ys = aff[1, 1] * np.arange(m.shape[1]) + aff[1, 3]
    XX, YY = np.meshgrid(fx(xs), fy(ys), indexing='ij')
    c.ax.contourf(XX, YY, m, levels=[0.5, 2], colors=[WELL], alpha=alpha, zorder=z)
    c.ax.contour(XX, YY, m, levels=[0.5], colors=[RULE], linewidths=2, alpha=alpha, zorder=z + 0.1)
    return fx, fy, s


def edges_draw(c, fx, fy, col_fn, node_cols, nodes_alpha=1, node_r=6, edge_alpha=0.3, shown=None, lw=1.5, z=3):
    from matplotlib.collections import LineCollection
    cu = c.D['cuts']
    xs, ys = fx(cu[:, 0]), fy(cu[:, 1])
    idx = np.arange(len(c.ei)) if shown is None else shown
    segs = [[(xs[c.ei[k]], ys[c.ei[k]]), (xs[c.ej[k]], ys[c.ej[k]])] for k in idx]
    cols = col_fn(idx)
    c.ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=z))
    c.ax.scatter(xs, ys, s=px(node_r * 2) ** 2, c=node_cols, alpha=nodes_alpha, zorder=z + 1, linewidths=0)


# --------------------------------------------------------------- scene 4
def scene4(c, t):
    D = c.D
    order = c.order
    Zs = D['Z'][np.ix_(order, order)]
    As = D['A'][np.ix_(order, order)]
    p = seg(t, 0.6, 1.6)
    rgba = c.cmap((np.clip(Zs, -0.7, 0.7) / 0.7 + 1) / 2)
    binm = np.where(As[..., None], np.array([*hexrgb(ACC), 1]), np.array([*hexrgb(PAPER), 1]))
    rgba = (1 - p) * rgba + p * binm
    c.ax.imshow(rgba, extent=(60, 460, 640, 240), origin='upper', interpolation='nearest', aspect='auto', zorder=3)
    rect(c, 60, 240, 460, 640, 'none', ec=RULE, lw=2, z=4)
    label(c, 260, 200, 'top-k edges' if p > 0.5 else 'Fisher z · 200×200', 28, ha='center')
    ga = seg(t, 1.2, 1.8)
    box = (520, 130, 1230, 790)
    if ga > 0:
        fx, fy, s = glass(c, box, alpha=ga)
        c.ax.annotate('', xy=(540, 440), xytext=(470, 440), arrowprops=dict(arrowstyle='-|>', color=INK, lw=3), alpha=ga, zorder=5)
        ne = seg(t, 1.6, 3.2)
        ordr = c.eorder
        nshow = int(ne * len(ordr))
        shown = ordr[:nshow][::-1]
        edges_draw(c, fx, fy, lambda idx: [(*hexrgb(ACC), 0.32)] * len(idx), ACC, nodes_alpha=ga, node_r=6.5, shown=shown)
    tag_caption(c, 3)


# --------------------------------------------------------------- scene 5
def scene5(c, t):
    D = c.D
    boxes = [(40 + i * 410, 120, 40 + i * 410 + 380, 520) for i in range(3)]
    levels = [0.0, 0.35, 0.75]
    prog = seg(t, 1.0, 2.6)
    ea = lambda i: seg(t, 0.0 + 0.35 * i, 0.6 + 0.35 * i)
    red = hexrgb(RED); blue = hexrgb(ACC)
    for i, bx in enumerate(boxes):
        a = ea(i)
        fx, fy, s = glass(c, bx, alpha=a)
        Lc = levels[i] * prog
        lost = c.touch & (c.u < Lc)
        # ease red-ness per edge
        cols = []
        def colfn(idx):
            out = []
            for k in idx:
                if lost[k]:
                    out.append((*red, 0.8 * a))
                else:
                    out.append((*blue, 0.30 * a))
            return out
        # draw blue first, red on top
        idx = np.arange(len(c.ei))
        order_ = np.concatenate([idx[~lost[idx]], idx[lost[idx]]])
        ncol = np.array([blue] * 200)
        if i > 0:
            ncol = np.where(c.dmn[:, None], (1 - prog) * blue + prog * red, blue)
        edges_draw(c, fx, fy, colfn, ncol, nodes_alpha=a, node_r=5.5, shown=order_)
        label(c, (bx[0] + bx[2]) / 2, 548, f'visit {i + 1}', 28, ha='center', alpha=a,
              color=(RED if (i > 0 and prog > 0.5) else INK))
    # flow
    fa = seg(t, 2.2, 3.2)
    if fa > 0:
        y0, y1 = 610, 740
        def box(x0, x1, txt, bold=False):
            rect(c, x0, y0, x1, y1, PAPER, ec=INK, lw=2, z=2, alpha=fa)
            lines = txt.split('\n')
            for j, ln in enumerate(lines):
                label(c, (x0 + x1) / 2, (y0 + y1) / 2 + (j - (len(lines) - 1) / 2) * 36, ln, 28, ha='center', mono=False, alpha=fa)
        box(50, 390, 'GNN autoencoder\nembedding z per visit')
        box(480, 840, 'time-conditioned\nLSTM')
        box(930, 1230, 'conversion risk')
        for xa, xb in ((395, 475), (845, 925)):
            c.ax.annotate('', xy=(xb, 675), xytext=(xa, 675), arrowprops=dict(arrowstyle='-|>', color=INK, lw=3), alpha=fa, zorder=5)
        rb = seg(t, 3.2, 4.4)
        rect(c, 950, 700, 1210, 722, WELL, z=3, alpha=fa)
        rect(c, 950, 700, 950 + 260 * 0.72 * rb, 722, INK, z=4, alpha=fa)
    tag_caption(c, 4)


SCENES = [scene1, scene2, scene3, scene4, scene5]
STARTS = np.concatenate([[0], np.cumsum(DUR)])
TOTAL = STARTS[-1]


def render(c, T):
    """returns uint8 HxWx3 for global time T"""
    k = int(np.searchsorted(STARTS, T, side='right') - 1)
    k = min(k, len(SCENES) - 1)
    tl = T - STARTS[k]
    left = DUR[k] - tl
    a = draw(c, k, tl)
    if left < FADE:
        w = ease(1 - left / FADE)
        b = draw(c, (k + 1) % len(SCENES), 0.0)
        a = ((1 - w) * a + w * b).astype(np.uint8)
    return a


def draw(c, k, tl):
    ax = c.ax
    ax.clear()
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')
    c.fig.patch.set_facecolor(BG)
    ax.add_patch(__import__('matplotlib').patches.Rectangle((0, 0), W, H, fc=BG, ec='none', zorder=-5))
    SCENES[k](c, tl)
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    c.fig.canvas.draw()
    return np.asarray(c.fig.canvas.buffer_rgba())[:, :, :3].copy()


_C = None


def _w(args):
    global _C
    if _C is None:
        _C = setup(*args[1])
    return args[0], render(_C, args[0] / FPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', default='/tmp/ad-viz')
    ap.add_argument('--site', default='.')
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--poster-only', action='store_true')
    ap.add_argument('--crf', type=int, default=27)
    a = ap.parse_args()
    from PIL import Image
    os.makedirs(os.path.join(a.work, 'out'), exist_ok=True)
    fonts = os.path.join(a.work, 'fonts')
    if not glob.glob(os.path.join(fonts, '*.ttf')):
        from fontTools.ttLib import TTFont
        os.makedirs(fonts, exist_ok=True)
        for p in glob.glob(os.path.join(a.site, 'fonts', '*.woff2')):
            f = TTFont(p); f.flavor = None
            f.save(os.path.join(fonts, os.path.basename(p).replace('.woff2', '.ttf')))
    args = (a.work, a.site)
    if a.test or a.poster_only:
        c = setup(*args)
        if a.test:
            for k in range(5):
                tl = [2.6, 2.5, 3.9, 3.3, 5.0][k]
                Image.fromarray(draw(c, k, tl)).save(os.path.join(a.work, 'out', f'scene{k + 1}.png'))
            for k, tl in ((0, 0.0), (0, 1.5), (1, 1.2), (2, 1.8), (3, 2.0), (4, 2.3)):
                Image.fromarray(draw(c, k, tl)).save(os.path.join(a.work, 'out', f'extra_{k + 1}_{tl}.png'))
        else:
            Image.fromarray(draw(c, 4, 5.6)).save(os.path.join(a.work, 'out', 'poster.png'))
        return
    import multiprocessing as mp
    import imageio_ffmpeg
    n = int(round(TOTAL * FPS))
    mp4 = os.path.join(a.work, 'out', 'ad-thesis.mp4')
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
           '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', str(a.crf), '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', mp4]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    setup(*args)  # builds cache before forking workers
    with mp.Pool(8) as pool:
        for i, fr in pool.imap(_w, [(i, args) for i in range(n)], chunksize=2):
            pr.stdin.write(fr.tobytes())
    pr.stdin.close(); pr.wait()
    c = setup(*args)
    Image.fromarray(draw(c, 4, 5.6)).save(os.path.join(a.work, 'out', 'ad-thesis-poster.webp'), quality=80)


if __name__ == '__main__':
    main()
