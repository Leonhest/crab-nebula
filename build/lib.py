import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
warnings.filterwarnings("ignore")
W = "/work/"; I = W + "img/"
RA0, DE0 = (5 + 34 / 60 + 32.84 / 3600) * 15, 22 + 48.0 / 3600      # explosion centre (Nugent 1998)
def sci(name):
    """Header and image of the SCI extension, also from files that were only partly downloaded."""
    p = I + name + ".fits"; f = open(p, "rb"); pos = 0; k = 0
    while True:
        f.seek(pos); b = b""
        while True:
            c = f.read(2880); b += c
            if any(c[i:i + 80].rstrip() == b"END" for i in range(0, 2880, 80)): break
        h = fits.Header.fromstring(b.decode("latin1")); off = pos + len(b)
        n = abs(h["BITPIX"]) // 8 * int(np.prod([h["NAXIS%d" % (i + 1)] for i in range(h["NAXIS"])])) if h["NAXIS"] else 0
        if h.get("EXTNAME") == "SCI" or (k == 0 and h["NAXIS"] == 2):
            return h, np.memmap(p, ">f4", "r", offset=off, shape=(h["NAXIS2"], h["NAXIS1"]))
        pos = off + (n + 2879) // 2880 * 2880; k += 1
def stars(epoch):
    d = np.genfromtxt(W + "gaia_field.csv", delimiter=",", names=True); dt = epoch - 2016.0
    pr, pd = np.nan_to_num(d["pmra"]), np.nan_to_num(d["pmdec"])
    return np.c_[d["ra"] + pr * dt / 3.6e6 / np.cos(np.radians(d["dec"])), d["dec"] + pd * dt / 3.6e6, d["g"]]
def centroid(im, x, y, r):
    ny, nx = im.shape; xi, yi = int(round(x)), int(round(y))
    if xi < r + 2 or yi < r + 2 or xi >= nx - r - 2 or yi >= ny - r - 2: return None
    c = np.array(im[yi - r:yi + r + 1, xi - r:xi + r + 1], float)
    if not np.isfinite(c).all(): return None
    bg = np.median(c); s = 1.4826 * np.median(abs(c - bg)) + 1e-30; j, i = np.unravel_index(c.argmax(), c.shape)
    if c[j, i] < bg + 12 * s: return None
    q = max(2, r // 3); a = np.clip(c - bg - 3 * s, 0, None); yy, xx = np.mgrid[:2 * r + 1, :2 * r + 1]
    for _ in range(4):
        w = a * ((xx - i) ** 2 + (yy - j) ** 2 <= q * q)
        if w.sum() <= 0: return None
        i, j = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    return xi - r + i, yi - r + j, a.max() / s
def basis(x, y, o): return np.stack([x ** i * y ** j for i in range(o + 1) for j in range(o + 1 - i)], -1)
class Map:
    """Smooth pixel-to-pixel map fitted on stars."""
    def __init__(s, a=None, b=None, o=3, d=None):
        if d: s.o, s.c, s.k, s.C = d["o"], np.array(d["c"]), d["k"], np.array(d["C"]); return
        s.o = o; s.c = a.mean(0); s.k = 1000.; u = (a - s.c) / s.k; ok = np.ones(len(a), bool)
        for _ in range(12):
            s.C = np.linalg.lstsq(basis(u[ok, 0], u[ok, 1], o), b[ok], rcond=None)[0]; e = np.hypot(*(s(a) - b).T); lim = max(3 * 1.4826 * np.median(e[ok]), 1e-6); ok = e < lim
        s.rms, s.n = np.sqrt((e[ok] ** 2).mean() / 2), int(ok.sum())
    def __call__(s, p): p = np.asarray(p, float); u = (p - s.c) / s.k; return basis(u[..., 0], u[..., 1], s.o) @ s.C
    def d(s): return dict(o=s.o, c=s.c.tolist(), k=s.k, C=s.C.tolist())
def maps():
    d = json.load(open(W + "align.json")); return {k: Map(d=v) if isinstance(v, dict) and "C" in v else v for k, v in d.items()}
def vtrue(v):
    """Speed on the green cube's scale -> true speed (zero from the night sky, zero.py)."""
    z = json.load(open(W + "zero.json")); return v + z["a"] + z["b"] * v / 1000
def vgreen(v): z = json.load(open(W + "zero.json")); return (v - z["a"]) / (1 + z["b"] / 1000)
