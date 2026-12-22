"""Clean, calibrated Hubble images on one grid: gas lines without glow, glow without gas, no stars, no panel steps."""
from lib import *
import sys, time
from scipy import ndimage as nd
from PIL import Image
CX, CY, NX, NY = 1900, 1150, 10000, 9360; T0 = 2024.4
al = maps(); mo = json.load(open(W + "motion.json")); YEAR = mo["year"]; EC = np.array(al["center"]) + mo["c"]      # expansion centre in Hubble pixels
OUT = W + "hi/"; os.makedirs(OUT, exist_ok=True)
def G(a, s):
    """Gaussian blur; wide ones are done on a coarser copy, which is exact enough and much faster."""
    b = 1 if s < 10 else 4 if s < 60 else 8
    if b == 1: return nd.gaussian_filter(a, s)
    c = a.reshape(a.shape[0] // b, b, a.shape[1] // b, b).mean((1, 3)); c = nd.gaussian_filter(c, s / b, mode="nearest"); return up(c, b)
def up(c, b):
    y = np.clip((np.arange(c.shape[0] * b) + .5) / b - .5, 0, c.shape[0] - 1); x = np.clip((np.arange(c.shape[1] * b) + .5) / b - .5, 0, c.shape[1] - 1)
    i, j = np.minimum(y.astype(int), c.shape[0] - 2), np.minimum(x.astype(int), c.shape[1] - 2); u, v = (y - i)[:, None].astype("f4"), (x - j)[None].astype("f4")
    r = c[i] * (1 - u) + c[i + 1] * u; return r[:, j] * (1 - v) + r[:, j + 1] * v
_inv = {}
def lowpix(cam, epoch, b=4):
    """For every b-th Hubble pixel: position in the depth cube, allowing for the expansion since that date (epoch=None: fixed sky)."""
    if cam not in _inv:
        q = np.stack(np.meshgrid(np.arange(150, 1950, 20.), np.arange(150, 1950, 20.)), -1).reshape(-1, 2); _inv[cam] = Map(al[cam](q), q, 3)
    x, y = np.meshgrid(CX + (np.arange(NX // b) + .5) * b - .5, CY + (np.arange(NY // b) + .5) * b - .5); p = np.stack([x, y], -1)
    if epoch: p = EC + (p - EC) * (epoch - YEAR) / (T0 - YEAR)
    return _inv[cam](p)
def sample(im, q): return nd.map_coordinates(im, [q[..., 1], q[..., 0]], order=1, mode="constant")
def crop(n): h, a = sci(n); a = np.array(a[CY:CY + NY, CX:CX + NX], "f4"); bad = ~np.isfinite(a) | (a == 0); a[bad] = 0; return h, a, bad
def fill(a, bad):
    """Fill holes from their surroundings, from fine to coarse."""
    a = np.where(bad, 0, a); w = (~bad).astype("f4"); out = a.copy(); todo = bad.copy()
    for s in (2, 5, 12, 30, 90):
        if not todo.any(): break
        ws = G(w, s); v = G(a, s); k = todo & (ws > .12); out[k] = v[k] / ws[k]; todo &= ~k
    return out, todo
def png(a, n, b=10, p=99.7, g=6):
    c = a[:NY // b * b, :NX // b * b].reshape(NY // b, b, NX // b, b).mean((1, 3)); hi = np.percentile(c, p); Image.fromarray((255 * np.clip(np.arcsinh(g * np.clip(c / hi, 0, 1.3)) / np.arcsinh(g), 0, 1)).astype("u1")[::-1]).save(W + "look/" + n + ".png")
def starmask(F, bad):
    s = stars(T0); w = WCS(sci("hst_f547m")[0]); p = al["wcs2hst"](w.all_world2pix(s[:, :2], 0)) - [CX, CY]; m = np.zeros(F.shape, bool)
    d = F - nd.median_filter(F[::3, ::3], 9).repeat(3, 0).repeat(3, 1)[:F.shape[0], :F.shape[1]] if F.shape[0] % 3 == 0 and F.shape[1] % 3 == 0 else F - up(nd.median_filter(F.reshape(NY // 4, 4, NX // 4, 4).mean((1, 3)), 7), 4)
    n = 1.4826 * np.median(abs(d[~bad][::50])); pk = (nd.maximum_filter(d, 5) == d) & (d > 14 * n); sharp = pk & (nd.uniform_filter(d, 5) * 25 > 1.5 * d) & (d > 2.2 * nd.uniform_filter(np.clip(d, 0, None), 13)); y, x = np.nonzero(sharp); L = [(X, Y, 3 + 2.2 * np.log2(max(d[Y, X] / n / 14, 1))) for X, Y in zip(x, y)]
    L += [(X, Y, max(6., 60 * 10 ** (-.17 * (g - 12)))) for (X, Y), g in zip(p, s[:, 2]) if 0 < X < NX and 0 < Y < NY]
    for X, Y, r in L:
        r = min(r, 160); a, b, c, e = int(max(0, Y - r)), int(min(NY, Y + r + 2)), int(max(0, X - r)), int(min(NX, X + r + 2)); yy, xx = np.mgrid[a:b, c:e]; m[a:b, c:e] |= (yy - Y) ** 2 + (xx - X) ** 2 <= r * r
    print("star spots", len(L), "masked %.2f%%" % (100 * m.mean()), flush=True); return m
if __name__ == "__main__":
    t = time.time(); Z = np.load(W + "fit_full.npz"); P = Z["pts"]; hc, C, badc = crop("hst_f547m"); M = starmask(C, badc); np.save(OUT + "stars.npy", M)
    lo = np.zeros((2064, 2048), "f4"); np.add.at(lo, (P[:, 0].astype(int), P[:, 1].astype(int)), P[:, 3]); ct = Z["cont"].copy(); sky = np.median(ct[100:300, 200:1800]); ct -= sky
    def star_lo(a, r):                                      # take stars out of the low-resolution maps as well
        s = stars(2020.87); w = al["sn2"]; q = np.stack(np.meshgrid(np.arange(150, 1950, 20.), np.arange(150, 1950, 20.)), -1).reshape(-1, 2); inv = Map(w(q), q, 3); p = inv(al["wcs2hst"](WCS(sci("hst_f547m")[0]).all_world2pix(s[:, :2], 0))); m = np.zeros(a.shape, bool); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        for (X, Y), g in zip(p, s[:, 2]):
            if 0 < X < 2048 and 0 < Y < 2064 and g < 19.5: k = max(2.6, r * 10 ** (-.12 * (g - 14))); i, j = int(Y), int(X); K = int(k) + 2; sl = np.s_[max(0, i - K):i + K + 1, max(0, j - K):j + K + 1]; m[sl] |= (yy[sl] - Y) ** 2 + (xx[sl] - X) ** 2 <= k * k
        v = np.where(m, 0, a); g1, w1 = nd.gaussian_filter(v, 3), nd.gaussian_filter((~m).astype("f4"), 3); return np.where(m, g1 / np.maximum(w1, 1e-3), a)
    lo, ct = star_lo(lo, 7), star_lo(ct, 9); qg, qs = lowpix("sn2", 2020.87), lowpix("sn2", None); LO, CT = up(sample(lo, qg).astype("f4"), 4), up(sample(ct, qg).astype("f4"), 4); np.save(OUT + "o_low.npy", LO)
    def merge(hi, bad, low, sig, name):
        """Fine detail from Hubble, overall brightness from the calibrated depth cube."""
        a, left = fill(hi, bad); ok = ~left & ~M; d, l = a - G(a, 12), low - G(low, 40); f = nd.gaussian_filter(a[::8, ::8], 3) - nd.gaussian_filter(a[::8, ::8], 12); g = nd.gaussian_filter(low[::8, ::8], 1.) ; g = nd.gaussian_filter(low[::8, ::8], 3) - nd.gaussian_filter(low[::8, ::8], 12); k = (~bad[::8, ::8]) & (g > np.percentile(g, 80)); s = float((f[k] * g[k]).sum() / (f[k] ** 2).sum()); r = float(np.corrcoef(f[k], g[k])[0, 1])
        wt = G((~bad).astype("f4"), sig); base = G(low, sig) - s * G(a, sig); out = np.where(left, low, s * a + base); n = 1.4826 * np.median(abs((s * (hi - nd.uniform_filter(hi, 5)))[200:900, 200:9000][~bad[200:900, 200:9000]])); print("%s: scale %.3g, agreement with depth cube r=%.3f, noise per pixel %.3g, peak %.3g, %.0fs" % (name, s, r, n, np.percentile(out, 99.9), time.time() - t), flush=True); return np.maximum(out, 0).astype("f4"), s, n
    glow, sg, ng = merge(np.where(M, 0, C), badc | M, CT, 60, "glow"); np.save(OUT + "glow.npy", glow); png(glow, "c_glow"); info = {"glow": [float(sg), float(ng)]}
    Cf = fill(C, badc | M)[0]
    for n, key in (("hst_f502n", "o"),):
        h, F, bad = crop(n); k = hc["PHOTFLAM"] / h["PHOTFLAM"]; L = np.where(M, 0, F - k * Cf); o, s, ns = merge(L, bad | M, LO, 30, "oxygen"); np.save(OUT + key + ".npy", o); png(o, "c_oxygen"); info[key] = [float(s), float(ns)]
        z = o[4147 - 600:4147 + 600, 5017 - 900:5017 + 900]; Image.fromarray((255 * np.clip(np.arcsinh(6 * z / np.percentile(z, 99.7)) / np.arcsinh(6), 0, 1)).astype("u1")[::-1]).save(W + "look/c_zoom.png")
    json.dump(info, open(W + "clean.json", "w")); print("CLEANDONE %.0fs" % (time.time() - t))
