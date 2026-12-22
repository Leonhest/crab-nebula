"""Clean one Hubble image: python clean2.py glow | o | s | oi. Real stars and cosmic-ray specks are removed separately, each no wider than needed."""
import clean as K
from clean import *
def specks(F, bad, n, lim=7):
    """Point-like spikes: much sharper than gas can be."""
    f = np.where(bad, 0, F); o = np.zeros(F.shape, bool)
    for a in range(0, NY, 720):
        for b in range(0, NX, 2500):
            y0, y1, x0, x1 = max(0, a - 8), min(NY, a + 728), max(0, b - 8), min(NX, b + 2508); c = f[y0:y1, x0:x1]; md = nd.median_filter(c[::1, ::1], 7); d = c - md
            loc = nd.uniform_filter(abs(d), 15) + n; m = (d > lim * n) & (d > 3.2 * loc) & (d > .25 * np.maximum(md, 0)); o[a:a + 720, b:b + 2500] = m[a - y0:a - y0 + min(720, NY - a), b - x0:b - x0 + min(2500, NX - b)]
    return o
def gaia_xy():
    s = stars(T0); p = al["wcs2hst"](WCS(sci("hst_f547m")[0]).all_world2pix(s[:, :2], 0)) - [CX, CY]; k = (p[:, 0] > 5) & (p[:, 0] < NX - 5) & (p[:, 1] > 5) & (p[:, 1] < NY - 5); return p[k], s[k, 2]
RS = 90
def star_r(F, bad, p, g, floor, frac, cap):
    """How far out each star still shows."""
    r = []
    for (X, Y), m in zip(p, g):
        R = int(min(cap, max(14, RS * 10 ** (-.13 * (m - 12))))); y0, y1, x0, x1 = max(0, int(Y) - 2 * R), min(NY, int(Y) + 2 * R + 1), max(0, int(X) - 2 * R), min(NX, int(X) + 2 * R + 1); c = F[y0:y1, x0:x1]; b = bad[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]; q = np.hypot(yy - Y, xx - X); k = (q > 1.3 * R) & (q < 2 * R) & ~b; bg = np.median(c[k]) if k.sum() > 20 else 0.; out = 4.
        for e in np.geomspace(4, R, 9):
            k = (q > e * .85) & (q < e * 1.15) & ~b
            if k.sum() > 6 and np.percentile(c[k], 70) - bg > floor + frac * max(bg, 0): out = e * 1.2
        r.append(min(out, cap))
    return np.array(r)
def patch(a, hole, p, r):
    """Fill star holes: smooth surroundings plus the texture of the gas right beside them."""
    f, left = fill(a, hole); src = f.copy()
    for (X, Y), q in zip(p, r):
        q = int(np.ceil(q)) + 2; y, x = int(Y), int(X)
        for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2), (3, 1), (-3, -1)):
            u, v = y + int(dy * q * 1.1), x + int(dx * q * 1.1)
            if min(u, v, y, x) < q or max(u, y) >= NY - q - 1 or max(v, x) >= NX - q - 1: continue
            if hole[u - q:u + q + 1, v - q:v + q + 1].mean() > .06: continue
            t = src[u - q:u + q + 1, v - q:v + q + 1]; t = t - nd.gaussian_filter(t, max(1.5, q / 2.5)); yy, xx = np.mgrid[-q:q + 1, -q:q + 1]; w = np.clip((q - np.hypot(yy, xx)) / 3, 0, 1); lv = f[y - q:y + q + 1, x - q:x + q + 1]; sc = np.clip(np.median(lv) / max(np.median(src[u - q:u + q + 1, v - q:v + q + 1]), 1e-9), .3, 1.5); lv += w * sc * t * hole[y - q:y + q + 1, x - q:x + q + 1]; break
    return f, left
def cube_low(kind):
    Z = np.load(W + "fit_full.npz"); P = Z["pts"]; lo = np.zeros((2064, 2048), "f4")
    if kind == "o": np.add.at(lo, (P[:, 0].astype(int), P[:, 1].astype(int)), P[:, 3])
    elif kind == "glow": lo = Z["cont"] - np.median(Z["cont"][100:300, 200:1800])
    else: P = np.load(W + "red.npz")["pts"]; P = P[(P[:, 11] == 0) | (P[:, 10] > 14)]; np.add.at(lo, (P[:, 0].astype(int), P[:, 1].astype(int)), P[:, 7] + P[:, 8])          # already in the oxygen cube's pixels and date
    s = stars(2020.87); q = np.stack(np.meshgrid(np.arange(150, 1950, 20.), np.arange(150, 1950, 20.)), -1).reshape(-1, 2); inv = Map(al["sn2"](q), q, 3); p = inv(al["wcs2hst"](WCS(sci("hst_f547m")[0]).all_world2pix(s[:, :2], 0))); m = np.zeros(lo.shape, bool)
    for (X, Y), g in zip(p, s[:, 2]):
        if 9 < X < 2038 and 9 < Y < 2054 and g < 20: k = max(2.6, (9 if kind == "glow" else 7) * 10 ** (-.12 * (g - 14))); K_ = int(k) + 2; i, j = int(Y), int(X); sl = np.s_[max(0, i - K_):i + K_ + 1, max(0, j - K_):j + K_ + 1]; yy, xx = np.mgrid[sl]; m[sl] |= (yy - Y) ** 2 + (xx - X) ** 2 <= k * k
    v = np.where(m, 0, lo); a = lo
    for sg in (12, 5, 2.5): w = nd.gaussian_filter((~m).astype("f4"), sg); z = nd.gaussian_filter(v, sg) / np.maximum(w, 1e-3); a = np.where(m & (w > .15), z, a)
    return up(sample(a.astype("f4"), lowpix("sn2", 2020.87)).astype("f4"), 4)
if __name__ == "__main__":
    key = sys.argv[1]; t = time.time(); hc, C, badc = crop("hst_f547m"); nz = lambda a, b: float(1.4826 * np.median(abs(np.diff(a[::7], axis=1)[~b[::7, 1:]])) / 1.414); nc = nz(C, badc); p, g = gaia_xy()
    spc = nd.binary_dilation(specks(C, badc, nc), iterations=1); print("specks in glow image %.2f%%, stars %d, %.0fs" % (100 * spc.mean(), len(p), time.time() - t), flush=True)
    if key == "glow":
        RS = 190
        r = star_r(C, badc | spc, p, g, .5 * nc, .02, 260) * 1.25; hole = badc | spc
        # seams between detector halves: long straight rows of specks
        dn = up(spc.reshape(NY // 8, 8, NX // 8, 8).mean((1, 3)).astype("f4"), 1); seam = np.zeros_like(dn)
        for an in np.arange(35, 56, 1.): 
            k = np.zeros((81, 81), "f4"); u = np.arange(-40, 41, .5); k[np.round(40 - u * np.sin(np.radians(an))).astype(int), np.round(40 + u * np.cos(np.radians(an))).astype(int)] = 1; from scipy.signal import fftconvolve; seam = np.maximum(seam, fftconvolve(dn, k / k.sum(), mode="same"))
        bg_ = nd.uniform_filter(dn, 61); sm_ = nd.binary_dilation(seam > .02 + 1.9 * bg_, iterations=1); print("seam area %.2f%%" % (100 * sm_.mean()), flush=True); hole |= sm_.repeat(8, 0).repeat(8, 1); Image.fromarray((np.clip(np.stack([dn * 4, seam * 8, sm_ * .7], -1), 0, 1) * 255).astype("u1")[::-1]).save(W + "look/seam.png")
        for (X, Y), q in zip(p, r): y0, y1, x0, x1 = max(0, int(Y - q)), int(Y + q) + 2, max(0, int(X - q)), int(X + q) + 2; yy, xx = np.mgrid[y0:min(y1, NY), x0:min(x1, NX)]; hole[y0:y1, x0:x1] |= (yy - Y) ** 2 + (xx - X) ** 2 <= q * q
        L = cube_low("glow"); L = np.where(G(badc.astype("f4"), 40) > .02, G(L, 130), L); np.save(OUT + "glow_low.npy", L); f, left = patch(C, hole, p, r); s = 2.12e-17; sig = 48; w = badc.astype("f4"); f = np.where(left, L / s, f); base = G(L - s * f, sig); o = np.where(G(w, 40) > .5, L, s * f + base)
        # panel edges: blend to the depth cube's glow where Hubble has no data
        w8 = nd.binary_dilation(badc[::8, ::8] & (G(w, 40)[::8, ::8] > .5), iterations=14).astype('f4'); e = np.clip(up(nd.gaussian_filter(w8, 9), 8), 0, 1); LL = G(L, 60); o = np.maximum(o * (1 - e) + LL * e, 0)
        c = o[::4]; d = c - nd.median_filter(c, (1, 25)); d = np.clip(d, -25 * s * nc, 25 * s * nc); st = nd.median_filter(d[::8], (41, 1)); st = np.where(abs(st) > .12 * s * nc, st, 0).repeat(32, 0)[:NY]; o = np.maximum(o - st, 0)             # thin vertical streaks
        yy, xx = np.arange(NY)[:, None], np.arange(NX)[None]; tp = lambda a, n: np.clip(np.minimum(a, n - 1 - a) / 420., 0, 1); tq = lambda v: v * v * (3 - 2 * v); o = o * tq(tp(yy, NY)) * tq(tp(xx, NX)); np.save(OUT + "glow.npy", o.astype("f4")); png(o, "c_glow"); n = s * nc
    else:
        F_ = {"o": "hst_f502n", "s": "hst_f673n", "oi": "hst_f631n"}[key]; h, F, bad = crop(F_); n0 = nz(F, bad); k = hc["PHOTFLAM"] / h["PHOTFLAM"] * {"o": 1., "s": 1., "oi": 1.}[key]
        Cf = np.where(spc, fill(C, badc | spc)[0], C); sp = specks(F, bad, n0)
        # glow level in this filter, fitted where there is no gas
        d = lambda a: a.reshape(NY // 20, 20, NX // 20, 20).mean((1, 3)); a1, a2, bb = d(F), d(Cf), d((bad | badc | sp).astype("f4")) == 0; best = None; x, y = a2[bb], a1[bb]; ed = np.percentile(x, np.linspace(30, 99.5, 25)); lo_ = [(np.median(x[q]), np.percentile(y[q], 4)) for q in ((x >= ed[i]) & (x < ed[i + 1]) for i in range(24))]; lo_ = np.array(lo_); kf = np.polyfit(lo_[:, 0], lo_[:, 1], 1); print("glow factor: from calibration %.3f, from gas-free places %.3f" % (k, kf[0]), flush=True)
        sb = nd.uniform_filter(np.where(badc, 0, Cf), 3) if key != "x" else Cf; pr = star_r(C, badc | spc, p, g, 0, 0, 1) * 0 + 4; D = F - k * Cf; r = star_r(abs(D), bad | sp, p, g, .8 * n0, .25, 70); hole = bad | nd.binary_dilation(sp, iterations=1)
        for (X, Y), q in zip(p, r): y0, y1, x0, x1 = max(0, int(Y - q)), int(Y + q) + 2, max(0, int(X - q)), int(X + q) + 2; yy, xx = np.mgrid[y0:min(y1, NY), x0:min(x1, NX)]; hole[y0:y1, x0:x1] |= (yy - Y) ** 2 + (xx - X) ** 2 <= q * q
        f, left = patch(np.where(badc, F - k * np.median(Cf[~badc]) * 0, D), hole, p, r)
        if key == "oi": s = 1.; L = np.zeros_like(f); o = f - G(np.minimum(f, 0), 30); r_ = 0
        else:
            L = cube_low(key); np.save(OUT + key + "_low.npy", L); u, v = f[::8, ::8], L[::8, ::8]; bp = lambda a: nd.gaussian_filter(a, 3) - nd.gaussian_filter(a, 12); u, v = bp(u), bp(v); q = (~hole[::8, ::8]) & (v > np.percentile(v, 80)); s = float((u[q] * v[q]).sum() / (u[q] ** 2).sum()); r_ = float(np.corrcoef(u[q], v[q])[0, 1]); f = np.where(left, L / s, f); w = G(bad.astype("f4"), 25); e = np.clip(w * 2, 0, 1); o = s * f + G(L - s * f, 30); o = np.maximum(o * (1 - e) + L * e, 0)
        n = s * n0; print("%s: specks %.2f%%, scale %.3g, agreement with depth cube %.3f, noise %.3g, 99.9%% level %.3g" % (key, 100 * sp.mean(), s, r_, n, np.percentile(o, 99.9)), flush=True); np.save(OUT + key + ".npy", o.astype("f4")); png(o, "c_" + key); z = np.maximum(o[4147 - 600:4147 + 600, 5017 - 900:5017 + 900], 0); Image.fromarray((255 * np.clip(np.arcsinh(6 * z / np.percentile(z, 99.7)) / np.arcsinh(6), 0, 1)).astype("u1")[::-1]).save(W + "look/z_%s.png" % key)
    json.dump(dict(noise=float(n)), open(OUT + key + ".json", "w")); print("CLEANDONE %.0fs" % (time.time() - t))
