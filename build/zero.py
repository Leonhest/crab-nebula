"""True zero of the speeds.  1) night-sky lines give the red cube's zero, 2) the same threads in red and green give the green cube's error,
3) Earth's own motion is taken off.   -> zero.json: true speed = v + a + b * v / 1000, for v on the green (oxygen) scale used everywhere else."""
import red
from red import *
C = 299792.458; HELIO = -4.6        # km/s, Hawaii to the Sun's rest frame on 2022.98 (astropy)
sg = red.sig; M = np.memmap(W + "sn3_xyz.f4", "f4", "r", shape=SH)
def vac(a): s = 1e4 / a; return a * (1 + 8.34254e-5 + 2.406147e-2 / (130 - s * s) + 1.5998e-4 / (38.9 - s * s))
def ln(lam, v): return np.cos(2 * np.pi * np.outer(sg - 1e8 / lam / (1 + v / C), tt)).mean(1)
OH = vac(np.array([6498.729, 6533.044, 6553.617, 6577.234, 6604.135])); vs = np.arange(-80, 81, 1.); win = np.nonzero((1e8 / sg > 6485) & (1e8 / sg < 6625))[0]; x = np.linspace(-1, 1, len(win)); Bk = np.vander(x, 6); res = []
LN = [np.stack([ln(l, v) for l in np.r_[OH, vac(6562.80)]], 1)[win] for v in vs]
for a in (10, 90, 1260, 1340):
    for b in (10, 90, 1250, 1330):
        q = np.nan_to_num(np.array(M[a:a + 80, b:b + 80, U0 - Z0:U1 - Z0], "f4")).reshape(-1, len(sg)); S = np.median(q, 0)[win]; S = S / np.median(S); r = []
        for A_ in LN: A = np.c_[Bk, A_]; c, *_ = np.linalg.lstsq(A, S, rcond=None); r.append(((S - A @ c) ** 2).sum())
        r = np.array(r); i = int(np.clip(r.argmin(), 1, len(vs) - 2)); res.append(vs[i] + .5 * (r[i - 1] - r[i + 1]) / (r[i - 1] - 2 * r[i] + r[i + 1]))
sky = float(np.median(res)); print("night sky on the red scale: %.1f km/s, from 16 patches (%.1f to %.1f)" % (sky, min(res), max(res)), flush=True)
red.setup(); G = red.G; P = np.load(W + "fit_full.npz")["pts"]; k = P[:, 0].astype(int) * 4096 + P[:, 1].astype(int); u, ix, n = np.unique(k, return_index=True, return_counts=True); P = P[ix[n == 1]]; P = P[P[:, 3] > np.percentile(P[:, 3], 70)]; R = np.random.default_rng(5); s = P[R.permutation(len(P))[:9000]]
q = G(s[:, [1, 0]].astype(float)) - [X0, Y0]; ok = np.all((q > 3) & (q < np.array(SH[:2]) - 4), 1); s, q = s[ok], np.round(q[ok]).astype(int); o = np.lexsort((q[:, 1], q[:, 0])); s, q = s[o], q[o]
S = np.stack([np.nan_to_num(np.array(M[a - 1:a + 2, b - 1:b + 2, U0 - Z0:U1 - Z0], "f4")).mean((0, 1)) for a, b in q]); RR, ns, _ = bgfit(S); a = (UT[0] + UT[1]) @ RR.T; a = np.where(np.abs(V[:, None] - s[None, :, 2]) < 260, a, -1e30); i = np.clip(a.argmax(0), 1, nv - 2); j = np.arange(len(s)); y0, y1, y2 = a[i - 1, j], a[i, j], a[i + 1, j]; v = V[i] + DV * .5 * (y0 - y2) / np.minimum(y0 - 2 * y1 + y2, -1e-30); d = v - s[:, 2]; w = (y1 > 12 * ns) & (abs(d - 64) < 90)
X = np.c_[np.ones(len(s)), s[:, 2] / 1000, (s[:, 1] - 1024) / 500, (s[:, 0] - 1032) / 500]; h = R.random(len(s)) < .5
def fit(m, nc):
    m = m.copy()
    for _ in range(6): c = np.linalg.lstsq(X[m, :nc], d[m], rcond=None)[0]; e = d - X[:, :nc] @ c; m &= abs(e) < 3 * 1.48 * np.median(abs(e[m]))
    return c
c2, c4 = fit(w & h, 2), fit(w & h, 4); T_ = w & ~h; med = lambda e: (np.median(e), 1.48 * np.median(abs(e - np.median(e))))
print("red minus green: %.1f %+.1f per 1000 km/s | on threads not used for the fit: left over %.1f, spread %.1f km/s | also with place on the sky %s: spread %.1f" % (*c2, *med(d[T_] - X[T_][:, :2] @ c2), c4.round(1).tolist(), med(d[T_] - X[T_] @ c4)[1]))
c = fit(w, 2); a0 = float(c[0] - sky + HELIO); json.dump(dict(a=a0, b=float(c[1]), sky=sky, helio=HELIO, red_minus_green=float(c[0])), open(W + "zero.json", "w")); TVx = (2024.4 - YEAR) / C
print("true speed = v + %.1f %+.1f * v/1000 km/s; everything moves %.3f light years away from Earth" % (a0, c[1], a0 * TVx)); print("ZERO DONE")
