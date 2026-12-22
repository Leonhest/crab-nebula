"""Measure hydrogen, nitrogen and sulphur light at the speeds already found from oxygen, and find extra red-only gas."""
from lib import *
import sys, time, multiprocessing as mp
from scipy import ndimage as nd
C = 299792.458; X0, Y0, Z0 = 352, 325, 216; SH = (1440, 1430, 432); U0, U1 = 240, 635
sig = 14109.7384386376 + 2.0823108675667754 * np.arange(U0, U1); L = 677 * 2.943025792e-4 / 1.0381331035821066; GV = 50.
tt = (np.arange(160) + .5) / 160 * L
def line(lam, v):
    s0 = 1e8 / lam; w = np.exp(-2 * (np.pi * s0 * GV / C * tt) ** 2); return np.cos(2 * np.pi * np.outer(sig - s0 / (1 + v / C), tt)) @ (w / w.sum())
DV = 10.; V = np.arange(-2000, 2001, DV); nv = len(V)
T = [np.array([line(6564.61, v) for v in V]), np.array([line(6585.27, v) + line(6549.86, v) / 3.05 for v in V]), np.array([line(6718.29, v) for v in V]), np.array([line(6732.67, v) for v in V])]
T = [t.astype("f4") for t in T]; NT = [np.sqrt((t ** 2).sum(1)) for t in T]; UT = [t / n[:, None] for t, n in zip(T, NT)]
x = np.linspace(-1, 1, len(sig)); B = np.linalg.qr(np.vander(x, 4))[0]
def bgfit(S):
    w = np.ones_like(S)
    for _ in range(6):
        A = np.einsum("nk,ki,kj->nij", w, B, B, optimize=True) + 1e-6 * np.eye(4); c = np.linalg.solve(A, ((S * w) @ B)[..., None])[..., 0]; R = S - c @ B.T
        m = np.maximum(1.4826 * np.median(abs(R), 1), 1e-30)[:, None]; w = ((R < 1.8 * m) & (R > -3.5 * m)).astype("f4")
    ng = np.where(R < 0, -R, np.nan); return R.astype("f4"), np.maximum(1.4826 * np.nanmedian(ng, 1), 1e-30), (c @ B.T).mean(1)
def interp(t, p): i = np.clip(p.astype(int), 0, nv - 2); f = (p - i).astype("f4")[:, None]; return t[i] * (1 - f) + t[i + 1] * f
YEAR = json.load(open(W + "motion.json"))["year"]
G = None
def setup():
    global G
    al = maps(); c0 = np.array(al["center"]); gx, gy = np.meshgrid(np.arange(200, 1900, 25.), np.arange(200, 1900, 25.)); g = np.stack([gx, gy], -1).reshape(-1, 2)
    h = c0 + (al["sn2"](g) - c0) * (2022.98 - YEAR) / (2020.87 - YEAR)          # Hubble frame, moved from the oxygen date to the red date
    q = np.meshgrid(np.arange(200, 1900, 25.), np.arange(200, 1900, 25.)); q = np.stack(q, -1).reshape(-1, 2); inv = Map(al["sn3"](q), q, 3); G = Map(g, inv(h), 3)
    P = np.load(W + "fit_full.npz")["pts"]; o = np.lexsort((P[:, 6], P[:, 1], P[:, 0])); return P[o]
def job(y):
    M = np.memmap(W + "sn3_xyz.f4", "f4", "r", shape=SH); xs = np.arange(250, 1520); q = G(np.c_[xs, np.full(len(xs), y)].astype(float)) - [X0, Y0]
    ok = (q[:, 0] > 3) & (q[:, 0] < SH[0] - 4) & (q[:, 1] > 3) & (q[:, 1] < SH[1] - 4); xs, q = xs[ok], q[ok]
    if not len(xs): return y, np.zeros((0, 12), "f4"), np.zeros((0, 3), "f4")
    a, b = int(q[:, 1].min()) - 3, int(q[:, 1].max()) + 5; i0, i1 = int(q[:, 0].min()) - 3, int(q[:, 0].max()) + 5; a = max(a, 0); i0 = max(i0, 0)
    D = np.nan_to_num(np.array(M[i0:i1, a:b, U0 - Z0:U1 - Z0], "f4")); D = nd.gaussian_filter1d(nd.gaussian_filter1d(D, .65, axis=0), .65, axis=1)
    fx, fy = q[:, 0] - i0, q[:, 1] - a; ix, iy = fx.astype(int), fy.astype(int); ux, uy = (fx - ix)[:, None], (fy - iy)[:, None]
    S = (D[ix, iy] * (1 - ux) * (1 - uy) + D[ix + 1, iy] * ux * (1 - uy) + D[ix, iy + 1] * (1 - ux) * uy + D[ix + 1, iy + 1] * ux * uy).astype("f4")
    R, ns, ct = bgfit(S); s0, s1 = np.searchsorted(PTS[:, 0], [y, y + 1]); p = PTS[s0:s1]; n = np.searchsorted(xs, p[:, 1]); good = (n < len(xs)); n = np.minimum(n, len(xs) - 1); good &= xs[n] == p[:, 1]; p, n = p[good], n[good]
    cnt = np.bincount(n, minlength=len(xs)); start = np.r_[0, np.cumsum(cnt)[:-1]]; out = []; RR = R.copy()
    for m in range(1, 7):
        k = np.nonzero(cnt == m)[0]
        if not len(k): continue
        J = start[k][:, None] + np.arange(m); v = p[J, 2]; pos = (v + 2000) / DV
        A = np.stack([interp(t, pos[:, i]) for i in range(m) for t in T], 1); g = np.einsum("nik,njk->nij", A, A) + 2e-2 * np.eye(4 * m); r = np.einsum("nik,nk->ni", A, R[k])
        z = np.maximum(np.linalg.solve(g, r[..., None])[..., 0], 0); st = 1 / np.abs(g).sum(2).max(1)[:, None]           # brightness can't be negative
        for _ in range(60): z = np.maximum(z - st * (np.einsum("nij,nj->ni", g, z) - r), 0)
        RR[k] = R[k] - np.einsum("ni,nik->nk", z, A); z = z.reshape(len(k), m, 4)
        out.append(np.c_[np.full(z.shape[0] * m, y), np.repeat(xs[k], m), v.ravel(), p[J, 3].ravel(), p[J, 4].ravel(), z.reshape(-1, 4), np.repeat(ns[k], m), p[J, 5].ravel(), np.zeros(z.shape[0] * m)])
    # red-only gas: both sulphur lines and hydrogen or nitrogen at one speed
    for it in range(2):
        z = [np.maximum(RR @ u[::2].T, 0) for u in UT]; s2 = np.minimum(z[2], z[3]); sc = np.where(s2 > 4 * ns[:, None], np.sqrt(z[0] ** 2 + z[1] ** 2 + z[2] ** 2 + z[3] ** 2), 0); j = sc.argmax(1); k = np.nonzero(sc[np.arange(len(j)), j] > 9 * ns)[0]
        if not len(k): break
        pos = 2. * j[k]; A = np.stack([interp(t, pos) for t in T], 1); g = np.einsum("nik,njk->nij", A, A) + 1e-3 * np.eye(4); am = np.maximum(np.linalg.solve(g, np.einsum("nik,nk->ni", A, RR[k])[..., None])[..., 0], 0)
        RR[k] -= np.einsum("ni,nik->nk", am, A); out.append(np.c_[np.full(len(k), y), xs[k], pos * DV - 2000, np.zeros((len(k), 2)), am, ns[k], sc[k, j[k]] / ns[k], np.ones(len(k))])
    return y, (np.concatenate(out) if out else np.zeros((0, 12))).astype("f4"), np.c_[xs, ct, ns].astype("f4")
if __name__ == "__main__":
    PTS = setup(); rows = range(480, 1700) if len(sys.argv) < 2 else range(500, 1540, int(sys.argv[1])); t = time.time()
    with mp.Pool(5) as pool: r = pool.map(job, rows, chunksize=4)
    a = np.concatenate([z[1] for z in r]); ct = np.zeros((2064, 2048, 2), "f4")
    for y, _, c in r: ct[y, c[:, 0].astype(int)] = c[:, 1:]
    np.savez(W + ("red_test.npz" if len(sys.argv) > 1 else "red.npz"), pts=a, cont=ct); o = a[:, 11] == 0; print("points", len(a), "of which red only", (~o).sum(), "%.0f s" % (time.time() - t))
    b = o & (a[:, 10] > 20); h = lambda i: np.median(a[b, i] / a[b, 9]) * NT[0][200]; r = a[~o]; print("red-only strength 10-50-90%:", np.percentile(r[:, 10], [10, 50, 90]).round(1), "outside nebula rows", len(r), "speed 10-50-90%", np.percentile(r[:, 2], [10, 50, 90])); print("bright gas, median strength over noise: hydrogen %.0f nitrogen %.0f sulphur %.0f %.0f" % tuple(h(i) for i in (5, 6, 7, 8)))
    k = b & (a[:, 5] > 10 * a[:, 9]) & (a[:, 4] > 0); print("red/blue hydrogen, raw units: median %.4g, 16-84%% %s" % (np.median(a[k, 5] / a[k, 4]), np.percentile(a[k, 5] / a[k, 4], [16, 84]))); k = b & (a[:, 7] > 10 * a[:, 9]); print("sulphur line ratio 6716/6731: median %.2f" % np.median(a[k, 7] / a[k, 8])); print("REDDONE")
