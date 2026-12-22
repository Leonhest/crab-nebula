"""Near and far wall of the chimney straight from the green cube, with no detection of single pieces: whole spectra added up through the middle of the tube, layer by layer."""
import os, sys; sys.path.insert(0, "/work"); os.environ["SM"] = "0"; os.environ.setdefault("THR", "5.0")
from clean import *
import fit as F, multiprocessing as mp
from scipy.optimize import nnls
import chim3 as K
C_ = 299792.458
if __name__ == "__main__":
    with mp.Pool(6) as p:
        S = np.concatenate(p.map(K.spec, range(K.y0, K.y1, 30))); R, ct, ns = K.par(p, K.bg, S)
    ny, nx = K.ny, K.nx; Y, X = np.mgrid[K.y0:K.y1, K.x0:K.x1]; L = K.ly(np.stack([X, Y], -1).astype("f8")); lx, ly = L[..., 0], L[..., 1]; R = R.reshape(ny, nx, -1)
    c = ct.reshape(ny, nx); d = c - nd.median_filter(c, 15); m = ~nd.binary_dilation(d > 6 * 1.4826 * np.median(abs(d)), iterations=3)
    vg = np.arange(-600, 841, 40.); B = np.stack([F.interp(F.TO, np.array([(v + F.VMAX) / F.DV]))[0] for v in vg], 1); rng = np.random.default_rng(5); out = []
    for a in np.arange(5.9, 8.5, .32):
        yy = a + .16; xc = -.50 + .1 * (yy - 7); k = m & (ly >= a) & (ly < a + .32) & (abs(lx - xc) < .42); e = m & (ly >= a) & (ly < a + .32) & ((lx < xc - 1.25) | (lx > xc + 1.35)) & (abs(lx - xc) < 2); sky = R[e].mean(0) if yy > 6.7 else 0; I = np.argwhere(k); cell = (I[:, 0] // 6) * 100 + I[:, 1] // 6; u, ci = np.unique(cell, return_inverse=True); G = np.stack([np.bincount(ci, R[k][:, j]) for j in range(R.shape[-1])], 1) - np.bincount(ci)[:, None] * sky
        def walls(w):
            o = nnls(B, w @ G)[0]; f = o * (o > .04 * o.max()); n_ = vg < 150; f_ = ~n_; return [(f[n_] * vg[n_]).sum() / max(f[n_].sum(), 1e-30), (f[f_] * vg[f_]).sum() / max(f[f_].sum(), 1e-30), f[n_].sum(), f[f_].sum()]
        P = walls(np.ones(len(u))); Bt = np.array([walls(np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype("f8")) for _ in range(30)]); s = Bt.std(0); mid = .5 * (P[0] + P[1]); em = (.5 * (Bt[:, 0] + Bt[:, 1])).std(); z = -vtrue(mid) * K.years(yy) / C_; ez = em * K.years(yy) / C_
        out.append((yy, z, ez)); print("height %.2f ly: near wall %.0f+-%.0f, far wall %.0f+-%.0f km/s, middle %.0f+-%.0f -> z %.2f+-%.2f ly, light near:far %.2f" % (yy, P[0], s[0], P[1], s[1], mid, em, z, ez, P[2] / max(P[3], 1e-30)), flush=True)
    o = np.array(out)
    for lo in (5.8, 6.4):
        q = o[o[:, 0] > lo]; w = 1 / np.maximum(q[:, 2], .03); p_, V = np.polyfit(q[:, 0], q[:, 1], 1, w=w, cov="unscaled"); r = (np.polyval(p_, q[:, 0]) - q[:, 1]) * w; print("WALLS above %.1f ly: leans %.1f+-%.1f degrees away from us (study 8+-2); middle seen from the centre %.1f degrees behind the sky plane" % (lo, -np.degrees(np.arctan(p_[0])), np.degrees(V[0, 0] ** .5) * max(1, (r @ r / (len(q) - 2)) ** .5), np.degrees(np.mean(-q[:, 1] / q[:, 0]))))
    print("CHIM6 DONE")
