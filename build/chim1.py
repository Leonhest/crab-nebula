"""The northern chimney in the green speed cube: where is it, how bright, at which speeds?  Also: which Hubble and Webb pictures reach it."""
import sys; sys.path.insert(0, "/work")
import os; os.environ["SM"] = "1.0"
from clean import *
import fit as F
t = time.time(); LY = .04 / 206264.806 * 6523.; GR = (T0 - YEAR) / (2020.87 - YEAR)
def ly(p): return (EC + (al["sn2"](p) - EC) * GR - EC) * LY                 # cube pixel -> light years (x west, y north)
s = stars(2024.4); w = WCS(sci("hst_f547m")[0]); H = al["wcs2hst"](w.all_world2pix(s[:, :2], 0)); g = np.stack(np.meshgrid(np.arange(0, 2048, 16.), np.arange(0, 2064, 16.)), -1); L = ly(g); print("cube corners in light years:", ly(np.array([[0, 0], [2047, 0], [0, 2063], [2047, 2063.]])).round(1).tolist())
k = (abs(L[..., 0]) < 3.5) & (L[..., 1] > 3) & (L[..., 1] < 9.8); yy, xx = np.nonzero(k); x0, x1, y0, y1 = xx.min() * 16, min(xx.max() * 16 + 16, 2048), yy.min() * 16, min(yy.max() * 16 + 16, 2064); print("chimney area in cube pixels: x %d-%d, y %d-%d" % (x0, x1, y0, y1)); st = (H - EC) * LY; q = (abs(st[:, 0]) < 3.5) & (st[:, 1] > 5) & (st[:, 1] < 10); print("Gaia stars there:", q.sum())
for n in ("hst_f502n", "hst_f673n", "hst_f631n", "hst_f547m", "jw_f162m"):
    try:
        h, a = sci(n); b = np.array(a[::40, ::40], "f4"); ok = np.isfinite(b) & (b != 0)
        if n[:2] == "jw": W2 = WCS(h).celestial; yy_, xx_ = np.nonzero(ok); sky = W2.all_pix2world(np.c_[xx_ * 40., yy_ * 40.], 0); P = al["wcs2hst"](w.all_world2pix(sky, 0))
        else: yy_, xx_ = np.nonzero(ok); P = np.c_[xx_ * 40., yy_ * 40.]
        P = (P - EC) * LY; print(n, "covers up to y = ", [(c, round(float(P[abs(P[:, 0] - c) < .3, 1].max()), 2)) for c in (-2, -1, 0, 1, 2) if (abs(P[:, 0] - c) < .3).any()])
    except Exception as e: print(n, "?", e)
M = np.memmap(W + "sn2_planes.be32", ">f4", "r", shape=(F.P1 - F.P0, F.NY, F.NX)); S, bad = F.rows_smoothed(M, y0, y1, x0, x1); ny, nx = y1 - y0, x1 - x0; print("spectra", S.shape, "%.0fs" % (time.time() - t), flush=True)
out = np.zeros((ny * nx, 111), "f4"); ns = np.zeros(ny * nx, "f4"); iv = np.arange(0, 441, 4)
def job(a): R, ct, n = F.background(S[a:a + 20000]); return a, (R @ F.UO[iv].T) / F.NO[iv], n, ct
import multiprocessing as mp
CT = np.zeros(ny * nx, "f4")
with mp.Pool(6) as p:
    for a, r, n, c in p.imap_unordered(job, range(0, len(S), 20000)): out[a:a + len(r)] = r; ns[a:a + len(r)] = n; CT[a:a + len(r)] = c
A = out.reshape(ny, nx, 111); V = F.V[iv]; N_ = np.median(ns) / F.NO[220]; print("noise per pixel %.3g %.0fs" % (N_, time.time() - t), flush=True); np.savez(W + "chim1.npz", A=(A[:ny // 2 * 2, :nx // 2 * 2].reshape(ny // 2, 2, nx // 2, 2, 111).mean((1, 3)) / N_).astype("f2"), V=V, box=[x0, x1, y0, y1], N=N_, ct=CT.reshape(ny, nx))
def pic(a, hi): return (255 * np.clip(np.arcsinh(5 * np.clip(a / hi, 0, 1)) / np.arcsinh(5), 0, 1)).astype("u1")[::-1]
sm = lambda a: nd.gaussian_filter(a, 1.2); tot = np.stack([sm(A[..., i]) for i in range(111)], -1); peak = tot.max(-1); Image.fromarray(pic(np.clip(peak - 2.2 * N_ * .3, 0, None), 14 * N_)).save(W + "look/ch_all.png")
R = [pic(np.clip(tot[..., (V >= a) & (V < a + 150)].max(-1) - .7 * N_, 0, None), 9 * N_) for a in range(-600, 600, 150)]; T = np.vstack([np.hstack([r[::2, ::2] for r in R[:4]]), np.hstack([r[::2, ::2] for r in R[4:]])]); Image.fromarray(T).save(W + "look/ch_slices.png"); print("sizes", peak.shape, T.shape, "CHIM1 DONE %.0fs" % (time.time() - t))
