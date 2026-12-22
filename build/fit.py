"""Find gas speeds in every pixel of the SITELLE SN2 Crab cube (oxygen + hydrogen lines)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import sys, time
import multiprocessing as mp
import numpy as np

C = 299792.458
LO, D = 18538.53456899754, 2.744010445381521      # cube axis: first wavenumber, step (cm-1)
P0, P1 = 344, 810                                 # planes that were downloaded
NX, NY = 2048, 2064
U0, U1 = 352, 802                                 # planes inside the filter
S5007, S4959, SHB = 1e8 / 5008.240, 1e8 / 4960.295, 1e8 / 4862.683   # vacuum wavenumbers
FW = float(os.environ.get("FWHM", "4.14"))        # line width from the scan length (cm-1)
THR = float(os.environ.get("THR", "5.5"))         # detection limit, times the noise
KMAX, VMAX, DV, REL, SEP = 6, 2200.0, 10.0, 0.05, 75.0

sig = LO + D * np.arange(U0, U1)
nu = len(sig)


GV = float(os.environ.get("GV", "0"))             # spread of gas speeds inside one filament (km/s)
SM = float(os.environ.get("SM", "0.8"))           # neighbour averaging in pixels (telescope blur is 3-4 pixels)
_L = 1.20671 / FW / 2                              # scan length (cm)
_t = (np.arange(160) + 0.5) / 160 * _L


def line(s0, v):
    if GV == 0:
        return np.sinc((sig - s0 / (1 + v / C)) * 1.20671 / FW)
    w = np.exp(-2 * (np.pi * s0 * GV / C * _t) ** 2)
    return np.cos(2 * np.pi * np.outer(sig - s0 / (1 + v / C), _t)) @ (w / w.sum())


def rows_smoothed(M, y0, y1, x0=0, x1=None):
    """Spectra of rows y0..y1, averaged lightly with neighbouring pixels."""
    from scipy.ndimage import gaussian_filter1d as g
    pad = 4 if SM else 0
    a, b = max(0, y0 - pad), min(NY, y1 + pad)
    S = np.array(M[U0 - P0:U1 - P0, a:b, x0:x1], "f4")
    bad = ~np.isfinite(S).all(0) | (np.abs(S).max(0) == 0)
    S[:, bad] = 0
    if SM:
        S = g(g(S, SM, axis=1, mode="nearest"), SM, axis=2, mode="nearest")
    S, bad = S[:, y0 - a:y1 - a], bad[y0 - a:y1 - a]
    return S.reshape(nu, -1).T.copy(), bad.ravel()


V = np.arange(-VMAX, VMAX + 0.1, DV)
nv = len(V)
TO = np.array([line(S5007, v) + line(S4959, v) / 2.98 for v in V]).astype("f4")
TH = np.array([line(SHB, v) for v in V]).astype("f4")
NO, NH = np.sqrt((TO ** 2).sum(1)), np.sqrt((TH ** 2).sum(1))
UO, UH = TO / NO[:, None], TH / NH[:, None]
x = np.linspace(-1, 1, nu)
B = np.linalg.qr(np.vander(x, 4))[0]


def mad(R):
    return np.maximum(1.4826 * np.median(np.abs(R), 1), 1e-30)


def background(S):
    w = np.ones_like(S)
    for _ in range(5):
        A = np.einsum("nk,ki,kj->nij", w, B, B, optimize=True) + 1e-6 * np.eye(4)
        c = np.linalg.solve(A, ((S * w) @ B)[..., None])[..., 0]
        R = S - c @ B.T
        m = mad(R)[:, None]
        w = ((R < 2.2 * m) & (R > -3.5 * m)).astype("f4")
    return R.astype("f4"), (c @ B.T).mean(1), mad(R)


def interp(T, p):
    i = np.clip(p.astype(int), 0, nv - 2)
    f = (p - i).astype("f4")[:, None]
    return T[i] * (1 - f) + T[i + 1] * f


def refine(R, p):
    """Best position near p, then the oxygen and hydrogen brightness there."""
    i = np.clip(np.rint(p).astype(int), 4, nv - 5)
    J = i[:, None] + np.arange(-4, 5)
    ao = np.einsum("nk,njk->nj", R, UO[J])
    ah = np.einsum("nk,njk->nj", R, UH[J])
    s = np.maximum(ao, 0) ** 2 + np.maximum(ah, 0) ** 2
    k = np.clip(s.argmax(1), 1, 7)
    n = np.arange(len(p))
    a, b, c = s[n, k - 1], s[n, k], s[n, k + 1]
    d = a - 2 * b + c
    q = i + k - 4 + np.clip(0.5 * (a - c) / np.where(d == 0, 1, d), -0.5, 0.5)
    to, th = interp(TO, q), interp(TH, q)
    fo = (R * to).sum(1) / (to * to).sum(1)
    fh = (R * th).sum(1) / (th * th).sum(1)
    return q, np.maximum(fo, 0), np.maximum(fh, 0)


def model(q, a, b):
    return a[:, None] * interp(TO, q) + b[:, None] * interp(TH, q)


def fit(S):
    N = len(S)
    R, cont, ns = background(S)
    p = np.full((N, KMAX), np.nan)
    fo = np.zeros((N, KMAX), "f4")
    fh = np.zeros((N, KMAX), "f4")
    act = np.arange(N)
    for k in range(KMAX):
        r = R[act]
        s = np.sqrt(np.maximum(r @ UO[::2].T, 0) ** 2 + np.maximum(r @ UH[::2].T, 0) ** 2)
        s[:, :3] = 0
        s[:, -3:] = 0
        j = s.argmax(1)
        ok = s[np.arange(len(act)), j] > THR * ns[act]
        act = act[ok]
        if not len(act):
            break
        q, a, b = refine(R[act], 2.0 * j[ok])
        p[act, k], fo[act, k], fh[act, k] = q, a, b
        R[act] -= model(q, a, b)
        if k:
            for kk in range(k + 1):               # re-fit each component with the others removed
                r = R[act] + model(p[act, kk], fo[act, kk], fh[act, kk])
                q, a, b = refine(r, p[act, kk])
                p[act, kk], fo[act, kk], fh[act, kk] = q, a, b
                R[act] = r - model(q, a, b)
        ns[act] = np.minimum(ns[act], mad(R[act]))
    snr = np.sqrt((fo * NO[nv // 2]) ** 2 + (fh * NH[nv // 2]) ** 2) / ns[:, None]
    v = -VMAX + p * DV
    found = np.isfinite(p)
    top = np.where(found, snr, 0).max(1)[:, None]
    keep = found & (snr > THR) & (snr > REL * top)
    o = np.argsort(-np.where(keep, snr, -1), 1)
    v, fo, fh, snr, keep = [np.take_along_axis(z, o, 1) for z in (v, fo, fh, snr, keep)]
    for i in range(1, KMAX):
        for j in range(i):
            keep[:, i] &= ~(keep[:, j] & (np.abs(v[:, i] - v[:, j]) < SEP))
    return v, fo, fh, snr, keep, cont, ns


def job(a):
    f, y0, y1 = a
    M = np.memmap(f, ">f4", "r", shape=(P1 - P0, NY, NX))
    S, bad = rows_smoothed(M, y0, y1)
    out = [fit(S[i:i + 2048]) for i in range(0, len(S), 2048)]
    v, fo, fh, snr, k, ct, ns = [np.concatenate(z) for z in zip(*out)]
    k &= ~bad[:, None]
    n, j = np.nonzero(k)
    pts = np.c_[y0 + n // NX, n % NX, v[n, j], fo[n, j], fh[n, j], snr[n, j], j].astype("f4")
    return y0, pts, ct.astype("f4"), ns.astype("f4")


if __name__ == "__main__":
    f, out, procs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    r0, r1, st = [int(z) for z in (sys.argv[4] if len(sys.argv) > 4 else "0:%d:1" % NY).split(":")]
    rows = [(f, y, min(y + 4, r1)) for y in range(r0, r1, 4 * st)]
    t = time.time()
    pts = []
    CT = np.zeros((NY, NX), "f4")
    NS = np.zeros((NY, NX), "f4")
    with mp.Pool(procs) as pool:
        for i, (y0, a, ct, ns) in enumerate(pool.imap_unordered(job, rows)):
            pts.append(a)
            m = len(ct) // NX
            CT[y0:y0 + m] = ct.reshape(m, NX)
            NS[y0:y0 + m] = ns.reshape(m, NX)
            if i % 20 == 0 or i == len(rows) - 1:
                print(time.strftime("%H:%M:%S"), "%d/%d row blocks, %d points, %.0fs" % (i + 1, len(rows), sum(map(len, pts)), time.time() - t), flush=True)
    np.savez(out, pts=np.concatenate(pts), cont=CT, noise=NS)
    print("DONE", flush=True)
