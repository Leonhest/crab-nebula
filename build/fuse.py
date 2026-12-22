"""Give every 0.16 arcsec patch of Hubble's image its measured speeds.
Unknown: light per place and speed. Known: Hubble's sharp picture (sum over speed) and the depth cube (blurred by the air, but with speeds).
Richardson-Lucy style updates find the split that agrees with both.  python fuse.py o|s"""
from clean import *
import multiprocessing as mp
from scipy import ndimage as nd
key = sys.argv[1]; b = 4; ny, nx = NY // b, NX // b; DV = 40.; V0 = -1800.; NV = 91; SEE = float(os.environ.get("SEE", "2.9"))      # seeing blur (sigma) in 0.16 arcsec pixels
def shm(name, shape, dt="f4", new=True):
    p = "/dev/shm/leon_%s_%s" % (key, name)
    if new: f = open(p, "wb"); f.truncate(int(np.prod(shape)) * np.dtype(dt).itemsize); f.close()
    return np.memmap(p, dt, "r+", shape=shape)
def load():
    if key == "o": P = np.load(W + "fit_full.npz")["pts"]; f = P[:, 3]; k = P[:, 5] > 5.5
    else: P = np.load(W + "red.npz")["pts"]; f = P[:, 7] + P[:, 8]; k = ((P[:, 11] == 0) & (f > 1.5 * P[:, 9])) | (P[:, 10] > 14)
    P, f = P[k], f[k]; return P[:, 0].astype(int), P[:, 1].astype(int), P[:, 2], f
def plane(i):
    """One speed slice of the depth cube, resampled to the Hubble grid (moved to Hubble's date); also its mean speed."""
    y, x, v, f = PT; u = (v - V0) / DV; w = np.clip(1 - abs(u - i), 0, None) * f; k = w > 0; a = np.zeros((2064, 2048), "f4"); np.add.at(a, (y[k], x[k]), w[k]); a = nd.gaussian_filter(a, .5)
    C[i] = np.maximum(sample(a, Q), 0); m = np.zeros((2064, 2048), 'f4'); np.add.at(m, (y[k], x[k]), w[k] * (v[k] - V0 - DV * i)); g1 = nd.gaussian_filter(a, 1.); g2 = nd.gaussian_filter(m, 1.); VV[i] = V0 + DV * i + sample(np.where(g1 > 1e-22, g2 / np.maximum(g1, 1e-30), 0).clip(-DV, DV).astype('f4'), Q); return float(C[i].sum())
def blur(a): return nd.gaussian_filter(a, SEE, truncate=3)
def est(i): X = Hb * Wt[i] / np.maximum(TOT, 1e-30); E = blur(X); return i, E
def upd(i):
    X = Hb * Wt[i] / np.maximum(TOT, 1e-30); E = blur(X); r = (C[i] + EPS) / (E + EPS); Wt[i] *= blur(np.clip(r, .05, 20)) ** ACC; return float(((E - C[i]) ** 2).sum()), float((C[i] ** 2).sum())
def tot(j): s = np.s_[j * ny // 40:(j + 1) * ny // 40]; TOT[s] = np.array(Wt[:, s]).sum(0)
if __name__ == "__main__":
    t = time.time(); PT = load(); Q = lowpix("sn2", 2020.87, b); H = np.load(OUT + key + ".npy", mmap_mode="r"); Hb = np.array(H).reshape(ny, b, nx, b).mean((1, 3)); C = shm("C", (NV, ny, nx)); Wt = shm("W", (NV, ny, nx)); TOT = shm("T", (ny, nx)); VV = shm("V", (NV, ny, nx), "f2"); NP = int(os.environ.get("NP", "6")); ACC = 1.4
    with mp.Pool(NP) as p: s = p.map(plane, range(NV))
    n = np.median(PT[3]) ; EPS = float(np.median(PT[3])) * .004; print(key, "points", len(PT[0]), "cube light / Hubble light: %.3f" % (sum(s) / Hb.sum()), "%.0fs" % (time.time() - t), flush=True)
    for i in range(NV): Wt[i] = blur(C[i]) + EPS * .02
    for it in range(int(os.environ.get("IT", "14"))):
        with mp.Pool(NP) as p: p.map(tot, range(40)); e = p.map(upd, range(NV))
        if it in (0, 1, 3, 7, 13): print("round %d mismatch with depth cube %.1f%%  %.0fs" % (it + 1, 100 * (sum(q[0] for q in e) / sum(q[1] for q in e)) ** .5, time.time() - t), flush=True)
    with mp.Pool(NP) as p: p.map(tot, range(40))
    for i in range(NV): Wt[i] = Wt[i] / np.maximum(TOT, 1e-30)
    Wt.flush(); np.save(OUT + key + '_v.npy', np.array(VV)); os.remove('/dev/shm/leon_%s_V' % key); np.save(OUT + key + "_w.npy", np.array(Wt, "f2")); os.remove("/dev/shm/leon_%s_C" % key); os.remove("/dev/shm/leon_%s_T" % key); os.remove("/dev/shm/leon_%s_W" % key)
    w = np.load(OUT + key + "_w.npy", mmap_mode="r"); X = np.zeros((NV, ny // 4), "f4"); c0 = (EC - [CX, CY]) / b; sl = np.array(w[:, :, int(c0[0]) - 40:int(c0[0]) + 40]) * Hb[None, :, int(c0[0]) - 40:int(c0[0]) + 40]; pv = sl.sum(2)[:, :ny // 4 * 4].reshape(NV, -1, 4).sum(2)
    im = np.arcsinh(8 * pv / np.percentile(pv, 99.5)) / np.arcsinh(8); Image.fromarray((255 * np.clip(im, 0, 1)).astype("u1").T[::-1]).resize((NV * 8, pv.shape[1] * 2)).save(W + "look/pv_%s.png" % key); print("FUSEDONE %.0fs" % (time.time() - t))
