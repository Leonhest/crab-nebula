"""The red and the green speed cubes have slightly different zero points.  Threads seen in both must have one speed, so measure the
smooth difference (sulphur minus oxygen, depending on place and speed) and save it; splat.py takes it off the sulphur.   -> tie.json"""
from clean import *
q = 3; r = {}
for key in "os":
    w = np.array(np.load(OUT + key + "_w.npy", mmap_mode="r")[:, ::q, ::q], "f4"); v = np.array(np.load(OUT + key + "_v.npy", mmap_mode="r")[:, ::q, ::q], "f4"); s = np.maximum(w.sum(0), 1e-9); m = (w * v).sum(0) / s
    f = np.array(np.load(OUT + key + ".npy", mmap_mode="r")).reshape(NY // 4, 4, NX // 4, 4).mean((1, 3))[::q, ::q]; r[key] = (m, np.sqrt(np.maximum((w * v * v).sum(0) / s - m * m, 0)), f)
k = np.ones(r["o"][0].shape, bool)
for key in "os": k &= (r[key][2] > np.percentile(r[key][2], 72)) & (r[key][1] < 70)
D = (r["s"][0] - r["o"][0]); k &= abs(D) < 200; j, i = np.nonzero(k); X, Y, V, D = (i * q * 4 / NX - .5), (j * q * 4 / NY - .5), r["s"][0][k] / 1000., D[k]
F = lambda x, y, v: np.stack([np.ones_like(x), v, v * v, x, y, x * x, x * y, y * y], 1); A = F(X, Y, V); use = np.ones(len(D), bool)
for _ in range(6): c = np.linalg.lstsq(A[use], D[use], rcond=None)[0]; e = D - A @ c; use = abs(e) < 2.5 * 1.48 * np.median(abs(e[use]))
h = np.random.default_rng(1).random(len(D)) < .5; c1 = np.linalg.lstsq(A[h & use], D[h & use], rcond=None)[0]; e1 = D[~h] - A[~h] @ c1; LYV = (T0 - YEAR) / 299792.458
print("TIE places %d, before: median %.1f km/s = %.3f ly; after, on the half not used for the fit: median %.1f km/s, spread %.1f km/s = %.3f ly" % (len(D), np.median(D), np.median(D) * LYV, np.median(e1), 1.48 * np.median(abs(e1 - np.median(e1))), 1.48 * np.median(abs(e1)) * LYV)); print("TIE", c.round(2).tolist())
json.dump(c.tolist(), open(W + "tie.json", "w"))
