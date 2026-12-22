"""After giving both gases one shared depth: is every gas still at the speed (= depth) the telescope measured for that gas alone?
Compares light by speed in small squares of sky, model against measurement; a few percent of the sky is enough.   python truth.py o|s"""
from clean import *
key = sys.argv[1]; col = dict(o=4, s=6)[key]; b = 4; TV = (T0 - YEAR) / 299792.458; LY = .04 / 206264.806 * 6523.; c0 = EC - [CX, CY]; V0, DV, NV = -2000., 100., 40; Q = 12            # squares of 12 x 0.16 arcsec, about the sharpness of the speed telescope
c = json.load(open(W + "tie.json"))
def off(x, y, v): v = v / 1000.; return c[0] + c[1] * v + c[2] * v * v + c[3] * x + c[4] * y + c[5] * x * x + c[6] * x * y + c[7] * y * y
ny, nx = NY // b, NX // b; my, mx = ny // Q, nx // Q; w = np.array(np.load(OUT + key + "_w.npy", mmap_mode="r")[:, ::3, ::3], "f4"); v = np.array(np.load(OUT + key + "_v.npy", mmap_mode="r")[:, ::3, ::3], "f4"); H = np.maximum(np.array(np.load(OUT + key + ".npy", mmap_mode="r")), 0).reshape(ny, b, nx, b).mean((1, 3))[::3, ::3]
j, i = np.arange(w.shape[1]) * 3, np.arange(w.shape[2]) * 3
if key == "s": v = v - off(((i + .5) / nx - .5)[None, None], ((j + .5) / ny - .5)[None, :, None], v).astype("f4")
w *= (H / np.maximum(w.sum(0), 1e-9))[None]; J, I = np.minimum(j // Q, my - 1)[None, :, None], np.minimum(i // Q, mx - 1)[None, None, :]; B = lambda idx, k, f: np.bincount(idx[k], f[k], NV * my * mx).reshape(NV, my, mx)
k = np.floor((v - V0) / DV).astype(int); idx = k * my * mx + J * mx + I; g = (k >= 0) & (k < NV); D = B(idx, g, w); Dv = np.bincount((J * mx + I + 0 * k)[g], (w * v)[g], my * mx).reshape(my, mx)
P = np.memmap(OUT + "sp_%s.f4" % key, "f4", "r").reshape(-1, 7)[::2]; x, y = (np.array(P[:, 0]) / LY + c0[0]) / b / Q, (np.array(P[:, 1]) / LY + c0[1]) / b / Q; u = vgreen(-np.array(P[:, 2]) / TV); f = np.array(P[:, col], "f8"); k = np.floor((u - V0) / DV).astype(int); g = (k >= 0) & (k < NV) & (x >= 0) & (y >= 0) & (x < mx) & (y < my); cell = y.astype(int) * mx + x.astype(int); idx = k * my * mx + cell
E = np.bincount(idx[g], f[g], NV * my * mx).reshape(NV, my, mx); Ev = np.bincount(cell[g], (f * u)[g], my * mx).reshape(my, mx); d, e = D.sum(0), E.sum(0); q = (d > np.percentile(d[d > 0], 60)) & (e > 0); dv = (Ev / np.maximum(e, 1e-30) - Dv / np.maximum(d, 1e-30))[q]
sm = lambda a: nd.gaussian_filter1d(a / np.maximum(a.sum(0), 1e-30), 1., axis=0); a, z = sm(D)[:, q], sm(E)[:, q]; shared = np.minimum(a, z).sum(0)
print("TRUTH %s: %d squares | model speed minus measured, km/s 16/50/84%%: %s = light years %s | light at the right speed (100 km/s steps) 16/50/84%%: %s | sky picture match %.4f" % (key, q.sum(), np.percentile(dv, (16, 50, 84)).round(1).tolist(), (np.percentile(dv, (16, 50, 84)) * -TV).round(3).tolist(), np.percentile(shared, (16, 50, 84)).round(3).tolist(), np.corrcoef(d[q], e[q])[0, 1]))
