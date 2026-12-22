"""Where does the model run out of gas?  Oxygen light in the model against oxygen light in the green cube, on the cube's own pixels, whole sky area."""
import sys; sys.path.insert(0, "/work")
from clean import *
LY = .04 / 206264.806 * 6523.; GR = (T0 - YEAR) / (2020.87 - YEAR); ly = lambda p: (EC + (al["sn2"](p) - EC) * GR - EC) * LY
c = np.array([[CX, CY], [CX + NX, CY], [CX, CY + NY], [CX + NX, CY + NY]]); print("expansion centre in Hubble pixels", EC.round(1), "| Hubble crop in light years:", ((c - EC) * LY).round(2).tolist())
P = np.load(W + "fit_full.npz")["pts"]; print("fit rows %d-%d, columns %d-%d" % (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()))
q = np.stack(np.meshgrid(np.arange(0, 2048, 20.), np.arange(0, 2064, 20.)), -1).reshape(-1, 2); L = ly(q); inv = Map(L, q, 3); print("inverse map scatter in pixels %.3f" % inv.rms)
cube = np.zeros((2064, 2048), "f4"); np.add.at(cube, (P[:, 0].astype(int), P[:, 1].astype(int)), P[:, 3])
S = np.memmap(OUT + "sp_o.f4", "f4", "r").reshape(-1, 7); sup = np.load(OUT + "support.npy"); i = np.clip(((S[:, :3] + 6.6) / (13.2 / 256)).astype(int), 0, 255) // 2; ok = sup[i[:, 2], i[:, 1], i[:, 0]] & (abs(S[:, :3]) < 6.599).all(1)
def paint(k): g = inv(np.array(S[k, :2], "f8")); a = np.zeros((2064, 2048), "f4"); x, y = np.round(g).astype(int).T; m = (x >= 0) & (y >= 0) & (x < 2048) & (y < 2064); np.add.at(a, (y[m], x[m]), S[k, 4][m]); return a
mod = paint(ok); allm = mod + paint(~ok); G = nd.gaussian_filter; print("total oxygen light: cube fit %.4g, model %.4g, model before loose bits were dropped %.4g" % (cube.sum(), mod.sum(), allm.sum()))
Y, X = np.mgrid[:2064, :2048]; l = ly(np.stack([X, Y], -1).astype("f8")); lx, lyy = l[..., 0], l[..., 1]
for a in np.arange(3.5, 9.5, .25):
    k = (lyy >= a) & (lyy < a + .25); j = k & (lx > -1.7) & (lx < .9); print("y %.2f ly | chimney columns: cube %.3g, model %.3g (%.2f), before dropping %.2f | whole width %.2f" % (a, cube[j].sum(), mod[j].sum(), mod[j].sum() / max(cube[j].sum(), 1e-30), allm[j].sum() / max(cube[j].sum(), 1e-30), mod[k].sum() / max(cube[k].sum(), 1e-30)))
A, B = G(cube, 2.5), G(mod, 2.5); hi = np.percentile(A, 97); f = lambda a: (255 * np.clip(np.arcsinh(8 * np.clip(a / hi, 0, 1)) / np.arcsinh(8), 0, 1)).astype("u1")[::-3, ::3]; Image.fromarray(np.hstack([f(A), f(B), f(np.maximum(A - B, 0) * 4)])).save(W + "look/ch_gap.png")
far = np.maximum(A - B, 0) * (B < .3 * A); lab, n = nd.label(G(far, 6) > hi * .004); s = nd.sum(far, lab, np.arange(1, n + 1)); o = np.argsort(-s)[:8]; print("places where most light is missing (x, y in light years, share of all oxygen light %):", [(round(float(lx[lab == k + 1].mean()), 1), round(float(lyy[lab == k + 1].mean()), 1), round(float(100 * s[k] / cube.sum()), 2)) for k in o]); print("CHIM2 DONE")
