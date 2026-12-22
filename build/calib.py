"""Real brightness of gas and glow, and how the different lines go together."""
from clean import *
C = 299792.458; hd = open(W + "header.txt", "rb").read().decode("latin1").split("\n"); print([l[:70] for l in hd if any(k in l for k in ("BUNIT", "FLUX", "STEP ", "STEPNB", "ORDER", "EXPOSURE", "CDELT3"))][:12])
def area(lam, L, GV=50.):                                    # width of one fitted line in Angstrom (its peak is 1)
    s0 = 1e8 / lam; t = (np.arange(4000) + .5) / 4000 * L; return .5 / (np.exp(-2 * (np.pi * s0 * GV / C * t) ** 2).mean() * L) * lam ** 2 / 1e8
L2 = 1.2067 / (2 * 4.14 / 2) ; a2 = area(5008.24, L2); a3 = area(6564.6, .1919); print("line widths in Angstrom: blue %.2f, red %.2f" % (a2, a3))
Z = np.load(W + "fit_full.npz"); P = Z["pts"]; d = np.hypot((P[:, 1] - 876.4) * .3163, (P[:, 0] - 1016.9) * .3163); k = d < 230; u = 1e-17 if np.median(P[:, 3]) > 1e-6 else 1.; print("median oxygen peak", np.median(P[:, 3]), "unit factor", u)
print("total [O III] 5007 %.3g, H-beta %.3g erg/s/cm2 (published H-beta about 1.8e-11, as seen through the dust)" % (P[k, 3].sum() * a2 * u, P[k, 4].sum() * a2 * u))
g = np.load(OUT + "glow.npy", mmap_mode="r"); gl = np.array(g[::4, ::4]); print("total glow %.3g erg/s/cm2/A (published about 1.4e-12: visual magnitude 8.4-8.6)" % (gl.sum() * 16 * (.04 / .3163) ** 2 * u))
R = np.load(W + "red.npz")["pts"]; R = R[(R[:, 11] == 0) & (R[:, 10] > 12)]; o, hb, ha, n2, s2 = R[:, 3], R[:, 4], R[:, 5], R[:, 6], R[:, 7] + R[:, 8]; from scipy.optimize import nnls
q = np.random.default_rng(0).choice(len(R), 300000); f = {}
for n, y in (("ha", ha), ("n2", n2)):
    w = 1 / (o[q] * .3 + s2[q] + 5 * R[q, 9]); f[n] = nnls(np.c_[o[q] * w, s2[q] * w], y[q] * w)[0]; print(n, "= %.3f x oxygen + %.3f x sulphur" % tuple(f[n]))
b = (hb > 4 * np.median(R[:, 9]) * 0 + np.percentile(hb, 60)) & (ha > 8 * R[:, 9]); print("raw red/blue hydrogen for bright hydrogen: %.3f (sum ratio %.3f)" % (np.median(ha[b] / hb[b]), ha[b].sum() / hb[b].sum())); hr = float(ha[b].sum() * a3 / (hb[b].sum() * a2)); print("as light ratio: %.2f; expected through this much dust: 4.9" % hr)
json.dump(dict(a2=a2, a3=a3, u=u, ha=f["ha"].tolist(), n2=f["n2"].tolist(), hr=hr), open(W + "calib.json", "w")); print("CALDONE")
