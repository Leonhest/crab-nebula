"""Zero point of the red speed cube from lines of the night sky (known wavelengths, speed zero as seen from the ground).
OH lines: Osterbrock et al. 1996, wavelengths in air, turned into vacuum here."""
from lib import *
from scipy import ndimage as nd
C = 299792.458; X0, Y0, Z0 = 352, 325, 216; SH = (1440, 1430, 432); U0, U1 = 240, 635
sig = 14109.7384386376 + 2.0823108675667754 * np.arange(U0, U1); L = 677 * 2.943025792e-4 / 1.0381331035821066; tt = (np.arange(160) + .5) / 160 * L
def vac(a): s = 1e4 / a; return a * (1 + 8.34254e-5 + 2.406147e-2 / (130 - s * s) + 1.5998e-4 / (38.9 - s * s))
OH = np.array([6498.729, 6533.044, 6553.617, 6577.234, 6604.135, 6828.469, 6834.008, 6841.945]); HA = 6562.80
def line(lam, v): return np.cos(2 * np.pi * np.outer(sig - 1e8 / lam / (1 + v / C), tt)).mean(1)
M = np.memmap(W + "sn3_xyz.f4", "f4", "r", shape=SH); P = []
for (a, b) in ((20, 20), (20, 1290), (1300, 20), (1300, 1290)):
    q = np.nan_to_num(np.array(M[a:a + 120, b:b + 120, U0 - Z0:U1 - Z0], "f4")).reshape(-1, len(sig)); P.append(np.median(q, 0)); print("corner", a, b, "median level %.3g" % np.median(P[-1]), flush=True)
def fit(S, lams, vs):
    x = np.linspace(-1, 1, len(sig)); B = np.vander(x, 7); best = []
    for v in vs: A = np.c_[B, np.stack([line(l, v) for l in lams], 1)]; c, *_ = np.linalg.lstsq(A, S, rcond=None); best.append(((S - A @ c) ** 2).sum())
    best = np.array(best); i = int(np.argmin(best)); return vs[i], 1 - best[i] / best.max()
vs = np.arange(-260, 261, 2.); S = np.mean([p / np.median(p) for p in P], 0); allv = np.r_[vac(OH), vac(HA)]
for nm, s in [("all corners", S)] + [("corner %d" % i, p / np.median(p)) for i, p in enumerate(P)]:
    print(nm, "| sky lines sit at %.0f km/s if the scale is vacuum (gain %.2f) | at %.0f km/s if it is air (gain %.2f)" % (*fit(s, allv, vs), *fit(s, np.r_[OH, HA], vs)))
for l in OH: v, g = fit(S, np.r_[vac(l)], vs); print("  line %.1f alone: %.0f km/s (gain %.2f)" % (l, v, g))
v, g = fit(S, np.r_[vac(HA)], vs); print("  hydrogen glow of our own air and the Milky Way alone: %.0f km/s (gain %.2f)" % (v, g))
i = nd.maximum_filter1d(S, 9) == S; j = np.nonzero(i)[0]; j = j[np.argsort(-S[j])][:14]; print("strongest peaks (Angstrom on the scale as stored):", sorted([(round(1e8 / sig[k], 1), round(float(S[k]), 2)) for k in j]))
print("SKY DONE")
