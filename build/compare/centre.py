"""Independent check: gas thrown out by one explosion should surround its centre evenly. How far are the near and far walls, before and after the correction?"""
import numpy as np
U = np.load("both.npz")["U"].astype("f8"); T = np.load("fit.npz")["T"]; TV = 908.4 / 299792.458
def fix(z): v = -z / TV; return -(v + 72.5 - 9.8 * v / 1000) * TV
def walls(x, y, z, w, R=1.5):
    k = np.hypot(x, y) < R; q = lambda m, p: (lambda o: np.interp(p, np.cumsum(w[m][o]) / w[m].sum(), z[m][o]))(np.argsort(z[m])); n, f = q(k & (z > 0), .5), q(k & (z < 0), .5); a, b = q(k, .02), q(k, .98); return "near wall %.2f, far wall %.2f, off centre by %+.2f ly | outer edges %.2f / %.2f, off centre by %+.2f" % (n, -f, (n + f) / 2, b, -a, (a + b) / 2)
for nm, z in (("ours before", U[:, 2]), ("ours corrected", fix(U[:, 2]))):
    for R in (1., 2.): print(nm, "within %.0f ly of the middle:" % R, walls(U[:, 0], U[:, 1], z, U[:, 3] + U[:, 4], R))
for R in (1., 2.): print("theirs", "within %.0f ly:" % R, walls(*T.T, R))
