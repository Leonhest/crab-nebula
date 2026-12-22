"""Shape of the chimney: a leaning tube with an oval cross-section, fitted to the clouds above the main nebula.  Uncertainty from leaving out random patches."""
import numpy as np, time
from scipy.optimize import least_squares
Q = np.fromfile("/work/hi/sp_c.f4", "f4").reshape(-1, 7).astype("f8"); R = np.random.default_rng(2)
def fit(q, w, lo, hi):
    f = lambda p: np.sqrt(w) * (np.sqrt(((q[:, 0] - p[0] - p[1] * (q[:, 1] - 7.4)) / p[4]) ** 2 + ((q[:, 2] - p[2] - p[3] * (q[:, 1] - 7.4)) / p[5]) ** 2) - 1)
    return least_squares(f, [-.45, .08, -.5, -.05, .65, .95], loss="soft_l1", f_scale=.15 * np.median(np.sqrt(w)), bounds=([-2, -.6, -2, -.6, .3, .4], [1, .6, 1, .6, 1.5, 2])).x
for lo, hi in ((6.5, 8.4), (6.8, 8.4), (6.5, 8.0)):
    k = (Q[:, 1] > lo) & (Q[:, 1] < hi) & (abs(Q[:, 2] + .5) < 1.8) & (abs(Q[:, 0] + .45) < 1.2); q = Q[k][::12]; w = np.minimum(q[:, 4], np.percentile(q[:, 4], 95)); w /= w.mean(); P = fit(q, w, lo, hi); c = (q[:, 0] // .3).astype(int) * 10000 + (q[:, 1] // .3).astype(int) * 100 + (q[:, 2] // .3).astype(int); _, c = np.unique(c, return_inverse=True); B = []
    for _ in range(30): m = np.bincount(R.integers(0, c.max() + 1, c.max() + 1), minlength=c.max() + 1)[c]; j = m > 0; B.append(fit(q[j], w[j] * m[j], lo, hi))
    B = np.array(B); e = B.std(0); d = lambda s: np.degrees(np.arctan(s)); print("TUBE %.1f-%.1f ly, %d pieces: axis leans %.1f+-%.1f degrees west, %.1f+-%.1f away from us; width %.2f+-%.2f, depth %.2f+-%.2f ly; middle at 7.4 ly: x %.2f z %.2f -> seen from the centre %.1f degrees east, %.1f+-%.1f away; hollow: light inside half the radius %.1f%%" % (lo, hi, len(q), d(P[1]), d(e[1]), d(-P[3]), d(e[3]), 2 * P[4], 2 * e[4], 2 * P[5], 2 * e[5], P[0], P[2], d(-P[0] / 7.4), d(-P[2] / 7.4), d(e[2] / 7.4), 100 * w[(((q[:, 0] - P[0] - P[1] * (q[:, 1] - 7.4)) / P[4]) ** 2 + ((q[:, 2] - P[2] - P[3] * (q[:, 1] - 7.4)) / P[5]) ** 2) < .25].sum() / w.sum()), flush=True)
print("CHIM4 DONE")
