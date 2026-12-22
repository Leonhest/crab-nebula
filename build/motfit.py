from lib import *
a = np.load(W + "motion.npy"); g = a[a[:, 4] > .55]; dt = 2024.4 - g[:, 5]; T = 2024.4
v = (g[:, :2] * (dt / (T - 1130))[:, None] + g[:, 2:4]) / dt[:, None]          # px per year
def fit(X, V):
    A = np.c_[X, np.ones(len(X))]; ok = np.ones(len(X), bool)
    for _ in range(15):
        C = np.linalg.lstsq(A[ok], V[ok], rcond=None)[0]; e = np.hypot(*(A @ C - V).T); ok = e < 2.5 * np.median(e[ok]) / .8
    return C, e, ok
C, e, ok = fit(g[:, :2], v); M = C[:2].T; c = -np.linalg.solve(M, C[2]); s = .5 * (M + M.T); w, U = np.linalg.eigh(s)
print("patches", len(g), "used", ok.sum(), "| typical leftover %.4f px/yr = %.1f%% of motion at 150 arcsec" % (np.median(e[ok]), 100 * np.median(e[ok]) / (3750 / 910)))
print("expansion centre offset from the published one: %s arcsec" % (c * .04).round(2)); print("expansion age along the two main directions: years", (T - 1 / w).round(0), "directions", np.degrees(np.arctan2(-U[0], U[1])).round(0) % 180, "| mean year %.0f" % (T - 2 / np.trace(M)))
R = np.random.default_rng(0); yr = []
for _ in range(60):
    vis = R.choice(np.unique(g[:, 5]), 4); k = np.concatenate([np.nonzero(g[:, 5] == q)[0] for q in vis]); k = R.choice(k, len(k))
    try: yr.append(T - 2 / np.trace(fit(g[k, :2], v[k])[0][:2].T))
    except Exception: pass
print("year uncertainty: 16-84%", np.percentile(yr, [16, 84]).round(0)); json.dump(dict(M=M.tolist(), c=c.tolist(), year=float(T - 2 / np.trace(M))), open(W + "motion.json", "w"))
for r0, r1 in ((0, 1500), (1500, 2500), (2500, 3500), (3500, 5000)):
    k = ok & (np.hypot(*g[:, :2].T) >= r0) & (np.hypot(*g[:, :2].T) < r1); d = g[k, :2] - c; print("  distance %3d-%3d arcsec: year %.0f (n=%d)" % (r0 * .04, r1 * .04, T - np.median((d ** 2).sum(1) / (v[k] * d).sum(1)), k.sum()))
print("DONE")
