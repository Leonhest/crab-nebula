"""The study's own way of measuring the tilt: an oval fitted to each layer, then a line through the middles.  All oxygen clouds in the model, Hubble's part and the chimney together."""
import numpy as np
from scipy.optimize import least_squares
R = np.random.default_rng(3); L = []
for f in ("sp_o", "sp_c"):
    A = np.memmap("/work/hi/%s.f4" % f, "f4", "r").reshape(-1, 7); y = np.array(A[:, 1]); B = np.array(A[(y > 5.2) & (y < 8.6)])
    L.append(B[(B[:, 0] > -1.8) & (B[:, 0] < 1.) & (abs(B[:, 2]) < 2.3) & (B[:, 1] < (6.6 if f == "sp_o" else 9))].astype("f8"))
Q = np.concatenate(L); print("clouds", [len(l) for l in L])
def oval(x, z, w): return least_squares(lambda p: np.sqrt(w) * (np.sqrt(((x - p[0]) / p[2]) ** 2 + ((z - p[1]) / p[3]) ** 2) - 1), [-.5, -.5, .7, 1.], loss="soft_l1", f_scale=.12, bounds=([-1.6, -1.6, .45, .6], [.8, .8, 1.1, 1.5])).x
E = np.arange(5.5, 8.41, .29); C = []
for a in E[:-1]:
    k = (Q[:, 1] >= a) & (Q[:, 1] < a + .29); q = Q[k]
    if len(q) < 300: continue
    # equal say for every direction round the ring, so one bright knot does not pull the middle
    q = q[R.permutation(len(q))[:9000]]; th = np.arctan2(q[:, 2] + .5, (q[:, 0] + .5) * 1.4); b = ((th + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    h = np.bincount(b, q[:, 4], 24); w = q[:, 4] / np.maximum(h[b], .15 * h.max()); w = w / w.mean(); P = oval(q[:, 0], q[:, 2], w); g = []
    for _ in range(16):
        m = np.bincount(R.integers(0, 24, 24), minlength=24)[b]; j = m > 0; g.append(oval(q[j, 0], q[j, 2], w[j] * m[j]))
    e = np.std(g, 0); C.append((a + .145, P[0], P[1], max(e[0], .03), max(e[1], .03)))
    print("layer %.2f ly: middle x %.2f+-%.2f z %.2f+-%.2f, width %.2f depth %.2f" % (a + .145, P[0], e[0], P[1], e[1], 2 * P[2], 2 * P[3]), flush=True)
C = np.array(C)
for lo in (5.5, 5.8, 6.4):
    c = C[C[:, 0] > lo]; o = []
    for j in (1, 2):
        p, V = np.polyfit(c[:, 0], c[:, j], 1, w=1 / c[:, j + 2], cov="unscaled"); r = (np.polyval(p, c[:, 0]) - c[:, j]) / c[:, j + 2]
        o += [np.degrees(np.arctan(p[0])), np.degrees(V[0, 0] ** .5) * max(1, (r @ r / max(len(c) - 2, 1)) ** .5)]
    print("TILT from layers above %.1f ly: %.1f+-%.1f degrees west, %.1f+-%.1f degrees away from us (study: 5+-2, 8+-2)" % (lo, o[0], o[1], -o[2], o[3]))
print("CHIM5 DONE")
