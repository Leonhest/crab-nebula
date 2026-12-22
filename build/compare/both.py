"""Put the astronomers' 3D map (Martin, Milisavljevic, Drissen 2021) and our model on the same axes: x west, y north, z towards Earth, light years.
-> both.npz : T (theirs) x,y,z,flux ; U (ours) x,y,z,flux in the same gases (hydrogen, nitrogen, sulphur), oxygen"""
import os, json, re, base64, itertools, numpy as np
from astropy.io import fits
from scipy import ndimage as nd
LYPC = 3.26156; D = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/site/data/"
M = json.loads(open(D + "meta.js").read().split("=", 1)[1].rstrip(";\n")); HB, BL, NB = M["HB"], M["BL"], M["NB"]; P, F = [], []
for s in M["sets"]:
    if s["kind"] != "gas" or s["level"] != 3: continue
    for f in s["files"]:
        r = np.frombuffer(base64.b64decode(open(D + f["name"] + ".js").read().split("'")[3]), np.dtype([("p", "<u2", 3), ("s", "u1"), ("f", "u1", 3)]))
        for k, o, n in f["blocks"]: q = r[o:o + n]; P.append(np.array([k % NB, k // NB % NB, k // NB // NB]) * BL - HB + q["p"] * (BL / 65535)); F.append(np.where(q["f"] == 0, 0, M["F0"] * 1e20 * 10 ** ((q["f"].astype("f8") - 1) / 254 * M["FR"])))
P, F = np.concatenate(P), np.concatenate(F); print("ours: %d merged clouds, light O %.3g, H+N %.3g, S %.3g" % (len(P), *F.sum(0)))
v = np.array(fits.getdata("m1/3dmap_XYZvel.fits"), "f8"); f = np.array(fits.getdata("m1/3dmap_XYZflux.fits"), "f8"); assert np.allclose(v[:, :3], f[:, :3], equal_nan=True); ok = np.isfinite(v).all(1) & np.isfinite(f).all(1); v, f = v[ok], f[ok]; print("theirs: %d points" % len(v))
c = [np.corrcoef(v[:, i], v[:, 3])[0, 1] for i in range(3)]; a = int(np.argmax(np.abs(c))); k = np.polyfit(v[:, 3], v[:, a], 1); print("their line of sight is column %d (match with speed %s); depth per speed %.3e light years per km/s (ours 3.03e-3), so they use %.0f years" % (a, np.round(c, 4), abs(k[0]) * LYPC, abs(k[0]) * LYPC * 299792.458))
z = -np.sign(k[0]) * v[:, a] * LYPC * 1.0; z = -v[:, 3] * abs(k[0]) * LYPC; sky = [i for i in range(3) if i != a]; w = np.minimum(f[:, 3], np.percentile(f[:, 3], 99.9))
# which way is west and north: the picture on the sky decides
N = 220; pic = lambda x, y, w: nd.gaussian_filter(np.sqrt(np.histogram2d(y, x, N, [[-6.6, 6.6]] * 2, weights=w)[0]), 1.2); U = pic(P[:, 0], P[:, 1], F[:, 1] + F[:, 2]); best = []
for p in itertools.permutations(sky):
    for sx in (1, -1):
        for sy in (1, -1):
            T = pic(sx * v[:, p[0]] * LYPC, sy * v[:, p[1]] * LYPC, w); C = np.fft.irfft2(np.conj(np.fft.rfft2(T - T.mean())) * np.fft.rfft2(U - U.mean()), (N, N)) / N / N / T.std() / U.std(); j, i = np.unravel_index(np.argmax(C), C.shape); best.append((C[j, i], p, sx, sy, ((i + N // 2) % N - N // 2) * 13.2 / N, ((j + N // 2) % N - N // 2) * 13.2 / N))
best.sort(key=lambda t: -t[0]); print("sky orientation, best first:", [(round(float(b[0]), 3), b[1:4]) for b in best[:4]]); _, p, sx, sy, dx, dy = best[0]; x, y = sx * v[:, p[0]] * LYPC, sy * v[:, p[1]] * LYPC
from scipy.optimize import minimize
def miss(q): c_, s_ = np.cos(q[3]), np.sin(q[3]); X, Y = q[2] * (c_ * x - s_ * y) + q[0], q[2] * (s_ * x + c_ * y) + q[1]; T = pic(X, Y, w); return -np.corrcoef(T.ravel(), U.ravel())[0, 1]
q = minimize(miss, [dx, dy, 1.0, 0.], method="Nelder-Mead", options=dict(initial_simplex=[[dx, dy, 1., 0], [dx + .08, dy, 1., 0], [dx, dy + .08, 1., 0], [dx, dy, 1.03, 0], [dx, dy, 1., .02]], maxiter=140)).x; c_, s_ = np.cos(q[3]), np.sin(q[3]); X, Y = q[2] * (c_ * x - s_ * y) + q[0], q[2] * (s_ * x + c_ * y) + q[1]
print("sky fit: shift %.3f, %.3f light years, size x%.4f (expected x%.4f from the growth 2016.9 to 2024.4), turn %.2f degrees, match %.4f" % (q[0], q[1], q[2], (2024.4 - 1116) / (2016.9 - 1116), np.degrees(q[3]), -miss(q)))
np.savez("both.npz", T=np.c_[X, Y, z, w, v[:, 3]].astype("f4"), U=np.c_[P, F[:, 1] + F[:, 2], F[:, 0]].astype("f4")); print("saved")
