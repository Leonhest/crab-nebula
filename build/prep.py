"""Turn fitted speeds into positions in light years, remove stars and stray points, pack for the viewer."""
import json
import sys
import numpy as np
from scipy import ndimage as nd
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
Z = np.load(src)
P, cont, noise = Z["pts"], Z["cont"], Z["noise"]
NY, NX = cont.shape
iy, ix, v, fo, fh, snr = P[:, 0].astype(int), P[:, 1].astype(int), P[:, 2], P[:, 3], P[:, 4], P[:, 5]
print("points in", len(P))

# sky -> pixel for the explosion centre and the pulsar (header coordinates)
CD = np.array([[-8.78592661431E-05, -8.71412968527E-07], [-8.71412968527E-07, 8.78592661431E-05]])
def pix(ra, dec):
    d = np.array([(ra - 83.6330833333) * np.cos(np.radians(dec)), dec - 22.0117222222])
    return np.linalg.solve(CD, d) + [917.16389844 - 1, 999.939545094 - 1]
cx, cy = pix((5 + 34 / 60 + 32.84 / 3600) * 15, 22 + 48.0 / 3600)       # Nugent 1998 expansion centre
px, py = pix((5 + 34 / 60 + 31.95 / 3600) * 15, 22 + 52.2 / 3600)       # pulsar
AS = np.sqrt(abs(np.linalg.det(CD))) * 3600
DIST = 6523.0                          # light years (2 kpc)
AGE = 2020.87 - 1130                   # years, from the date the filaments trace back to
LYPX = DIST * AS / 206264.8
LYKMS = AGE / 299792.458
print("pixel %.4f arcsec = %.5f ly; 100 km/s = %.3f ly; centre %.1f %.1f pulsar %.1f %.1f" % (AS, LYPX, 100 * LYKMS, cx, cy, px, py))

# stars: sharp bright spots in the smooth light
med = nd.median_filter(cont, 15)
hi = cont - med
s = 1.4826 * np.median(np.abs(hi[200:1900, 200:1800]))
star = nd.binary_dilation(hi > 12 * s, iterations=2)
near = np.hypot(np.arange(NX)[None] - px, np.arange(NY)[:, None] - py)
print("star pixels %.2f%%" % (100 * star.mean()))
ok = ~star[iy, ix]
print("removed on stars", (~ok).sum())
r = np.sqrt(((ix - cx) * LYPX) ** 2 + ((iy - cy) * LYPX) ** 2 + (v * LYKMS) ** 2)
far = r > 8.5
print("removed far outside", (far & ok).sum())
ok &= ~far
P2 = [a[ok] for a in (iy, ix, v, fo, fh, snr)]
iy, ix, v, fo, fh, snr = P2

# stray points: need company within 2 pixels and 60 km/s
cube = np.zeros((NY, NX, 74), "u1")
b = np.clip(((v + 2200) / 60).astype(int), 0, 73)
np.add.at(cube, (iy, ix, b), 1)
n = nd.uniform_filter(cube.astype("f4"), (5, 5, 3), mode="constant") * 75
cnt = n[iy, ix, b]
ok = cnt >= 6
print("removed as stray", (~ok).sum(), "%.1f%%" % (100 * (~ok).mean()))
iy, ix, v, fo, fh, snr = [a[ok] for a in (iy, ix, v, fo, fh, snr)]
del cube, n
print("points out", len(v), "| pixels with gas", len(np.unique(iy * NX + ix)))

X, Y, Zz = (ix - cx) * LYPX, (iy - cy) * LYPX, -v * LYKMS               # right=west, up=north, towards Earth
W = fo + fh
def pct(a, w, q):
    o = np.argsort(a); c = np.cumsum(w[o]); return [round(float(a[o][np.searchsorted(c, z * c[-1])]), 2) for z in q]
for nme, a in (("left-right", X), ("up-down", Y), ("depth", Zz)):
    print("%-10s ly: 1%%..99%% of points %s | of light %s" % (nme, pct(a, np.ones_like(a), [.01, .5, .99]), pct(a, W, [.01, .5, .99])))
R3 = np.sqrt(X ** 2 + Y ** 2 + Zz ** 2)
print("distance from centre: percentiles 1,5,25,50,75,95", np.percentile(R3, [1, 5, 25, 50, 75, 95]).round(2).tolist())
mid = (np.hypot(X, Y) < 1.0)
h, e = np.histogram(v[mid], bins=np.arange(-1800, 1801, 200))
print("near the middle, points per 200 km/s from -1800:", h.tolist())
np.savez(out + "_xyz.npz", X=X.astype("f4"), Y=Y.astype("f4"), Z=Zz.astype("f4"), fo=fo, fh=fh)

# pack: x, y as pixel*8, v*8, log brightness; order shuffled so a partial draw is still even
rng = np.random.default_rng(0); o = rng.permutation(len(v))
ref = np.percentile(W, 99.5)
def lg(a): return np.clip(np.round(255 * (np.log10(np.maximum(a / ref, 1e-4)) + 4) / 5), 0, 255).astype("u1")
rec = np.zeros(len(v), dtype=[("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("o", "u1"), ("h", "u1")])
jx, jy = rng.uniform(-0.5, 0.5, (2, len(v))) * LYPX      # spread points inside their own pixel, hides the pixel grid
rec["x"], rec["y"], rec["z"] = np.round((X + jx) * 3000), np.round((Y + jy) * 3000), np.round(Zz * 3000)
rec["o"], rec["h"] = lg(fo), lg(fh)
rec[o].tofile(out + ".bin")
json.dump({"n": int(len(v)), "scale": 3000, "pixel_ly": LYPX, "pulsar": [float((px - cx) * LYPX), float((py - cy) * LYPX), 0.0]}, open(out + ".json", "w"))

# check pictures: front, side, top
def pic(a, b, name, half=7.0, n=900):
    im = np.zeros((n, n, 3))
    q = [((a + half) / (2 * half) * n).astype(int), ((half - b) / (2 * half) * n).astype(int)]
    m = (q[0] >= 0) & (q[0] < n) & (q[1] >= 0) & (q[1] < n)
    for f, col in ((fo, (0.15, 0.75, 0.8)), (fh * 3, (1.0, 0.32, 0.18))):
        g = np.zeros((n, n)); np.add.at(g, (q[1][m], q[0][m]), f[m]); im += nd.gaussian_filter(g, 0.6)[..., None] * col
    L = im / np.percentile(im.sum(2)[im.sum(2) > 0], 97)
    Image.fromarray((255 * np.clip(np.arcsinh(6 * L) / np.arcsinh(12), 0, 1)).astype("u1")).save(name)
pic(X, Y, out + "_front.png"); pic(-Zz, Y, out + "_side.png"); pic(X, -Zz, out + "_top.png")
c = np.clip((cont - np.percentile(cont, 5)) / (np.percentile(cont, 99.7) - np.percentile(cont, 5)), 0, 1)
Image.fromarray((255 * np.sqrt(c[::-1][::2, ::2])).astype("u1")).save(out + "_glow.png")
print("DONE")
