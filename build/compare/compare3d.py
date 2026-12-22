"""Our 3D gas against the astronomers' 3D map: line by line in depth, as volumes, and as an outline.  Always next to a control that should fail."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd
B = np.load("both.npz"); T, U = B["T"].astype("f8"), B["U"].astype("f8"); TV = 908.4 / 299792.458; G = nd.gaussian_filter; L = 6.6
# finer fit on the sky, patch by patch
def pic(x, y, w, n=660): return G(np.histogram2d(y, x, n, [[-L, L]] * 2, weights=w)[0], 2.)
for it in range(3):
    a, b = np.arcsinh(pic(T[:, 0], T[:, 1], T[:, 3])), pic(U[:, 0], U[:, 1], U[:, 3]); b = np.arcsinh(b / np.median(b[b > 0])); hp = lambda q: q - G(q, 10); a, b = hp(a), hp(b); n = 60; wn = np.outer(np.hanning(n), np.hanning(n)); R = []
    for y in range(60, 540, 30):
        for x in range(60, 540, 30):
            p, q = a[y:y + n, x:x + n] * wn, b[y:y + n, x:x + n] * wn
            if p.std() < .3 * a.std() or q.std() < .3 * b.std(): continue
            C = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(p)) * np.fft.rfft2(q))) / np.sqrt((p * p).sum() * (q * q).sum()); C = C[15:46, 15:46]; j, i = np.unravel_index(np.argmax(C), C.shape); R.append(((x + 30) * .02 - L, (y + 30) * .02 - L, (i - 15) * .02, (j - 15) * .02, C[j, i]))
    R = np.array(R); g = R[:, 4] > .5; A = np.c_[np.ones(g.sum()), R[g, 0], R[g, 1]]; cx, cy = np.linalg.lstsq(A, R[g, 2], rcond=None)[0], np.linalg.lstsq(A, R[g, 3], rcond=None)[0]; X = np.c_[np.ones(len(T)), T[:, 0], T[:, 1]]; T[:, 0], T[:, 1] = T[:, 0] + X @ cx, T[:, 1] + X @ cy; tot = (1.2361 if it == 0 else tot) * (1 + (cx[1] + cy[2]) / 2)
print("SKY %d patches, match %.2f; size factor in all x%.4f, of which pixel size x1.2042, growth since 2016 x1.0083, rest x%.4f" % (g.sum(), np.median(R[:, 4]), tot, tot / 1.2042 / 1.0083))
zt = -T[:, 4] * TV; zt_pub = T[:, 2]; w = T[:, 3]
# 1. along each line of sight: how far is their gas from the nearest gas of ours?
c = .1; N = int(2 * L / c); cell = lambda x, y: np.clip(((y + L) / c).astype(int), 0, N - 1) * N + np.clip(((x + L) / c).astype(int), 0, N - 1); nz = 264; dz = 2 * L / nz
def vol(x, y, z, f): i = cell(x, y); k = ((z + L) / dz).astype(int); ok = (k >= 0) & (k < nz); return np.bincount(i[ok] * nz + k[ok], f[ok], N * N * nz).reshape(N * N, nz)
VU, VT = vol(U[:, 0], U[:, 1], U[:, 2], U[:, 3]), vol(T[:, 0], T[:, 1], zt, w)
def near(src, dst, thr=.05):      # for each cell of light in src: distance in depth to the nearest place where dst has a real share of its light on that line
    d3 = G(dst.reshape(N, N, nz), (.5, .5, 0)).reshape(N * N, nz); s = d3 / np.maximum(d3.max(1, keepdims=True), 1e-30) > thr; has = s.any(1); D = np.full(src.shape, np.nan); D[has] = nd.distance_transform_edt(~s[has], sampling=(1e6, dz)); k = has & (src.sum(1) > np.percentile(src.sum(1)[src.sum(1) > 0], 30)); d, f = D[k].ravel(), src[k].ravel(); return d, f, s[has].mean()
def tell(nm, d, f): o = np.argsort(d); cu = np.cumsum(f[o]) / f.sum(); print("LINE %-46s within 0.1 ly %.2f, 0.2 ly %.2f, 0.4 ly %.2f | middle distance %.2f ly" % (nm, *(f[d <= t].sum() / f.sum() for t in (.1, .2, .4)), d[o][np.searchsorted(cu, .5)]))
S20 = np.roll(VU.reshape(N, N, nz), (17, -14), (0, 1)).reshape(N * N, nz)
for nm, a, b in (("their gas -> our gas", VT, VU), ("  control: our depth turned back to front", VT, VU[:, ::-1]), ("  control: our gas from another spot on the sky", VT, S20), ("our gas -> their gas", VU, VT), ("  control: their depth back to front", VU, VT[:, ::-1])): d, f, fill = near(a, b); tell(nm, d, f)
# mean depth where both have one thin sheet
def one(V): s = V.sum(1); z = (np.arange(nz) + .5) * dz - L; m = V @ z / np.maximum(s, 1e-30); return s, m, np.sqrt(np.maximum(V @ z ** 2 / np.maximum(s, 1e-30) - m ** 2, 0))
(su, mu, du), (st, mt, dt) = one(VU), one(VT); k = (su > np.percentile(su[su > 0], 50)) & (st > np.percentile(st[st > 0], 50)) & (du < .35) & (dt < .35); d = mt - mu; kk = k & (abs(d) < 1); q = np.polyfit(mt[kk], mu[kk], 1); r = mu - np.polyval(q, mt); print("SHEET %d lines with one clear sheet in both, same sheet in %.0f%% | ours = %.3f x theirs %+.3f ly, spread around it %.3f ly (half of all within %.3f)" % (k.sum(), 100 * kk.sum() / k.sum(), *q, 1.4826 * np.median(abs(r[kk])), np.median(abs(r[kk]))))
print("SHEET with their own published depth scale: ours / theirs = %.3f" % (np.polyfit(mt[kk], mu[kk], 1)[0] * TV / 2.923e-3))
# 2. as volumes
def grid(x, y, z, f, n=132): H = np.histogramdd(np.c_[z, y, x], n, [[-L, L]] * 3, weights=f)[0]; return H
HU, HT = grid(U[:, 0], U[:, 1], U[:, 2], U[:, 3]), grid(T[:, 0], T[:, 1], zt, w); R3 = np.random.default_rng(0); ra = np.hypot(U[:, 0] / 5.2, U[:, 1] / 4.6); ze = np.sqrt(np.maximum(1 - ra ** 2, 0)) * 4.4 * R3.choice([-1, 1], len(U)) * R3.uniform(.7, 1., len(U)); HE = grid(U[:, 0], U[:, 1], ze, U[:, 3])
for s in (.15, .3, .6):
    f = lambda H: np.sqrt(G(H, s / .1)); t = f(HT); m = (t > np.percentile(t, 70)) | (f(HU) > np.percentile(f(HU), 70)); cc = lambda a: np.corrcoef(a[m], t[m])[0, 1]; print("VOLUME detail %.2f ly: match ours %.3f | controls: ours back to front %.3f, plain hollow egg with our picture on it %.3f" % (s, cc(f(HU)), cc(f(HU[::-1])), cc(f(HE))))
# 3. the outline: how far the gas reaches in every direction from the centre
ph = (1 + 5 ** .5) / 2; i = np.arange(240) + .5; th = np.arccos(1 - 2 * i / 240); az = 2 * np.pi * i / ph; Dn = np.c_[np.sin(th) * np.cos(az), np.cos(th), np.sin(th) * np.sin(az)]
def reach(P, f, p=.97):
    r = np.linalg.norm(P, axis=1); u = P / np.maximum(r, 1e-9)[:, None]; out = []
    for d in Dn: k = u @ d > np.cos(np.radians(13)); o = np.argsort(r[k]); cu = np.cumsum(f[k][o]); out.append(np.interp(p, cu / cu[-1], r[k][o]) if k.sum() > 40 else np.nan)
    return np.array(out)
sub = R3.random(len(U)) < .35; ru, rt = reach(U[sub][:, :3], U[sub][:, 3]), reach(np.c_[T[:, :2], zt], w); re_ = reach(np.c_[U[sub][:, :2], ze[sub]], U[sub][:, 3]); g = np.isfinite(ru + rt); cr = lambda a, b: np.corrcoef(a[g], b[g])[0, 1]; back = np.array([np.argmin(((Dn - d * [1, 1, -1]) ** 2).sum(1)) for d in Dn])
print("OUTLINE %d directions: match %.3f (control back to front %.3f, egg %.3f) | ours / theirs middle %.3f, typical miss %.0f%%, worst tenth %.0f%%" % (g.sum(), cr(ru, rt), cr(ru[back], rt), cr(re_, rt), np.median((ru / rt)[g]), 100 * np.median(abs(ru / rt / np.median((ru / rt)[g]) - 1)[g]), 100 * np.percentile(abs(ru / rt / np.median((ru / rt)[g]) - 1)[g], 90)))
for nm, r in (("theirs", rt), ("ours", ru)):
    top = [np.nanmedian(r[(Dn @ [np.cos(a), 0, np.sin(a)] > .9)]) for a in np.radians(np.arange(0, 360, 20))]; print("TOP %-6s reach seen from above, every 20 degrees from west towards Earth:" % nm, np.round(top, 1).tolist())
W = (r_ := np.linalg.norm(np.c_[T[:, :2], zt], axis=1)); print("HOLLOW light inside 1.5 ly of the centre: ours %.1f%%, theirs %.1f%%" % (100 * U[np.linalg.norm(U[:, :3], axis=1) < 1.5, 3].sum() / U[:, 3].sum(), 100 * w[W < 1.5].sum() / w.sum()))
# pictures: Earth, side, above; theirs over ours
def im(a, b, f): h = G(np.histogram2d(b, a, 440, [[-L, L]] * 2, weights=f)[0], .8); h = np.arcsinh(6 * h / np.percentile(h, 99.6)) / np.arcsinh(6); return np.clip(h, 0, 1)[::-1]
row = lambda x, y, z, f: np.hstack([im(x, y, f), im(-z, y, f), im(x, z, f)])
a, b = row(T[:, 0], T[:, 1], zt, w), row(U[:, 0], U[:, 1], U[:, 2], U[:, 3]); Image.fromarray((np.vstack([a, b]) * 255).astype("u1")).resize((1980, 1320)).save("cmp.png"); Image.fromarray((np.stack([a, b * .9, b * .9], -1) * 255).astype("u1")).resize((1980, 660)).save("over.png"); np.savez("fit.npz", T=np.c_[T[:, :2], zt, w])
from PIL import ImageDraw
