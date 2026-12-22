"""1. Lay the published photo (sent.webp, right colours) over Hubble's 2024 pictures.   -> look/ref_sent.png, sent_map.json
2. Two spots are missing in the 2024 pictures and were filled from the blurry speed cube: take the fine detail there from the published photo (1999-2000),
   learned from the gas right around each spot; the amount of light stays the cube's.   -> hi/o.npy, hi/s.npy  (first versions kept as *_gap.npy)
3. Neutral oxygen (Hubble's 631 nm picture) per sulphur light, for every place on the sky.   -> oi.bin"""
from clean import *
from scipy.optimize import least_squares
import shutil
t = time.time(); GF = nd.gaussian_filter; WI, HE = 1200, 770; LYP = .04 / 206264.806 * 6523.; c0 = EC - [CX, CY]; fp = HE / 2 / (16.5 * np.tan(np.radians(21)))
B = np.asarray(Image.open(W + "sent.webp").convert("RGB")).astype("f8") / 255; R = np.asarray(Image.open(W + "look/ref_hst.png").convert("RGB")).astype("f8") / 255
sc = 2 * 16.5 * np.tan(np.radians(21)) / HE / 6523 * 206264.806; k = sc / (6.0 * 60 / 1280 * 1.129); cs, sn = np.cos(np.radians(.8)), np.sin(np.radians(.8)); U = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
def where(p, x, y):
    q = U((x - WI / 2) / 400, (y - HE / 2) / 400); X, Y = x - WI / 2 + q @ p[:6], y - HE / 2 + q @ p[6:]; hy, hx = (sn * X + cs * Y) * k + 53 + 13.73, (cs * X - sn * Y) * k - 14 + 11.01; return hy / .8789 + 689, hx / .8789 + 743
ys, xs = np.mgrid[4:HE - 4:3, 4:WI - 4:3].astype("f8"); g = lambda a: a[..., 1] + .5 * a[..., 2]; seen = nd.binary_erosion(R.sum(-1) > 0, iterations=6)[4:HE - 4:3, 4:WI - 4:3]; p = np.zeros(12)
for sm in (5, 2, .7):
    b, r = GF(g(B), sm * 1.86), GF(g(R), sm)[4:HE - 4:3, 4:WI - 4:3]; f = lambda p: (nd.map_coordinates(b, where(p, xs, ys), order=1, mode="nearest") - r)[seen]; q = least_squares(f, p, loss="soft_l1", f_scale=.05, max_nfev=30); p = q.x
print("LAY photo over photo: match %.4f, moved up to %.1f px" % (np.corrcoef((f(p) + r[seen]), r[seen])[0, 1], np.hypot(U((xs - 600) / 400, (ys - 385) / 400) @ p[:6], U((xs - 600) / 400, (ys - 385) / 400) @ p[6:]).max()), flush=True); json.dump(p.tolist(), open(W + "sent_map.json", "w"))
yy, xx = np.mgrid[0:HE, 0:WI].astype("f8"); o = 0
for a in range(3):
    for c in range(3): w_ = where(p, xx + (a + .5) / 3 - .5, yy + (c + .5) / 3 - .5); o = o + np.stack([nd.map_coordinates(B[..., i], w_, order=1, cval=0) for i in range(3)], -1)
Image.fromarray((o / 9 * 255).round().clip(0, 255).astype("u1")).save(W + "look/ref_sent.png")
# the photo on Hubble's 2024 grid, 0.16 arcsec
b = 4; ny, nx = NY // b, NX // b; jj, ii = np.mgrid[0:ny, 0:nx].astype("f8"); X, Y = ((ii + .5) * b - .5 - c0[0]) * LYP * fp + WI / 2 - .5, HE / 2 - .5 - (((jj + .5) * b - .5 - c0[1]) * LYP + .3) * fp; w_ = where(p, X, Y); C4 = np.stack([nd.map_coordinates(B[..., i], w_, order=1, cval=0) for i in range(3)], -1).astype("f4"); m4 = lambda a: np.array(a).reshape(ny, b, nx, b).mean((1, 3))
F2 = lambda c: np.stack([np.ones(c.shape[:-1]), *np.moveaxis(c, -1, 0), *(c[..., i] * c[..., j] for i in range(3) for j in range(i, 3))], -1)
for key, fn in (("o", "hst_f502n"), ("s", "hst_f673n")):
    P0 = OUT + key + "_gap.npy"
    if not os.path.exists(P0): shutil.copy(OUT + key + ".npy", P0)
    H = np.load(P0); bad = crop(fn)[2]; e = np.clip(2 * G(bad.astype("f4"), 25), 0, 1); L = np.load(OUT + key + "_low.npy", mmap_mode="r"); e4, h4, l4 = m4(e), m4(H), m4(L); neb = GF(l4, 6) > np.percentile(l4, 60); lab_, n = nd.label((e4 > .5) & neb); est = l4.copy(); done = np.zeros((ny, nx), bool)
    for i in range(1, n + 1):
        z = lab_ == i
        if z.sum() < 400: continue
        ring = nd.binary_dilation(z, iterations=170) & (e4 == 0) & neb & (C4.sum(-1) > .1) & (C4.min(-1) < .8); y = np.sqrt(np.maximum(GF(h4, .8), 0)); A = F2(np.stack([GF(C4[..., c], .5) for c in range(3)], -1)); half = ((jj // 40 + ii // 40) % 2 == 0); fit = lambda q: np.linalg.lstsq(np.r_[A[q], 1e-2 * np.eye(10)], np.r_[y[q], np.zeros(10)], rcond=None)[0]; s_ = float(np.std(y[ring])); chk = np.corrcoef(A[ring & ~half] @ fit(ring & half), y[ring & ~half])[0, 1]
        big = nd.binary_dilation(z, iterations=30); E = np.maximum(A @ fit(ring), 0) ** 2; est[big] = (E * np.minimum(GF(l4, 9) / np.maximum(GF(E, 9), 1e-30), 5))[big]; done |= big; print("MEND %s spot %d: %d squares, detail learned from %d around it, held-out match %.3f" % (key, i, z.sum(), ring.sum(), chk), flush=True)
    d = up(np.where(done, est - l4, 0).astype("f4"), b) * e; new = np.maximum(H + d, 0); print("MEND %s light in the spots before %.4g after %.4g" % (key, float(h4[done].sum()), float(m4(new)[done].sum()))); np.save(OUT + key + ".npy", new.astype("f4")); print("%.0fs" % (time.time() - t), flush=True)
    if key == "s": S4 = m4(new)
# neutral oxygen
N4 = m4(np.load(OUT + "oi.npy", mmap_mode="r")); bad = nd.binary_dilation(m4(crop("hst_f631n")[2]) > 0, iterations=12); ns = json.load(open(OUT + "s.json"))["noise"] / b; no = 1.4826 * np.median(abs(N4 - np.median(N4[~bad]))[~bad]); neb = GF(S4, 8) > np.percentile(S4, 65); hi = S4 > np.percentile(S4[neb], 80); r0 = float(np.median((N4 / np.maximum(S4, 1e-30))[hi & ~bad])); ring = nd.binary_dilation((GF(N4, 1.5) > 7 * r0 * GF(S4, 1.5) + 12 * no) & ~bad, iterations=5); M_ = (~bad & ~ring).astype("f4")
low = M_ * (S4 < np.percentile(S4[neb], 30)); bg = GF(N4 * low, 45) / np.maximum(GF(low, 45), 1e-4); N = (N4 - bg) * M_; S_ = S4 * M_; lw = (3 * ns) ** 2; wide = (GF(N * S_, 40) + lw * r0) / (GF(S_ * S_, 40) + lw); lam = max((4 * ns) ** 2, no ** 2 / 50 / (.4 * r0) ** 2); r = (GF(N * S_, 2.) + lam * wide) / (GF(S_ * S_, 2.) + lam); med = float(np.average(r[neb], weights=S4[neb])); r = np.clip(r / med, 0, 8); kk = neb & (M_ > 0)
print("OI masked %.2f%% of the nebula, ratio 5/25/50/75/95%% on bright sulphur %s | neutral oxygen explained: by sulphur alone %.3f, with the map %.3f" % (100 * (M_[neb] == 0).mean(), np.percentile(r[hi & kk], (5, 25, 50, 75, 95)).round(2).tolist(), np.corrcoef(GF(N, 1)[kk], GF(S_, 1)[kk])[0, 1], np.corrcoef(GF(N, 1)[kk], GF(S_ * r, 1)[kk])[0, 1]))
HB = json.load(open(W + "out/meta.json"))["HB"]; n = 1024; q = ((np.arange(n) + .5) / n * 2 - 1) * HB / LYP; v = nd.map_coordinates(r, np.meshgrid((q + c0[1] + .5) / b - .5, (q + c0[0] + .5) / b - .5, indexing="ij"), order=1, mode="nearest"); (255 * np.sqrt(v / 8)).round().astype("u1").tofile(W + "oi.bin")
im = np.concatenate([np.concatenate([np.arcsinh(6 * a[600:1000, 100:500] / np.percentile(a[600:1000, 100:500], 99)) for a in (m4(np.load(OUT + f + "_gap.npy", mmap_mode="r")), m4(np.load(OUT + f + ".npy", mmap_mode="r")))], 1) for f in "os"], 0) / np.arcsinh(6); Image.fromarray((np.clip(im, 0, 1) * 255).astype("u1")[::-1]).save(W + "look/mend.png"); Image.fromarray((np.clip(r / 4, 0, 1) * 255).astype("u1")[::-2, ::2]).save(W + "look/oi_ratio.png"); print("MENDDONE %.0fs" % (time.time() - t))
