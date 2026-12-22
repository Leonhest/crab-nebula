"""Lay the published photo over our Earth view more exactly, and find out where fine detail is lost:
the photo, Hubble's own data put through the same film, and our model, all at the same size."""
from clean import *
WI, HE = 1200, 770; LYP = .04 / 206264.806 * 6523.; c0 = EC - [CX, CY]; G = nd.gaussian_filter; fp = HE / 2 / (16.5 * np.tan(np.radians(21))); t = time.time()
A = np.load(W + "look/h_parts.npy")[::-1].astype("f4"); ink = json.load(open(W + "hubink.json")); FI = json.load(open(W + "hubfilm.json"))
# Hubble's own pictures, averaged onto the screen's pixels
px = np.floor((np.arange(NX) - c0[0]) * LYP * fp + WI / 2).astype(int); py = np.floor(HE / 2 - ((np.arange(NY) - c0[1]) * LYP + .3) * fp).astype(int); ox, oy = (px >= 0) & (px < WI), (py >= 0) & (py < HE); T = np.zeros_like(A)
for c, f in enumerate(("o", "s", "glow2")):
    a = np.maximum(np.load(OUT + f + ".npy", mmap_mode="r"), 0); rows = np.stack([np.bincount(px[ox], a[y][ox], WI) for y in np.nonzero(oy)[0]]); np.add.at(T[..., c], py[oy], rows); T[..., c] *= A[..., c].sum() / T[..., c].sum()
print("Hubble's own data on the screen grid %.0fs" % (time.time() - t), flush=True)
# photo: first the fit from compare.py, then small local corrections
raw = np.asarray(Image.open(W + "hst.jpg").convert("RGB")).astype("f4"); sc = 2 * 16.5 * np.tan(np.radians(21)) / HE / 6523 * 206264.806; k = sc / (6.0 * 60 / 1280 * 1.129); cs, sn = np.cos(np.radians(.8)), np.sin(np.radians(.8)); ys, xs = np.mgrid[0:HE, 0:WI].astype("f8"); U = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
cx, cy = np.zeros(6), np.zeros(6)
def warp(n=3):
    o = 0; q = U((xs - WI / 2) / 400, (ys - HE / 2) / 400); dx, dy = q @ cx, q @ cy
    for a in range(n):
        for b in range(n): X, Y = xs + dx + (a + .5) / n - .5 - WI / 2, ys + dy + (b + .5) / n - .5 - HE / 2; yy, xx = (sn * X + cs * Y) * k + raw.shape[0] / 2 + 53, (cs * X - sn * Y) * k + raw.shape[1] / 2 - 14; o = o + np.stack([nd.map_coordinates(raw[..., c], [yy, xx], order=1, cval=0) for c in range(3)], -1)
    return o / n / n / 255
hp = lambda a: G(a, 1.) - G(a, 7); neb = G(T[..., 0], 5) > np.percentile(T[..., 0], 72); st = lambda a: np.arcsinh(a / np.percentile(a[neb], 85))
for it in range(4):
    P = warp(1 if it < 3 else 3); u = [(hp(st(T[..., 0])), hp(nd.median_filter(P[..., 0], 5))), (hp(st(T[..., 1])), hp(nd.median_filter(P[..., 1], 5)))]; R = []; n = 80; wn = np.outer(np.hanning(n), np.hanning(n))
    for y in range(0, HE - n, 40):
        for x in range(0, WI - n, 40):
            s = np.s_[y:y + n, x:x + n]
            if neb[s].mean() < .6 or (P[s].sum(-1) <= 0).mean() > .02: continue
            C = 0
            for a, b in u: a, b = (a[s] - a[s].mean()) * wn, (b[s] - b[s].mean()) * wn; C = C + np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b))) / np.sqrt((a * a).sum() * (b * b).sum()) / 2
            m = 14 >> min(it, 1); Q = C[n // 2 - m:n // 2 + m + 1, n // 2 - m:n // 2 + m + 1]; j, i = np.unravel_index(np.argmax(Q), Q.shape); R.append((x + n / 2, y + n / 2, i - m, j - m, Q[j, i], C[n // 2, n // 2]))
    R = np.array(R); g = R[:, 4] > .45; print("ALIGN round %d: %d patches, shift left %.2f px, match %.2f" % (it, g.sum(), np.hypot(R[g, 2], R[g, 3]).mean(), np.median(R[:, 5])), flush=True)
    if it == 3: break
    M = U((R[g, 0] - WI / 2) / 400, (R[g, 1] - HE / 2) / 400); cx += np.linalg.lstsq(M, R[g, 2], rcond=None)[0]; cy += np.linalg.lstsq(M, R[g, 3], rcond=None)[0]
Image.fromarray((P * 255).round().clip(0, 255).astype("u1")).save(W + "look/ref_hst.png"); np.save(W + "look/t_parts.npy", T[::-1].astype("f4"))
# how much fine detail is left
I = np.stack([np.array(ink[k_]) for k_ in ("O", "S", "G")]); sf, bk = np.array(FI["soft"]), np.array(FI["black"])
def film(a): x = a @ I; x = .95 * x + .05 * sum(G(x, (s, s, 0)) for s in (4, 16, 60)) / 3; q = np.arcsinh(np.maximum(x - bk, 0) * sf) / np.arcsinh(4 * sf); v = q / (1 + q ** 6) ** (1 / 6); return np.where(v < .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-6) ** (1 / 2.4) - .055)
star = nd.maximum_filter(P.min(-1) - nd.median_filter(P.min(-1), 9), 7) > .16; kk = neb & ~star & (P.sum(-1) > 0)
def tell(nm, im):
    m = im.max(-1); b = G(m, 10); r = [np.median((np.sqrt(G((G(m, a) if a else m) - G(m, z), 0) ** 2) if 0 else np.sqrt(G(((G(m, a) if a else m) - G(m, z)) ** 2, 10)) / b)[kk]) for a, z in ((0, .8), (.8, 1.6), (1.6, 3.2), (3.2, 6.4))]; print("DETAIL %-34s finest %.3f  fine %.3f  medium %.3f  coarse %.3f" % (nm, *r), flush=True)
tell("published photo", P); tell("Hubble's own data, our film", film(T)); tell("our model, test renderer", film(A))
for a in (.5, 1., 1.5):
    v = film(T); tell("Hubble's own data + sharpening %.1f" % a, np.clip(v + a * (v - G(v, (1., 1., 0))), 0, 1))
print("DETAILDONE %.0fs" % (time.time() - t))
