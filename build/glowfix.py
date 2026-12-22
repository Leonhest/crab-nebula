"""Last cleaning of the glow picture: straight camera streaks and seams, optical ghosts, sky light, and nothing outside the nebula."""
from clean2 import *
LY = .04 / 206264.806 * 6523.; c0 = EC - [CX, CY]; t = time.time(); G_ = np.load(OUT + "glow.npy"); ng = json.load(open(OUT + "glow.json"))["noise"]
sup = np.load(OUT + "support.npy"); n = sup.shape[0]; pj = nd.gaussian_filter(sup.sum(0).astype("f4"), .7) > 3; lb, k = nd.label(pj); pj = lb == (np.argmax(nd.sum(pj, lb, range(1, k + 1))) + 1); hull = nd.binary_fill_holes(nd.binary_closing(np.pad(pj, 12), iterations=6))[12:-12, 12:-12]
q = 4; ys, xs = (np.arange(NY // q) + .5) * q, (np.arange(NX // q) + .5) * q; gy, gx = np.meshgrid(((ys - c0[1]) * LY + 6.6) / (13.2 / n) - .5, ((xs - c0[0]) * LY + 6.6) / (13.2 / n) - .5, indexing="ij"); d_in = nd.map_coordinates(nd.distance_transform_edt(hull) - nd.distance_transform_edt(~hull), [gy, gx], order=1, mode="nearest") * 13.2 / n      # light years inside (+) or outside (-) the gas outline
c = G_.reshape(NY // q, q, NX // q, q).mean((1, 3)); L = np.load(OUT + "glow_low.npy")[::q, ::q]; o = (d_in < -.35) & (ys[:, None] > 500) & (ys[:, None] < NY - 500) & (xs[None] > 500) & (xs[None] < NX - 500); A = lambda m: np.c_[np.ones(m.sum()), (gx[m] - n / 2) / n, (gy[m] - n / 2) / n]; v = c[o]; ok = v < np.percentile(v, 80); p = np.linalg.lstsq(A(o)[ok], v[ok], rcond=None)[0]; print("sky left in the glow: %.3g (centre of nebula %.3g), outside area %.1f%%" % (p[0], np.percentile(c, 99.5), 100 * o.mean()), flush=True)
sky = p[0] + p[1] * (gx - n / 2) / n + p[2] * (gy - n / 2) / n; sky = np.clip(sky, 0, None)
def streaks(im, ang, wid=21, ln=71):
    """Long straight features at one angle (degrees from vertical)."""
    r = nd.rotate(im, ang, order=1, reshape=True, mode="constant", cval=0); w = nd.rotate(np.ones_like(im), ang, order=1, reshape=True, mode="constant", cval=0) > .99; d = np.where(w, r - nd.median_filter(r, (1, wid)), 0); d = np.clip(d, -12 * ng, 12 * ng); b = 4; h = d.shape[0] // b * b; e = d[:h].reshape(h // b, b, -1).mean(1); m = nd.median_filter(e, (ln, 1)); return m, d.shape, b
def undo(m, sh, b, ang, shape):
    z = m.repeat(b, 0); z = np.pad(z, ((0, sh[0] - z.shape[0]), (0, 0))); z = nd.rotate(z, -ang, order=1, reshape=False, mode="constant", cval=0); a, e = (z.shape[0] - shape[0]) // 2, (z.shape[1] - shape[1]) // 2; return z[a:a + shape[0], e:e + shape[1]]
import multiprocessing as mp
def score(a): m, *_ = streaks(c, a); return a, float((m ** 2).sum())
if __name__ == "__main__":
    with mp.Pool(5) as P: r = P.map(score, [float(x) for x in list(np.arange(-6, 6.1, .75)) + list(np.arange(-50, -34, 1.)) + list(np.arange(34, 51, 1.))])
    pk = []; med = np.median([s for _, s in r])
    for a, s in sorted(r, key=lambda z: -z[1]):
        if s > 1.6 * med and all(abs(a - b) > 1.6 for b in pk) and len(pk) < 4: pk.append(a)
    print("straight camera marks at angles", pk, [round(s / med, 2) for a, s in sorted(r, key=lambda z: -z[1])[:8]], "%.0fs" % (time.time() - t), flush=True)
    fix = np.zeros_like(c)
    for a in pk: m, sh, b = streaks(c - fix, a); m = np.where(abs(m) > .25 * ng, m, 0); fix += undo(m, sh, b, a, c.shape)
    mask = np.clip((d_in + .42) / .5, 0, 1); mask = mask * mask * (3 - 2 * mask); eg = np.clip(np.minimum(np.minimum(ys, NY - ys)[:, None], np.minimum(xs, NX - xs)[None]) / 420, 0, 1); mask *= eg * eg * (3 - 2 * eg); g = (G_ - up((sky + fix).astype("f4"), q)); hole = np.zeros(G_.shape, bool); gh = []
    for X, Y in ((5.26, .017), (5.26, -.258)): gh.append((X / LY + c0[0], Y / LY + c0[1]))
    rad = [90, 90]
    for X, Y in ((-3.92, -4.66), (2.52, -4.36)):                                              # what is left of two bright stars near the lower edge
        X, Y = int((X / LY + c0[0]) / q), int((Y / LY + c0[1]) / q); w = 60; z = nd.gaussian_filter(c[Y - w:Y + w, X - w:X + w], 8); j, i = np.unravel_index(np.argmax(z), z.shape)
        gh.append(((X - w + i + .5) * q, (Y - w + j + .5) * q)); rad.append(230); print("smudge found at", round((gh[-1][0] - c0[0]) * LY, 2), round((gh[-1][1] - c0[1]) * LY, 2), "peak over edge %.2f" % (z.max() / np.median(z)))
    for (X, Y), r in zip(gh, rad):
        y0, x0 = int(Y) - r - 5, int(X) - r - 5; m = 2 * r + 10; yy, xx = np.mgrid[y0:y0 + m, x0:x0 + m]; hole[y0:y0 + m, x0:x0 + m] |= (yy - Y) ** 2 + (xx - X) ** 2 < r ** 2
    g, _ = patch(g, hole, gh, rad); g = np.maximum(g, 0) * up(mask.astype("f4"), q); np.save(OUT + "glow2.npy", g.astype("f4")); png(g, "c_glow2"); png(np.maximum(g, 0) ** .5, "c_glow2s"); print("light kept %.3f" % (g.sum() / G_.sum()), "GLOWFIX %.0fs" % (time.time() - t))
