"""Measure how far the gas moved between Hubble's 1999-2000 and 2024 oxygen images."""
from lib import *
import multiprocessing as mp
from scipy import ndimage as nd
from scipy.fft import rfft2, irfft2
al = json.load(open(W + "align.json")); A = Map(d=al["wcs2hst"]); C0 = np.array(al["center"])
hN, N = sci("hst_f502n"); wh = WCS(hN); sky = lambda s: A(wh.all_world2pix(s[:, :2], 0)); B = 2          # work at 0.08 arcsec
def hp(a): a = np.nan_to_num(a); return nd.gaussian_filter(a, 1.0) - nd.gaussian_filter(a, 14)
def one(i):
    h, O = sci("old_%02d" % i); w = WCS(h); ep = 2000 + (h.get("EXPSTART", 0) or fits.getheader(I + "old_%02d.fits" % i, 0)["EXPSTART"]) / 365.25 - 51544.5 / 365.25; ep = float(ep)
    s = stars(ep); s24 = stars(2024.4); p = w.all_world2pix(s[:, :2], 0); O = np.array(O, "f4"); O[~np.isfinite(O)] = 0
    m = [centroid(O, *q, 12) for q in p]; k = [j for j, z in enumerate(m) if z and s[j, 2] < 19.5]
    if len(k) < 4: return i, ep, len(k), None, None
    d = np.array([m[j][:2] for j in k]) - p[k]; med = np.median(d, 0); good = [k[j] for j in range(len(k)) if np.hypot(*(d[j] - med)) < 8]
    if len(good) < 4: return i, ep, len(good), None, None
    M = Map(sky(s24[good]), np.array([m[j][:2] for j in good]), 1)                      # new image pixel -> old image pixel
    # old image on the new grid, moved outward by the predicted expansion (explosion year 1130)
    ny, nx = O.shape; inv = Map(np.array([m[j][:2] for j in good]), sky(s24[good]), 1); cor = inv(np.array([[0, 0], [nx, 0], [0, ny], [nx, ny]], float))
    x0, y0 = np.maximum(cor.min(0), 0).astype(int); x1, y1 = np.minimum(cor.max(0) + 60, [N.shape[1], N.shape[0]]).astype(int)
    sc = (2024.4 - 1130) / (ep - 1130); gx, gy = np.meshgrid(np.arange(x0, x1, B) + .5, np.arange(y0, y1, B) + .5); g = np.stack([gx, gy], -1); g0 = C0 + (g - C0) / sc
    q = M(g0); o = nd.map_coordinates(O, [q[..., 1], q[..., 0]], order=1, cval=0); cov = nd.map_coordinates((O != 0).astype("f4"), [q[..., 1], q[..., 0]], order=0)
    n = np.nan_to_num(np.array(N[y0:y0 + len(gy) * B, x0:x0 + gx.shape[1] * B], "f4")).reshape(len(gy), B, -1, B).mean((1, 3)); oh, nh = hp(o), hp(n)
    S = 96; out = []; win = np.hanning(S)[:, None] * np.hanning(S)[None]
    for a in range(0, len(gy) - S, 48):
        for b in range(0, gx.shape[1] - S, 48):
            if cov[a:a + S, b:b + S].mean() < .98: continue
            u, v = oh[a:a + S, b:b + S], nh[a:a + S, b:b + S]
            u = np.clip(u, *np.percentile(u, [.5, 99.5])) * win; v = np.clip(v, *np.percentile(v, [.5, 99.5])) * win; u -= u.mean(); v -= v.mean()
            c = np.fft.fftshift(irfft2(rfft2(v) * np.conj(rfft2(u)), s=(S, S))) / np.sqrt((u * u).sum() * (v * v).sum() + 1e-30); R = 14; cc = c[S // 2 - R:S // 2 + R + 1, S // 2 - R:S // 2 + R + 1]
            j, l = np.unravel_index(cc.argmax(), cc.shape)
            if not (0 < j < 2 * R and 0 < l < 2 * R): continue
            f = lambda z: .5 * (z[0] - z[2]) / (z[0] - 2 * z[1] + z[2]); dy, dx = j - R + f(cc[j - 1:j + 2, l]), l - R + f(cc[j, l - 1:l + 2])
            P = g[a + S // 2, b + S // 2]; out.append([*(P - C0), dx * B, dy * B, cc[j, l], ep])
    return i, ep, len(good), float(M.rms), np.array(out)
if __name__ == "__main__":
    with mp.Pool(4) as p: r = p.map(one, range(1, 8), chunksize=1)
    for i, ep, n, rms, o in r: print("visit", i, "epoch %.2f" % ep, n, "stars, scatter", rms, "patches", 0 if o is None else len(o), "good", 0 if o is None else int((o[:, 4] > .5).sum()))
    a = np.concatenate([o for *_, o in r if o is not None and len(o)]); np.save(W + "motion.npy", a); g = a[a[:, 4] > .5]; th = np.hypot(g[:, 0], g[:, 1]); far = th > 1000
    # rate relative to the prediction: age = angle / motion
    dt = 2024.4 - g[:, 5]; tot = g[:, :2] * (dt / (2024.4 - 1130))[:, None] + g[:, 2:4]; rad = (tot * g[:, :2]).sum(1) / th; age = th / (rad / dt); print("extra motion (px): median", np.median(g[:, 2:4], 0).round(2), "scatter", (1.48 * np.median(abs(g[:, 2:4] - np.median(g[:, 2:4], 0)), 0)).round(2))
    print("explosion year traced back: median %.0f, 16-84%% %s" % (2024.4 - np.median(age[far]), (2024.4 - np.percentile(age[far], [84, 16])).round(0)))
    pa = np.degrees(np.arctan2(-g[:, 0], g[:, 1])) % 360
    for q in range(0, 360, 45): k = far & (pa >= q) & (pa < q + 45); print("  direction %3d-%3d (north=0, east=90): year %.0f, n=%d, speed vs average %.3f" % (q, q + 45, 2024.4 - np.median(age[k]), k.sum(), np.median(age[far]) / np.median(age[k])))
    print("MOTIONDONE")
