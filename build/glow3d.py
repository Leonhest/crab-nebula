"""Inner glow and dust in 3D. The picture from Earth is exact; how the glow is spread in depth is a reconstruction, bounded by the measured gas shell."""
from clean import *
LY = .04 / 206264.806 * 6523.; c0 = EC - [CX, CY]; PXA = (.04 / .3163) ** 2; N = 256; HB = 6.6; VX = 2 * HB / N; R = np.random.default_rng(7); t = time.time()
ax = (np.arange(N) + .5) * VX - HB
def gas(k): return np.memmap(OUT + "sp_%s.f4" % k, "f4", "r").reshape(-1, 7)
def hist3(P, w):
    i = [((P[:, a] + HB) / VX).astype(int) for a in range(3)]; ok = np.all([(q >= 0) & (q < N) for q in i], 0); return np.bincount((i[2][ok] * N + i[1][ok]) * N + i[0][ok], w[ok], N ** 3).reshape(N, N, N).astype("f4")      # z,y,x
# measured points say where gas really is: anything far from a measured point is a leftover of the method
Z = np.load(W + "fit_full.npz")["pts"]; q = np.stack(np.meshgrid(np.arange(1500, 12500, 100.), np.arange(500, 10400, 100.)), -1).reshape(-1, 2); inv = _i = None
sup = np.zeros((N // 2,) * 3, "f4"); RR = np.load(W + "red.npz")["pts"]; RR = RR[(RR[:, 11] == 1) & (RR[:, 10] > 14)]
def to_ly(p, v): h = al["sn2"](p); h = EC + (h - EC) * (T0 - YEAR) / (2020.87 - YEAR) - [CX, CY]; return np.c_[(h - c0) * LY, -vtrue(v) * (T0 - YEAR) / 299792.458]
for p in (to_ly(Z[:, [1, 0]].astype(float), Z[:, 2]), to_ly(RR[:, [1, 0]].astype(float), RR[:, 2])):
    i = np.floor((p[:, ::-1] + HB) / (2 * VX)).astype(int); ok = np.all((i >= 0) & (i < N // 2), 1); np.add.at(sup, tuple(i[ok].T), 1)
sup = nd.uniform_filter(sup, 3) * 27 >= 6; lab_, k_ = nd.label(sup, np.ones((3, 3, 3))); sz_ = np.bincount(lab_.ravel()); sz_[0] = 0; sup = sz_[lab_] > 60; print("loose bits dropped:", int((sz_ > 0).sum() - (sz_ > 60).sum())); np.save(OUT + "support.npy", sup); O, S = gas("o"), gas("s")
def good(P): i = np.floor((P[:, :3] + HB) / (2 * VX)).astype(int); ok = np.all((i >= 0) & (i < N // 2), 1); i = np.clip(i, 0, N // 2 - 1); return ok & sup[i[:, 2], i[:, 1], i[:, 0]]
go, gs = good(O), good(S); print("gas near measured points: oxygen light %.3f, sulphur light %.3f; clouds %d -> %d" % (O[go, 4].sum() / O[:, 4].sum(), S[gs, 6].sum() / S[:, 6].sum(), len(O) + len(S), go.sum() + gs.sum()), "%.0fs" % (time.time() - t), flush=True)
HO, HS = hist3(O[go], O[go, 4]), hist3(S[gs], S[gs, 6]); r_ = np.sqrt(sum(a ** 2 for a in np.meshgrid(ax, ax, ax, indexing="ij"))).astype("f4")
# size of the cavity in every direction, from the gas
Pg = np.concatenate([O[go][::4][:, [0, 1, 2, 4]], S[gs][::4][:, [0, 1, 2, 6]]]); rg = np.linalg.norm(Pg[:, :3], axis=1); th = np.arccos(np.clip(Pg[:, 1] / rg, -1, 1)); ph = np.arctan2(Pg[:, 2], Pg[:, 0]) % (2 * np.pi); nt, nf = 24, 48; b = np.minimum((th / np.pi * nt).astype(int), nt - 1) * nf + np.minimum((ph / 2 / np.pi * nf).astype(int), nf - 1); o = np.lexsort((rg, b)); bs, rs, ws = b[o], rg[o], Pg[o, 3]; RD = np.zeros(nt * nf)
for k in range(nt * nf): s = np.s_[np.searchsorted(bs, k):np.searchsorted(bs, k + 1)]; c = np.cumsum(ws[s]); RD[k] = np.interp(.6, c / c[-1], rs[s]) if len(c) > 50 else np.nan
RD = np.where(np.isfinite(RD), RD, np.nanmedian(RD)).reshape(nt, nf); RD = nd.gaussian_filter(np.pad(RD, ((3, 3), (0, 0)), mode="edge"), (1.3, 1.6), mode=("nearest", "wrap"))[3:-3]; print("shell radius (ly) in different directions: min %.1f median %.1f max %.1f" % (RD.min(), np.median(RD), RD.max()))
zz, yy, xx = np.meshgrid(ax, ax, ax, indexing="ij"); T_ = np.arccos(np.clip(yy / np.maximum(r_, 1e-6), -1, 1)); F_ = np.arctan2(zz, xx) % (2 * np.pi); rho = r_ / nd.map_coordinates(np.pad(RD, ((1, 1), (1, 1)), mode="wrap"), [T_ / np.pi * nt + .5, F_ / 2 / np.pi * nf + .5], order=1).astype("f4")
def noise3(kmin, kmax, sl=1.83):
    k = np.sqrt(sum(a ** 2 for a in np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), np.fft.rfftfreq(N), indexing="ij"))) / VX; f = np.fft.rfftn(R.standard_normal((N, N, N)).astype("f4")); a = np.where((k > kmin) & (k < kmax), np.maximum(k, 1e-3) ** -sl, 0); n = np.fft.irfftn(f * a, s=(N,) * 3); return (n / n.std()).astype("f4")
n_ = np.array([-np.sin(np.radians(126.)), np.cos(np.radians(126.)), 0]); zt = np.radians(63.)                       # spin axis of the pulsar: 126 deg on the sky, 63 deg from our line of sight
sp_ = xx * n_[0] + yy * n_[1]; dpl = (np.sin(zt) * sp_ + np.cos(zt) * zz).astype("f4"); prof = np.exp(-np.clip(rho / 1.06, 0, 3) ** 7) * (r_ ** 2 + .45 ** 2) ** -.75 + 1e-6 * np.exp(-rho)
G_ = np.load(OUT + "glow2.npy"); ng = json.load(open(OUT + "glow.json"))["noise"]; q = 10; g10 = G_.reshape(NY // q, q, NX // q, q).mean((1, 3)); g15 = nd.gaussian_filter(g10, 1.3); rest = g15.copy(); gx, gy = np.meshgrid((ax / LY + c0[0]) / q - .5, (ax / LY + c0[1]) / q - .5); vol = np.zeros((N,) * 3, "f4"); sm = np.zeros_like(g10); W3 = None
gd = nd.gaussian_filter(HS + .6 * HO, 3.); gd = np.minimum(gd / np.percentile(gd[gd > 0], 97), 1.6); prof = prof * np.exp(-1.3 * gd)                 # the glow is squeezed out where the measured gas is dense
def fib(k0, k1):                                                                       # fibres: where two wavy sheets cross
    a, b = noise3(k0, k1, 1.7), noise3(k0, k1, 1.7); return 1.2 - 1.15 * abs(a) - .75 * abs(b)
for sz, bl, k0, k1, be, disk in ((61, 20, .1, .9, .55, 2.), (21, 7, .25, 3., 1.5, 5.), (7, 2.2, .6, 8., 2.4, 9.)):
    op = np.minimum(nd.gaussian_filter(nd.grey_opening(rest, sz), bl), rest) * .98; rest = rest - op; sm += op; w = prof * np.exp(be * (noise3(k0, k1, 1.5) + 1.5 * fib(.25, 3.) + 1.5 * fib(1.1, 9.7) if sz > 50 else fib(k0, k1))) * (1 + disk * np.exp(-(dpl / (.06 + .13 * r_)) ** 2 - (r_ / .75) ** 2)); Bv = np.maximum(nd.map_coordinates(nd.gaussian_filter(op, 1.2), [gy, gx], order=1, cval=0), 0) * (VX / LY) ** 2 * PXA; w /= np.maximum(w.sum(0), 1e-30); vol += w * Bv[None]; print("level", sz, "share %.3f" % (op.sum() / g15.sum()), flush=True); W3 = w
print("smooth share of glow %.3f  %.0fs" % (sm.sum() / g15.sum(), time.time() - t), flush=True); B10 = sm
# dust: follows the dense sulphur gas; strength measured from how much it darkens the glow behind it
beh = np.cumsum(vol, 0) / np.maximum(vol.sum(0), 1e-30); A = (HS * beh).sum(0); hp = lambda a: nd.gaussian_filter(a, .8) - nd.gaussian_filter(a, 5); lg = np.log(np.maximum(nd.map_coordinates(nd.gaussian_filter(g10, 1.7), [gy, gx], order=1, cval=0), 1e-21)); u, v = hp(A), hp(lg); An = HS.sum(0) - A; un = hp(An); m = (nd.map_coordinates(g10, [gy, gx], order=1, cval=0) > np.percentile(g10, 70)) & (np.hypot(*np.meshgrid(ax, ax)) > .9); sl = np.linalg.lstsq(np.c_[u[m], un[m]], v[m], rcond=None)[0]; thr = np.percentile(A[m], 95); print("darkening of the glow: by gas in front %.3g, by gas behind %.3g (same light leak in both, so dust = the difference); correlation front %.3f behind %.3f" % (-sl[0], -sl[1], np.corrcoef(u[m], v[m])[0, 1], np.corrcoef(un[m], v[m])[0, 1]))
kap = max(sl[1] - sl[0], 0); tau = kap * A; print("dust depth in front: median %.3f, 95%% %.3f, max %.2f" % (np.median(tau[m]), np.percentile(tau[m], 95), tau[m].max()), "%.0fs" % (time.time() - t), flush=True)
dust = np.minimum(kap * HS, .5); front = np.cumsum(dust[::-1], 0)[::-1] - dust / 2; front = np.minimum(front, 1.5); np.save(OUT + "front.npy", front.astype("f4")); np.save(OUT + "vol_dust.npy", dust.astype("f4")); np.save(OUT + "vol_glow.npy", (vol * np.exp(front)).astype("f4"))
# fine wisps and fibres as small clouds
cdf = np.cumsum(W3, 0); cdf /= np.maximum(cdf[-1], 1e-30); sm_full = up(np.minimum(sm, g10 * 1.0), q); D = G_ - sm_full; out = []; tot = [G_.sum() * PXA, vol.sum()]
def coh(seed, s, sh):
    z = np.random.default_rng(seed).standard_normal((NY // 20, NX // 20)).astype("f4"); z = nd.gaussian_filter(z, s / 20); z = (z - z.mean()) / z.std(); from scipy.special import ndtr; return nd.zoom(ndtr(z), 20, order=1)[:NY, :NX]
mean = lambda a, k: a.reshape(NY // k, k, NX // k, k).mean((1, 3)); D16 = np.maximum(nd.gaussian_filter(nd.minimum_filter(mean(D, 16), 3), .8), 0); D16 = np.minimum(D16, np.maximum(mean(D, 16), 0)); D4 = nd.gaussian_filter(mean(D, 4), .6) - up(D16, 4); n4 = ng * .3; D4 = np.where((D4 > 2.2 * n4) & (nd.uniform_filter((D4 > 1.2 * n4).astype('f4'), 5) > .55), D4, 0); half = mean(D, 2) - D4.repeat(2, 0).repeat(2, 1) - up(D16, 8)
for lv, (im, k, lay) in enumerate(((D16, 16, 3), (D4, 4, 2))):
    i, j = np.nonzero(im > (0 if k == 4 else .25 * ng)); f = im[i, j] * k * k * PXA; X = (j + .5) * k - .5; Y = (i + .5) * k - .5
    logw = np.stack([4. * (coh(100 + 10 * lv + l, 60 * (1 + l % 2), 0)[i * k, j * k] - .5) * 2 for l in range(lay)]); wl = np.exp(logw); wl /= wl.sum(0)
    for l in range(lay):
        g = wl[l] > .06; u = coh(200 + 10 * lv + l, 45, 0)[i[g] * k, j[g] * k]; xl, yl = (X[g] + (R.random(g.sum()) - .5) * k * .7 - c0[0]) * LY, (Y[g] + (R.random(g.sum()) - .5) * k * .7 - c0[1]) * LY; ix, iy = np.clip(((xl + HB) / VX).astype(int), 0, N - 1), np.clip(((yl + HB) / VX).astype(int), 0, N - 1); z = np.zeros(len(u), "f4")
        for a in range(0, len(u), 400000): s_ = np.s_[a:a + 400000]; c = cdf[:, iy[s_], ix[s_]]; b = np.minimum((c < u[s_][None]).sum(0), N - 1); lo = np.where(b > 0, c[np.maximum(b - 1, 0), np.arange(len(b))], 0); hi = c[b, np.arange(len(b))]; z[s_] = (b + np.clip((u[s_] - lo) / np.maximum(hi - lo, 1e-9), 0, 1)) * VX - HB
        s1 = xl * n_[0] + yl * n_[1]; t1 = xl * n_[1] - yl * n_[0]; rd = np.hypot(t1, s1 / np.cos(zt)); on = R.random(len(z)) * 0 + coh(300 + l, 90, 0)[i[g] * k, j[g] * k] < .85 * np.exp(-(rd / .95) ** 4); z = np.where(on, -s1 * np.tan(zt) + (u - .5) * (.05 + .25 * rd), z)
        out.append(np.stack([xl, yl, z, np.full(len(z), .62 * k * LY), f[g] * wl[l][g] / np.maximum((wl * (wl > .06)).sum(0)[g], 1e-9)], 1).astype("f4"))
P = np.concatenate(out); i3 = [np.clip(((P[:, a] + HB) / VX).astype(int), 0, N - 1) for a in (2, 1, 0)]; P[:, 4] *= np.exp(front[tuple(i3)]); P.tofile(OUT + "sp_g.f4"); print("glow clouds", len(P), "light: volume %.4g + clouds %.4g = %.4g of %.4g in Hubble's picture" % (vol.sum(), P[:, 4].sum(), vol.sum() + P[:, 4].sum(), tot[0]))
a = lambda v, g=5: (255 * np.clip(np.arcsinh(g * v / np.percentile(v, 99.7)) / np.arcsinh(g), 0, 1)).astype("u1")
h2 = lambda A_, B_: np.bincount((np.clip(((A_ + HB) / VX * 3).astype(int), 0, 767) * 768 + np.clip(((B_ + HB) / VX * 3).astype(int), 0, 767)), P[:, 4], 768 * 768).reshape(768, 768)
fr = nd.zoom(vol.sum(0), 3, order=1) / 9 + h2(P[:, 1], P[:, 0]); si = nd.zoom(vol.sum(2).T, 3, order=1) / 9 + h2(P[:, 1], P[:, 2]); to = nd.zoom(vol.sum(1), 3, order=1) / 9 + h2(P[:, 2], P[:, 0]); Image.fromarray(np.hstack([a(fr)[::-1], a(si)[::-1], a(to)])).save(W + "look/g_views.png"); print("GLOW3D done %.0fs" % (time.time() - t))
