"""Turn the fused gas into small 3D clouds.  python splat.py o|s [tile step]   -> hi/sp_<key>.f4 with x,y,z (light years), size, oxygen, red, sulphur light"""
from clean import *
import multiprocessing as mp
key = sys.argv[1]; STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 1; TH = 240; b = 4; NV = 91; DV = 40.; V0 = -1800.; PXA = (.04 / .3163) ** 2
LY = .04 / 206264.806 * 6523.; TV = (T0 - YEAR) / 299792.458; c0 = EC - [CX, CY]; noise = json.load(open(OUT + key + ".json"))["noise"]; cal = json.load(open(W + "calib.json"))
TIE = json.load(open(W + "tie.json"))      # sulphur speed minus oxygen speed for one and the same thread, see tie.py
def off(x, y, v): x, y, v = x / NX - .5, y / NY - .5, v / 1000.; c = TIE; return c[0] + c[1] * v + c[2] * v * v + c[3] * x + c[4] * y + c[5] * x * x + c[6] * x * y + c[7] * y * y
KEEP = dict(o=(1.6, 2.2, 2.6, 3.2), s=(1.6, 2.2, 2.6, 3.2))[key]; TIGHT = float(os.environ.get("TIGHT", "1"))
def profile(g, j0, j1):
    """Light of one gas per place (0.16 arcsec) and speed, in units of its noise, on one common speed scale; smoothed a little, far less than the air blurred the speed cubes."""
    w = np.array(np.load(OUT + g + "_w.npy", mmap_mode="r")[:, j0:j1], "f4"); v = np.array(np.load(OUT + g + "_v.npy", mmap_mode="r")[:, j0:j1], "f4"); ny, nx = w.shape[1:]
    if g == "s": v = v - off((np.arange(nx) + .5)[None, None] * b, (np.arange(j0, j1) + .5)[None, :, None] * b, v).astype("f4")
    H = np.maximum(np.array(np.load(OUT + g + ".npy", mmap_mode="r")[j0 * b:j1 * b]), 0).reshape(ny, b, nx, b).mean((1, 3)) / json.load(open(OUT + g + ".json"))["noise"]; w *= H[None] / np.maximum(w.sum(0), 1e-9)[None]
    t = np.clip((v - V0) / DV, 0, NV - 1.001); k = t.astype("i4"); f = t - k; n = ny * nx; c = (k * n + np.arange(n, dtype="i4").reshape(1, ny, nx)).ravel(); a = np.bincount(c, (w * (1 - f)).ravel(), NV * n) + np.bincount(c + n, (w * f).ravel(), NV * n)
    return nd.gaussian_filter1d(nd.gaussian_filter1d(a.reshape(NV, ny, nx).astype("f4"), 1.1, 1), 1.1, 2)
def sheets(own, other, K=6, mn=.04):
    """Separate gas sheets along each line of sight, found from both gases together: common speed, common spread, and this gas's share in each."""
    n = own[0].size; own = own.reshape(NV, n); J = own + other.reshape(NV, n); Q = J * .5; Q[1:] += J[:-1] * .25; Q[:-1] += J[1:] * .25; l, r = np.zeros_like(Q), np.zeros_like(Q); l[1:] = Q[:-1]; r[:-1] = Q[1:]
    seg = np.cumsum((Q <= l) & (Q < r), 0); M = int(seg.max()) + 1; id_ = (seg * n + np.arange(n)[None]).ravel(); v = (V0 + DV * np.arange(NV, dtype="f4"))[:, None]; add = lambda a: np.bincount(id_, a.ravel(), M * n).reshape(M, n); S, A, B, P = add(J), add(J * v), add(J * v * v), add(own)
    o = np.argsort(-S, 0)[:K]; g = lambda X: np.take_along_axis(X, o, 0); S, A, B, P = g(S), g(A), g(B), g(P); V = A / np.maximum(S, 1e-12); sd = np.sqrt(np.clip(B / np.maximum(S, 1e-12) - V * V, 0, 80. ** 2)); S = np.where(S < mn * S.sum(0), 0, S); P = np.where((P < mn * P.sum(0)) | (S <= 0), 0, P)
    return V.astype("f4"), S.astype("f4"), sd.astype("f4"), (P / np.maximum(P.sum(0), 1e-12)).astype("f4")
def field(seed):
    R = np.random.default_rng(seed); out = 0
    for s, a in ((9, .5), (27, .6), (80, .5)):
        q = max(1, int(s // 3)); z = R.standard_normal((NY // q + 2, NX // q + 2)).astype("f4"); z = nd.gaussian_filter(z, s / q); z /= z.std(); z = z if q == 1 else nd.zoom(z, q, order=1)[:NY, :NX]; out = out + a * z[:NY, :NX]
    return (out / out.std()).astype("f2")
def ratio():
    """Local red light compared with the average recipe, on a coarse grid in position and speed."""
    R = np.load(W + "red.npz")["pts"]; pr = (cal["ha"][0] + cal["n2"][0]) * R[:, 3] + (cal["ha"][1] + cal["n2"][1]) * (R[:, 7] + R[:, 8]); ob = R[:, 5] + R[:, 6]; i = ((R[:, 0] - 480) // 4).astype(int), ((R[:, 1] - 250) // 4).astype(int), np.clip((R[:, 2] + 2000) // 100, 0, 39).astype(int); sh = (306, 320, 40); g = []
    for z in (ob, pr): a = np.zeros(sh, "f4"); np.add.at(a, i, z); g.append(nd.gaussian_filter(a, .8))
    e = np.median(pr) * .15; return np.clip((g[0] + e) / (g[1] + e), .3, 3).astype("f4")
def tile(y0):
    H = np.maximum(np.array(np.load(OUT + key + ".npy", mmap_mode="r")[y0:y0 + TH]), 0); ny, nx = TH // b, NX // b
    m = {1: H}; [m.__setitem__(q, m[q // 2].reshape(TH // q, 2, NX // q, 2).mean((1, 3))) for q in (2, 4, 8)]
    up2 = lambda a: a.repeat(2, 0).repeat(2, 1); sg = {1: noise, 2: noise * .62, 4: noise * .36, 8: noise * .2}
    def rough(q, k, c): d = m[q] - up2(m[2 * q]); s = np.sqrt((d ** 2).reshape(TH // (2 * q), 2, NX // (2 * q), 2).mean((1, 3))); return (s > k * TIGHT * sg[q]) & (s > c * TIGHT * m[2 * q])
    s8 = m[8] > KEEP[0] * sg[8]; to4 = s8 & rough(4, KEEP[1] * .5, .05); s4 = up2(to4); to2 = s4 & rough(2, KEEP[2] * .55, .10); s2 = up2(to2); to1 = s2 & rough(1, KEEP[3] * .5, .17); s1 = up2(to1)
    leaf = {8: s8 & ~to4, 4: s4 & ~to2, 2: s2 & ~to1, 1: s1}; 
    j0, j1 = max(0, y0 // b - 5), min(NY // b, (y0 + TH) // b + 5); V, S, D, Pk = sheets(profile(key, j0, j1), profile("s" if key == "o" else "o", j0, j1)); K = len(V); cut = lambda a: a.reshape(K, j1 - j0, nx)[:, y0 // b - j0:y0 // b - j0 + ny]
    Vg = V.reshape(K, j1 - j0, nx); Sg = S.reshape(K, j1 - j0, nx)
    def slope(ax):
        g = np.zeros_like(Vg); c = np.zeros_like(Vg)
        for sgn in (1, -1):
            vn, sn = np.roll(Vg, -sgn, 1 + ax), np.roll(Sg, -sgn, 1 + ax); best = np.full(Vg.shape, 60., "f4"); dv = np.zeros_like(Vg)
            for j in range(K): d = vn[j][None] - Vg; k = (sn[j][None] > 0) & (abs(d) < best); best = np.where(k, abs(d), best); dv = np.where(k, d, dv)
            g += sgn * dv; c += best < 60
        return g / np.maximum(c, 1)
    gy, gx = cut(slope(0)), cut(slope(1)); V, D, Pk = [cut(a).reshape(K, -1) for a in (V, D, Pk)]; out = []; R = np.random.default_rng(y0)
    for q in (8, 4, 2, 1):
        i, j = np.nonzero(leaf[q])
        if not len(i): continue
        f = m[q][i, j]; X = (j + .5) * q - .5; Y = (i + .5) * q - .5
        ci, cj = np.minimum((Y + .5).astype(int) // b, ny - 1), np.minimum((X + .5).astype(int) // b, nx - 1); c = ci * nx + cj; v = V[:, c] + gy[:, ci, cj] * ((Y - (ci * b + 1.5)) / b) + gx[:, ci, cj] * ((X - (cj * b + 1.5)) / b); s, d = Pk[:, c], D[:, c]
        s = np.where(s < {8: .05, 4: .05, 2: .09, 1: .14}[q] * TIGHT, 0, s); s = s / np.maximum(s.sum(0), 1e-9); k, n = np.nonzero(s > 0); fl = f[n] * s[k, n] * q * q * PXA
        xx, yy = X[n] + (R.random(len(n)) - .5) * q * .6, Y[n] + y0 + (R.random(len(n)) - .5) * q * .6; iy, ix = np.clip(yy.astype(int), 0, NY - 1), np.clip(xx.astype(int), 0, NX - 1)
        tt = v[k, n] / 260.; k0 = np.floor(tt).astype(int); tw = (tt - k0).astype("f4"); FF = lambda z: FLD[(iy + 1511 * z) % NY, (ix + 2377 * z) % NX].astype("f4"); nf = ((1 - tw) * FF(k0) + tw * FF(k0 + 1)) / np.sqrt(tw * tw + (1 - tw) ** 2); vv = v[k, n] + nf * np.sqrt(np.minimum(.2 * d[k, n], 14.) ** 2 + 5. ** 2) + R.standard_normal(len(n)) * 1.5; q1 = lowpix("sn2", 2020.87, b)[np.minimum(iy // b, NY // b - 1), np.minimum(ix // b, NX // b - 1)] if False else None
        sx, sy = QX[iy // 40, ix // 40], QY[iy // 40, ix // 40]; rr = RAT[np.clip(((sy - 480) // 4).astype(int), 0, 305), np.clip(((sx - 250) // 4).astype(int), 0, 319), np.clip(((vv + off(xx, yy, vv) + 2000) // 100).astype(int), 0, 39)]; a, b_ = (cal["ha"][0] + cal["n2"][0], 0) if key == "o" else (cal["ha"][1] + cal["n2"][1], 1)
        out.append(np.stack([(xx - c0[0]) * LY, (yy - c0[1]) * LY, -vtrue(vv) * TV, np.full(len(n), q * .6 * LY), fl if key == "o" else 0 * fl, fl * a * rr, 0 * fl if key == "o" else fl], 1).astype("f4"))
    o = np.concatenate(out) if out else np.zeros((0, 7), "f4"); o.tofile(OUT + "t_%s_%05d.f4" % (key, y0)); return len(o), {q: int(v.sum()) for q, v in leaf.items()}, float(H.sum() * PXA), float((o[:, 4] + o[:, 6]).sum())
if __name__ == "__main__":
    t = time.time(); FLD = field(5); RAT = ratio(); g = lowpix("sn2", 2020.87, 40); QX, QY = g[..., 0], g[..., 1]; print("ready %.0fs" % (time.time() - t), "local red ratio 10-50-90%", np.percentile(RAT[RAT != 1], [10, 50, 90]).round(2), "noise", noise, flush=True)
    ys = list(range(0, NY, TH))[STEP // 2::STEP]
    with mp.Pool(6) as p: r = p.map(tile, ys, chunksize=1)
    print(key, "clouds:", sum(q[0] for q in r) * STEP, "leaves by size", {q: sum(z[1][q] for z in r) * STEP for q in (8, 4, 2, 1)}, "light kept %.3f" % (sum(q[3] for q in r) / sum(q[2] for q in r)), "%.0fs" % (time.time() - t))
    if STEP == 1:
        with open(OUT + "sp_%s.f4" % key, "wb") as f:
            for y in ys: f.write(open(OUT + "t_%s_%05d.f4" % (key, y), "rb").read())
    for y in ys: os.remove(OUT + "t_%s_%05d.f4" % (key, y))
    print("SPLATDONE")
