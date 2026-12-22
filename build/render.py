"""Test pictures without a graphics card, same light and tone maths as the page.  python render.py name=json ...  json: view numbers yaw,pitch,zoom,x,y,z,look,expo,soft,far"""
from clean import *
import multiprocessing as mp
M = json.load(open(W + "out/meta.json")); CO = json.load(open(W + "colour.json")); HB, BL, NB, VX = M["HB"], M["BL"], M["NB"], M["vx"]; WI, HE = [int(v) for v in os.environ.get("WIN", "1200,770").split(",")]; F0 = 1 / np.tan(np.radians(21)); GAIN = 2e-10; LV = int(os.environ.get("LEVEL", "2"))
V8 = np.fromfile(W + "out/vol.bin", "u1").reshape(256, 256, 256, 2)
def looks(k): c = CO["camera"]; f = {"camera": (1, 1), "gas": (2.2, .3)}[k]; return {a: np.array(c[a]) * f[a == "G"] for a in "ORSG"}
def rot(y, p): a, b, c, d = np.cos(y), np.sin(y), np.cos(p), np.sin(p); return np.array([[a, 0, b], [d * b, c, -d * a], [-c * b, d, c * a]])        # world -> view rows
def unpack(kind):
    r = np.fromfile(W + "out/%s%d.bin" % (kind, LV), np.dtype([("p", "<u2", 3), ("s", "u1"), ("f", "u1", 3)])); lo = np.zeros((len(r), 3), "f4")
    for n, l, k, off, c in M["blocks"]:
        if n == kind and l == LV: lo[off:off + c] = np.array([k % NB, k // NB % NB, k // NB // NB]) * BL - HB
    P = lo + r["p"] * np.float32(BL / 65535); m_ = np.fromfile(W + "oi.bin", "u1").reshape(1024, 1024); i_ = ((P[:, :2] / HB + 1) * 512).astype(int).clip(0, 1023); oi_ = (m_[i_[:, 1], i_[:, 0]] / 255.) ** 2 * 8      # neutral oxygen per sulphur
    s = M["SZ0"] * np.exp2(r["s"] / 255. * M["SZR"]); f = np.where(r["f"] == 0, 0, M["F0"] * 1e20 * 10 ** ((r["f"].astype("f4") - 1) / 254 * M["FR"])); f = np.c_[f, f[:, 2] * oi_ if kind == "gas" else 0 * f[:, 2]]; return P, s.astype("f4"), f.astype("f4")
def dust_tau(P, cam, n=6):
    d = cam - P; L = np.linalg.norm(d, axis=1, keepdims=True); d /= L; L = np.minimum(L, 2 * HB * 1.2); t = np.zeros(len(P), "f4")
    for i in range(n): q = ((P + d * L * (i + .5) / n + HB) / VX).astype(int); ok = ((q >= 0) & (q < 256)).all(1); t[ok] += (V8[q[ok, 2], q[ok, 1], q[ok, 0], 1] / 255.) ** 2
    return t * M["dm"] * L[:, 0] / n / VX
def shot(a):
    name, o = a; far = o.get("far", 1.); R = rot(o.get("yaw", 0), o.get("pitch", 0)); T = np.array([o.get("x", 0), o.get("y", .1), o.get("z", 0)]); dist = o.get("zoom", 17) * far; foc = F0 * far; cam = T + R[2] * dist; ink = {k: np.array(v, float) for k, v in (json.load(open(W + o["ink"])) if isinstance(o["ink"], str) else o["ink"]).items()} if "ink" in o else looks(o.get("look", "gas")); ink["G"] = ink["G"] * o.get("gf", 1.); fp = foc * HE / 2; img = np.zeros((HE, WI, 3)); asp = WI / HE
    for kind in ("gas", "glow"):
        P, s, f = DATA[kind]; q = (P - T) @ R.T; d = dist - q[:, 2]; ok = d > .05; X, Y = q[:, 0] * fp / np.maximum(d, .05) + WI / 2, q[:, 1] * fp / np.maximum(d, .05) + HE / 2; ok &= (X > -40) & (X < WI + 40) & (Y > -40) & (Y < HE + 40); X, Y, d_, sp, F = X[ok] + 40, Y[ok] + 40, d[ok], s[ok] * fp / d[ok], f[ok]
        amp = (fp / d_) ** 2 * np.clip((d_ - .02) / .28, 0, 1) ** 2; t = dust_tau(P[ok], cam) if far < 100 else 0 * amp; B = np.clip(np.round(np.log2(np.maximum(sp, .35) / .35) * 2), 0, 16).astype(int); sh = (HE + 80, WI + 80); ix = Y.astype(int).clip(0, sh[0] - 1) * sh[1] + X.astype(int).clip(0, sh[1] - 1); cols = np.stack([ink["O"], ink["R"], ink["S"], ink.get("N", 0 * ink["O"])]) if kind == "gas" else np.stack([ink["G"]] + [0 * ink["G"]] * 3)
        for b in np.unique(B):
            k = B == b; sg = np.sqrt((.35 * 2 ** (b / 2)) ** 2 + .15)
            for c, rd in enumerate((.88, 1., 1.27)): img[..., c] += nd.gaussian_filter(np.bincount(ix[k], (F[k] @ cols[:, c]) * amp[k] * np.exp(-t[k] * rd), sh[0] * sh[1]).reshape(sh), sg, truncate=3)[40:-40, 40:-40]
    b = 2; ys, xs = np.mgrid[0:HE // b, 0:WI // b]; dv = np.stack([((xs + .5) * b / WI * 2 - 1) * asp / foc, ((ys + .5) * b / HE * 2 - 1) / foc, -np.ones(xs.shape)], -1).reshape(-1, 3); dv = (dv / np.linalg.norm(dv, axis=1, keepdims=True)) @ R
    with np.errstate(all="ignore"): t0, t1 = (-HB - cam) / dv, (HB - cam) / dv; s0 = np.maximum(np.minimum(t0, t1).max(1), 0); e0 = np.maximum(t0, t1).min(1)
    k = np.nonzero(e0 > s0)[0]; n = 170; ds = (e0 - s0)[k] / n; tr = np.ones((len(k), 3)); acc = np.zeros((len(k), 3)); j = np.random.default_rng(0).random(len(k))
    for i in range(n):
        p = (cam + dv[k] * (s0[k] + (i + j) * ds)[:, None] + HB) / VX - .5; pc = [p[:, 2], p[:, 1], p[:, 0]]; g = nd.map_coordinates(GV, pc, order=1, mode="nearest"); dd = nd.map_coordinates(DVV, pc, order=1, mode="nearest"); acc += tr * g[:, None] * ds[:, None]; tr *= np.exp(-dd[:, None] * M["dm"] * ds[:, None] / VX * np.array([.88, 1, 1.27]))
    v = np.zeros((len(dv), 3)); v[k] = acc * M["gm"] * 1e20 / VX ** 3 * ink["G"]; img += nd.zoom(nd.gaussian_filter(v.reshape(HE // b, WI // b, 3), (.6, .6, 0)), (b, b, 1), order=1)[:HE, :WI]; img *= GAIN; np.save(W + "look/%s.npy" % name, img.astype("f4"))
    k_ = 2 ** o.get("expo", -1); av = float(nd.zoom(nd.gaussian_filter(img[..., 1], 40), .1).mean()) * k_; k_ *= min(1., .42 / max(av, 1e-6)) ** .7; x = img * k_;  # AUTO exposure
    x = .95 * x + .05 * sum(nd.gaussian_filter(x, (s, s, 0)) for s in (4, 16, 60)) / 3; L = x.max(-1, keepdims=True); so = o.get("soft", 2.5); q = np.arcsinh(L * so) / np.arcsinh(so * 4); q = q / (1 + q ** 6) ** (1 / 6); h = np.where(L > 0, x / np.maximum(L, 1e-9), 0); u = np.clip((L - 1.5) / 14.5, 0, 1); u = u * u * (3 - 2 * u); h = h + (1 - h) * .8 * u; v = np.clip(h * q, 0, 1);
    if "film" in o:
        F = json.load(open(W + o["film"])); sf = np.array(F["soft"]); L2 = x.max(-1, keepdims=True); x = x * L2 / (L2 + F["dark"]) if "dark" in F else x;      # one darkest level
        q = np.arcsinh(np.maximum(x - np.array(F.get("black", 0)), 0) * sf) / np.arcsinh(sf * 4); v = np.clip(q / (1 + q ** 6) ** (1 / 6), 0, 1)      # hubfilm: each colour by itself
    v = np.where(v < .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-6) ** (1 / 2.4) - .055); Image.fromarray((v * 255).round().astype("u1")[::-1]).save(W + "look/%s.png" % name); return name, round(av, 2)
if __name__ == "__main__":
    t = time.time(); DATA = {k: unpack(k) for k in ("gas", "glow")}; GV = (V8[..., 0] / 255.).astype("f4") ** 3; DVV = (V8[..., 1] / 255.).astype("f4") ** 2; J = [(a, o) for a, o in json.load(open(W + sys.argv[1])).items()]; print("loaded %.0fs" % (time.time() - t), flush=True)
    with mp.Pool(min(4, len(J))) as p: print(p.map(shot, J, chunksize=1), "RENDERED %.0fs" % (time.time() - t))
