"""The published photo's colours, matched to the photo with its right colours (sent.webp) and with all three of Hubble's gas pictures: ionised oxygen,
sulphur and neutral oxygen, plus the glow.  Film: mix per colour, soft darkest level, curve, then the step from the photo's wide colours to a normal
screen (with its cut at zero), then the page's local contrast.  Fitted on half of the squares of our own Earth view, checked on the other half.
-> hubfilm5.json, look/c5_*.png"""
from clean import *
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
G = nd.gaussian_filter; t0 = time.time(); SH = float(os.environ.get("SH", ".2")); glare = lambda a: .95 * a + .05 * sum(G(a, (s, s, 0)) for s in (4, 16, 60)) / 3
def parts(nm): return glare(np.concatenate([np.load(W + "look/p_%s.npy" % nm), np.load(W + "look/pn_%s.npy" % nm)[..., :1]], -1).astype("f8")[::-1])          # oxygen, sulphur, glow, neutral oxygen
P0 = np.asarray(Image.open(W + "look/ref_sent.png").convert("RGB")).astype("f8") / 255; C0 = parts("earth")
seen = nd.binary_erosion(nd.binary_opening(P0.sum(-1) > 0, iterations=2), iterations=8); star = nd.maximum_filter(P0.min(-1) - nd.median_filter(P0.min(-1), 9), 7) > .16
def oetf(v): return np.where(v < .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-6) ** (1 / 2.4) - .055)
def lin(v): return np.where(v < .04045, v / 12.92, ((np.maximum(v, 0) + .055) / 1.055) ** 2.4)
RX = np.array([[.4124, .3576, .1805], [.2126, .7152, .0722], [.0193, .1192, .9505]]) / np.array([[.9505], [1.], [1.089]])
def lab(v): x = lin(v) @ RX.T; f = np.where(x > .008856, np.cbrt(np.maximum(x, 1e-9)), 7.787 * x + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
soft = lambda v: G(v, (.6, .6, 0)); wide = lambda v: v - G(v, (5, 5, 0)); P, A = soft(P0), soft(C0); ys, xs = np.mgrid[0:P.shape[0], 0:P.shape[1]]; ok = seen & ~star; pick = np.zeros_like(ok); pick[::4, ::4] = True; half = ((ys // 48 + xs // 48) % 2) == 0; neb = G(P0.max(-1), 6) > .15; tr, te = ok & pick & half, ok & pick & ~half; u = 1 / np.percentile(A[ok], 95, axis=0)
def par(p): m = np.eye(3); m[[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1]] = p[18:24]; return dict(M=np.exp(p[:12]).reshape(3, 4) * u, b=np.exp(p[12:15]), s=np.exp(p[15:18]), m=m)
def film(C, q): x = C @ q["M"].T; x = x * x / (x + q["b"]); z = np.arcsinh(x * q["s"]) / np.arcsinh(4 * q["s"]); z = z / (1 + z ** 6) ** (1 / 6); return oetf(np.clip(z @ q["m"].T, 0, 1))
done = lambda C, q: (lambda v: np.clip(v + SH * wide(v), 0, 1))(film(C, q))
def score(nm, F, k): d = lab(F[k]) - lab(P[k]); n = neb[k]; e = np.linalg.norm(d, axis=1)[n]; print("LAB %-22s colour miss %.1f (middle), %.1f (worst tenth) | lightness %+.1f, red-green %+.1f, yellow-blue %+.1f" % (nm, np.median(e), np.percentile(e, 90), *d[n].mean(0)), flush=True)
q4 = {k: np.array(v) for k, v in json.load(open(W + "hubfilm4.json")).items()}; q4["m"] = np.eye(3); q4["M"] = np.c_[q4["M"], np.zeros(3)]; score("version on his screen", soft(done(C0, q4)), te)
Y = lab(P[tr]); f = lambda C: np.arcsinh(C * u * 3); kd = cKDTree(f(A[tr])); e = np.linalg.norm(np.median(Y[kd.query(f(A[te]), k=60)[1]], axis=1) - lab(P[te]), axis=1)[neb[te]]; print("LIMIT any recipe with these four: %.1f (middle), %.1f (worst tenth)" % (np.median(e), np.percentile(e, 90)), flush=True)
lo = np.r_[[-8.] * 12, [-7.] * 3, [-4.] * 3, [-.6] * 6]; hi = np.r_[[7.] * 12, [4.] * 3, [5.] * 3, [.6] * 6]; best = None; w = np.array([.8, 1., 1.])
for g0, n0 in ((-1., -.5), (.3, -1.5)):
    p = np.r_[[-.3, -2, g0, -3, -1.5, -.3, g0, -2, -3, -1.5, g0 + .5, n0], [-2.] * 3, [0.] * 3, [-.285, 0, 0, 0, 0, -.041]]; add = 0
    for it in range(4):
        r = least_squares(lambda p: ((lab(np.clip(film(A[tr], par(p)) + add, 0, 1)) - Y) * w).ravel() / 10, p, loss="soft_l1", bounds=(lo, hi), max_nfev=22 if it else 30); p = r.x; q = par(p); add = (SH * wide(film(C0, q)))[tr]; v = soft(done(C0, q)); e = float(np.median(np.linalg.norm(lab(v[tr]) - Y, axis=1)[neb[tr]]))
        if best is None or e < best[0]: best = (e, p)
    print("start %.1f miss %.2f %.0fs" % (g0, e, time.time() - t0), flush=True)
q = par(best[1]); json.dump({k: v.tolist() for k, v in q.items()}, open(W + "hubfilm5.json", "w")); F = soft(done(C0, q)); score("new, checked half", F, te); score("new, fitted half", F, tr)
R = np.random.default_rng(1); D = R.standard_normal((40, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True); spread = lambda im, k: np.quantile(lab(im[k]) @ D.T, np.linspace(.01, .99, 99), axis=0); want = spread(P, ok & neb)
def tell(nm, im, k): L = lab(im); c = np.hypot(L[..., 1], L[..., 2])[k]; print("TINT %-6s spread from photo %.1f | colour strength 10/50/90%% %s lightness %s mean %s" % (nm, np.abs(spread(im, k) - want).mean(), np.percentile(c, (10, 50, 90)).round(0).tolist(), np.percentile(L[..., 0][k], (10, 50, 90)).round(0).tolist(), im[k].mean(0).round(2).tolist()), flush=True)
tell("photo", P, ok & neb)
for nm in ("earth", "side", "diag"): v = done(C0 if nm == "earth" else parts(nm), q); tell(nm, soft(v), ok & neb if nm == "earth" else G(v.max(-1), 6) > .15); Image.fromarray((v * 255).round().astype("u1")).save(W + "look/c5_%s.png" % nm)
s = A * u; s = s / s.sum(-1, keepdims=True)
for i, n in enumerate(("oxygen", "sulphur", "glow", "neutral")): k = ok & neb & (s[..., i] > (.6 if i < 3 else .45)); print("WHERE %-8s leads (%d px): photo %s  ours %s" % (n, k.sum(), P[k].mean(0).round(2).tolist() if k.any() else "", F[k].mean(0).round(2).tolist() if k.any() else ""))
# a white star in this film: the light that gives equal colours at middle brightness
z = np.linalg.solve(q["m"], np.full(3, lin(np.array(.75)))); g = np.linspace(0, 60, 600001)[1:]; cur = lambda x, c: (lambda y: y / (1 + y ** 6) ** (1 / 6))(np.arcsinh(x * x / (x + q["b"][c]) * q["s"][c]) / np.arcsinh(4 * q["s"][c])); white = [float(np.interp(z[c], cur(g * 4, c), g * 4)) for c in range(3)]; json.dump(white, open(W + "white5.json", "w")); print("WHITE", np.round(white, 3).tolist())
print("RECIPE", {k: np.array(v).round(3).tolist() for k, v in q.items()}); print("FIT5DONE %.0fs" % (time.time() - t0))
