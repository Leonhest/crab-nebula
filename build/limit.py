"""How close can any recipe get to the photo from these three gases, and where is ours off: lightness, colour strength, tint by brightness."""
import re
src = open("hubfit3.py").read(); i = src.index('score("last version"'); exec(src[:i])
from scipy.spatial import cKDTree
q = {k: np.array(v) for k, v in json.load(open(W + "hubfilm3.json")).items()}; F = film(A, q); score("ours", F, te)
f = lambda C: np.arcsinh(C * u * 3); K = cKDTree(f(A[tr])); Y = lab(P[tr]); d, j = K.query(f(A[te]), k=60); best = np.median(Y[j], axis=1); e = np.linalg.norm(best - lab(P[te]), axis=1)[neb[te]]; print("LIMIT any recipe: colour miss %.1f (middle), %.1f (worst tenth)" % (np.median(e), np.percentile(e, 90)))
def tell(nm, im, k):
    m = im.max(-1); L = lab(im); C = np.hypot(L[..., 1], L[..., 2]); e = np.percentile(m[k], (0, 25, 50, 75, 100))
    print("TINT %-12s" % nm, [(im[k & (m >= a) & (m <= b)].mean(0) / im[k & (m >= a) & (m <= b)].mean(0).max()).round(2).tolist() for a, b in zip(e[:-1], e[1:])], "| colour strength 10/50/90%", np.percentile(C[k], (10, 50, 90)).round(0).tolist(), "lightness", np.percentile(L[..., 0][k], (10, 50, 90)).round(0).tolist())
k0 = ok & neb; tell("photo", P, k0); tell("our recipe", F, k0)
b = np.zeros(P.shape, "f8"); b[te] = 0
for nm in ("earth", "side", "diag"):
    v = np.asarray(Image.open(W + "look/c3_%s_new.png" % nm).convert("RGB")).astype("f8") / 255; v = G(v, (.6, .6, 0)); tell(nm, v, G(v.max(-1), 6) > .15)
# by region of the gas mix: where oxygen, sulphur or glow leads
s = A * u; s = s / s.sum(-1, keepdims=True); n = ["oxygen", "sulphur", "glow"]
for i in range(3): k = k0 & (s[..., i] > .6); print("WHERE %-8s leads (%5d px): photo %s  ours %s" % (n[i], k.sum(), P[k].mean(0).round(2).tolist(), F[k].mean(0).round(2).tolist()))
print("RECIPE", {k: np.array(v).round(3).tolist() for k, v in q.items()}); print("LIMITDONE")
