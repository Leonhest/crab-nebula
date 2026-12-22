"""Sort the clouds in every block so that the first m of them are always a fair picture of the whole block, bright ones first in line (priority sampling).
The page can then draw any share of a block without holes; the faint ones that are left get stronger, so the light of the block stays the same."""
import base64, json, glob, os, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
F = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/site/"; SRC = F + "data/"; G = float(sys.argv[1]); OUT = F + sys.argv[2] + "/"; os.makedirs(OUT, exist_ok=True)
Q = [.75, .55, .4, .3, .22, .16, .12, .08, .05]; M = json.loads(open(SRC + "meta.js").read()[len("window.CRAB="):].rstrip(";\n"))
lut = np.r_[0, 10 ** ((np.arange(1, 256) - 1) / 254 * M["FR"])]
def raw(n): return np.frombuffer(base64.b64decode(open(SRC + n + ".js").read().split("'")[3]), "u1").reshape(-1, 10)
gas = [f for s in M["sets"] if s["kind"] == "gas" and s["level"] == 0 for f in s["files"]]
T = np.zeros(3); N = 0
for f in gas[::6]: b = raw(f["name"]); T += [lut[b[:, 7 + k]].sum() for k in range(3)]; N += len(b)
W = np.array([1., .5, 1.]) / (T / N); W /= W.sum(); M["thin"] = dict(q=Q, w=[float("%.4g" % w) for w in W], g=G); W = np.array(M["thin"]["w"])
def one(a):
    f, glow = a; b = raw(f["name"]); L = lut[b[:, 7]] if glow else lut[b[:, 7]] * W[0] + lut[b[:, 8]] * W[1] + lut[b[:, 9]] * W[2]; o = np.empty(len(b), "i8"); rng = np.random.default_rng(int(f["name"][-2:]) + 100 * glow)
    for B in f["blocks"]:
        s, n = B[1], B[2]; l = np.maximum(L[s:s + n], 1e-30); P = l ** G; k = np.argsort(rng.random(n) / P); o[s:s + n] = s + k; l, P = l[k], P[k]; S = l.sum(); ts = []
        if n >= 64:
            for q in Q:
                m = int(np.ceil(n * q)); i = np.argsort(-P[:m]); p, x = P[:m][i], l[:m][i]; big = np.r_[0, np.cumsum(x)]; small = np.r_[np.cumsum((x / p)[::-1])[::-1], 0]      # light of the j brightest as it is, the rest lifted to t
                with np.errstate(divide="ignore", invalid="ignore"): t = (S - big) / small
                lo, hi = np.r_[p, 0], np.r_[np.inf, p]; ok = np.where((t >= lo) & (t <= hi))[0]; ts.append(float("%.4g" % (t[ok[0]] if len(ok) else 1 / 1e-30 if False else p[-1])))
        del B[3:]; B.extend([ts] if ts else [])
    open(OUT + f["name"] + ".js", "w").write("CRAB_ON('%s','%s')" % (f["name"], base64.b64encode(b[o].tobytes()).decode())); return len(b)
t0 = time.time(); J = [(f, s["kind"] == "glow") for s in M["sets"] for f in s["files"]]
with ThreadPoolExecutor(3) as P: n = sum(P.map(one, J))
for x in ("vol", "oi", "stars", "field"):
    if not os.path.exists(OUT + x + ".js"): os.link(SRC + x + ".js", OUT + x + ".js")
open(OUT + "meta.js", "w").write("window.CRAB=" + json.dumps(M, separators=(",", ":")) + ";"); print("ordered", n, "clouds, weights", M["thin"]["w"], "in %.0f s, meta %d KB" % (time.time() - t0, os.path.getsize(OUT + "meta.js") // 1000))
