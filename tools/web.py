"""Pack the page's data files for the web, much smaller than they are, without losing anything one can see.
python tools/web.py            -> local/web/<version>/*.bin ; then: cd worker && npx wrangler deploy
The version is made from the content, so browsers can keep the files for ever. The script writes it into site/index.html; the version the page used before stays
in local/web until next time, so pages that are open keep working.

Clouds: light, colour and size are kept exactly. The place is rounded to about a quarter of the cloud's own size (so it moves by an eighth at most). What makes it small:
 - clouds of the same kind and size lie together, sorted along a curve through space, and only the step to the next one is stored
 - the second colour is stored as the difference from the first, compared with the neighbour's
 - the order that lets the page draw a fair share of a block (build/order.py) is not stored; the page makes it again, with new random numbers
File: gzip of [u32 length of the header][header, json][one byte a cloud: length of the step][columns, class by class][the bits of the steps]"""
import base64, glob, gzip, hashlib, json, os, re, shutil, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC = ROOT + "/site/data/"; OUT = ROOT + "/local/web/"
M = json.loads(open(SRC + "meta.js").read()[len("window.CRAB="):].rstrip(";\n")); BL = M["BL"]; size = M["SZ0"] * 2 ** (np.arange(256) / 255 * M["SZR"])
raw = lambda n: np.frombuffer(base64.b64decode(open(SRC + n + ".js").read().split("'")[3]), "u1")
def bits(a): c = np.bincount(a, minlength=256); c = c[c > 0] / len(a); return float(-(c * np.log2(c)).sum())
def curve(q, B):                                                                         # x, y and z bits in turn: neighbours in space become neighbours in the list
    c = np.zeros(len(q), "i8")
    for i in range(B):
        for a in range(3): c |= (q[:, a] >> i & 1) << (3 * i + a)
    return c
def clouds(name, blocks, level):
    b = raw(name).reshape(-1, 10); p = np.ascontiguousarray(b[:, :6]).view("<u2").astype("i8"); z = b[:, 6].copy(); L = b[:, 7:10]; low = M["LV"][level] * .47
    if low: z = np.maximum(z, np.nonzero(size <= low)[0].max(initial=0)).astype("u1")      # the page never draws a merged cloud smaller than this
    mask = ((L > 0) * [4, 2, 1]).sum(1); own = len(np.unique(z)) <= 8; blk = np.empty(len(b), "i4")
    for i, q in enumerate(blocks): blk[q[1]:q[1] + q[2]] = i
    head = {"c": [], "n": []}; sym, cols, val, num = [], [], [], []
    for m in np.unique(mask[mask > 0]):
        for s in (np.unique(z[mask == m]) if own else [-1]):
            k = np.nonzero((mask == m) & ((z == s) | (s < 0)))[0]; B = int(np.clip(np.ceil(np.log2(BL / (.27 * size[z[k].min()]))), 8, 13)); A = min(B, 10); e = B - A
            q = p[k] >> (16 - B); c = curve(q >> e, A); o = np.lexsort((c, blk[k])); k, q, c = k[o], q[o], c[o]; new = np.r_[True, blk[k][1:] != blk[k][:-1]]; d = np.where(new, c, c - np.r_[0, c[:-1]]) + 1
            n = np.frexp(d.astype("f8"))[1] - 1; sym.append(n.astype("u1")); r = q & ((1 << e) - 1); val.append(((d - (1 << n)) << (3 * e)) | r[:, 0] | r[:, 1] << e | r[:, 2] << 2 * e); num.append(n + 3 * e)
            J = [j for j in range(3) if m & (4 >> j)]; first = L[k, J[0]]; how = []
            for j in J + ([3] if s < 0 else []):
                x = z[k] if j == 3 else L[k, j]; step = lambda v: (v - np.r_[np.uint8(0), v[:-1]]).astype("u1"); T = [x, step(x)] + ([(x - first).astype("u1"), step((x - first).astype("u1"))] if j != J[0] else []); w = int(np.argmin([bits(t) for t in T])); how.append([j, w]); cols.append(T[w].tobytes())
            head["c"].append([int(m), int(s), B, how]); head["n"].append(np.bincount(blk[k], minlength=len(blocks)).tolist())
    v, n = np.concatenate(val), np.concatenate(num); at = np.cumsum(n) - n; stream = np.zeros(int(n.sum()), "u1")
    for i in range(int(n.max())): j = np.nonzero(n > i)[0]; stream[at[j] + n[j] - 1 - i] = v[j] >> i & 1
    h = json.dumps(head, separators=(",", ":")).encode(); h += b" " * (-len(h) % 4); return struct.pack("<I", len(h)) + h + np.concatenate(sym).tobytes() + b"".join(cols) + np.packbits(stream).tobytes() + b"\0" * 8
def volume():                                                                            # glow: the difference from the mean of the three neighbours that come before; dust as it is
    v = raw("vol").reshape(256, 256, 256, 2); w = np.pad(v[..., 0].astype("i4"), ((1, 0),) * 3); s = w[:-1, 1:, 1:] + w[1:, :-1, 1:] + w[1:, 1:, :-1]; return ((v[..., 0] - (s * 2 + 3) // 6) & 255).astype("u1").tobytes() + v[..., 1].tobytes()
def one(a):
    os.nice(10); n, blocks, level = a; b = clouds(n, blocks, level) if blocks else volume() if n == "vol" else raw(n).tobytes(); return n, gzip.compress(b, 9, mtime=0)
if __name__ == "__main__":
    t0 = time.time(); J = [(f["name"], f["blocks"], s["level"]) for s in M["sets"] for f in s["files"]] + [(n, None, 0) for n in ("vol", "oi", "stars", "field")]
    with ProcessPoolExecutor(4) as P: files = dict(P.map(one, J))
    v = hashlib.sha256(b"".join(n.encode() + hashlib.sha256(d).digest() for n, d in sorted(files.items()))).hexdigest()[:10]; page = ROOT + "/site/index.html"; h = open(page).read(); was = re.search(r"workers\.dev/([0-9a-f]{10})/", h).group(1)
    for d in glob.glob(OUT + "*/"):
        if os.path.basename(d[:-1]) not in (v, was): shutil.rmtree(d)
    os.makedirs(OUT + v, exist_ok=True)
    for n, d in files.items(): open(OUT + v + "/" + n + ".bin", "wb").write(d)
    open(OUT + "_headers", "w").write("/*\n  Access-Control-Allow-Origin: *\n  Cache-Control: public, max-age=31536000, immutable\n  Content-Type: application/octet-stream\n"); open(page, "w").write(h.replace(was, v)); S = {}
    for n, d in files.items(): k = n.split("_")[0]; S[k] = S.get(k, 0) + len(d) / 1e6
    print("version", v, "(before: %s)" % was, len(files), "files, MB:", {k: round(x, 2) for k, x in S.items()}, "all together %.1f, without the level between (2) %.1f, phones %.1f" % (sum(S.values()), sum(x for k, x in S.items() if "2" not in k), sum(x for k, x in S.items() if k[-1] not in "02")), "%.0fs" % (time.time() - t0))
