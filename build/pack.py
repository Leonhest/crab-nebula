"""Pack all clouds for the viewer: 5 detail levels, split into blocks of space.  Record: x,y,z (u16 inside block), size, oxygen, red, sulphur (u8, logarithmic)."""
from clean import *
import multiprocessing as mp, shutil
N = 256; HB = 6.6; VX = 2 * HB / N; BL = 1.65; NB = 12; LO = 9.9; t = time.time(); DST = W + "out/"; shutil.rmtree(DST, ignore_errors=True); os.makedirs(DST)
SZ0, SZR = 4e-4, 9.; F0, FR = 1e-20, 6.5                                                  # size = SZ0*2^(b/255*SZR) ; light = F0*10^((b-1)/254*FR), 0 = none
LV = [0, .0065, .013, .027, .06]                                                          # merging distance of each level in light years
def enc(P, lo):
    r = np.zeros(len(P), np.dtype([("p", "<u2", 3), ("s", "u1"), ("f", "u1", 3)])); r["p"] = np.clip((P[:, :3] - lo) / BL * 65535, 0, 65535); r["s"] = np.clip(np.round(np.log2(np.maximum(P[:, 3], SZ0) / SZ0) / SZR * 255), 0, 255); f = P[:, 4:7]; r["f"] = np.where(f < F0 / 2, 0, np.clip(np.round(np.log10(np.maximum(f, F0) / F0) / FR * 254) + 1, 1, 255)); return r.tobytes()
def merge(P, d):
    """Join clouds closer than d, keeping their light, centre and spread."""
    i = np.floor((P[:, :3] + 7) / d).astype("i8"); k = (i[:, 2] * 40000 + i[:, 1]) * 40000 + i[:, 0]; o = np.argsort(k, kind="stable"); k = k[o]; s = np.r_[0, np.nonzero(np.diff(k))[0] + 1]; P = P[o].astype("f8"); w = P[:, 4] + P[:, 5] * .5 + P[:, 6] * .3 + 1e-30; red = lambda a: np.add.reduceat(a, s, axis=0); W_ = red(w); c = red(P[:, :3] * w[:, None]) / W_[:, None]; v = red((P[:, :3] ** 2).sum(1) * w) / W_ - (c ** 2).sum(1); sg = red(P[:, 3] ** 2 * w) / W_
    return np.c_[c, np.sqrt(sg + np.maximum(v, 0) / 3), red(P[:, 4:7])].astype("f4")
def block(b):
    P = DATA[ST[b]:ST[b + 1]]; k = BK[b]; lo = np.array([k % NB, k // NB % NB, k // NB // NB]) * BL - LO; out = []; Q = P
    for l, d in enumerate(LV): Q = Q if l == 0 else merge(Q, d); out.append((len(Q), enc(Q, lo)))
    return b, out
if __name__ == "__main__":
    sup = np.load(OUT + "support.npy"); fr = np.load(OUT + "front.npy"); L = []; info = dict(kinds={})
    for kind, key in enumerate(("o", "s", "g", "c")):
        P = np.array(np.memmap(OUT + "sp_%s.f4" % key, "f4", "r").reshape(-1, 5 if key == "g" else 7))
        if key == "g": P = np.c_[P, np.zeros((len(P), 2), "f4")]
        ok = (abs(P[:, :3]) < (LO if key == "c" else HB) - .001).all(1); i = np.clip(((P[:, :3] + HB) / VX).astype(int), 0, N - 1)
        if key in "os": ok &= sup[i[:, 2] // 2, i[:, 1] // 2, i[:, 0] // 2]; P[:, 4:7] *= np.exp(fr[i[:, 2], i[:, 1], i[:, 0]])[:, None]
        r = np.hypot(P[:, 0], P[:, 1]); P = P[ok]; info["kinds"][key] = [len(P), P[:, 4:7].sum(0).tolist()]; print(key, len(P), "light range 1-99.9%", np.percentile(P[::50, 4:7].max(1), [1, 50, 99.9]), flush=True); L.append((kind, P))
    # gas (oxygen + sulphur together) and glow stay separate
    files = []; meta = []
    for name, DATA in (("gas", np.concatenate([L[0][1], L[1][1], L[3][1]])), ("glow", L[2][1])):
        i = np.minimum(((DATA[:, :3] + LO) / BL).astype(int), NB - 1); k = (i[:, 2] * NB + i[:, 1]) * NB + i[:, 0]; o = np.argsort(k, kind="stable"); DATA = DATA[o]; k = k[o]; ST = np.r_[0, np.nonzero(np.diff(k))[0] + 1, len(k)]; BK = k[ST[:-1]]
        with mp.Pool(6) as p: R = p.map(block, range(len(BK)), chunksize=1)
        for l in range(len(LV)):
            f = open(DST + "%s%d.bin" % (name, l), "wb"); pos = 0
            for b, out in R: meta.append([name, l, int(BK[b]), pos, out[l][0]]); f.write(out[l][1]); pos += out[l][0]
            f.close(); print(name, "level", l, "clouds", pos, "%.0f MB" % (pos * 10 / 1e6), "%.0fs" % (time.time() - t), flush=True)
    g, d = np.load(OUT + "vol_glow.npy"), np.load(OUT + "vol_dust.npy"); gm, dm = float(np.percentile(g[g > 0], 99.999)), float(np.percentile(d[d > 0], 99.99)); R_ = np.random.default_rng(1); q = lambda a, m, p: np.clip(np.floor((np.clip(a / m, 0, 1) ** p) * 255 + R_.random(a.shape)), 0, 255).astype("u1"); np.stack([q(g, gm, 1 / 3), q(d, dm, .5)], -1).tofile(DST + "vol.bin")
    json.dump(dict(HB=HB, LO=LO, BL=BL, NB=NB, SZ0=SZ0, SZR=SZR, F0=F0, FR=FR, LV=LV, gm=gm, dm=dm, vx=VX, blocks=meta, pulsar=[float((al["pulsar"][0] - EC[0]) * .04 / 206264.806 * 6523), float((al["pulsar"][1] - EC[1]) * .04 / 206264.806 * 6523), 0.], info=info), open(DST + "meta.json", "w")); print("PACKDONE %.0fs" % (time.time() - t))
