"""Does the 3D gas, seen from Earth, give Hubble's picture back?"""
from clean import *
LY = .04 / 206264.806 * 6523.; c0 = EC - [CX, CY]
def load(k): return np.memmap(OUT + "sp_%s.f4" % k, "f4", "r").reshape(-1, 7)
res = {}
for k, col, cube in (("o", 4, "o_low"), ("s", 6, "s_low")):
    P = load(k); L = np.load(OUT + cube + ".npy", mmap_mode="r"); H = np.load(OUT + k + ".npy", mmap_mode="r"); q = 4; x = (P[:, 0] / LY + c0[0]) / q; y = (P[:, 1] / LY + c0[1]) / q; ok = (x > 0) & (y > 0) & (x < NX // q) & (y < NY // q)
    a = np.bincount(y[ok].astype(int) * (NX // q) + x[ok].astype(int), P[ok, col], NX // q * (NY // q)).reshape(NY // q, NX // q) / (16 * (.04 / .3163) ** 2); h = np.array(H).reshape(NY // q, q, NX // q, q).mean((1, 3)); l = np.array(L[::q, ::q])
    print(k, "clouds", len(P), "| light: 3D %.4g, Hubble %.4g, cube %.4g" % (a.sum(), h.sum(), l.sum())); m = l > np.percentile(l, 50)
    for s in (1, 3): u, v = nd.gaussian_filter(a.astype("f4"), s), nd.gaussian_filter(h, s); print("   agreement at %.1f arcsec: %.4f, ratio in the bright half %.3f" % (s * .16 * 2.35, np.corrcoef(u[m], v[m])[0, 1], u[m].sum() / v[m].sum()))
    d = P[:, 2]; print("   depth 1-50-99%%: %s, size steps %s" % (np.percentile(d[::50], [1, 50, 99]).round(2), np.unique((P[::1000, 3] / LY).round(1), return_counts=True))); res[k] = a
rg = np.stack([res["s"][::-1] * 2.2, res["o"][::-1], res["o"][::-1]], -1); Image.fromarray((255 * np.clip(np.arcsinh(8 * rg / np.percentile(rg, 99.7)) / np.arcsinh(8), 0, 1)).astype("u1")).resize((1250, 1080)).save(W + "look/e_front.png")
P = np.concatenate([load("o")[::3], load("s")[::3]]); q = 170; y = ((P[:, 1] + 5.6) * q).astype(int); z = ((P[:, 2] + 6) * q).astype(int); ok = (y >= 0) & (y < 1900) & (z >= 0) & (z < 2040); i = y[ok] * 2040 + z[ok]
rg = np.stack([np.bincount(i, P[ok, 6] * 2.2, 1900 * 2040), np.bincount(i, P[ok, 4], 1900 * 2040), np.bincount(i, P[ok, 4], 1900 * 2040)], -1).reshape(1900, 2040, 3)[::-1]; Image.fromarray((255 * np.clip(np.arcsinh(8 * rg / np.percentile(rg, 99.5)) / np.arcsinh(8), 0, 1)).astype("u1")).resize((1360, 1267), Image.LANCZOS).save(W + "look/e_side.png"); print("EARTHDONE")
