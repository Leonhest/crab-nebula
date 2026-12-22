"""Look at the three cleaned Hubble gas pictures side by side, and find patches without fine detail."""
from clean import *
S = {}
for k in ("o", "s", "oi", "glow2"):
    a = np.load(OUT + k + ".npy", mmap_mode="r"); print("OI %-5s" % k, a.shape, a.dtype, "sum %.3g" % float(np.array(a[::4, ::4]).sum() * 16), json.load(open(OUT + k + ".json")) if os.path.exists(OUT + k + ".json") else "")
    b = np.array(a, "f4").reshape(NY // 8, 8, NX // 8, 8).mean((1, 3)); S[k] = b; f = np.array(a[::1, ::1], "f4"); r = f.reshape(NY // 8, 8, NX // 8, 8); S[k + "_d"] = nd.uniform_filter(r.std((1, 3)), 7)          # fine detail inside 0.3 arcsec squares
    v = np.arcsinh(10 * np.maximum(b, 0) / np.percentile(b, 99.7)) / np.arcsinh(10); Image.fromarray((np.clip(v, 0, 1) * 255).astype("u1")[::-1]).save(W + "look/oi_%s.png" % k)
n = {k: S[k + "_d"] / np.median(S[k + "_d"]) for k in ("o", "s", "oi")}
for k in n:
    m = nd.binary_opening(n[k] < .3, iterations=4); l, c = nd.label(m); ob = nd.find_objects(l); q = sorted([(int((l == i + 1).sum()), ob[i]) for i in range(c)], key=lambda t: -t[0])[:8]; print("SMOOTH", k, [(a, "x %d-%d y %d-%d" % (s[1].start * 8, s[1].stop * 8, s[0].start * 8, s[0].stop * 8)) for a, s in q])
    Image.fromarray((np.clip(n[k] / 3, 0, 1) * 255).astype("u1")[::-1]).save(W + "look/oid_%s.png" % k)
s_, oi, o = S["s"], S["oi"], S["o"]; k = s_ > np.percentile(s_, 80); r = (oi / np.maximum(s_, 1e-30))[k]; print("OI ratio oi/s 5/25/50/75/95%:", np.percentile(r, (5, 25, 50, 75, 95)).round(3).tolist(), "match oi~s %.3f oi~o %.3f" % (np.corrcoef(oi[k], s_[k])[0, 1], np.corrcoef(oi[k], o[k])[0, 1])); B = []
for k, f in (("o", "hst_f502n"), ("s", "hst_f673n"), ("oi", "hst_f631n"), ("glow", "hst_f547m")):
    bad = crop(f)[2].reshape(NY // 8, 8, NX // 8, 8).mean((1, 3)); B.append(bad); core = nd.gaussian_filter(np.maximum(S["o"], 0), 12); neb = core > np.percentile(core, 55); print("GAP %-5s no Hubble data in %.2f%% of the nebula" % (k, 100 * bad[neb].mean())); l, c = nd.label((bad > .5) & neb); z = nd.sum(np.ones_like(l), l, range(1, c + 1)); ob = nd.find_objects(l); print("    biggest", [(int(z[i] * 64), "x %d-%d y %d-%d" % (ob[i][1].start * 8, ob[i][1].stop * 8, ob[i][0].start * 8, ob[i][0].stop * 8)) for i in np.argsort(-z)[:7]], flush=True)
Image.fromarray((np.stack(B[:3], -1) * 255).astype("u1")[::-1]).save(W + "look/oi_gaps.png"); print("OILOOK done")
