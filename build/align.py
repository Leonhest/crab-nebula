from lib import *
from PIL import Image
out = {}
def match(im, w, ep, r, gmax=20.):
    s = stars(ep); s = s[s[:, 2] < gmax]; p = np.c_[w.all_world2pix(s[:, :2], 0)] if hasattr(w, "all_world2pix") else w(s)
    sh = np.zeros(2); R = r * 3
    for it in range(3):
        c = [centroid(im, *(q + sh), R) for q in p]; k = [i for i, z in enumerate(c) if z]; m = np.array([c[i][:2] for i in k]); d = m - p[k]; sh = np.median(d, 0); R = r
    e = np.hypot(*(d - sh).T); return s[k], m, sh, float(np.median(e))
h, F = sci("hst_f547m"); wh = WCS(h); s, m, sh, e = match(F, wh, 2024.4, 8); A = Map(wh.all_world2pix(s[:, :2], 0), m, 1)
print("Hubble vs Gaia: %d stars, shift %s px, scatter after fit %.2f px (0.04 arcsec each)" % (A.n, sh.round(2), A.rms)); out["wcs2hst"] = A.d()
sky = lambda s: A(wh.all_world2pix(s[:, :2], 0))
c = sky(np.array([[RA0, DE0]]))[0]; n = sky(np.array([[RA0, DE0 + .01]]))[0] - c; ea = sky(np.array([[RA0 + .01 / np.cos(np.radians(DE0)), DE0]]))[0] - c
out["center"], out["north"], out["east"] = c.tolist(), (n / np.hypot(*n)).tolist(), (ea / np.hypot(*ea)).tolist(); out["pulsar"] = sky(np.array([[(5 + 34 / 60 + 31.95 / 3600) * 15, 22 + 52.2 / 3600]]))[0].tolist()
print("centre", c, "north", n, "east", ea, "pulsar", out["pulsar"], "size", F.shape)
def cam(name, im, w, ep, r, o):
    s, m, sh, e = match(im, w, ep, r); s24 = stars(2024.4); s16 = stars(ep); idx = [int(np.argmin(abs(s16[:, 0] - q[0]) + abs(s16[:, 1] - q[1]))) for q in s]
    M = Map(m, sky(s24[idx]), o); out[name] = M.d(); print("%-9s %d stars, first shift %s px, fit scatter %.2f Hubble px = %.3f arcsec" % (name, M.n, sh.round(1), M.rms, M.rms * .04), flush=True)
Z = np.load(W + "fit_full.npz"); cards = [l for l in open(W + "header.txt", "rb").read().decode("latin1").split("\n") if l[:8].strip() not in ("COMMENT", "HISTORY", "", "END")]
hs = fits.Header(); 
for l in cards:
    try: hs.append(fits.Card.fromstring(l))
    except Exception: pass
hs["NAXIS"] = 2
for k in list(hs):
    if k and (k.endswith("3") and k[:5] in ("CRPIX", "CRVAL", "CDELT", "CTYPE", "CUNIT", "NAXIS")): del hs[k]
cam("sn2", Z["cont"], WCS(hs, naxis=2), 2020.87, 5, 3)
if os.path.exists(W + "sn3_deep.npy"):
    D = np.load(W + "sn3_deep.npy").T.astype("f4"); at = json.load(open(W + "sn3_attrs.json")); h3 = fits.Header()
    import re
    for k, v in at.items():
        if re.match(r"^(CRPIX|CRVAL|CD\d_|CTYPE|CUNIT|CDELT|PC\d|A_|B_|AP_|BP_|RADES|EQUIN|LONPO|LATPO)", k):
            try: h3[k] = float(v)
            except ValueError: h3[k] = v.strip("b'")
    print({k: h3[k] for k in h3 if k[:2] in ("CD", "PC", "CT")}); cam("sn3", D, WCS(h3, naxis=2), 2022.98, 5, 3)
for n, ep in (("jw_f480m", 2022.83), ("jw_f162m", 2022.83), ("jw_f560w", 2023.15), ("jw_f1130w", 2023.15), ("jw_f2100w", 2023.15)):
    if os.path.exists(I + n + ".fits"):
        h, im = sci(n)
        try: cam(n, im, WCS(h), ep, 6 if "f1" not in n[3:5] or n == "jw_f162m" else 5, 1)
        except Exception as e: print(n, "no star fit:", repr(e)[:80]); w = WCS(h); g = np.array([[x, y] for x in range(0, im.shape[1], 300) for y in range(0, im.shape[0], 300)], float); M = Map(g, sky(np.c_[w.all_pix2world(g, 0)]), 2); out[n] = M.d()
json.dump(out, open(W + "align.json", "w"))
os.makedirs(W + "look", exist_ok=True)
for n in ("hst_f502n", "hst_f673n", "hst_f547m", "hst_f763m", "hst_f631n", "hst_f487n", "jw_f480m", "jw_f2100w"):
    if not os.path.exists(I + n + ".fits"): continue
    h, im = sci(n); b = max(1, max(im.shape) // 700); a = np.array(im[:im.shape[0] // b * b, :im.shape[1] // b * b], "f4"); a[a == 0] = np.nan
    a = np.nanmedian(np.nanmedian(a.reshape(a.shape[0] // b, b, -1, b), 3), 1); lo, hi = np.nanpercentile(a, [3, 99.6]); print(n, im.shape, h.get("BUNIT"), "levels", np.nanpercentile(a, [1, 25, 50, 75, 99]).round(4).tolist())
    Image.fromarray((255 * np.clip(np.arcsinh(6 * np.clip(np.nan_to_num((a - lo) / (hi - lo)), 0, 1.2)) / np.arcsinh(6), 0, 1)).astype("u1")[::-1]).save(W + "look/" + n + ".png")
print("ALIGNDONE")
