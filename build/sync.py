"""Do the oxygen and sulphur pictures lie on top of each other, seen from any angle?  And do the colours from other angles look like the photo's?"""
from clean import *
G = nd.gaussian_filter
def hp(a, k): a = np.arcsinh(a / np.percentile(a[k], 85)); return G(a, .7) - G(a, 6)
for nm in ("n_earth", "b_side", "n_side", "b_diag", "n_diag"):
    A = np.load(W + "look/%s.npy" % nm).astype("f4"); O, S = A[..., 0], A[..., 1]; k = (G(O, 5) > np.percentile(O, 75)) & (G(S, 5) > np.percentile(S, 75)); o, s = hp(O, k), hp(S, k); n = 64; w = np.outer(np.hanning(n), np.hanning(n)); r = []
    for y in range(0, O.shape[0] - n, 32):
        for x in range(0, O.shape[1] - n, 32):
            q = np.s_[y:y + n, x:x + n]
            if k[q].mean() < .7: continue
            a, b = (o[q] - o[q].mean()) * w, (s[q] - s[q].mean()) * w; C = np.fft.fftshift(np.fft.irfft2(np.conj(np.fft.rfft2(a)) * np.fft.rfft2(b))) / np.sqrt((a * a).sum() * (b * b).sum()); Q = C[n // 2 - 8:n // 2 + 9, n // 2 - 8:n // 2 + 9]; j, i = np.unravel_index(np.argmax(Q), Q.shape); r.append((np.hypot(i - 8, j - 8), C[n // 2, n // 2], Q[j, i]))
    r = np.array(r); print("SYNC %-8s %3d patches: overlap of the two gases %.2f (best possible shift %.2f), typical slip %.1f px = %.3f ly" % (nm, len(r), np.median(r[:, 1]), np.median(r[:, 2]), np.median(r[:, 0]), np.median(r[:, 0]) / 60.79), flush=True)
ph = np.asarray(Image.open(W + "look/ref_hst.png").convert("RGB")).astype("f4") / 255
for nm in ("photo", "k_earth", "k_side", "k_diag", "k_above", "h_side"):
    im = ph if nm == "photo" else np.asarray(Image.open(W + "look/%s.png" % nm).convert("RGB")).astype("f4") / 255; st = nd.maximum_filter(im.min(-1) - nd.median_filter(im.min(-1), 9), 7) > .16 if nm == "photo" else np.zeros(im.shape[:2], bool); m = im.max(-1); k = (G(m, 6) > .15) & ~st; e = np.percentile(m[k], (0, 25, 50, 75, 100)); print("TINT %-8s dark to bright:" % nm, [(im[k & (m >= a) & (m <= b)].mean(0) / im[k & (m >= a) & (m <= b)].mean(0).max()).round(2).tolist() for a, b in zip(e[:-1], e[1:])])
print("SYNCDONE")
