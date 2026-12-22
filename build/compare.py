"""Our view from Earth against real photos the way they were published. The VLT photo was never used to build the model."""
from clean import *
from scipy.optimize import minimize
from scipy.stats import spearmanr
sc = 2 * 16.5 * np.tan(np.radians(21)) / 770 / 6523 * 206264.806                      # arcsec per pixel in our picture
def soft(a, s): return nd.gaussian_filter(nd.median_filter(a, 9), s)
def lum(p): return np.asarray(Image.open(W + p).convert("RGB")).astype("f4").mean(-1)
res = {}
for ph, guess in (("vlt.jpg", 6.8 * 60 / 1280), ("hst.jpg", 6.0 * 60 / 1280)):
    P = soft(lum(ph), 3)
    for ours in ("e_cam", "e_gas"):
        A = np.asarray(Image.open(W + "look/%s.png" % ours).convert("RGB")).astype("f4").mean(-1); A = soft(A, 2); h, w = A.shape; ys, xs = np.mgrid[0:h:3, 0:w:3]; a = A[::3, ::3]
        def warp(p, im):
            k = sc / (guess * p[0]); c, s = np.cos(p[1]), np.sin(p[1]); X, Y = xs - w / 2, ys - h / 2; return nd.map_coordinates(im, [(s * X + c * Y) * k + P.shape[0] / 2 + p[3], (c * X - s * Y) * k + P.shape[1] / 2 + p[2]], order=1, cval=np.nan)
        def cost(p):
            b = warp(p, P); m = np.isfinite(b); return -np.corrcoef(a[m], b[m])[0, 1]
        best = min((minimize(cost, [f, r, dx, dy], method="Nelder-Mead", options=dict(initial_simplex=np.array([[f, r, dx, dy]] + [[f + (i == 0) * .06, r + (i == 1) * .08, dx + (i == 2) * 60, dy + (i == 3) * 60] for i in range(4)]), maxiter=400)) for f in (.92, 1.05) for r in (-.12, .12) for dx in (-60, 60) for dy in (-60, 60)), key=lambda q: q.fun)
        b = warp(best.x, P); m = np.isfinite(b); print(ph, ours, "agreement %.3f  rank %.3f" % (-best.fun, spearmanr(a[m], b[m])[0]), "scale %.3f turn %.1f deg shift %.0f %.0f" % (best.x[0], np.degrees(best.x[1]), best.x[2], best.x[3]), flush=True); res[ph, ours] = best.x
    x = res[ph, "e_cam"]; raw = np.asarray(Image.open(W + ph).convert("RGB")).astype("f4"); xs0, ys0 = xs, ys; ys, xs = np.mgrid[0:h, 0:w]; o = np.stack([warp(x, raw[..., c]) for c in range(3)], -1); xs, ys = xs0, ys0; Image.fromarray(np.nan_to_num(o).clip(0, 255).astype("u1")).save(W + "look/ref_%s.png" % ph[:3])
print("COMPARED")
