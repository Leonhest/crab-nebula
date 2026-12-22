import numpy as np
a = np.load("/work/red.npz")["pts"]; r = a[a[:, 11] == 1]; cy, cx = 1016.9, 876.4; d = np.hypot(r[:, 1] - cx, (r[:, 0] - cy)) * .3163
print("red only: all", len(r)); H = lambda q: np.histogram(q[:, 2], np.arange(-2000, 2001, 200))[0].tolist()
print("speeds inside 90 arcsec ", H(r[d < 90])); print("speeds 90-170 arcsec    ", H(r[(d > 90) & (d < 170)])); print("speeds outside 210 arcsec", H(r[d > 210]), "of pixels", None)
o = a[a[:, 11] == 0]; print("oxygen points, inside 90", H(o[np.hypot(o[:, 1] - cx, o[:, 0] - cy) * .3163 < 90])); z = r[(abs(r[:, 2]) < 150)]; print("near zero: median Ha NII S1 S2", np.median(z[:, 5:9], 0), "others", np.median(r[abs(r[:, 2]) > 400][:, 5:9], 0))
print("strength of near-zero ones", np.percentile(z[:, 10], [10, 50, 90]).round(1), "rows", np.histogram(z[:, 0], np.arange(480, 1561, 120))[0], "cols", np.histogram(z[:, 1], np.arange(250, 1521, 127))[0]); print("DONE")
