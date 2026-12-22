"""Real stars as they would look from the Crab: directions, brightness and colour. Model axes: x west, y north, z towards Earth (light years)."""
import numpy as np, glob, base64, json
D = 2000.; ra0, de0 = np.radians([(5 + 34 / 60 + 32.84 / 3600) * 15, 22 + 48.0 / 3600]); A = []
for f in sorted(glob.glob("gaia_near?.csv")) + ["gaia_sky.csv"]: A.append(np.genfromtxt(f, delimiter=",", skip_header=1, usecols=range(6)))
n = [len(a) for a in A]; a = np.concatenate(A); k = np.isfinite(a[:, :4]).all(1) & (a[:, 2] > 0); a = a[k]; _, i = np.unique(np.round(a[:, :2], 7), axis=0, return_index=True); a = a[i]; ra, de, px, g, bp = np.radians(a[:, 0]), np.radians(a[:, 1]), a[:, 2], a[:, 3], np.where(np.isfinite(a[:, 4]), a[:, 4], .8); d = 1000 / px
u = lambda r, e: np.stack([np.cos(e) * np.cos(r), np.cos(e) * np.sin(r), np.sin(e)], -1)
c = u(ra0, de0); E = np.array([-np.sin(ra0), np.cos(ra0), 0]); N = np.cross(c, E); X = np.stack([-E, N, -c]); p = (u(ra, de) * d[:, None] - c * D) @ X.T          # parsec from the Crab
r = np.linalg.norm(p, axis=1); m = g + 5 * np.log10(r / d); k = (m < 9.6) & (r > 12) & (d < 6000); p, r, m, bp, d = p[k], r[k], m[k], bp[k], d[k]
# colour without the dust between star and Earth: rough, from distance towards this part of the sky; most stars keep what Gaia measured
T = np.clip(5040 / (.5 + .55 * np.clip(bp, -.4, 3.5)), 2600, 28000); o = np.argsort(m); p, r, m, T, d = p[o], r[o], m[o], T[o], d[o]; print("stars", len(m), "from", n, "| brighter than 6 mag:", (m < 6).sum(), "brightest", m[:8].round(1), "distance from the Crab (pc)", r[:8].round(0)); print("magnitudes", np.histogram(m, np.arange(-1, 10.1, 1))[0]); e = p[:, 2] / r; print("towards Earth side %.2f" % (e > 0).mean())
q = np.zeros((len(m), 6), "i2"); q[:, :3] = np.round(p / r[:, None] * 32000); q[:, 3] = np.round(m * 1000); q[:, 4] = np.round(T); q[:, 5] = np.minimum(r, 32000)
open("stars.js", "w").write("window.CRAB_STARS='" + base64.b64encode(q.tobytes()).decode() + "';"); print("size kB", len(q) * 12 // 1000)
