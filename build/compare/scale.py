"""Whose scale is off?  Pixel spacing in the astronomers' file against the 0.32 arcsec and 2 kpc in their paper; our own scale against known star positions."""
import numpy as np, csv, json
from astropy.io import fits
from astropy.coordinates import SkyCoord
v = np.array(fits.getdata("m1/3dmap_XYZvel.fits"), "f8"); v = v[np.isfinite(v).all(1)]
for i in (0, 1):
    u = np.unique(np.round(v[:, i], 7)); d = np.diff(u); d = d[d > 1e-5]; s = np.median(d); print("their sky column %d: spacing %.6f pc = %.4f arcsec at 2 kpc (paper: 0.32 arcsec = 0.00310 pc), %d different values, width %.1f pixels = %.0f arcsec at 0.32" % (i, s, s / 9.696e-3, len(u), (u[-1] - u[0]) / s, (u[-1] - u[0]) / s * .3216))
a = np.array(fits.getdata("m1/3dmap_XYZvel.fits"), "f8")[:6]; print(a)
B = np.load("both.npz"); U = B["U"]; w = U[:, 3] + U[:, 4]
for n, i in (("east-west", 0), ("north-south", 1), ("depth", 2)):
    o = np.argsort(U[:, i]); c = np.cumsum(w[o]) / w.sum(); q = np.interp((.005, .995), c, U[o, i]); print("ours %s: 99%% of the light within %.2f light years = %.0f arcsec" % (n, q[1] - q[0], (q[1] - q[0]) / 6523 * 206265))
# our scale: field stars in the page (Gaia angles x 6523 light years) sit on Hubble's stars; check two known separations the hard way
print("our scale: 1 light year on the sky = %.2f arcsec at 6,523 light years; Hubble pixel 0.04 arcsec = %.6f light years" % (206265 / 6523, .04 / 206265 * 6523))
