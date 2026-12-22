"""Turn the page's data files into the model people can download: point clouds (PLY) and volumes (NPY) in light years.
python tools/model.py            -> local/release/crab-nebula-3d.zip"""
import base64, json, os, sys, time, zipfile, io
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC = ROOT + "/site/data/"; OUT = ROOT + "/local/release/"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
raw = lambda n: np.frombuffer(base64.b64decode(open(SRC + n + ".js").read().split("'")[3]), "u1")
M = json.loads(open(SRC + "meta.js").read()[len("window.CRAB="):].rstrip(";\n")); BL, NB, LO, HB = M["BL"], M["NB"], M["LO"], M["HB"]
lut = np.r_[0, 10 ** ((np.arange(1, 256) - 1) / 254 * M["FR"])].astype("f4"); size = (M["SZ0"] * 2 ** (np.arange(256) / 255 * M["SZR"])).astype("f4")
oi = raw("oi").reshape(1024, 1024).astype("f4") / 255                                       # neutral oxygen per sulphur light, for every place on the sky
MIX = np.array([[25.71, .1198, .003243], [4.206, 27.84, 6.124], [.008872, 2.373, 13.42]], "f4")      # Hubble's three pictures (ionised oxygen, sulphur, neutral oxygen) as red, green, blue
def paint(O, S, x, y):
    i = np.clip(((np.stack([x, y]) / 13.2 + .5) * 1024).astype(int), 0, 1023); n = oi[i[1], i[0]]; c = O[:, None] * MIX[0] + S[:, None] * (MIX[1] + (n * n * 8)[:, None] * MIX[2]); m = np.maximum(c.max(1), 1e-9)
    v = np.clip(.16 + .84 * np.log1p(m / 400) / np.log1p(3e6 / 400), 0, 1); return np.clip((c / m[:, None]) ** (1 / 2.2) * v[:, None] * 255 + .5, 0, 255).astype("u1")
def cloud(kind, level):
    F = [f for s in M["sets"] if s["kind"] == kind and s["level"] == level for f in s["files"]]; gas = kind == "gas"
    T = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("radius", "<f4")] + ([("oxygen", "<f4"), ("hydrogen", "<f4"), ("sulphur", "<f4")] if gas else [("light", "<f4")])); out = []
    for f in F:
        b = raw(f["name"]).reshape(-1, 10); p = np.ascontiguousarray(b[:, :6]).view("<u2").astype("f4") * (BL / 65535); r = np.empty(len(b), T)
        for q in f["blocks"]: k = q[0]; p[q[1]:q[1] + q[2]] += np.array([k % NB, k // NB % NB, k // NB // NB], "f4") * BL - LO
        for i, a in enumerate("xyz"): r[a] = p[:, i]
        r["radius"] = size[b[:, 6]]; L = [lut[b[:, 7 + i]] for i in range(3)]
        if gas: r["oxygen"], r["hydrogen"], r["sulphur"] = L; c = paint(L[0], L[2], r["x"], r["y"])
        else: r["light"] = L[0]; c = np.clip(np.array([[.42, .72, 1.]]) * (np.clip(.2 + .8 * np.log1p(L[0]) / np.log1p(L[0].max()), 0, 1))[:, None] * 255, 0, 255).astype("u1")
        r["red"], r["green"], r["blue"] = c.T; out.append(r)
    r = np.concatenate(out); n = {"<f4": "float", "|u1": "uchar"}
    return ("ply\nformat binary_little_endian 1.0\ncomment Crab Nebula in 3D, Leon Hesthaug 2026, CC BY 4.0, space.leonhesthaug.com\ncomment light years from the centre of the explosion: x west, y north, z towards Earth\nelement vertex %d\n%send_header\n" % (len(r), "".join("property %s %s\n" % (n[T[k].str], k) for k in T.names))).encode() + r.tobytes(), len(r), r
README = """THE CRAB NEBULA IN 3D
https://space.leonhesthaug.com

Calculated from public observations by Hubble (2024, 1999-2000), the CFHT telescope on Hawaii (SITELLE, 2020 and 2022) and Gaia.

FILES
gas.ply         {gas:,} clouds of glowing gas, the full model
gas-small.ply   {small:,} merged clouds, for programs that struggle with the full one
glow-wisps.ply  {glow:,} clouds, the fine wisps in the glow in the middle
glow.npy        the smooth part of the glow, 256 x 256 x 256 cells
dust.npy        dust, 256 x 256 x 256 cells

POINT CLOUDS (.ply) open in Blender, MeshLab, CloudCompare and most 3D programs.
x, y, z                      light years from the centre of the explosion: x west, y north, z towards Earth. Look along -z to see it as Hubble does.
red, green, blue             the colours of Hubble's famous photo
radius                       each cloud is a soft ball, brightness exp(-r^2 / (2 radius^2)), in light years
oxygen, hydrogen, sulphur    light sent out in [O III] 5007, H-alpha with [N II], and [S II] 6716+6731. The unit is arbitrary, but the same for all three and for all clouds.
                             Oxygen and sulphur are measured. Hydrogen is estimated from them, with ratios measured in the CFHT spectra.

VOLUMES (.npy) open with numpy.load. Order [z, y, x], from -6.6 to +6.6 light years, each cell 0.0516 light years.
glow     brightness, 1 is the brightest cell
dust     how much light one cell stops (optical depth in visible light)

WHAT IS NOT MEASURED
The distance (6,500 light years) is uncertain by about 15%; width and height follow it, depth does not. The glow's spread in depth is a reconstruction.
Depth detail finer than about 0.05 light years is filled in. The amount of dust is uncertain by about a third.

LICENCE
CC BY 4.0: use it for anything, and credit "Leon Hesthaug, space.leonhesthaug.com". Please also credit the observations:
NASA, ESA and STScI (Hubble programmes 17500 and 8222); NASA, ESA, J. Hester and A. Loll (Hubble photo from 2005, which fills two small gaps);
the Canada-France-Hawaii Telescope and the Canadian Astronomy Data Centre (programmes 20BC02 and 22BQ15); ESA/Gaia/DPAC.
"""
if __name__ == "__main__":
    z = zipfile.ZipFile(OUT + "crab-nebula-3d.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=5); n = {}
    for nm, k, l in (("gas-small.ply", "gas", 3), ("glow-wisps.ply", "glow", 0), ("gas.ply", "gas", 0)):
        d, c, r = cloud(k, l); n[nm] = c; print(nm, c, "clouds, %.0f MB" % (len(d) / 1e6), "x %.1f..%.1f y %.1f..%.1f z %.1f..%.1f" % tuple(f(r[a]) for a in "xyz" for f in (np.min, np.max)), "%.0fs" % (time.time() - t0), flush=True)
        if nm != "gas.ply": open(OUT + nm, "wb").write(d)
        with z.open("crab-nebula-3d/" + nm, "w", force_zip64=True) as f: f.write(d)
    v = raw("vol").reshape(256, 256, 256, 2).astype("f4") / 255
    for nm, a in (("glow.npy", v[..., 0] ** 3), ("dust.npy", v[..., 1] ** 2 * M["dm"])): b = io.BytesIO(); np.save(b, a.astype("f2")); z.writestr("crab-nebula-3d/" + nm, b.getvalue())
    z.writestr("crab-nebula-3d/README.txt", README.format(gas=n["gas.ply"], small=n["gas-small.ply"], glow=n["glow-wisps.ply"])); z.close(); print("zip %.0f MB, %.0fs" % (os.path.getsize(OUT + "crab-nebula-3d.zip") / 1e6, time.time() - t0))
