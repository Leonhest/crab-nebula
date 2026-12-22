"""Turn the packed files into small script files the page can load from disk."""
import time, json, base64, os, glob, sys, csv, math
LIVE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/site/data"; D = LIVE + "_new/"; M = json.load(open("out/meta.json")); os.makedirs(D, exist_ok=True)
for f in glob.glob(D + "*.js"): os.remove(f)
sets = []; LIM = 700000
for kind in ("gas", "glow"):
    for l in (0, 2, 3, 4):
        src = open("out/%s%d.bin" % (kind, l), "rb"); size = os.path.getsize(src.name); B = [b[2:] for b in M["blocks"] if b[0] == kind and b[1] == l]; assert size == 10 * sum(b[2] for b in B), (kind, l)
        files = []; cur = []; n = 0
        for b in B + [None]:
            if b is None or (n and n + b[2] > LIM):
                i = len(files); s = cur[0][1]; name = "%s%d_%02d" % (kind, l, i); open(D + name + ".js", "w").write("CRAB_ON('%s','%s')" % (name, (src.seek(s * 10), base64.b64encode(src.read(n * 10)).decode())[1])); time.sleep(.15); files.append(dict(name=name, n=n, blocks=[[c[0], c[1] - s, c[2]] for c in cur])); cur = []; n = 0
            if b: cur.append(b); n += b[2]
        sets.append(dict(kind=kind, level=l, files=files)); print(kind, l, len(files), "files", sum(f["n"] for f in files))
open(D + "vol.js", "w").write("CRAB_ON('vol','%s')" % base64.b64encode(open("out/vol.bin", "rb").read()).decode()); open(D + "oi.js", "w").write("CRAB_ON('oi','%s')" % base64.b64encode(open("out/oi.bin", "rb").read()).decode()); open(D + "stars.js", "w").write("CRAB_ON('stars','%s')" % open("stars.js").read().split("'")[1])
import struct
ra0, de0 = (5 + 34 / 60 + 32.84 / 3600) * 15, 22 + 48.0 / 3600; o = b""; n = 0
for r in csv.DictReader(open("gaia_field.csv")):
    try: x = -(float(r["ra"]) - ra0) * math.cos(math.radians(float(r["dec"]))); y = float(r["dec"]) - de0; g = float(r["g"]); c = float(r["bp_rp"] or .9)
    except ValueError: continue
    if abs(float(r["ra"]) - 83.63304) < .0006 and abs(float(r["dec"]) - 22.01449) < .0006: continue        # the pulsar itself is drawn separately
    o += struct.pack("<4f", math.radians(x) * 6523, math.radians(y) * 6523, g, 5040 / (.5 + .55 * max(-.4, min(3.5, c)))); n += 1
open(D + "field.js", "w").write("CRAB_ON('field','%s')" % base64.b64encode(o).decode()); m = {k: M[k] for k in ("HB", "LO", "BL", "NB", "SZ0", "SZR", "F0", "FR", "LV", "gm", "dm", "vx", "pulsar")}; m["sets"] = sets; m["col"] = json.load(open("colour.json")); m["n"] = sum(f["n"] for f in sets[0]["files"]); open(D + "meta.js", "w").write("window.CRAB=" + json.dumps(m, separators=(",", ":")) + ";"); print("field stars", n, "total MB", sum(os.path.getsize(f) for f in glob.glob(D + "*")) // 1000000)
import shutil
if os.environ.get('HOLD'): print('ready, not swapped in'); sys.exit()
if os.path.exists(LIVE): os.rename(LIVE, LIVE + "_old")
os.rename(D[:-1], LIVE); shutil.rmtree(LIVE + "_old", ignore_errors=True); print("swapped in")
