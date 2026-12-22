"""Pack the page's data files for the web: gzip, clouds stored column by column because that packs better.
python tools/web.py            -> local/web/<version>/*.bin ; then: cd worker && npx wrangler deploy
The version is made from the content, so browsers can keep the files for ever. It must be the one in site/index.html (the script writes it there)."""
import base64, glob, gzip, hashlib, os, re, shutil
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC = ROOT + "/site/data/"; OUT = ROOT + "/local/web/"; files = {}
for p in sorted(glob.glob(SRC + "*.js")):
    n = os.path.basename(p)[:-3]
    if n == "meta": continue
    b = base64.b64decode(open(p).read().split("'")[3])
    if re.match(r"(gas|glow)\d_", n): b = np.frombuffer(b, "u1").reshape(-1, 10).T.tobytes()
    files[n] = gzip.compress(b, 7, mtime=0)
v = hashlib.sha256(b"".join(n.encode() + hashlib.sha256(d).digest() for n, d in files.items())).hexdigest()[:10]; shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT + v)
for n, d in files.items(): open(OUT + v + "/" + n + ".bin", "wb").write(d)
open(OUT + "_headers", "w").write("/*\n  Access-Control-Allow-Origin: *\n  Cache-Control: public, max-age=31536000, immutable\n  Content-Type: application/octet-stream\n")
h = open(ROOT + "/site/index.html").read(); h2 = re.sub(r'(workers\.dev/)[0-9a-f]{10}/', r'\g<1>%s/' % v, h); assert v in h2, "no data address in the page"; open(ROOT + "/site/index.html", "w").write(h2)
print("version", v, len(files), "files, %.0f MB, largest %.1f MB" % (sum(map(len, files.values())) / 1e6, max(map(len, files.values())) / 1e6))
