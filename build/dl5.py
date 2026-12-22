"""Red cube: read the block index once in parallel, then fetch only the needed blocks, joining neighbours."""
import os, sys, time, struct, json, threading, queue, urllib.request, http.client
import numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dl3.py")).read().split("D = None\ndef job")[0]; exec(src)
from concurrent.futures import ThreadPoolExecutor
CB = 32 * 65 * 27 * 8; t0 = time.time(); root = []
class S(R):
    def readinto(s, b):
        p = s.p; n = super().readinto(b); d = bytes(b[:8])
        if d[:4] == b"TREE" and d[4] == 1: root.append((d[5], p))
        return n
D = h5py.File(S(), "r", rdcc_nbytes=0)["data"]
class Stop(Exception): pass
def first():
    try: D[0, 0, 0]
    except Exception: pass
first(); lev, addr = max(root); print("index root level %d at %d, %.0fs" % (lev, addr, time.time() - t0), flush=True)
loc = threading.local()
def fetch(a, b):
    if not hasattr(loc, "r"): loc.r = R()
    return loc.r.get(a, b)
def node(a):
    d = fetch(a, a + 3136); assert d[:4] == b"TREE", d[:8]; n = struct.unpack("<H", d[6:8])[0]; o = []
    for i in range(n):
        k = 24 + i * 48; x, y, z = struct.unpack("<3Q", d[k + 8:k + 32]); o.append((x, y, z, struct.unpack("<Q", d[k + 40:k + 48])[0]))
    return d[5], o
if os.path.exists("/work/sn3_index.npy"): ch = np.load("/work/sn3_index.npy")
else:
    P = ThreadPoolExecutor(40); cur = [addr]; ch = []
    while cur:
        nx = []
        for l, o in P.map(node, cur):
            if l: nx += [q[3] for q in o]
            else: ch += o
        print("index: %d nodes read, %d blocks known, %.0fs" % (len(cur), len(ch), time.time() - t0), flush=True); cur = nx
    ch = np.array(ch, "i8"); np.save("/work/sn3_index.npy", ch)
k = (ch[:, 0] >= X0) & (ch[:, 0] < X1) & (ch[:, 1] >= Y0) & (ch[:, 1] < Y1) & (ch[:, 2] >= Z0) & (ch[:, 2] < Z1); c = ch[k]; c = c[np.argsort(c[:, 3])]
print("blocks in file", len(ch), "needed", len(c), "expected", (X1 - X0) // 32 * ((Y1 - Y0) // 65) * ((Z1 - Z0) // 27), flush=True)
runs = []; i = 0
while i < len(c):
    j = i
    while j + 1 < len(c) and c[j + 1, 3] - c[j, 3] <= CB * 2 and c[j + 1, 3] - c[i, 3] < 16e6: j += 1
    runs.append((i, j)); i = j + 1
tot = sum(c[j, 3] + CB - c[i, 3] for i, j in runs); print("%d requests, %.1f GB" % (len(runs), tot / 1e9), flush=True)
if not os.path.exists(OUT): f = open(OUT, "wb"); f.truncate(int(np.prod(SH)) * 4); f.close()
M = np.memmap(OUT, "f4", "r+", shape=SH); got = [0, 0]; t1 = time.time()
def pull(r):
    i, j = r; a = c[i, 3]; d = fetch(int(a), int(c[j, 3] + CB))
    for x, y, z, o in c[i:j + 1]: M[x - X0:x - X0 + 32, y - Y0:y - Y0 + 65, z - Z0:z - Z0 + 27] = np.frombuffer(d, "<c8", CB // 8, int(o - a)).reshape(32, 65, 27).real
    got[0] += len(d); got[1] += 1
with ThreadPoolExecutor(24) as P:
    F = [P.submit(pull, r) for r in runs]
    while not all(f.done() for f in F): time.sleep(8); print(time.strftime("%H:%M:%S"), "%d/%d requests, %.2f GB, %.0f MB/s" % (got[1], len(runs), got[0] / 1e9, got[0] / 1e6 / (time.time() - t1)), flush=True)
    [f.result() for f in F]
M.flush(); print("SN3DONE", flush=True)
