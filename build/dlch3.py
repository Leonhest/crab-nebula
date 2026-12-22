"""Red cube for the chimney: only the blocks above the part already fetched (rows 1755-1950, columns around the chimney), from the open CFHT archive."""
import numpy as np, sys, time
src = open("/work/dl3.py").read().split("D = None\ndef job")[0]; exec(src)
from concurrent.futures import ThreadPoolExecutor
I = {tuple(q[:3]): q[3] for q in np.load("/work/sn3_index.npy").tolist()}; print("index", len(I), flush=True)
CB = 32 * 65 * 27 * 8; X = range(1024, 1120, 32); Y = range(1755, 2015, 65); Z = range(216, 648, 27); M = np.zeros((len(X) * 32, len(Y) * 65, len(Z) * 27), "f4"); r = R(); t = time.time(); J = [(a, b, c) for a in range(len(X)) for b in range(len(Y)) for c in range(len(Z))]
def one(j):
    a, b, c = j; off = I[(X[a], Y[b], Z[c])]; d = R().get(off, off + CB); M[a * 32:a * 32 + 32, b * 65:b * 65 + 65, c * 27:c * 27 + 27] = np.frombuffer(d, "<c8", 32 * 65 * 27).reshape(32, 65, 27).real; return len(d)
if len(sys.argv) > 1:      # test: does the index give the same numbers as what we already have?
    O = np.memmap("/work/sn3_xyz.f4", "f4", "r", shape=(1440, 1430, 432)); off = I[(704, 1690, 324)]; d = np.frombuffer(R().get(off, off + CB), "<c8", 32 * 65 * 27).reshape(32, 65, 27).real; k = O[704 - 352:704 - 352 + 32, 1690 - 325:1690 - 325 + 65, 324 - 216:324 - 216 + 27]; print("index check, same numbers:", np.array_equal(d.astype("f4"), k), flush=True)
with ThreadPoolExecutor(24) as p: n = sum(p.map(one, J))
np.savez("/work/sn3_top3.npz", M=M, box=[X[0], Y[0], Z[0]]); print("fetched %d blocks, %.0f MB in %.0f s; empty share %.3f" % (len(J), n / 1e6, time.time() - t, (M == 0).mean())); print("DLCH DONE")
