"""Read only the blocks of the red cube (SN3) that cover the nebula and the filter range."""
import io, os, sys, time, json, urllib.request, multiprocessing as mp
import numpy as np, h5py
U = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/2826976z.hdf5"; N = 29522468688
X0, X1, Y0, Y1, Z0, Z1 = 352, 1792, 325, 1755, 216, 648          # aligned to blocks of 32, 65, 27
OUT = "/work/sn3_xyz.f4"; SH = (X1 - X0, Y1 - Y0, Z1 - Z0); BL = 1 << 18
class R(io.RawIOBase):
    def __init__(s): s.p = 0; s.c = {}; s.u = U
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else N + o; return s.p
    def get(s, a, b):
        for t in range(9):
            try:
                r = urllib.request.urlopen(urllib.request.Request(s.u, headers={"Range": "bytes=%d-%d" % (a, b - 1)}), timeout=30); d = r.read()
                if len(d) == b - a: s.u = r.url; return d
            except Exception: s.u = U; time.sleep(.5 + t)
        raise IOError("gave up at %d" % a)
    def readinto(s, b):
        n = min(len(b), N - s.p)
        if n > 100000: b[:n] = s.get(s.p, s.p + n)                # a data block: fetch exactly
        else:
            o = 0
            while o < n:
                k = (s.p + o) // BL
                if k not in s.c: s.c[k] = s.get(k * BL, min(N, (k + 1) * BL))
                d = s.c[k][s.p + o - k * BL:][:n - o]; b[o:o + len(d)] = d; o += len(d)
        s.p += n; return n
D = None
def job(x):
    global D
    if D is None: D = h5py.File(R(), "r", rdcc_nbytes=0)["data"]
    M = np.memmap(OUT, "f4", "r+", shape=SH)
    for y in range(Y0, Y1, 65):
        for z in range(Z0, Z1, 27): M[x - X0:x - X0 + 32, y - Y0:y - Y0 + 65, z - Z0:z - Z0 + 27] = D[x:x + 32, y:y + 65, z:z + 27].real
    M.flush(); open("/work/sn3_done/%d" % x, "w").close(); return x
if __name__ == "__main__":
    os.makedirs("/work/sn3_done", exist_ok=True)
    if not os.path.exists(OUT): f = open(OUT, "wb"); f.truncate(int(np.prod(SH)) * 4); f.close()
    h = h5py.File(R(), "r"); json.dump({k: str(v) for k, v in h.attrs.items()}, open("/work/sn3_attrs.json", "w")); np.save("/work/sn3_deep.npy", h["deep_frame"][()])
    print("header read", flush=True); T = [x for x in range(X0, X1, 32) if not os.path.exists("/work/sn3_done/%d" % x)]; t = time.time()
    with mp.Pool(15) as p:
        for i, x in enumerate(p.imap_unordered(job, T)): print(time.strftime("%H:%M:%S"), "%d/%d strips, %.0f MB/s" % (i + 1, len(T), (i + 1) * 22 * 16 * .44928 / (time.time() - t)), flush=True)
    print("SN3DONE", flush=True)
