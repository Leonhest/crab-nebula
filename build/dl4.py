"""Red cube again, but fetching neighbouring blocks together."""
import os, sys, time, h5py, numpy as np, multiprocessing as mp
from dl3 import R, X0, X1, Y0, Y1, Z0, Z1, OUT, SH
CB = 32 * 65 * 27 * 8; D = None; F = None
def job(a):
    global D, F
    x, y = a
    if D is None: F = R(); D = h5py.File(F, "r", rdcc_nbytes=0)["data"]
    M = np.memmap(OUT, "f4", "r+", shape=SH); o = [(D.id.get_chunk_info_by_coord((x, y, z)).byte_offset, z) for z in range(Z0, Z1, 27)]; o.sort(); i = 0; runs = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and o[j + 1][0] - o[j][0] <= CB * 3: j += 1
        d = F.get(o[i][0], o[j][0] + CB); runs += 1
        for off, z in o[i:j + 1]:
            c = np.frombuffer(d, "<c8", 32 * 65 * 27, off - o[i][0]).reshape(32, 65, 27).real; M[x - X0:x - X0 + 32, y - Y0:y - Y0 + 65, z - Z0:z - Z0 + 27] = c
        i = j + 1
    M.flush(); open("/work/sn3_done/%d_%d" % a, "w").close(); return runs, o[1][0] - o[0][0]
if __name__ == "__main__":
    T = [(x, y) for x in range(X0, X1, 32) for y in range(Y0, Y1, 65) if not os.path.exists("/work/sn3_done/%d_%d" % (x, y))]; t = time.time()
    with mp.Pool(24) as p:
        for i, r in enumerate(p.imap_unordered(job, T)):
            if i < 3 or i % 40 == 0 or i == len(T) - 1: print(time.strftime("%H:%M:%S"), "%d/%d columns, %d requests each, block step %.2f, %.1f MB/s" % (i + 1, len(T), r[0], r[1] / CB, (i + 1) * 16 * CB / 1e6 / (time.time() - t)), flush=True)
    print("SN3DONE", flush=True)
