"""Download image parts of the Hubble/Webb files: name uri maxbytes(0=all). Resumable, checked by length."""
import os, sys, time, threading, queue, urllib.request
B = "https://mast.stsci.edu/api/v0.1/Download/file?uri="; D = "/work/img/"; os.makedirs(D, exist_ok=True)
H = "mast:HST/product/hst_skycell-p1784x19y11_wfc3_uvis_%s_all_drc.fits"; J = "mast:JWST/product/jw01714-"
L = [("hst_" + f, H % f, 612e6) for f in ("f502n", "f673n", "f547m", "f631n", "f487n", "f763m")]
L += [("jw_f480m", J + "o006_t005_nircam_clear-f480m_i2d.fits", 166e6), ("jw_f2100w", J + "o001_t001_miri_f2100w_i2d.fits", 37e6), ("jw_f1130w", J + "o001_t001_miri_f1130w_i2d.fits", 37e6),
      ("jw_f560w", J + "o001_t001_miri_f560w_i2d.fits", 37e6), ("jw_f1800w", J + "o001_t001_miri_f1800w_i2d.fits", 37e6), ("jw_f162m", J + "o006_t005_nircam_f150w2-f162m_i2d.fits", 1120e6)]
L += [("old_%02d" % i, "mast:HST/product/hst_8222_%02d_wfpc2_pc_f502n_u5d1%02d_drz.fits" % (i, i), 0) for i in range(1, 8)]
CH = 16 << 20
def get(u, a, b): return urllib.request.urlopen(urllib.request.Request(B + u, headers={"Range": "bytes=%d-%d" % (a, b - 1), "User-Agent": "python"}), timeout=60)
q = queue.Queue(); left = {}; lock = threading.Lock(); got = [0]; t0 = time.time(); bad = []
for n, u, m in L:
    if os.path.exists(D + n + ".fits"): print("have", n); continue
    try:
        r = get(u, 0, 10); size = int(r.headers["Content-Range"].split("/")[1])
    except Exception as e: print("MISSING", n, repr(e)[:90], flush=True); bad.append(n); continue
    size = min(size, int(m)) if m else size; fd = os.open(D + n + ".part", os.O_RDWR | os.O_CREAT); os.ftruncate(fd, size)
    c = list(range(0, size, CH)); left[n] = len(c); [q.put((n, u, a, min(size, a + CH), fd)) for a in c]
def work():
    while True:
        try: n, u, a, b, fd = q.get_nowait()
        except queue.Empty: return
        for tr in range(8):
            try:
                d = get(u, a, b).read()
                if len(d) != b - a: raise IOError("short")
                os.pwrite(fd, d, a); got[0] += len(d)
                with lock:
                    left[n] -= 1
                    if not left[n]: os.fsync(fd); os.rename(D + n + ".part", D + n + ".fits"); print(time.strftime("%H:%M:%S"), "ok", n, "%.1f GB total, %.0f MB/s" % (got[0] / 1e9, got[0] / 1e6 / (time.time() - t0)), flush=True)
                break
            except Exception as e: time.sleep(1 + 2 * tr)
        else: bad.append(n); print("FAILED", n, a, flush=True)
T = [threading.Thread(target=work) for _ in range(8)]; [t.start() for t in T]; [t.join() for t in T]
print("IMGDONE" if not bad else "IMGPROBLEM", bad, flush=True)
