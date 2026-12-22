import os,sys,time,json,threading,queue,urllib.request
U="https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/2546984p.fits"
P0,P1=344,810; NX,NY=2048,2064; PL=NX*NY*4; OUT="/work/sn2_planes.be32"; ST="/work/dl_state.json"
def get(a,b,t=60):
    r=urllib.request.Request(U,headers={"Range":f"bytes={a}-{b-1}"}); return urllib.request.urlopen(r,timeout=t)
hdr=b""; 
while True:
    a=len(hdr); hdr+=get(a,a+288000).read()
    i=next((k for k in range(0,len(hdr)-79,80) if hdr[k:k+80].rstrip()==b"END"),None)
    if i is not None: break
off=((i+80+2879)//2880)*2880; open("/work/header.txt","wb").write(b"\n".join(hdr[k:k+80] for k in range(0,i+80,80)))
size=off+PL*1126; print("header bytes",off,"expected total",size,"known 19038841920",flush=True)
assert abs(size-19038841920)<2880*2, "size mismatch"
base=off+P0*PL; total=(P1-P0)*PL; CH=32*1024*1024
n=(total+CH-1)//CH; done=set(json.load(open(ST))) if os.path.exists(ST) else set()
fd=os.open(OUT,os.O_RDWR|os.O_CREAT); os.ftruncate(fd,total)
q=queue.Queue(); [q.put(k) for k in range(n) if k not in done]
L=threading.Lock(); t0=time.time(); got=[0]
def work():
    while True:
        try: k=q.get_nowait()
        except queue.Empty: return
        a=k*CH; b=min(total,a+CH)
        for tr in range(8):
            try:
                r=get(base+a,base+b); assert r.status==206; p=a; ts=time.time()
                while p<b:
                    d=r.read(min(1<<20,b-p))
                    if not d: raise IOError("short")
                    os.pwrite(fd,d,p); p+=len(d); got[0]+=len(d)
                    if time.time()-ts>30 and (p-a)/(time.time()-ts)<250e3 and tr<6: raise IOError("slow")
                with L: done.add(k); json.dump(sorted(done),open(ST,"w"))
                break
            except Exception as e: print("retry",k,tr,repr(e)[:80],flush=True); time.sleep(1+tr)
        else: print("FAILED chunk",k,flush=True)
T=[threading.Thread(target=work) for _ in range(8)]; [t.start() for t in T]
while any(t.is_alive() for t in T):
    time.sleep(10); print(f"{time.strftime('%H:%M:%S')} {len(done)}/{n} chunks, {got[0]/1e9:.2f} GB, {got[0]/1e6/(time.time()-t0):.1f} MB/s",flush=True)
os.fsync(fd); print("DONE" if len(done)==n else "INCOMPLETE",len(done),n,flush=True)
