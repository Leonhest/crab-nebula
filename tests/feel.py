"""What do a hand on the mouse and the picture do together?  python feel.py <page>
For drags in several places: how far does gas at the front, middle and back, and the stars, move for each pixel the hand moves (1 = stuck to the cursor, minus = the other way), and how late."""
import asyncio, json, sys, subprocess, os, time, shutil, aiohttp
PAGE = "file://" + os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/site/" + sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); PORT = 9391; W, H = 1100, 720
async def main():
    prof = HERE + "/prof_feel"; ch = subprocess.Popen(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--user-data-dir=" + prof, "--no-first-run", "--hide-scrollbars", "--use-angle=metal", "--remote-debugging-port=%d" % PORT, "--window-size=%d,%d" % (W, H), "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(60):
                try: t = await (await s.get("http://127.0.0.1:%d/json" % PORT)).json(); break
                except Exception: await asyncio.sleep(.2)
            ws = await s.ws_connect([p for p in t if p["type"] == "page"][0]["webSocketDebuggerUrl"], max_msg_size=0); n = 0
            async def call(m, **p):
                nonlocal n; n += 1; i = n; await ws.send_json({"id": i, "method": m, "params": p})
                while True:
                    r = await ws.receive_json()
                    if r.get("id") == i: return r.get("result", r)
            async def js(e): r = await call("Runtime.evaluate", expression=e, returnByValue=True, awaitPromise=True, userGesture=True); return r["result"].get("value", r.get("exceptionDetails"))
            mouse = lambda t, x, y, **k: call("Input.dispatchMouseEvent", type=t, x=x, y=y, **k)
            async def rest():
                for _ in range(120):
                    if await js("crabView.idle()"): return
                    await asyncio.sleep(.1)
            # points along the line through the middle of the screen, at given distances from the eye (stars: very far), in pixels on the screen
            await call("Runtime.enable"); await call("Page.enable"); await call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=2, mobile=False); await call("Page.navigate", url=PAGE); await asyncio.sleep(1.5); await rest()
            await js("""window.__p=(pts)=>{const v=crabView.view(),R=v.R;return pts.map(q=>{const p=q.map((a,i)=>a-v.T[i]),r=[0,1,2].map(i=>R[i]*p[0]+R[3+i]*p[1]+R[6+i]*p[2]),d=v.dist-r[2];return [r[0]*v.foc/d*innerHeight/2,-r[1]*v.foc/d*innerHeight/2,d]})};
              window.__at=(ds)=>{const v=crabView.view(),R=v.R;return ds.map(d=>[0,1,2].map(i=>v.T[i]+R[i*3+2]*(v.dist-d)))}""")
            cam = "(()=>{const v=crabView.view(),c=crabView.cam;return {eye:+Math.hypot(...v.pos).toFixed(2),zoom:+c.zoom.toFixed(2),far:+c.far.toFixed(1),on:crabView.fl.on}})()"
            async def drag(name, dx=60, dy=0):
                c0 = await js(cam); v = await js("crabView.view().dist"); mid = v if v > 14 else max(v, 1); ds = [max(v - 4, .5), v, v + 4, v + 1e5] if v > 7 else [1.5, 3, 6, 1e5]; pts = await js("__at(%s)" % json.dumps(ds)); a = await js("__p(%s)" % json.dumps(pts))
                await mouse("mousePressed", 550, 360, button="left", buttons=1, clickCount=1); t0 = time.time()
                for i in range(1, 11): await mouse("mouseMoved", 550 + dx * i / 10, 360 + dy * i / 10, button="left", buttons=1); await asyncio.sleep(.016)
                b = await js("__p(%s)" % json.dumps(pts)); await asyncio.sleep(1.8); c = await js("__p(%s)" % json.dumps(pts)); await mouse("mouseReleased", 550 + dx, 360 + dy, button="left", clickCount=1); await asyncio.sleep(.2); c1 = await js(cam); k, h = (0, dx) if dx else (1, dy)
                print("%-34s per pixel of the hand: %s | done when the hand stops: %3.0f%% | size of the front changed %.2fx | before %s after %s" % (name, "  ".join("%s %.1f" % (nm, (c[i][k] - a[i][k]) / h) for i, nm in enumerate(("front", "middle", "back", "stars"))), 100 * (b[1][k] - a[1][k] if abs(c[1][k] - a[1][k]) > 5 else b[0][k] - a[0][k]) / ((c[1][k] - a[1][k]) if abs(c[1][k] - a[1][k]) > 5 else (c[0][k] - a[0][k] or 1)), a[0][2] / c[0][2] if a[0][2] < 1e3 else (c0["far"] * c0["zoom"] / a[0][2]) * c1["zoom"] / max(c[0][2], .01), json.dumps(c0), json.dumps(c1)), flush=True)
            await drag("opening view, first drag"); await drag("second drag"); await drag("up and down", 0, 60)
            await js("crabView.set({view:'earth'})"); await rest()
            for _ in range(14): await mouse("mouseWheel", 550, 360, deltaX=0, deltaY=-100); await asyncio.sleep(.06)
            await asyncio.sleep(.7); print("opening view, scrolled in 14 notches:", json.dumps(await js(cam))); await drag("then the first drag"); await drag("then the second drag")
            for z in (12, 8, 6.5, 5, 2): await js("crabView.set({cam:{yaw:0,pitch:0,zoom:%s,far:1,x:0,y:0,z:0}})" % z); await rest(); await drag("%s light years from the middle" % z)
    finally: ch.terminate(); ch.wait(); shutil.rmtree(prof, ignore_errors=True)
asyncio.run(main())
