"""Drives the new page with real mouse, wheel and keyboard events and checks what happens.  python fly.py <page file> <out prefix>"""
import asyncio, json, sys, base64, subprocess, os, time, shutil, aiohttp
PAGE = "file://" + os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/site/" + sys.argv[1]; pre = sys.argv[2]; HERE = os.path.dirname(os.path.abspath(__file__)); PART = sys.argv[3]; PORT = {"ui": 9378, "move": 9379, "smooth": 9380, "fly": 9381}[PART]; W, H = 1100, 720; bad = []
def ok(n, c, extra=""): print(("ok   " if c else "FAIL ") + n, extra, flush=True); bad.append(n) if not c else None
async def main():
    prof = HERE + "/prof_fly_" + PART; ch = subprocess.Popen(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--user-data-dir=" + prof, "--no-first-run", "--hide-scrollbars", "--use-angle=metal", "--remote-debugging-port=%d" % PORT, "--window-size=%d,%d" % (W, H), "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with aiohttp.ClientSession() as s:
            for _ in range(60):
                try: t = await (await s.get("http://127.0.0.1:%d/json" % PORT)).json(); break
                except Exception: await asyncio.sleep(.2)
            ws = await s.ws_connect([p for p in t if p["type"] == "page"][0]["webSocketDebuggerUrl"], max_msg_size=0); n = 0; errs = []
            async def call(m, **p):
                nonlocal n; n += 1; i = n; await ws.send_json({"id": i, "method": m, "params": p})
                while True:
                    r = await ws.receive_json()
                    if r.get("method") == "Runtime.exceptionThrown": errs.append(r["params"]["exceptionDetails"].get("exception", {}).get("description", "?")[:300])
                    if r.get("id") == i: return r.get("result", r)
            async def js(e): r = await call("Runtime.evaluate", expression=e, returnByValue=True, awaitPromise=True, userGesture=True); return r["result"].get("value", r.get("exceptionDetails", {}).get("text"))
            async def mouse(t, x, y, **k): await call("Input.dispatchMouseEvent", type=t, x=x, y=y, **k)
            async def drag(x0, y0, x1, y1, m=0):
                await mouse("mousePressed", x0, y0, button="left", buttons=1, clickCount=1, modifiers=m)
                for i in range(1, 9): await mouse("mouseMoved", x0 + (x1 - x0) * i / 8, y0 + (y1 - y0) * i / 8, button="left", buttons=1, modifiers=m); await asyncio.sleep(.012)
                await mouse("mouseReleased", x1, y1, button="left", clickCount=1)
            async def click(x, y): await mouse("mouseMoved", x, y); await mouse("mousePressed", x, y, button="left", buttons=1, clickCount=1); await mouse("mouseReleased", x, y, button="left", clickCount=1); await asyncio.sleep(.1)
            async def hit(sel): r = await js("(()=>{const r=document.querySelector(%r).getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]})()" % sel); await click(*r)
            async def key(c, down=True, k=None): await call("Input.dispatchKeyEvent", type="rawKeyDown" if down else "keyUp", code=c, key=k or c[-1].lower(), windowsVirtualKeyCode=ord(c[-1]) if c.startswith("Key") else {"ShiftLeft": 16, "ArrowLeft": 37, "ArrowRight": 39, "Escape": 27, "Space": 32}.get(c, 0))
            async def rest(m=12):
                for _ in range(int(m * 10)):
                    if await js("crabView.idle()"): return True
                    await asyncio.sleep(.1)
                return False
            async def shot(nm): d = await call("Page.captureScreenshot", format="png"); open(pre + nm + ".png", "wb").write(base64.b64decode(d["data"]))
            st = lambda: js("({c:{...crabView.cam},p:crabView.eyeAt(),v:Math.hypot(...crabView.fl.v),on:crabView.fl.on,lock:crabView.fl.lock,gear:crabView.fl.gear,dt:crabView.stats.dt,move:crabView.stats.move})")
            # where does a point 3 light years in front of the middle land on the screen?
            near = lambda q: js("(()=>{const v=crabView.view(),R=v.R,p=%s.map((a,i)=>a-v.T[i]),r=[0,1,2].map(i=>R[i]*p[0]+R[3+i]*p[1]+R[6+i]*p[2]);return [r[0]*v.foc/(v.dist-r[2]),r[1]*v.foc/(v.dist-r[2]),v.dist-r[2]]})()" % json.dumps(q))
            await call("Runtime.enable"); await call("Page.enable"); await call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=2, mobile=False); await call("Page.navigate", url=PAGE); await asyncio.sleep(1.5); ok("loads and comes to rest", await rest(25)); a = await st()
            if PART == 'ui':
                ok("opens on the view from Earth", a["c"]["yaw"] == 0 and a["c"]["pitch"] == 0 and a["c"]["far"] > 300); await shot("start")
                ok("only menu and i visible at the bottom", await js("[...document.querySelectorAll('button')].filter(b=>b.offsetParent!==null||getComputedStyle(b).position==='fixed'&&b.getClientRects().length).map(b=>b.textContent).join()") == "Menu,i"); ok("no brightness, no side/above/inside, no drag text", await js("!document.querySelector('#exp')&&document.querySelectorAll('[data-view]').length===1&&!/Drag to turn|scroll to zoom/i.test(document.querySelector('header').innerText)"))
                await hit("#menu"); ok("menu opens", await js("!panel.hidden&&menu.getAttribute('aria-expanded')==='true'")); await hit("#what"); await asyncio.sleep(.5); await shot("menu"); ok("both panels fit on screen", await js("[panel,real].every(e=>{const r=e.getBoundingClientRect();return r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth})")); await hit("#what")
                for l in ("gas", "camera", "eye", "hubble"): await hit("[data-look=%s]" % l); ok("look " + l, await js("document.querySelectorAll('[data-look][aria-pressed=true]').length===1&&document.querySelector('[data-look=%s]').getAttribute('aria-pressed')==='true'" % l))
                await hit("#bare"); await asyncio.sleep(.6); vis = "['header','#bar','#menu','#what'].map(q=>+getComputedStyle(document.querySelector(q)).opacity>.5&&!document.querySelector(q).hidden)"; ok("hide everything hides it all", await js("document.body.classList.contains('bare')&&%s.every(v=>!v)&&panel.hidden" % vis)); await shot("bare")
                await mouse("mouseMoved", 30, H - 30); await asyncio.sleep(.2); ok("stays hidden while the mouse is still in the corner", await js("document.body.classList.contains('bare')")); await mouse("mouseMoved", 600, 300); await asyncio.sleep(.1); await mouse("mouseMoved", 40, H - 40); await asyncio.sleep(.6); ok("comes back at the bottom left corner", await js("!document.body.classList.contains('bare')"))
                await key("KeyH"); await key("KeyH", False); h1 = await js("document.body.classList.contains('bare')"); await key("KeyH"); await key("KeyH", False); ok("H hides and shows", h1 and not await js("document.body.classList.contains('bare')"))
            if PART == 'move':
                # dragging from Earth: near side must follow the hand
                await js("crabView.set({cam:{yaw:0,pitch:0,zoom:19,far:1,x:0,y:0,z:0}})"); await rest(); q = [0, 0, 3]; b0 = await near(q); await drag(550, 360, 670, 420); await asyncio.sleep(.5); b1 = await near(q); ok("dragging right and down moves the near side right and down", b1[0] > b0[0] and b1[1] < b0[1], "moved %.2f, %.2f" % (b1[0] - b0[0], b1[1] - b0[1])); a = await st(); ok("still turning about the middle from outside", not a["on"] and abs(a["c"]["zoom"] - 19) < 1.5)
                # scroll: glides, passes through, comes out again
                await js("crabView.set({cam:{yaw:0,pitch:0,zoom:19,far:1,x:0,y:0,z:0}})"); zs = []
                for i in range(34): await mouse("mouseWheel", 550, 360, deltaX=0, deltaY=-100); await asyncio.sleep(.09); zs.append((await st())["p"][2])
                await asyncio.sleep(.5); a = await st(); d = [zs[i] - zs[i + 1] for i in range(len(zs) - 1)]; ok("scrolling flies on through the middle", a["p"][2] < -1, "from 19 to %.1f light years" % a["p"][2]); ok("no jumps or stops on the way", min(d) > 0 and max(d) < 3.6, "steps %.2f to %.2f" % (min(d), max(d)))
                for i in range(20): await mouse("mouseWheel", 550, 360, deltaX=0, deltaY=100); await asyncio.sleep(.05)
                await asyncio.sleep(.6); ok("scrolling back out works", (await st())["p"][2] > a["p"][2] + 3)
                await js("crabView.set({view:'earth'})"); await rest(); es = []
                for i in range(12): await mouse("mouseWheel", 550, 360, deltaX=0, deltaY=-100); await asyncio.sleep(.09); q_ = await st(); es.append((q_["c"]["zoom"] * q_["c"]["far"], q_["c"]["far"]))
                await asyncio.sleep(.5); a = await st(); ok("scrolling from the Earth view takes you there", a["c"]["far"] == 1 and a["p"][2] < 6 and all(x[0] > y[0] for x, y in zip(es, es[1:])), "distances " + " ".join("%.3g" % x[0] for x in es)); await asyncio.sleep(.3)
                for nm in ("first", "second"):
                    q0 = await js("(()=>{const v=crabView.view(),R=v.R;return [0,1,2].map(i=>v.T[i]+R[i*3+2]*(v.dist-3))})()"); n0 = await near(q0); await drag(550, 360, 630, 400); n1 = await near(q0); await asyncio.sleep(.5); await shot("in_" + nm); ok("then the %s drag sticks to the hand" % nm, abs((n1[0] - n0[0]) * 360 / 80 - 1) < .12 and abs((n0[1] - n1[1]) * 360 / 40 - 1) < .12, "%.2f and %.2f per pixel" % ((n1[0] - n0[0]) * 360 / 80, (n0[1] - n1[1]) * 360 / 40))
            if PART == 'smooth':
                # keys
                await js("crabView.set({cam:{yaw:0,pitch:0,zoom:9,far:1,x:0,y:0,z:0}})"); await rest(); await key("KeyW"); await asyncio.sleep(.12); v1 = (await st())["v"]; p = []
                for i in range(14): await asyncio.sleep(.1); q_ = await st(); p.append((q_["p"][2], q_["v"], q_["dt"], q_["move"]))
                await shot("flying"); await key("KeyW", False); await asyncio.sleep(.15); v2 = (await st())["v"]; await asyncio.sleep(1.6); v3 = (await st())["v"]; ok("W flies forward, starting and stopping softly", p[-1][0] < 8 and v1 < .8 * max(x[1] for x in p) and p[-1][1] > v2 > 0 and v3 == 0, "speed %.2f, %.2f ... %.2f, %.2f, %.2f" % (v1, p[4][1], p[-1][1], v2, v3)); ok("smooth while flying", sorted(x[2] for x in p[4:])[5] < 24, "ms a picture %s, million clouds %s, bias %.1f" % ([round(x[2]) for x in p], [round(x[3] / 1e6, 1) for x in p], await js("crabView.bias()")) + " budget %.1f" % (await js("crabView.budget()") / 1e6))
            if PART == 'fly':
                await js("crabView.set({cam:{yaw:0,pitch:0,zoom:9,far:1,x:0,y:0,z:0}})"); await rest(); a = await st(); await key("KeyW"); await key("ShiftLeft", k="Shift"); await asyncio.sleep(.9); f = (await st())["v"]; await key("ShiftLeft", False, "Shift"); await asyncio.sleep(.7); g = (await st())["v"]; await mouse("mouseWheel", 550, 360, deltaX=0, deltaY=-200); await asyncio.sleep(.7); g2 = await st(); await key("KeyW", False); ok("Shift is faster, scrolling changes speed", f > 2.2 * g and g2["gear"] > 1.2, "%.2f against %.2f, gear %.2f" % (f, g, g2["gear"]))
            if PART == 'move':
                await js("crabView.fl.gear=1;crabView.set({cam:{yaw:0,pitch:0,zoom:1.2,far:1,x:0,y:0,z:0}})"); await rest(); a = await st(); n0 = await near([0, 0, -3]); await drag(550, 360, 630, 400); await asyncio.sleep(.6); b = await st(); n1 = await near([0, 0, -3]); ok("inside, dragging right and down moves the picture right and down, without moving us", max(abs(x - y) for x, y in zip(a["p"], b["p"])) < 1e-3 and n1[0] > n0[0] + .05 and n1[1] < n0[1] - .05, "picture moved %.2f, %.2f" % (n1[0] - n0[0], n1[1] - n0[1]))
                for k, i, sg in (("KeyD", 0, 1), ("KeyA", 0, -1), ("KeyE", 1, 1), ("KeyQ", 1, -1)): await js("crabView.set({cam:{yaw:0,pitch:0,zoom:3,far:1,x:0,y:0,z:0}})"); a = await st(); await key(k); await asyncio.sleep(.5); await key(k, False); b = await st(); ok(k + " moves the right way", (b["p"][i] - a["p"][i]) * sg > .05)
                await key("ArrowRight"); await asyncio.sleep(.4); await key("ArrowRight", False); await asyncio.sleep(.4); ok("arrow keys turn", (await st())["c"]["yaw"] > .15)
            if PART == 'fly':
                # straight from Earth, and the Fly button
                await js("crabView.set({view:'earth'})"); await rest(); await key("KeyW"); await asyncio.sleep(1.6); await key("KeyW", False); await asyncio.sleep(1.4); a = await st(); ok("W works straight from the Earth view", a["c"]["far"] < 1.01 and a["p"][2] < 20, "now %.1f light years away" % a["p"][2])
                await hit("#menu"); await hit("#fly"); await asyncio.sleep(1.3); a = await st(); ok("Fly starts", a["on"] and await js("panel.hidden&&hint.className==='on'"), "mouse steering: %s" % a["lock"]); await shot("fly")
                await js("Object.defineProperty(document,'pointerLockElement',{configurable:true,get:()=>window.__lock?document.querySelector('canvas'):null});window.__lock=1;document.dispatchEvent(new Event('pointerlockchange'))"); y0 = (await st())["c"]; await js("for(let i=0;i<10;i++)document.querySelector('canvas').dispatchEvent(new PointerEvent('pointermove',{movementX:20,movementY:-6,bubbles:true}))"); await asyncio.sleep(.5); y1 = await st(); ok("with the mouse captured, moving it right and up looks right and up", y1["lock"] and y1["c"]["yaw"] - y0["yaw"] > .3 and y1["c"]["pitch"] < y0["pitch"]); await js("document.querySelector('canvas').dispatchEvent(new PointerEvent('pointerdown',{button:0,bubbles:true}))"); await asyncio.sleep(.6); v = (await st())["v"]; await js("document.querySelector('canvas').dispatchEvent(new PointerEvent('pointerup',{button:0,bubbles:true}))"); ok("holding the button flies ahead", v > .5, "%.2f" % v); await js("window.__lock=0;document.dispatchEvent(new Event('pointerlockchange'))"); await asyncio.sleep(3); ok("letting go stops", (await st())["v"] == 0)
                await hit("#menu"); await hit("#spin"); await asyncio.sleep(2.4); a = await st(); await asyncio.sleep(.5); b = await st(); ok("Turn slowly turns, level", b["c"]["yaw"] > a["c"]["yaw"]); await hit("[data-view=earth]"); await asyncio.sleep(2.8); a = await st(); ok("From Earth returns exactly", abs(a["c"]["x"]) < 1e-6 and abs(a["c"]["zoom"] - 20.5) < 1e-6 and abs(a["c"]["far"] - 6523 / 20.5) < .01); ok("comes to rest", await rest())
            ok("no errors", not errs and await js("crabView.err()") == 0, " ".join(errs)[:400])
    finally: ch.terminate(); ch.wait(); shutil.rmtree(prof, ignore_errors=True)
    print(PART, "ALL PASSED" if not bad else "FAILED: %s" % bad)
asyncio.run(main())
