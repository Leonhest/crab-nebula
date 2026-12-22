"""True colours: what the eye's three colour channels receive from each kind of light. Prints the numbers the viewer uses."""
import numpy as np, json
g = lambda x, m, a, b: np.exp(-.5 * ((x - m) / np.where(x < m, a, b)) ** 2)
def cie(l): return np.stack([1.056 * g(l, 599.8, 37.9, 31.0) + .362 * g(l, 442.0, 16.0, 26.7) - .065 * g(l, 501.1, 20.4, 26.2), .821 * g(l, 568.8, 46.9, 40.5) + .286 * g(l, 530.9, 16.3, 31.1), 1.217 * g(l, 437.0, 11.8, 36.0) + .681 * g(l, 459.0, 26.0, 13.8)], -1)      # Wyman et al. 2013
def ccm(l): x = 1000. / l; y = x - 1.82; a = 1 + .17699 * y - .50447 * y ** 2 - .02427 * y ** 3 + .72085 * y ** 4 + .01979 * y ** 5 - .77530 * y ** 6 + .32999 * y ** 7; b = 1.41338 * y + 2.28305 * y ** 2 + 1.07233 * y ** 3 - 5.38434 * y ** 4 - .62251 * y ** 5 + 5.30260 * y ** 6 - 2.09002 * y ** 7; return a + b / 3.1    # dust law, Cardelli 1989
AV = 1.61; un = lambda l: 10 ** (.4 * AV * ccm(np.asarray(l, float))); a2, a3 = 2.09, 2.75
c = lambda l: cie(np.array(float(l)))
K = 2.95 * a2 * un(486.1) / (3.08 * a3)                                      # brings red hydrogen to its natural 2.95 times blue hydrogen
ha_o, n2_o, ha_s, n2_s = .133, .239, .355, .452; fha = .5 * (ha_o / (ha_o + n2_o) + ha_s / (ha_s + n2_s))
O = a2 * un(500.7) * (c(500.7) + .335 * c(495.9)); H = a3 * K; hb = fha * H / 2.95
R = fha * H * c(656.3) + (1 - fha) * H * (c(658.3) * .75 + c(654.8) * .25) + hb * (c(486.1) + .47 * c(434.0) + .26 * c(410.2) + .35 * c(587.6) + .2 * c(468.6)); S = a3 * K * un(672.4) / un(657) * c(672.4) + .12 * a3 * K * c(630.0)
l = np.arange(380, 781, 2.); G = ((l / 500.) ** -1.4 * un(500.))[:, None] * cie(l) * 20.; G = G.sum(0)           # glow spectrum, per Angstrom, 2 nm steps
M = np.array([[3.2406, -1.5372, -.4986], [-.9689, 1.8758, .0415], [.0557, -.2040, 1.0570]]); f = lambda v: (M @ v / max(abs(M @ v))).round(3).tolist()
for n, v in (("oxygen", O), ("red gas", R), ("sulphur", S), ("glow", G)): print(n, "XYZ", v.round(4).tolist(), "screen colour", f(v))
dust = [float(ccm(np.array(w)) / ccm(np.array(547.))) for w in (610., 550., 450.)]; bb = []
for T in (3000, 4000, 5000, 6000, 8000, 10000, 15000, 25000): B = l ** -5 / (np.exp(1.4388e7 / l / T) - 1); X = (B[:, None] * cie(l)).sum(0); bb.append((X / X[1]).round(3).tolist())
sv = 3.63e-9 * (cie(l)[:, 1].sum() * 20.); print("star of magnitude 0: Y =", sv, "dust by colour", dust, "bb", bb); json.dump(dict(bb=[[3000, 4000, 5000, 6000, 8000, 10000, 15000, 25000], bb], O=O.tolist(), R=R.tolist(), S=S.tolist(), G=G.tolist(), Y0=float(sv), dust=dust, un_v=float(un(547.))), open("colour.json", "w"))

# --- camera: what flat red, green and blue photo filters record; white balance on a sun-like star
band = lambda l, a, b: 1 / (1 + np.exp(-(np.asarray(l, float) - a) / 3.)) / (1 + np.exp((np.asarray(l, float) - b) / 3.)); cam = lambda l: np.stack([band(l, 588, 700), band(l, 488, 580), band(l, 392, 508)], -1)
sun = l ** -5 / (np.exp(1.4388e7 / l / 5778) - 1); wb = (cam(l) * sun[:, None]).sum(0); wb = wb.mean() / wb; k = lambda x: cam(np.array(float(x))) * wb
Oc = a2 * un(500.7) * (k(500.7) + .335 * k(495.9)); hb_ = hb; Rc = fha * H * k(656.3) + (1 - fha) * H * k(658.3) + hb_ * (k(486.1) + .47 * k(434.) + .35 * k(587.6) + .2 * k(468.6)); Sc = a3 * K * un(672.4) / un(657) * k(672.4) + .12 * a3 * K * k(630.); Gc = (((l / 500.) ** -1.4 * un(500.))[:, None] * cam(l) * wb * 20.).sum(0)
rd = [10 ** (-.4 * AV * (float(ccm(np.array(w))) - 1.)) for w in (645., 535., 450.)]; bc = []
for T in (3000, 4000, 5000, 6000, 8000, 10000, 15000, 25000): B = l ** -5 / (np.exp(1.4388e7 / l / T) - 1); X = (B[:, None] * cam(l) * wb).sum(0); bc.append((X / X[1]).round(3).tolist())
J = json.load(open("colour.json")); J["camera"] = dict(O=Oc.tolist(), R=Rc.tolist(), S=Sc.tolist(), G=Gc.tolist(), Y0=float(3.63e-9 * (cam(l)[:, 1] * wb[1]).sum() * 20.), bb=bc); J["redden"] = rd; json.dump(J, open("colour.json", "w")); print("camera: oxygen", Oc.round(2), "red gas", Rc.round(2), "sulphur", Sc.round(2), "glow", Gc.round(0), "dust to Earth", np.round(rd, 2))
