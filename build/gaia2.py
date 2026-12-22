import re, json, http.client, urllib.parse, sys
s = open("gaia.py").read().split("if sys.argv")[0]; exec(s)
J = json.load(open("gaia_jobs.json")); J.pop("near", None)
base = "SELECT ra,dec,parallax,phot_g_mean_mag AS g,bp_rp,ruwe" + W + "parallax<1.3 AND "
ra = [(71.5, 77), (77, 80.5), (80.5, 83.6), (83.6, 86.7), (86.7, 90.2), (90.2, 95.7)]
for i, (a, b) in enumerate(ra):
    q = base + "phot_g_mean_mag<15 AND ra BETWEEN %g AND %g AND dec BETWEEN 11 AND 33 AND " % (a, b) + m + "<9.6"
    h = http.client.HTTPSConnection(H, timeout=30); h.request("POST", P, urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "QUERY": q}), {"Content-Type": "application/x-www-form-urlencoded"})
    r = h.getresponse(); r.read(); J["near%d" % i] = r.getheader("Location")
json.dump(J, open("gaia_jobs.json", "w")); print(len(J), "jobs")
