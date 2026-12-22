import sys, time, urllib.request, urllib.parse, http.client, re, json, os
H = "gea.esac.esa.int"; P = "/tap-server/tap/async"
D = "2000.0"; c = "(SIN(RADIANS(dec))*SIN(RADIANS(22.0145))+COS(RADIANS(dec))*COS(RADIANS(22.0145))*COS(RADIANS(ra-83.6331)))"
m = "(phot_g_mean_mag+2.5*LOG10(POWER(parallax*" + D + "/1000.0,2)+1-2*(parallax*" + D + "/1000.0)*" + c + "))"
W = " FROM gaiadr3.gaia_source WHERE parallax>0.12 AND parallax_over_error>4 AND "
Q = {"near": "SELECT ra,dec,parallax,phot_g_mean_mag AS g,bp_rp,ruwe" + W + "phot_g_mean_mag<15.5 AND 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',83.6331,22.0145,22)) AND " + m + "<9.6",
     "sky": "SELECT ra,dec,parallax,phot_g_mean_mag AS g,bp_rp,ruwe" + W + "phot_g_mean_mag<10.5 AND " + m + "<9.6",
     "field": "SELECT ra,dec,pmra,pmdec,parallax,phot_g_mean_mag AS g,bp_rp FROM gaiadr3.gaia_source WHERE phot_g_mean_mag<20.3 AND 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',83.6331,22.0145,0.13))"}
if sys.argv[1] == "submit":
    J = {}
    for k, q in Q.items():
        h = http.client.HTTPSConnection(H, timeout=30); h.request("POST", P, urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "PHASE": "RUN", "QUERY": q}), {"Content-Type": "application/x-www-form-urlencoded"})
        r = h.getresponse(); r.read(); J[k] = r.getheader("Location"); print(k, r.status, J[k])
    json.dump(J, open("gaia_jobs.json", "w"))
else:
    for k, u in json.load(open("gaia_jobs.json")).items():
        if os.path.exists("gaia_%s.csv" % k): print(k, "have"); continue
        ph = urllib.request.urlopen(u.replace("http:", "https:") + "/phase", timeout=30).read().decode(); print(k, ph, end=" ")
        if ph == "COMPLETED": d = urllib.request.urlopen(u.replace("http:", "https:") + "/results/result", timeout=60).read(); open("gaia_%s.csv" % k, "wb").write(d); print(d.count(b"\n") - 1, "stars", end="")
        if ph == "ERROR": print(urllib.request.urlopen(u.replace("http:", "https:") + "/error", timeout=30).read()[:300], end="")
        print()
