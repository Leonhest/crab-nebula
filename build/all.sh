#!/bin/sh
# the whole chain, two things at a time at most
P=/work/venv/bin/python; cd /work; set -x
$P -u red.py > red.log 2>&1 || exit 1
($P -u clean2.py o > cl_o.log 2>&1) & ($P -u clean2.py s > cl_s.log 2>&1) & ($P -u clean2.py glow > cg.log 2>&1) & wait
(NP=4 $P -u fuse.py o > fuse_o.log 2>&1) & (NP=4 $P -u fuse.py s > fuse_s.log 2>&1) & wait
$P -u tie.py > tie.log 2>&1 || exit 7      # same thread, same depth in both gases
$P -u splat.py o > sp_o.log 2>&1 || exit 2; $P -u splat.py s > sp_s.log 2>&1 || exit 3
$P -u earth.py > earth.log 2>&1; $P -u glowfix.py >> cg.log 2>&1 || exit 4; $P -u glow3d.py >> cg.log 2>&1 || exit 5; $P -u pack.py > pk.log 2>&1 || exit 6
LEVEL=0 $P -u render.py views.json > rnd.log 2>&1; echo ALLDONE
