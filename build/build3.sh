#!/bin/sh
P=/work/venv/bin/python; cd /work
($P -u splat.py o > sp_o.log 2>&1) & ($P -u splat.py s > sp_s.log 2>&1) & wait
grep -hE 'clouds:|Error|error' sp_o.log sp_s.log; grep -q SPLATDONE sp_o.log && grep -q SPLATDONE sp_s.log || exit 3
($P -u truth.py o > t1.log 2>&1) & ($P -u truth.py s > t2.log 2>&1) &
$P -u glow3d.py > cg2.log 2>&1 || exit 5
$P -u pack.py > pk.log 2>&1 || exit 6
wait; cp oi.bin out/oi.bin; grep -hE 'TRUTH|rror' t1.log t2.log; grep -hE 'gas near|shell radius|glow clouds|dust depth' cg2.log; grep -E 'gas level 0|DONE' pk.log; echo BUILDDONE
