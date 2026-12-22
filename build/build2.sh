#!/bin/sh
P=/work/venv/bin/python; cd /work
$P -u mend.py > mend.log 2>&1; cat mend.log; grep -q MENDDONE mend.log || exit 2
($P -u splat.py o > sp_o.log 2>&1) & ($P -u splat.py s > sp_s.log 2>&1) & wait
grep -hE 'clouds:|Error|error' sp_o.log sp_s.log; grep -q SPLATDONE sp_o.log && grep -q SPLATDONE sp_s.log || exit 3
$P -u glow3d.py > cg2.log 2>&1 || exit 5
$P -u pack.py > pk.log 2>&1 || exit 6
cp oi.bin out/oi.bin; grep -hE 'glow clouds|dust depth' cg2.log; grep -E 'gas level 0|DONE' pk.log; echo BUILDDONE
