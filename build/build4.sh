#!/bin/sh
P=/work/venv/bin/python; cd /work
$P -u chim3.py > chim3.log 2>&1; cat chim3.log; grep -q "CHIM3 DONE" chim3.log || exit 2
$P -u chim4.py > chim4.log 2>&1 &
$P -u pack.py > pk.log 2>&1 || { tail -5 pk.log; exit 6; }
wait; cat chim4.log; cp oi.bin out/oi.bin; grep -E '^c |gas level|DONE' pk.log; echo BUILDDONE
