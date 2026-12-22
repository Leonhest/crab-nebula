#!/bin/bash
# flyall.sh <page>: the parts that do not measure speed run side by side, the speed part runs alone afterwards
cd "$(dirname "$0")"
for p in ui move; do nice -n 10 perl -e 'alarm 50; exec @ARGV' python3 fly.py $1 w/f_ $p > fly_$p.log 2>&1 & done; wait
nice -n 10 perl -e 'alarm 50; exec @ARGV' python3 fly.py $1 w/f_ fly > fly_fly.log 2>&1
nice -n 10 perl -e 'alarm 40; exec @ARGV' python3 fly.py $1 w/f_ smooth > fly_smooth.log 2>&1
cat fly_ui.log fly_move.log fly_fly.log fly_smooth.log
