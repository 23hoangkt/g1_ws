#!/bin/bash
# pr.sh NAME SIMDIR TUNE|UNSEEN [K=V ...]: 44 set-downs beside an upright from in front of Rack B, tote in the hands (results/post_bench/probe.py), ~60 s with 11 workers
cd "$(dirname "$0")"; . ./sets.sh; N=$1; D=$2; S=$3; shift 3
../../../venv/bin/python ../post_bench/probe.py "$D" "$PWD/$N" ${W:-11} "$@" -- ${!S} > $N.log 2>&1; echo "$(date +%T) $N done: $(grep -c '^\[' $N.log) runs"
