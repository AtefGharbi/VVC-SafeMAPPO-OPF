#!/bin/bash
# Resume the V16 OPF benchmark: run only the slices whose result JSON is missing
# (skips any slice that is already running), then analyse.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
todo=()
while read -r line; do
  set -- $line; mode=$3; a=$5; b=$6
  f="runs/v16/ieee34_opf_${mode}_${a}_${b}.json"
  [ -f "$f" ] && continue
  pgrep -f "run_opf.py $mode runs/v16 $a $b" >/dev/null && continue
  todo+=("$line")
done < jobs_v16_opf.txt
printf '%s\n' "${todo[@]}" | grep . | xargs -P 2 -I{} bash -c '{} > runs/v16/opf_$(echo {} | cut -d" " -f3,5 | tr " " _).log 2>&1'
