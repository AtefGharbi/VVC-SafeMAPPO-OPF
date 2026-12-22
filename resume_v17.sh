#!/bin/bash
# Run every V17 job whose output is missing (and is not already running), 2 at a time.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1
n=0
while read -r line; do
  n=$((n+1)); log="runs/v17/job$(printf %02d $n).log"
  if [[ $line == *run_het_baselines* ]]; then out=runs/v17/ieee34_hetload_baselines.json
  else set -- ${line#PLANT=* }; p=$( [[ $line == PLANT=* ]] && echo ieee34_hetload || echo ieee34 ); out="runs/v17/${p}_opf_$3_$5_$6.json"; fi
  [ -f "$out" ] && continue
  pgrep -f "${line#PLANT=ieee34_hetload }" >/dev/null && continue
  echo "$line > $log 2>&1"
done < jobs_v17.txt | xargs -P 2 -I{} bash -c "{}"
