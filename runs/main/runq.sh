#!/bin/bash
cd /home/claude/work/vvc
cat ../runs/main/jobs.txt | xargs -P 2 -I CMD bash -c 'name=$(echo "CMD" | tr " /" "__" | cut -c1-120); CMD > ../runs/main/logs/$name.log 2>&1; echo "finished: CMD" >> ../runs/main/progress.txt'
