#!/bin/bash
# Safe MAPPO trained on the perturbed model (Section VI-I), seeds 0-4
export OMP_NUM_THREADS=1
for s in 0 1 2 3 4; do
  python3 run_train.py --feeder ieee34_pert --variant full --seed $s --iters 1000 --out runs/v16 > runs/v16/train_pert_s$s.log 2>&1
done
