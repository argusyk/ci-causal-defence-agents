#!/bin/bash
# Sequential queue of E4 main runs for one job slot (each run through the CPU guard; 2 workers).
# usage: run_queue.sh "P-cm-M1:0 P-cm-learned:0 ..."   (run from research/)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 D3_NJOBS=2
for item in $1; do
  v=${item%%:*}; s=${item##*:}
  ./.venv/Scripts/python.exe common/cpu_guard.py --mode shared --tag d3_e4_${v}_s${s} -- \
    ./.venv/Scripts/python.exe D3_causal_rl/experiments/e4_learning.py --variant $v --seed $s \
    --episodes ${E4_EPISODES:-3200} --ckpt 400 800 1200 1600 2000 2400 2800 3200 \
    > D3_causal_rl/results/e4_run_${v}_s${s}_log.txt 2>&1
done
