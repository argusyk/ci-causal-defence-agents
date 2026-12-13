#!/bin/bash
# E4 main-run orchestration (N = 1600): start a queue when one of my job slots frees (run from research/).
R=D3_causal_rl/results
waitpid() { while tasklist //FI "PID eq $1" 2>/dev/null | grep -q " $1 "; do sleep 15; done; }
export E4_EPISODES=1600
# slot 1: after the P-scalar pilot ends
( waitpid 18280; bash D3_causal_rl/experiments/run_queue.sh "P-scalar:1 P-dec:1 P-cm-M1:1 P-cm-learned:1 P-cm-oracle:1" ) &
# slot 2: P-cm-M1 seed 0 (launched with 3200) is stopped after its 1600 checkpoint and promoted
( while [ ! -f $R/e4_runs/P-cm-M1_seed0/history_ep1600.csv ]; do sleep 10; done; sleep 5;
  taskkill //T //F //PID 15624 > /dev/null 2>&1; rm -f .locks/job_15624.json;
  ./.venv/Scripts/python.exe D3_causal_rl/experiments/e4_learning.py --promote-run e4_runs P-cm-M1 0 1600 > $R/e4_promote_P-cm-M1_s0_log.txt 2>&1;
  bash D3_causal_rl/experiments/run_queue.sh "P-cm-learned:0 P-cm-oracle:0 P-tucker:0 P-tucker:1 P-scalar:2" ) &
# slot 3: after the P-dec pilot ends
( waitpid 8784; bash D3_causal_rl/experiments/run_queue.sh "P-dec:2 P-cm-M1:2 P-cm-learned:2 P-cm-oracle:2 P-tucker:2" ) &
wait
