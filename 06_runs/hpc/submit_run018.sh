#!/bin/bash
# Run 018: ONE command on the HPC login node:  bash ~/dl_project/06_runs/hpc/submit_run018.sh
# Chain: smoke (~10 min) -> tiny train (~40 min) -> tiny eval (~30 min) -> r64 train -> r64 eval -> noh train -> noh eval.
# Each eval needs its own train to succeed (afterok); a failed variant does not stop the next one (afterany). Only one of
# your jobs runs at a time anyway, so this simply keeps the GPU queue filled. Time limit set per job (quota trap).
cd ~/dl_project && mkdir -p logs
for f in 09_checkpoints/run015_translator_v5/translator_v5_r256e.pt \
         06_runs/results/run015_translator_v5/train_data/gen_onpolicy.jsonl; do
  [ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }
done
S=06_runs/hpc/run018_translator_small.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --time=00:30:00 --job-name=r018smoke $J $S smoke)
prev=$A; dep=afterok; ids="smoke $A"
for v in tiny r64 noh; do
  T=$(sbatch --parsable --time=01:30:00 --job-name=r018tr_$v --dependency=$dep:$prev $J $S train:$v)
  E=$(sbatch --parsable --time=01:00:00 --job-name=r018ev_$v --dependency=afterok:$T $J $S eval:$v)
  ids="$ids -> $v train $T, eval $E"; prev=$T; dep=afterany   # next train waits for this train (not its eval)
done
echo "submitted: $ids"
squeue -u $USER
