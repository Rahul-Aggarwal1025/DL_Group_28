#!/bin/bash
# Run 016: ONE command on the HPC login node:  bash ~/dl_project/06_runs/hpc/submit_run016.sh
# Chain: smoke (~10 min) -> train (~2 h, resumable) -> deveval (~1.3 h). Each job starts only if the previous one succeeded
# (afterok); squeue then shows 1 R + 2 PD (Dependency) = normal. Time limits are set per job (quota trap: a job waits with
# AssocGrpGRESMinutes if used GPU-minutes + its time limit > 1800).
cd ~/dl_project && mkdir -p logs
for f in 09_checkpoints/run015_translator_v5/translator_v5_r256e.pt \
         06_runs/results/run010_note_translator/train_data/gen_4loop.jsonl \
         06_runs/results/run014_v3sweep_translator_v4/train_data/gen_4loop_math.jsonl \
         06_runs/results/run015_translator_v5/train_data/gen_onpolicy.jsonl; do
  [ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }
done
S=06_runs/hpc/run016_translator_v6_context.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --time=00:40:00 --job-name=r016smoke $J $S smoke)
B=$(sbatch --parsable --time=03:00:00 --job-name=r016train --dependency=afterok:$A $J $S train)
C=$(sbatch --parsable --time=02:00:00 --job-name=r016deveval --dependency=afterok:$B $J $S deveval)
echo "submitted: smoke $A -> train $B -> deveval $C"
squeue -u $USER
