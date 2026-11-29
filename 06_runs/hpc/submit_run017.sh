#!/bin/bash
# Run 017: ONE command on the HPC login node:  bash ~/dl_project/06_runs/hpc/submit_run017.sh
# Chain: train (~45 min, resumable) -> deveval (~30 min), afterok. Needs Run 016's v6_init checkpoint (already on the HPC).
cd ~/dl_project && mkdir -p logs
f=09_checkpoints/run016_translator_v6_context/translator_v6_init.pt
[ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }
S=06_runs/hpc/run017_translator_v6b_lowlr.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --time=01:30:00 --job-name=r017train $J $S train)
B=$(sbatch --parsable --time=01:00:00 --job-name=r017deveval --dependency=afterok:$A $J $S deveval)
echo "submitted: train $A -> deveval $B"
squeue -u $USER
