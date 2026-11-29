#!/bin/bash
# Run 014: submits all four parts in one go; Slurm runs them one after another.
#   sweep (v3, ~1 h) -> gen (MATH text, ~40 min) -> train (v4, ~3-4 h, resumable) -> eval4 (~1 h)
# Usage (from ~/dl_project):  bash 06_runs/hpc/submit_run014.sh
# A failed sweep does not block training (afterany); eval4 only runs if training succeeded (afterok).
# If train is killed (time limit / node problem), just re-submit it: it resumes from the last save point.
cd ~/dl_project && mkdir -p logs
S=06_runs/hpc/run014_v3sweep_translator_v4.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --job-name=r014sweep $J $S sweep)
B=$(sbatch --parsable --job-name=r014gen --dependency=afterany:$A $J $S gen)
C=$(sbatch --parsable --job-name=r014train --dependency=afterok:$B $J $S train)
D=$(sbatch --parsable --job-name=r014eval4 --dependency=afterok:$C $J $S eval4)
echo "submitted: sweep $A -> gen $B -> train $C -> eval4 $D"
squeue -u $USER
