#!/bin/bash
# Run 015: ONE command on the HPC login node (from anywhere):  bash ~/dl_project/06_runs/hpc/submit_run015.sh
# 1) builds the KodCode code prompts here on the login node (needs internet, ~5-10 min; skipped if already built)
#    -> stops and submits NOTHING if that fails or too few prompts survive the cleaning
# 2) submits the chain: smoke (~5 min) -> gen (~1.3 h) -> onpolicy (~35 min) -> train (~3 h, resumable) -> deveval (~1.5 h)
#    each job only starts if the previous one succeeded (afterok). squeue then shows 1 R + 4 PD (Dependency) = normal.
cd ~/dl_project && mkdir -p logs
T=04_data/processed/translator
if [ ! -s $T/translator_train_code.jsonl ] || [ ! -s $T/translator_onpolicy_code.jsonl ]; then
  echo "== building KodCode code prompts (login node) ..."
  HF_HUB_DISABLE_XET=1 ~/venvs/ouro/bin/python $T/make_code_train_prompts.py || { echo "!! code prompts failed - NOTHING submitted"; exit 1; }
fi
S=06_runs/hpc/run015_translator_v5.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --job-name=r015smoke $J $S smoke)
B=$(sbatch --parsable --job-name=r015gen --dependency=afterok:$A $J $S gen)
C=$(sbatch --parsable --job-name=r015onpol --dependency=afterok:$B $J $S onpolicy)
D=$(sbatch --parsable --job-name=r015train --dependency=afterok:$C $J $S train)
E=$(sbatch --parsable --job-name=r015deveval --dependency=afterok:$D $J $S deveval)
echo "submitted: smoke $A -> gen $B -> onpolicy $C -> train $D -> deveval $E"
squeue -u $USER
