#!/bin/bash
# Run 019 (NativeMem = translator v7): ONE command on the HPC login node:  bash ~/dl_project/06_runs/hpc/submit_run019.sh
# Chain (each part needs the previous one to succeed): smoke (~10 min) -> trainA (~40 min) -> trainB (~75 min) -> deveval (~60 min)
# then the optional no-reader ablation trainB_nr (~55 min, held-out KL only). If smoke fails nothing else runs:
#   tail -30 ~/dl_project/logs/r019smoke_*.out
# Time limit set per job (quota trap). Skip the ablation with:  bash submit_run019.sh noablation
cd ~/dl_project && mkdir -p logs
for f in 06_runs/results/run015_translator_v5/train_data/gen_onpolicy.jsonl \
         06_runs/results/run010_note_translator/train_data/gen_4loop.jsonl \
         04_data/processed/translator/human_texts_run019.jsonl 03_src/native_mem.py; do
  [ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }
done
S=06_runs/hpc/run019_nativemem.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --time=00:25:00 --job-name=r019smoke $J $S smoke)
B=$(sbatch --parsable --time=01:00:00 --job-name=r019trA --dependency=afterok:$A $J $S trainA)
C=$(sbatch --parsable --time=02:00:00 --job-name=r019trB --dependency=afterok:$B $J $S trainB)
D=$(sbatch --parsable --time=01:45:00 --job-name=r019dev --dependency=afterok:$C $J $S deveval)
ids="smoke $A -> trainA $B -> trainB $C -> deveval $D"
if [ "$1" != "noablation" ]; then
  E=$(sbatch --parsable --time=01:30:00 --job-name=r019trNR --dependency=afterany:$D $J $S trainB_nr)
  ids="$ids -> trainB_nr $E"
fi
echo "submitted: $ids"
squeue -u $USER
