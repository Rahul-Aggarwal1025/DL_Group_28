#!/bin/bash
# Run 023 (FULL test benchmarks = rest sets), ONE account:  bash ~/dl_project/06_runs/hpc/submit_run023.sh
# Chain: smoke -> tiny -> always2 -> always4 -> cf -> always1 -> always3 -> v5   (~8 GPU-h in total, one after another)
# Every part waits for smoke to PASS (afterok) and for the previous part to END (afterany). Time limit per job (quota trap).
# Any subset:  bash submit_run023.sh tiny always2     (still behind a fresh smoke)
# If smoke fails nothing else starts:  tail -30 ~/dl_project/logs/r023smoke_*.out   then  scancel -u $USER
cd ~/dl_project && mkdir -p logs
declare -A TL=([smoke]=00:30:00 [tiny]=03:00:00 [always2]=01:00:00 [always4]=01:30:00 [cf]=01:15:00 [always1]=01:00:00 [always3]=01:15:00 [v5]=03:00:00)
PARTS=("$@"); [ ${#PARTS[@]} -eq 0 ] && PARTS=(tiny always2 always4 cf always1 always3 v5)
need=(08_models/Ouro-1.4B/model.safetensors 04_data/processed/rest/gsm8k_rest_1019.jsonl 04_data/processed/rest/math500_rest_400.jsonl
      04_data/processed/rest/mbppplus_rest_128.jsonl 03_src/early_exit.py
      09_checkpoints/run018_translator_small/tr7t_r64nh.pt 09_checkpoints/run015_translator_v5/translator_v5_r256e.pt)
for p in "${PARTS[@]}"; do [ -z "${TL[$p]}" ] && { echo "!! unknown part $p - NOTHING submitted"; exit 1; }; done
for f in "${need[@]}"; do [ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }; done
grep -q '"dev", "rest"' 03_src/early_exit.py || { echo "!! 03_src is old (no -rest split): re-upload the code - NOTHING submitted"; exit 1; }
S=06_runs/hpc/run023_full_benchmark.py; J=06_runs/hpc/job.sbatch
A=$(sbatch --parsable --time=${TL[smoke]} --job-name=r023smoke $J $S smoke)
prev=$A; ids="smoke $A"
for p in "${PARTS[@]}"; do
  dep="afterok:$A"; [ "$prev" != "$A" ] && dep="$dep,afterany:$prev"
  X=$(sbatch --parsable --time=${TL[$p]} --job-name=r023_$p --dependency=$dep $J $S $p)
  ids="$ids -> $p $X"; prev=$X
done
echo "submitted: $ids"
squeue -u $USER
