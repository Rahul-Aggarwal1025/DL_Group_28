#!/bin/bash
# Run 020 (final benchmark, 4 test sets): ONE command on the HPC login node:  bash ~/dl_project/06_runs/hpc/submit_run020.sh
# Default chain : smoke -> tiny -> always3 -> v5 -> always4 -> cfstrict
# Every part waits for smoke to PASS (afterok) and for the previous part to END (afterany): one failed part does not block the
# rest; jobs run one after another anyway (1 GPU per user). Time limit set per job (quota trap).
# Other parts:  bash submit_run020.sh v7        (account holding the v7 checkpoint, only if Run 019's core KL check passed)
#               bash submit_run020.sh tiny v5   (any subset, in that order, still behind a fresh smoke)
# If smoke fails nothing else starts:  tail -30 ~/dl_project/logs/r020smoke_*.out   then  scancel -u $USER
cd ~/dl_project && mkdir -p logs
declare -A TL=([smoke]=00:30:00 [tiny]=02:00:00 [always3]=01:00:00 [v5]=02:00:00 [always4]=01:15:00 [cfstrict]=01:15:00 [v7]=02:00:00)
PARTS=("$@"); [ ${#PARTS[@]} -eq 0 ] && PARTS=(tiny always3 v5 always4 cfstrict)
need=(08_models/Ouro-1.4B/model.safetensors 04_data/processed/subsets/gsm8k_300.jsonl 03_src/early_exit.py)
for p in "${PARTS[@]}"; do
  [ -z "${TL[$p]}" ] && { echo "!! unknown part $p - NOTHING submitted"; exit 1; }
  case $p in tiny) need+=(09_checkpoints/run018_translator_small/tr7t_r64nh.pt);;
             v5) need+=(09_checkpoints/run015_translator_v5/translator_v5_r256e.pt);;
             v7) need+=(09_checkpoints/run019_nativemem/nm7r_writer.pt 09_checkpoints/run019_nativemem/nm7r_reader.pt);; esac
done
[[ " ${PARTS[*]} " == *" v7 "* ]] || need+=(09_checkpoints/run018_translator_small/tr7t_r64nh.pt 09_checkpoints/run015_translator_v5/translator_v5_r256e.pt)
for f in "${need[@]}"; do [ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }; done
S=06_runs/hpc/run020_final_benchmark.py; J=06_runs/hpc/job.sbatch
if [[ " ${PARTS[*]} " == *" v7 "* ]]; then     # v7 alone: its own short smoke is not needed (Run 019 deveval already ran it)
  A=$(sbatch --parsable --time=${TL[v7]} --job-name=r020v7 $J $S v7); echo "submitted: v7 $A"; squeue -u $USER; exit 0
fi
A=$(sbatch --parsable --time=${TL[smoke]} --job-name=r020smoke $J $S smoke)
prev=$A; ids="smoke $A"
for p in "${PARTS[@]}"; do
  dep="afterok:$A"; [ "$prev" != "$A" ] && dep="$dep,afterany:$prev"
  X=$(sbatch --parsable --time=${TL[$p]} --job-name=r020_$p --dependency=$dep $J $S $p)
  ids="$ids -> $p $X"; prev=$X
done
echo "submitted: $ids"
squeue -u $USER
