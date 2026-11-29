#!/bin/bash
# Run 022 (professor's ideas): ONE command on the HPC login node:  bash ~/dl_project/06_runs/hpc/submit_run022.sh
# Chain: smoke -> risk (idea 3) -> late (idea 2) -> kv_train -> kv_eval (idea 1a) -> evo_train -> evo_eval (idea 1b)
# Every part waits for smoke to PASS; an eval waits for its own training to succeed; otherwise one failure does not
# block the rest (jobs run one after another anyway: 1 GPU per user). Time limit set per job (quota trap).
# If smoke fails nothing else starts:  tail -30 ~/dl_project/logs/r022smoke_*.out   then  scancel -u $USER
# Trainings are resumable: resubmit the same part with the sbatch line printed below.
cd ~/dl_project && mkdir -p logs
R=06_runs/results
for f in $R/run010_note_translator/train_data/gen_4loop.jsonl $R/run014_v3sweep_translator_v4/train_data/gen_4loop_math.jsonl \
         $R/run015_translator_v5/train_data/gen_onpolicy.jsonl 09_checkpoints/run015_translator_v5/translator_v5_r256e.pt \
         09_checkpoints/run018_translator_small/tr7t_r64nh.pt 03_src/prof_ideas.py 04_data/processed/dev/gsm8k_dev_200.jsonl; do
  [ -s "$f" ] || { echo "!! missing $f - NOTHING submitted"; exit 1; }
done
S=06_runs/hpc/run022_prof_ideas.py; J=06_runs/hpc/job.sbatch
sub() { sbatch --parsable --time=$1 --job-name=r022_$2 ${3:+--dependency=$3} $J $S $2; }
A=$(sub 00:45:00 smoke)
B=$(sub 01:30:00 risk afterok:$A)
C=$(sub 01:30:00 late afterok:$A,afterany:$B)
D=$(sub 01:30:00 kv_train afterok:$A,afterany:$C)
E=$(sub 01:00:00 kv_eval afterok:$D)
F=$(sub 01:30:00 evo_train afterok:$A,afterany:$D)
G=$(sub 01:00:00 evo_eval afterok:$F)
echo "submitted: smoke $A -> risk $B -> late $C -> kv_train $D -> kv_eval $E -> evo_train $F -> evo_eval $G"
echo "resubmit a part: sbatch --time=01:30:00 --job-name=r022_<part> $J $S <part>"
squeue -u $USER
