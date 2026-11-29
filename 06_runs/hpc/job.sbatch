#!/bin/bash
# Usage (from ~/dl_project):  sbatch --job-name=<name> 06_runs/hpc/job.sbatch 06_runs/hpc/<run_id>.py <part>
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

SCRIPT=$1; PART=$2
RUN_ID=$(basename "$SCRIPT" .py)
cd ~/dl_project
source ~/venvs/ouro/bin/activate
export HF_HOME=/tmp/$USER/hf_$SLURM_JOB_ID HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID | $RUN_ID part $PART | node $(hostname) | $(date)"
nvidia-smi -L
python -u "$SCRIPT" "$PART"
CODE=$?
echo "python exit code $CODE | $(date)"
mkdir -p 06_runs/results/$RUN_ID/slurm_logs
cp logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out 06_runs/results/$RUN_ID/slurm_logs/
rm -rf /tmp/$USER/hf_$SLURM_JOB_ID
exit $CODE
