#!/bin/bash
#SBATCH --job-name=classifier_permutation
#SBATCH --array=0-3
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=bigTiger
#SBATCH --account=devs

set -euo pipefail
mkdir -p logs

module load anaconda3 2>/dev/null || true
source activate mne_stable

PROJECT_DIR="/project/srnepal/eeg-code-anamolies"
SCRIPT_DIR="${PROJECT_DIR}/src/classification"
cd "${SCRIPT_DIR}"

echo "Job array task: ${SLURM_ARRAY_TASK_ID}"
echo "CPUs allocated: ${SLURM_CPUS_PER_TASK}"

case ${SLURM_ARRAY_TASK_ID} in
  0)
    CLF="Linear SVM"
    ;;
  1)
    CLF="RBF SVM"
    ;;
  2)
    CLF="Random Forest"
    ;;
  3)
    CLF="Gradient Boosting"
    ;;
  *)
    echo "No classifier defined for array index ${SLURM_ARRAY_TASK_ID}"
    exit 1
    ;;
esac

echo "Task ${SLURM_ARRAY_TASK_ID}: permutation test for '${CLF}'"
START=$(date +%s)

python classifier_comparison.py \
  --n-permutations 1000 \
  --permutation-classifiers "${CLF}" \
  --output-dir "${PROJECT_DIR}/outputs/classifier_comparison/permutation_${SLURM_ARRAY_TASK_ID}"

END=$(date +%s)
echo "Task ${SLURM_ARRAY_TASK_ID} ('${CLF}') complete in $(( (END-START)/60 )) minutes."
