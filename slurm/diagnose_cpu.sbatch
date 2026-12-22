#!/bin/bash
#SBATCH --job-name=sel-diagnose-ref
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Barnard. The real GP on the same histories, for every run of $DIAGS ("name=file-prefix ..."), then the report $OUT.
source slurm/common.sh cpu
ARGS=()
for d in $DIAGS; do
  python -m evaluation.diagnose_gp reference --student "$WORK/diagnose/${d#*=}_[0-9]*.jsonl" --workers "$SLURM_CPUS_PER_TASK" \
    --output "$WORK/diagnose/${d#*=}.ref.jsonl"
  ARGS+=(--run "${d%%=*}=$WORK/diagnose/${d#*=}.ref.jsonl")
done
python -m evaluation.diagnose_gp report "${ARGS[@]}" --output "$OUT"
