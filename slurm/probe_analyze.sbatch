#!/bin/bash
#SBATCH --job-name=bbo-probe-analyze
#SBATCH --account=p_neurasearch
#SBATCH --licenses=horse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Barnard CPU aggregation, VBS-SBS portfolio analysis, shortcut audit, and plots -> $PROBE_OUT/report
source slurm/common.sh cpu
python -m probe.analyze_probes --in_dir "$PROBE_OUT" --out_dir "$PROBE_OUT/report"
python -m probe.plots --report_dir "$PROBE_OUT/report"
