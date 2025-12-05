#!/bin/bash
#SBATCH --job-name=ngcm_warm2
#SBATCH --partition=general
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --output=/stage/risigroup/qingqi/NeuralGCM/slurm_logs/ngcm_warm2.%j.out
#SBATCH --error=/stage/risigroup/qingqi/NeuralGCM/slurm_logs/ngcm_warm2.%j.err

set -euo pipefail

echo "=== Job started at $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPUs allocated: $SLURM_GPUS_ON_NODE"
echo ""

# Setup environment
echo "Activating conda environment..."
# Initialize conda (run once per shell)
source /home/qingqi/miniconda3/bin/activate neuralgcm
echo "Conda environment activated: $CONDA_DEFAULT_ENV"
which python
python --version
echo ""

# Change to project directory
cd /stage/risigroup/qingqi/NeuralGCM
echo "Working directory: $(pwd)"
echo ""

# Run simulation
echo "Running simulation: warm2 (warming=2K)"
python /stage/risigroup/qingqi/NeuralGCM/run_neuralgcm_slurm_multi.py --total-warming-k 2 --run-name warm2 --years 21 --days-per-chunk 30 --precip-freq-h 3 --output-dir /stage/risigroup/qingqi/NeuralGCM/outputs --num-devices 2 --save-selected-only --selected-variables precipitation_cumulative_mean evaporation geopotential temperature specific_humidity

echo ""
echo "=== Job completed at $(date) ==="
