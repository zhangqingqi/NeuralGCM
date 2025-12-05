#!/bin/bash
#SBATCH --dependency=singleton
#SBATCH --chdir=/stage/risigroup/qingqi/NeuralGCM
#SBATCH --mail-user=qingqi@uchicago.edu
#SBATCH --mail-type=FAIL
#SBATCH --job-name=ngcm_0K
#SBATCH --partition=general
#SBATCH --nodelist=g002,g003,g004,g005,j001-ds,j002-ds,j003-ds,l001,i001-ds
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --output=/stage/risigroup/qingqi/NeuralGCM/slurm_logs/ngcm_0K_%j.out
#SBATCH --error=/stage/risigroup/qingqi/NeuralGCM/slurm_logs/ngcm_0K_%j.err


source /home/qingqi/miniconda3/bin/activate neuralgcm

# Resource notes:
# - Using 2 GPUs (proven to work on this cluster)
# - Adjust --gres=gpu:N if more GPUs available
# - Memory: 128GB for safety

set -euo pipefail

echo "=========================================="
echo "NeuralGCM 0K Warming (Baseline)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPUs allocated: $SLURM_GPUS_ON_NODE"
echo "Started: $(date)"
echo "=========================================="
echo ""

echo "Conda environment activated: $CONDA_DEFAULT_ENV"
which python
python --version
echo ""

# Navigate to working directory
cd /stage/risigroup/qingqi/NeuralGCM
echo "Working directory: $(pwd)"
echo ""

# Create output directory
mkdir -p output_fixed
echo "Output directory: output_fixed/"
echo ""

# Run 0K warming scenario
echo "=== Running 0K Warming (Baseline) ==="
python run_neuralgcm_simple.py \
    --model v1_precip/stochastic_precip_2_8_deg.pkl \
    --years 20 \
    --start-year 2001 \
    --fix-surface-pressure \
    --warming 0.0 \
    --output output_fixed/neuralgcm_0K_warming.zarr \
    --save-freq-days 1 \
    --chunk-days 90 \
    --dt-hours 6 \
    --seed 42

echo ""
echo "=========================================="
echo "0K warming scenario completed: $(date)"
echo "=========================================="

