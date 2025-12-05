#!/bin/bash
#SBATCH --job-name=ngcm_warming
#SBATCH --partition=general
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --output=/stage/risigroup/qingqi/NeuralGCM/slurm_logs/ngcm_warming_%j.out
#SBATCH --error=/stage/risigroup/qingqi/NeuralGCM/slurm_logs/ngcm_warming_%j.err

echo "hi"
source /home/qingqi/miniconda3/bin/activate neuralgcm

# Resource notes:
# - Using 2 GPUs (proven to work on this cluster)
# - Adjust --gres=gpu:N if more GPUs available
# - Memory: 128GB for safety

set -euo pipefail

# NeuralGCM 20-year simulations with SST warming scenarios

echo "=========================================="
echo "NeuralGCM Warming Scenarios (0K, 2K, 4K)"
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

# Scenario 1: Baseline (0K warming)
echo ""
echo "=== Scenario 1: 0K Warming (Baseline) ==="
python run_neuralgcm_simple.py \
    --model v1_precip/stochastic_precip_2_8_deg.pkl \
    --years 20 \
    --start-year 2001 \
    --fix-surface-pressure \
    --warming 0.0 \
    --output output_fixed/neuralgcm_0K_warming.zarr \
    --save-freq-days 1 \
    --dt-hours 6 \
    --seed 42

echo ""
echo "Scenario 1 completed: $(date)"

# Scenario 2: 2K warming
echo ""
echo "=== Scenario 2: 2K Warming ==="
python run_neuralgcm_simple.py \
    --model v1_precip/stochastic_precip_2_8_deg.pkl \
    --years 20 \
    --start-year 2001 \
    --fix-surface-pressure \
    --warming 2.0 \
    --output output_fixed/neuralgcm_2K_warming.zarr \
    --save-freq-days 1 \
    --dt-hours 6 \
    --seed 42

echo ""
echo "Scenario 2 completed: $(date)"

# Scenario 3: 4K warming
echo ""
echo "=== Scenario 3: 4K Warming ==="
python run_neuralgcm_simple.py \
    --model v1_precip/stochastic_precip_2_8_deg.pkl \
    --years 20 \
    --start-year 2001 \
    --fix-surface-pressure \
    --warming 4.0 \
    --output output_fixed/neuralgcm_4K_warming.zarr \
    --save-freq-days 1 \
    --dt-hours 6 \
    --seed 42

echo ""
echo "Scenario 3 completed: $(date)"

echo ""
echo "=========================================="
echo "All warming scenarios completed: $(date)"
echo "=========================================="
echo ""
echo "Output files:"
ls -lh output_fixed/*.zarr 2>/dev/null || echo "  (Zarr directories created)"

