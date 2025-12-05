#!/usr/bin/env bash
#SBATCH --job-name=ngcm_submit
#SBATCH --output=/stage/risigroup/qingqi/NeuralGCM/submission_logs/submit_%j.out
#SBATCH --error=/stage/risigroup/qingqi/NeuralGCM/submission_logs/submit_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#
# Convenience wrapper to configure and submit multiple NeuralGCM warming runs.
# Adjust the variables below to match the scenarios and Slurm resources you need.
#
# Updated to use run_neuralgcm_slurm_multi.py with multi-GPU support
# Default: 2 GPUs, 32 CPUs, 128GB RAM per job
# Output: Daily data (1 timestep per day, 8 internal steps)

set -euo pipefail

# Create log directories if they don't exist
mkdir -p /stage/risigroup/qingqi/NeuralGCM/submission_logs
mkdir -p /stage/risigroup/qingqi/NeuralGCM/slurm_logs
mkdir -p /stage/risigroup/qingqi/NeuralGCM/slurm_jobs

echo "=== NeuralGCM Submission Started at $(date) ==="

PROJECT_ROOT="/stage/risigroup/qingqi/NeuralGCM"
PY_SCRIPT="$PROJECT_ROOT/run_neuralgcm_slurm_multi.py"
SLURM_JOBS_DIR="$PROJECT_ROOT/slurm_jobs"
SLURM_LOGS_DIR="$PROJECT_ROOT/slurm_logs"

# -------- Simulation knobs ---------------------------------------------------
YEARS=21
DAYS_PER_CHUNK=30
PRECIP_FREQ_H=3
USE_PATTERN_WARMING=false
SAVE_ALL=false
OUTPUT_DIR="$PROJECT_ROOT/outputs"
# Only used when SAVE_ALL=false
SELECTED_VARS=(
  "precipitation_cumulative_mean"
  "evaporation"
  "geopotential"
  "temperature"
  "specific_humidity"
)

# List of scenarios as "<total_warming_k>:<run_name>"
SCENARIOS=(
  "0:warm0"
  "2:warm2"
  "4:warm4"
)

# -------- Slurm defaults -----------------------------------------------------
SLURM_PARTITION="general"
SLURM_TIME="12:00:00"     # 12 hours for 20-year runs
SLURM_GPUS=2              # Use 2 GPUs per job
SLURM_CPUS=32             # 32 CPUs
SLURM_MEM="128G"          # 128GB RAM
SLURM_ACCOUNT=""          # Optional, leave empty if not needed

# -------- Safety checks ------------------------------------------------------
echo "Configuration:"
echo "  Python script: $PY_SCRIPT"
echo "  Years: $YEARS"
echo "  Days per chunk: $DAYS_PER_CHUNK"
echo "  Output dir: $OUTPUT_DIR"
echo "  Slurm partition: $SLURM_PARTITION"
echo "  Slurm time: $SLURM_TIME"
echo "  GPUs: $SLURM_GPUS, CPUs: $SLURM_CPUS, Mem: $SLURM_MEM"
echo "  Scenarios: ${SCENARIOS[@]}"
echo ""

if [[ ! -f "$PY_SCRIPT" ]]; then
  echo "ERROR: Cannot find run_neuralgcm_slurm_multi.py at $PY_SCRIPT" >&2
  exit 1
fi

if [[ "$SAVE_ALL" != "true" && ${#SELECTED_VARS[@]} -eq 0 ]]; then
  echo "ERROR: SELECTED_VARS must contain values when SAVE_ALL=false" >&2
  exit 1
fi

# -------- Submission loop ----------------------------------------------------
for entry in "${SCENARIOS[@]}"; do
  IFS=":" read -r warming run_name <<< "$entry"
  if [[ -z "$warming" || -z "$run_name" ]]; then
    echo "Invalid scenario entry: $entry (expected format '<warming>:<run_name>')" >&2
    exit 1
  fi
  job_name="ngcm_${run_name}"
  sbatch_file="$SLURM_JOBS_DIR/${job_name}.sbatch"
  log_base="$SLURM_LOGS_DIR/${job_name}"

  printf "\n=== Creating sbatch script for warming=%sK as run '%s' ===\n" "$warming" "$run_name"

  # Build Python command arguments
  py_args=(
    --total-warming-k "$warming"
    --run-name "$run_name"
    --years "$YEARS"
    --days-per-chunk "$DAYS_PER_CHUNK"
    --precip-freq-h "$PRECIP_FREQ_H"
    --output-dir "$OUTPUT_DIR"
    --num-devices "$SLURM_GPUS"
  )

  if [[ "$USE_PATTERN_WARMING" == "true" ]]; then
    py_args+=(--pattern-warming)
  fi

  if [[ "$SAVE_ALL" == "true" ]]; then
    py_args+=(--save-all-variables)
  else
    py_args+=(--save-selected-only --selected-variables "${SELECTED_VARS[@]}")
  fi

  # Create sbatch script
  cat > "$sbatch_file" <<EOF
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --time=${SLURM_TIME}
#SBATCH --cpus-per-task=${SLURM_CPUS}
#SBATCH --mem=${SLURM_MEM}
#SBATCH --gres=gpu:${SLURM_GPUS}
#SBATCH --output=${log_base}.%j.out
#SBATCH --error=${log_base}.%j.err
EOF

  # Add account if specified
  if [[ -n "$SLURM_ACCOUNT" ]]; then
    echo "#SBATCH --account=${SLURM_ACCOUNT}" >> "$sbatch_file"
  fi

  # Add job script body
  cat >> "$sbatch_file" <<EOF

set -euo pipefail

echo "=== Job started at \$(date) ==="
echo "Job ID: \$SLURM_JOB_ID"
echo "Node: \$(hostname)"
echo "GPUs allocated: \$SLURM_GPUS_ON_NODE"
echo ""

# Setup environment
echo "Activating conda environment..."
# Initialize conda (run once per shell)
source /home/qingqi/miniconda3/bin/activate neuralgcm
echo "Conda environment activated: \$CONDA_DEFAULT_ENV"
which python
python --version
echo ""

# Change to project directory
cd ${PROJECT_ROOT}
echo "Working directory: \$(pwd)"
echo ""

# Run simulation
echo "Running simulation: ${run_name} (warming=${warming}K)"
python ${PY_SCRIPT} ${py_args[@]}

echo ""
echo "=== Job completed at \$(date) ==="
EOF

  chmod +x "$sbatch_file"
  
  echo "Created sbatch script: $sbatch_file"
  echo "Submitting job..."
  
  # Submit the job
  if sbatch_output=$(sbatch "$sbatch_file" 2>&1); then
    echo "✓ Successfully submitted: $sbatch_output"
  else
    echo "✗ Failed to submit job: $sbatch_output" >&2
    exit 1
  fi
done

echo ""
echo "=== All scenarios processed at $(date) ==="
echo "Check job logs in: $SLURM_LOGS_DIR/"
echo "Check sbatch scripts in: $SLURM_JOBS_DIR/"
