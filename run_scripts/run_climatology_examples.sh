#!/bin/bash
# Example commands for running climatology analysis on different datasets

set -e

echo "=========================================="
echo "NeuralGCM Climatology Analysis Examples"
echo "=========================================="
echo ""

# Make scripts executable
chmod +x plot_climatology.py compare_runs.py

# Example 1: Analyze the test_no_fix dataset
echo "Example 1: Analyzing neuralgcm_test_no_fix.zarr..."
python plot_climatology.py \
    --input neuralgcm_test_no_fix.zarr \
    --output figures/test_no_fix \
    --prefix test_no_fix_ \
    --years 1-10

echo "✓ Complete! Results in figures/test_no_fix/"
echo ""

# Example 2: Analyze the test_with_fix_historic dataset  
echo "Example 2: Analyzing neuralgcm_test_with_fix_historic.zarr..."
python plot_climatology.py \
    --input neuralgcm_test_with_fix_historic.zarr \
    --output figures/test_with_fix \
    --prefix test_with_fix_ \
    --years 1-10

echo "✓ Complete! Results in figures/test_with_fix/"
echo ""

# Example 3: Compare the two runs
echo "Example 3: Comparing both runs..."
python compare_runs.py \
    --runs neuralgcm_test_no_fix.zarr neuralgcm_test_with_fix_historic.zarr \
    --names "No Fix" "With Fix (Historic)" \
    --output figures/comparison_fix_vs_nofix \
    --years 1-10

echo "✓ Complete! Comparison results in figures/comparison_fix_vs_nofix/"
echo ""

echo "=========================================="
echo "All examples complete!"
echo "=========================================="
echo ""
echo "View results:"
echo "  Individual runs: figures/test_no_fix/ and figures/test_with_fix/"
echo "  Comparison: figures/comparison_fix_vs_nofix/"

