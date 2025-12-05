#!/bin/bash
# Run analysis for all three warming scenarios

echo "=========================================="
echo "Running 5-Year Warming Analysis"
echo "=========================================="
echo ""

# Make sure the script is executable
chmod +x analyze_warming_5yr.py

# Run for 0K warming
echo "Processing 0K warming scenario..."
python analyze_warming_5yr.py 0K
echo ""

# Run for 2K warming
echo "Processing 2K warming scenario..."
python analyze_warming_5yr.py 2K
echo ""

# Run for 4K warming
echo "Processing 4K warming scenario..."
python analyze_warming_5yr.py 4K
echo ""

echo "=========================================="
echo "All analyses complete!"
echo "Check this directory for output plots."
echo "=========================================="




