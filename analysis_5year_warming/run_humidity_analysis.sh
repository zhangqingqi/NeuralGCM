#!/bin/bash
# Run humidity analysis for all three warming scenarios

echo "=========================================="
echo "Running 5-Year Humidity Analysis"
echo "=========================================="
echo ""

# Make sure the script is executable
chmod +x analyze_humidity_5yr.py

# Option 1: Run all at once (recommended)
echo "Analyzing all scenarios at once..."
python analyze_humidity_5yr.py all

# Option 2: Run individually (uncomment if needed)
# echo "Processing 0K warming scenario..."
# python analyze_humidity_5yr.py 0K
# echo ""
# 
# echo "Processing 2K warming scenario..."
# python analyze_humidity_5yr.py 2K
# echo ""
# 
# echo "Processing 4K warming scenario..."
# python analyze_humidity_5yr.py 4K
# echo ""

echo ""
echo "=========================================="
echo "Humidity analysis complete!"
echo "Check this directory for output plots:"
echo "  - monthly_humidity_timeseries_*.png"
echo "  - humidity_map_year5_*.png"
echo "  - comparison_humidity_timeseries.png"
echo "=========================================="




