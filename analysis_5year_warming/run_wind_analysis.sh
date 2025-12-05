#!/bin/bash
# Run zonal wind analysis for all three warming scenarios

echo "=========================================="
echo "Running 5-Year Zonal Wind Analysis"
echo "=========================================="
echo ""

# Make sure the script is executable
chmod +x analyze_zonal_wind_5yr.py

# Run all at once
echo "Analyzing all scenarios..."
python analyze_zonal_wind_5yr.py all

echo ""
echo "=========================================="
echo "Zonal wind analysis complete!"
echo "Check this directory for output plots:"
echo "  - zonal_wind_profile_*.png"
echo "  - comparison_zonal_wind_profiles.png"
echo "  - anomaly_zonal_wind_profiles.png"
echo "=========================================="




