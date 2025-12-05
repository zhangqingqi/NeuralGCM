#!/bin/bash
# Run complete analysis (temperature + humidity + zonal wind) for all warming scenarios

echo "=========================================="
echo "Running Complete 5-Year Climate Analysis"
echo "=========================================="
echo ""

# Make scripts executable
chmod +x analyze_warming_5yr.py
chmod +x analyze_humidity_5yr.py
chmod +x analyze_zonal_wind_5yr.py

echo "STEP 1: Temperature Analysis"
echo "----------------------------------------"
echo "Processing 0K warming scenario..."
python analyze_warming_5yr.py 0K
echo ""

echo "Processing 2K warming scenario..."
python analyze_warming_5yr.py 2K
echo ""

echo "Processing 4K warming scenario..."
python analyze_warming_5yr.py 4K
echo ""

echo ""
echo "STEP 2: Specific Humidity Analysis"
echo "----------------------------------------"
echo "Analyzing all scenarios..."
python analyze_humidity_5yr.py all
echo ""

echo ""
echo "STEP 3: Zonal Wind Analysis"
echo "----------------------------------------"
echo "Analyzing all scenarios..."
python analyze_zonal_wind_5yr.py all
echo ""

echo "=========================================="
echo "Complete analysis finished!"
echo "=========================================="
echo ""
echo "Output files in this directory:"
echo ""
echo "Temperature:"
echo "  - monthly_temp_timeseries_*.png"
echo "  - temp_map_year5_*.png"
echo ""
echo "Specific Humidity:"
echo "  - monthly_humidity_timeseries_*.png"
echo "  - humidity_map_year5_*.png"
echo "  - comparison_humidity_timeseries.png"
echo ""
echo "Zonal Wind:"
echo "  - zonal_wind_profile_*.png"
echo "  - comparison_zonal_wind_profiles.png"
echo "  - anomaly_zonal_wind_profiles.png"
echo ""
echo "=========================================="

