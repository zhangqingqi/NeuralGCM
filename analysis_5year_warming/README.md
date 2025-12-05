# 5-Year Warming Scenario Analysis

This directory contains comprehensive analysis scripts for NeuralGCM warming simulations, including temperature, specific humidity, and zonal wind analyses.

## Available Datasets

- `0K` - Baseline (no warming)
- `2K` - 2 Kelvin warming scenario
- `4K` - 4 Kelvin warming scenario

## Analysis Scripts

### 1. Temperature Analysis (`analyze_warming_5yr.py`)

Analyzes surface temperature from the simulations.

**Outputs:**
- Monthly global mean temperature time series (with trend line)
- Mean surface temperature map for last year (year 5)

**Usage:**
```bash
python analyze_warming_5yr.py 0K    # Single scenario
python analyze_warming_5yr.py 2K
python analyze_warming_5yr.py 4K
```

### 2. Specific Humidity Analysis (`analyze_humidity_5yr.py`)

Analyzes near-surface specific humidity.

**Outputs:**
- Monthly global mean specific humidity time series (with trend line)
- Mean specific humidity map for last year (year 5)
- Comparison plot of all three scenarios

**Usage:**
```bash
python analyze_humidity_5yr.py 0K   # Single scenario
python analyze_humidity_5yr.py all  # All scenarios + comparison
```

### 3. Zonal Wind Analysis (`analyze_zonal_wind_5yr.py`)

Analyzes zonal mean (longitude-averaged) zonal wind vertical profiles.

**Outputs:**
- Zonal wind cross-section (latitude vs pressure) for each scenario
- Side-by-side comparison of all scenarios
- Anomaly plots (differences from baseline)

**Usage:**
```bash
python analyze_zonal_wind_5yr.py 0K   # Single scenario
python analyze_zonal_wind_5yr.py all  # All scenarios + comparisons
```

## Quick Start Scripts

### Run Individual Analyses

```bash
# Temperature only
bash run_all_analyses.sh

# Humidity only
bash run_humidity_analysis.sh

# Zonal wind only
bash run_wind_analysis.sh
```

### Run Complete Analysis

```bash
# Run all three analyses at once
bash run_complete_analysis.sh
```

This will process all three warming scenarios and generate all plots.

## Output Files

After running the complete analysis, you will have:

### Temperature
- `monthly_temp_timeseries_0K.png`
- `monthly_temp_timeseries_2K.png`
- `monthly_temp_timeseries_4K.png`
- `temp_map_year5_0K.png`
- `temp_map_year5_2K.png`
- `temp_map_year5_4K.png`

### Specific Humidity
- `monthly_humidity_timeseries_0K.png`
- `monthly_humidity_timeseries_2K.png`
- `monthly_humidity_timeseries_4K.png`
- `humidity_map_year5_0K.png`
- `humidity_map_year5_2K.png`
- `humidity_map_year5_4K.png`
- `comparison_humidity_timeseries.png` - All scenarios overlaid

### Zonal Wind
- `zonal_wind_profile_0K.png` - Lat-pressure cross-section for 0K
- `zonal_wind_profile_2K.png` - Lat-pressure cross-section for 2K
- `zonal_wind_profile_4K.png` - Lat-pressure cross-section for 4K
- `comparison_zonal_wind_profiles.png` - Side-by-side comparison
- `anomaly_zonal_wind_profiles.png` - Differences from baseline

## Technical Details

### Data Processing

- **Time Steps**: Uses first 2000 time steps (~5 years of 6-hourly data)
- **Last Year**: Defined as last 20% of data (last 400 steps)
- **Monthly Average**: Groups every 120 time steps (6-hourly × 30 days ≈ 1 month)
- **Time Alignment**: Automatically handles running simulations with mismatched time dimensions

### Variables Used

- **Temperature**: `temperature` at surface level (1000 hPa)
- **Specific Humidity**: `specific_humidity` at surface level (1000 hPa)
- **Zonal Wind**: `u_component_of_wind` at all vertical levels

### Averaging Methods

- **Global Mean**: Properly weighted by cosine of latitude
- **Zonal Mean**: Averaged over all longitudes
- **Time Mean**: Averaged over specified time period

## Advanced Options

All scripts support custom input/output directories:

```bash
# Specify custom directories
python analyze_warming_5yr.py 0K --input-dir /path/to/zarr --output-dir /path/to/output

# Apply to all scripts
python analyze_humidity_5yr.py all --input-dir ../output_fixed --output-dir ./results
python analyze_zonal_wind_5yr.py all --input-dir ../output_fixed --output-dir ./results
```

## Requirements

The scripts require the following Python packages:
- `numpy`
- `xarray`
- `matplotlib`
- `cartopy`
- `zarr`
- `pandas`

These should already be installed in your `neuralgcm` conda environment.

## Notes

- All scripts handle incomplete/running simulations automatically
- Plots are saved at 200 DPI for publication quality
- Temperature is converted from Kelvin to Celsius
- Specific humidity is converted from kg/kg to g/kg for easier interpretation
- Zonal wind profiles use log-pressure scale for vertical axis
- Comparison plots use consistent color scales for easy comparison




