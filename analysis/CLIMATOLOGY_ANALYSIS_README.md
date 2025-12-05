# NeuralGCM Climatology Analysis Tools

This directory contains flexible Python scripts for analyzing and plotting temperature and precipitation climatology from NeuralGCM climate simulations with different temporal resolutions.

## Scripts Overview

### 1. `plot_climatology.py` - Single Run Analysis
Analyzes a single NeuralGCM run and generates comprehensive climatology plots.

**Features:**
- Works with any temporal resolution (3-hourly, daily, 10-day, etc.)
- Automatic detection of data structure and variables
- Flexible time period selection
- Multiple plot types: maps, seasonal cycles, time series, zonal means

### 2. `compare_runs.py` - Multi-Run Comparison
Compares climatology from multiple NeuralGCM runs side-by-side.

**Features:**
- Side-by-side comparison maps
- Difference plots relative to control run
- Zonal mean comparisons
- Statistical summary tables

## Installation Requirements

```bash
# Required packages
pip install xarray zarr numpy matplotlib cartopy
# or with conda
conda install xarray zarr numpy matplotlib cartopy -c conda-forge
```

## Usage Examples

### Single Run Analysis

#### Basic usage - analyze entire dataset:
```bash
python plot_climatology.py --input neuralgcm_test_no_fix.zarr
```

#### Analyze specific years (e.g., years 5-15 to avoid spin-up):
```bash
python plot_climatology.py --input neuralgcm_test_no_fix.zarr --years 5-15
```

#### Custom output directory:
```bash
python plot_climatology.py --input neuralgcm_test_no_fix.zarr \
                           --output my_figures/ \
                           --years 5-15
```

#### With filename prefix (useful for organizing multiple runs):
```bash
python plot_climatology.py --input run1_3hourly.zarr \
                           --prefix run1_3h_ \
                           --years 5-15
```

### Multiple Run Comparison

#### Compare three different runs:
```bash
python compare_runs.py --runs run1.zarr run2.zarr run3.zarr \
                       --names "Control" "2K Warming" "4K Warming"
```

#### Compare with specific time period:
```bash
python compare_runs.py --runs control.zarr warm2k.zarr warm4k.zarr \
                       --names "Control" "2K" "4K" \
                       --years 5-15 \
                       --output figures/warming_comparison/
```

#### Use different reference run for differences:
```bash
python compare_runs.py --runs run1.zarr run2.zarr run3.zarr \
                       --names "ERA5" "NeuralGCM" "Modified" \
                       --reference 0  # Use first run (ERA5) as reference
```

## Batch Analysis Example

For analyzing multiple runs systematically, create a batch script:

```bash
#!/bin/bash
# analyze_all_runs.sh

# Define your runs
RUNS=(
    "outputs/neuralgcm_control_20yr.zarr"
    "outputs/neuralgcm_warm2k_20yr.zarr"
    "outputs/neuralgcm_warm4k_20yr.zarr"
    "outputs/neuralgcm_3hourly_10yr.zarr"
    "outputs/neuralgcm_daily_20yr.zarr"
)

NAMES=(
    "control"
    "warm2k"
    "warm4k"
    "3hourly"
    "daily"
)

YEARS="5-15"  # Analyze years 5-15 to avoid spin-up

# Analyze each run individually
echo "Analyzing individual runs..."
for i in ${!RUNS[@]}; do
    echo "Processing ${NAMES[$i]}..."
    python plot_climatology.py \
        --input "${RUNS[$i]}" \
        --output "figures/${NAMES[$i]}/" \
        --prefix "${NAMES[$i]}_" \
        --years "$YEARS"
done

# Compare warming scenarios
echo "Comparing warming scenarios..."
python compare_runs.py \
    --runs "${RUNS[0]}" "${RUNS[1]}" "${RUNS[2]}" \
    --names "Control" "2K Warming" "4K Warming" \
    --output "figures/warming_comparison/" \
    --years "$YEARS"

# Compare temporal resolutions
echo "Comparing temporal resolutions..."
python compare_runs.py \
    --runs "${RUNS[3]}" "${RUNS[4]}" "${RUNS[0]}" \
    --names "3-hourly" "Daily" "10-day" \
    --output "figures/resolution_comparison/" \
    --years "$YEARS"

echo "Analysis complete!"
```

Make it executable and run:
```bash
chmod +x analyze_all_runs.sh
./analyze_all_runs.sh
```

## Output Files

### From `plot_climatology.py`:

1. **`temperature_map.png`** - Spatial distribution of surface temperature
2. **`precipitation_map.png`** - Spatial distribution of precipitation
3. **`seasonal_cycle.png`** - Monthly seasonal cycle plots
4. **`timeseries.png`** - Full time series of monthly means
5. **`zonal_mean.png`** - Latitude profiles (zonal averages)

### From `compare_runs.py`:

1. **`temperature_comparison.png`** - Side-by-side temperature maps
2. **`temperature_differences.png`** - Difference maps relative to reference
3. **`precipitation_comparison.png`** - Side-by-side precipitation maps
4. **`zonal_comparison.png`** - Overlaid zonal mean profiles
5. **`statistics.txt`** - Summary statistics for all runs

## Understanding the Scripts

### Key Features

#### Automatic Resolution Detection
The scripts automatically detect temporal resolution:
- Analyzes time step intervals
- Reports in hours or days
- Works with irregular time steps

#### Flexible Time Period Selection
```python
# Years are 1-indexed
--years 5-15  # Analyzes years 5 through 15 (inclusive)
--years 1-20  # Full 20-year simulation
--years 10-10 # Just year 10
```

#### Variable Detection
Automatically finds and uses:
- Temperature: `temperature` (selects surface level if 3D)
- Precipitation: `precipitation_cumulative_mean`, `precipitation`, or `precip`

### Data Structure Assumptions

The scripts expect zarr datasets with:
- `time` dimension
- `latitude`, `longitude` dimensions
- Optional `level` dimension (will select lowest level/1000 hPa)
- Temperature in Kelvin
- Precipitation in m/s (converted to mm/day in plots)

## Advanced Usage

### Using as Python Module

```python
from plot_climatology import ClimatologyAnalyzer

# Initialize
analyzer = ClimatologyAnalyzer(
    zarr_path='my_run.zarr',
    output_dir='figures/',
    verbose=True
)

# Load and analyze
analyzer.load_data()
ds_subset = analyzer.select_time_period(start_year=5, end_year=15)
climatology = analyzer.compute_climatology(ds_subset)

# Generate specific plots
analyzer.plot_temperature_maps(climatology, prefix='test_')
analyzer.plot_seasonal_cycle(climatology)

# Or generate all plots
analyzer.plot_all(ds_subset, prefix='my_run_', title_suffix=' (Years 5-15)')
```

### Custom Comparisons

```python
from compare_runs import RunComparator

# Initialize
comparator = RunComparator(
    run_paths=['run1.zarr', 'run2.zarr', 'run3.zarr'],
    run_names=['Control', 'Experiment 1', 'Experiment 2'],
    output_dir='figures/comparison/'
)

# Load and compare
comparator.load_all_runs(year_slice='5-15')

# Generate specific plots
comparator.plot_temperature_comparison(title_suffix=' (Years 5-15)')
comparator.plot_temperature_differences(reference_idx=0)  # Use Control as reference
comparator.plot_statistics_table()
```

## Troubleshooting

### Issue: NaN values in plots
**Solution:** Use `--years` to select a stable period, avoiding the end of simulations where models may become unstable.

```bash
# Instead of analyzing the full run:
python plot_climatology.py --input unstable_run.zarr --years 1-10
```

### Issue: Variables not found
**Solution:** Check your dataset variables:
```python
import xarray as xr
ds = xr.open_zarr('my_run.zarr')
print(list(ds.data_vars))  # See available variables
```

Modify the scripts to use your variable names, or rename variables:
```python
ds = ds.rename({'temp': 'temperature', 'precip': 'precipitation'})
```

### Issue: Memory errors with high-resolution data
**Solution:** 
1. Use dask chunking (xarray does this automatically with zarr)
2. Reduce the time period analyzed with `--years`
3. Process runs separately instead of comparing all at once

### Issue: Wrong precipitation units
The scripts assume precipitation is in m/s and convert to mm/day (multiply by 86400).

If your data is already in mm/day, modify the conversion factor in the scripts:
```python
# Change this line:
precip_data = precip_clim * 86400  # m/s to mm/day
# To:
precip_data = precip_clim * 1  # Already in mm/day
```

## Tips for Best Results

1. **Avoid spin-up period**: Climate models typically need 1-5 years to spin up. Use `--years 5-15` or similar.

2. **Choose stable periods**: Check time series plots first to identify periods without NaN values or instabilities.

3. **Consistent time periods**: When comparing runs, always use the same `--years` range.

4. **Resolution considerations**: 
   - 3-hourly data: Great for weather details, but creates large files
   - Daily data: Good balance for climate analysis
   - 10-day data: Efficient for long climate simulations

5. **Organize outputs**: Use prefixes and separate directories for different experiments:
   ```bash
   python plot_climatology.py --input run1.zarr --output figs/run1/ --prefix run1_
   python plot_climatology.py --input run2.zarr --output figs/run2/ --prefix run2_
   ```

## Command-Line Help

Get detailed help for any script:

```bash
python plot_climatology.py --help
python compare_runs.py --help
```

## Integration with Analysis Notebooks

These scripts complement the Jupyter notebook analysis workflow:

1. Use scripts for systematic batch processing
2. Use notebooks for interactive exploration
3. Import script classes in notebooks for custom analysis:

```python
# In Jupyter notebook
from plot_climatology import ClimatologyAnalyzer
analyzer = ClimatologyAnalyzer('my_run.zarr')
analyzer.load_data()
# Now do custom analysis...
```

## Citation

If you use these scripts in your research, please cite the NeuralGCM paper and acknowledge the analysis tools.

## Support

For issues or questions:
1. Check this README
2. Review the example scripts and outputs
3. Examine the code comments in `plot_climatology.py` and `compare_runs.py`
4. Modify the scripts for your specific needs - they're designed to be flexible!

