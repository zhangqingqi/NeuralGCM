#!/usr/bin/env python3
"""
Analyze 3-hourly NeuralGCM warming simulation data
This script analyzes temperature data from neuralgcm_warming_20yr.zarr
which contains 3-hourly output (not daily) and is not a full 20-year run.
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from datetime import datetime

# Configuration
ZARR_PATH = Path('/stage/risigroup/qingqi/NeuralGCM/neuralgcm_warming_20yr.zarr')
FIG_DIR = Path('figures/3hourly_analysis')
FIG_DIR.mkdir(parents=True, exist_ok=True)

def load_and_inspect_data():
    """Load the 3-hourly data and inspect its structure."""
    print("="*80)
    print("Loading 3-hourly NeuralGCM Data")
    print("="*80)
    
    ds = xr.open_zarr(ZARR_PATH)
    
    print(f"\nDataset structure:")
    print(f"  Variables: {list(ds.data_vars)}")
    print(f"  Dimensions: {dict(ds.dims)}")
    print(f"  Coordinates: {list(ds.coords)}")
    
    print(f"\nAttributes:")
    for key, value in ds.attrs.items():
        print(f"  {key}: {value}")
    
    print(f"\nTime information:")
    print(f"  Time range: {ds.time.min().values} to {ds.time.max().values}")
    print(f"  Number of time steps: {len(ds.time)}")
    
    # Calculate actual duration
    time_diff = ds.time[-1] - ds.time[0]
    print(f"  Duration: {time_diff.values}")
    
    # Check if there's a sim_time coordinate
    if 'sim_time' in ds.coords:
        print(f"\nSimulation time information:")
        print(f"  sim_time range: {ds.sim_time.min().values} to {ds.sim_time.max().values}")
        print(f"  sim_time units: {ds.sim_time.attrs.get('units', 'N/A')}")
    
    print(f"\nTemperature variable:")
    print(ds.temperature)
    print(f"  Levels: {ds.level.values}")
    
    return ds

def analyze_monthly_temperature(ds):
    """Calculate and analyze monthly mean temperature."""
    print("\n" + "="*80)
    print("Computing Monthly Mean Surface Temperature")
    print("="*80)
    
    # Extract surface temperature (1000 hPa, last level)
    temp_surface = ds.temperature.isel(level=-1)
    print(f"\nSurface temperature shape: {temp_surface.shape}")
    print(f"Surface temperature size: {temp_surface.nbytes / 1e9:.2f} GB")
    
    # Resample to monthly means
    print("\nResampling to monthly means (this may take a while)...")
    monthly_temp = temp_surface.resample(time='1M').mean()
    print(f"Monthly temperature shape: {monthly_temp.shape}")
    
    # Calculate global mean
    print("Computing global spatial means...")
    global_monthly = monthly_temp.mean(dim=['longitude', 'latitude'])
    
    # Load into memory
    print("Loading data into memory...")
    global_monthly = global_monthly.compute()
    
    print(f"\nMonthly statistics:")
    print(f"  Number of months: {len(global_monthly)}")
    print(f"  First 5 values (K): {global_monthly[:5].values}")
    print(f"  Last 5 values (K): {global_monthly[-5:].values}")
    
    # Check for NaN values
    nan_count = np.isnan(global_monthly.values).sum()
    print(f"\nNaN values: {nan_count} out of {len(global_monthly)} months")
    
    if nan_count > 0:
        nan_mask = np.isnan(global_monthly.values)
        first_nan_idx = np.where(nan_mask)[0][0]
        print(f"First NaN at month {first_nan_idx}: {global_monthly.time[first_nan_idx].values}")
    
    # Overall statistics
    valid_data = global_monthly[~np.isnan(global_monthly)]
    if len(valid_data) > 0:
        print(f"\nValid data statistics:")
        print(f"  Mean: {float(valid_data.mean()):.2f} K ({float(valid_data.mean())-273.15:.2f} °C)")
        print(f"  Min: {float(valid_data.min()):.2f} K ({float(valid_data.min())-273.15:.2f} °C)")
        print(f"  Max: {float(valid_data.max()):.2f} K ({float(valid_data.max())-273.15:.2f} °C)")
        print(f"  Std: {float(valid_data.std()):.2f} K")
    
    return global_monthly, monthly_temp

def plot_monthly_timeseries(global_monthly):
    """Plot the monthly temperature time series."""
    print("\n" + "="*80)
    print("Creating Monthly Temperature Time Series Plot")
    print("="*80)
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Convert to Celsius
    temp_c = global_monthly - 273.15
    
    # Plot
    ax.plot(global_monthly.time, temp_c, linewidth=2, color='#2E86AB', alpha=0.8)
    
    # Format
    ax.set_xlabel('Time', fontsize=13)
    ax.set_ylabel('Global Mean Surface Temperature (°C)', fontsize=13)
    ax.set_title('Monthly Mean Global Surface Temperature (3-hourly data)', 
                fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Format x-axis dates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45, ha='right')
    
    # Add statistics text
    valid_data = temp_c[~np.isnan(temp_c)]
    if len(valid_data) > 0:
        stats_text = (f'Mean: {float(valid_data.mean()):.2f}°C\n'
                     f'Min: {float(valid_data.min()):.2f}°C\n'
                     f'Max: {float(valid_data.max()):.2f}°C\n'
                     f'Std: {float(valid_data.std()):.2f}°C')
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    output_file = FIG_DIR / 'monthly_temperature_timeseries.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

def plot_daily_temperature_sample(ds, num_days=30):
    """Plot a sample of daily temperature to show 3-hourly resolution."""
    print("\n" + "="*80)
    print(f"Creating Sample {num_days}-Day Temperature Plot (3-hourly)")
    print("="*80)
    
    # Select first num_days of data
    temp_surface = ds.temperature.isel(level=-1)
    num_timesteps = num_days * 8  # 8 timesteps per day (3-hourly)
    temp_sample = temp_surface.isel(time=slice(0, num_timesteps))
    
    # Calculate global mean
    global_sample = temp_sample.mean(dim=['longitude', 'latitude'])
    global_sample = global_sample.compute()
    
    # Convert to Celsius
    temp_c = global_sample - 273.15
    
    fig, ax = plt.subplots(figsize=(16, 6))
    
    ax.plot(global_sample.time, temp_c, linewidth=1.5, 
           marker='o', markersize=3, color='#A23B72', alpha=0.7)
    
    ax.set_xlabel('Time', fontsize=13)
    ax.set_ylabel('Global Mean Surface Temperature (°C)', fontsize=13)
    ax.set_title(f'First {num_days} Days - 3-hourly Resolution', 
                fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Format x-axis
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    output_file = FIG_DIR / f'temperature_3hourly_{num_days}days.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

def analyze_yearly_statistics(ds):
    """Compute and display yearly statistics."""
    print("\n" + "="*80)
    print("Computing Yearly Statistics")
    print("="*80)
    
    temp_surface = ds.temperature.isel(level=-1)
    
    # Resample to yearly means
    yearly_temp = temp_surface.resample(time='1Y').mean()
    yearly_global = yearly_temp.mean(dim=['longitude', 'latitude'])
    yearly_global = yearly_global.compute()
    
    print(f"\nYearly statistics:")
    print(f"  Number of years: {len(yearly_global)}")
    print(f"\nYear-by-year breakdown:")
    
    for i, (time, value) in enumerate(zip(yearly_global.time.values, yearly_global.values)):
        if np.isnan(value):
            print(f"  Year {i+1} ({time}): NaN")
        else:
            print(f"  Year {i+1} ({time}): {value:.2f} K ({value-273.15:.2f} °C)")
    
    return yearly_global

def plot_seasonal_cycle(ds):
    """Plot the seasonal cycle (monthly climatology)."""
    print("\n" + "="*80)
    print("Computing and Plotting Seasonal Cycle")
    print("="*80)
    
    temp_surface = ds.temperature.isel(level=-1)
    
    # Resample to monthly, then group by month
    monthly_temp = temp_surface.resample(time='1M').mean()
    monthly_global = monthly_temp.mean(dim=['longitude', 'latitude'])
    monthly_global = monthly_global.compute()
    
    # Group by month and calculate mean seasonal cycle
    seasonal_cycle = monthly_global.groupby('time.month').mean()
    seasonal_std = monthly_global.groupby('time.month').std()
    
    # Convert to Celsius
    seasonal_cycle_c = seasonal_cycle - 273.15
    seasonal_std_c = seasonal_std
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    months = seasonal_cycle.month.values
    
    # Plot with error bars
    ax.errorbar(months, seasonal_cycle_c, yerr=seasonal_std_c, 
               marker='o', linewidth=2, markersize=8, capsize=5,
               color='#F18F01', alpha=0.8, label='Mean ± Std')
    
    ax.set_xlabel('Month', fontsize=13)
    ax.set_ylabel('Global Mean Surface Temperature (°C)', fontsize=13)
    ax.set_title('Seasonal Cycle of Surface Temperature', fontsize=15, fontweight='bold')
    ax.set_xticks(months)
    ax.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    output_file = FIG_DIR / 'seasonal_cycle.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()
    
    print("\nSeasonal cycle statistics:")
    for month, temp, std in zip(months, seasonal_cycle_c.values, seasonal_std_c.values):
        month_name = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][month-1]
        print(f"  {month_name}: {temp:.2f} ± {std:.2f} °C")

def check_data_continuity(ds):
    """Check if the time series is continuous."""
    print("\n" + "="*80)
    print("Checking Data Continuity")
    print("="*80)
    
    time = ds.time.values
    time_diffs = np.diff(time)
    
    # Convert to hours
    time_diffs_hours = time_diffs / np.timedelta64(1, 'h')
    
    print(f"\nTime step analysis:")
    print(f"  Expected interval: 3 hours")
    print(f"  Median interval: {np.median(time_diffs_hours):.2f} hours")
    print(f"  Min interval: {np.min(time_diffs_hours):.2f} hours")
    print(f"  Max interval: {np.max(time_diffs_hours):.2f} hours")
    
    # Check for gaps
    expected_interval = 3.0
    gaps = np.where(time_diffs_hours > expected_interval * 1.5)[0]
    
    if len(gaps) > 0:
        print(f"\nFound {len(gaps)} time gaps:")
        for i in gaps[:10]:  # Show first 10 gaps
            print(f"  Gap at index {i}: {time_diffs_hours[i]:.2f} hours "
                  f"(from {time[i]} to {time[i+1]})")
        if len(gaps) > 10:
            print(f"  ... and {len(gaps)-10} more gaps")
    else:
        print("\nNo significant time gaps found.")

def main():
    """Main analysis workflow."""
    print("\n" + "="*80)
    print("3-Hourly NeuralGCM Temperature Analysis")
    print("="*80)
    
    # Load and inspect data
    ds = load_and_inspect_data()
    
    # Check data continuity
    check_data_continuity(ds)
    
    # Analyze monthly temperature
    global_monthly, monthly_temp = analyze_monthly_temperature(ds)
    
    # Create plots
    plot_monthly_timeseries(global_monthly)
    plot_daily_temperature_sample(ds, num_days=30)
    plot_seasonal_cycle(ds)
    
    # Yearly statistics
    yearly_global = analyze_yearly_statistics(ds)
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print(f"\nAll figures saved to: {FIG_DIR}")
    print("\nSummary:")
    print(f"  - Warming scenario: {ds.attrs.get('warming_scenario', 'N/A')}")
    print(f"  - Warming per day: {ds.attrs.get('warming_per_day', 'N/A')} K/day")
    print(f"  - Time resolution: 3-hourly")
    print(f"  - Total duration: {len(ds.time)} timesteps")
    print(f"  - Spatial resolution: {len(ds.longitude)}x{len(ds.latitude)} grid")

if __name__ == '__main__':
    main()

