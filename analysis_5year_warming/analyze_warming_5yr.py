#!/usr/bin/env python3
"""
Analyze 5-year warming simulation data from NeuralGCM.
Processes one dataset at a time and generates:
1. Monthly global mean temperature time series
2. Mean temperature map for the last year (year 5)
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import zarr
import argparse
import os
from datetime import datetime
import pandas as pd

def load_zarr_dataset(zarr_path):
    """Load only necessary variables from zarr dataset (time, temperature, coordinates)."""
    print(f"Loading data from {zarr_path}...")
    
    # Open zarr group
    zgroup = zarr.open_group(zarr_path, mode='r')
    
    # Variables we need to load
    required_vars = ['temperature', 'time', 'sim_time', 'latitude', 'longitude', 'level']
    
    print(f"  Loading only required variables: {required_vars}")
    
    var_dict = {}
    coords_dict = {}
    
    # First pass: load all variables and find minimum time length
    time_lengths = {}
    
    for key in required_vars:
        if key not in zgroup:
            if key == 'sim_time':
                print(f"  Warning: {key} not found, will skip")
                continue
            elif key == 'level':
                print(f"  Warning: {key} not found, assuming 2D data")
                continue
            else:
                print(f"  Warning: Required variable {key} not found!")
                continue
        
        try:
            zarr_arr = zgroup[key]
            attrs = dict(zarr_arr.attrs) if hasattr(zarr_arr, 'attrs') else {}
            dims = attrs.get('_ARRAY_DIMENSIONS', [])
            
            # Load data
            data = np.array(zarr_arr)
            
            # Track time dimension lengths
            if 'time' in dims:
                time_idx = dims.index('time')
                time_lengths[key] = data.shape[time_idx]
            
            # Separate coordinates from data variables
            if key in ['time', 'latitude', 'longitude', 'level', 'sim_time']:
                coords_dict[key] = (dims, data)
            else:
                var_dict[key] = (dims, data)
            
            print(f"  ✓ Loaded {key}: shape={data.shape}, dims={dims}")
        
        except Exception as ex:
            print(f"  Warning: Could not load {key}: {ex}")
    
    # Find minimum time length (simulation may still be running)
    if time_lengths:
        min_time_length = min(time_lengths.values())
        print(f"\n  Time dimension mismatch detected: {time_lengths}")
        print(f"  Using minimum time length: {min_time_length} (simulation still running)")
        
        # Slice all variables with time dimension to min_time_length
        for name, (dims, data) in list(coords_dict.items()):
            if 'time' in dims:
                time_idx = dims.index('time')
                slices = [slice(None)] * len(data.shape)
                slices[time_idx] = slice(0, min_time_length)
                coords_dict[name] = (dims, data[tuple(slices)])
        
        for name, (dims, data) in list(var_dict.items()):
            if 'time' in dims:
                time_idx = dims.index('time')
                slices = [slice(None)] * len(data.shape)
                slices[time_idx] = slice(0, min_time_length)
                var_dict[name] = (dims, data[tuple(slices)])
        
        print(f"  ✓ Aligned all variables to {min_time_length} time steps")
    
    # Reconstruct dataset
    coord_das = {}
    for name, (dims, data) in coords_dict.items():
        coord_das[name] = xr.DataArray(data, dims=dims)
    
    var_das = {}
    for name, (dims, data) in var_dict.items():
        var_coords = {}
        for dim in dims:
            if dim in coord_das:
                var_coords[dim] = coord_das[dim]
        var_das[name] = xr.DataArray(data, dims=dims, coords=var_coords)
    
    ds = xr.Dataset(var_das, coords=coord_das)
    print("  Successfully loaded dataset with aligned dimensions")
    return ds

def extract_5_years(ds, n_steps=2000):
    """Extract first N time steps (default 2000 for ~5 years of 6-hourly data)."""
    print(f"\nExtracting first {n_steps} time steps...")
    
    # Check if we have time coordinate
    if 'time' not in ds.coords:
        print("  Warning: No 'time' coordinate found, using all available data")
        return ds
    
    time = ds.time
    print(f"  Total available time steps: {len(time)}")
    
    # Take first n_steps
    n_steps_actual = min(n_steps, len(time))
    ds_5yr = ds.isel(time=slice(0, n_steps_actual))
    
    print(f"  Extracted first {n_steps_actual} time steps")
    
    # Print time range if sim_time is available
    if 'sim_time' in ds_5yr.coords and len(ds_5yr.sim_time) > 0:
        sim_start = float(ds_5yr.sim_time.min())
        sim_end = float(ds_5yr.sim_time.max())
        print(f"  Simulation time range: {sim_start:.1f} to {sim_end:.1f}")
    
    return ds_5yr

def calculate_monthly_global_mean(ds, steps_per_month=120):
    """Calculate monthly global mean temperature by grouping time steps.
    
    Args:
        ds: xarray Dataset
        steps_per_month: Number of time steps per month (default 120 for 6-hourly data)
    """
    print("\nCalculating monthly global mean temperature...")
    
    # Get temperature
    temp = ds['temperature']
    print(f"  Temperature shape: {temp.shape}")
    
    # Select surface level (last level = 1000 hPa)
    if 'level' in temp.dims:
        temp = temp.isel(level=-1)
        print("  Selected surface level (1000 hPa)")
    
    # Convert to Celsius
    temp_c = temp - 273.15
    
    # Calculate global mean for each time step
    # Weight by cosine of latitude for proper global averaging
    lat = temp_c.latitude
    weights = np.cos(np.deg2rad(lat))
    weights = weights / weights.sum()
    
    # Broadcast weights to match temperature dimensions
    temp_weighted = temp_c.weighted(xr.DataArray(weights, dims=['latitude']))
    global_mean = temp_weighted.mean(dim=['longitude', 'latitude'])
    
    print(f"  Total time steps: {len(global_mean)}")
    
    # Group by months (every steps_per_month time steps)
    n_steps = len(global_mean)
    n_months = n_steps // steps_per_month
    
    if n_months > 0:
        # Truncate to complete months
        truncate_steps = n_months * steps_per_month
        global_mean_truncated = global_mean.isel(time=slice(0, truncate_steps))
        
        # Reshape and average over each month
        monthly_data = []
        for i in range(n_months):
            start_idx = i * steps_per_month
            end_idx = (i + 1) * steps_per_month
            month_mean = global_mean.isel(time=slice(start_idx, end_idx)).mean()
            monthly_data.append(float(month_mean))
        
        monthly_mean = xr.DataArray(
            monthly_data,
            coords={'month': np.arange(n_months)},
            dims=['month']
        )
        print(f"  Grouped into {len(monthly_mean)} monthly values (using {steps_per_month} steps per month)")
        return monthly_mean
    else:
        # Not enough data for monthly grouping, return raw data
        print("  Not enough data for monthly grouping, returning raw time series")
        return global_mean

def get_last_year_mean(ds):
    """Get mean temperature for the last year (last ~20% of data)."""
    print("\nCalculating mean temperature for last year...")
    
    # Get temperature
    temp = ds['temperature']
    
    # Select surface level
    if 'level' in temp.dims:
        temp = temp.isel(level=-1)
    
    # Convert to Celsius
    temp_c = temp - 273.15
    
    # Take last 20% of data as approximate last year (for 2000 steps, last 400 steps)
    n_steps = len(temp_c.time)
    last_year_start = int(n_steps * 0.8)
    last_year_data = temp_c.isel(time=slice(last_year_start, None))
    
    # Calculate time mean
    temp_last_year_mean = last_year_data.mean(dim='time')
    print(f"  Used last {len(last_year_data.time)} time steps (out of {n_steps} total)")
    print(f"  Global mean for last year: {float(temp_last_year_mean.mean()):.2f}°C")
    
    return temp_last_year_mean

def plot_monthly_timeseries(monthly_mean, dataset_name, output_dir):
    """Plot monthly global mean temperature time series."""
    print("\nPlotting monthly time series...")
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Determine x-axis
    if 'month' in monthly_mean.coords:
        x_data = monthly_mean.month.values
        xlabel = 'Month (since start)'
    elif np.issubdtype(monthly_mean.time.dtype, np.datetime64):
        x_data = monthly_mean.time.values
        xlabel = 'Time'
    else:
        x_data = np.arange(len(monthly_mean))
        xlabel = 'Month'
    
    y_data = monthly_mean.values
    
    # Plot
    ax.plot(x_data, y_data, linewidth=2.5, color='darkred', marker='o', 
            markersize=4, alpha=0.8)
    
    # Add trend line
    z = np.polyfit(np.arange(len(y_data)), y_data, 1)
    p = np.poly1d(z)
    ax.plot(x_data, p(np.arange(len(y_data))), "--", 
            color='blue', linewidth=2, alpha=0.6, label=f'Trend: {z[0]:.3f}°C/month')
    
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel('Global Mean Surface Temperature (°C)', fontsize=12, fontweight='bold')
    ax.set_title(f'Monthly Global Mean Temperature - {dataset_name}\n(First 5 Years)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'monthly_temp_timeseries_{dataset_name}.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def plot_temperature_map(temp_map, dataset_name, output_dir):
    """Plot mean temperature map for last year."""
    print("\nPlotting temperature map for last year...")
    
    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # Get lon/lat
    lon = temp_map.longitude.values
    lat = temp_map.latitude.values
    
    # Create meshgrid for pcolormesh
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    
    # Plot
    vmin, vmax = -50, 40
    im = ax.pcolormesh(lon_2d, lat_2d, temp_map.T, 
                       transform=ccrs.PlateCarree(),
                       cmap='RdBu_r', vmin=vmin, vmax=vmax,
                       shading='auto')
    
    # Add features
    ax.coastlines(linewidth=0.8, color='black')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='gray')
    ax.add_feature(cfeature.LAND, facecolor='none', edgecolor='face')
    
    # Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', 
                     alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', 
                       pad=0.05, shrink=0.8)
    cbar.set_label('Surface Temperature (°C)', fontsize=12, fontweight='bold')
    
    # Title
    global_mean = float(temp_map.mean())
    ax.set_title(f'Mean Surface Temperature - Last Year (Year 5) - {dataset_name}\n'
                f'Global Mean: {global_mean:.2f}°C', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'temp_map_year5_{dataset_name}.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(
        description='Analyze 5-year warming simulation from NeuralGCM'
    )
    parser.add_argument(
        'dataset',
        choices=['0K', '2K', '4K'],
        help='Which warming scenario to analyze (0K, 2K, or 4K)'
    )
    parser.add_argument(
        '--input-dir',
        default='../output_fixed',
        help='Directory containing zarr datasets (default: ../output_fixed)'
    )
    parser.add_argument(
        '--output-dir',
        default='.',
        help='Directory for output plots (default: current directory)'
    )
    
    args = parser.parse_args()
    
    # Construct paths
    dataset_name = args.dataset
    zarr_name = f'neuralgcm_{dataset_name}_warming.zarr'
    zarr_path = os.path.join(args.input_dir, zarr_name)
    
    print("=" * 80)
    print(f"ANALYZING {dataset_name} WARMING SCENARIO")
    print("=" * 80)
    
    # Check if zarr exists
    if not os.path.exists(zarr_path):
        print(f"ERROR: Dataset not found at {zarr_path}")
        return
    
    # Load data
    ds = load_zarr_dataset(zarr_path)
    
    print(f"\nDataset info:")
    print(f"  Variables: {list(ds.data_vars)}")
    print(f"  Dimensions: {dict(ds.dims)}")
    
    # Extract first 2000 time steps (~5 years of 6-hourly data)
    ds_5yr = extract_5_years(ds, n_steps=2000)
    
    # Calculate monthly global mean
    monthly_mean = calculate_monthly_global_mean(ds_5yr)
    
    # Get last year mean
    temp_last_year = get_last_year_mean(ds_5yr)
    
    # Create output directory if needed
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Plot monthly time series
    plot_monthly_timeseries(monthly_mean, dataset_name, args.output_dir)
    
    # Plot temperature map for last year
    plot_temperature_map(temp_last_year, dataset_name, args.output_dir)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput files saved to: {args.output_dir}")

if __name__ == '__main__':
    main()

