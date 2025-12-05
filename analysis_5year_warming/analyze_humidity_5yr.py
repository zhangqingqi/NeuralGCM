#!/usr/bin/env python3
"""
Analyze 5-year specific humidity data from NeuralGCM warming simulations.
Processes one dataset at a time and generates:
1. Monthly global mean specific humidity time series
2. Mean specific humidity map for the last year (year 5)
3. Anomaly maps comparing to baseline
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
    """Load only necessary variables from zarr dataset."""
    print(f"Loading data from {zarr_path}...")
    
    # Open zarr group
    zgroup = zarr.open_group(zarr_path, mode='r')
    
    # Variables we need to load
    required_vars = ['specific_humidity', 'time', 'sim_time', 'latitude', 'longitude', 'level']
    
    print(f"  Loading required variables: {required_vars}")
    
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
        print(f"  Using minimum time length: {min_time_length}")
        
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

def extract_first_n_steps(ds, n_steps=2000):
    """Extract first N time steps."""
    print(f"\nExtracting first {n_steps} time steps...")
    
    if 'time' not in ds.coords:
        print("  Warning: No 'time' coordinate found, using all available data")
        return ds
    
    time = ds.time
    print(f"  Total available time steps: {len(time)}")
    
    # Take first n_steps
    n_steps_actual = min(n_steps, len(time))
    ds_extracted = ds.isel(time=slice(0, n_steps_actual))
    
    print(f"  Extracted first {n_steps_actual} time steps")
    
    if 'sim_time' in ds_extracted.coords and len(ds_extracted.sim_time) > 0:
        sim_start = float(ds_extracted.sim_time.min())
        sim_end = float(ds_extracted.sim_time.max())
        print(f"  Simulation time range: {sim_start:.1f} to {sim_end:.1f}")
    
    return ds_extracted

def calculate_monthly_global_mean(ds, steps_per_month=120):
    """Calculate monthly global mean specific humidity."""
    print("\nCalculating monthly global mean specific humidity...")
    
    # Get specific humidity
    q = ds['specific_humidity']
    print(f"  Specific humidity shape: {q.shape}")
    
    # Select near-surface level (last level = 1000 hPa)
    if 'level' in q.dims:
        q = q.isel(level=-1)
        print("  Selected near-surface level (1000 hPa)")
    
    # Convert to g/kg for easier interpretation
    q_gkg = q * 1000.0
    
    # Calculate global mean for each time step with latitude weighting
    lat = q_gkg.latitude
    weights = np.cos(np.deg2rad(lat))
    weights = weights / weights.sum()
    
    q_weighted = q_gkg.weighted(xr.DataArray(weights, dims=['latitude']))
    global_mean = q_weighted.mean(dim=['longitude', 'latitude'])
    
    print(f"  Total time steps: {len(global_mean)}")
    
    # Group by months
    n_steps = len(global_mean)
    n_months = n_steps // steps_per_month
    
    if n_months > 0:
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
        print(f"  Grouped into {len(monthly_mean)} monthly values")
        return monthly_mean
    else:
        print("  Not enough data for monthly grouping, returning raw time series")
        return global_mean

def get_last_year_mean(ds):
    """Get mean specific humidity for the last year."""
    print("\nCalculating mean specific humidity for last year...")
    
    q = ds['specific_humidity']
    
    # Select near-surface level
    if 'level' in q.dims:
        q = q.isel(level=-1)
    
    # Convert to g/kg
    q_gkg = q * 1000.0
    
    # Take last 20% of data
    n_steps = len(q_gkg.time)
    last_year_start = int(n_steps * 0.8)
    last_year_data = q_gkg.isel(time=slice(last_year_start, None))
    
    # Calculate time mean
    q_last_year_mean = last_year_data.mean(dim='time')
    print(f"  Used last {len(last_year_data.time)} time steps (out of {n_steps} total)")
    print(f"  Global mean for last year: {float(q_last_year_mean.mean()):.3f} g/kg")
    
    return q_last_year_mean

def plot_monthly_timeseries(monthly_mean, dataset_name, output_dir):
    """Plot monthly global mean specific humidity time series."""
    print("\nPlotting monthly time series...")
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Determine x-axis
    if 'month' in monthly_mean.coords:
        x_data = monthly_mean.month.values
        xlabel = 'Month (since start)'
    else:
        x_data = np.arange(len(monthly_mean))
        xlabel = 'Month'
    
    y_data = monthly_mean.values
    
    # Plot
    ax.plot(x_data, y_data, linewidth=2.5, color='steelblue', marker='o', 
            markersize=4, alpha=0.8, label='Monthly mean')
    
    # Add trend line
    z = np.polyfit(np.arange(len(y_data)), y_data, 1)
    p = np.poly1d(z)
    ax.plot(x_data, p(np.arange(len(y_data))), "--", 
            color='red', linewidth=2, alpha=0.6, 
            label=f'Trend: {z[0]:.4f} g/kg/month')
    
    # Calculate percentage change
    mean_q = np.mean(y_data)
    pct_change_per_month = (z[0] / mean_q) * 100
    total_change = z[0] * len(y_data)
    pct_total_change = (total_change / mean_q) * 100
    
    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel('Global Mean Near-Surface Specific Humidity (g/kg)', 
                 fontsize=12, fontweight='bold')
    ax.set_title(f'Monthly Global Mean Specific Humidity - {dataset_name}\n'
                f'(First 5 Years, Mean: {mean_q:.2f} g/kg, Total change: {pct_total_change:+.2f}%)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'monthly_humidity_timeseries_{dataset_name}.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def plot_humidity_map(q_map, dataset_name, output_dir):
    """Plot mean specific humidity map for last year."""
    print("\nPlotting specific humidity map for last year...")
    
    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # Get lon/lat
    lon = q_map.longitude.values
    lat = q_map.latitude.values
    
    # Create meshgrid for pcolormesh
    lon_2d, lat_2d = np.meshgrid(lon, lat)
    
    # Plot
    vmin, vmax = 0, 20
    im = ax.pcolormesh(lon_2d, lat_2d, q_map.T, 
                       transform=ccrs.PlateCarree(),
                       cmap='YlGnBu', vmin=vmin, vmax=vmax,
                       shading='auto')
    
    # Add features
    ax.coastlines(linewidth=0.8, color='black')
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor='gray')
    
    # Gridlines
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', 
                     alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax, orientation='horizontal', 
                       pad=0.05, shrink=0.8)
    cbar.set_label('Near-Surface Specific Humidity (g/kg)', 
                   fontsize=12, fontweight='bold')
    
    # Title
    global_mean = float(q_map.mean())
    ax.set_title(f'Mean Near-Surface Specific Humidity - Last Year (Year 5) - {dataset_name}\n'
                f'Global Mean: {global_mean:.2f} g/kg', 
                fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'humidity_map_year5_{dataset_name}.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def plot_comparison(data_dict, output_dir):
    """Plot comparison of all three scenarios."""
    print("\nPlotting comparison of all scenarios...")
    
    if len(data_dict) < 2:
        print("  Need at least 2 datasets for comparison")
        return
    
    # 1. Time series comparison
    fig, ax = plt.subplots(figsize=(14, 6))
    
    colors = {'0K': 'blue', '2K': 'orange', '4K': 'red'}
    
    for name, monthly_mean in data_dict.items():
        if 'month' in monthly_mean.coords:
            x_data = monthly_mean.month.values
        else:
            x_data = np.arange(len(monthly_mean))
        
        ax.plot(x_data, monthly_mean.values, linewidth=2.5, 
               color=colors.get(name, 'black'), marker='o', markersize=3,
               alpha=0.7, label=f'{name} warming')
    
    ax.set_xlabel('Month (since start)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Global Mean Near-Surface Specific Humidity (g/kg)', 
                 fontsize=12, fontweight='bold')
    ax.set_title('Comparison: Monthly Global Mean Specific Humidity\n(First 5 Years)', 
                fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
    ax.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'comparison_humidity_timeseries.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(
        description='Analyze 5-year specific humidity from NeuralGCM warming simulations'
    )
    parser.add_argument(
        'dataset',
        choices=['0K', '2K', '4K', 'all'],
        help='Which warming scenario to analyze (0K, 2K, 4K, or all)'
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
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process datasets
    if args.dataset == 'all':
        datasets = ['0K', '2K', '4K']
        monthly_data = {}
        
        for dataset_name in datasets:
            zarr_name = f'neuralgcm_{dataset_name}_warming.zarr'
            zarr_path = os.path.join(args.input_dir, zarr_name)
            
            if not os.path.exists(zarr_path):
                print(f"WARNING: Dataset not found at {zarr_path}, skipping...")
                continue
            
            print("\n" + "=" * 80)
            print(f"ANALYZING {dataset_name} WARMING SCENARIO")
            print("=" * 80)
            
            # Load data
            ds = load_zarr_dataset(zarr_path)
            
            print(f"\nDataset info:")
            print(f"  Variables: {list(ds.data_vars)}")
            print(f"  Dimensions: {dict(ds.dims)}")
            
            # Extract first 2000 steps
            ds_extracted = extract_first_n_steps(ds, n_steps=2000)
            
            # Calculate monthly global mean
            monthly_mean = calculate_monthly_global_mean(ds_extracted)
            monthly_data[dataset_name] = monthly_mean
            
            # Get last year mean
            q_last_year = get_last_year_mean(ds_extracted)
            
            # Plot individual results
            plot_monthly_timeseries(monthly_mean, dataset_name, args.output_dir)
            plot_humidity_map(q_last_year, dataset_name, args.output_dir)
        
        # Plot comparison
        if len(monthly_data) > 1:
            plot_comparison(monthly_data, args.output_dir)
        
    else:
        # Single dataset
        dataset_name = args.dataset
        zarr_name = f'neuralgcm_{dataset_name}_warming.zarr'
        zarr_path = os.path.join(args.input_dir, zarr_name)
        
        print("=" * 80)
        print(f"ANALYZING {dataset_name} WARMING SCENARIO")
        print("=" * 80)
        
        if not os.path.exists(zarr_path):
            print(f"ERROR: Dataset not found at {zarr_path}")
            return
        
        # Load data
        ds = load_zarr_dataset(zarr_path)
        
        print(f"\nDataset info:")
        print(f"  Variables: {list(ds.data_vars)}")
        print(f"  Dimensions: {dict(ds.dims)}")
        
        # Extract first 2000 steps
        ds_extracted = extract_first_n_steps(ds, n_steps=2000)
        
        # Calculate monthly global mean
        monthly_mean = calculate_monthly_global_mean(ds_extracted)
        
        # Get last year mean
        q_last_year = get_last_year_mean(ds_extracted)
        
        # Plot results
        plot_monthly_timeseries(monthly_mean, dataset_name, args.output_dir)
        plot_humidity_map(q_last_year, dataset_name, args.output_dir)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput files saved to: {args.output_dir}")

if __name__ == '__main__':
    main()

