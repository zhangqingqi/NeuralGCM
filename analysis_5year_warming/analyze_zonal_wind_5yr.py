#!/usr/bin/env python3
"""
Analyze 5-year zonal wind (u-component) data from NeuralGCM warming simulations.
Generates:
1. Zonal mean zonal wind cross-section (latitude vs pressure) for last year
2. Comparison plots across different warming scenarios
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import zarr
import argparse
import os

def load_zarr_dataset(zarr_path):
    """Load only necessary variables from zarr dataset."""
    print(f"Loading data from {zarr_path}...")
    
    # Open zarr group
    zgroup = zarr.open_group(zarr_path, mode='r')
    
    # Variables we need to load
    required_vars = ['u_component_of_wind', 'time', 'latitude', 'longitude', 'level']
    
    print(f"  Loading required variables: {required_vars}")
    
    var_dict = {}
    coords_dict = {}
    
    # First pass: load all variables and find minimum time length
    time_lengths = {}
    
    for key in required_vars:
        if key not in zgroup:
            if key == 'level':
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
            if key in ['time', 'latitude', 'longitude', 'level']:
                coords_dict[key] = (dims, data)
            else:
                var_dict[key] = (dims, data)
            
            print(f"  ✓ Loaded {key}: shape={data.shape}, dims={dims}")
        
        except Exception as ex:
            print(f"  Warning: Could not load {key}: {ex}")
    
    # Find minimum time length (simulation may still be running)
    if time_lengths:
        min_time_length = min(time_lengths.values())
        if len(set(time_lengths.values())) > 1:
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
    
    return ds_extracted

def get_last_year_zonal_mean(ds):
    """Get zonal mean (averaged over longitude) zonal wind for last year."""
    print("\nCalculating zonal mean zonal wind for last year...")
    
    u = ds['u_component_of_wind']
    print(f"  U-wind shape: {u.shape}")
    
    # Take last 20% of data as last year
    n_steps = len(u.time)
    last_year_start = int(n_steps * 0.8)
    u_last_year = u.isel(time=slice(last_year_start, None))
    
    print(f"  Using last {len(u_last_year.time)} time steps (out of {n_steps} total)")
    
    # Calculate time mean first
    u_time_mean = u_last_year.mean(dim='time')
    
    # Then calculate zonal mean (average over longitude)
    u_zonal_mean = u_time_mean.mean(dim='longitude')
    
    print(f"  Zonal mean u-wind shape: {u_zonal_mean.shape}")
    print(f"  Dimensions: {u_zonal_mean.dims}")
    
    return u_zonal_mean

def plot_zonal_wind_profile(u_zonal_mean, dataset_name, output_dir):
    """Plot zonal mean zonal wind cross-section (latitude vs pressure)."""
    print("\nPlotting zonal wind profile...")
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get coordinates
    lat = u_zonal_mean.latitude.values
    
    # Check if we have level (pressure) coordinate
    if 'level' in u_zonal_mean.dims:
        lev = u_zonal_mean.level.values
        
        # Create meshgrid for contourf (lat on x-axis, lev on y-axis)
        lat_2d, lev_2d = np.meshgrid(lat, lev)
        
        # Data should be (level, latitude) to match meshgrid
        u_plot = u_zonal_mean.values
        
        # Plot filled contours
        levels = np.arange(-40, 45, 5)
        cf = ax.contourf(lat_2d, lev_2d, u_plot, levels=levels,
                        cmap='RdBu_r', extend='both')
        
        # Add contour lines for zero and strong winds
        cs = ax.contour(lat_2d, lev_2d, u_plot, levels=[0],
                       colors='black', linewidths=2, linestyles='-')
        cs2 = ax.contour(lat_2d, lev_2d, u_plot, levels=[-20, 20, 40],
                        colors='black', linewidths=1, linestyles='--', alpha=0.5)
        
        # Invert y-axis (pressure increases downward)
        ax.invert_yaxis()
        ax.set_ylim([lev.max(), lev.min()])
        
        ax.set_ylabel('Pressure (hPa)', fontsize=12, fontweight='bold')
        
    else:
        print("  Warning: No level coordinate found, cannot create vertical profile")
        return
    
    ax.set_xlabel('Latitude (°N)', fontsize=12, fontweight='bold')
    ax.set_xlim([lat.min(), lat.max()])
    
    # Add colorbar
    cbar = plt.colorbar(cf, ax=ax, orientation='vertical', pad=0.02)
    cbar.set_label('Zonal Mean Zonal Wind (m/s)', fontsize=11, fontweight='bold')
    
    # Title
    ax.set_title(f'Zonal Mean Zonal Wind (Last Year) - {dataset_name}\n'
                f'Time-averaged, Longitude-averaged', 
                fontsize=14, fontweight='bold')
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    
    output_file = os.path.join(output_dir, f'zonal_wind_profile_{dataset_name}.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def plot_comparison_profiles(data_dict, output_dir):
    """Plot comparison of zonal wind profiles for all scenarios."""
    print("\nPlotting comparison of all scenarios...")
    
    if len(data_dict) < 2:
        print("  Need at least 2 datasets for comparison")
        return
    
    # Create subplots for each scenario
    fig, axes = plt.subplots(1, len(data_dict), figsize=(6*len(data_dict), 8),
                            sharey=True, sharex=True)
    
    if len(data_dict) == 1:
        axes = [axes]
    
    scenarios = sorted(data_dict.keys())
    
    vmin, vmax = -40, 40
    levels = np.arange(vmin, vmax+5, 5)
    
    for idx, scenario in enumerate(scenarios):
        ax = axes[idx]
        u_zonal_mean = data_dict[scenario]
        
        # Get coordinates
        lat = u_zonal_mean.latitude.values
        lev = u_zonal_mean.level.values
        
        # Create meshgrid
        lat_2d, lev_2d = np.meshgrid(lat, lev)
        u_plot = u_zonal_mean.values
        
        # Plot
        cf = ax.contourf(lat_2d, lev_2d, u_plot, levels=levels,
                        cmap='RdBu_r', extend='both', vmin=vmin, vmax=vmax)
        
        # Add contours
        cs = ax.contour(lat_2d, lev_2d, u_plot, levels=[0],
                       colors='black', linewidths=2)
        cs2 = ax.contour(lat_2d, lev_2d, u_plot, levels=[-20, 20, 40],
                        colors='black', linewidths=1, linestyles='--', alpha=0.5)
        
        # Format axes
        ax.invert_yaxis()
        ax.set_ylim([lev.max(), lev.min()])
        
        ax.set_xlabel('Latitude (°N)', fontsize=11, fontweight='bold')
        ax.set_title(f'{scenario} Warming', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Only show y-label on leftmost plot
        if idx == 0:
            ax.set_ylabel('Pressure (hPa)', fontsize=11, fontweight='bold')
    
    # Add colorbar
    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(cf, cax=cbar_ax)
    cbar.set_label('Zonal Mean Zonal Wind (m/s)', fontsize=11, fontweight='bold')
    
    # Overall title
    fig.suptitle('Comparison: Zonal Mean Zonal Wind (Last Year)\nTime-averaged, Longitude-averaged',
                fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 0.9, 0.96])
    
    output_file = os.path.join(output_dir, 'comparison_zonal_wind_profiles.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()
    
    # Also create a difference plot if we have baseline
    if '0K' in data_dict and len(data_dict) > 1:
        plot_wind_anomalies(data_dict, output_dir)

def plot_wind_anomalies(data_dict, output_dir):
    """Plot wind anomalies relative to baseline (0K)."""
    print("\nPlotting wind anomalies relative to baseline...")
    
    if '0K' not in data_dict:
        print("  No baseline (0K) data available for anomaly calculation")
        return
    
    baseline = data_dict['0K']
    scenarios = [s for s in sorted(data_dict.keys()) if s != '0K']
    
    if len(scenarios) == 0:
        return
    
    fig, axes = plt.subplots(1, len(scenarios), figsize=(6*len(scenarios), 8),
                            sharey=True, sharex=True)
    
    if len(scenarios) == 1:
        axes = [axes]
    
    vmin, vmax = -5, 5
    levels = np.linspace(vmin, vmax, 21)
    
    for idx, scenario in enumerate(scenarios):
        ax = axes[idx]
        u_scenario = data_dict[scenario]
        
        # Calculate anomaly
        anomaly = u_scenario - baseline
        
        # Get coordinates
        lat = anomaly.latitude.values
        lev = anomaly.level.values
        
        # Create meshgrid
        lat_2d, lev_2d = np.meshgrid(lat, lev)
        anom_plot = anomaly.values
        
        # Plot
        cf = ax.contourf(lat_2d, lev_2d, anom_plot, levels=levels,
                        cmap='RdBu_r', extend='both', vmin=vmin, vmax=vmax)
        
        # Add zero contour
        cs = ax.contour(lat_2d, lev_2d, anom_plot, levels=[0],
                       colors='black', linewidths=1.5)
        
        # Format axes
        ax.invert_yaxis()
        ax.set_ylim([lev.max(), lev.min()])
        
        ax.set_xlabel('Latitude (°N)', fontsize=11, fontweight='bold')
        ax.set_title(f'{scenario} - 0K', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        if idx == 0:
            ax.set_ylabel('Pressure (hPa)', fontsize=11, fontweight='bold')
    
    # Add colorbar
    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(cf, cax=cbar_ax)
    cbar.set_label('Zonal Wind Anomaly (m/s)', fontsize=11, fontweight='bold')
    
    # Overall title
    fig.suptitle('Zonal Wind Anomaly (Relative to 0K Baseline)\nLast Year Mean',
                fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 0.9, 0.96])
    
    output_file = os.path.join(output_dir, 'anomaly_zonal_wind_profiles.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    print(f"  ✓ Saved: {output_file}")
    plt.close()

def main():
    parser = argparse.ArgumentParser(
        description='Analyze zonal wind from NeuralGCM warming simulations'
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
        wind_data = {}
        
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
            
            # Get last year zonal mean
            u_zonal_mean = get_last_year_zonal_mean(ds_extracted)
            wind_data[dataset_name] = u_zonal_mean
            
            # Plot individual result
            plot_zonal_wind_profile(u_zonal_mean, dataset_name, args.output_dir)
        
        # Plot comparisons
        if len(wind_data) > 1:
            plot_comparison_profiles(wind_data, args.output_dir)
        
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
        
        # Get last year zonal mean
        u_zonal_mean = get_last_year_zonal_mean(ds_extracted)
        
        # Plot result
        plot_zonal_wind_profile(u_zonal_mean, dataset_name, args.output_dir)
    
    print("\n" + "=" * 80)
    print("ZONAL WIND ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutput files saved to: {args.output_dir}")

if __name__ == '__main__':
    main()

