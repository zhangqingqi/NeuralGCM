#!/usr/bin/env python3
"""
Analyze NeuralGCM warming scenarios (0K, 2K, 4K)
This script:
1. Visualizes last year climatology for validation
2. Computes precipitation statistics (annual_mean, Rx1day, Rx5day)
3. Prepares comparison with ERA5 and IMERG
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path

# Configuration
BASE_DIR = Path('/stage/risigroup/qingqi/NeuralGCM/outputs')
SCENARIOS = ['warm0', 'warm2', 'warm4']
WARMING_LEVELS = ['0K', '2K', '4K']

# Output directories
FIG_DIR = Path('figures/neuralgcm_warming')
DATA_DIR = Path('processed_data/neuralgcm_warming')
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

def load_scenario_data(scenario):
    """Load zarr data for a specific warming scenario."""
    zarr_path = BASE_DIR / f'neuralgcm_warming_{scenario}_21yr.zarr'
    print(f"\nLoading {scenario} data from {zarr_path}...")
    ds = xr.open_zarr(zarr_path)
    print(f"  Time range: {ds.time.min().values} to {ds.time.max().values}")
    print(f"  Shape: {ds.dims}")
    print(f"  Variables: {list(ds.data_vars)}")
    return ds

def visualize_last_year_climatology(ds_dict, warming_levels):
    """
    Task 1: Visualize last year climatology for validation.
    Shows temperature, precipitation, specific humidity, and evaporation.
    """
    print("\n" + "="*80)
    print("TASK 1: Visualizing Last Year Climatology")
    print("="*80)
    
    # Select last year of data (year 20, since year 0 is first year)
    variables = {
        'temperature': {'level_idx': 0, 'cmap': 'RdBu_r', 'label': 'Temperature (K)'},
        'precipitation_cumulative_mean': {'surface_idx': 0, 'cmap': 'Blues', 'label': 'Precipitation (m)'},
        'specific_humidity': {'level_idx': 0, 'cmap': 'YlGnBu', 'label': 'Specific Humidity (kg/kg)'},
        'evaporation': {'surface_idx': 0, 'cmap': 'RdPu', 'label': 'Evaporation (m)'},
    }
    
    for var_name, var_info in variables.items():
        print(f"\nProcessing {var_name}...")
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), 
                                subplot_kw={'projection': ccrs.Robinson()})
        axes = axes.flatten()
        
        for idx, (scenario, warming, ds) in enumerate(zip(SCENARIOS, warming_levels, ds_dict.values())):
            ax = axes[idx]
            
            # Select last year (365 days)
            last_year = ds.isel(time=slice(-365, None))
            
            # Select variable and compute temporal mean
            if 'level' in ds[var_name].dims:
                # For 3D variables, select surface level (index 0 is ~1000 hPa)
                var_data = last_year[var_name].isel(level=0).mean(dim='time')
            else:
                # For 2D variables (surface)
                var_data = last_year[var_name].isel(surface=0).mean(dim='time')
            
            # Convert precipitation from cumulative mean to rate (m -> mm/day)
            if var_name == 'precipitation_cumulative_mean':
                # This is cumulative over output frequency, need to convert to rate
                var_data = var_data * 1000  # m to mm
                var_info['label'] = 'Mean Precipitation (mm/day)'
            elif var_name == 'evaporation':
                var_data = var_data * 1000  # m to mm
                var_info['label'] = 'Mean Evaporation (mm/day)'
            
            # Plot
            im = var_data.plot(
                ax=ax,
                transform=ccrs.PlateCarree(),
                cmap=var_info['cmap'],
                add_colorbar=False,
                robust=True
            )
            
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS, linestyle=':')
            ax.set_title(f'{warming} Warming (Last Year Mean)', fontsize=12, fontweight='bold')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, 
                        label=var_info['label'], shrink=0.8)
        
        # Hide unused subplot
        axes[3].axis('off')
        
        # Overall title
        fig.suptitle(f'{var_name.replace("_", " ").title()} - Last Year Climatology', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        output_file = FIG_DIR / f'{var_name}_last_year_climatology.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file}")
        plt.close()
        
        # Print statistics
        print(f"  Statistics for {var_name}:")
        for scenario, warming, ds in zip(SCENARIOS, warming_levels, ds_dict.values()):
            last_year = ds.isel(time=slice(-365, None))
            if 'level' in ds[var_name].dims:
                var_data = last_year[var_name].isel(level=0).mean(dim='time')
            else:
                var_data = last_year[var_name].isel(surface=0).mean(dim='time')
            
            if var_name in ['precipitation_cumulative_mean', 'evaporation']:
                var_data = var_data * 1000
            
            print(f"    {warming}: min={float(var_data.min()):.3f}, "
                  f"mean={float(var_data.mean()):.3f}, "
                  f"max={float(var_data.max()):.3f}")

def compute_precipitation_statistics(ds_dict, warming_levels):
    """
    Task 2: Compute precipitation statistics for each scenario.
    Computes: annual_mean_precip, Rx1day, Rx5day
    """
    print("\n" + "="*80)
    print("TASK 2: Computing Precipitation Statistics")
    print("="*80)
    
    results = {}
    
    for scenario, warming, ds in zip(SCENARIOS, warming_levels, ds_dict.values()):
        print(f"\nProcessing {warming} warming scenario...")
        
        # Extract precipitation (surface variable)
        # precipitation_cumulative_mean is the cumulative mean precipitation
        # Convert from meters to mm and from cumulative to rate
        precip = ds['precipitation_cumulative_mean'].isel(surface=0) * 1000  # m to mm
        
        # The variable is already a mean rate, so this is mm per output timestep (daily)
        # So this is already mm/day
        
        print(f"  Precipitation data shape: {precip.shape}")
        print(f"  Time steps: {len(precip.time)}")
        
        # 1. Annual mean precipitation (mm/day)
        annual_mean_precip = precip.mean(dim='time')
        annual_mean_precip.attrs = {
            'long_name': 'Annual mean precipitation',
            'units': 'mm/day',
            'description': f'Mean daily precipitation for {warming} warming'
        }
        print(f"  Annual mean precip: {float(annual_mean_precip.mean()):.3f} mm/day (global mean)")
        
        # 2. Rx1day - Maximum 1-day precipitation
        # Since data is already daily, just take max over time
        rx1day = precip.max(dim='time')
        rx1day.attrs = {
            'long_name': 'Maximum 1-day precipitation',
            'units': 'mm',
            'description': f'Maximum daily precipitation for {warming} warming'
        }
        print(f"  Rx1day: {float(rx1day.mean()):.3f} mm (global mean)")
        
        # 3. Rx5day - Maximum consecutive 5-day precipitation
        rolling_5day = precip.rolling(time=5, center=False).sum()
        rx5day = rolling_5day.max(dim='time')
        rx5day.attrs = {
            'long_name': 'Maximum consecutive 5-day precipitation',
            'units': 'mm',
            'description': f'Maximum consecutive 5-day precipitation for {warming} warming'
        }
        print(f"  Rx5day: {float(rx5day.mean()):.3f} mm (global mean)")
        
        # Combine into dataset
        result_ds = xr.Dataset({
            'annual_mean_precip': annual_mean_precip,
            'rx1day': rx1day,
            'rx5day': rx5day
        })
        result_ds.attrs = {
            'warming_scenario': warming,
            'description': f'Precipitation statistics for {warming} warming scenario'
        }
        
        results[warming] = result_ds
        
        # Save to file
        output_file = DATA_DIR / f'precip_stats_{scenario}.nc'
        result_ds.to_netcdf(output_file)
        print(f"  Saved statistics to: {output_file}")
    
    return results

def visualize_precipitation_statistics(results, warming_levels):
    """Visualize the computed precipitation statistics."""
    print("\nVisualizing precipitation statistics...")
    
    metrics = ['annual_mean_precip', 'rx1day', 'rx5day']
    metric_labels = {
        'annual_mean_precip': 'Annual Mean Precipitation (mm/day)',
        'rx1day': 'Rx1day (mm)',
        'rx5day': 'Rx5day (mm)'
    }
    cmaps = {
        'annual_mean_precip': 'Blues',
        'rx1day': 'YlGnBu',
        'rx5day': 'RdPu'
    }
    
    for metric in metrics:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5),
                                subplot_kw={'projection': ccrs.Robinson()})
        
        for idx, (warming, ax) in enumerate(zip(warming_levels, axes)):
            data = results[warming][metric]
            
            im = data.plot(
                ax=ax,
                transform=ccrs.PlateCarree(),
                cmap=cmaps[metric],
                add_colorbar=False,
                robust=True
            )
            
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS, linestyle=':')
            ax.set_title(f'{warming} Warming', fontsize=12, fontweight='bold')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05,
                        label=metric_labels[metric], shrink=0.8)
        
        fig.suptitle(f'{metric_labels[metric]} Across Warming Scenarios',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        output_file = FIG_DIR / f'{metric}_comparison.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file}")
        plt.close()

def create_difference_maps(results, warming_levels):
    """Create maps showing differences from control (0K)."""
    print("\nCreating difference maps...")
    
    control = results['0K']
    metrics = ['annual_mean_precip', 'rx1day', 'rx5day']
    metric_labels = {
        'annual_mean_precip': 'Annual Mean Precipitation Change (mm/day)',
        'rx1day': 'Rx1day Change (mm)',
        'rx5day': 'Rx5day Change (mm)'
    }
    
    for metric in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                                subplot_kw={'projection': ccrs.Robinson()})
        
        for idx, (warming, ax) in enumerate(zip(['2K', '4K'], axes)):
            diff = results[warming][metric] - control[metric]
            
            # Calculate percentage change for better interpretation
            pct_change = 100 * diff / control[metric]
            
            im = diff.plot(
                ax=ax,
                transform=ccrs.PlateCarree(),
                cmap='RdBu_r',
                add_colorbar=False,
                robust=True,
                center=0
            )
            
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS, linestyle=':')
            
            # Calculate global mean change
            global_change = float(diff.mean())
            global_pct = float(pct_change.mean())
            
            ax.set_title(f'{warming} - 0K\nGlobal: {global_change:+.2f} ({global_pct:+.1f}%)',
                        fontsize=11, fontweight='bold')
            
            plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05,
                        label=metric_labels[metric], shrink=0.8)
        
        fig.suptitle(f'{metric_labels[metric].replace(" Change", "")} Changes',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        output_file = FIG_DIR / f'{metric}_difference.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"  Saved: {output_file}")
        plt.close()

def prepare_comparison_datasets():
    """
    Task 3: Prepare datasets for comparison with ERA5 and IMERG.
    This function creates a summary of what's needed for comparison.
    """
    print("\n" + "="*80)
    print("TASK 3: Preparing for Comparison with ERA5 and IMERG")
    print("="*80)
    
    print("\nNeuralGCM warming scenarios statistics have been computed and saved.")
    print(f"Location: {DATA_DIR}")
    print("\nFor comparison, you will need:")
    print("  1. ERA5 data - can be processed using process_era5.py")
    print("  2. IMERG data - needs to be downloaded and processed")
    print("\nRecommended workflow:")
    print("  a) Ensure ERA5 and IMERG are on the same 2.8° grid as NeuralGCM")
    print("  b) Compute the same metrics (annual_mean_precip, Rx1day, Rx5day)")
    print("  c) Compare spatial patterns and global means")
    print("  d) Consider comparing:")
    print("     - Spatial correlation")
    print("     - RMSE/bias")
    print("     - Regional statistics (tropics, mid-latitudes, etc.)")
    
    # Create a summary dataset
    summary = {
        'scenarios': SCENARIOS,
        'warming_levels': WARMING_LEVELS,
        'grid': 'TL63 (~2.8 degrees)',
        'time_period': '21 years (~7665 days)',
        'metrics_computed': ['annual_mean_precip', 'rx1day', 'rx5day'],
        'output_location': str(DATA_DIR)
    }
    
    import json
    summary_file = DATA_DIR / 'analysis_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved analysis summary to: {summary_file}")

def print_summary_statistics(results, warming_levels):
    """Print summary statistics table."""
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    print("\nGlobal Mean Values:")
    print(f"{'Scenario':<15} {'Annual Mean (mm/day)':<25} {'Rx1day (mm)':<20} {'Rx5day (mm)':<20}")
    print("-" * 80)
    
    for warming in warming_levels:
        annual_mean = float(results[warming]['annual_mean_precip'].mean())
        rx1day = float(results[warming]['rx1day'].mean())
        rx5day = float(results[warming]['rx5day'].mean())
        print(f"{warming:<15} {annual_mean:<25.3f} {rx1day:<20.3f} {rx5day:<20.3f}")
    
    print("\nChanges relative to 0K:")
    print(f"{'Scenario':<15} {'Annual Mean (%)':<25} {'Rx1day (%)':<20} {'Rx5day (%)':<20}")
    print("-" * 80)
    
    control = results['0K']
    for warming in ['2K', '4K']:
        annual_pct = 100 * (results[warming]['annual_mean_precip'].mean() - 
                           control['annual_mean_precip'].mean()) / control['annual_mean_precip'].mean()
        rx1day_pct = 100 * (results[warming]['rx1day'].mean() - 
                           control['rx1day'].mean()) / control['rx1day'].mean()
        rx5day_pct = 100 * (results[warming]['rx5day'].mean() - 
                           control['rx5day'].mean()) / control['rx5day'].mean()
        print(f"{warming:<15} {float(annual_pct):<+25.2f} {float(rx1day_pct):<+20.2f} {float(rx5day_pct):<+20.2f}")

def main():
    """Main analysis workflow."""
    print("="*80)
    print("NeuralGCM Warming Scenarios Analysis")
    print("="*80)
    
    # Load all scenarios
    ds_dict = {}
    for scenario, warming in zip(SCENARIOS, WARMING_LEVELS):
        ds_dict[warming] = load_scenario_data(scenario)
    
    # Task 1: Visualize last year climatology
    visualize_last_year_climatology(ds_dict, WARMING_LEVELS)
    
    # Task 2: Compute precipitation statistics
    results = compute_precipitation_statistics(ds_dict, WARMING_LEVELS)
    
    # Visualize precipitation statistics
    visualize_precipitation_statistics(results, WARMING_LEVELS)
    
    # Create difference maps
    create_difference_maps(results, WARMING_LEVELS)
    
    # Print summary statistics
    print_summary_statistics(results, WARMING_LEVELS)
    
    # Task 3: Prepare for comparison
    prepare_comparison_datasets()
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print(f"\nOutputs saved to:")
    print(f"  Figures: {FIG_DIR}")
    print(f"  Data: {DATA_DIR}")

if __name__ == '__main__':
    main()

