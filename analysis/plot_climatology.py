#!/usr/bin/env python3
"""
Flexible script for analyzing and plotting temperature and precipitation climatology
from NeuralGCM climate simulation runs with different temporal resolutions.

Usage:
    python plot_climatology.py --input path/to/data.zarr --output figures/ --years 5-15
"""

import argparse
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ClimatologyAnalyzer:
    """Analyze and plot climatology from NeuralGCM simulations."""
    
    def __init__(self, zarr_path, output_dir='figures', verbose=True):
        """
        Initialize analyzer.
        
        Parameters:
        -----------
        zarr_path : str or Path
            Path to zarr dataset
        output_dir : str or Path
            Directory for saving figures
        verbose : bool
            Print progress messages
        """
        self.zarr_path = Path(zarr_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.verbose = verbose
        self.ds = None
        
    def load_data(self):
        """Load zarr dataset, handling inconsistent time dimensions."""
        if self.verbose:
            print(f"Loading data from: {self.zarr_path}")
        
        try:
            # Try loading normally first
            self.ds = xr.open_zarr(self.zarr_path)
        except ValueError as e:
            if 'conflicting sizes for dimension' in str(e) and 'time' in str(e):
                if self.verbose:
                    print("  Warning: Inconsistent time dimensions detected, loading variables separately...")
                
                # Load and align by finding minimum time dimension
                import zarr
                zgroup = zarr.open_group(str(self.zarr_path), mode='r')
                
                # Find the minimum time dimension
                time_lengths = {}
                for key in zgroup.keys():
                    if not key.startswith('.'):
                        try:
                            arr = zgroup[key]
                            if hasattr(arr, 'shape') and len(arr.shape) > 0:
                                attrs = dict(arr.attrs)
                                if '_ARRAY_DIMENSIONS' in attrs:
                                    dims = attrs['_ARRAY_DIMENSIONS']
                                    if 'time' in dims:
                                        time_idx = dims.index('time')
                                        time_lengths[key] = arr.shape[time_idx]
                        except:
                            pass
                
                if time_lengths:
                    min_time = min(time_lengths.values())
                    if self.verbose:
                        print(f"  Time dimension varies: {set(time_lengths.values())}")
                        print(f"  Using minimum time length: {min_time}")
                    
                    # Load each variable directly from zarr and create DataArray
                    var_dict = {}
                    coords_dict = {}
                    
                    for key in zgroup.keys():
                        if key.startswith('.'):
                            continue
                        
                        try:
                            zarr_arr = zgroup[key]
                            attrs = dict(zarr_arr.attrs) if hasattr(zarr_arr, 'attrs') else {}
                            dims = attrs.get('_ARRAY_DIMENSIONS', [])
                            
                            # Load the numpy array
                            data = np.array(zarr_arr)
                            
                            # Slice time dimension if present
                            if 'time' in dims:
                                time_idx = dims.index('time')
                                slices = [slice(None)] * len(data.shape)
                                slices[time_idx] = slice(0, min_time)
                                data = data[tuple(slices)]
                            
                            # Create DataArray (will add coords later)
                            if key in ['time', 'latitude', 'longitude', 'level', 'surface', 'sim_time']:
                                # These are coordinates
                                if 'time' in dims:
                                    # Already sliced above
                                    coords_dict[key] = (dims, data)
                                else:
                                    coords_dict[key] = (dims, data)
                            else:
                                # These are data variables
                                var_dict[key] = (dims, data)
                        
                        except Exception as e:
                            if self.verbose:
                                print(f"  Warning: Could not load {key}: {e}")
                    
                    # Reconstruct dataset from scratch
                    # First create coordinate DataArrays
                    coord_das = {}
                    for name, (dims, data) in coords_dict.items():
                        if len(dims) == 1 and dims[0] == name:
                            # Simple 1D coordinate
                            coord_das[name] = xr.DataArray(data, dims=dims)
                        else:
                            # Multi-dimensional coordinate, need other coords
                            coord_das[name] = xr.DataArray(data, dims=dims)
                    
                    # Create data variable DataArrays with coordinates
                    var_das = {}
                    for name, (dims, data) in var_dict.items():
                        # Build coords for this variable
                        var_coords = {}
                        for dim in dims:
                            if dim in coord_das:
                                var_coords[dim] = coord_das[dim]
                        var_das[name] = xr.DataArray(data, dims=dims, coords=var_coords)
                    
                    # Create dataset
                    self.ds = xr.Dataset(var_das, coords=coord_das)
            else:
                raise
        
        if self.verbose:
            print(f"  Time range: {self.ds.time.min().values} to {self.ds.time.max().values}")
            print(f"  Time steps: {len(self.ds.time)}")
            print(f"  Dimensions: {dict(self.ds.dims)}")
            print(f"  Variables: {list(self.ds.data_vars)}")
            
            # Infer temporal resolution
            if len(self.ds.time) > 1:
                try:
                    time_diff = (self.ds.time[1] - self.ds.time[0]).values
                    # Check if time is datetime type
                    if np.issubdtype(type(time_diff), np.timedelta64):
                        hours = time_diff / np.timedelta64(1, 'h')
                        if hours < 24:
                            print(f"  Temporal resolution: ~{hours:.1f} hours")
                        else:
                            days = time_diff / np.timedelta64(1, 'D')
                            print(f"  Temporal resolution: ~{days:.1f} days")
                    else:
                        # Time is numeric (e.g., integer indices or hours since start)
                        print(f"  Temporal resolution: numeric time (step difference: {time_diff})")
                except:
                    # If temporal resolution calculation fails, just skip it
                    pass
        
        return self.ds
    
    def select_time_period(self, start_year=None, end_year=None, year_slice=None):
        """
        Select specific time period from the dataset.
        
        Parameters:
        -----------
        start_year : int, optional
            Start year index (1-based, e.g., 1 = first year)
        end_year : int, optional
            End year index (1-based, inclusive)
        year_slice : str, optional
            String like "5-15" for years 5 to 15
            
        Returns:
        --------
        xarray.Dataset
            Subset of data for the specified period
        """
        if year_slice:
            start_year, end_year = map(int, year_slice.split('-'))
        
        if start_year is None and end_year is None:
            if self.verbose:
                print("Using full time range")
            return self.ds
        
        # Calculate approximate number of days per year
        total_days = len(self.ds.time)
        time_range = (self.ds.time[-1] - self.ds.time[0]).values
        years_total = time_range / np.timedelta64(365, 'D')
        
        if start_year is not None:
            start_idx = int((start_year - 1) * total_days / years_total)
        else:
            start_idx = 0
            
        if end_year is not None:
            end_idx = int(end_year * total_days / years_total)
        else:
            end_idx = total_days
        
        if self.verbose:
            subset = self.ds.isel(time=slice(start_idx, end_idx))
            print(f"Selected period: years {start_year}-{end_year}")
            print(f"  Time range: {subset.time.min().values} to {subset.time.max().values}")
            print(f"  Time steps: {len(subset.time)}")
        
        return self.ds.isel(time=slice(start_idx, end_idx))
    
    def compute_climatology(self, ds_subset, variables=['temperature', 'precipitation_cumulative_mean']):
        """
        Compute climatological means.
        
        Parameters:
        -----------
        ds_subset : xarray.Dataset
            Dataset subset for climatology calculation
        variables : list
            Variables to compute climatology for
            
        Returns:
        --------
        dict
            Dictionary with climatological means for each variable
        """
        climatology = {}
        
        for var in variables:
            if var not in ds_subset:
                if self.verbose:
                    print(f"Warning: Variable '{var}' not found in dataset")
                continue
            
            if self.verbose:
                print(f"\nComputing climatology for {var}...")
            
            data = ds_subset[var]
            
            # Handle multi-level data (select surface/lowest level for temperature)
            if 'level' in data.dims:
                if self.verbose:
                    print(f"  Selecting surface level (1000 hPa)")
                data = data.isel(level=-1)  # Lowest level (1000 hPa)
            
            # Handle cumulative precipitation - take difference
            if 'cumulative' in var.lower() or var in ['precipitation_cumulative_mean']:
                if self.verbose:
                    print(f"  Converting cumulative precipitation to rate (diff along time)")
                data = data.diff(dim='time')
            
            # Compute temporal mean
            clim_mean = data.mean(dim='time')
            
            # Also compute seasonal cycle and monthly means (if time is datetime)
            try:
                # Check if time coordinate is datetime-like
                if np.issubdtype(data.time.dtype, np.datetime64):
                    monthly_mean = data.resample(time='ME').mean()
                    seasonal_cycle = monthly_mean.groupby('time.month').mean(dim='time')
                    monthly_timeseries = monthly_mean.mean(dim=['longitude', 'latitude'])
                else:
                    # Time is numeric, skip monthly resampling
                    if self.verbose:
                        print(f"  Note: Time is numeric, skipping monthly/seasonal computations")
                    seasonal_cycle = None
                    monthly_timeseries = None
            except:
                # If resampling fails for any reason, skip it
                if self.verbose:
                    print(f"  Note: Could not compute monthly/seasonal cycle")
                seasonal_cycle = None
                monthly_timeseries = None
            
            # Global mean time series (always compute this)
            spatial_mean = data.mean(dim=['longitude', 'latitude'])
            
            climatology[var] = {
                'mean': clim_mean,
                'seasonal_cycle': seasonal_cycle,
                'timeseries': spatial_mean,
                'monthly_timeseries': monthly_timeseries
            }
            
            if self.verbose:
                print(f"  Climatological mean: {float(clim_mean.mean()):.2f}")
                
        return climatology
    
    def plot_temperature_maps(self, climatology, prefix='', title_suffix=''):
        """Plot temperature climatology maps."""
        if 'temperature' not in climatology:
            print("Temperature data not available")
            return
        
        temp_clim = climatology['temperature']['mean']
        temp_c = temp_clim - 273.15  # Convert to Celsius
        
        fig = plt.figure(figsize=(14, 6))
        ax = plt.axes(projection=ccrs.Robinson())
        
        im = temp_c.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap='RdBu_r',
            vmin=-40, vmax=40,
            add_colorbar=False,
            robust=False
        )
        
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)
        ax.set_title(f'Surface Temperature Climatology{title_suffix}\nMean: {float(temp_c.mean()):.1f}°C', 
                    fontsize=13, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, shrink=0.7)
        cbar.set_label('Temperature (°C)', fontsize=11)
        
        plt.tight_layout()
        filename = self.output_dir / f'{prefix}temperature_map.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        if self.verbose:
            print(f"Saved: {filename}")
        plt.close()
    
    def plot_precipitation_maps(self, climatology, prefix='', title_suffix=''):
        """Plot precipitation climatology maps."""
        precip_var = None
        for var in ['precipitation_cumulative_mean', 'precipitation', 'precip']:
            if var in climatology:
                precip_var = var
                break
        
        if precip_var is None:
            print("Precipitation data not available")
            return
        
        precip_clim = climatology[precip_var]['mean']
        
        # Convert from cumulative to rate if needed (depends on your data)
        # Assuming the data is already in appropriate units (e.g., mm/day or m/s)
        # You may need to adjust this based on your actual data units
        precip_data = precip_clim * 86400  # If in m/s, convert to mm/day
        
        fig = plt.figure(figsize=(14, 6))
        ax = plt.axes(projection=ccrs.Robinson())
        
        im = precip_data.plot(
            ax=ax,
            transform=ccrs.PlateCarree(),
            cmap='Blues',
            vmin=0, vmax=10,
            add_colorbar=False,
            robust=True
        )
        
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linestyle=':', alpha=0.5)
        ax.set_title(f'Precipitation Climatology{title_suffix}\nMean: {float(precip_data.mean()):.2f} mm/day', 
                    fontsize=13, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, shrink=0.7)
        cbar.set_label('Precipitation (mm/day)', fontsize=11)
        
        plt.tight_layout()
        filename = self.output_dir / f'{prefix}precipitation_map.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        if self.verbose:
            print(f"Saved: {filename}")
        plt.close()
    
    def plot_seasonal_cycle(self, climatology, prefix='', title_suffix=''):
        """Plot seasonal cycle of temperature and precipitation."""
        # Check if seasonal data is available
        has_seasonal = False
        if 'temperature' in climatology and climatology['temperature']['seasonal_cycle'] is not None:
            has_seasonal = True
        
        precip_var = None
        for var in ['precipitation_cumulative_mean', 'precipitation', 'precip']:
            if var in climatology and climatology[var]['seasonal_cycle'] is not None:
                precip_var = var
                has_seasonal = True
                break
        
        if not has_seasonal:
            if self.verbose:
                print("Skipping seasonal cycle plot (time is not datetime)")
            return
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # Temperature seasonal cycle
        if 'temperature' in climatology and climatology['temperature']['seasonal_cycle'] is not None:
            ax1 = axes[0]
            temp_cycle = climatology['temperature']['seasonal_cycle'] - 273.15
            months = temp_cycle.month.values
            
            ax1.plot(months, temp_cycle.mean(dim=['longitude', 'latitude']), 
                    'o-', linewidth=2, markersize=8, color='darkred')
            ax1.set_xlabel('Month', fontsize=11)
            ax1.set_ylabel('Temperature (°C)', fontsize=11)
            ax1.set_title(f'Seasonal Cycle - Surface Temperature{title_suffix}', 
                         fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.set_xticks(range(1, 13))
            ax1.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        else:
            axes[0].text(0.5, 0.5, 'Seasonal cycle not available\n(numeric time coordinate)',
                        ha='center', va='center', fontsize=12)
            axes[0].axis('off')
        
        # Precipitation seasonal cycle
        if precip_var and climatology[precip_var]['seasonal_cycle'] is not None:
            ax2 = axes[1]
            precip_cycle = climatology[precip_var]['seasonal_cycle'] * 86400
            months = precip_cycle.month.values
            
            ax2.plot(months, precip_cycle.mean(dim=['longitude', 'latitude']), 
                    'o-', linewidth=2, markersize=8, color='darkblue')
            ax2.set_xlabel('Month', fontsize=11)
            ax2.set_ylabel('Precipitation (mm/day)', fontsize=11)
            ax2.set_title(f'Seasonal Cycle - Precipitation{title_suffix}', 
                         fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.set_xticks(range(1, 13))
            ax2.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        else:
            axes[1].text(0.5, 0.5, 'Seasonal cycle not available\n(numeric time coordinate)',
                        ha='center', va='center', fontsize=12)
            axes[1].axis('off')
        
        plt.tight_layout()
        filename = self.output_dir / f'{prefix}seasonal_cycle.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        if self.verbose:
            print(f"Saved: {filename}")
        plt.close()
    
    def plot_timeseries(self, climatology, prefix='', title_suffix=''):
        """Plot time series of temperature and precipitation."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Temperature time series
        if 'temperature' in climatology:
            ax1 = axes[0]
            # Use monthly_timeseries if available, otherwise use full timeseries
            if climatology['temperature']['monthly_timeseries'] is not None:
                temp_ts = climatology['temperature']['monthly_timeseries'] - 273.15
                title_prefix = 'Monthly Mean'
            else:
                temp_ts = climatology['temperature']['timeseries'] - 273.15
                title_prefix = 'Time Series'
            
            ax1.plot(temp_ts.time, temp_ts, linewidth=2, color='darkred')
            ax1.set_ylabel('Temperature (°C)', fontsize=11)
            ax1.set_title(f'{title_prefix} Surface Temperature{title_suffix}', 
                         fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
        
        # Precipitation time series
        precip_var = None
        for var in ['precipitation_cumulative_mean', 'precipitation', 'precip']:
            if var in climatology:
                precip_var = var
                break
        
        if precip_var:
            ax2 = axes[1]
            # Use monthly_timeseries if available, otherwise use full timeseries
            if climatology[precip_var]['monthly_timeseries'] is not None:
                precip_ts = climatology[precip_var]['monthly_timeseries'] * 86400
                title_prefix = 'Monthly Mean'
            else:
                precip_ts = climatology[precip_var]['timeseries'] * 86400
                title_prefix = 'Time Series'
            
            ax2.plot(precip_ts.time, precip_ts, linewidth=2, color='darkblue')
            ax2.set_xlabel('Time', fontsize=11)
            ax2.set_ylabel('Precipitation (mm/day)', fontsize=11)
            ax2.set_title(f'{title_prefix} Precipitation{title_suffix}', 
                         fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = self.output_dir / f'{prefix}timeseries.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        if self.verbose:
            print(f"Saved: {filename}")
        plt.close()
    
    def plot_zonal_mean(self, climatology, prefix='', title_suffix=''):
        """Plot zonal mean temperature and precipitation."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Temperature zonal mean
        if 'temperature' in climatology:
            ax1 = axes[0]
            temp_zonal = climatology['temperature']['mean'].mean(dim='longitude') - 273.15
            temp_zonal.plot(ax=ax1, y='latitude', linewidth=2, color='darkred')
            ax1.set_xlabel('Temperature (°C)', fontsize=11)
            ax1.set_ylabel('Latitude', fontsize=11)
            ax1.set_title(f'Zonal Mean Temperature{title_suffix}', 
                         fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
        
        # Precipitation zonal mean
        precip_var = None
        for var in ['precipitation_cumulative_mean', 'precipitation', 'precip']:
            if var in climatology:
                precip_var = var
                break
        
        if precip_var:
            ax2 = axes[1]
            precip_zonal = climatology[precip_var]['mean'].mean(dim='longitude') * 86400
            precip_zonal.plot(ax=ax2, y='latitude', linewidth=2, color='darkblue')
            ax2.set_xlabel('Precipitation (mm/day)', fontsize=11)
            ax2.set_ylabel('Latitude', fontsize=11)
            ax2.set_title(f'Zonal Mean Precipitation{title_suffix}', 
                         fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        filename = self.output_dir / f'{prefix}zonal_mean.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        if self.verbose:
            print(f"Saved: {filename}")
        plt.close()
    
    def plot_all(self, ds_subset=None, prefix='', title_suffix=''):
        """Generate all climatology plots."""
        if ds_subset is None:
            ds_subset = self.ds
        
        if self.verbose:
            print("\n" + "="*70)
            print("Computing climatology...")
            print("="*70)
        
        climatology = self.compute_climatology(ds_subset)
        
        if self.verbose:
            print("\n" + "="*70)
            print("Generating plots...")
            print("="*70)
        
        self.plot_temperature_maps(climatology, prefix=prefix, title_suffix=title_suffix)
        self.plot_precipitation_maps(climatology, prefix=prefix, title_suffix=title_suffix)
        self.plot_seasonal_cycle(climatology, prefix=prefix, title_suffix=title_suffix)
        self.plot_timeseries(climatology, prefix=prefix, title_suffix=title_suffix)
        self.plot_zonal_mean(climatology, prefix=prefix, title_suffix=title_suffix)
        
        if self.verbose:
            print(f"\nAll plots saved to: {self.output_dir}")


def main():
    """Main function to run climatology analysis."""
    parser = argparse.ArgumentParser(
        description='Analyze and plot climatology from NeuralGCM simulations',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze full dataset
  python plot_climatology.py --input neuralgcm_test.zarr
  
  # Analyze specific years (e.g., years 5-15)
  python plot_climatology.py --input neuralgcm_test.zarr --years 5-15
  
  # Custom output directory
  python plot_climatology.py --input neuralgcm_test.zarr --output my_figures/
  
  # Multiple runs with different prefixes
  python plot_climatology.py --input run1.zarr --prefix run1_ --years 5-15
  python plot_climatology.py --input run2.zarr --prefix run2_ --years 5-15
        """
    )
    
    parser.add_argument('--input', '-i', required=True,
                       help='Path to input zarr dataset')
    parser.add_argument('--output', '-o', default='figures',
                       help='Output directory for figures (default: figures/)')
    parser.add_argument('--years', '-y', default=None,
                       help='Year range to analyze (e.g., "5-15" for years 5 to 15)')
    parser.add_argument('--prefix', '-p', default='',
                       help='Prefix for output filenames (e.g., "run1_")')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Suppress progress messages')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = ClimatologyAnalyzer(
        zarr_path=args.input,
        output_dir=args.output,
        verbose=not args.quiet
    )
    
    # Load data
    analyzer.load_data()
    
    # Select time period if specified
    if args.years:
        ds_subset = analyzer.select_time_period(year_slice=args.years)
        title_suffix = f' (Years {args.years})'
    else:
        ds_subset = analyzer.ds
        title_suffix = ''
    
    # Generate all plots
    analyzer.plot_all(
        ds_subset=ds_subset,
        prefix=args.prefix,
        title_suffix=title_suffix
    )
    
    print("\n✓ Analysis complete!")


if __name__ == '__main__':
    main()

