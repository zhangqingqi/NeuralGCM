"""
Simple Stability Analysis for NeuralGCM Simulation
Analyzes sea surface temperature and precipitation monthly means
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# Configuration
ZARR_PATH = 'outputs/neuralgcm_warming_warm0_10yr.zarr'
OUTPUT_DIR = Path('figures/stability_analysis')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading simulation data...")
ds = xr.open_zarr(ZARR_PATH)
print(f"Data loaded: {ds.dims}")
print(f"Time range: {ds.time.values[0]} to {ds.time.values[-1]}")
print(f"Variables: {list(ds.data_vars)}")
print()

# Calculate weights for global averaging (area-weighted by latitude)
weights = np.cos(np.deg2rad(ds.latitude))
weights.name = "weights"

def global_mean(data, weights):
    """Calculate area-weighted global mean"""
    return data.weighted(weights).mean(dim=['latitude', 'longitude'])

# ============================================================================
# EXTRACT SST AND PRECIPITATION
# ============================================================================
print("="*70)
print("EXTRACTING SEA SURFACE TEMPERATURE AND PRECIPITATION")
print("="*70)

# Get SST (temperature at surface level, assuming surface=1000 hPa or lowest level)
if 'surface' in ds.temperature.dims:
    sst = ds.temperature.isel(surface=0)
    print("Using surface temperature")
else:
    # Use lowest pressure level as proxy for SST
    sst = ds.temperature.isel(level=-1)
    print(f"Using temperature at level {ds.temperature.level.values[-1]} hPa as SST proxy")

# Get precipitation
precip = ds.precipitation_cumulative_mean

print(f"SST shape: {sst.shape}")
print(f"Precipitation shape: {precip.shape}")

# ============================================================================
# CALCULATE MONTHLY MEANS
# ============================================================================
print("\n" + "="*70)
print("CALCULATING MONTHLY MEANS")
print("="*70)

# Resample to monthly means
sst_monthly = sst.resample(time='1MS').mean()
precip_monthly = precip.resample(time='1MS').mean()

print(f"SST monthly: {len(sst_monthly.time)} months")
print(f"Precipitation monthly: {len(precip_monthly.time)} months")
print(f"Period: {sst_monthly.time.values[0]} to {sst_monthly.time.values[-1]}")

# Calculate global means
sst_global_monthly = global_mean(sst_monthly, weights)
precip_global_monthly = global_mean(precip_monthly, weights)

# ============================================================================
# CALCULATE SIMPLE STATISTICS
# ============================================================================
print("\n" + "="*70)
print("STATISTICS SUMMARY")
print("="*70)

print("\n--- Sea Surface Temperature (Monthly Mean) ---")
print(f"  Mean:    {float(sst_global_monthly.mean()):.3f} K  ({float(sst_global_monthly.mean())-273.15:.2f} °C)")
print(f"  Std Dev: {float(sst_global_monthly.std()):.3f} K")
print(f"  Min:     {float(sst_global_monthly.min()):.3f} K  ({float(sst_global_monthly.min())-273.15:.2f} °C)")
print(f"  Max:     {float(sst_global_monthly.max()):.3f} K  ({float(sst_global_monthly.max())-273.15:.2f} °C)")
print(f"  Range:   {float(sst_global_monthly.max() - sst_global_monthly.min()):.3f} K")

# Calculate trend
time_months = np.arange(len(sst_global_monthly))
sst_trend = np.polyfit(time_months, sst_global_monthly.values, 1)
print(f"  Trend:   {sst_trend[0]:.6f} K/month  ({sst_trend[0]*12:.4f} K/year)")

print("\n--- Precipitation (Monthly Mean) ---")
print(f"  Mean:    {float(precip_global_monthly.mean()):.4f} mm/day")
print(f"  Std Dev: {float(precip_global_monthly.std()):.4f} mm/day")
print(f"  Min:     {float(precip_global_monthly.min()):.4f} mm/day")
print(f"  Max:     {float(precip_global_monthly.max()):.4f} mm/day")
print(f"  Range:   {float(precip_global_monthly.max() - precip_global_monthly.min()):.4f} mm/day")

# Calculate trend
precip_trend = np.polyfit(time_months, precip_global_monthly.values, 1)
print(f"  Trend:   {precip_trend[0]:.6f} mm/day per month  ({precip_trend[0]*12:.4f} mm/day per year)")

# ============================================================================
# CREATE SIMPLE PLOTS
# ============================================================================
print("\n" + "="*70)
print("CREATING PLOTS")
print("="*70)

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: SST Monthly Mean
ax1 = axes[0]
ax1.plot(sst_global_monthly.time, sst_global_monthly - 273.15, 'b-', linewidth=2, marker='o', markersize=4, label='Monthly Mean')
# Add trend line
trend_line = np.polyval(sst_trend, time_months) - 273.15
ax1.plot(sst_global_monthly.time, trend_line, 'r--', linewidth=2, 
         label=f'Trend: {sst_trend[0]*12:.4f} K/year')
ax1.set_ylabel('Temperature (°C)', fontsize=12)
ax1.set_title('Global Mean Sea Surface Temperature - Monthly Mean', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_xlabel('Time', fontsize=12)

# Add statistics text
stats_text = f'Mean: {float(sst_global_monthly.mean())-273.15:.2f}°C\n'
stats_text += f'Std: {float(sst_global_monthly.std()):.3f}K\n'
stats_text += f'Range: {float(sst_global_monthly.max()-sst_global_monthly.min()):.3f}K'
ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
         fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: Precipitation Monthly Mean
ax2 = axes[1]
ax2.plot(precip_global_monthly.time, precip_global_monthly, 'g-', linewidth=2, marker='o', markersize=4, label='Monthly Mean')
# Add trend line
trend_line = np.polyval(precip_trend, time_months)
ax2.plot(precip_global_monthly.time, trend_line, 'r--', linewidth=2, 
         label=f'Trend: {precip_trend[0]*12:.4f} mm/day per year')
ax2.set_ylabel('Precipitation (mm/day)', fontsize=12)
ax2.set_xlabel('Time', fontsize=12)
ax2.set_title('Global Mean Precipitation - Monthly Mean', fontsize=13, fontweight='bold')
ax2.legend(fontsize=10, loc='best')
ax2.grid(True, alpha=0.3, linestyle='--')

# Add statistics text
stats_text = f'Mean: {float(precip_global_monthly.mean()):.4f} mm/day\n'
stats_text += f'Std: {float(precip_global_monthly.std()):.4f} mm/day\n'
stats_text += f'Range: {float(precip_global_monthly.max()-precip_global_monthly.min()):.4f} mm/day'
ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes, 
         fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'sst_precip_monthly.png', dpi=300, bbox_inches='tight')
print(f"✓ Plot saved to {OUTPUT_DIR / 'sst_precip_monthly.png'}")
plt.close()

# ============================================================================
# SAVE DATA TO CSV
# ============================================================================
print("\n" + "="*70)
print("SAVING DATA TO CSV")
print("="*70)

# Create dataframe
df = pd.DataFrame({
    'time': pd.to_datetime(sst_global_monthly.time.values),
    'sst_K': sst_global_monthly.values,
    'sst_C': sst_global_monthly.values - 273.15,
    'precipitation_mm_per_day': precip_global_monthly.values
})

csv_path = OUTPUT_DIR / 'monthly_means.csv'
df.to_csv(csv_path, index=False, float_format='%.6f')
print(f"✓ Data saved to {csv_path}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nLast 5 rows:")
print(df.tail())

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)

