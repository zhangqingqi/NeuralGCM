# NeuralGCM 20-year warming simulation
import os
import gcsfs, pickle
import neuralgcm
import xarray as xr
import numpy as np
import jax
import jax.numpy as jnp
import tqdm
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils

# Configure JAX for multi-GPU/CPU performance
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=false'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

# Enable JAX multi-threading for CPU operations
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + 
                           ' --xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=16')

# Check available devices
devices = jax.devices()
print(f"Available JAX devices: {devices}")
print(f"Number of devices: {len(devices)}")
print(f"Device type: {devices[0].platform}")

# Configuration
model_name = 'v1_precip/stochastic_precip_2_8_deg.pkl'
ARCO_ERA5_ZARR = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
PRECIP_MEASUREMENT_FREQ_H = 3
MY_RUN_OUT_ZARR = 'neuralgcm_warming_20yr.zarr'
RANDOM_SEED = 0  # Random seed for model initialization

# Load model
gcs = gcsfs.GCSFileSystem(token='anon')
with gcs.open(f'gs://neuralgcm/models/{model_name}', 'rb') as f:
    ckpt = pickle.load(f)
model = neuralgcm.PressureLevelModel.from_checkpoint(ckpt)

# Load ERA5 data and build regridder
era5_full = xr.open_zarr(ARCO_ERA5_ZARR, chunks=None, storage_options={"token": "anon"})
era5_full = era5_full[model.input_variables + model.forcing_variables]

init_time = np.datetime64("2001-01-01T00:00:00")
era5_init = era5_full.sel(time=init_time).compute()

source_grid = spherical_harmonic.Grid(
    latitude_nodes=era5_full.sizes["latitude"],
    longitude_nodes=era5_full.sizes["longitude"],
    latitude_spacing=xarray_utils.infer_latitude_spacing(era5_full.latitude),
    longitude_offset=xarray_utils.infer_longitude_offset(era5_full.longitude),
)
regridder = horizontal_interpolation.ConservativeRegridder(
    source_grid, model.data_coords.horizontal, skipna=True
)

# Initialize model state
era5_init_regridded = xarray_utils.regrid(era5_init, regridder)
era5_init_filled = xarray_utils.fill_nan_with_nearest(era5_init_regridded).astype("float32")

inputs_init = model.inputs_from_xarray(era5_init_filled)
forcings_init = model.forcings_from_xarray(era5_init_filled)
rng = jax.random.key(RANDOM_SEED)
state = model.encode(inputs_init, forcings_init, rng)

# Run configuration
YEARS_TO_RUN = 10
DAYS_PER_YEAR = 365
TOTAL_DAYS = YEARS_TO_RUN * DAYS_PER_YEAR
TOTAL_WARMING_K = 0.0 #2.0  # Total warming in Kelvin over simulation period
WARMING_PER_DAY = TOTAL_WARMING_K / TOTAL_DAYS if TOTAL_DAYS > 0 else 0.0
USE_PATTERN_WARMING = False  # True for polar amplification
DAYS_PER_CHUNK = 30  # Process multiple days at once (adjust for GPU memory)
SAVE_ALL_VARIABLES = True  # True to save all outputs, False for selected only
SELECTED_VARIABLES = ["precipitation_cumulative_mean", "evaporation", 
                      "geopotential", "temperature", "specific_humidity"]


def _to_numpy_array(array_like):
    """Return a NumPy ndarray regardless of upstream array backend (e.g., JAX)."""
    if isinstance(array_like, np.ndarray):
        return array_like
    try:
        return np.asarray(jax.device_get(array_like))
    except Exception:
        return np.asarray(array_like)


def ensure_numpy_dataset(ds: xr.Dataset) -> xr.Dataset:
    """Convert all data/coords within a Dataset to NumPy arrays for Zarr IO."""
    ds = ds.copy()
    for coord_name in list(ds.coords):
        coord = ds.coords[coord_name]
        ds.coords[coord_name] = coord.copy(data=_to_numpy_array(coord.data))
    for var_name in list(ds.data_vars):
        data_array = ds[var_name]
        ds[var_name] = data_array.copy(data=_to_numpy_array(data_array.data))
    return ds


dt = np.timedelta64(PRECIP_MEASUREMENT_FREQ_H, "h")
STEPS_PER_DAY = 24 // PRECIP_MEASUREMENT_FREQ_H
num_full_chunks = TOTAL_DAYS // DAYS_PER_CHUNK
remaining_days = TOTAL_DAYS % DAYS_PER_CHUNK
first_output = True
pattern_weights = None

chunk_info = [(i, DAYS_PER_CHUNK) for i in range(num_full_chunks)]
if remaining_days > 0:
    chunk_info.append((num_full_chunks, remaining_days))

# Main processing loop
for chunk_idx, days_in_chunk in tqdm.tqdm(chunk_info, desc="NeuralGCM warming run", unit="chunk"):
    start_day = chunk_idx * DAYS_PER_CHUNK
    forcing_list = []
    
    # Load and prepare forcings with warming
    for day_idx in range(start_day, start_day + days_in_chunk):
        current_time = init_time + np.timedelta64(day_idx, "D")
        current_warming = day_idx * WARMING_PER_DAY
        
        era5_forcing = era5_full[model.forcing_variables].sel(time=current_time).compute()
        era5_forcing = xarray_utils.regrid(era5_forcing, regridder)
        era5_forcing = xarray_utils.fill_nan_with_nearest(era5_forcing)
        
        # Apply warming to SST
        if 'sea_surface_temperature' in era5_forcing:
            if USE_PATTERN_WARMING:
                if pattern_weights is None:
                    lat_rad = np.radians(era5_forcing.latitude.values)
                    pattern_weights = xr.DataArray(
                        1.0 + (1.0 - np.cos(lat_rad)),
                        coords={'latitude': era5_forcing.latitude}, dims=['latitude']
                    )
                era5_forcing['sea_surface_temperature'] += current_warming * pattern_weights
            else:
                era5_forcing['sea_surface_temperature'] += current_warming
        
        # Reduce sea ice with warming
        if 'sea_ice_cover' in era5_forcing and current_warming > 0:
            ice_reduction = max(0.7, 1.0 - (current_warming / TOTAL_WARMING_K) * 0.3)
            era5_forcing['sea_ice_cover'] = (era5_forcing['sea_ice_cover'] * ice_reduction).clip(min=0.0)
        
        forcing_list.append(era5_forcing)
    
    # Concatenate and run model
    forcings_chunk = xr.concat(forcing_list, dim='time')
    forcings_model = model.forcings_from_xarray(forcings_chunk)
    steps_this_chunk = STEPS_PER_DAY * days_in_chunk
    
    # Run model (NeuralGCM has internal optimizations, no need for external JIT)
    state, outputs = model.unroll(state, forcings_model, steps=steps_this_chunk, 
                                   timedelta=dt, start_with_input=False)
    
    # Build time coordinates
    base_time = init_time + np.timedelta64(start_day, "D")
    times = [base_time + np.timedelta64(d, "D") + np.timedelta64(s * PRECIP_MEASUREMENT_FREQ_H, "h")
             for d in range(days_in_chunk) for s in range(1, STEPS_PER_DAY + 1)]
    times = np.array(times, dtype='datetime64[ns]')
    
    preds_ds = model.data_to_xarray(outputs, times=times)
    
    # Variable selection
    if first_output:
        print(f"\nAvailable variables ({len(preds_ds.data_vars)}): {sorted(preds_ds.data_vars)}")
        if SAVE_ALL_VARIABLES:
            print(f"Saving ALL {len(preds_ds.data_vars)} variables\n")
        else:
            keep_vars = [v for v in SELECTED_VARIABLES if v in preds_ds]
            print(f"Saving {len(keep_vars)} selected variables: {keep_vars}\n")
    
    if not SAVE_ALL_VARIABLES:
        preds_ds = preds_ds[[v for v in SELECTED_VARIABLES if v in preds_ds]]
    
    # Resample to daily sum for precipitation
    # Group by day and sum precipitation variables
    preds_ds = ensure_numpy_dataset(preds_ds.compute())
    
    # Vectorized daily aggregation for better performance
    daily_data = []
    
    # Pre-identify precipitation variables
    precip_vars = [var for var in preds_ds.data_vars 
                   if 'precipitation' in var.lower() or 'precip' in var.lower()]
    other_vars = [var for var in preds_ds.data_vars if var not in precip_vars]
    
    for day_offset in range(days_in_chunk):
        day_start = day_offset * STEPS_PER_DAY
        day_end = (day_offset + 1) * STEPS_PER_DAY
        day_slice = preds_ds.isel(time=slice(day_start, day_end))
        
        # Create daily aggregated dataset
        daily_vars = {}
        
        # Sum precipitation variables
        for var in precip_vars:
            daily_vars[var] = day_slice[var].sum(dim='time')
        
        # Take last timestep for other variables
        for var in other_vars:
            daily_vars[var] = day_slice[var].isel(time=-1)
        
        day_time = base_time + np.timedelta64(day_offset, "D")
        daily_ds = xr.Dataset(daily_vars)
        daily_ds = daily_ds.assign_coords(time=day_time)
        daily_data.append(daily_ds)
    
    preds_ds = xr.concat(daily_data, dim='time')
    
    # Add metadata and save
    preds_ds.attrs.update({
        'warming_scenario': f'{TOTAL_WARMING_K}K over {YEARS_TO_RUN} years',
        'warming_per_day': float(WARMING_PER_DAY),
        'pattern_warming': USE_PATTERN_WARMING,
        'days_per_chunk': DAYS_PER_CHUNK,
        'temporal_resolution': 'daily',
        'precipitation_aggregation': 'daily_sum'
    })
    
    preds_ds.to_zarr(MY_RUN_OUT_ZARR, mode="w" if first_output else "a", 
                     append_dim=None if first_output else "time")
    first_output = False
    
    if chunk_idx % 10 == 0:
        avg_warming = (start_day + days_in_chunk/2) * WARMING_PER_DAY
        print(f"  Days {start_day}-{start_day + days_in_chunk}/{TOTAL_DAYS}, Avg warming: {avg_warming:.3f}K")

print(f"\n✓ Simulation complete! {TOTAL_WARMING_K}K warming over {YEARS_TO_RUN} years")
print(f"  Output: {MY_RUN_OUT_ZARR}")
print(f"  Variables: {'All' if SAVE_ALL_VARIABLES else SELECTED_VARIABLES}")
