#!/usr/bin/env python3
"""
Simplified NeuralGCM stability test script.
Tests 20-year atmosphere-only simulation with historic SST/sea ice forcing.
Follows documentation closely to reproduce stable runs.

Performance optimization: Use --chunk-days to process large chunks (e.g., 30-90 days)
for faster execution while still saving daily snapshots with --save-freq-days 1.
"""

import os
import argparse
import gcsfs
import pickle
import neuralgcm
import xarray as xr
import numpy as np
import jax
import jax.numpy as jnp
from tqdm import tqdm
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils

# Configure JAX for multi-GPU
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=false'

# Enable data parallelism across GPUs
jax.config.update('jax_threefry_partitionable', True)

# Note: This script uses jax.tree.map (JAX v0.6.0+) instead of deprecated jax.tree_map

def parse_args():
    parser = argparse.ArgumentParser(description='Simple NeuralGCM stability test')
    parser.add_argument('--model', type=str, 
                        default='v1_precip/stochastic_precip_2_8_deg.pkl',
                        choices=['v1_precip/stochastic_precip_2_8_deg.pkl',
                                'v1_precip/stochastic_evap_2_8_deg.pkl',
                                'v1/deterministic_2_8_deg.pkl'],
                        help='Model to use')
    parser.add_argument('--years', type=int, default=20,
                        help='Number of years to simulate')
    parser.add_argument('--start-year', type=int, default=2001,
                        help='Start year for ERA5 data')
    parser.add_argument('--fix-surface-pressure', action='store_true',
                        help='Apply fix for global mean log surface pressure')
    parser.add_argument('--output', type=str, default='neuralgcm_simple_test.zarr',
                        help='Output zarr path')
    parser.add_argument('--save-freq-days', type=int, default=1,
                        help='Save frequency in days (default: 1 for daily output)')
    parser.add_argument('--chunk-days', type=int, default=None,
                        help='Chunk size in days for processing (default: same as save-freq-days). '
                        'Use larger chunks (e.g., 30-90 days) for faster execution.')
    parser.add_argument('--dt-hours', type=int, default=6,
                        help='Model timestep in hours (must divide 24)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for stochastic models')
    parser.add_argument('--warming', type=float, default=0.0,
                        choices=[0.0, 2.0, 4.0],
                        help='SST warming offset in Kelvin (0K, 2K, or 4K)')
    parser.add_argument('--use-persistence', action='store_true',
                        help='Use persistence forcing (repeat initial SST/ice) instead of historic')
    parser.add_argument('--save-all-timesteps', action='store_true',
                        help='Save all timesteps within each chunk (slower, much larger files). '
                        'Default: save only snapshots every N days.')
    return parser.parse_args()


def modify_checkpoint_for_stability(ckpt, fix_surface_pressure=True):
    """
    Modify checkpoint following documentation recommendations.
    Adds surface pressure diagnostic and optionally fixes global mean.
    """
    print("\n=== Modifying checkpoint ===")
    
    # Define inputs with surface pressure diagnostic
    new_inputs_to_units_mapping = {
        'u': 'meter / second',
        'v': 'meter / second',
        't': 'kelvin',
        'z': 'm**2 s**-2',
        'sim_time': 'dimensionless',
        'tracers': {
            'specific_humidity': 'dimensionless',
            'specific_cloud_liquid_water_content': 'dimensionless',
            'specific_cloud_ice_water_content': 'dimensionless',
        },
        'diagnostics': {
            'surface_pressure': 'kg / (meter s**2)',
        },
    }
    
    config_lines = [
        ckpt['model_config_str'],
        (
            'DimensionalLearnedPrimitiveToWeatherbenchDecoder.inputs_to_units_mapping'
            f' = {new_inputs_to_units_mapping}'
        ),
        (
            'DimensionalLearnedPrimitiveToWeatherbenchDecoder.diagnostics_module ='
            ' @NodalModelDiagnosticsDecoder'
        ),
        (
            'StochasticPhysicsParameterizationStep.diagnostics_module ='
            ' @SurfacePressureDiagnostics'
        ),
    ]
    
    if fix_surface_pressure:
        print("  ✓ Adding FixGlobalMeanFilter for surface pressure stability")
        config_lines.append(
            'dycore/SequentialStepFilter.filter_modules ='
            ' (@dycore/ExponentialFilter,@stability/ExponentialFilter,@surface_pressure/FixGlobalMeanFilter)'
        )
    else:
        print("  ⊗ NOT fixing global mean surface pressure")
    
    ckpt['model_config_str'] = '\n'.join(config_lines)
    return ckpt


def load_and_prepare_model(model_name, fix_surface_pressure):
    """Load model from GCS and optionally modify checkpoint."""
    print(f"\n=== Loading model: {model_name} ===")
    gcs = gcsfs.GCSFileSystem(token='anon')
    
    with gcs.open(f'gs://neuralgcm/models/{model_name}', 'rb') as f:
        ckpt = pickle.load(f)
    
    # Note: v1_precip models already have the fix, but we can add it anyway
    if fix_surface_pressure or 'surface_pressure' not in ckpt.get('model_config_str', ''):
        ckpt = modify_checkpoint_for_stability(ckpt, fix_surface_pressure)
    
    model = neuralgcm.PressureLevelModel.from_checkpoint(ckpt)
    print(f"  Model loaded successfully")
    print(f"  Input variables: {model.input_variables}")
    print(f"  Forcing variables: {model.forcing_variables}")
    
    return model


def prepare_era5_and_regridder(model):
    """Load ERA5 data and create regridder."""
    print("\n=== Loading ERA5 data ===")
    era5_path = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
    
    era5_full = xr.open_zarr(era5_path, chunks=None, storage_options={"token": "anon"})
    required_vars = model.input_variables + model.forcing_variables
    era5_full = era5_full[required_vars]
    
    # Create regridder
    source_grid = spherical_harmonic.Grid(
        latitude_nodes=era5_full.sizes["latitude"],
        longitude_nodes=era5_full.sizes["longitude"],
        latitude_spacing=xarray_utils.infer_latitude_spacing(era5_full.latitude),
        longitude_offset=xarray_utils.infer_longitude_offset(era5_full.longitude),
    )
    regridder = horizontal_interpolation.ConservativeRegridder(
        source_grid, model.data_coords.horizontal, skipna=True
    )
    
    print(f"  ERA5 grid: {era5_full.sizes['latitude']}x{era5_full.sizes['longitude']}")
    print(f"  Model grid: {model.data_coords.horizontal.latitude_nodes}x"
          f"{model.data_coords.horizontal.longitude_nodes}")
    
    return era5_full, regridder


def initialize_model_state(model, era5_full, regridder, init_time, rng_seed):
    """Initialize model state from ERA5 data."""
    print(f"\n=== Initializing model state at {init_time} ===")
    
    era5_init = era5_full.sel(time=init_time).compute()
    era5_init_regridded = xarray_utils.regrid(era5_init, regridder)
    era5_init_filled = xarray_utils.fill_nan_with_nearest(era5_init_regridded).astype("float32")
    
    inputs = model.inputs_from_xarray(era5_init_filled)
    forcings = model.forcings_from_xarray(era5_init_filled)
    rng = jax.random.key(rng_seed)
    
    state = model.encode(inputs, forcings, rng)
    print("  Initial state encoded")
    
    return state, era5_init_filled


def prepare_forcings(model, era5_full, regridder, start_time, num_days, use_persistence, warming_offset=0.0):
    """
    Prepare forcing data (SST, sea ice) for the simulation.
    Either use persistence (constant) or load historic data.
    Optionally apply warming offset to SST.
    
    Args:
        warming_offset: Temperature offset in Kelvin to add to SST (default: 0.0)
    
    Returns xarray Dataset with time dimension for model.forcings_from_xarray().
    """
    forcing_list = []
    
    if warming_offset != 0.0:
        print(f"  Applying SST warming: +{warming_offset}K")
    
    if use_persistence:
        print(f"  Using PERSISTENCE forcing (repeating {start_time})")
        # Load initial forcing once
        forcing_template = era5_full[model.forcing_variables].sel(time=start_time).compute()
        forcing_template = xarray_utils.regrid(forcing_template, regridder)
        forcing_template = xarray_utils.fill_nan_with_nearest(forcing_template).astype("float32")
        
        # Apply warming offset to SST if present
        if warming_offset != 0.0 and 'sea_surface_temperature' in forcing_template:
            forcing_template['sea_surface_temperature'] = forcing_template['sea_surface_temperature'] + warming_offset
        
        # Repeat for each day in the chunk
        for day_offset in range(num_days):
            current_time = start_time + np.timedelta64(day_offset, 'D')
            forcing_day = forcing_template.copy()
            forcing_day = forcing_day.assign_coords(time=current_time)
            forcing_list.append(forcing_day)
    else:
        print(f"  Loading HISTORIC forcing for {num_days} days")
        # Load time series day by day (ensures proper time dimension)
        for day_offset in range(num_days):
            current_time = start_time + np.timedelta64(day_offset, 'D')
            forcing_day = era5_full[model.forcing_variables].sel(time=current_time).compute()
            forcing_day = xarray_utils.regrid(forcing_day, regridder)
            forcing_day = xarray_utils.fill_nan_with_nearest(forcing_day).astype("float32")
            
            # Apply warming offset to SST if present
            if warming_offset != 0.0 and 'sea_surface_temperature' in forcing_day:
                forcing_day['sea_surface_temperature'] = forcing_day['sea_surface_temperature'] + warming_offset
            
            forcing_list.append(forcing_day)
    
    # Concatenate into time series
    forcings_xarray = xr.concat(forcing_list, dim='time')
    return model.forcings_from_xarray(forcings_xarray)


def check_stability(ds, chunk_idx):
    """Check for NaN or extreme values indicating instability."""
    for var in ds.data_vars:
        data = ds[var].values
        if np.any(np.isnan(data)):
            print(f"  ⚠️  WARNING: NaN detected in {var} at chunk {chunk_idx}!")
            return False
        if np.any(np.isinf(data)):
            print(f"  ⚠️  WARNING: Inf detected in {var} at chunk {chunk_idx}!")
            return False
        
        # Check for extreme values (likely instability)
        if var == 'temperature':
            if np.any(data < 100) or np.any(data > 400):
                print(f"  ⚠️  WARNING: Extreme temperature detected: "
                      f"min={data.min():.1f}K, max={data.max():.1f}K at chunk {chunk_idx}!")
                return False
    
    return True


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


def main():
    args = parse_args()
    
    print("=" * 70)
    print("NeuralGCM Simple Stability Test")
    print("=" * 70)
    print(f"Model: {args.model}")
    print(f"Duration: {args.years} years")
    print(f"Start year: {args.start_year}")
    print(f"Fix surface pressure: {args.fix_surface_pressure}")
    print(f"Forcing: {'Persistence' if args.use_persistence else 'Historic'}")
    print(f"SST Warming: +{args.warming}K")
    print(f"Save frequency: {args.save_freq_days} days")
    print(f"Chunk size: {args.chunk_days if args.chunk_days else args.save_freq_days} days")
    print(f"Output: {args.output}")
    print(f"Random seed: {args.seed}")
    
    devices = jax.devices()
    print(f"\nJAX devices: {len(devices)} x {devices[0].platform}")
    if len(devices) > 1:
        print(f"  Multi-GPU enabled: {[str(d) for d in devices]}")
        print(f"  Model will automatically distribute computation across GPUs")
    
    # Load model
    model = load_and_prepare_model(args.model, args.fix_surface_pressure)
    
    # Prepare ERA5 and regridder
    era5_full, regridder = prepare_era5_and_regridder(model)
    
    # Initialize
    init_time = np.datetime64(f'{args.start_year}-01-01T00:00:00')
    state, era5_init = initialize_model_state(model, era5_full, regridder, init_time, args.seed)
    
    # Simulation parameters
    total_days = args.years * 365
    steps_per_day = 24 // args.dt_hours
    dt = np.timedelta64(args.dt_hours, 'h')
    save_freq_steps = args.save_freq_days * steps_per_day
    
    # Chunk size for processing (can be larger than save frequency for speed)
    chunk_days = args.chunk_days if args.chunk_days is not None else args.save_freq_days
    
    print(f"\n=== Starting simulation ===")
    print(f"Total days: {total_days}")
    print(f"Timestep: {args.dt_hours}h ({steps_per_day} steps/day)")
    print(f"Chunk size: {chunk_days} days (process {chunk_days * steps_per_day} steps at once)")
    if args.save_all_timesteps:
        print(f"Save mode: ALL timesteps every {args.save_freq_days} days")
        print(f"  Total timesteps to save: ~{total_days * steps_per_day}")
        print(f"  ⚠️  Warning: Large storage required!")
    else:
        print(f"Save mode: SNAPSHOTS every {args.save_freq_days} days")
        print(f"  Total snapshots: {total_days // args.save_freq_days + 1}")
        if chunk_days > args.save_freq_days:
            print(f"  Using large chunks for speed: {total_days // chunk_days + 1} chunks of {chunk_days} days")
        print(f"  Optimized for speed and storage")
    
    # Main simulation loop
    first_output = True
    current_day = 0
    save_counter = 0
    
    # Create progress bar for the simulation
    pbar = tqdm(total=total_days, desc="Simulating", unit="day", 
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} days [{elapsed}<{remaining}, {rate_fmt}]')
    
    # Save initial state first
    # We need to run one step to get diagnostics like surface_pressure
    print(f"\n--- Saving initial state (Day 0) ---")
    
    # Prepare forcings for 1 day (needed for model.unroll to work properly)
    init_forcings = prepare_forcings(
        model, era5_full, regridder, 
        init_time, 1,  # Just 1 day
        args.use_persistence,
        warming_offset=args.warming
    )
    
    # Run one step to get outputs with diagnostics (start_with_input=True returns the input state)
    _, init_outputs = model.unroll(
        state, init_forcings,
        steps=1,
        timedelta=dt,
        start_with_input=True  # Include initial state in output (2 timesteps: initial + after 1 step)
    )
    
    # Extract only the first timestep (the initial state at t=0)
    init_outputs_first = jax.tree.map(lambda x: x[0:1], init_outputs)
    init_times = np.array([init_time], dtype='datetime64[ns]')
    preds_ds = model.data_to_xarray(init_outputs_first, times=init_times)
    
    # Convert to numpy for zarr compatibility
    preds_ds = ensure_numpy_dataset(preds_ds.compute())
    
    if not check_stability(preds_ds, 0):
        print("❌ Initial state has issues!")
    
    preds_ds.to_zarr(args.output, mode="w")
    print(f"  Initial state saved")
    print(f"  Variables: {list(preds_ds.data_vars.keys())}")
    first_output = False
    save_counter += 1
    
    while current_day < total_days:
        days_in_chunk = min(chunk_days, total_days - current_day)
        steps_in_chunk = days_in_chunk * steps_per_day
        
        tqdm.write(f"\n--- Day {current_day+1}-{current_day + days_in_chunk} (running {steps_in_chunk} steps) ---")
        
        # Prepare forcings for this chunk
        chunk_start_time = init_time + np.timedelta64(current_day, 'D')
        forcings = prepare_forcings(
            model, era5_full, regridder, 
            chunk_start_time, days_in_chunk, 
            args.use_persistence,
            warming_offset=args.warming
        )
        
        # Run model (automatically uses all available GPUs via JAX)
        tqdm.write(f"  Running simulation...")
        state, outputs = model.unroll(
            state, forcings, 
            steps=steps_in_chunk,
            timedelta=dt,
            start_with_input=False  # Don't include input in output
        )
        
        # Prepare output based on save mode
        if args.save_all_timesteps:
            # Save all timesteps in this chunk
            times = [chunk_start_time + np.timedelta64((i+1) * args.dt_hours, 'h') 
                     for i in range(steps_in_chunk)]
            times = np.array(times, dtype='datetime64[ns]')
            preds_ds = model.data_to_xarray(outputs, times=times)
            
            # Check stability and save
            if not check_stability(preds_ds, save_counter):
                tqdm.write("\n❌ INSTABILITY DETECTED - Stopping simulation")
                tqdm.write(f"   Failed at day {current_day + days_in_chunk}")
                break
            
            # Convert to numpy and save to zarr
            preds_ds = ensure_numpy_dataset(preds_ds)
            preds_ds.to_zarr(args.output, mode="a", append_dim="time")
            tqdm.write(f"  All timesteps saved (total chunks: {save_counter + 1})")
            save_counter += 1
        else:
            # Extract snapshots at save_freq_days intervals
            # Calculate which days in this chunk should be saved
            save_days = []
            for day_offset in range(days_in_chunk):
                abs_day = current_day + day_offset + 1  # +1 because we count from day 1
                if abs_day % args.save_freq_days == 0:
                    save_days.append(day_offset + 1)  # Day within chunk (1-indexed)
            
            # If no scheduled saves in this chunk, save the final day
            if not save_days:
                save_days = [days_in_chunk]
            
            tqdm.write(f"  Extracting snapshots for days: {save_days}")
            
            # Extract and save each snapshot
            instability_detected = False
            for day_in_chunk in save_days:
                # Calculate timestep index (0-indexed)
                timestep_idx = day_in_chunk * steps_per_day - 1
                
                # Extract the snapshot at this timestep
                snapshot_time = chunk_start_time + np.timedelta64(day_in_chunk, 'D')
                times = np.array([snapshot_time], dtype='datetime64[ns]')
                
                snapshot_outputs = jax.tree.map(lambda x: x[timestep_idx:timestep_idx+1], outputs)
                preds_ds = model.data_to_xarray(snapshot_outputs, times=times)
                
                # Check stability
                if not check_stability(preds_ds, save_counter):
                    tqdm.write("\n❌ INSTABILITY DETECTED - Stopping simulation")
                    tqdm.write(f"   Failed at day {current_day + day_in_chunk}")
                    instability_detected = True
                    break
                
                # Print diagnostics (only print every 30 days to reduce output noise)
                if (current_day + day_in_chunk) % 30 == 0:
                    if 'surface_pressure' in preds_ds:
                        sp_mean = float(preds_ds.surface_pressure.mean().values)
                        sp_std = float(preds_ds.surface_pressure.std().values)
                        tqdm.write(f"    Day {current_day + day_in_chunk}: Surface pressure: mean={sp_mean:.1f} Pa, std={sp_std:.1f} Pa")
                    
                    if 'temperature' in preds_ds:
                        t_mean = float(preds_ds.temperature.mean().values)
                        t_min = float(preds_ds.temperature.min().values)
                        t_max = float(preds_ds.temperature.max().values)
                        tqdm.write(f"    Day {current_day + day_in_chunk}: Temperature: mean={t_mean:.1f}K, range=[{t_min:.1f}, {t_max:.1f}]K")
                
                # Convert to numpy and save to zarr
                preds_ds = ensure_numpy_dataset(preds_ds)
                preds_ds.to_zarr(args.output, mode="a", append_dim="time")
                save_counter += 1
            
            # Check if we need to break outer loop
            if instability_detected:
                break
            
            tqdm.write(f"  Snapshots saved (total: {save_counter})")
        
        current_day += days_in_chunk
        pbar.update(days_in_chunk)
    
    pbar.close()
    
    if current_day >= total_days:
        print("\n" + "=" * 70)
        print("✓ SIMULATION COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        print(f"Simulated {args.years} years ({total_days} days)")
        print(f"Output saved to: {args.output}")
        print(f"Model remained stable throughout the simulation")
    else:
        print(f"\nSimulation stopped early at {current_day}/{total_days} days due to instability")


if __name__ == '__main__':
    main()

