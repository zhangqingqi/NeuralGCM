import argparse
import json
import pickle
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import gcsfs
import jax
import neuralgcm
import numpy as np
import tqdm
import xarray as xr
from dinosaur import horizontal_interpolation, spherical_harmonic, xarray_utils

# NeuralGCM 20-year warming simulation
MODEL_NAME_DEFAULT = 'v1_precip/stochastic_precip_2_8_deg.pkl'
ERA5_ZARR_DEFAULT = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
DEFAULT_SELECTED_VARIABLES = [
    "precipitation_cumulative_mean",
    "evaporation",
    "geopotential",
    "temperature",
    "specific_humidity",
]
DAYS_PER_YEAR = 365


@dataclass
class SimulationConfig:
    model_name: str = MODEL_NAME_DEFAULT
    era5_zarr: str = ERA5_ZARR_DEFAULT
    precip_measurement_freq_h: int = 3
    years_to_run: int = 20
    total_warming_k: float = 2.0
    use_pattern_warming: bool = False
    days_per_chunk: int = 30
    save_all_variables: bool = True
    selected_variables: List[str] = field(default_factory=lambda: list(DEFAULT_SELECTED_VARIABLES))
    output_dir: str = "./outputs"
    output_prefix: str = "neuralgcm_warming"
    output_path: Optional[str] = None
    run_name: Optional[str] = None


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


def sanitize_token(value: str) -> str:
    safe = re.sub(r"[^0-9A-Za-z._-]", "-", str(value))
    return safe or "run"


def load_config_from_file(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("PyYAML is required to read YAML configs.") from exc
        with path.open("r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp)
    else:
        with path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON/YAML object.")
    return data


def apply_overrides(cfg: SimulationConfig, overrides: dict) -> SimulationConfig:
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown config key: {key}")
        if key == "selected_variables" and value is not None:
            if isinstance(value, (list, tuple)):
                value = [str(v) for v in value]
            else:
                value = [str(value)]
        setattr(cfg, key, value)
    return cfg


def finalize_config(cfg: SimulationConfig) -> SimulationConfig:
    if not cfg.save_all_variables and not cfg.selected_variables:
        raise ValueError("selected_variables must be provided when save_all_variables is False.")
    cfg.output_dir = str(Path(cfg.output_dir).expanduser().resolve())
    if not cfg.output_prefix:
        cfg.output_prefix = "neuralgcm_warming"
    if cfg.output_path is None:
        token = cfg.run_name or f"{cfg.total_warming_k:g}K"
        token = sanitize_token(token).replace(".", "p")
        filename = f"{cfg.output_prefix}_{token}_{cfg.years_to_run}yr.zarr"
        cfg.output_path = str(Path(cfg.output_dir) / filename)
    else:
        cfg.output_path = str(Path(cfg.output_path).expanduser().resolve())
    Path(cfg.output_path).parent.mkdir(parents=True, exist_ok=True)
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run or submit NeuralGCM warming simulations with configurable parameters."
    )
    parser.add_argument("--config", type=str, help="Path to a JSON/YAML config file.")
    parser.add_argument("--model-name", type=str, help="Model checkpoint under gs://neuralgcm/models.")
    parser.add_argument("--era5-zarr", type=str, help="Custom ERA5 forcing Zarr path.")
    parser.add_argument("--years", type=int, help="Number of years to simulate.")
    parser.add_argument("--total-warming-k", type=float, help="Total warming over the full run.")
    parser.add_argument("--pattern-warming", dest="use_pattern_warming", action="store_true",
                        help="Enable latitude-dependent pattern warming.")
    parser.add_argument("--no-pattern-warming", dest="use_pattern_warming", action="store_false",
                        help="Disable pattern warming.")
    parser.set_defaults(use_pattern_warming=None)
    parser.add_argument("--days-per-chunk", type=int, help="Simulation chunk size in days.")
    parser.add_argument("--precip-freq-h", type=int, help="Precip measurement frequency in hours.")
    parser.add_argument("--selected-variables", nargs="+", help="Variables to persist when not saving all.")
    parser.add_argument("--save-selected-only", dest="save_all_variables", action="store_false",
                        help="Write only the variables passed via --selected-variables.")
    parser.add_argument("--save-all-variables", dest="save_all_variables", action="store_true",
                        help="Write every variable returned by the model.")
    parser.set_defaults(save_all_variables=None)
    parser.add_argument("--output", dest="output_path", type=str, help="Explicit output Zarr path.")
    parser.add_argument("--output-dir", type=str, help="Directory for auto-generated outputs.")
    parser.add_argument("--output-prefix", type=str, help="Filename prefix for auto outputs.")
    parser.add_argument("--run-name", type=str, help="Custom tag used in the auto-generated filename.")
    parser.add_argument("--submit", action="store_true",
                        help="Submit the run to Slurm instead of executing locally.")
    parser.add_argument("--slurm-partition", type=str, default="gpu")
    parser.add_argument("--slurm-time", type=str, default="48:00:00")
    parser.add_argument("--slurm-gpus", type=int, default=1)
    parser.add_argument("--slurm-cpus", type=int, default=8)
    parser.add_argument("--slurm-mem", type=str, default="64G")
    parser.add_argument("--slurm-account", type=str)
    parser.add_argument("--slurm-job-name", type=str)
    parser.add_argument("--slurm-script-dir", type=str, default="./slurm_jobs")
    parser.add_argument("--slurm-config-dir", type=str, default="./slurm_configs")
    parser.add_argument("--slurm-log-dir", type=str, default="./slurm_logs")
    parser.add_argument("--slurm-setup-cmd", type=str,
                        default="source ~/.bashrc && conda activate neuralgcm")
    parser.add_argument("--slurm-dry-run", action="store_true",
                        help="Write the sbatch/config files but do not call sbatch.")
    return parser


def build_config_from_args(args: argparse.Namespace) -> SimulationConfig:
    cfg = SimulationConfig()
    if args.config:
        cfg = apply_overrides(cfg, load_config_from_file(Path(args.config)))
    if args.model_name:
        cfg.model_name = args.model_name
    if args.era5_zarr:
        cfg.era5_zarr = args.era5_zarr
    if args.years is not None:
        cfg.years_to_run = args.years
    if args.total_warming_k is not None:
        cfg.total_warming_k = args.total_warming_k
    if args.use_pattern_warming is not None:
        cfg.use_pattern_warming = args.use_pattern_warming
    if args.days_per_chunk is not None:
        cfg.days_per_chunk = args.days_per_chunk
    if args.precip_freq_h is not None:
        cfg.precip_measurement_freq_h = args.precip_freq_h
    if args.selected_variables:
        cfg.selected_variables = args.selected_variables
    if args.save_all_variables is not None:
        cfg.save_all_variables = args.save_all_variables
    if args.output_path:
        cfg.output_path = args.output_path
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.output_prefix:
        cfg.output_prefix = args.output_prefix
    if args.run_name:
        cfg.run_name = args.run_name
    return finalize_config(cfg)


def run_simulation(cfg: SimulationConfig) -> None:
    print(f"NeuralGCM run configuration: warming={cfg.total_warming_k}K, years={cfg.years_to_run}, "
          f"output={cfg.output_path}")
    gcs = gcsfs.GCSFileSystem(token='anon')
    with gcs.open(f'gs://neuralgcm/models/{cfg.model_name}', 'rb') as f:
        ckpt = pickle.load(f)
    model = neuralgcm.PressureLevelModel.from_checkpoint(ckpt)

    era5_full = xr.open_zarr(cfg.era5_zarr, chunks=None, storage_options={"token": "anon"})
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

    era5_init_regridded = xarray_utils.regrid(era5_init, regridder)
    era5_init_filled = xarray_utils.fill_nan_with_nearest(era5_init_regridded).astype("float32")

    inputs_init = model.inputs_from_xarray(era5_init_filled)
    forcings_init = model.forcings_from_xarray(era5_init_filled)
    rng = jax.random.key(0)
    state = model.encode(inputs_init, forcings_init, rng)

    total_days = cfg.years_to_run * DAYS_PER_YEAR
    warming_per_day = cfg.total_warming_k / total_days if total_days else 0.0
    precip_freq = cfg.precip_measurement_freq_h
    dt = np.timedelta64(precip_freq, "h")
    steps_per_day = 24 // precip_freq
    num_full_chunks = total_days // cfg.days_per_chunk
    remaining_days = total_days % cfg.days_per_chunk
    first_output = True
    pattern_weights = None

    chunk_info = [(i, cfg.days_per_chunk) for i in range(num_full_chunks)]
    if remaining_days > 0:
        chunk_info.append((num_full_chunks, remaining_days))

    for chunk_idx, days_in_chunk in tqdm.tqdm(chunk_info, desc="NeuralGCM warming run", unit="chunk"):
        start_day = chunk_idx * cfg.days_per_chunk
        forcing_list = []

        for day_idx in range(start_day, start_day + days_in_chunk):
            current_time = init_time + np.timedelta64(day_idx, "D")
            current_warming = day_idx * warming_per_day

            era5_forcing = era5_full[model.forcing_variables].sel(time=current_time).compute()
            era5_forcing = xarray_utils.regrid(era5_forcing, regridder)
            era5_forcing = xarray_utils.fill_nan_with_nearest(era5_forcing)

            if 'sea_surface_temperature' in era5_forcing:
                if cfg.use_pattern_warming:
                    if pattern_weights is None:
                        lat_rad = np.radians(era5_forcing.latitude.values)
                        pattern_weights = xr.DataArray(
                            1.0 + (1.0 - np.cos(lat_rad)),
                            coords={'latitude': era5_forcing.latitude},
                            dims=['latitude']
                        )
                    era5_forcing['sea_surface_temperature'] += current_warming * pattern_weights
                else:
                    era5_forcing['sea_surface_temperature'] += current_warming

            if 'sea_ice_cover' in era5_forcing and current_warming > 0:
                ice_reduction = max(0.7, 1.0 - (current_warming / max(cfg.total_warming_k, 1e-6)) * 0.3)
                era5_forcing['sea_ice_cover'] = (era5_forcing['sea_ice_cover'] * ice_reduction).clip(min=0.0)

            forcing_list.append(era5_forcing)

        forcings_chunk = xr.concat(forcing_list, dim='time')
        forcings_model = model.forcings_from_xarray(forcings_chunk)
        steps_this_chunk = steps_per_day * days_in_chunk
        state, outputs = model.unroll(
            state,
            forcings_model,
            steps=steps_this_chunk,
            timedelta=dt,
            start_with_input=False,
        )

        base_time = init_time + np.timedelta64(start_day, "D")
        times = [
            base_time + np.timedelta64(d, "D") + np.timedelta64(s * precip_freq, "h")
            for d in range(days_in_chunk)
            for s in range(1, steps_per_day + 1)
        ]
        times = np.array(times, dtype='datetime64[ns]')

        preds_ds = model.data_to_xarray(outputs, times=times)

        if first_output:
            print(f"\nAvailable variables ({len(preds_ds.data_vars)}): {sorted(preds_ds.data_vars)}")
            if cfg.save_all_variables:
                print(f"Saving ALL {len(preds_ds.data_vars)} variables\n")
            else:
                keep_vars = [v for v in cfg.selected_variables if v in preds_ds]
                print(f"Saving {len(keep_vars)} selected variables: {keep_vars}\n")

        if not cfg.save_all_variables:
            preds_ds = preds_ds[[v for v in cfg.selected_variables if v in preds_ds]]

        preds_ds = ensure_numpy_dataset(preds_ds.compute())
        preds_ds.attrs.update({
            'warming_scenario': f'{cfg.total_warming_k}K over {cfg.years_to_run} years',
            'warming_per_day': float(warming_per_day),
            'pattern_warming': cfg.use_pattern_warming,
            'days_per_chunk': cfg.days_per_chunk,
        })

        preds_ds.to_zarr(
            cfg.output_path,
            mode="w" if first_output else "a",
            append_dim=None if first_output else "time",
        )
        first_output = False

        if chunk_idx % 10 == 0:
            avg_warming = (start_day + days_in_chunk / 2) * warming_per_day
            print(f"  Days {start_day}-{start_day + days_in_chunk}/{total_days}, "
                  f"Avg warming: {avg_warming:.3f}K")

    print(f"\n✓ Simulation complete! {cfg.total_warming_k}K warming over {cfg.years_to_run} years")
    print(f"  Output: {cfg.output_path}")
    print(f"  Variables: {'All' if cfg.save_all_variables else cfg.selected_variables}")


def submit_to_slurm(cfg: SimulationConfig, args: argparse.Namespace) -> None:
    job_token = sanitize_token(args.slurm_job_name or cfg.run_name or f"{cfg.total_warming_k:g}K")
    workdir = Path(__file__).resolve().parent
    script_self = Path(__file__).resolve()

    config_dir = Path(args.slurm_config_dir).expanduser().resolve()
    script_dir = Path(args.slurm_script_dir).expanduser().resolve()
    log_dir = Path(args.slurm_log_dir).expanduser().resolve()
    for directory in (config_dir, script_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / f"{job_token}.json"
    with config_path.open("w", encoding="utf-8") as fp:
        json.dump(asdict(cfg), fp, indent=2)

    sbatch_path = script_dir / f"{job_token}.sbatch"
    log_base = log_dir / job_token

    sb_lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_token}",
        f"#SBATCH --partition={args.slurm_partition}",
        f"#SBATCH --time={args.slurm_time}",
        f"#SBATCH --cpus-per-task={args.slurm_cpus}",
        f"#SBATCH --mem={args.slurm_mem}",
        f"#SBATCH --output={log_base}.%j.out",
        f"#SBATCH --error={log_base}.%j.err",
    ]
    if args.slurm_account:
        sb_lines.append(f"#SBATCH --account={args.slurm_account}")
    if args.slurm_gpus > 0:
        sb_lines.append(f"#SBATCH --gres=gpu:{args.slurm_gpus}")

    sb_lines += [
        "",
        "set -euo pipefail",
    ]
    setup_cmd = (args.slurm_setup_cmd or "").strip()
    if setup_cmd:
        sb_lines.append(setup_cmd)
    sb_lines += [
        f"cd {shlex.quote(str(workdir))}",
        f"python {shlex.quote(str(script_self))} --config {shlex.quote(str(config_path))}",
    ]

    with sbatch_path.open("w", encoding="utf-8") as fp:
        fp.write("\n".join(sb_lines) + "\n")

    if args.slurm_dry_run:
        print(f"[dry-run] Generated config {config_path} and sbatch {sbatch_path}")
        return

    try:
        result = subprocess.run(
            ["sbatch", str(sbatch_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        msg = result.stdout.strip() or result.stderr.strip()
        print(msg or f"Submitted job {job_token} via {sbatch_path}")
    except subprocess.CalledProcessError as exc:
        print(exc.stdout, file=sys.stderr)
        print(exc.stderr, file=sys.stderr)
        raise


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = build_config_from_args(args)
    if args.submit:
        submit_to_slurm(cfg, args)
    else:
        run_simulation(cfg)


if __name__ == "__main__":
    main()
