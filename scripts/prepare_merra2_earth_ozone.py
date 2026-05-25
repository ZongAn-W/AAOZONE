"""
Prepare local MERRA-2 NetCDF files for the AAOzone PhaseWarp experiment.

The output is a compact .npz file with the same logical channels used by the
Mars experiments:

    O3, U, V, S, T, season_phase

For Earth, season_phase is the annual day-of-year phase in degrees. It is used
as the Ls-like phase coordinate by the existing PhaseWarp front-end.
"""

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime

import netCDF4 as nc
import numpy as np


CHANNEL_ALIASES = {
    "O3": ("TO3", "TCO3", "O3COL", "O3_COLUMN", "total_ozone_column"),
    "U": ("U10M", "U2M", "U50M", "U850", "U"),
    "V": ("V10M", "V2M", "V50M", "V850", "V"),
    "T": ("T2M", "T10M", "T850", "T"),
    "S": ("SWGDN", "SWTDN", "SWGDNCLR", "SWLAND", "SWNETSRF"),
}
CHANNEL_ORDER = ("O3", "U", "V", "S", "T")
GRID_COORD_ALIASES = {
    "lat": ("lat", "latitude", "LAT", "Latitude"),
    "lon": ("lon", "longitude", "LON", "Longitude"),
    "time": ("time", "Time", "TIME"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert local MERRA-2 NetCDF files into AAOzone Earth-ozone npz format."
    )
    parser.add_argument("--input-dir", default=os.path.join("Dataset", "MERRA2", "raw"))
    parser.add_argument("--output", default=os.path.join("Dataset", "MERRA2", "processed", "merra2_earth_ozone_uvst.npz"))
    parser.add_argument("--temporal", choices=("daily", "hourly"), default="daily")
    parser.add_argument("--lat-min", type=float, default=-90.0)
    parser.add_argument("--lat-max", type=float, default=90.0)
    parser.add_argument("--lon-min", type=float, default=-180.0)
    parser.add_argument("--lon-max", type=float, default=180.0)
    parser.add_argument("--lat-stride", type=int, default=4)
    parser.add_argument("--lon-stride", type=int, default=4)
    parser.add_argument("--time-stride", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--level-index", type=int, default=0)
    parser.add_argument("--o3-var", default=None)
    parser.add_argument("--u-var", default=None)
    parser.add_argument("--v-var", default=None)
    parser.add_argument("--t-var", default=None)
    parser.add_argument("--s-var", default=None)
    return parser.parse_args()


def find_coord_var(ds, coord_name):
    for candidate in GRID_COORD_ALIASES[coord_name]:
        if candidate in ds.variables:
            return candidate
    raise KeyError(f"Could not find {coord_name} coordinate. Tried {GRID_COORD_ALIASES[coord_name]}.")


def list_netcdf_files(input_dir):
    netcdf_files = []
    for root, _, files in os.walk(input_dir):
        for name in files:
            lower_name = name.lower()
            if lower_name.endswith((".nc", ".nc4", ".cdf", ".ncdf")):
                netcdf_files.append(os.path.join(root, name))
    return sorted(netcdf_files)


def normalize_lon(lon_values):
    return ((lon_values + 180.0) % 360.0) - 180.0


def build_grid_selection(ds, args):
    lat_name = find_coord_var(ds, "lat")
    lon_name = find_coord_var(ds, "lon")
    lat = np.asarray(ds.variables[lat_name][:], dtype=np.float32)
    lon_raw = np.asarray(ds.variables[lon_name][:], dtype=np.float32)
    lon = normalize_lon(lon_raw)

    lat_mask = (lat >= args.lat_min) & (lat <= args.lat_max)
    lon_mask = (lon >= args.lon_min) & (lon <= args.lon_max)
    lat_idx = np.where(lat_mask)[0][:: max(1, args.lat_stride)]
    lon_idx = np.where(lon_mask)[0]
    lon_idx = lon_idx[np.argsort(lon[lon_idx])][:: max(1, args.lon_stride)]

    if len(lat_idx) == 0 or len(lon_idx) == 0:
        raise ValueError("The requested lat/lon subset is empty.")

    return lat_name, lon_name, lat_idx, lon_idx, lat[lat_idx], lon[lon_idx]


def resolve_channel_var(ds, channel, explicit_name):
    if explicit_name:
        return explicit_name if explicit_name in ds.variables else None
    for candidate in CHANNEL_ALIASES[channel]:
        if candidate in ds.variables:
            return candidate
    return None


def decode_times(ds):
    time_name = find_coord_var(ds, "time")
    time_var = ds.variables[time_name]
    units = getattr(time_var, "units", None)
    calendar = getattr(time_var, "calendar", "standard")
    if units is None:
        raise ValueError(f"Time variable {time_name} is missing units.")

    decoded = nc.num2date(
        time_var[:],
        units=units,
        calendar=calendar,
        only_use_cftime_datetimes=False,
        only_use_python_datetimes=True,
    )
    return [datetime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second) for dt in decoded]


def read_variable_cube(ds, var_name, lat_idx, lon_idx, level_index):
    var = ds.variables[var_name]
    dims = tuple(dim.lower() for dim in var.dimensions)
    data = var[:]
    data = np.ma.filled(data, np.nan).astype(np.float32)

    time_axis = next((idx for idx, dim in enumerate(dims) if "time" in dim), None)
    lat_axis = next((idx for idx, dim in enumerate(dims) if dim in ("lat", "latitude") or "lat" in dim), None)
    lon_axis = next((idx for idx, dim in enumerate(dims) if dim in ("lon", "longitude") or "lon" in dim), None)

    if time_axis is None or lat_axis is None or lon_axis is None:
        raise ValueError(f"{var_name} must have time, lat, and lon dimensions; got {var.dimensions}.")

    data = np.moveaxis(data, (time_axis, lat_axis, lon_axis), (0, 1, 2))
    while data.ndim > 3:
        data = np.take(data, indices=level_index, axis=3)

    data = data[:, lat_idx, :]
    data = data[:, :, lon_idx]

    bad = ~np.isfinite(data) | (np.abs(data) > 1e20)
    if np.any(bad):
        data[bad] = np.nan
    return data


def make_time_key(dt, temporal):
    if temporal == "daily":
        return dt.date().isoformat()
    return dt.isoformat(timespec="minutes")


def annual_phase_from_key(time_key):
    dt = datetime.fromisoformat(time_key if "T" in time_key else f"{time_key}T12:00")
    year_start = datetime(dt.year, 1, 1)
    next_year = datetime(dt.year + 1, 1, 1)
    elapsed = (dt - year_start).total_seconds()
    year_seconds = (next_year - year_start).total_seconds()
    return np.float32((elapsed / year_seconds) * 360.0)


def add_channel_records(records, channel, times, cube, temporal, time_stride, overwrite=True):
    grouped = defaultdict(list)
    step = max(1, time_stride)
    for time_idx in range(0, len(times), step):
        key = make_time_key(times[time_idx], temporal)
        grouped[key].append(cube[time_idx])

    for key, values in grouped.items():
        if not overwrite and key in records[channel]:
            continue
        records[channel][key] = np.nanmean(np.stack(values, axis=0), axis=0).astype(np.float32)


def load_records(args):
    files = list_netcdf_files(args.input_dir)
    if not files:
        raise FileNotFoundError(f"No NetCDF files found under {args.input_dir}")

    explicit = {
        "O3": args.o3_var,
        "U": args.u_var,
        "V": args.v_var,
        "T": args.t_var,
        "S": args.s_var,
    }
    records = {channel: {} for channel in CHANNEL_ORDER}
    used_vars = {channel: set() for channel in CHANNEL_ORDER}
    lat_out = None
    lon_out = None

    for file_path in files:
        with nc.Dataset(file_path) as ds:
            found_channels = []
            for channel in CHANNEL_ORDER:
                var_name = resolve_channel_var(ds, channel, explicit[channel])
                if var_name:
                    found_channels.append((channel, var_name))
            if not found_channels:
                continue

            _, _, lat_idx, lon_idx, lat, lon = build_grid_selection(ds, args)
            if lat_out is None:
                lat_out = lat
                lon_out = lon
            else:
                if lat.shape != lat_out.shape or lon.shape != lon_out.shape:
                    raise ValueError(f"Grid mismatch after subsetting in {file_path}")

            times = decode_times(ds)
            for channel, var_name in found_channels:
                cube = read_variable_cube(ds, var_name, lat_idx, lon_idx, args.level_index)
                add_channel_records(
                    records,
                    channel,
                    times,
                    cube,
                    args.temporal,
                    args.time_stride,
                    overwrite=(channel != "O3"),
                )
                used_vars[channel].add(var_name)
                print(f"Loaded {channel} from {os.path.basename(file_path)}::{var_name} -> {cube.shape}")

    missing = [channel for channel in CHANNEL_ORDER if not records[channel]]
    if missing:
        raise ValueError(f"Missing required channels after scanning files: {missing}")

    return records, lat_out, lon_out, used_vars, files


def build_aligned_arrays(records, max_steps):
    common_keys = set(records["O3"])
    for channel in CHANNEL_ORDER[1:]:
        common_keys &= set(records[channel])
    time_keys = sorted(common_keys)
    if max_steps is not None:
        time_keys = time_keys[:max_steps]
    if not time_keys:
        raise ValueError("No common time stamps across O3, U, V, S, and T.")

    arrays = {}
    for channel in CHANNEL_ORDER:
        arrays[channel] = np.stack([records[channel][key] for key in time_keys], axis=0).astype(np.float32)
        arrays[channel] = np.nan_to_num(arrays[channel], nan=0.0, posinf=0.0, neginf=0.0)

    season_phase = np.asarray([annual_phase_from_key(key) for key in time_keys], dtype=np.float32)
    return arrays, np.asarray(time_keys), season_phase


def main():
    args = parse_args()
    records, lat, lon, used_vars, files = load_records(args)
    arrays, time_keys, season_phase = build_aligned_arrays(records, args.max_steps)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    metadata = {
        "input_dir": os.path.abspath(args.input_dir),
        "temporal": args.temporal,
        "lat_min": args.lat_min,
        "lat_max": args.lat_max,
        "lon_min": args.lon_min,
        "lon_max": args.lon_max,
        "lat_stride": args.lat_stride,
        "lon_stride": args.lon_stride,
        "time_stride": args.time_stride,
        "used_variables": {key: sorted(value) for key, value in used_vars.items()},
        "file_count": len(files),
    }

    np.savez_compressed(
        args.output,
        O3=arrays["O3"],
        U=arrays["U"],
        V=arrays["V"],
        S=arrays["S"],
        T=arrays["T"],
        season_phase=season_phase,
        lat=lat.astype(np.float32),
        lon=lon.astype(np.float32),
        time_iso=time_keys.astype("U32"),
        metadata=json.dumps(metadata, ensure_ascii=True),
    )

    print(f"\nSaved: {args.output}")
    print(f"Time steps: {len(time_keys)} | Grid: {len(lat)} x {len(lon)}")
    print(f"Used variables: {metadata['used_variables']}")


if __name__ == "__main__":
    main()
