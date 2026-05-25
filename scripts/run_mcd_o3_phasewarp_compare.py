#!/usr/bin/env python3
"""Run a Raw vs PhaseWarp comparison on five-year MCD ozone data.

This runner reuses the existing PredRNNv2 + PhaseWarp implementation and
builds a compact five-year dataset from ``Dataset/MCD_O3``:

* target: monthly-mean ``c_o3`` fields
* optional covariates: monthly-mean ``u``, ``v``, ``fluxsurf_dn_sw``, ``temp`` fields
* phase: month-bin midpoint, advanced by 360 degrees per Martian year

The MCD files are monthly averages, so the experiment compares a plain raw
history model against the same backbone with phase conditioning.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch


def add_model_dir_to_path() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    model_dir = repo_root / "models" / "训练模型"
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    return repo_root


def parse_active_uvst(text: str):
    text = (text or "").strip().upper()
    return tuple(ch for ch in ("U", "V", "S", "T") if ch in text)


def fresh_output_dir(root: Path, run_name: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{run_name}" if run_name else ""
    out_dir = root / f"mcd_o3_phasewarp_compare_{stamp}{suffix}"
    counter = 1
    while out_dir.exists():
        out_dir = root / f"mcd_o3_phasewarp_compare_{stamp}{suffix}_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def reduce_to_lat_lon(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    array = np.where(np.isfinite(array), array, np.nan)
    if array.ndim < 2:
        raise ValueError(f"Expected at least 2 dimensions, got {array.shape}")
    axes = tuple(range(max(0, array.ndim - 2)))
    if axes:
        array = np.nanmean(array, axis=axes)
    return np.asarray(array, dtype=np.float32)


def parse_year_month(path: Path) -> tuple[int, int]:
    match = re.match(r"MY(?P<year>\d+)_(?P<month>\d+)_me\.nc$", path.name)
    if match is None:
        raise ValueError(f"Unexpected MCD file name: {path.name}")
    return int(match.group("year")), int(match.group("month"))


def load_mcd_o3_monthly_cube(root: Path, years: tuple[int, ...]) -> dict:
    file_paths: list[Path] = []
    for year in years:
        year_dir = root / f"MY{year:02d}"
        if not year_dir.exists():
            raise FileNotFoundError(f"Missing MCD_O3 year directory: {year_dir}")
        for path in sorted(year_dir.glob(f"MY{year:02d}_*_me.nc")):
            if re.match(rf"^MY{year:02d}_\d{{2}}_me\.nc$", path.name):
                file_paths.append(path)

    if not file_paths:
        raise FileNotFoundError(f"No MCD_O3 *_me.nc files found under {root}")

    file_paths = sorted(file_paths, key=lambda p: (parse_year_month(p)[0], parse_year_month(p)[1]))

    o3_series = []
    u_series = []
    v_series = []
    s_series = []
    t_series = []
    phase_series = []
    sample_labels = []
    lat = None
    lon = None

    for path in file_paths:
        year, month = parse_year_month(path)
        sample_labels.append(f"MY{year:02d}_{month:02d}")

        with nc.Dataset(path) as ds:
            if lat is None:
                lat = np.asarray(ds.variables["latitude"][:], dtype=np.float32)
                lon = np.asarray(ds.variables["longitude"][:], dtype=np.float32)

            if "c_o3" not in ds.variables:
                raise KeyError(f"{path} does not contain c_o3")

            o3 = reduce_to_lat_lon(ds.variables["c_o3"][:])
            u = reduce_to_lat_lon(ds.variables["u"][:]) if "u" in ds.variables else None
            v = reduce_to_lat_lon(ds.variables["v"][:]) if "v" in ds.variables else None
            s = reduce_to_lat_lon(ds.variables["fluxsurf_dn_sw"][:]) if "fluxsurf_dn_sw" in ds.variables else None
            temp = reduce_to_lat_lon(ds.variables["temp"][:]) if "temp" in ds.variables else None

        if o3.ndim != 2:
            raise ValueError(f"Unexpected c_o3 shape after reduction for {path}: {o3.shape}")
        if u is None or v is None or s is None or temp is None:
            raise KeyError(f"{path} is missing one of the required covariates u/v/fluxsurf_dn_sw/temp")

        o3_series.append(o3)
        u_series.append(u)
        v_series.append(v)
        s_series.append(s)
        t_series.append(temp)

        year_offset = (year - years[0]) * 360.0
        month_center_deg = (month - 0.5) * 30.0
        phase_series.append(year_offset + month_center_deg)

    feature_cubes = {
        "O3": np.stack(o3_series, axis=0).astype(np.float32),
        "U": np.stack(u_series, axis=0).astype(np.float32),
        "V": np.stack(v_series, axis=0).astype(np.float32),
        "S": np.stack(s_series, axis=0).astype(np.float32),
        "T": np.stack(t_series, axis=0).astype(np.float32),
    }

    return {
        "feature_cubes": feature_cubes,
        "y_raw": feature_cubes["O3"],
        "ls_raw": np.asarray(phase_series, dtype=np.float32),
        "lat": lat,
        "lon": lon,
        "sample_labels": sample_labels,
        "source_files": [str(p) for p in file_paths],
    }


def write_summary(summary_path: Path, args, active_uvst, raw_metrics, phase_metrics, dataset) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    exists = summary_path.exists()
    columns = (
        "run_time",
        "input_root",
        "subset",
        "time_steps",
        "lat_size",
        "lon_size",
        "raw_rmse",
        "phase_rmse",
        "rmse_improve",
        "raw_mae",
        "phase_mae",
        "raw_r2",
        "phase_r2",
        "raw_smape",
        "phase_smape",
    )
    with summary_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "run_time": datetime.now().isoformat(timespec="seconds"),
                "input_root": os.path.abspath(args.input_root),
                "subset": "o3_" + "".join(active_uvst).lower() if active_uvst else "o3only",
                "time_steps": dataset["y_raw"].shape[0],
                "lat_size": dataset["y_raw"].shape[1],
                "lon_size": dataset["y_raw"].shape[2],
                "raw_rmse": f"{raw_metrics['rmse']:.6f}",
                "phase_rmse": f"{phase_metrics['rmse']:.6f}",
                "rmse_improve": f"{raw_metrics['rmse'] - phase_metrics['rmse']:.6f}",
                "raw_mae": f"{raw_metrics['mae']:.6f}",
                "phase_mae": f"{phase_metrics['mae']:.6f}",
                "raw_r2": f"{raw_metrics['r2']:.6f}",
                "phase_r2": f"{phase_metrics['r2']:.6f}",
                "raw_smape": f"{raw_metrics['smape']:.6f}",
                "phase_smape": f"{phase_metrics['smape']:.6f}",
            }
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Raw vs PhaseWarp on five-year MCD ozone data.")
    parser.add_argument("--input-root", default=os.path.join("Dataset", "MCD_O3"))
    parser.add_argument("--output-dir", default=os.path.join("experiments"))
    parser.add_argument("--active-uvst", default="UVST", help="Subset of UVST channels, e.g. UVST, UVT, UV, or empty string.")
    parser.add_argument("--years", nargs="+", type=int, default=[27, 28, 29, 30, 31])
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--filter-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Only load and validate the MCD dataset.")
    args = parser.parse_args()

    repo_root = add_model_dir_to_path()
    import predrnnv2_phasewarp_compare as mars  # noqa: WPS433

    active_uvst = parse_active_uvst(args.active_uvst)
    years = tuple(args.years)
    input_root = Path(args.input_root)
    if not input_root.is_absolute():
        input_root = (repo_root / input_root).resolve()

    dataset = load_mcd_o3_monthly_cube(input_root, years)

    out_root = repo_root / args.output_dir
    out_dir = fresh_output_dir(out_root, args.run_name)
    logs_dir = out_dir / "logs"
    results_dir = out_dir / "results"
    logs_dir.mkdir()
    results_dir.mkdir()
    log_path = logs_dir / "train.log"
    summary_path = out_dir / "summary.tsv"
    metadata_path = out_dir / "metadata.json"

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "input_root": str(input_root),
        "years": years,
        "active_uvst": active_uvst,
        "subset_tag": mars.build_subset_tag(active_uvst),
        "phase_definition": "month-bin midpoint; +360 deg per Martian year",
        "sample_labels": dataset["sample_labels"],
        "source_files": dataset["source_files"],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(Tee(sys.stdout, log_file)):
        print(f"Output directory: {out_dir}")
        print(f"Input root: {input_root}")
        print(f"Years: {years}")
        print(f"Active UVST: {active_uvst or 'O3 only'}")
        print(f"Dataset shape: time={dataset['y_raw'].shape[0]}, lat={dataset['y_raw'].shape[1]}, lon={dataset['y_raw'].shape[2]}")
        print(f"Phase definition: month-bin midpoint + 360 deg/year")
        print(f"Time labels: {dataset['sample_labels'][0]} -> {dataset['sample_labels'][-1]}")

        min_steps = args.window + args.horizon + 2
        if dataset["y_raw"].shape[0] < min_steps:
            raise ValueError(
                f"Need at least {min_steps} time steps for window={args.window} and horizon={args.horizon}; "
                f"got {dataset['y_raw'].shape[0]}"
            )

        if args.dry_run:
            print("Dry run requested; skipping training.")
            return 0

        mars.set_random_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training device: {device}")

        train_loader, test_loader, y_mean, y_std, input_keys = mars.build_grid_dataloaders(
            feature_cubes=dataset["feature_cubes"],
            y_raw=dataset["y_raw"],
            ls_raw=dataset["ls_raw"],
            active_uvst=active_uvst,
            window=args.window,
            horizon=args.horizon,
            batch_size=args.batch_size,
        )
        print(f"Input channels: {input_keys}")
        print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

        lat_size, lon_size = dataset["y_raw"].shape[1], dataset["y_raw"].shape[2]
        hidden_dims = [args.hidden_dim] * args.num_layers
        subset_tag = mars.build_subset_tag(active_uvst)

        raw_metrics = mars.train_and_evaluate(
            branch_name="Raw",
            subset_tag=subset_tag,
            active_uvst=active_uvst,
            use_phase_warp=False,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            y_std=y_std,
            y_mean=y_mean,
            lat_size=lat_size,
            lon_size=lon_size,
            horizon=args.horizon,
            hidden_dims=hidden_dims,
            filter_size=args.filter_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            results_dir=results_dir,
        )

        phase_metrics = mars.train_and_evaluate(
            branch_name="PhaseWarp",
            subset_tag=subset_tag,
            active_uvst=active_uvst,
            use_phase_warp=True,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            y_std=y_std,
            y_mean=y_mean,
            lat_size=lat_size,
            lon_size=lon_size,
            horizon=args.horizon,
            hidden_dims=hidden_dims,
            filter_size=args.filter_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            early_stopping_patience=args.early_stopping_patience,
            results_dir=results_dir,
        )

        write_summary(summary_path, args, active_uvst, raw_metrics, phase_metrics, dataset)

        print("\n[MCD O3 Raw vs PhaseWarp Summary]")
        print(f"RMSE improvement: {raw_metrics['rmse'] - phase_metrics['rmse']:.6f}")
        print(f"MAE improvement : {raw_metrics['mae'] - phase_metrics['mae']:.6f}")
        print(f"R2 gain         : {phase_metrics['r2'] - raw_metrics['r2']:.6f}")
        print(f"Summary saved   : {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
