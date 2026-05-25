"""
Run region-wise Raw vs PhaseWarp experiments on prepared MERRA-2 ozone data.

This experiment is designed to test whether PhaseWarp helps more in Earth
regions where O3-environment hysteresis is stronger. Outputs are always written
to a fresh timestamped directory, so existing MERRA-2 experiment records are not
overwritten.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


CHANNELS = ("O3", "U", "V", "S", "T")
REGIONS = {
    "global": ("Global", -60.0, 60.0),
    "equatorial": ("Equatorial", -20.0, 20.0),
    "nh_mid": ("NH mid-lat", 30.0, 60.0),
    "sh_mid": ("SH mid-lat", -60.0, -30.0),
}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_prepared = repo_root / "Dataset" / "MERRA2" / "processed" / "merra2_models_train_daily_8to2_train_full2020.npz"
    default_output = repo_root / "models" / "earth_merra2" / "regional_hysteresis"
    parser = argparse.ArgumentParser(description="Region-wise MERRA-2 Raw vs PhaseWarp experiment.")
    parser.add_argument("--prepared", default=str(default_prepared))
    parser.add_argument("--output-root", default=str(default_output))
    parser.add_argument(
        "--regions",
        default="global,equatorial,nh_mid,sh_mid",
        help=f"Comma-separated region keys. Available: {','.join(REGIONS)}",
    )
    parser.add_argument("--active-uvst", default="UVST")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--filter-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None, help="Optional suffix for the fresh output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Only validate regions and write metadata.")
    return parser.parse_args()


def load_module(module_path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_project_modules(repo_root: Path):
    model_dir = next((repo_root / "models").rglob("predrnnv2_merra2_phasewarp_train.py")).parent
    sys.path.insert(0, str(model_dir))
    merra = load_module(model_dir / "predrnnv2_merra2_phasewarp_train.py", "merra_train_regional")
    compare = load_module(model_dir / "predrnnv2_phasewarp_compare.py", "phase_compare_regional")
    frontend = load_module(model_dir / "phase_warp_frontend.py", "phase_frontend_regional")
    return merra, compare, frontend


def fresh_run_dir(output_root: Path, run_name: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{run_name}" if run_name else ""
    run_dir = output_root / f"regional_hysteresis_{stamp}{suffix}"
    counter = 1
    while run_dir.exists():
        run_dir = output_root / f"regional_hysteresis_{stamp}{suffix}_{counter:02d}"
        counter += 1
    run_dir.mkdir(parents=True)
    return run_dir


def subset_dataset_by_lat(dataset: dict, region_key: str) -> dict:
    if region_key not in REGIONS:
        raise ValueError(f"Unknown region key {region_key!r}. Available: {sorted(REGIONS)}")
    region_name, lat_min, lat_max = REGIONS[region_key]
    lat = np.asarray(dataset["lat"], dtype=np.float32)
    mask = (lat >= lat_min) & (lat <= lat_max)
    if not np.any(mask):
        raise ValueError(f"Region {region_key} has no latitude cells in prepared file.")

    feature_cubes = {key: np.asarray(value[:, mask, :], dtype=np.float32) for key, value in dataset["feature_cubes"].items()}
    metadata = dict(dataset.get("metadata", {}))
    metadata.update(
        {
            "regional_experiment": True,
            "region_key": region_key,
            "region_name": region_name,
            "region_lat_min": lat_min,
            "region_lat_max": lat_max,
        }
    )
    return {
        "feature_cubes": feature_cubes,
        "y_raw": feature_cubes["O3"],
        "phase": np.asarray(dataset["phase"], dtype=np.float32),
        "lat": lat[mask],
        "lon": np.asarray(dataset["lon"], dtype=np.float32),
        "time_iso": np.asarray(dataset["time_iso"]).astype(str),
        "metadata": metadata,
        "region": {
            "key": region_key,
            "name": region_name,
            "lat_min": lat_min,
            "lat_max": lat_max,
            "lat_count": int(np.count_nonzero(mask)),
        },
    }


def read_hysteresis_diagnostics(repo_root: Path) -> dict[tuple[str, str], dict[str, float]]:
    path = repo_root / "figures" / "phase_hysteresis" / "hysteresis_diagnostics.csv"
    output: dict[tuple[str, str], dict[str, float]] = {}
    if not path.exists():
        return output
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("planet") != "Earth":
                continue
            key = (row["region"], row["env"])
            output[key] = {
                "loop_area": float(row["loop_area"]) if row["loop_area"] and row["loop_area"].lower() != "nan" else float("nan"),
                "branch_gap": float(row["branch_gap"]) if row["branch_gap"] and row["branch_gap"].lower() != "nan" else float("nan"),
            }
    return output


def get_diag(diags: dict, region_name: str, env: str, field: str) -> float:
    return float(diags.get((region_name, env), {}).get(field, float("nan")))


def validate_counts(merra, dataset: dict, window: int, horizon: int) -> tuple[int, int]:
    return merra.validate_dataset(dataset, window, horizon)


def run_region(args, repo_root: Path, run_dir: Path, merra, compare, frontend, base_dataset: dict, region_key: str, diags: dict) -> dict:
    region_dataset = subset_dataset_by_lat(base_dataset, region_key)
    region_info = region_dataset["region"]
    region_name = region_info["name"]
    region_dir = run_dir / region_key
    logs_dir = region_dir / "logs"
    results_dir = region_dir / "results"
    logs_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    log_path = logs_dir / "train.log"

    active_uvst = frontend.normalize_active_uvst(args.active_uvst)
    train_count, test_count = validate_counts(merra, region_dataset, args.window, args.horizon)
    hidden_dims = [args.hidden_dim] * args.num_layers
    lat_size, lon_size = region_dataset["y_raw"].shape[1], region_dataset["y_raw"].shape[2]

    record = {
        "region_key": region_key,
        "region_name": region_name,
        "lat_min": region_info["lat_min"],
        "lat_max": region_info["lat_max"],
        "lat_count": region_info["lat_count"],
        "lon_count": int(lon_size),
        "time_start": str(region_dataset["time_iso"][0]),
        "time_end": str(region_dataset["time_iso"][-1]),
        "time_steps": int(region_dataset["y_raw"].shape[0]),
        "train_samples": int(train_count),
        "test_samples": int(test_count),
        "loop_area_S": get_diag(diags, region_name, "S", "loop_area"),
        "branch_gap_S": get_diag(diags, region_name, "S", "branch_gap"),
        "loop_area_T": get_diag(diags, region_name, "T", "loop_area"),
        "branch_gap_T": get_diag(diags, region_name, "T", "branch_gap"),
        "region_output_dir": str(region_dir),
    }

    if args.dry_run:
        return record

    with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(Tee(sys.stdout, log_file)):
        print(f"\n[Regional MERRA-2 Experiment] {region_name} ({region_key})")
        print(f"Output directory: {region_dir}")
        print(f"Lat range: {region_info['lat_min']} to {region_info['lat_max']} | grid={lat_size}x{lon_size}")
        print(f"Time range: {region_dataset['time_iso'][0]} -> {region_dataset['time_iso'][-1]}")
        print(f"Train samples: {train_count} | Test samples: {test_count}")
        print(
            f"Hysteresis diagnostics | O3-S area={record['loop_area_S']:.3f}, gap={record['branch_gap_S']:.3f}; "
            f"O3-T area={record['loop_area_T']:.3f}, gap={record['branch_gap_T']:.3f}"
        )

        compare.set_random_seed(args.seed)
        train_loader, test_loader, y_mean, y_std, input_keys = compare.build_grid_dataloaders(
            feature_cubes=region_dataset["feature_cubes"],
            y_raw=region_dataset["y_raw"],
            ls_raw=region_dataset["phase"],
            active_uvst=active_uvst,
            window=args.window,
            horizon=args.horizon,
            batch_size=args.batch_size,
        )
        print(f"Input channels: {input_keys}")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training device: {device}")

        subset_tag = f"merra2_{region_key}_{compare.build_subset_tag(active_uvst)}"
        raw_metrics = compare.train_and_evaluate(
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
            results_dir=str(results_dir),
        )
        phase_metrics = compare.train_and_evaluate(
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
            results_dir=str(results_dir),
        )

        print("\n[Regional Comparison Summary]")
        print(f"RMSE improvement: {raw_metrics['rmse'] - phase_metrics['rmse']:.6f}")
        print(f"MAE improvement : {raw_metrics['mae'] - phase_metrics['mae']:.6f}")
        print(f"R2 gain         : {phase_metrics['r2'] - raw_metrics['r2']:.6f}")

    for prefix, metrics in [("raw", raw_metrics), ("phase", phase_metrics)]:
        for key, value in metrics.items():
            record[f"{prefix}_{key}"] = value
    record["rmse_improve"] = record["raw_rmse"] - record["phase_rmse"]
    record["rmse_improve_pct"] = 100.0 * record["rmse_improve"] / record["raw_rmse"]
    record["mae_improve"] = record["raw_mae"] - record["phase_mae"]
    record["r2_gain"] = record["phase_r2"] - record["raw_r2"]
    record["smape_improve"] = record["raw_smape"] - record["phase_smape"]
    record["log_path"] = str(log_path)
    return record


def write_summary(run_dir: Path, records: list[dict], args: argparse.Namespace, prepared: Path) -> None:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prepared": str(prepared),
        "args": vars(args),
        "note": "Fresh timestamped directory; no previous experiment records overwritten.",
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "command.txt").write_text("python " + " ".join(sys.argv), encoding="utf-8")

    if not records:
        return
    summary_path = run_dir / "regional_phasewarp_summary.tsv"
    fieldnames = sorted({key for record in records for key in record})
    preferred = [
        "region_key",
        "region_name",
        "lat_min",
        "lat_max",
        "lat_count",
        "lon_count",
        "time_start",
        "time_end",
        "train_samples",
        "test_samples",
        "loop_area_S",
        "branch_gap_S",
        "loop_area_T",
        "branch_gap_T",
        "raw_rmse",
        "phase_rmse",
        "rmse_improve",
        "rmse_improve_pct",
        "raw_mae",
        "phase_mae",
        "mae_improve",
        "raw_r2",
        "phase_r2",
        "r2_gain",
        "raw_smape",
        "phase_smape",
        "smape_improve",
        "region_output_dir",
        "log_path",
    ]
    fieldnames = preferred + [name for name in fieldnames if name not in preferred]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved regional summary: {summary_path}")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    prepared = Path(args.prepared)
    if not prepared.exists():
        raise FileNotFoundError(f"Prepared file not found: {prepared}")

    merra, compare, frontend = load_project_modules(repo_root)
    base_dataset = merra.load_prepared_npz(str(prepared))
    run_dir = fresh_run_dir(Path(args.output_root), args.run_name)
    diags = read_hysteresis_diagnostics(repo_root)
    region_keys = [item.strip() for item in args.regions.split(",") if item.strip()]

    print(f"Fresh output directory: {run_dir}")
    print(f"Prepared input: {prepared}")
    print(f"Regions: {region_keys}")
    if args.dry_run:
        print("Dry-run mode: no training will be executed.")

    records = []
    for region_key in region_keys:
        records.append(run_region(args, repo_root, run_dir, merra, compare, frontend, base_dataset, region_key, diags))

    write_summary(run_dir, records, args, prepared)


if __name__ == "__main__":
    main()
