"""
Run a Raw vs PhaseWarp control experiment on prepared MERRA-2 Earth ozone data.

This script reuses the existing PredRNNv2 backbone and PhaseWarp front-end. The
only conceptual change is that Earth annual phase replaces Mars solar longitude
as the phase coordinate.
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch


CHANNEL_ORDER = ("O3", "U", "V", "S", "T")


def parse_args():
    parser = argparse.ArgumentParser(description="Run AAOzone PhaseWarp on prepared MERRA-2 Earth ozone data.")
    parser.add_argument("--input", default=os.path.join("Dataset", "MERRA2", "processed", "merra2_earth_ozone_uvst.npz"))
    parser.add_argument("--output-dir", default=os.path.join("models", "earth_merra2"))
    parser.add_argument("--active-uvst", default="UVST", help="Subset of UVST channels, e.g. UVST, ST, S, or empty string.")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--filter-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Only validate the prepared data file.")
    return parser.parse_args()


def add_model_dir_to_path():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(repo_root, "models", "训练模型")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    return repo_root, model_dir


def parse_active_uvst(text):
    requested = tuple(ch for ch in text.upper() if ch.strip())
    invalid = [ch for ch in requested if ch not in ("U", "V", "S", "T")]
    if invalid:
        raise ValueError(f"Unsupported UVST channel(s): {invalid}")
    return tuple(ch for ch in ("U", "V", "S", "T") if ch in requested)


def subset_tag(active_uvst):
    if not active_uvst:
        return "o3only"
    return "o3_" + "".join(ch.lower() for ch in active_uvst)


def load_prepared_npz(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prepared MERRA-2 file not found: {path}")
    data = np.load(path, allow_pickle=False)
    missing = [key for key in (*CHANNEL_ORDER, "season_phase", "lat", "lon", "time_iso") if key not in data]
    if missing:
        raise ValueError(f"Prepared file is missing keys: {missing}")

    feature_cubes = {key: np.asarray(data[key], dtype=np.float32) for key in CHANNEL_ORDER}
    shapes = {key: value.shape for key, value in feature_cubes.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"Channel shapes do not match: {shapes}")

    metadata = {}
    if "metadata" in data:
        metadata = json.loads(str(data["metadata"]))

    return {
        "feature_cubes": feature_cubes,
        "y_raw": feature_cubes["O3"],
        "phase": np.asarray(data["season_phase"], dtype=np.float32),
        "lat": np.asarray(data["lat"], dtype=np.float32),
        "lon": np.asarray(data["lon"], dtype=np.float32),
        "time_iso": np.asarray(data["time_iso"]).astype(str),
        "metadata": metadata,
    }


def validate_dataset(dataset, window, horizon):
    o3_shape = dataset["y_raw"].shape
    if len(o3_shape) != 3:
        raise ValueError(f"O3 must have shape [time, lat, lon], got {o3_shape}")
    if dataset["phase"].shape[0] != o3_shape[0]:
        raise ValueError("season_phase length does not match the O3 time dimension.")

    sample_count = o3_shape[0] - window - horizon + 1
    if sample_count < 4:
        raise ValueError(
            f"Not enough time steps for window={window}, horizon={horizon}. "
            f"Need at least {window + horizon + 3}, got {o3_shape[0]}."
        )

    split_time_idx = int(0.8 * o3_shape[0])
    train_count = max(0, min(split_time_idx - window - horizon + 1, sample_count))
    test_count = sample_count - train_count
    if train_count <= 0 or test_count <= 0:
        raise ValueError(f"Invalid train/test split: train={train_count}, test={test_count}")
    return train_count, test_count


def write_summary(summary_path, args, active_uvst, raw_metrics, phase_metrics, dataset):
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    exists = os.path.exists(summary_path)
    columns = (
        "run_time",
        "input",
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
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "run_time": datetime.now().isoformat(timespec="seconds"),
                "input": os.path.abspath(args.input),
                "subset": subset_tag(active_uvst),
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


def main():
    args = parse_args()
    repo_root, _ = add_model_dir_to_path()

    from predrnnv2_phasewarp_compare import (  # noqa: WPS433
        build_grid_dataloaders,
        set_random_seed,
        train_and_evaluate,
    )

    dataset = load_prepared_npz(args.input)
    active_uvst = parse_active_uvst(args.active_uvst)
    train_count, test_count = validate_dataset(dataset, args.window, args.horizon)

    print("Prepared MERRA-2 dataset")
    print(f"Input: {os.path.abspath(args.input)}")
    print(f"Time range: {dataset['time_iso'][0]} -> {dataset['time_iso'][-1]}")
    print(f"Shape: time={dataset['y_raw'].shape[0]}, lat={dataset['y_raw'].shape[1]}, lon={dataset['y_raw'].shape[2]}")
    print(f"Train samples: {train_count} | Test samples: {test_count}")
    print(f"Active UVST: {active_uvst or 'O3 only'}")
    print("Phase coordinate: Earth annual phase in degrees, passed through the existing Ls interface.")

    if args.dry_run:
        return

    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logs_dir = os.path.join(repo_root, args.output_dir, "logs")
    results_dir = os.path.join(repo_root, args.output_dir, "results")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    train_loader, test_loader, y_mean, y_std, input_keys = build_grid_dataloaders(
        feature_cubes=dataset["feature_cubes"],
        y_raw=dataset["y_raw"],
        ls_raw=dataset["phase"],
        active_uvst=active_uvst,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
    )
    print(f"Input channels: {input_keys}")
    print(f"Device: {device}")

    lat_size, lon_size = dataset["y_raw"].shape[1], dataset["y_raw"].shape[2]
    hidden_dims = [args.hidden_dim] * args.num_layers
    tag = "earth_merra2_" + subset_tag(active_uvst)

    raw_metrics = train_and_evaluate(
        branch_name="Raw",
        subset_tag=tag,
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

    phase_metrics = train_and_evaluate(
        branch_name="PhaseWarp",
        subset_tag=tag,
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

    summary_path = os.path.join(results_dir, "merra2_phasewarp_summary.tsv")
    write_summary(summary_path, args, active_uvst, raw_metrics, phase_metrics, dataset)
    print("\n[Earth MERRA-2 PhaseWarp Summary]")
    print(f"RMSE improvement: {raw_metrics['rmse'] - phase_metrics['rmse']:.6f}")
    print(f"MAE improvement : {raw_metrics['mae'] - phase_metrics['mae']:.6f}")
    print(f"R2 gain         : {phase_metrics['r2'] - raw_metrics['r2']:.6f}")
    print(f"Summary saved   : {summary_path}")


if __name__ == "__main__":
    main()
