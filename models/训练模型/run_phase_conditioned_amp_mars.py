"""Run a Mars O3+UVST pilot with phase-conditioned amplitude PhaseWarp.

This script reuses the original Mars PredRNNv2/PhaseWarp training utilities
and adds one extra branch:

    Raw -> original inputs
    PhaseWarp -> original static-amplitude PhaseWarp
    PhaseAmpWarp -> PhaseWarp with w(s, theta)

Outputs are written to a fresh experiment directory under experiments/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import predrnnv2_phasewarp_compare as mars
from phase_conditioned_amp_frontend import PhaseConditionedAmpFrontEnd
from phase_warp_frontend import PhaseWarpFrontEnd, UVST_TO_ATTR_SUFFIX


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


def parse_active_uvst(text):
    text = (text or "").strip().upper()
    return tuple(ch for ch in mars.UVST_ORDER if ch in text)


def fresh_output_dir(root, run_name):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{run_name}" if run_name else ""
    out_dir = root / f"phase_conditioned_amp_mars_{stamp}{suffix}"
    counter = 1
    while out_dir.exists():
        out_dir = root / f"phase_conditioned_amp_mars_{stamp}{suffix}_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


def metric_record(branch, metrics):
    return {
        "branch": branch,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "smape": metrics["smape"],
    }


def phaseamp_diagnostics(state_path, active_uvst, n_phase=72):
    state = torch.load(str(state_path), map_location="cpu")
    theta = torch.linspace(0.0, 2.0 * torch.pi, n_phase)
    env_dynamic_ranges = []
    env_dynamic_delta = []
    o3_dynamic_range = []
    o3_dynamic_abs = []

    def get(name):
        return state.get(f"phase_warp.{name}")

    def amp(prefix, init_value):
        base = get(prefix)
        if base is None:
            return None
        base = base.float()
        coeffs = []
        for suffix in ("amp_sin1", "amp_cos1", "amp_sin2", "amp_cos2"):
            value = get(f"{prefix}_{suffix}")
            if value is None:
                return None
            coeffs.append(value.float())
        views = [1] * base.dim()
        series = []
        for t in theta:
            value = (
                base
                + coeffs[0] * torch.sin(t)
                + coeffs[1] * torch.cos(t)
                + coeffs[2] * torch.sin(2.0 * t)
                + coeffs[3] * torch.cos(2.0 * t)
            )
            series.append(value)
        stacked = torch.stack(series, dim=0)
        return stacked, init_value

    o3 = amp("w1_o3", 0.0)
    if o3 is not None:
        series, init = o3
        o3_dynamic_range.append((series.max(dim=0).values - series.min(dim=0).values).mean().item())
        o3_dynamic_abs.append((series - init).abs().mean().item())

    for uvst_name in active_uvst:
        suffix = UVST_TO_ATTR_SUFFIX[uvst_name]
        for prefix in (f"w1_{suffix}", f"w2_{suffix}"):
            item = amp(prefix, 1.0)
            if item is None:
                continue
            series, init = item
            env_dynamic_ranges.append((series.max(dim=0).values - series.min(dim=0).values).mean().item())
            env_dynamic_delta.append((series - init).abs().mean().item())

    def mean_or_nan(values):
        return float(np.mean(values)) if values else float("nan")

    return {
        "env_amp_mean_abs_delta_from_init": mean_or_nan(env_dynamic_delta),
        "env_amp_mean_phase_range": mean_or_nan(env_dynamic_ranges),
        "o3_amp_mean_abs_delta_from_init": mean_or_nan(o3_dynamic_abs),
        "o3_amp_mean_phase_range": mean_or_nan(o3_dynamic_range),
    }


def static_phasewarp_diagnostics(state_path, active_uvst):
    state = torch.load(str(state_path), map_location="cpu")
    env_delta = []
    o3_abs = []
    for uvst_name in active_uvst:
        suffix = UVST_TO_ATTR_SUFFIX[uvst_name]
        for prefix in (f"w1_{suffix}", f"w2_{suffix}"):
            value = state.get(f"phase_warp.{prefix}")
            if value is not None:
                env_delta.append((value.float() - 1.0).abs().mean().item())
    value = state.get("phase_warp.w1_o3")
    if value is not None:
        o3_abs.append(value.float().abs().mean().item())
    return {
        "env_static_w_mean_abs_delta_from_init": float(np.mean(env_delta)) if env_delta else float("nan"),
        "o3_static_w_mean_abs_delta_from_init": float(np.mean(o3_abs)) if o3_abs else float("nan"),
    }


def saved_model_path(results_dir, branch, subset_tag):
    display_name = f"PredRNNv2_{branch}_{subset_tag}"
    return results_dir / f"{display_name.lower()}.pth"


def apply_pilot_subset(feature_cubes, y_raw, ls_raw, max_steps=None, lat_stride=1, lon_stride=1):
    lat_stride = max(1, int(lat_stride))
    lon_stride = max(1, int(lon_stride))

    if max_steps is not None and max_steps > 0:
        time_slice = slice(0, int(max_steps))
    else:
        time_slice = slice(None)

    trimmed_features = {
        key: value[time_slice, ::lat_stride, ::lon_stride]
        for key, value in feature_cubes.items()
    }
    trimmed_y = y_raw[time_slice, ::lat_stride, ::lon_stride]
    trimmed_ls = ls_raw[time_slice]
    return trimmed_features, trimmed_y, trimmed_ls


def main():
    parser = argparse.ArgumentParser(description="Mars phase-conditioned amplitude PhaseWarp pilot.")
    parser.add_argument("--active-uvst", default="UVST")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--filter-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branches", default="raw,phasewarp,phaseamp")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Use only the first N time steps for a quick pilot.")
    parser.add_argument("--lat-stride", type=int, default=1, help="Spatial stride along latitude for a quick pilot.")
    parser.add_argument("--lon-stride", type=int, default=1, help="Spatial stride along longitude for a quick pilot.")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parents[1]
    output_root = base_dir / "experiments"
    out_dir = fresh_output_dir(output_root, args.run_name)
    logs_dir = out_dir / "logs"
    results_dir = out_dir / "results"
    logs_dir.mkdir()
    results_dir.mkdir()
    log_path = logs_dir / "train.log"
    summary_path = out_dir / "summary.tsv"
    diagnostics_path = out_dir / "parameter_diagnostics.json"

    active_uvst = mars.normalize_active_uvst(parse_active_uvst(args.active_uvst))
    subset_tag = mars.build_subset_tag(active_uvst)
    hidden_dims = [args.hidden_dim] * args.num_layers
    branch_list = tuple(name.strip().lower() for name in args.branches.split(",") if name.strip())

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "base_dir": str(base_dir),
        "args": vars(args),
        "active_uvst": active_uvst,
        "subset_tag": subset_tag,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    original_frontend = mars.PhaseWarpFrontEnd
    records = []
    diagnostics = {}

    with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(Tee(sys.stdout, log_file)):
        print(f"Output directory: {out_dir}")
        print(f"Active UVST: {active_uvst}")
        print(f"Branches: {branch_list}")
        print(f"Epochs: {args.epochs}, hidden_dim: {args.hidden_dim}, seed: {args.seed}")
        mars.set_random_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training device: {device}")

        feature_cubes, y_raw, ls_raw = mars.load_aligned_cube(str(base_dir))
        feature_cubes, y_raw, ls_raw = apply_pilot_subset(
            feature_cubes=feature_cubes,
            y_raw=y_raw,
            ls_raw=ls_raw,
            max_steps=args.max_steps,
            lat_stride=args.lat_stride,
            lon_stride=args.lon_stride,
        )
        lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]
        min_steps = args.window + args.horizon + 2
        if y_raw.shape[0] < min_steps:
            raise ValueError(
                f"Need at least {min_steps} time steps for window={args.window} and horizon={args.horizon}; "
                f"got {y_raw.shape[0]} after pilot subset."
            )
        print(f"Working cube after pilot subset: {y_raw.shape}")
        train_loader, test_loader, y_mean, y_std, input_keys = mars.build_grid_dataloaders(
            feature_cubes=feature_cubes,
            y_raw=y_raw,
            ls_raw=ls_raw,
            active_uvst=active_uvst,
            window=args.window,
            horizon=args.horizon,
            batch_size=args.batch_size,
        )
        print(f"Input channels: {input_keys}")
        print(f"Grid: {lat_size}x{lon_size}")

        if "raw" in branch_list:
            mars.set_random_seed(args.seed)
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
                results_dir=str(results_dir),
            )
            records.append(metric_record("Raw", raw_metrics))

        if "phasewarp" in branch_list:
            mars.PhaseWarpFrontEnd = PhaseWarpFrontEnd
            mars.set_random_seed(args.seed)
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
                results_dir=str(results_dir),
            )
            records.append(metric_record("PhaseWarp", phase_metrics))
            diagnostics["PhaseWarp"] = static_phasewarp_diagnostics(
                saved_model_path(results_dir, "PhaseWarp", subset_tag),
                active_uvst,
            )

        if "phaseamp" in branch_list or "phaseampwarp" in branch_list:
            mars.PhaseWarpFrontEnd = PhaseConditionedAmpFrontEnd
            mars.set_random_seed(args.seed)
            phaseamp_metrics = mars.train_and_evaluate(
                branch_name="PhaseAmpWarp",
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
            records.append(metric_record("PhaseAmpWarp", phaseamp_metrics))
            diagnostics["PhaseAmpWarp"] = phaseamp_diagnostics(
                saved_model_path(results_dir, "PhaseAmpWarp", subset_tag),
                active_uvst,
            )

        mars.PhaseWarpFrontEnd = original_frontend

        raw = next((r for r in records if r["branch"] == "Raw"), None)
        print("\n[Summary]")
        for record in records:
            if raw is not None and record["branch"] != "Raw":
                record["rmse_improve_vs_raw"] = raw["rmse"] - record["rmse"]
                record["rmse_improve_pct_vs_raw"] = 100.0 * record["rmse_improve_vs_raw"] / raw["rmse"]
            else:
                record["rmse_improve_vs_raw"] = float("nan")
                record["rmse_improve_pct_vs_raw"] = float("nan")
            print(
                f"{record['branch']}: RMSE={record['rmse']:.4f}, MAE={record['mae']:.4f}, "
                f"R2={record['r2']:.4f}, sMAPE={record['smape']:.2%}, "
                f"RMSE improve vs Raw={record['rmse_improve_pct_vs_raw']:.2f}%"
            )

    fieldnames = [
        "branch",
        "rmse",
        "mae",
        "r2",
        "smape",
        "rmse_improve_vs_raw",
        "rmse_improve_pct_vs_raw",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    diagnostics_path.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved diagnostics: {diagnostics_path}")


if __name__ == "__main__":
    main()
