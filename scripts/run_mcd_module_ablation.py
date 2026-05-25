#!/usr/bin/env python3
"""Run PhaseWarp module ablations on five-year MCD ozone data.

This runner reuses the existing module-ablation model code but swaps the
dataset loader to pure MCD monthly files for MY27-MY31.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import OrderedDict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MCD_RUNNER_PATH = REPO_ROOT / "scripts" / "run_mcd_o3_phasewarp_compare.py"
MODULE_ABLATION_PATH = REPO_ROOT / "模块消融实验" / "训练模型" / "phasewarp_module_ablation.py"
MODULE_ABLATION_DIR = MODULE_ABLATION_PATH.parent


def load_module(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def fresh_output_dir(root: Path, run_name: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{run_name}" if run_name else ""
    out_dir = root / f"mcd_module_ablation_{stamp}{suffix}"
    counter = 1
    while out_dir.exists():
        out_dir = root / f"mcd_module_ablation_{stamp}{suffix}_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


def build_subset_tag(active_uvst):
    active_uvst = tuple(active_uvst or ())
    if not active_uvst:
        return "o3only"
    return "o3_" + "".join(ch.lower() for ch in active_uvst)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PhaseWarp module ablations on five-year MCD data.")
    parser.add_argument("--input-root", default=os.path.join("Dataset", "MCD_O3"))
    parser.add_argument("--output-dir", default=os.path.join("experiments"))
    parser.add_argument("--active-uvst", default="UVST", help="Subset of UVST channels, e.g. UVST, UVT, UV, or empty string.")
    parser.add_argument("--years", nargs="+", type=int, default=[27, 28, 29, 30, 31])
    parser.add_argument("--variants", nargs="+", default=None, help="Variant names to run. Defaults to all module ablations.")
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--filter-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="mcd_uvst_5y")
    parser.add_argument("--no-save", action="store_true", help="Evaluate metrics without writing model weights.")
    args = parser.parse_args()

    if str(MODULE_ABLATION_DIR) not in sys.path:
        sys.path.insert(0, str(MODULE_ABLATION_DIR))

    import torch

    base_runner = load_module("mcd_o3_runner_lib", MCD_RUNNER_PATH)
    module_ablation = load_module("mcd_module_ablation_lib", MODULE_ABLATION_PATH)

    active_uvst = base_runner.parse_active_uvst(args.active_uvst)
    years = tuple(args.years)
    input_root = Path(args.input_root)
    if not input_root.is_absolute():
        input_root = (REPO_ROOT / input_root).resolve()

    dataset = base_runner.load_mcd_o3_monthly_cube(input_root, years)

    out_root = REPO_ROOT / args.output_dir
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
        "variants": module_ablation.resolve_variant_names(args.variants),
        "window": args.window,
        "horizon": args.horizon,
        "batch_size": args.batch_size,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "filter_size": args.filter_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "seed": args.seed,
        "subset_tag": build_subset_tag(active_uvst),
        "phase_definition": "month-bin midpoint; +360 deg per Martian year",
        "time_steps": int(dataset["y_raw"].shape[0]),
        "lat_size": int(dataset["y_raw"].shape[1]),
        "lon_size": int(dataset["y_raw"].shape[2]),
        "sample_labels": dataset["sample_labels"],
        "source_files": dataset["source_files"],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(base_runner.Tee(sys.stdout, log_file)):
        print(f"Output directory: {out_dir}")
        print(f"Input root: {input_root}")
        print(f"Years: {years}")
        print(f"Active UVST: {active_uvst or 'O3 only'}")
        print(f"Variants: {metadata['variants']}")
        print(f"Dataset shape: time={dataset['y_raw'].shape[0]}, lat={dataset['y_raw'].shape[1]}, lon={dataset['y_raw'].shape[2]}")
        print(f"Phase definition: month-bin midpoint + 360 deg/year")
        print(f"Time labels: {dataset['sample_labels'][0]} -> {dataset['sample_labels'][-1]}")

        min_steps = args.window + args.horizon + 2
        if dataset["y_raw"].shape[0] < min_steps:
            raise ValueError(
                f"Need at least {min_steps} time steps for window={args.window} and horizon={args.horizon}; "
                f"got {dataset['y_raw'].shape[0]}"
            )

        module_ablation.set_random_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training device: {device}")

        train_loader, test_loader, y_mean, y_std, input_keys = module_ablation.build_grid_dataloaders(
            feature_cubes=dataset["feature_cubes"],
            y_raw=dataset["y_raw"],
            ls_raw=dataset["ls_raw"],
            active_uvst=active_uvst,
            window=args.window,
            horizon=args.horizon,
            batch_size=args.batch_size,
        )
        print(f"Input channels before front-end: {input_keys}")
        print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

        lat_size, lon_size = dataset["y_raw"].shape[1], dataset["y_raw"].shape[2]
        hidden_dims = [args.hidden_dim] * args.num_layers
        subset_tag = build_subset_tag(active_uvst)
        variant_names = module_ablation.resolve_variant_names(args.variants)

        raw_metrics = None
        run_metrics = OrderedDict()
        for variant_index, variant_name in enumerate(variant_names, start=1):
            module_ablation.set_random_seed(args.seed)
            variant_spec = module_ablation.VARIANT_SPECS[variant_name]
            print(f"\n[Batch] Starting variant {variant_index}/{len(variant_names)}: {variant_name}")
            metrics, output_channels, trainable_params = module_ablation.train_and_evaluate_variant(
                variant_name=variant_name,
                variant_spec=variant_spec,
                active_uvst=active_uvst,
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
                early_stopping_patience=args.patience,
                results_dir=str(results_dir),
                output_tag=args.run_name,
                save_model=not args.no_save,
            )

            if variant_name == "raw":
                raw_metrics = metrics
            run_metrics[variant_name] = metrics

            record = module_ablation.build_summary_record(
                variant_name=variant_name,
                variant_spec=variant_spec,
                active_uvst=active_uvst,
                metrics=metrics,
                output_channels=output_channels,
                trainable_params=trainable_params,
                raw_metrics=raw_metrics,
            )
            module_ablation.update_summary_file(str(summary_path), record)
            print(f"Summary updated: {summary_path}")

        if len(run_metrics) > 1:
            baseline_name = next(iter(run_metrics))
            baseline_metrics = run_metrics[baseline_name]
            print(f"\nPairwise comparison against {baseline_name}:")
            for variant_name, metrics in list(run_metrics.items())[1:]:
                print(
                    f"{variant_name}: "
                    f"RMSE delta={baseline_metrics['rmse'] - metrics['rmse']:.6f}, "
                    f"MAE delta={baseline_metrics['mae'] - metrics['mae']:.6f}, "
                    f"R2 delta={metrics['r2'] - baseline_metrics['r2']:.6f}, "
                    f"SMAPE delta={baseline_metrics['smape'] - metrics['smape']:.6f}"
                )

        print("\nAll PhaseWarp module ablation runs completed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
