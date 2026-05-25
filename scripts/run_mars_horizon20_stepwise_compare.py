from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "训练模型"

WINDOW = 3
HORIZON = 20
BATCH_SIZE = 4
HIDDEN_DIM = 32
NUM_LAYERS = 2
FILTER_SIZE = 3
EPOCHS = 15
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 5
SEED = 42
ACTIVE_UVST = ("U", "V", "S", "T")


def load_module():
    if str(MODEL_DIR) not in sys.path:
        sys.path.insert(0, str(MODEL_DIR))
    spec = importlib.util.spec_from_file_location(
        "mars_predrnnv2_phasewarp_compare",
        MODEL_DIR / "predrnnv2_phasewarp_compare.py",
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import PredRNNv2 comparison module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def init_step_stats(horizon: int) -> dict[str, np.ndarray]:
    zeros_f64 = np.zeros(horizon, dtype=np.float64)
    zeros_i64 = np.zeros(horizon, dtype=np.int64)
    return {
        "n": zeros_i64.copy(),
        "ss_res": zeros_f64.copy(),
        "sum_abs_err": zeros_f64.copy(),
        "sum_true": zeros_f64.copy(),
        "sum_true_sq": zeros_f64.copy(),
        "sum_smape": zeros_f64.copy(),
    }


def update_step_stats(stats: dict[str, np.ndarray], pred: np.ndarray, true: np.ndarray) -> None:
    # pred/true: [batch, horizon, lat, lon]
    err = pred - true
    abs_err = np.abs(err)
    abs_true = np.abs(true)
    abs_pred = np.abs(pred)
    elems = pred.shape[0] * pred.shape[2] * pred.shape[3]

    for step_idx in range(pred.shape[1]):
        step_err = err[:, step_idx]
        step_true = true[:, step_idx]
        step_pred = pred[:, step_idx]
        stats["n"][step_idx] += elems
        stats["ss_res"][step_idx] += float(np.sum(step_err * step_err))
        stats["sum_abs_err"][step_idx] += float(np.sum(abs_err[:, step_idx]))
        stats["sum_true"][step_idx] += float(np.sum(step_true))
        stats["sum_true_sq"][step_idx] += float(np.sum(step_true * step_true))
        stats["sum_smape"][step_idx] += float(
            np.sum(2.0 * abs_err[:, step_idx] / (abs_true[:, step_idx] + abs_pred[:, step_idx] + 1e-6))
        )


def finalize_step_metrics(stats: dict[str, np.ndarray]) -> tuple[list[dict[str, float]], dict[str, float]]:
    rows: list[dict[str, float]] = []
    total_n = int(np.sum(stats["n"]))
    total_ss_res = float(np.sum(stats["ss_res"]))
    total_sum_abs_err = float(np.sum(stats["sum_abs_err"]))
    total_sum_true = float(np.sum(stats["sum_true"]))
    total_sum_true_sq = float(np.sum(stats["sum_true_sq"]))
    total_sum_smape = float(np.sum(stats["sum_smape"]))
    total_ss_tot = total_sum_true_sq - (total_sum_true * total_sum_true) / max(total_n, 1)

    for step_idx in range(len(stats["n"])):
        n = int(stats["n"][step_idx])
        ss_res = float(stats["ss_res"][step_idx])
        sum_abs_err = float(stats["sum_abs_err"][step_idx])
        sum_true = float(stats["sum_true"][step_idx])
        sum_true_sq = float(stats["sum_true_sq"][step_idx])
        sum_smape = float(stats["sum_smape"][step_idx])
        ss_tot = sum_true_sq - (sum_true * sum_true) / max(n, 1)
        rows.append(
            {
                "lead_step": float(step_idx + 1),
                "rmse": float(math.sqrt(ss_res / max(n, 1))),
                "mae": float(sum_abs_err / max(n, 1)),
                "r2": float(1.0 - ss_res / (ss_tot + 1e-12)),
                "smape": float(sum_smape / max(n, 1)),
            }
        )

    overall = {
        "rmse": float(math.sqrt(total_ss_res / max(total_n, 1))),
        "mae": float(total_sum_abs_err / max(total_n, 1)),
        "r2": float(1.0 - total_ss_res / (total_ss_tot + 1e-12)),
        "smape": float(total_sum_smape / max(total_n, 1)),
    }
    return rows, overall


def stepwise_pair_metrics(
    raw_model,
    phase_model,
    loader,
    device,
    y_mean: float,
    y_std: float,
    horizon: int,
):
    raw_stats = init_step_stats(horizon)
    phase_stats = init_step_stats(horizon)
    scale = y_std + 1e-6

    raw_model.eval()
    phase_model.eval()
    with torch.no_grad():
        for xb, lsb, yb in loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            true = (yb.numpy() * scale + y_mean).astype(np.float32)
            raw_pred = (raw_model(xb, lsb).detach().cpu().numpy() * scale + y_mean).astype(np.float32)
            phase_pred = (phase_model(xb, lsb).detach().cpu().numpy() * scale + y_mean).astype(np.float32)
            update_step_stats(raw_stats, raw_pred, true)
            update_step_stats(phase_stats, phase_pred, true)

    raw_rows, raw_overall = finalize_step_metrics(raw_stats)
    phase_rows, phase_overall = finalize_step_metrics(phase_stats)
    rows = []
    for raw_row, phase_row in zip(raw_rows, phase_rows):
        rows.append(
            {
                "lead_step": int(raw_row["lead_step"]),
                "lead_label": f"t+{int(raw_row['lead_step'])}",
                "raw_rmse": raw_row["rmse"],
                "phase_rmse": phase_row["rmse"],
                "rmse_improve": raw_row["rmse"] - phase_row["rmse"],
                "raw_mae": raw_row["mae"],
                "phase_mae": phase_row["mae"],
                "mae_improve": raw_row["mae"] - phase_row["mae"],
                "raw_r2": raw_row["r2"],
                "phase_r2": phase_row["r2"],
                "r2_gain": phase_row["r2"] - raw_row["r2"],
                "raw_smape": raw_row["smape"],
                "phase_smape": phase_row["smape"],
                "smape_improve": raw_row["smape"] - phase_row["smape"],
            }
        )
    return rows, raw_overall, phase_overall


def write_stepwise_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_summary_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_summary_md(path: Path, payload: dict[str, object], rows: list[dict[str, float]]) -> None:
    best_rmse = max(rows, key=lambda row: row["rmse_improve"])
    best_mae = max(rows, key=lambda row: row["mae_improve"])
    best_smape = max(rows, key=lambda row: row["smape_improve"])
    lines = [
        "# Mars horizon-20 stepwise comparison",
        "",
        f"- Created at: {payload['created_at']}",
        f"- Window/Horizon: {payload['window']}/{payload['horizon']}",
        f"- Channels: O3 + {payload['active_uvst']}",
        f"- Device: {payload['device']}",
        "",
        "## Overall",
        f"- Raw  RMSE: {payload['raw_overall']['rmse']:.6f}",
        f"- Phase RMSE: {payload['phase_overall']['rmse']:.6f}",
        f"- Raw  MAE : {payload['raw_overall']['mae']:.6f}",
        f"- Phase MAE : {payload['phase_overall']['mae']:.6f}",
        f"- Raw  R2   : {payload['raw_overall']['r2']:.6f}",
        f"- Phase R2  : {payload['phase_overall']['r2']:.6f}",
        f"- Raw  sMAPE: {payload['raw_overall']['smape']:.6f}",
        f"- Phase sMAPE: {payload['phase_overall']['smape']:.6f}",
        "",
        "## Best lead-time gains",
        f"- RMSE gain: {best_rmse['lead_label']} ({best_rmse['rmse_improve']:.6f})",
        f"- MAE gain : {best_mae['lead_label']} ({best_mae['mae_improve']:.6f})",
        f"- sMAPE gain: {best_smape['lead_label']} ({best_smape['smape_improve']:.6f})",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_stepwise(path: Path, rows: list[dict[str, float]]) -> None:
    steps = [row["lead_step"] for row in rows]
    raw_rmse = [row["raw_rmse"] for row in rows]
    phase_rmse = [row["phase_rmse"] for row in rows]
    raw_mae = [row["raw_mae"] for row in rows]
    phase_mae = [row["phase_mae"] for row in rows]
    rmse_gain = [row["rmse_improve"] for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)

    axes[0].plot(steps, raw_rmse, marker="o", linewidth=1.8, label="Raw")
    axes[0].plot(steps, phase_rmse, marker="o", linewidth=1.8, label="SPHERE")
    axes[0].set_xlabel("Lead step")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("Stepwise RMSE")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(frameon=False)

    axes[1].plot(steps, raw_mae, marker="o", linewidth=1.8, label="Raw")
    axes[1].plot(steps, phase_mae, marker="o", linewidth=1.8, label="SPHERE")
    axes[1].bar(steps, rmse_gain, alpha=0.18, color="tab:green", label="RMSE gain")
    axes[1].axhline(0.0, color="#444444", linewidth=0.9)
    axes[1].set_xlabel("Lead step")
    axes[1].set_ylabel("MAE / RMSE gain")
    axes[1].set_title("Stepwise MAE and RMSE gain")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    module = load_module()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = ROOT / "experiments" / f"mars_horizon20_stepwise_{timestamp}"
    results_dir = out_root / "weights"
    out_root.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    module.set_random_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Output root: {out_root}")

    feature_cubes, y_raw, ls_raw = module.load_aligned_cube(str(ROOT))
    lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]
    train_loader, test_loader, y_mean, y_std, input_keys = module.build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=ACTIVE_UVST,
        window=WINDOW,
        horizon=HORIZON,
        batch_size=BATCH_SIZE,
    )
    print(f"Input keys: {input_keys}")

    subset_tag = f"{module.build_subset_tag(ACTIVE_UVST)}_h{HORIZON}"
    hidden_dims = [HIDDEN_DIM] * NUM_LAYERS

    raw_metrics = module.train_and_evaluate(
        branch_name="Raw",
        subset_tag=subset_tag,
        active_uvst=ACTIVE_UVST,
        use_phase_warp=False,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        y_std=y_std,
        y_mean=y_mean,
        lat_size=lat_size,
        lon_size=lon_size,
        horizon=HORIZON,
        hidden_dims=hidden_dims,
        filter_size=FILTER_SIZE,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        results_dir=str(results_dir),
    )

    phase_metrics = module.train_and_evaluate(
        branch_name="PhaseWarp",
        subset_tag=subset_tag,
        active_uvst=ACTIVE_UVST,
        use_phase_warp=True,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        y_std=y_std,
        y_mean=y_mean,
        lat_size=lat_size,
        lon_size=lon_size,
        horizon=HORIZON,
        hidden_dims=hidden_dims,
        filter_size=FILTER_SIZE,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        results_dir=str(results_dir),
    )

    raw_model = module.PredRNNv2Forecaster(
        pred_len=HORIZON,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=ACTIVE_UVST,
        use_phase_warp=False,
        hidden_dims=hidden_dims,
        filter_size=FILTER_SIZE,
    ).to(device)
    phase_model = module.PredRNNv2Forecaster(
        pred_len=HORIZON,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=ACTIVE_UVST,
        use_phase_warp=True,
        hidden_dims=hidden_dims,
        filter_size=FILTER_SIZE,
    ).to(device)

    raw_weight = results_dir / f"predrnnv2_raw_{subset_tag}.pth"
    phase_weight = results_dir / f"predrnnv2_phasewarp_{subset_tag}.pth"
    raw_model.load_state_dict(torch.load(raw_weight, map_location=device))
    phase_model.load_state_dict(torch.load(phase_weight, map_location=device))

    step_rows, raw_overall, phase_overall = stepwise_pair_metrics(
        raw_model=raw_model,
        phase_model=phase_model,
        loader=test_loader,
        device=device,
        y_mean=y_mean,
        y_std=y_std,
        horizon=HORIZON,
    )

    csv_path = out_root / "tplus1_to_tplus20_stepwise_metrics.csv"
    json_path = out_root / "tplus1_to_tplus20_summary.json"
    md_path = out_root / "tplus1_to_tplus20_summary.md"
    fig_path = out_root / "tplus1_to_tplus20_stepwise_curve.png"

    write_stepwise_csv(csv_path, step_rows)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "window": WINDOW,
        "horizon": HORIZON,
        "active_uvst": ",".join(ACTIVE_UVST),
        "device": str(device),
        "results_dir": str(results_dir),
        "raw_overall": raw_overall,
        "phase_overall": phase_overall,
        "raw_metrics": raw_metrics,
        "phase_metrics": phase_metrics,
        "raw_weight": str(raw_weight),
        "phase_weight": str(phase_weight),
    }
    write_summary_json(json_path, payload)
    write_summary_md(md_path, payload, step_rows)
    plot_stepwise(fig_path, step_rows)

    print("\n[Overall]")
    print(
        f"Raw      | RMSE {raw_overall['rmse']:.4f} | MAE {raw_overall['mae']:.4f} | "
        f"R2 {raw_overall['r2']:.4f} | sMAPE {raw_overall['smape']:.2%}"
    )
    print(
        f"SPHERE   | RMSE {phase_overall['rmse']:.4f} | MAE {phase_overall['mae']:.4f} | "
        f"R2 {phase_overall['r2']:.4f} | sMAPE {phase_overall['smape']:.2%}"
    )
    print(f"CSV saved: {csv_path}")
    print(f"Figure saved: {fig_path}")
    print(f"Summary saved: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
