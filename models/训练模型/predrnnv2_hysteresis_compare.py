"""
PredRNNv2 controlled comparison for hysteresis-linear feature engineering.

The runner keeps the same data split, normalization, recurrent backbone,
optimizer, loss, and metrics while swapping only the input front-end:
1. raw                : direct O3+UVST channels
2. hysteresis_linear  : fixed state/difference/lag/light interaction channels
3. phasewarp          : the existing learnable PhaseWarp front-end
"""

import argparse
import csv
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

from hysteresis_linear_frontend import HysteresisLinearFrontEnd
from phase_warp_frontend import PhaseWarpFrontEnd, normalize_active_uvst
from predrnnv2_phasewarp_compare import (
    EarlyStopping,
    SpatioTemporalLSTMCellV2,
    build_grid_dataloaders,
    load_aligned_cube,
    set_random_seed,
)


FRONTEND_NAMES = ("raw", "hysteresis_linear", "phasewarp")


def parse_active_uvst(text):
    requested = tuple(ch for ch in text.upper() if ch.strip())
    invalid = [ch for ch in requested if ch not in ("U", "V", "S", "T")]
    if invalid:
        raise ValueError(f"Unsupported UVST channel(s): {invalid}")
    return tuple(ch for ch in ("U", "V", "S", "T") if ch in requested)


def parse_frontends(text):
    selected = []
    for raw_name in text.split(","):
        name = raw_name.strip().lower()
        if not name:
            continue
        if name == "all":
            selected.extend(FRONTEND_NAMES)
        else:
            selected.append(name)

    unknown = [name for name in selected if name not in FRONTEND_NAMES]
    if unknown:
        raise ValueError(f"Unknown front-end(s): {unknown}. Expected one of {FRONTEND_NAMES}.")

    unique = []
    for name in selected:
        if name not in unique:
            unique.append(name)
    return unique


def subset_tag(active_uvst):
    active_uvst = normalize_active_uvst(active_uvst)
    if not active_uvst:
        return "o3only"
    return "o3_" + "".join(ch.lower() for ch in active_uvst)


def count_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


class IdentityFrontEnd(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.output_channels = input_channels

    def forward(self, x, ls=None):
        return x


def build_frontend(name, input_channels, lat_size, lon_size, active_uvst, trend_eps=0.0, light_threshold=0.0):
    active_uvst = normalize_active_uvst(active_uvst)
    if name == "raw":
        return IdentityFrontEnd(input_channels)
    if name == "hysteresis_linear":
        return HysteresisLinearFrontEnd(
            input_channels=input_channels,
            active_uvst=active_uvst,
            trend_eps=trend_eps,
            light_threshold=light_threshold,
        )
    if name == "phasewarp":
        frontend = PhaseWarpFrontEnd(
            spatial_shape=(lat_size, lon_size),
            active_uvst=active_uvst,
        )
        frontend.output_channels = 1 + 2 * len(active_uvst)
        return frontend
    raise ValueError(f"Unknown front-end: {name}")


class FrontEndPredRNNv2Forecaster(nn.Module):
    def __init__(
        self,
        pred_len,
        lat_size,
        lon_size,
        active_uvst,
        frontend_name,
        hidden_dims,
        filter_size=3,
        trend_eps=0.0,
        light_threshold=0.0,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.lat_size = lat_size
        self.lon_size = lon_size
        self.active_uvst = normalize_active_uvst(active_uvst)
        self.frontend_name = frontend_name
        self.hidden_dims = list(hidden_dims)
        self.raw_input_dim = 1 + len(self.active_uvst)

        self.frontend = build_frontend(
            name=frontend_name,
            input_channels=self.raw_input_dim,
            lat_size=lat_size,
            lon_size=lon_size,
            active_uvst=self.active_uvst,
            trend_eps=trend_eps,
            light_threshold=light_threshold,
        )
        self.model_input_dim = self.frontend.output_channels

        self.cells = nn.ModuleList()
        for layer_idx, hidden_dim in enumerate(self.hidden_dims):
            cur_input_dim = self.model_input_dim if layer_idx == 0 else self.hidden_dims[layer_idx - 1]
            self.cells.append(SpatioTemporalLSTMCellV2(cur_input_dim, hidden_dim, filter_size=filter_size))

        self.forecast_head = nn.Conv2d(self.hidden_dims[-1], pred_len, kernel_size=1)

    def _init_states(self, batch_size, device):
        h_states = []
        c_states = []
        for hidden_dim in self.hidden_dims:
            h_state = torch.zeros(batch_size, hidden_dim, self.lat_size, self.lon_size, device=device)
            c_state = torch.zeros_like(h_state)
            h_states.append(h_state)
            c_states.append(c_state)

        memory = torch.zeros(batch_size, self.hidden_dims[0], self.lat_size, self.lon_size, device=device)
        return h_states, c_states, memory

    def forward(self, x, ls):
        if x.size(2) != self.raw_input_dim:
            raise ValueError(f"Expected {self.raw_input_dim} raw channels, got {x.size(2)}")

        features = self.frontend(x, ls)
        if features.size(2) != self.model_input_dim:
            raise ValueError(f"Expected {self.model_input_dim} model channels, got {features.size(2)}")

        batch_size, seq_len, _, _, _ = features.shape
        h_states, c_states, memory = self._init_states(batch_size, features.device)

        for time_idx in range(seq_len):
            current = features[:, time_idx]
            for layer_idx, cell in enumerate(self.cells):
                h_next, c_next, memory = cell(current, h_states[layer_idx], c_states[layer_idx], memory)
                h_states[layer_idx] = h_next
                c_states[layer_idx] = c_next
                current = h_next

        return self.forecast_head(h_states[-1])


def evaluate_metrics(model, loader, device, y_std, y_mean):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, lsb, yb in loader:
            pred = model(xb.to(device), lsb.to(device)).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    y_pred_phys = preds * (y_std + 1e-6) + y_mean
    y_true_phys = trues * (y_std + 1e-6) + y_mean

    pred_flat = y_pred_phys.reshape(-1)
    true_flat = y_true_phys.reshape(-1)
    mse = np.mean((pred_flat - true_flat) ** 2)
    ss_res = np.sum((true_flat - pred_flat) ** 2)
    ss_tot = np.sum((true_flat - np.mean(true_flat)) ** 2)
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(pred_flat - true_flat))),
        "r2": float(1 - ss_res / (ss_tot + 1e-12)),
        "smape": float(np.mean(2.0 * np.abs(pred_flat - true_flat) / (np.abs(true_flat) + np.abs(pred_flat) + 1e-6))),
    }


def train_one_frontend(
    frontend_name,
    args,
    active_uvst,
    train_loader,
    test_loader,
    device,
    y_mean,
    y_std,
    lat_size,
    lon_size,
    results_dir,
):
    set_random_seed(args.seed)
    display_name = f"PredRNNv2_{subset_tag(active_uvst)}_{frontend_name}"
    print(f"\n[FrontEnd] {frontend_name}")

    model = FrontEndPredRNNv2Forecaster(
        pred_len=args.horizon,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=active_uvst,
        frontend_name=frontend_name,
        hidden_dims=[args.hidden_dim] * args.num_layers,
        filter_size=args.filter_size,
        trend_eps=args.trend_eps,
        light_threshold=args.light_threshold,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.SmoothL1Loss()
    checkpoint_path = os.path.join(results_dir, f"{display_name.lower()}_checkpoint.pth")
    early_stopping = EarlyStopping(
        patience=args.early_stopping_patience,
        verbose=True,
        path=checkpoint_path,
    )

    best_val_loss = float("inf")
    epochs_ran = 0
    for epoch_idx in range(args.epochs):
        model.train()
        train_loss_sum = 0.0
        for xb, lsb, yb in train_loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            loss = criterion(model(xb, lsb), yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()

        avg_train_loss = train_loss_sum / max(1, len(train_loader))

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, lsb, yb in test_loader:
                xb = xb.to(device)
                lsb = lsb.to(device)
                yb = yb.to(device)
                val_loss_sum += criterion(model(xb, lsb), yb).item()

        avg_val_loss = val_loss_sum / max(1, len(test_loader))
        best_val_loss = min(best_val_loss, avg_val_loss)
        epochs_ran = epoch_idx + 1
        print(
            f"{display_name} | Epoch {epoch_idx + 1}/{args.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        )

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print(f"{display_name} triggered early stopping.")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    metrics = evaluate_metrics(model, test_loader, device, y_std, y_mean)

    if args.save_weights:
        save_path = os.path.join(results_dir, f"{display_name.lower()}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"Weights saved to: {save_path}")

    metrics.update(
        {
            "frontend": frontend_name,
            "params": count_parameters(model),
            "frontend_out_channels": model.model_input_dim,
            "best_val_loss": best_val_loss,
            "epochs_ran": epochs_ran,
        }
    )
    print(
        f"{frontend_name} Metrics | RMSE: {metrics['rmse']:.4f} | "
        f"MAE: {metrics['mae']:.4f} | R2: {metrics['r2']:.4f} | SMAPE: {metrics['smape']:.2%}"
    )
    return metrics


def write_summary(summary_path, args, active_uvst, records):
    raw = next((record for record in records if record["frontend"] == "raw"), None)
    columns = (
        "run_time",
        "subset",
        "frontend",
        "rmse",
        "rmse_improve_vs_raw",
        "mae",
        "mae_improve_vs_raw",
        "r2",
        "r2_gain_vs_raw",
        "smape",
        "smape_improve_vs_raw",
        "params",
        "frontend_out_channels",
        "best_val_loss",
        "epochs_ran",
        "window",
        "horizon",
        "hidden_dim",
        "num_layers",
        "seed",
    )
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "run_time": datetime.now().isoformat(timespec="seconds"),
                    "subset": subset_tag(active_uvst),
                    "frontend": record["frontend"],
                    "rmse": f"{record['rmse']:.6f}",
                    "rmse_improve_vs_raw": "" if raw is None else f"{raw['rmse'] - record['rmse']:.6f}",
                    "mae": f"{record['mae']:.6f}",
                    "mae_improve_vs_raw": "" if raw is None else f"{raw['mae'] - record['mae']:.6f}",
                    "r2": f"{record['r2']:.6f}",
                    "r2_gain_vs_raw": "" if raw is None else f"{record['r2'] - raw['r2']:.6f}",
                    "smape": f"{record['smape']:.6f}",
                    "smape_improve_vs_raw": "" if raw is None else f"{raw['smape'] - record['smape']:.6f}",
                    "params": record["params"],
                    "frontend_out_channels": record["frontend_out_channels"],
                    "best_val_loss": f"{record['best_val_loss']:.6f}",
                    "epochs_ran": record["epochs_ran"],
                    "window": args.window,
                    "horizon": args.horizon,
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "seed": args.seed,
                }
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Compare Raw, HysteresisLinear, and PhaseWarp before PredRNNv2.")
    parser.add_argument("--frontends", default="raw,hysteresis_linear,phasewarp")
    parser.add_argument("--active-uvst", default="UVST")
    parser.add_argument("--output-dir", default=os.path.join("models", "hysteresis_compare"))
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--filter-size", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--trend-eps", type=float, default=0.0)
    parser.add_argument("--light-threshold", type=float, default=0.0)
    parser.add_argument("--max-time-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-weights", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    output_dir = os.path.join(base_dir, args.output_dir)
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    frontends = parse_frontends(args.frontends)
    active_uvst = parse_active_uvst(args.active_uvst)
    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_cubes, y_raw, ls_raw = load_aligned_cube(base_dir)
    if args.max_time_steps:
        min_steps = args.window + args.horizon + 2
        if args.max_time_steps < min_steps:
            raise ValueError(f"--max-time-steps must be at least {min_steps} for this window/horizon.")
        keep = min(args.max_time_steps, y_raw.shape[0])
        feature_cubes = {key: value[:keep] for key, value in feature_cubes.items()}
        y_raw = y_raw[:keep]
        ls_raw = ls_raw[:keep]
        print(f"Using first {keep} time steps for a quick comparison run.")

    train_loader, test_loader, y_mean, y_std, input_keys = build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=active_uvst,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
    )

    lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]
    print(f"Shape: time={y_raw.shape[0]}, lat={lat_size}, lon={lon_size}")
    print(f"Input channels: {input_keys}")
    print(f"Front-ends: {frontends}")
    print(f"Device: {device}")

    if args.dry_run:
        for frontend_name in frontends:
            model = FrontEndPredRNNv2Forecaster(
                pred_len=args.horizon,
                lat_size=lat_size,
                lon_size=lon_size,
                active_uvst=active_uvst,
                frontend_name=frontend_name,
                hidden_dims=[args.hidden_dim] * args.num_layers,
                filter_size=args.filter_size,
                trend_eps=args.trend_eps,
                light_threshold=args.light_threshold,
            )
            channel_names = getattr(model.frontend, "channel_names", None)
            print(
                f"{frontend_name}: out_channels={model.model_input_dim}, "
                f"params={count_parameters(model)}"
            )
            if channel_names is not None:
                print("  channels=" + ",".join(channel_names))
        return

    records = []
    for frontend_name in frontends:
        records.append(
            train_one_frontend(
                frontend_name=frontend_name,
                args=args,
                active_uvst=active_uvst,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                y_mean=y_mean,
                y_std=y_std,
                lat_size=lat_size,
                lon_size=lon_size,
                results_dir=results_dir,
            )
        )

    summary_path = os.path.join(results_dir, f"predrnnv2_hysteresis_compare_{subset_tag(active_uvst)}.tsv")
    write_summary(summary_path, args, active_uvst, records)
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
