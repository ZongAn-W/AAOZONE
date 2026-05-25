"""DLinear comparison for raw, hysteresis-linear, and PhaseWarp front-ends."""

import argparse
import csv
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

import predrnnv2_phasewarp_compare as mars
from hysteresis_linear_frontend import HysteresisLinearFrontEnd
from phase_warp_frontend import PhaseWarpFrontEnd


FRONTEND_NAMES = ("raw", "hysteresis_linear", "phasewarp")


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        if self.kernel_size <= 1:
            return x
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        return x.permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class LinearLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_hidden_layers=6):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(max(0, num_hidden_layers - 1)):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        return self.fc(x)


class DLinearBackbone(nn.Module):
    def __init__(self, seq_len, pred_len, feature_dim, linear_hidden_layers=6):
        super().__init__()
        kernel_size = seq_len if seq_len % 2 == 1 else max(1, seq_len - 1)
        self.decomposition = SeriesDecomposition(max(1, kernel_size))
        hidden_dim = max(2, feature_dim * 2)
        self.linear_seasonal = LinearLayer(seq_len, hidden_dim, pred_len, linear_hidden_layers)
        self.linear_trend = LinearLayer(seq_len, hidden_dim, pred_len, linear_hidden_layers)

    def forward(self, x):
        seasonal_init, trend_init = self.decomposition(x)
        seasonal_init = seasonal_init.transpose(1, 2)
        trend_init = trend_init.transpose(1, 2)
        seasonal_output = self.linear_seasonal(seasonal_init)
        trend_output = self.linear_trend(trend_init)
        return (seasonal_output + trend_output).transpose(1, 2)


class IdentityFrontEnd(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.output_channels = input_channels

    def forward(self, x, ls=None):
        return x


def build_frontend(name, input_channels, active_uvst, trend_eps=0.0, light_threshold=0.0):
    active_uvst = mars.normalize_active_uvst(active_uvst)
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
        frontend = PhaseWarpFrontEnd(active_uvst=active_uvst)
        frontend.output_channels = 1 + 2 * len(active_uvst)
        return frontend
    raise ValueError(f"Unknown front-end: {name}")


class GridPointDLinearO3(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        active_uvst,
        frontend_name,
        linear_hidden_layers=6,
        trend_eps=0.0,
        light_threshold=0.0,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.active_uvst = mars.normalize_active_uvst(active_uvst)
        self.frontend_name = frontend_name
        self.raw_input_dim = 1 + len(self.active_uvst)
        self.frontend = build_frontend(
            name=frontend_name,
            input_channels=self.raw_input_dim,
            active_uvst=self.active_uvst,
            trend_eps=trend_eps,
            light_threshold=light_threshold,
        )
        self.model_input_dim = self.frontend.output_channels
        self.backbone = DLinearBackbone(seq_len, pred_len, self.model_input_dim, linear_hidden_layers)
        self.target_head = nn.Linear(self.model_input_dim, 1)

    def forward(self, x, ls):
        batch_size, seq_len, channels, lat_size, lon_size = x.shape
        if channels != self.raw_input_dim:
            raise ValueError(f"Expected {self.raw_input_dim} raw channels, got {channels}")

        x_point = x.permute(0, 3, 4, 1, 2).reshape(batch_size * lat_size * lon_size, seq_len, channels)
        ls_point = ls[:, None, None, :].expand(batch_size, lat_size, lon_size, seq_len).reshape(
            batch_size * lat_size * lon_size,
            seq_len,
        )
        features = self.frontend(x_point, ls_point)
        if features.size(-1) != self.model_input_dim:
            raise ValueError(f"Expected {self.model_input_dim} model channels, got {features.size(-1)}")

        pred_features = self.backbone(features)
        pred_o3 = self.target_head(pred_features).squeeze(-1)
        return pred_o3.view(batch_size, lat_size, lon_size, self.pred_len).permute(0, 3, 1, 2)


def parse_active_uvst(text):
    text = (text or "").strip().upper()
    invalid = [ch for ch in text if ch and ch not in mars.UVST_ORDER]
    if invalid:
        raise ValueError(f"Unsupported UVST channel(s): {invalid}")
    return tuple(ch for ch in mars.UVST_ORDER if ch in text)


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
    return tuple(unique)


def apply_subset(feature_cubes, y_raw, ls_raw, max_steps=0, lat_stride=1, lon_stride=1):
    lat_stride = max(1, int(lat_stride))
    lon_stride = max(1, int(lon_stride))
    time_slice = slice(0, int(max_steps)) if max_steps and max_steps > 0 else slice(None)
    return (
        {key: value[time_slice, ::lat_stride, ::lon_stride] for key, value in feature_cubes.items()},
        y_raw[time_slice, ::lat_stride, ::lon_stride],
        ls_raw[time_slice],
    )


def count_parameters(model):
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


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
    results_dir,
):
    mars.set_random_seed(args.seed)
    display_name = f"DLinear_{mars.build_subset_tag(active_uvst)}_{frontend_name}_h{args.horizon}"
    print(f"\n[FrontEnd] {frontend_name}")

    model = GridPointDLinearO3(
        seq_len=args.window,
        pred_len=args.horizon,
        active_uvst=active_uvst,
        frontend_name=frontend_name,
        linear_hidden_layers=args.linear_hidden_layers,
        trend_eps=args.trend_eps,
        light_threshold=args.light_threshold,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.SmoothL1Loss()
    checkpoint_path = os.path.join(results_dir, f"{display_name.lower()}_checkpoint.pth")
    early_stopping = mars.EarlyStopping(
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
        "linear_hidden_layers",
        "seed",
    )
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "run_time": datetime.now().isoformat(timespec="seconds"),
                    "subset": mars.build_subset_tag(active_uvst),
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
                    "linear_hidden_layers": args.linear_hidden_layers,
                    "seed": args.seed,
                }
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Compare Raw, HysteresisLinear, and PhaseWarp before DLinear.")
    parser.add_argument("--frontends", default="raw,hysteresis_linear,phasewarp")
    parser.add_argument("--active-uvst", default="UVST")
    parser.add_argument("--output-dir", default=os.path.join("models", "dlinear_hysteresis_compare"))
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--linear-hidden-layers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--trend-eps", type=float, default=0.0)
    parser.add_argument("--light-threshold", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--lat-stride", type=int, default=1)
    parser.add_argument("--lon-stride", type=int, default=1)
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
    active_uvst = mars.normalize_active_uvst(parse_active_uvst(args.active_uvst))
    mars.set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_cubes, y_raw, ls_raw = mars.load_aligned_cube(base_dir)
    feature_cubes, y_raw, ls_raw = apply_subset(
        feature_cubes,
        y_raw,
        ls_raw,
        max_steps=args.max_steps,
        lat_stride=args.lat_stride,
        lon_stride=args.lon_stride,
    )
    min_steps = args.window + args.horizon + 2
    if y_raw.shape[0] < min_steps:
        raise ValueError(f"Need at least {min_steps} time steps, got {y_raw.shape[0]}.")

    train_loader, test_loader, y_mean, y_std, input_keys = mars.build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=active_uvst,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
    )

    print(f"Shape: time={y_raw.shape[0]}, lat={y_raw.shape[1]}, lon={y_raw.shape[2]}")
    print(f"Input channels: {input_keys}")
    print(f"Front-ends: {frontends}")
    print(f"Device: {device}")

    if args.dry_run:
        for frontend_name in frontends:
            model = GridPointDLinearO3(
                seq_len=args.window,
                pred_len=args.horizon,
                active_uvst=active_uvst,
                frontend_name=frontend_name,
                linear_hidden_layers=args.linear_hidden_layers,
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
                results_dir=results_dir,
            )
        )

    summary_path = os.path.join(results_dir, f"dlinear_hysteresis_compare_{mars.build_subset_tag(active_uvst)}.tsv")
    write_summary(summary_path, args, active_uvst, records)
    print(f"\nSummary saved: {summary_path}")


if __name__ == "__main__":
    main()
