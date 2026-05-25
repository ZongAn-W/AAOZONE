"""Run Mars DLinear with Raw, PhaseWarp, and phase-conditioned amplitude.

This runner is intentionally separate from the legacy DLinear script so it
never overwrites existing logs or model weights. Outputs go to a fresh
timestamped directory under experiments/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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


class EarlyStopping:
    def __init__(self, patience=20, verbose=False, delta=0.0, path="checkpoint.pth"):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            print(f"Validation loss decreased ({self.val_loss_min:.6f} -> {val_loss:.6f}). Saving model ...")
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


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
    def __init__(self, input_dim, hidden_dim, output_dim, num_hidden_layers=2):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(num_hidden_layers - 1):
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
        hidden_dim = feature_dim * 2
        self.linear_seasonal = LinearLayer(seq_len, hidden_dim, pred_len, linear_hidden_layers)
        self.linear_trend = LinearLayer(seq_len, hidden_dim, pred_len, linear_hidden_layers)

    def forward(self, x):
        seasonal_init, trend_init = self.decomposition(x)
        seasonal_init = seasonal_init.transpose(1, 2)
        trend_init = trend_init.transpose(1, 2)
        seasonal_output = self.linear_seasonal(seasonal_init)
        trend_output = self.linear_trend(trend_init)
        return (seasonal_output + trend_output).transpose(1, 2)


class GridPointDLinearO3(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        active_uvst,
        frontend_cls=None,
        linear_hidden_layers=6,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.active_uvst = mars.normalize_active_uvst(active_uvst)
        self.phase_warp = frontend_cls(active_uvst=self.active_uvst) if frontend_cls is not None else None
        feature_dim = 1 + 2 * len(self.active_uvst) if self.phase_warp is not None else 1 + len(self.active_uvst)
        self.backbone = DLinearBackbone(seq_len, pred_len, feature_dim, linear_hidden_layers)
        self.target_head = nn.Linear(feature_dim, 1)

    def forward(self, x, ls):
        batch_size, seq_len, channels, lat_size, lon_size = x.shape
        x_point = x.permute(0, 3, 4, 1, 2).reshape(batch_size * lat_size * lon_size, seq_len, channels)
        ls_point = ls[:, None, None, :].expand(batch_size, lat_size, lon_size, seq_len).reshape(
            batch_size * lat_size * lon_size, seq_len
        )
        features = self.phase_warp(x_point, ls_point) if self.phase_warp is not None else x_point
        pred_features = self.backbone(features)
        pred_o3 = self.target_head(pred_features).squeeze(-1)
        return pred_o3.view(batch_size, lat_size, lon_size, self.pred_len).permute(0, 3, 1, 2)


def parse_active_uvst(text):
    text = (text or "").strip().upper()
    return tuple(ch for ch in mars.UVST_ORDER if ch in text)


def fresh_output_dir(root, run_name):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{run_name}" if run_name else ""
    out_dir = root / f"dlinear_phase_conditioned_amp_mars_{stamp}{suffix}"
    counter = 1
    while out_dir.exists():
        out_dir = root / f"dlinear_phase_conditioned_amp_mars_{stamp}{suffix}_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


def apply_pilot_subset(feature_cubes, y_raw, ls_raw, max_steps=None, lat_stride=1, lon_stride=1):
    lat_stride = max(1, int(lat_stride))
    lon_stride = max(1, int(lon_stride))
    time_slice = slice(0, int(max_steps)) if max_steps is not None and max_steps > 0 else slice(None)
    return (
        {key: value[time_slice, ::lat_stride, ::lon_stride] for key, value in feature_cubes.items()},
        y_raw[time_slice, ::lat_stride, ::lon_stride],
        ls_raw[time_slice],
    )


def evaluate_metrics(model, loader, device, y_std, y_mean):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for xb, lsb, yb in loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            pred = model(xb, lsb).cpu().numpy()
            preds.append(pred)
            trues.append(yb.numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    y_pred_phys = preds * y_std + y_mean
    y_true_phys = trues * y_std + y_mean

    pred_flat = y_pred_phys.reshape(-1)
    true_flat = y_true_phys.reshape(-1)
    mse = np.mean((pred_flat - true_flat) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(pred_flat - true_flat))
    ss_res = np.sum((true_flat - pred_flat) ** 2)
    ss_tot = np.sum((true_flat - np.mean(true_flat)) ** 2)
    r2 = 1 - ss_res / ss_tot
    smape = np.mean(2.0 * np.abs(pred_flat - true_flat) / (np.abs(true_flat) + np.abs(pred_flat) + 1e-6))
    return {"rmse": float(rmse), "mae": float(mae), "r2": float(r2), "smape": float(smape)}


def metric_record(branch, metrics):
    return {
        "branch": branch,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "r2": metrics["r2"],
        "smape": metrics["smape"],
    }


def train_and_evaluate(
    branch_name,
    frontend_cls,
    active_uvst,
    train_loader,
    test_loader,
    device,
    y_std,
    y_mean,
    window,
    horizon,
    linear_hidden_layers,
    epochs,
    learning_rate,
    early_stopping_patience,
    results_dir,
):
    display_name = f"DLinear_{branch_name}_{mars.build_subset_tag(active_uvst)}_h{horizon}"
    print(f"\n[Experiment] {display_name}")
    model = GridPointDLinearO3(
        seq_len=window,
        pred_len=horizon,
        active_uvst=active_uvst,
        frontend_cls=frontend_cls,
        linear_hidden_layers=linear_hidden_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.SmoothL1Loss()
    file_stem = display_name.lower()
    checkpoint_path = results_dir / f"{file_stem}_checkpoint.pth"
    early_stopping = EarlyStopping(patience=early_stopping_patience, verbose=True, path=str(checkpoint_path))

    for epoch_idx in range(epochs):
        model.train()
        train_loss_sum = 0.0
        for xb, lsb, yb in train_loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb, lsb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item()

        avg_train_loss = train_loss_sum / len(train_loader)
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for xb, lsb, yb in test_loader:
                xb = xb.to(device)
                lsb = lsb.to(device)
                yb = yb.to(device)
                pred = model(xb, lsb)
                val_loss_sum += criterion(pred, yb).item()

        avg_val_loss = val_loss_sum / len(test_loader)
        print(
            f"{display_name} | Epoch {epoch_idx + 1}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        )
        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print(f"{display_name} triggered early stopping.")
            break

    model.load_state_dict(torch.load(str(checkpoint_path), map_location=device))
    metrics = evaluate_metrics(model, test_loader, device, y_std, y_mean)
    save_path = results_dir / f"{file_stem}.pth"
    torch.save(model.state_dict(), str(save_path))
    print(f"{display_name} weights saved to: {save_path}")
    print(
        f"{display_name} Metrics | RMSE: {metrics['rmse']:.4f} | "
        f"MAE: {metrics['mae']:.4f} | R^2: {metrics['r2']:.4f} | SMAPE: {metrics['smape']:.2%}"
    )
    return metrics, save_path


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
        series = []
        for t in theta:
            series.append(
                base
                + coeffs[0] * torch.sin(t)
                + coeffs[1] * torch.cos(t)
                + coeffs[2] * torch.sin(2.0 * t)
                + coeffs[3] * torch.cos(2.0 * t)
            )
        return torch.stack(series, dim=0), init_value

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

    return {
        "env_amp_mean_abs_delta_from_init": float(np.mean(env_dynamic_delta)) if env_dynamic_delta else float("nan"),
        "env_amp_mean_phase_range": float(np.mean(env_dynamic_ranges)) if env_dynamic_ranges else float("nan"),
        "o3_amp_mean_abs_delta_from_init": float(np.mean(o3_dynamic_abs)) if o3_dynamic_abs else float("nan"),
        "o3_amp_mean_phase_range": float(np.mean(o3_dynamic_range)) if o3_dynamic_range else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description="Mars DLinear phase-conditioned amplitude experiment.")
    parser.add_argument("--active-uvst", default="UVST")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--early-stopping-patience", type=int, default=20)
    parser.add_argument("--linear-hidden-layers", type=int, default=6)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--branches", default="raw,phasewarp,phaseamp")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lat-stride", type=int, default=1)
    parser.add_argument("--lon-stride", type=int, default=1)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parents[1]
    out_dir = fresh_output_dir(base_dir / "experiments", args.run_name)
    logs_dir = out_dir / "logs"
    results_dir = out_dir / "results"
    logs_dir.mkdir()
    results_dir.mkdir()
    log_path = logs_dir / "train.log"
    summary_path = out_dir / "summary.tsv"
    diagnostics_path = out_dir / "parameter_diagnostics.json"

    active_uvst = mars.normalize_active_uvst(parse_active_uvst(args.active_uvst))
    branch_list = tuple(name.strip().lower() for name in args.branches.split(",") if name.strip())
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve()),
        "base_dir": str(base_dir),
        "args": vars(args),
        "active_uvst": active_uvst,
        "subset_tag": mars.build_subset_tag(active_uvst),
        "note": "Fresh timestamped output; legacy DLinear experiment files are not overwritten.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    records = []
    diagnostics = {}
    saved_paths = {}

    with log_path.open("w", encoding="utf-8") as log_file, redirect_stdout(Tee(sys.stdout, log_file)):
        print(f"Output directory: {out_dir}")
        print(f"Active UVST: {active_uvst}")
        print(f"Branches: {branch_list}")
        print(f"Window/Horizon: {args.window}/{args.horizon}")
        print(f"Epochs: {args.epochs}, linear_hidden_layers: {args.linear_hidden_layers}, seed: {args.seed}")
        mars.set_random_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training device: {device}")

        feature_cubes, y_raw, ls_raw = mars.load_aligned_cube(str(base_dir))
        feature_cubes, y_raw, ls_raw = apply_pilot_subset(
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

        configs = {
            "raw": ("Raw", None),
            "phasewarp": ("PhaseWarp", PhaseWarpFrontEnd),
            "phaseamp": ("PhaseAmpWarp", PhaseConditionedAmpFrontEnd),
            "phaseampwarp": ("PhaseAmpWarp", PhaseConditionedAmpFrontEnd),
        }
        for branch_key in branch_list:
            if branch_key not in configs:
                raise ValueError(f"Unsupported branch: {branch_key}")
            branch_name, frontend_cls = configs[branch_key]
            mars.set_random_seed(args.seed)
            metrics, save_path = train_and_evaluate(
                branch_name=branch_name,
                frontend_cls=frontend_cls,
                active_uvst=active_uvst,
                train_loader=train_loader,
                test_loader=test_loader,
                device=device,
                y_std=y_std,
                y_mean=y_mean,
                window=args.window,
                horizon=args.horizon,
                linear_hidden_layers=args.linear_hidden_layers,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                early_stopping_patience=args.early_stopping_patience,
                results_dir=results_dir,
            )
            records.append(metric_record(branch_name, metrics))
            saved_paths[branch_name] = save_path
            if branch_name == "PhaseWarp":
                diagnostics[branch_name] = static_phasewarp_diagnostics(save_path, active_uvst)
            elif branch_name == "PhaseAmpWarp":
                diagnostics[branch_name] = phaseamp_diagnostics(save_path, active_uvst)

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

    fieldnames = ["branch", "rmse", "mae", "r2", "smape", "rmse_improve_vs_raw", "rmse_improve_pct_vs_raw"]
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
