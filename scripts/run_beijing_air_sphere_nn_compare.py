"""
Raw-NN vs SPHERE-NN experiment on the Beijing Multi-Site Air Quality dataset.

The experiment mirrors the manuscript's controlled Raw/SPHERE comparison:

  Raw_NN:
      [O3, meteorological variables] -> same neural backbone -> future O3

  SPHERE_NN:
      [O3, meteorological variables] + annual phase
      -> station-wise SPHERE front-end -> same neural backbone -> future O3

The 12 monitoring stations are treated as a station axis. The backbone is a
compact temporal-station CNN shared by both branches. Only the front-end differs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(r"E:\AAOzone")
DEFAULT_DATA_DIR = (
    ROOT
    / "Dataset"
    / "BeijingAirQuality"
    / "PRSA2017_Data_20130301-20170228"
    / "PRSA_Data_20130301-20170228"
)
DEFAULT_OUT = ROOT / "Dataset" / "BeijingAirQuality" / "experiments" / "sphere_nn_compare"

TARGET_COL = "O3"
BASE_METEO_COLS = ("TEMP", "PRES", "DEWP", "RAIN", "WSPM")
FEATURE_NAMES = ("O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "WIND_X", "WIND_Y")
WIND_DIRECTIONS = {
    "N": 0.0,
    "NNE": 22.5,
    "NE": 45.0,
    "ENE": 67.5,
    "E": 90.0,
    "ESE": 112.5,
    "SE": 135.0,
    "SSE": 157.5,
    "S": 180.0,
    "SSW": 202.5,
    "SW": 225.0,
    "WSW": 247.5,
    "W": 270.0,
    "WNW": 292.5,
    "NW": 315.0,
    "NNW": 337.5,
}


@dataclass
class PreparedData:
    dates: np.ndarray
    stations: list[str]
    features: np.ndarray
    target: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    target_mean: float
    target_std: float
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    test_target: np.ndarray
    test_persistence: np.ndarray
    split_info: dict


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def annual_phase_deg(ts: pd.Timestamp) -> float:
    start = pd.Timestamp(year=ts.year, month=1, day=1)
    end = pd.Timestamp(year=ts.year + 1, month=1, day=1)
    return ((ts - start).total_seconds() / (end - start).total_seconds()) * 360.0


def station_name_from_file(path: Path) -> str:
    name = path.stem
    # PRSA_Data_Aotizhongxin_20130301-20170228
    return name.replace("PRSA_Data_", "").split("_2013", 1)[0]


def load_station_frame(path: Path, full_index: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    dt = pd.to_datetime(
        {
            "year": df["year"],
            "month": df["month"],
            "day": df["day"],
            "hour": df["hour"],
        }
    )
    df = df.assign(datetime=dt).set_index("datetime").sort_index()
    if full_index is None:
        full_index = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full_index)

    numeric_cols = (TARGET_COL,) + BASE_METEO_COLS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].interpolate(method="time", limit_direction="both").ffill().bfill()

    wd = df["wd"].ffill().bfill().fillna("N")
    angle = wd.map(WIND_DIRECTIONS).astype(float)
    angle = angle.interpolate(method="linear", limit_direction="both").ffill().bfill()
    rad = np.deg2rad(angle.to_numpy(dtype=np.float32))
    wspm = df["WSPM"].to_numpy(dtype=np.float32)
    df["WIND_X"] = wspm * np.sin(rad)
    df["WIND_Y"] = wspm * np.cos(rad)
    return df.loc[:, FEATURE_NAMES]


def load_beijing_arrays(data_dir: Path) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    paths = sorted(data_dir.glob("PRSA_Data_*_20130301-20170228.csv"))
    if not paths:
        raise FileNotFoundError(f"No PRSA station CSV files found under {data_dir}")

    first = pd.read_csv(paths[0])
    first_dt = pd.to_datetime(
        {
            "year": first["year"],
            "month": first["month"],
            "day": first["day"],
            "hour": first["hour"],
        }
    )
    full_index = pd.date_range(first_dt.min(), first_dt.max(), freq="h")

    stations = []
    station_features = []
    for path in paths:
        station = station_name_from_file(path)
        frame = load_station_frame(path, full_index=full_index)
        stations.append(station)
        station_features.append(frame.to_numpy(dtype=np.float32))

    # [time, feature, station]
    features = np.stack(station_features, axis=-1).transpose(0, 2, 1).transpose(0, 2, 1)
    target = features[:, 0, :]
    dates = full_index.to_numpy()
    return dates, stations, features.astype(np.float32), target.astype(np.float32)


def make_samples(
    dates: np.ndarray,
    features: np.ndarray,
    target: np.ndarray,
    window: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pd_dates = pd.to_datetime(dates)
    phases = np.array([annual_phase_deg(ts) for ts in pd_dates], dtype=np.float32)
    x_samples = []
    phase_samples = []
    y_samples = []
    input_start = []
    target_start = []
    for idx in range(len(pd_dates) - window - horizon + 1):
        x_samples.append(features[idx: idx + window])
        phase_samples.append(phases[idx: idx + window])
        y_samples.append(target[idx + window: idx + window + horizon])
        input_start.append(pd_dates[idx])
        target_start.append(pd_dates[idx + window])
    return (
        np.asarray(x_samples, dtype=np.float32),
        np.asarray(phase_samples, dtype=np.float32),
        np.asarray(y_samples, dtype=np.float32),
        np.asarray(input_start, dtype=object),
        np.asarray(target_start, dtype=object),
    )


def build_prepared_data(
    data_dir: Path,
    window: int,
    horizon: int,
    batch_size: int,
    train_end: str,
    val_end: str,
) -> PreparedData:
    dates, stations, features, target = load_beijing_arrays(data_dir)
    x, phase, y, input_start, target_start = make_samples(dates, features, target, window, horizon)

    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    target_start_ts = pd.to_datetime(target_start)
    train_idx = np.flatnonzero(target_start_ts < train_end_ts)
    val_idx = np.flatnonzero((target_start_ts >= train_end_ts) & (target_start_ts < val_end_ts))
    test_idx = np.flatnonzero(target_start_ts >= val_end_ts)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError(
            f"Bad split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

    # Normalize per feature over train time/window/station values.
    feature_mean = x[train_idx].mean(axis=(0, 1, 3))
    feature_std = x[train_idx].std(axis=(0, 1, 3))
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)
    target_mean = float(y[train_idx].mean())
    target_std = float(y[train_idx].std())
    if target_std < 1e-6:
        target_std = 1.0

    x_scaled = (x - feature_mean.reshape(1, 1, -1, 1)) / feature_std.reshape(1, 1, -1, 1)
    y_scaled = (y - target_mean) / target_std

    def make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        xb = torch.tensor(x_scaled[indices], dtype=torch.float32)
        pb = torch.tensor(phase[indices], dtype=torch.float32)
        yb = torch.tensor(y_scaled[indices], dtype=torch.float32)
        return DataLoader(TensorDataset(xb, pb, yb), batch_size=batch_size, shuffle=shuffle)

    split_info = {
        "n_hours": int(len(dates)),
        "n_samples": int(len(x)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "train_target_start": str(target_start_ts[train_idx[0]]),
        "train_target_end": str(target_start_ts[train_idx[-1]]),
        "val_target_start": str(target_start_ts[val_idx[0]]),
        "val_target_end": str(target_start_ts[val_idx[-1]]),
        "test_target_start": str(target_start_ts[test_idx[0]]),
        "test_target_end": str(target_start_ts[test_idx[-1]]),
        "stations": stations,
    }

    return PreparedData(
        dates=dates,
        stations=stations,
        features=features,
        target=target,
        feature_mean=feature_mean.astype(np.float32),
        feature_std=feature_std.astype(np.float32),
        target_mean=target_mean,
        target_std=target_std,
        train_loader=make_loader(train_idx, True),
        val_loader=make_loader(val_idx, False),
        test_loader=make_loader(test_idx, False),
        test_target=y[test_idx],
        test_persistence=np.repeat(x[test_idx, -1:, 0, :], horizon, axis=1),
        split_info=split_info,
    )


class BeijingSphereFrontEnd(nn.Module):
    """Station-wise SPHERE front-end for O3 plus meteorological variables."""

    def __init__(self, n_stations: int, n_env: int):
        super().__init__()
        self.n_stations = n_stations
        self.n_env = n_env
        target_shape = (1, 1, 1, n_stations)
        env_shape = (1, 1, n_env, n_stations)

        self.w_target = nn.Parameter(torch.zeros(target_shape))
        self.b_target = nn.Parameter(torch.zeros(target_shape))
        self.k_target = nn.Parameter(torch.zeros(target_shape))

        self.w_sin = nn.Parameter(torch.ones(env_shape))
        self.w_cos = nn.Parameter(torch.ones(env_shape))
        self.b_sin = nn.Parameter(torch.zeros(env_shape))
        self.b_cos = nn.Parameter(torch.zeros(env_shape))
        self.k_sin = nn.Parameter(torch.zeros(env_shape))
        self.k_cos = nn.Parameter(torch.zeros(env_shape))

    def _theta(self, phase_deg: torch.Tensor) -> torch.Tensor:
        return (phase_deg * (math.pi / 180.0)).view(phase_deg.size(0), phase_deg.size(1), 1, 1)

    def forward(self, x: torch.Tensor, phase_deg: torch.Tensor) -> torch.Tensor:
        # x: [batch, window, channel, station], channel order [O3, env...]
        theta = self._theta(phase_deg)
        target = x[:, :, 0:1, :]
        env = x[:, :, 1:, :]

        target_warp = torch.tanh(self.k_target) * torch.cos(theta)
        target_fused = target + self.w_target * torch.sin(theta + target_warp + self.b_target)

        sin_warp = torch.tanh(self.k_sin) * torch.cos(theta)
        cos_warp = torch.tanh(self.k_cos) * torch.sin(theta)
        env_sin = env * (self.w_sin * torch.sin(theta + sin_warp + self.b_sin))
        env_cos = env * (self.w_cos * torch.cos(theta + cos_warp + self.b_cos))
        return torch.cat([target_fused, env_sin, env_cos], dim=2)


class TemporalStationBackbone(nn.Module):
    def __init__(self, window: int, in_channels: int, horizon: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(window * in_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, horizon, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, window, channels, stations = x.shape
        return self.net(x.reshape(bsz, window * channels, stations))


class BeijingO3Forecaster(nn.Module):
    def __init__(
        self,
        window: int,
        horizon: int,
        n_features: int,
        n_stations: int,
        hidden: int,
        dropout: float,
        use_sphere: bool,
    ):
        super().__init__()
        self.use_sphere = use_sphere
        if use_sphere:
            self.frontend = BeijingSphereFrontEnd(n_stations=n_stations, n_env=n_features - 1)
            model_channels = 1 + 2 * (n_features - 1)
        else:
            self.frontend = None
            model_channels = n_features
        self.backbone = TemporalStationBackbone(window, model_channels, horizon, hidden, dropout)

    def forward(self, x: torch.Tensor, phase_deg: torch.Tensor) -> torch.Tensor:
        if self.frontend is not None:
            x = self.frontend(x, phase_deg)
        return self.backbone(x)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom > 1e-6, 2.0 * np.abs(err) / denom, 0.0)) * 100.0)
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    return {"rmse": rmse, "mae": mae, "r2": r2, "smape": smape}


def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, phaseb, _ in loader:
            preds.append(model(xb.to(device), phaseb.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_branch(
    label: str,
    data: PreparedData,
    window: int,
    horizon: int,
    hidden: int,
    dropout: float,
    use_sphere: bool,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    out_dir: Path,
    seed: int,
) -> tuple[nn.Module, list[dict]]:
    set_seed(seed)
    model = BeijingO3Forecaster(
        window=window,
        horizon=horizon,
        n_features=len(FEATURE_NAMES),
        n_stations=len(data.stations),
        hidden=hidden,
        dropout=dropout,
        use_sphere=use_sphere,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.SmoothL1Loss()
    best_state = None
    best_val = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, phaseb, yb in data.train_loader:
            xb = xb.to(device)
            phaseb = phaseb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb, phaseb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, phaseb, yb in data.val_loader:
                xb = xb.to(device)
                phaseb = phaseb.to(device)
                yb = yb.to(device)
                val_losses.append(float(criterion(model(xb, phaseb), yb).detach().cpu()))

        train_loss = float(np.mean(train_losses))
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"{label} | epoch {epoch:02d}/{epochs} | train {train_loss:.5f} | val {val_loss:.5f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"{label} early stopping at epoch {epoch}; best val {best_val:.5f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / f"{label.lower()}_w{window}_h{horizon}.pth")
    return model, history


def write_summary_csv(path: Path, results: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=("branch", "rmse", "mae", "r2", "smape"))
        writer.writeheader()
        for branch, metric in results["metrics"].items():
            writer.writerow(
                {
                    "branch": branch,
                    "rmse": f"{metric['rmse']:.6f}",
                    "mae": f"{metric['mae']:.6f}",
                    "r2": f"{metric['r2']:.6f}",
                    "smape": f"{metric['smape']:.6f}",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--window", type=int, default=48)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-end", type=str, default="2016-01-01")
    parser.add_argument("--val-end", type=str, default="2016-07-01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    print(f"data_dir={args.data_dir}")
    print(f"out_dir={args.out_dir}")

    data = build_prepared_data(
        data_dir=args.data_dir,
        window=args.window,
        horizon=args.horizon,
        batch_size=args.batch_size,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    print(json.dumps(data.split_info, ensure_ascii=False, indent=2))

    raw_model, raw_history = train_branch(
        label="Raw_NN",
        data=data,
        window=args.window,
        horizon=args.horizon,
        hidden=args.hidden,
        dropout=args.dropout,
        use_sphere=False,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    sphere_model, sphere_history = train_branch(
        label="SPHERE_NN",
        data=data,
        window=args.window,
        horizon=args.horizon,
        hidden=args.hidden,
        dropout=args.dropout,
        use_sphere=True,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        out_dir=args.out_dir,
        seed=args.seed,
    )

    raw_pred = collect_predictions(raw_model, data.test_loader, device) * data.target_std + data.target_mean
    sphere_pred = collect_predictions(sphere_model, data.test_loader, device) * data.target_std + data.target_mean
    persistence = data.test_persistence.astype(np.float32)
    y_true = data.test_target.astype(np.float32)

    results = {
        "metadata": {
            "dataset": "UCI Beijing Multi-Site Air Quality",
            "data_dir": str(args.data_dir),
            "window_hours": args.window,
            "horizon_hours": args.horizon,
            "feature_names": list(FEATURE_NAMES),
            "target": "O3",
            "raw_branch": "features -> TemporalStationBackbone",
            "sphere_branch": "features + annual phase -> station-wise SPHERE front-end -> same backbone",
            "train_end": args.train_end,
            "val_end": args.val_end,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "device": str(device),
            **data.split_info,
        },
        "metrics": {
            "persistence": evaluate_predictions(y_true, persistence),
            "raw_nn": evaluate_predictions(y_true, raw_pred),
            "sphere_nn": evaluate_predictions(y_true, sphere_pred),
        },
        "improvement": {},
        "history": {
            "raw_nn": raw_history,
            "sphere_nn": sphere_history,
        },
    }
    results["improvement"] = {
        "rmse_raw_minus_sphere": results["metrics"]["raw_nn"]["rmse"] - results["metrics"]["sphere_nn"]["rmse"],
        "mae_raw_minus_sphere": results["metrics"]["raw_nn"]["mae"] - results["metrics"]["sphere_nn"]["mae"],
        "r2_sphere_minus_raw": results["metrics"]["sphere_nn"]["r2"] - results["metrics"]["raw_nn"]["r2"],
        "smape_raw_minus_sphere": results["metrics"]["raw_nn"]["smape"] - results["metrics"]["sphere_nn"]["smape"],
    }

    stem = f"beijing_o3_raw_vs_sphere_w{args.window}_h{args.horizon}"
    metrics_path = args.out_dir / f"{stem}_metrics.json"
    summary_path = args.out_dir / f"{stem}_summary.csv"
    pred_path = args.out_dir / f"{stem}_predictions.npz"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    write_summary_csv(summary_path, results)
    np.savez_compressed(
        pred_path,
        y_true=y_true,
        pred_persistence=persistence,
        pred_raw_nn=raw_pred.astype(np.float32),
        pred_sphere_nn=sphere_pred.astype(np.float32),
        stations=np.asarray(data.stations),
    )

    print(json.dumps(results["metrics"], ensure_ascii=False, indent=2))
    print(json.dumps(results["improvement"], ensure_ascii=False, indent=2))
    print(f"metrics={metrics_path}")
    print(f"summary={summary_path}")
    print(f"predictions={pred_path}")


if __name__ == "__main__":
    main()
