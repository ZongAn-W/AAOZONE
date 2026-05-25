"""MERRA-2 first-year/train second-year/test season-conflict diagnostics.

The script trains matched Raw and PhaseWarp PredRNNv2 models on samples fully
contained in the first available year, evaluates on samples fully contained in
the second available year, and then measures whether PhaseWarp better preserves
future O3 branch separation for similar-history / different-season sample pairs.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(r"E:\AAOzone")
MERRA_PREPARED = ROOT / "Dataset" / "MERRA2" / "processed" / "merra2_models_train_daily_2020_2021_full.npz"
MERRA_CURRENT = ROOT / "Dataset" / "MERRA2" / "processed" / "merra2_models_train_daily_current.npz"

ACTIVE_UVST = ("U", "V", "S", "T")
WINDOW = 3
HORIZON = 7
BATCH_SIZE = 4
HIDDEN_DIMS = [16, 16]
FILTER_SIZE = 3
EPOCHS = 5
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 3
SEED = 42

DISTANCE_PERCENTILE = 5.0
MIN_PHASE_GAP_DEGREES = 90.0
MAX_PAIRS = 10000
PAIR_METRIC_CHUNK = 512
TOP_K_FALLBACKS = (10, 25, 50, 100, 200)

PAIR_METRIC_FIELDNAMES = [
    "pair_id",
    "sample_i",
    "sample_j",
    "start_i",
    "start_j",
    "time_i",
    "time_j",
    "input_embedding_distance",
    "target_phase_center_i",
    "target_phase_center_j",
    "target_phase_avg_i",
    "target_phase_avg_j",
    "phase_gap_center",
    "phase_gap_avg",
    "true_future_distance",
    "raw_pred_distance",
    "phase_pred_distance",
    "raw_branch_separation_ratio",
    "phase_branch_separation_ratio",
    "raw_abs_gap",
    "phase_abs_gap",
    "phase_abs_gap_lt_raw",
]

BINNED_FIELDNAMES = [
    "phase_gap_bin",
    "n_pairs",
    "mean_input_distance",
    "mean_phase_gap",
    "mean_true_future_distance",
    "median_true_future_distance",
    "mean_raw_pred_distance",
    "median_raw_pred_distance",
    "mean_phase_pred_distance",
    "median_phase_pred_distance",
    "mean_raw_branch_separation_ratio",
    "median_raw_branch_separation_ratio",
    "mean_phase_branch_separation_ratio",
    "median_phase_branch_separation_ratio",
    "mean_raw_abs_gap",
    "median_raw_abs_gap",
    "mean_phase_abs_gap",
    "median_phase_abs_gap",
    "phase_better_fraction",
]


def find_model_dirs() -> tuple[Path, Path]:
    merra_candidates = [ROOT / "merra数据集实验" / "训练模型"]
    merra_candidates.extend(path.parent for path in ROOT.rglob("predrnnv2_merra2_phasewarp_train.py"))
    merra_dir = next((path for path in merra_candidates if (path / "predrnnv2_merra2_phasewarp_train.py").exists()), None)
    if merra_dir is None:
        raise FileNotFoundError("Could not locate predrnnv2_merra2_phasewarp_train.py")

    mars_candidates = [ROOT / "models" / "训练模型"]
    mars_candidates.extend(path.parent for path in (ROOT / "models").rglob("predrnnv2_phasewarp_compare.py"))
    mars_dir = next((path for path in mars_candidates if (path / "predrnnv2_phasewarp_compare.py").exists()), None)
    if mars_dir is None:
        raise FileNotFoundError("Could not locate predrnnv2_phasewarp_compare.py")
    return merra_dir, mars_dir


MERRA_MODEL_DIR, MARS_MODEL_DIR = find_model_dirs()
for path in (str(MERRA_MODEL_DIR), str(MARS_MODEL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import predrnnv2_merra2_phasewarp_train as merra  # noqa: E402
import predrnnv2_phasewarp_compare as compare  # noqa: E402


def fresh_output_dir(train_year: str, test_year: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"season_conflict_pair_diagnostics_{stamp}_merra2_h{HORIZON}_y{train_year}_train_y{test_year}_test"
    out_dir = ROOT / "experiments" / stem
    counter = 1
    while out_dir.exists():
        out_dir = ROOT / "experiments" / f"{stem}_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    (out_dir / "results").mkdir()
    return out_dir


def circular_mean_degrees(values: np.ndarray, axis: int = -1) -> np.ndarray:
    radians = np.deg2rad(np.mod(values, 360.0))
    sin_mean = np.mean(np.sin(radians), axis=axis)
    cos_mean = np.mean(np.cos(radians), axis=axis)
    return np.mod(np.rad2deg(np.arctan2(sin_mean, cos_mean)), 360.0)


def circular_distance_degrees(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(np.mod(a, 360.0) - np.mod(b, 360.0))
    return np.minimum(diff, 360.0 - diff)


def load_npz_time_range(path: Path) -> tuple[str, str, list[str]]:
    data = np.load(path, allow_pickle=False)
    time_iso = np.asarray(data["time_iso"]).astype(str)
    years = sorted(set(item[:4] for item in time_iso))
    return time_iso[0], time_iso[-1], years


def prepared_is_full_two_year(path: Path) -> bool:
    if not path.exists():
        return False
    first, last, years = load_npz_time_range(path)
    return len(years) >= 2 and first.startswith(years[0]) and last >= f"{years[1]}-12-25"


def ensure_full_prepared() -> Path:
    if prepared_is_full_two_year(MERRA_PREPARED):
        print(f"Using existing full prepared MERRA-2 file: {MERRA_PREPARED}")
        return MERRA_PREPARED

    if prepared_is_full_two_year(MERRA_CURRENT):
        print(f"Using current prepared MERRA-2 file: {MERRA_CURRENT}")
        return MERRA_CURRENT

    print(f"Building full 2020-2021 daily MERRA-2 prepared file: {MERRA_PREPARED}")
    args = SimpleNamespace(
        raw_dir=str(ROOT / "Dataset" / "MERRA2" / "raw"),
        prepared=str(MERRA_PREPARED),
        temporal="daily",
        start_date="2020-01-01",
        end_date="2021-12-31",
        lat_min=-60.0,
        lat_max=60.0,
        lon_min=-120.0,
        lon_max=120.0,
        lat_stride=8,
        lon_stride=8,
        time_stride=1,
        max_steps=None,
        o3_source="auto",
    )
    merra.prepare_merra2_npz(args)
    return MERRA_PREPARED


def sample_year_mask(time_iso: np.ndarray, starts: np.ndarray, year: str) -> np.ndarray:
    years = np.asarray([item[:4] for item in time_iso], dtype="U4")
    offsets = np.arange(WINDOW + HORIZON, dtype=np.int64)
    sample_years = years[starts[:, None] + offsets[None, :]]
    return np.all(sample_years == year, axis=1)


def build_year_dataloaders(dataset: dict[str, object], train_year: str, test_year: str):
    feature_cubes = dataset["feature_cubes"]
    y_raw = np.asarray(dataset["y_raw"], dtype=np.float32)
    phase = np.asarray(dataset["phase"], dtype=np.float32)
    time_iso = np.asarray(dataset["time_iso"]).astype(str)

    input_keys = ("O3",) + ACTIVE_UVST
    x_raw = np.stack([feature_cubes[key] for key in input_keys], axis=-1).astype(np.float32)
    time_steps, lat_size, lon_size, channels = x_raw.shape

    years = np.asarray([item[:4] for item in time_iso], dtype="U4")
    train_time_mask = years == train_year
    if not np.any(train_time_mask):
        raise ValueError(f"No MERRA time steps found for train year {train_year}.")

    x_scaled = np.zeros_like(x_raw, dtype=np.float32)
    for channel_idx in range(channels):
        scaler = StandardScaler()
        scaler.fit(x_raw[train_time_mask, ..., channel_idx].reshape(int(train_time_mask.sum()), -1))
        x_scaled[..., channel_idx] = scaler.transform(
            x_raw[..., channel_idx].reshape(time_steps, -1)
        ).reshape(time_steps, lat_size, lon_size)

    y_mean = float(y_raw[train_time_mask].mean())
    y_std = float(y_raw[train_time_mask].std())
    y_scaled = (y_raw - y_mean) / (y_std + 1e-6)

    sample_count = time_steps - WINDOW - HORIZON + 1
    starts = np.arange(sample_count, dtype=np.int64)
    train_starts = starts[sample_year_mask(time_iso, starts, train_year)]
    test_starts = starts[sample_year_mask(time_iso, starts, test_year)]
    if len(train_starts) < 10 or len(test_starts) < 10:
        raise ValueError(f"Not enough samples for year split: train={len(train_starts)}, test={len(test_starts)}")

    train_cut = max(1, int(0.8 * len(train_starts)))
    fit_starts = train_starts[:train_cut]
    val_starts = train_starts[train_cut:]
    if len(val_starts) == 0:
        val_starts = train_starts[-1:]
        fit_starts = train_starts[:-1]

    def tensors_for(sample_starts: np.ndarray):
        x_seq = np.stack([x_scaled[idx: idx + WINDOW] for idx in sample_starts], axis=0).astype(np.float32)
        y_seq = np.stack([y_scaled[idx + WINDOW: idx + WINDOW + HORIZON] for idx in sample_starts], axis=0).astype(np.float32)
        phase_seq = np.stack([phase[idx: idx + WINDOW] for idx in sample_starts], axis=0).astype(np.float32)
        x_torch = torch.tensor(x_seq).permute(0, 1, 4, 2, 3)
        y_torch = torch.tensor(y_seq)
        phase_torch = torch.tensor(phase_seq)
        return TensorDataset(x_torch, phase_torch, y_torch)

    train_loader = DataLoader(tensors_for(fit_starts), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(tensors_for(val_starts), batch_size=BATCH_SIZE, shuffle=False)
    test_dataset = tensors_for(test_starts)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "y_mean": y_mean,
        "y_std": y_std,
        "input_keys": input_keys,
        "train_starts": train_starts,
        "fit_starts": fit_starts,
        "val_starts": val_starts,
        "test_starts": test_starts,
    }


def model_path(results_dir: Path, branch_name: str, subset_tag: str) -> Path:
    display_name = f"PredRNNv2_{branch_name}_{subset_tag}"
    return results_dir / f"{display_name.lower()}.pth"


def train_models(out_dir: Path, loaders: dict[str, object], lat_size: int, lon_size: int, subset_tag: str) -> dict[str, Path]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = out_dir / "results"
    print(f"Training device: {device}")

    paths = {}
    for branch_name, use_phase_warp in (("Raw", False), ("PhaseWarp", True)):
        compare.set_random_seed(SEED)
        metrics = compare.train_and_evaluate(
            branch_name=branch_name,
            subset_tag=subset_tag,
            active_uvst=ACTIVE_UVST,
            use_phase_warp=use_phase_warp,
            train_loader=loaders["train_loader"],
            test_loader=loaders["val_loader"],
            device=device,
            y_std=loaders["y_std"],
            y_mean=loaders["y_mean"],
            lat_size=lat_size,
            lon_size=lon_size,
            horizon=HORIZON,
            hidden_dims=HIDDEN_DIMS,
            filter_size=FILTER_SIZE,
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            results_dir=str(results_dir),
        )
        paths[branch_name] = model_path(results_dir, branch_name, subset_tag)
        print(f"{branch_name} first-year validation metrics: {metrics}")
    return paths


def make_model(use_phase_warp: bool, weight_path: Path, device: torch.device, lat_size: int, lon_size: int):
    model = compare.PredRNNv2Forecaster(
        pred_len=HORIZON,
        lat_size=lat_size,
        lon_size=lon_size,
        active_uvst=ACTIVE_UVST,
        use_phase_warp=use_phase_warp,
        hidden_dims=HIDDEN_DIMS,
        filter_size=FILTER_SIZE,
    ).to(device)
    model.load_state_dict(torch.load(str(weight_path), map_location=device))
    model.eval()
    return model


def collect_predictions(test_loader, y_mean: float, y_std: float, weight_paths: dict[str, Path], lat_size: int, lon_size: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {
        "Raw": make_model(False, weight_paths["Raw"], device, lat_size, lon_size),
        "PhaseWarp": make_model(True, weight_paths["PhaseWarp"], device, lat_size, lon_size),
    }
    preds = {name: [] for name in models}
    with torch.no_grad():
        for xb, phaseb, _ in test_loader:
            xb = xb.to(device)
            phaseb = phaseb.to(device)
            for name, model in models.items():
                pred = model(xb, phaseb).detach().cpu().numpy().astype(np.float32)
                preds[name].append(pred * (y_std + 1e-6) + y_mean)
    return {name: np.concatenate(values, axis=0).astype(np.float32) for name, values in preds.items()}


def build_embeddings(x: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, list[str]]:
    bands = {
        "south": lat < -30.0,
        "equator": (lat >= -30.0) & (lat <= 30.0),
        "north": lat > 30.0,
    }
    channel_names = ("O3",) + ACTIVE_UVST
    parts = []
    names = []
    for channel_idx, channel_name in enumerate(channel_names):
        channel = x[:, :, channel_idx, :, :]
        parts.append(channel.mean(axis=(1, 2, 3)))
        names.append(f"{channel_name}_hist_global_mean")
        parts.append(channel.std(axis=(1, 2, 3)))
        names.append(f"{channel_name}_hist_global_std")
        for band_name, mask in bands.items():
            if np.any(mask):
                parts.append(channel[:, :, mask, :].mean(axis=(1, 2, 3)))
            else:
                parts.append(np.zeros(channel.shape[0], dtype=np.float32))
            names.append(f"{channel_name}_hist_{band_name}_mean")
    last_o3 = x[:, -1, 0, :, :]
    parts.append(last_o3.mean(axis=(1, 2)))
    names.append("O3_last_global_mean")
    parts.append(last_o3.std(axis=(1, 2)))
    names.append("O3_last_global_std")
    embedding = np.stack(parts, axis=1).astype(np.float32)
    return ((embedding - embedding.mean(axis=0, keepdims=True)) / (embedding.std(axis=0, keepdims=True) + 1e-6)).astype(np.float32), names


def pairwise_euclidean(embedding: np.ndarray) -> np.ndarray:
    norms = np.sum(embedding * embedding, axis=1, keepdims=True)
    dist_sq = norms + norms.T - 2.0 * (embedding @ embedding.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    return np.sqrt(dist_sq, dtype=np.float32)


def select_pairs(embedding: np.ndarray, target_phase: np.ndarray):
    distances = pairwise_euclidean(embedding)
    upper_i, upper_j = np.triu_indices(len(embedding), k=1)
    upper_dist = distances[upper_i, upper_j]
    threshold = float(np.percentile(upper_dist, DISTANCE_PERCENTILE))
    phase_gap = circular_distance_degrees(target_phase[upper_i], target_phase[upper_j])
    mask = (upper_dist <= threshold) & (phase_gap > MIN_PHASE_GAP_DEGREES)
    pairs = np.stack([upper_i[mask], upper_j[mask]], axis=1).astype(np.int64)
    pair_distances = upper_dist[mask].astype(np.float32)
    info = {
        "method": "global_lowest_percentile",
        "input_distance_percentile": DISTANCE_PERCENTILE,
        "input_distance_threshold": threshold,
        "min_phase_gap_degrees": MIN_PHASE_GAP_DEGREES,
        "pairs_before_cap": int(len(pairs)),
    }

    if len(pairs) == 0:
        for top_k in TOP_K_FALLBACKS:
            top_k = min(top_k, len(embedding) - 1)
            dist_for_nn = distances.copy()
            np.fill_diagonal(dist_for_nn, np.inf)
            nearest = np.argpartition(dist_for_nn, kth=top_k - 1, axis=1)[:, :top_k]
            row_idx = np.repeat(np.arange(len(embedding), dtype=np.int64), top_k)
            col_idx = nearest.reshape(-1).astype(np.int64)
            candidate_pairs = np.stack([np.minimum(row_idx, col_idx), np.maximum(row_idx, col_idx)], axis=1)
            candidate_pairs = np.unique(candidate_pairs[candidate_pairs[:, 0] != candidate_pairs[:, 1]], axis=0)
            candidate_gap = circular_distance_degrees(target_phase[candidate_pairs[:, 0]], target_phase[candidate_pairs[:, 1]])
            candidate_mask = candidate_gap > MIN_PHASE_GAP_DEGREES
            if np.any(candidate_mask):
                pairs = candidate_pairs[candidate_mask].astype(np.int64)
                pair_distances = distances[pairs[:, 0], pairs[:, 1]].astype(np.float32)
                info.update({"method": "per_sample_top_k_nearest", "actual_top_k": int(top_k), "pairs_before_cap": int(len(pairs))})
                break

    if len(pairs) > MAX_PAIRS:
        rng = np.random.default_rng(SEED)
        keep = np.sort(rng.choice(len(pairs), size=MAX_PAIRS, replace=False))
        pairs = pairs[keep]
        pair_distances = pair_distances[keep]
        info["was_capped"] = 1
    else:
        info["was_capped"] = 0
    info["selected_pairs"] = int(len(pairs))
    return pairs, pair_distances, info


def pair_rmse(values: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    flat = values.reshape(values.shape[0], -1).astype(np.float32, copy=False)
    out = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), PAIR_METRIC_CHUNK):
        end = min(start + PAIR_METRIC_CHUNK, len(pairs))
        diff = flat[pairs[start:end, 0]] - flat[pairs[start:end, 1]]
        out[start:end] = np.sqrt(np.mean(diff * diff, axis=1), dtype=np.float32)
    return out


def stat_block(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(values)), "median": float(np.median(values))}


def rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def mae(values: np.ndarray) -> float:
    return float(np.mean(np.abs(values)))


def overall_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    flat_true = y_true.reshape(-1).astype(np.float64)
    flat_pred = y_pred.reshape(-1).astype(np.float64)
    ss_res = float(np.sum((flat_true - flat_pred) ** 2))
    ss_tot = float(np.sum((flat_true - float(np.mean(flat_true))) ** 2))
    return {
        "rmse": rmse(err),
        "mae": mae(err),
        "r2": 1.0 - ss_res / (ss_tot + 1e-12),
    }


def write_csv(path: Path, rows: list[dict[str, int | float | str]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_pair_rows(pairs, input_distances, test_starts, time_iso, target_phase_center, target_phase_avg, true_distance, raw_distance, phase_distance):
    phase_gap_center = circular_distance_degrees(target_phase_center[pairs[:, 0]], target_phase_center[pairs[:, 1]])
    phase_gap_avg = circular_distance_degrees(target_phase_avg[pairs[:, 0]], target_phase_avg[pairs[:, 1]])
    raw_ratio = raw_distance / np.maximum(true_distance, 1e-12)
    phase_ratio = phase_distance / np.maximum(true_distance, 1e-12)
    raw_abs_gap = np.abs(raw_distance - true_distance)
    phase_abs_gap = np.abs(phase_distance - true_distance)
    rows = []
    for pair_idx, (sample_i, sample_j) in enumerate(pairs):
        rows.append(
            {
                "pair_id": pair_idx,
                "sample_i": int(sample_i),
                "sample_j": int(sample_j),
                "start_i": int(test_starts[sample_i]),
                "start_j": int(test_starts[sample_j]),
                "time_i": str(time_iso[test_starts[sample_i]]),
                "time_j": str(time_iso[test_starts[sample_j]]),
                "input_embedding_distance": float(input_distances[pair_idx]),
                "target_phase_center_i": float(target_phase_center[sample_i]),
                "target_phase_center_j": float(target_phase_center[sample_j]),
                "target_phase_avg_i": float(target_phase_avg[sample_i]),
                "target_phase_avg_j": float(target_phase_avg[sample_j]),
                "phase_gap_center": float(phase_gap_center[pair_idx]),
                "phase_gap_avg": float(phase_gap_avg[pair_idx]),
                "true_future_distance": float(true_distance[pair_idx]),
                "raw_pred_distance": float(raw_distance[pair_idx]),
                "phase_pred_distance": float(phase_distance[pair_idx]),
                "raw_branch_separation_ratio": float(raw_ratio[pair_idx]),
                "phase_branch_separation_ratio": float(phase_ratio[pair_idx]),
                "raw_abs_gap": float(raw_abs_gap[pair_idx]),
                "phase_abs_gap": float(phase_abs_gap[pair_idx]),
                "phase_abs_gap_lt_raw": int(phase_abs_gap[pair_idx] < raw_abs_gap[pair_idx]),
            }
        )
    arrays = {
        "phase_gap_center": phase_gap_center.astype(np.float32),
        "phase_gap_avg": phase_gap_avg.astype(np.float32),
        "raw_ratio": raw_ratio.astype(np.float32),
        "phase_ratio": phase_ratio.astype(np.float32),
        "raw_abs_gap": raw_abs_gap.astype(np.float32),
        "phase_abs_gap": phase_abs_gap.astype(np.float32),
    }
    return rows, arrays


def binned_by_phase_gap(input_distances, phase_gap, true_distance, raw_distance, phase_distance, raw_ratio, phase_ratio, raw_abs_gap, phase_abs_gap):
    rows = []
    for low, high in ((90.0, 120.0), (120.0, 150.0), (150.0, 180.0001)):
        mask = (phase_gap > low) & (phase_gap <= high)
        if not np.any(mask):
            continue
        rows.append(
            {
                "phase_gap_bin": f"{int(low)}-{int(round(high if high <= 180 else 180))}",
                "n_pairs": int(mask.sum()),
                "mean_input_distance": float(np.mean(input_distances[mask])),
                "mean_phase_gap": float(np.mean(phase_gap[mask])),
                "mean_true_future_distance": float(np.mean(true_distance[mask])),
                "median_true_future_distance": float(np.median(true_distance[mask])),
                "mean_raw_pred_distance": float(np.mean(raw_distance[mask])),
                "median_raw_pred_distance": float(np.median(raw_distance[mask])),
                "mean_phase_pred_distance": float(np.mean(phase_distance[mask])),
                "median_phase_pred_distance": float(np.median(phase_distance[mask])),
                "mean_raw_branch_separation_ratio": float(np.mean(raw_ratio[mask])),
                "median_raw_branch_separation_ratio": float(np.median(raw_ratio[mask])),
                "mean_phase_branch_separation_ratio": float(np.mean(phase_ratio[mask])),
                "median_phase_branch_separation_ratio": float(np.median(phase_ratio[mask])),
                "mean_raw_abs_gap": float(np.mean(raw_abs_gap[mask])),
                "median_raw_abs_gap": float(np.median(raw_abs_gap[mask])),
                "mean_phase_abs_gap": float(np.mean(phase_abs_gap[mask])),
                "median_phase_abs_gap": float(np.median(phase_abs_gap[mask])),
                "phase_better_fraction": float(np.mean(phase_abs_gap[mask] < raw_abs_gap[mask])),
            }
        )
    return rows


def phase_coverage(values: np.ndarray) -> dict[str, int | float]:
    distances = circular_distance_degrees(values[:, None], values[None, :])
    upper = distances[np.triu_indices(len(values), k=1)]
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "max_circular_pair_gap": float(np.max(upper)),
        "pairs_gt_90": int(np.sum(upper > MIN_PHASE_GAP_DEGREES)),
        "p95_circular_pair_gap": float(np.percentile(upper, 95.0)),
        "p99_circular_pair_gap": float(np.percentile(upper, 99.0)),
    }


def interpretation(summary: dict[str, object]) -> str:
    raw_ratio = summary["raw_branch_separation_ratio"]["mean"]  # type: ignore[index]
    phase_ratio = summary["phase_branch_separation_ratio"]["mean"]  # type: ignore[index]
    raw_gap = summary["raw_abs_gap"]["mean"]  # type: ignore[index]
    phase_gap = summary["phase_abs_gap"]["mean"]  # type: ignore[index]
    phase_better = summary["phase_better_fraction"]  # type: ignore[index]
    if phase_ratio > raw_ratio and phase_gap < raw_gap and phase_better > 0.5:
        return (
            "Supports the season-conflict mechanism: PhaseWarp separates different-season futures "
            "closer to the true O3 branch distance than Raw for most selected MERRA-2 pairs."
        )
    return (
        "Does not clearly support the season-conflict mechanism under this first-year/train second-year/test "
        "MERRA-2 diagnostic."
    )


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    prepared = ensure_full_prepared()
    dataset = merra.load_prepared_npz(str(prepared))
    years = sorted(set(str(item)[:4] for item in dataset["time_iso"]))
    if len(years) < 2:
        raise ValueError(f"Need at least two years in MERRA data, found {years}")
    train_year, test_year = years[0], years[1]
    out_dir = fresh_output_dir(train_year, test_year)

    print(f"Output directory: {out_dir}")
    print(f"Prepared input: {prepared}")
    print(f"Year split: train={train_year}, test={test_year}")
    print(f"Data time range: {dataset['time_iso'][0]} -> {dataset['time_iso'][-1]}")
    print(f"Data shape: {dataset['y_raw'].shape}")

    loaders = build_year_dataloaders(dataset, train_year, test_year)
    lat_size, lon_size = dataset["y_raw"].shape[1], dataset["y_raw"].shape[2]
    subset_tag = f"merra2_{compare.build_subset_tag(ACTIVE_UVST)}_h{HORIZON}_y{train_year}_train_y{test_year}_test"
    weight_paths = train_models(out_dir, loaders, lat_size, lon_size, subset_tag)

    test_loader = loaders["test_loader"]
    x_test, _, y_test_scaled = test_loader.dataset.tensors
    x_test_np = x_test.numpy().astype(np.float32)
    y_true = (y_test_scaled.numpy().astype(np.float32) * (loaders["y_std"] + 1e-6) + loaders["y_mean"]).astype(np.float32)
    test_starts = loaders["test_starts"]
    time_iso = np.asarray(dataset["time_iso"]).astype(str)
    phase = np.asarray(dataset["phase"], dtype=np.float32)
    target_time_idx = test_starts[:, None] + WINDOW + np.arange(HORIZON, dtype=np.int64)[None, :]
    target_phase_seq = np.mod(phase[target_time_idx], 360.0).astype(np.float32)
    target_phase_center = target_phase_seq[:, HORIZON // 2]
    target_phase_avg = circular_mean_degrees(target_phase_seq, axis=1).astype(np.float32)

    print("Collecting second-year test predictions...")
    preds = collect_predictions(test_loader, loaders["y_mean"], loaders["y_std"], weight_paths, lat_size, lon_size)

    print("Selecting similar-input / different-season pairs...")
    embedding, embedding_names = build_embeddings(x_test_np, np.asarray(dataset["lat"], dtype=np.float32))
    pairs, input_distances, selection_info = select_pairs(embedding, target_phase_center)
    if len(pairs) == 0:
        raise RuntimeError("No MERRA-2 pairs matched the input-similarity and >90 degree phase-gap criteria.")

    print(f"Selected {len(pairs)} pairs; computing branch distances...")
    true_distance = pair_rmse(y_true, pairs)
    raw_distance = pair_rmse(preds["Raw"], pairs)
    phase_distance = pair_rmse(preds["PhaseWarp"], pairs)
    pair_rows, arrays = make_pair_rows(
        pairs,
        input_distances,
        test_starts,
        time_iso,
        target_phase_center,
        target_phase_avg,
        true_distance,
        raw_distance,
        phase_distance,
    )
    write_csv(out_dir / "pair_metrics.csv", pair_rows, PAIR_METRIC_FIELDNAMES)
    binned_rows = binned_by_phase_gap(
        input_distances,
        arrays["phase_gap_center"],
        true_distance,
        raw_distance,
        phase_distance,
        arrays["raw_ratio"],
        arrays["phase_ratio"],
        arrays["raw_abs_gap"],
        arrays["phase_abs_gap"],
    )
    write_csv(out_dir / "binned_by_phase_gap.csv", binned_rows, BINNED_FIELDNAMES)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "ok",
        "prepared": str(prepared),
        "model_source_dir": str(MERRA_MODEL_DIR),
        "train_year": train_year,
        "test_year": test_year,
        "active_uvst": list(ACTIVE_UVST),
        "input_keys": list(loaders["input_keys"]),
        "window": WINDOW,
        "horizon": HORIZON,
        "hidden_dims": HIDDEN_DIMS,
        "filter_size": FILTER_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "seed": SEED,
        "time_range": {"first": str(dataset["time_iso"][0]), "last": str(dataset["time_iso"][-1])},
        "grid": {"lat": int(lat_size), "lon": int(lon_size)},
        "train_samples_total": int(len(loaders["train_starts"])),
        "train_fit_samples": int(len(loaders["fit_starts"])),
        "train_validation_samples": int(len(loaders["val_starts"])),
        "test_samples": int(len(test_starts)),
        "raw_weight": str(weight_paths["Raw"]),
        "phasewarp_weight": str(weight_paths["PhaseWarp"]),
        "second_year_metrics": {
            "Raw": overall_metrics(y_true, preds["Raw"]),
            "PhaseWarp": overall_metrics(y_true, preds["PhaseWarp"]),
        },
        "embedding_features": embedding_names,
        "pair_selection": {
            **selection_info,
            "phase_gap_basis": "target horizon center step",
            "max_pairs": MAX_PAIRS,
        },
        "target_phase_center_coverage": phase_coverage(target_phase_center),
        "target_phase_avg_coverage": phase_coverage(target_phase_avg),
        "n_pairs": int(len(pairs)),
        "mean_input_distance": float(np.mean(input_distances)),
        "mean_phase_gap": float(np.mean(arrays["phase_gap_center"])),
        "true_future_distance": stat_block(true_distance),
        "raw_pred_distance": stat_block(raw_distance),
        "phase_pred_distance": stat_block(phase_distance),
        "raw_branch_separation_ratio": stat_block(arrays["raw_ratio"]),
        "phase_branch_separation_ratio": stat_block(arrays["phase_ratio"]),
        "raw_abs_gap": stat_block(arrays["raw_abs_gap"]),
        "phase_abs_gap": stat_block(arrays["phase_abs_gap"]),
        "phase_better_fraction": float(np.mean(arrays["phase_abs_gap"] < arrays["raw_abs_gap"])),
    }
    summary["interpretation"] = interpretation(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {out_dir / 'summary.json'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
