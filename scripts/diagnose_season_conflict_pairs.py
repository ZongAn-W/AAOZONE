"""Season-conflict pair diagnostics for the Mars horizon=7 PhaseWarp run.

This script tests whether PhaseWarp preserves future O3 branch separation for
test samples that look similar in raw O3+UVST history but have very different
target-season phases.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


ROOT = Path(r"E:\AAOzone")
RUN_DIR = ROOT / "experiments" / "phase_conditioned_amp_mars_20260510_155457_full_horizon7_15ep"
RAW_PATH = RUN_DIR / "results" / "predrnnv2_raw_o3_uvst.pth"
PHASE_PATH = RUN_DIR / "results" / "predrnnv2_phasewarp_o3_uvst.pth"

ACTIVE_UVST = ("U", "V", "S", "T")
WINDOW = 3
HORIZON = 7
BATCH_SIZE = 4
HIDDEN_DIMS = [32, 32]
FILTER_SIZE = 3
SEED = 42

DISTANCE_PERCENTILE = 5.0
MIN_LS_GAP_DEGREES = 90.0
MAX_PAIRS = 10000
PAIR_METRIC_CHUNK = 512
TOP_K_FALLBACKS = (10, 25, 50, 100, 200, 400)

PAIR_METRIC_FIELDNAMES = [
    "pair_id",
    "sample_i",
    "sample_j",
    "start_i",
    "start_j",
    "input_embedding_distance",
    "target_ls_center_i",
    "target_ls_center_j",
    "target_ls_avg_i",
    "target_ls_avg_j",
    "ls_gap_center",
    "ls_gap_avg",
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
    "ls_gap_bin",
    "n_pairs",
    "mean_input_distance",
    "mean_ls_gap",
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


def find_model_dir() -> Path:
    candidates = [ROOT / "models" / "训练模型"]
    candidates.extend(path for path in (ROOT / "models").glob("*") if path.is_dir())
    for candidate in candidates:
        if (candidate / "predrnnv2_phasewarp_compare.py").exists():
            return candidate
    raise FileNotFoundError("Could not locate predrnnv2_phasewarp_compare.py under E:\\AAOzone\\models")


MODEL_DIR = find_model_dir()
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import predrnnv2_phasewarp_compare as mars  # noqa: E402


def fresh_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "experiments" / f"season_conflict_pair_diagnostics_{stamp}_mars_h7"
    counter = 1
    while out_dir.exists():
        out_dir = ROOT / "experiments" / f"season_conflict_pair_diagnostics_{stamp}_mars_h7_{counter:02d}"
        counter += 1
    out_dir.mkdir(parents=True)
    return out_dir


def circular_mean_degrees(values: np.ndarray, axis: int = -1) -> np.ndarray:
    radians = np.deg2rad(np.mod(values, 360.0))
    sin_mean = np.mean(np.sin(radians), axis=axis)
    cos_mean = np.mean(np.cos(radians), axis=axis)
    return np.mod(np.rad2deg(np.arctan2(sin_mean, cos_mean)), 360.0)


def circular_distance_degrees(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.abs(np.mod(a, 360.0) - np.mod(b, 360.0))
    return np.minimum(diff, 360.0 - diff)


def ls_gap_summary(values: np.ndarray) -> dict[str, int | float]:
    distances = circular_distance_degrees(values[:, None], values[None, :])
    upper = distances[np.triu_indices(len(values), k=1)]
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "linear_span": float(np.max(values) - np.min(values)),
        "max_circular_pair_gap": float(np.max(upper)),
        "pairs_gt_90": int(np.sum(upper > MIN_LS_GAP_DEGREES)),
        "p95_circular_pair_gap": float(np.percentile(upper, 95.0)),
        "p99_circular_pair_gap": float(np.percentile(upper, 99.0)),
    }


def build_embeddings(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build low-dimensional embeddings from scaled history inputs.

    Input shape: [N, window, channels, lat, lon].
    The embedding deliberately excludes Ls so that pair selection is driven by
    O3+UVST history similarity rather than explicit seasonal phase.
    """

    lat_size = x.shape[3]
    lat = np.linspace(-90.0, 90.0, lat_size, dtype=np.float32)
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
            parts.append(channel[:, :, mask, :].mean(axis=(1, 2, 3)))
            names.append(f"{channel_name}_hist_{band_name}_mean")

    last_o3 = x[:, -1, 0, :, :]
    parts.append(last_o3.mean(axis=(1, 2)))
    names.append("O3_last_global_mean")
    parts.append(last_o3.std(axis=(1, 2)))
    names.append("O3_last_global_std")

    embedding = np.stack(parts, axis=1).astype(np.float32)
    mean = embedding.mean(axis=0, keepdims=True)
    std = embedding.std(axis=0, keepdims=True)
    embedding_z = (embedding - mean) / (std + 1e-6)
    return embedding_z.astype(np.float32), names


def pairwise_euclidean(embedding: np.ndarray) -> np.ndarray:
    norms = np.sum(embedding * embedding, axis=1, keepdims=True)
    dist_sq = norms + norms.T - 2.0 * (embedding @ embedding.T)
    np.maximum(dist_sq, 0.0, out=dist_sq)
    return np.sqrt(dist_sq, dtype=np.float32)


def select_pairs(embedding: np.ndarray, target_ls: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int | float | str]]:
    distances = pairwise_euclidean(embedding)
    upper_i, upper_j = np.triu_indices(len(embedding), k=1)
    upper_dist = distances[upper_i, upper_j]
    threshold = float(np.percentile(upper_dist, DISTANCE_PERCENTILE))
    ls_gap = circular_distance_degrees(target_ls[upper_i], target_ls[upper_j])
    mask = (upper_dist <= threshold) & (ls_gap > MIN_LS_GAP_DEGREES)

    pairs = np.stack([upper_i[mask], upper_j[mask]], axis=1).astype(np.int64)
    pair_distances = upper_dist[mask].astype(np.float32)
    info: dict[str, int | float | str] = {
        "method": "global_lowest_percentile",
        "input_distance_percentile": DISTANCE_PERCENTILE,
        "input_distance_threshold": threshold,
        "min_ls_gap_degrees": MIN_LS_GAP_DEGREES,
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
            candidate_gap = circular_distance_degrees(target_ls[candidate_pairs[:, 0]], target_ls[candidate_pairs[:, 1]])
            candidate_mask = candidate_gap > MIN_LS_GAP_DEGREES
            if np.any(candidate_mask):
                pairs = candidate_pairs[candidate_mask].astype(np.int64)
                pair_distances = distances[pairs[:, 0], pairs[:, 1]].astype(np.float32)
                info.update(
                    {
                        "method": "per_sample_top_k_nearest",
                        "actual_top_k": int(top_k),
                        "pairs_before_cap": int(len(pairs)),
                    }
                )
                break

    if len(pairs) == 0:
        conflict_mask = ls_gap > MIN_LS_GAP_DEGREES
        if np.any(conflict_mask):
            conflict_pairs = np.stack([upper_i[conflict_mask], upper_j[conflict_mask]], axis=1).astype(np.int64)
            conflict_dist = upper_dist[conflict_mask].astype(np.float32)
            order = np.argsort(conflict_dist)
            pairs = conflict_pairs[order]
            pair_distances = conflict_dist[order]
            info.update(
                {
                    "method": "closest_pairs_among_all_ls_conflicts",
                    "pairs_before_cap": int(len(pairs)),
                }
            )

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


def make_model(
    *,
    use_phase_warp: bool,
    weight_path: Path,
    device: torch.device,
    lat_size: int,
    lon_size: int,
) -> torch.nn.Module:
    model = mars.PredRNNv2Forecaster(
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


def collect_predictions(
    test_loader: torch.utils.data.DataLoader,
    y_mean: float,
    y_std: float,
    lat_size: int,
    lon_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    raw_model = make_model(
        use_phase_warp=False,
        weight_path=RAW_PATH,
        device=device,
        lat_size=lat_size,
        lon_size=lon_size,
    )
    phase_model = make_model(
        use_phase_warp=True,
        weight_path=PHASE_PATH,
        device=device,
        lat_size=lat_size,
        lon_size=lon_size,
    )

    raw_preds = []
    phase_preds = []
    with torch.no_grad():
        for xb, lsb, _ in test_loader:
            xb = xb.to(device)
            lsb = lsb.to(device)
            raw = raw_model(xb, lsb).detach().cpu().numpy().astype(np.float32)
            phase = phase_model(xb, lsb).detach().cpu().numpy().astype(np.float32)
            raw_preds.append(raw * (y_std + 1e-6) + y_mean)
            phase_preds.append(phase * (y_std + 1e-6) + y_mean)

    return (
        np.concatenate(raw_preds, axis=0).astype(np.float32),
        np.concatenate(phase_preds, axis=0).astype(np.float32),
    )


def pair_rmse(values: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    flat = values.reshape(values.shape[0], -1).astype(np.float32, copy=False)
    out = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), PAIR_METRIC_CHUNK):
        end = min(start + PAIR_METRIC_CHUNK, len(pairs))
        i = pairs[start:end, 0]
        j = pairs[start:end, 1]
        diff = flat[i] - flat[j]
        out[start:end] = np.sqrt(np.mean(diff * diff, axis=1), dtype=np.float32)
    return out


def stat_block(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
    }


def empty_stat_block() -> dict[str, None]:
    return {"mean": None, "median": None}


def write_pair_metrics(
    path: Path,
    rows: list[dict[str, int | float]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_METRIC_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_binned_by_ls_gap(path: Path, rows: list[dict[str, int | float | str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BINNED_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def make_pair_rows(
    pairs: np.ndarray,
    input_distances: np.ndarray,
    test_starts: np.ndarray,
    target_ls_center: np.ndarray,
    target_ls_avg: np.ndarray,
    true_distance: np.ndarray,
    raw_distance: np.ndarray,
    phase_distance: np.ndarray,
) -> tuple[list[dict[str, int | float]], dict[str, np.ndarray]]:
    ls_gap_center = circular_distance_degrees(target_ls_center[pairs[:, 0]], target_ls_center[pairs[:, 1]])
    ls_gap_avg = circular_distance_degrees(target_ls_avg[pairs[:, 0]], target_ls_avg[pairs[:, 1]])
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
                "input_embedding_distance": float(input_distances[pair_idx]),
                "target_ls_center_i": float(target_ls_center[sample_i]),
                "target_ls_center_j": float(target_ls_center[sample_j]),
                "target_ls_avg_i": float(target_ls_avg[sample_i]),
                "target_ls_avg_j": float(target_ls_avg[sample_j]),
                "ls_gap_center": float(ls_gap_center[pair_idx]),
                "ls_gap_avg": float(ls_gap_avg[pair_idx]),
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
        "ls_gap_center": ls_gap_center.astype(np.float32),
        "ls_gap_avg": ls_gap_avg.astype(np.float32),
        "raw_ratio": raw_ratio.astype(np.float32),
        "phase_ratio": phase_ratio.astype(np.float32),
        "raw_abs_gap": raw_abs_gap.astype(np.float32),
        "phase_abs_gap": phase_abs_gap.astype(np.float32),
    }
    return rows, arrays


def binned_by_ls_gap(
    input_distances: np.ndarray,
    ls_gap: np.ndarray,
    true_distance: np.ndarray,
    raw_distance: np.ndarray,
    phase_distance: np.ndarray,
    raw_ratio: np.ndarray,
    phase_ratio: np.ndarray,
    raw_abs_gap: np.ndarray,
    phase_abs_gap: np.ndarray,
) -> list[dict[str, int | float | str]]:
    rows = []
    bins = [(90.0, 120.0), (120.0, 150.0), (150.0, 180.0001)]
    for low, high in bins:
        mask = (ls_gap > low) & (ls_gap <= high)
        if not np.any(mask):
            continue
        rows.append(
            {
                "ls_gap_bin": f"{int(low)}-{int(round(high if high <= 180 else 180))}",
                "n_pairs": int(mask.sum()),
                "mean_input_distance": float(np.mean(input_distances[mask])),
                "mean_ls_gap": float(np.mean(ls_gap[mask])),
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


def interpretation(summary: dict[str, object]) -> str:
    if summary.get("status") == "not_testable_no_ls_gap_pairs":
        return (
            "Experiment A is not testable on this Mars test split with the requested >90 degree Ls-gap "
            "criterion: no test-sample pairs meet the seasonal-separation requirement."
        )
    raw_ratio = summary["raw_branch_separation_ratio"]["mean"]  # type: ignore[index]
    phase_ratio = summary["phase_branch_separation_ratio"]["mean"]  # type: ignore[index]
    phase_better = summary["phase_better_fraction"]  # type: ignore[index]
    phase_gap = summary["phase_abs_gap"]["mean"]  # type: ignore[index]
    raw_gap = summary["raw_abs_gap"]["mean"]  # type: ignore[index]
    if phase_ratio > raw_ratio and phase_better > 0.5 and phase_gap < raw_gap:
        return (
            "Supports the season-conflict mechanism: Raw compresses the future branch separation "
            "more strongly, while PhaseWarp is closer to the true future O3 split for most selected pairs."
        )
    return (
        "Does not clearly support the season-conflict mechanism under this diagnostic: PhaseWarp is not "
        "consistently closer to the true future O3 branch separation than Raw."
    )


def write_not_testable_summary(
    out_dir: Path,
    input_keys: tuple[str, ...],
    x_test_count: int,
    embedding_names: list[str],
    selection_info: dict[str, int | float | str],
    target_ls_center: np.ndarray,
    target_ls_avg: np.ndarray,
) -> None:
    write_pair_metrics(out_dir / "pair_metrics.csv", [])
    write_binned_by_ls_gap(out_dir / "binned_by_ls_gap.csv", [])

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "not_testable_no_ls_gap_pairs",
        "source_experiment": str(RUN_DIR),
        "raw_weight": str(RAW_PATH),
        "phasewarp_weight": str(PHASE_PATH),
        "model_source_dir": str(MODEL_DIR),
        "active_uvst": list(ACTIVE_UVST),
        "input_keys": list(input_keys),
        "window": WINDOW,
        "horizon": HORIZON,
        "hidden_dims": HIDDEN_DIMS,
        "filter_size": FILTER_SIZE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "test_samples": int(x_test_count),
        "embedding_features": embedding_names,
        "pair_selection": {
            **selection_info,
            "ls_gap_basis": "target horizon center step",
            "max_pairs": MAX_PAIRS,
        },
        "target_ls_center_coverage": ls_gap_summary(target_ls_center),
        "target_ls_avg_coverage": ls_gap_summary(target_ls_avg),
        "n_pairs": 0,
        "mean_input_distance": None,
        "mean_ls_gap": None,
        "true_future_distance": empty_stat_block(),
        "raw_pred_distance": empty_stat_block(),
        "phase_pred_distance": empty_stat_block(),
        "raw_branch_separation_ratio": empty_stat_block(),
        "phase_branch_separation_ratio": empty_stat_block(),
        "raw_abs_gap": empty_stat_block(),
        "phase_abs_gap": empty_stat_block(),
        "phase_better_fraction": None,
    }
    summary["interpretation"] = interpretation(summary)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved empty pair metrics: {out_dir / 'pair_metrics.csv'}")
    print(f"Saved empty Ls-gap bins: {out_dir / 'binned_by_ls_gap.csv'}")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    for path in (RAW_PATH, PHASE_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    out_dir = fresh_output_dir()
    print(f"Output directory: {out_dir}")
    print(f"Model source directory: {MODEL_DIR}")

    print("Loading Mars aligned cube through the original pipeline...")
    feature_cubes, y_raw, ls_raw = mars.load_aligned_cube(str(ROOT))
    lat_size, lon_size = y_raw.shape[1], y_raw.shape[2]

    print("Rebuilding train/test tensors with the original scaling and split...")
    train_loader, test_loader, y_mean, y_std, input_keys = mars.build_grid_dataloaders(
        feature_cubes=feature_cubes,
        y_raw=y_raw,
        ls_raw=ls_raw,
        active_uvst=ACTIVE_UVST,
        window=WINDOW,
        horizon=HORIZON,
        batch_size=BATCH_SIZE,
    )
    del train_loader

    x_test, ls_hist_test, y_test_scaled = test_loader.dataset.tensors
    x_test_np = x_test.numpy().astype(np.float32)
    y_true = (y_test_scaled.numpy().astype(np.float32) * (y_std + 1e-6) + y_mean).astype(np.float32)

    sample_count = y_raw.shape[0] - WINDOW - HORIZON + 1
    split_time_idx = int(0.8 * y_raw.shape[0])
    split_sample_idx = max(0, min(split_time_idx - WINDOW - HORIZON + 1, sample_count))
    test_starts = np.arange(sample_count, dtype=np.int64)[split_sample_idx:]
    target_time_idx = test_starts[:, None] + WINDOW + np.arange(HORIZON, dtype=np.int64)[None, :]
    target_ls_seq = np.mod(ls_raw[target_time_idx], 360.0).astype(np.float32)
    target_ls_center = target_ls_seq[:, HORIZON // 2]
    target_ls_avg = circular_mean_degrees(target_ls_seq, axis=1).astype(np.float32)

    if len(test_starts) != x_test_np.shape[0]:
        raise RuntimeError("Reconstructed test starts do not match test tensor count.")

    print("Generating Raw and PhaseWarp predictions...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Prediction device: {device}")
    y_raw_pred, y_phase_pred = collect_predictions(
        test_loader=test_loader,
        y_mean=y_mean,
        y_std=y_std,
        lat_size=lat_size,
        lon_size=lon_size,
        device=device,
    )

    print("Building input embeddings and selecting season-conflict nearest pairs...")
    embedding, embedding_names = build_embeddings(x_test_np)
    pairs, input_distances, selection_info = select_pairs(embedding, target_ls_center)
    if len(pairs) == 0:
        print("No pairs matched the requested >90 degree target-Ls criterion; writing a not-testable diagnostic bundle.")
        write_not_testable_summary(
            out_dir=out_dir,
            input_keys=input_keys,
            x_test_count=x_test_np.shape[0],
            embedding_names=embedding_names,
            selection_info=selection_info,
            target_ls_center=target_ls_center,
            target_ls_avg=target_ls_avg,
        )
        return

    print(f"Selected {len(pairs)} pairs; computing branch distances...")
    true_distance = pair_rmse(y_true, pairs)
    raw_distance = pair_rmse(y_raw_pred, pairs)
    phase_distance = pair_rmse(y_phase_pred, pairs)

    pair_rows, arrays = make_pair_rows(
        pairs=pairs,
        input_distances=input_distances,
        test_starts=test_starts,
        target_ls_center=target_ls_center,
        target_ls_avg=target_ls_avg,
        true_distance=true_distance,
        raw_distance=raw_distance,
        phase_distance=phase_distance,
    )

    pair_metrics_path = out_dir / "pair_metrics.csv"
    write_pair_metrics(pair_metrics_path, pair_rows)
    print(f"Saved pair metrics: {pair_metrics_path}")

    binned_rows = binned_by_ls_gap(
        input_distances=input_distances,
        ls_gap=arrays["ls_gap_center"],
        true_distance=true_distance,
        raw_distance=raw_distance,
        phase_distance=phase_distance,
        raw_ratio=arrays["raw_ratio"],
        phase_ratio=arrays["phase_ratio"],
        raw_abs_gap=arrays["raw_abs_gap"],
        phase_abs_gap=arrays["phase_abs_gap"],
    )
    binned_path = out_dir / "binned_by_ls_gap.csv"
    write_binned_by_ls_gap(binned_path, binned_rows)
    print(f"Saved Ls-gap bins: {binned_path}")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_experiment": str(RUN_DIR),
        "raw_weight": str(RAW_PATH),
        "phasewarp_weight": str(PHASE_PATH),
        "model_source_dir": str(MODEL_DIR),
        "active_uvst": list(ACTIVE_UVST),
        "input_keys": list(input_keys),
        "window": WINDOW,
        "horizon": HORIZON,
        "hidden_dims": HIDDEN_DIMS,
        "filter_size": FILTER_SIZE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "test_samples": int(x_test_np.shape[0]),
        "embedding_features": embedding_names,
        "pair_selection": {
            **selection_info,
            "ls_gap_basis": "target horizon center step",
            "max_pairs": MAX_PAIRS,
        },
        "target_ls_center_coverage": ls_gap_summary(target_ls_center),
        "target_ls_avg_coverage": ls_gap_summary(target_ls_avg),
        "n_pairs": int(len(pairs)),
        "mean_input_distance": float(np.mean(input_distances)),
        "mean_ls_gap": float(np.mean(arrays["ls_gap_center"])),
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

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary: {summary_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
