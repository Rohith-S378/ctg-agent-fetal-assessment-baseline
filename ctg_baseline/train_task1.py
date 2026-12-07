from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile

from .config import FHR_MAX, FHR_MIN, TASK1_CONFIG, TASK1_MIN_COVERAGE
from .io import load_fetal_fhr, read_manifest, resolve_path
from .models import build_task1_model
from .tools import Task1Tool


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def periodic_target(
    fhr_window: np.ndarray,
    config: dict[str, float | int] = TASK1_CONFIG,
    minimum_valid_fraction: float = 0.8,
) -> tuple[np.ndarray, float] | None:
    """Create a phase-independent periodic target from a short FHR reference."""
    fhr = np.asarray(fhr_window, dtype=np.float32).reshape(-1)
    sample_rate = int(config["fhr_sr"])
    duration = float(config["segment_duration"])
    time_bins = int(config["time_bins"])
    expected_points = int(round(duration * sample_rate))
    if fhr.size != expected_points:
        raise ValueError(f"Expected {expected_points} FHR points, got {fhr.size}")

    valid = np.isfinite(fhr) & (fhr >= FHR_MIN) & (fhr <= FHR_MAX)
    if float(valid.mean()) < minimum_valid_fraction:
        return None

    source_times = np.arange(fhr.size, dtype=np.float32) / sample_rate
    target_times = np.arange(time_bins, dtype=np.float32) * duration / time_bins
    fhr_dense = np.interp(target_times, source_times[valid], fhr[valid])
    target_bpm = float(np.mean(fhr[valid]))

    phase = np.cumsum(fhr_dense * (duration / time_bins) / 60.0)
    cycles = np.floor(phase).astype(np.int32)
    mask = np.zeros(time_bins, dtype=np.float32)
    mask[1:] = cycles[1:] > cycles[:-1]
    return mask, target_bpm


def _normalized_autocorrelation(values: torch.Tensor) -> torch.Tensor:
    centered = values - values.mean(dim=1, keepdim=True)
    fft = torch.fft.rfft(centered.float(), n=2 * centered.shape[1], dim=1)
    correlation = torch.fft.irfft(fft.abs().square(), n=2 * centered.shape[1], dim=1)
    correlation = correlation[:, : centered.shape[1]]
    return correlation / correlation[:, :1].clamp_min(1e-8)


def phase_invariant_rate_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    target_bpm: torch.Tensor,
    duration: float = float(TASK1_CONFIG["segment_duration"]),
    count_weight: float = 0.1,
    sparsity_weight: float = 0.1,
) -> torch.Tensor:
    """Match beat periodicity/count while encouraging thresholdable peaks."""
    probabilities = torch.sigmoid(logits.squeeze(-1))
    target_mask = target_mask.float()
    pred_ac = _normalized_autocorrelation(probabilities)
    target_ac = _normalized_autocorrelation(target_mask)

    min_lag = max(1, int(60.0 * probabilities.shape[1] / (FHR_MAX * duration)))
    max_lag = min(
        probabilities.shape[1] - 1,
        int(np.ceil(60.0 * probabilities.shape[1] / (FHR_MIN * duration))),
    )
    periodicity = F.mse_loss(pred_ac[:, min_lag : max_lag + 1], target_ac[:, min_lag : max_lag + 1])

    expected_beats = (target_bpm.float() * duration / 60.0).clamp_min(1.0)
    predicted_beats = probabilities.sum(dim=1)
    count = F.smooth_l1_loss(predicted_beats / expected_beats, torch.ones_like(expected_beats))
    sparsity = 1.0 - probabilities.square().sum(dim=1) / predicted_beats.clamp_min(1e-8)
    return periodicity + count_weight * count + sparsity_weight * sparsity.mean()


def split_records(
    rows: list[dict[str, object]], validation_fraction: float, seed: int
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if len(rows) < 2:
        raise ValueError("Task1 training requires at least two manifest records")
    order = np.random.default_rng(seed).permutation(len(rows))
    validation_count = min(len(rows) - 1, max(1, int(round(len(rows) * validation_fraction))))
    validation = [rows[int(i)] for i in order[:validation_count]]
    training = [rows[int(i)] for i in order[validation_count:]]
    return training, validation


def _decoded_window_metrics(
    signed_errors: list[float], attempted_windows: int
) -> dict[str, float | int | None]:
    if attempted_windows < 1:
        raise ValueError("attempted_windows must be positive")
    if not signed_errors:
        return {
            "mae_bpm": None,
            "rmse_bpm": None,
            "bias_bpm": None,
            "decoded_coverage": 0.0,
            "decoded_windows": 0,
        }

    errors = np.asarray(signed_errors, dtype=np.float64)
    return {
        "mae_bpm": float(np.mean(np.abs(errors))),
        "rmse_bpm": float(np.sqrt(np.mean(errors**2))),
        "bias_bpm": float(np.mean(errors)),
        "decoded_coverage": float(len(errors) / attempted_windows),
        "decoded_windows": int(len(errors)),
    }


def _checkpoint_score(
    validation_metrics: dict[str, float | int | None],
    minimum_decode_coverage: float,
) -> float | None:
    mae = validation_metrics["mae_bpm"]
    coverage = validation_metrics["decoded_coverage"]
    if mae is None or coverage is None or float(coverage) < minimum_decode_coverage:
        return None
    return float(mae)


def _record_windows(
    row: dict[str, object],
    input_root: Path,
    windows_per_record: int,
    rng: np.random.Generator,
    minimum_valid_fraction: float,
) -> Iterator[tuple[np.ndarray, np.ndarray, float]]:
    wav_path = resolve_path(input_root, str(row["wav_path"]))
    fetal_path = resolve_path(input_root, str(row["fetal_path"]))
    sample_rate, signal = wavfile.read(wav_path)
    if signal.ndim > 1:
        signal = signal[:, 0]
    signal = signal.astype(np.float32)
    reference = load_fetal_fhr(fetal_path)

    duration = float(TASK1_CONFIG["segment_duration"])
    stride = float(TASK1_CONFIG["segment_stride"])
    fhr_rate = int(TASK1_CONFIG["fhr_sr"])
    window_samples = int(round(duration * sample_rate))
    stride_samples = int(round(stride * sample_rate))
    fhr_points = int(round(duration * fhr_rate))
    starts = list(range(0, max(1, len(signal) - window_samples + 1), stride_samples))

    eligible: list[tuple[int, np.ndarray, float]] = []
    for start in starts:
        fhr_start = int(round(start / sample_rate * fhr_rate))
        fhr_window = reference[fhr_start : fhr_start + fhr_points]
        if fhr_window.size != fhr_points:
            continue
        target = periodic_target(fhr_window, minimum_valid_fraction=minimum_valid_fraction)
        if target is not None:
            target_mask, target_bpm = target
            eligible.append((start, target_mask, target_bpm))

    if not eligible:
        return
    selected_count = min(windows_per_record, len(eligible))
    selected = rng.choice(len(eligible), size=selected_count, replace=False)
    for index in selected:
        start, target_mask, target_bpm = eligible[int(index)]
        dus_window = signal[start : start + window_samples]
        feature = Task1Tool._scalogram(dus_window, sample_rate)
        yield feature, target_mask, target_bpm


def _batches(
    rows: list[dict[str, object]],
    input_root: Path,
    rng: np.random.Generator,
    batch_size: int,
    windows_per_record: int,
    records_per_epoch: int,
    minimum_valid_fraction: float,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    order = rng.permutation(len(rows))
    if records_per_epoch > 0:
        order = order[:records_per_epoch]

    features: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    rates: list[float] = []
    for row_index in order:
        row = rows[int(row_index)]
        for feature, target, rate in _record_windows(
            row, input_root, windows_per_record, rng, minimum_valid_fraction
        ):
            features.append(feature)
            targets.append(target)
            rates.append(rate)
            if len(features) == batch_size:
                yield np.asarray(features), np.asarray(targets), np.asarray(rates, dtype=np.float32)
                features, targets, rates = [], [], []
    if features:
        yield np.asarray(features), np.asarray(targets), np.asarray(rates, dtype=np.float32)


def _epoch(
    model: torch.nn.Module,
    rows: list[dict[str, object]],
    input_root: Path,
    device: torch.device,
    rng: np.random.Generator,
    batch_size: int,
    windows_per_record: int,
    records_per_epoch: int,
    minimum_valid_fraction: float,
    optimizer: torch.optim.Optimizer | None,
    count_weight: float,
    sparsity_weight: float,
) -> dict[str, float | int | None]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    example_count = 0
    decoded_errors: list[float] = []

    with torch.enable_grad() if training else torch.no_grad():
        for features, targets, rates in _batches(
            rows,
            input_root,
            rng,
            batch_size,
            windows_per_record,
            records_per_epoch,
            minimum_valid_fraction,
        ):
            x = torch.from_numpy(features).to(device)
            y = torch.from_numpy(targets).to(device)
            bpm = torch.from_numpy(rates).to(device)
            logits = model(x)
            loss = phase_invariant_rate_loss(
                logits,
                y,
                bpm,
                count_weight=count_weight,
                sparsity_weight=sparsity_weight,
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_count = len(features)
            loss_sum += float(loss.detach()) * batch_count
            example_count += batch_count
            masks = torch.sigmoid(logits).detach().cpu().numpy()
            for mask, target_rate in zip(masks, rates):
                prediction = Task1Tool._fhr_from_mask(mask)
                if np.isfinite(prediction):
                    decoded_errors.append(prediction - float(target_rate))

    if not example_count:
        raise RuntimeError("No usable Task1 windows found for this epoch")
    return {
        "loss": loss_sum / example_count,
        **_decoded_window_metrics(decoded_errors, example_count),
        "windows": example_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Task1 AutoFHR baseline.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/task1/manifests/train.csv")
    parser.add_argument("--input-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/task1")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--windows-per-record", type=int, default=1)
    parser.add_argument("--records-per-epoch", type=int, default=128, help="Use 0 to sample from every training record.")
    parser.add_argument("--validation-records", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--minimum-valid-fraction", type=float, default=0.8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--count-weight", type=float, default=0.1)
    parser.add_argument("--sparsity-weight", type=float, default=0.1)
    parser.add_argument("--minimum-decode-coverage", type=float, default=TASK1_MIN_COVERAGE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(8, max(1, torch.get_num_threads())))
    parser.add_argument("--init-checkpoint", type=Path)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.windows_per_record < 1:
        parser.error("epochs, batch-size, and windows-per-record must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("validation-fraction must be between 0 and 1")
    if not 0.0 < args.minimum_valid_fraction <= 1.0:
        parser.error("minimum-valid-fraction must be in (0, 1]")
    if not 0.0 < args.minimum_decode_coverage <= 1.0:
        parser.error("minimum-decode-coverage must be in (0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    rows = read_manifest(args.manifest, args.input_root, "task1")
    training_rows, validation_rows = split_records(rows, args.validation_fraction, args.seed)
    training_config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    training_config["model_config"] = dict(TASK1_CONFIG)
    if args.validation_records > 0:
        validation_rows = validation_rows[: args.validation_records]

    model = build_task1_model(
        (TASK1_CONFIG["time_bins"], TASK1_CONFIG["freq_bins"]), TASK1_CONFIG
    ).to(device)
    if args.init_checkpoint:
        state = torch.load(args.init_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state.get("model", state) if isinstance(state, dict) else state)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "history.jsonl"
    existing_artifacts = [
        path
        for path in (history_path, args.output_dir / "best.pt", args.output_dir / "last.pt")
        if path.exists()
    ]
    if existing_artifacts:
        raise FileExistsError(
            "Training output already contains run artifacts; choose a new output directory: "
            + ", ".join(str(path) for path in existing_artifacts)
        )

    best_score: float | None = None
    for epoch_index in range(args.epochs):
        train_metrics = _epoch(
            model, training_rows, args.input_root, device,
            np.random.default_rng(args.seed + epoch_index),
            args.batch_size, args.windows_per_record, args.records_per_epoch,
            args.minimum_valid_fraction, optimizer, args.count_weight,
            args.sparsity_weight,
        )
        validation_metrics = _epoch(
            model, validation_rows, args.input_root, device,
            np.random.default_rng(args.seed + 100_000),
            args.batch_size, args.windows_per_record, args.validation_records,
            args.minimum_valid_fraction, None, args.count_weight,
            args.sparsity_weight,
        )
        score = _checkpoint_score(validation_metrics, args.minimum_decode_coverage)
        record = {
            "epoch": epoch_index + 1,
            "train": train_metrics,
            "validation": validation_metrics,
            "training_config": training_config,
            "checkpoint_eligible": score is not None,
            "checkpoint_score_mae_bpm": score,
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch_index + 1,
                "metrics": record,
                "training_config": training_config,
            },
            args.output_dir / "last.pt",
        )
        if score is not None and (best_score is None or score < best_score):
            best_score = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch_index + 1,
                    "metrics": record,
                    "training_config": training_config,
                },
                args.output_dir / "best.pt",
            )
        print(json.dumps(record, sort_keys=True))

    if best_score is None:
        raise RuntimeError(
            "No checkpoint met minimum decode coverage "
            f"({args.minimum_decode_coverage:.3f}); see history.jsonl and last.pt."
        )


if __name__ == "__main__":
    main()
