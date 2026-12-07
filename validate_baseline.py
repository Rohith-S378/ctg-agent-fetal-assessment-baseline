from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ctg_baseline.config import CHECKPOINTS, FHR_MAX, FHR_MIN, FHR_POINTS, TASK1_CONFIG
from ctg_baseline.io import load_fetal_fhr, read_manifest, resolve_path
from ctg_baseline.tools import Task1Tool
from ctg_baseline.train_task1 import split_records


PROJECT_ROOT = Path(__file__).resolve().parent
WINDOW_DURATION = float(TASK1_CONFIG["segment_duration"])
FHR_SAMPLE_RATE = int(TASK1_CONFIG["fhr_sr"])
WINDOW_REFERENCE_POINTS = int(round(WINDOW_DURATION * FHR_SAMPLE_RATE))
METRIC_NAMES = (
    "mae_bpm",
    "rmse_bpm",
    "bias_bpm",
    "pearson_r",
    "r2",
    "median_absolute_error_bpm",
    "within_5_bpm_pct",
    "within_10_bpm_pct",
)


def regression_metrics(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float | int | None]:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    if reference.shape != prediction.shape:
        raise ValueError(f"Reference/prediction shape mismatch: {reference.shape} != {prediction.shape}")
    valid = (
        np.isfinite(reference)
        & np.isfinite(prediction)
        & (reference >= FHR_MIN)
        & (reference <= FHR_MAX)
        & (prediction >= FHR_MIN)
        & (prediction <= FHR_MAX)
    )
    reference = reference[valid]
    prediction = prediction[valid]
    if not reference.size:
        return {"scored_samples": 0, **{name: None for name in METRIC_NAMES}}

    error = prediction - reference
    absolute_error = np.abs(error)
    reference_variance = float(np.sum((reference - reference.mean()) ** 2))
    if reference.size > 1 and np.std(reference) > 0 and np.std(prediction) > 0:
        pearson_r = float(np.corrcoef(reference, prediction)[0, 1])
    else:
        pearson_r = None

    return {
        "scored_samples": int(reference.size),
        "mae_bpm": float(np.mean(absolute_error)),
        "rmse_bpm": float(np.sqrt(np.mean(error**2))),
        "bias_bpm": float(np.mean(error)),
        "pearson_r": pearson_r,
        "r2": float(1.0 - np.sum(error**2) / reference_variance) if reference_variance > 0 else None,
        "median_absolute_error_bpm": float(np.median(absolute_error)),
        "within_5_bpm_pct": float(100.0 * np.mean(absolute_error <= 5.0)),
        "within_10_bpm_pct": float(100.0 * np.mean(absolute_error <= 10.0)),
    }


def _record_result(
    record_id: str,
    reference: np.ndarray,
    prediction: np.ndarray,
    prediction_coverage: float,
) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    prediction = np.asarray(prediction, dtype=np.float32).reshape(-1)
    if reference.shape != (FHR_POINTS,) or prediction.shape != (FHR_POINTS,):
        raise ValueError(
            f"{record_id}: expected reference and prediction shapes "
            f"({FHR_POINTS},), got {reference.shape} and {prediction.shape}"
        )
    reference_valid = np.isfinite(reference) & (reference >= FHR_MIN) & (reference <= FHR_MAX)
    metrics = regression_metrics(reference[reference_valid], prediction[reference_valid])
    return {
        "record_id": record_id,
        "reference_samples": int(reference.size),
        "valid_reference_samples": int(reference_valid.sum()),
        "reference_valid_fraction": float(reference_valid.mean()),
        "prediction_coverage": float(prediction_coverage),
        **metrics,
    }


def _summarize(
    results: list[dict[str, Any]],
    references: list[np.ndarray],
    predictions: list[np.ndarray],
) -> dict[str, Any]:
    pooled_reference = np.concatenate(references) if references else np.asarray([], dtype=np.float32)
    pooled_prediction = np.concatenate(predictions) if predictions else np.asarray([], dtype=np.float32)
    record_macro: dict[str, float | None] = {}
    for metric in METRIC_NAMES:
        values = [float(row[metric]) for row in results if row[metric] is not None]
        record_macro[metric] = float(np.mean(values)) if values else None

    total_samples = sum(int(row["reference_samples"]) for row in results)
    valid_reference_samples = sum(int(row["valid_reference_samples"]) for row in results)
    return {
        "records_evaluated": len(results),
        "reference_samples": total_samples,
        "valid_reference_samples": valid_reference_samples,
        "reference_valid_fraction": (
            float(valid_reference_samples / total_samples) if total_samples else None
        ),
        "mean_prediction_coverage": (
            float(np.mean([row["prediction_coverage"] for row in results])) if results else None
        ),
        "records_with_any_prediction": sum(
            float(row["prediction_coverage"]) > 0.0 for row in results
        ),
        "sample_weighted": regression_metrics(pooled_reference, pooled_prediction),
        "record_macro": record_macro,
    }


def diagnose_record(
    reference: np.ndarray,
    raw_prediction: np.ndarray,
    filled_prediction: np.ndarray,
    window_predictions: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    raw_prediction = np.asarray(raw_prediction, dtype=np.float32).reshape(-1)
    filled_prediction = np.asarray(filled_prediction, dtype=np.float32).reshape(-1)
    if not (reference.shape == raw_prediction.shape == filled_prediction.shape):
        raise ValueError("Reference, pre-fill, and filled prediction shapes must match")

    reference_valid = np.isfinite(reference) & (reference >= FHR_MIN) & (reference <= FHR_MAX)
    raw_valid = (
        reference_valid
        & np.isfinite(raw_prediction)
        & (raw_prediction >= FHR_MIN)
        & (raw_prediction <= FHR_MAX)
    )
    filled_gap_valid = reference_valid & ~raw_valid & np.isfinite(filled_prediction)

    window_rows: list[dict[str, Any]] = []
    decoded_rates: list[float] = []
    reference_rates: list[float] = []
    expected_beats: list[float] = []
    decoded_peak_counts: list[int] = []
    reference_intervals_ms: list[float] = []
    decoded_intervals_ms: list[float] = []
    interval_errors_ms: list[float] = []
    for window in window_predictions:
        start = int(round(float(window["start_sec"]) * FHR_SAMPLE_RATE))
        target = reference[start : start + WINDOW_REFERENCE_POINTS]
        if target.size != WINDOW_REFERENCE_POINTS:
            raise ValueError(f"Window at {window['start_sec']}s exceeds the reference trace")
        target_valid = np.isfinite(target) & (target >= FHR_MIN) & (target <= FHR_MAX)
        target_rate = float(np.mean(target[target_valid])) if target_valid.any() else None
        predicted_rate = window["bpm"]
        row = {
            "start_sec": float(window["start_sec"]),
            "peak_count": int(window["peak_count"]),
            "reference_mean_bpm": target_rate,
            "decoded_bpm": predicted_rate,
            "error_bpm": (
                float(predicted_rate) - target_rate
                if predicted_rate is not None and target_rate is not None
                else None
            ),
            "peak_positions_bins": json.dumps(window.get("peak_positions_bins", [])),
            "intervals_ms": json.dumps(window.get("intervals_ms", [])),
            "retained_intervals_ms": json.dumps(window.get("retained_intervals_ms", [])),
            "mean_interval_ms": window.get("mean_interval_ms"),
            "median_interval_ms": window.get("median_interval_ms"),
            "short_interval_count": int(window.get("short_interval_count", 0)),
            "long_interval_count": int(window.get("long_interval_count", 0)),
            "interval_filter_fallback": bool(window.get("interval_filter_fallback", False)),
        }
        window_rows.append(row)
        if predicted_rate is not None:
            decoded_peak_counts.append(int(window["peak_count"]))
            if target_rate is not None:
                decoded_rates.append(float(predicted_rate))
                reference_rates.append(target_rate)
                expected_beats.append(target_rate * WINDOW_DURATION / 60.0)
                decoded_interval = window.get("mean_interval_ms")
                if decoded_interval is not None:
                    reference_interval = 60_000.0 / target_rate
                    reference_intervals_ms.append(reference_interval)
                    decoded_intervals_ms.append(float(decoded_interval))
                    interval_errors_ms.append(float(decoded_interval) - reference_interval)

    decoded_count = sum(window["bpm"] is not None for window in window_predictions)
    interval_comparison = {
        "windows_compared": len(interval_errors_ms),
        "reference_mean_interval_ms": (
            float(np.mean(reference_intervals_ms)) if reference_intervals_ms else None
        ),
        "decoded_mean_retained_interval_ms": (
            float(np.mean(decoded_intervals_ms)) if decoded_intervals_ms else None
        ),
        "mean_interval_error_ms": (
            float(np.mean(interval_errors_ms)) if interval_errors_ms else None
        ),
        "median_interval_error_ms": (
            float(np.median(interval_errors_ms)) if interval_errors_ms else None
        ),
        "shorter_than_reference_pct": (
            float(100.0 * np.mean(np.asarray(interval_errors_ms) < 0.0))
            if interval_errors_ms
            else None
        ),
        "interval_error_p10_ms": (
            float(np.quantile(interval_errors_ms, 0.1)) if interval_errors_ms else None
        ),
        "interval_error_p90_ms": (
            float(np.quantile(interval_errors_ms, 0.9)) if interval_errors_ms else None
        ),
    }
    diagnostic = {
        "raw_prediction_coverage": float(np.isfinite(raw_prediction).mean()),
        "pre_fill_aggregated_metrics": regression_metrics(
            reference[raw_valid], raw_prediction[raw_valid]
        ),
        "post_fill_metrics_on_same_samples": regression_metrics(
            reference[raw_valid], filled_prediction[raw_valid]
        ),
        "filled_gap_samples": int(filled_gap_valid.sum()),
        "filled_gap_only_metrics": regression_metrics(
            reference[filled_gap_valid], filled_prediction[filled_gap_valid]
        ),
        "window_decode_count": int(decoded_count),
        "window_count": len(window_predictions),
        "window_decode_rate": (
            float(decoded_count / len(window_predictions)) if window_predictions else None
        ),
        "mean_decoded_peak_count": (
            float(np.mean(decoded_peak_counts)) if decoded_peak_counts else None
        ),
        "mean_reference_expected_beats_per_window": (
            float(np.mean(expected_beats)) if expected_beats else None
        ),
        "interval_comparison": interval_comparison,
        "window_level_metrics": regression_metrics(
            np.asarray(reference_rates), np.asarray(decoded_rates)
        ),
    }
    return diagnostic, window_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty per-record metrics file")
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Task1 checkpoint on the deterministic record-level validation split."
    )
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS["task1"])
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/task1/manifests/train.csv")
    parser.add_argument("--input-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/task1-validation")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--preprocessing-workers",
        type=int,
        default=1,
        help="Parallel CPU workers for independent window scalograms.",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-records", type=int, default=0, help="Limit validation records; 0 evaluates the full split.")
    parser.add_argument(
        "--diagnostic-record",
        action="append",
        default=[],
        help="Collect pre-fill and per-window diagnostics for this validation record; may be repeated.",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if args.preprocessing_workers < 1:
        parser.error("preprocessing-workers must be positive")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("validation-fraction must be between 0 and 1")
    if args.max_records < 0:
        parser.error("max-records cannot be negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    rows = read_manifest(args.manifest, args.input_root, "task1")
    _, validation_rows = split_records(rows, args.validation_fraction, args.seed)
    validation_record_count = len(validation_rows)
    if args.max_records:
        validation_rows = validation_rows[: args.max_records]
    if not validation_rows:
        parser.error("validation split is empty")
    diagnostic_records = list(dict.fromkeys(args.diagnostic_record))
    available_record_ids = {str(row["record_id"]) for row in validation_rows}
    missing_diagnostic_records = set(diagnostic_records) - available_record_ids
    if missing_diagnostic_records:
        parser.error(
            "--diagnostic-record must be included in the evaluated validation records: "
            + ", ".join(sorted(missing_diagnostic_records))
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.output_dir / "validation_records.csv"
    split_rows = [
        {key: str(row[key]) for key in ("record_id", "wav_path", "fetal_path")}
        for row in validation_rows
    ]
    _write_csv(split_path, split_rows)

    metrics_path = args.output_dir / "per_record.csv"
    progress_path = args.output_dir / "per_record.jsonl"
    summary_path = args.output_dir / "summary.json"
    metrics_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)

    device = torch.device(args.device)
    tool = Task1Tool(device, args.checkpoint)
    results: list[dict[str, Any]] = []
    references: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    diagnostic_summaries: dict[str, dict[str, Any]] = {}
    diagnostic_window_rows: dict[str, list[dict[str, Any]]] = {}

    for index, row in enumerate(validation_rows, start=1):
        record_id = str(row["record_id"])
        wav_path = resolve_path(args.input_root, str(row["wav_path"]))
        fetal_path = resolve_path(args.input_root, str(row["fetal_path"]))
        reference = load_fetal_fhr(fetal_path)
        include_diagnostics = record_id in diagnostic_records
        result = tool.run(
            wav_path,
            batch_size=args.batch_size,
            include_diagnostics=include_diagnostics,
            preprocessing_workers=args.preprocessing_workers,
        )
        prediction = np.asarray(result["fhr"], dtype=np.float32).reshape(-1)
        record = _record_result(
            record_id,
            reference,
            prediction,
            float(result["coverage"]),
        )
        if include_diagnostics:
            diagnostic_summaries[record_id], diagnostic_window_rows[record_id] = diagnose_record(
                reference,
                np.asarray(result["raw_fhr"], dtype=np.float32),
                prediction,
                result["window_diagnostics"],
            )
        results.append(record)
        references.append(reference)
        predictions.append(prediction)
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        print(
            f"[{index}/{len(validation_rows)}] {record_id}: "
            f"coverage={record['prediction_coverage']:.3f}, "
            f"MAE={record['mae_bpm']}",
            flush=True,
        )

    _write_csv(metrics_path, results)
    summary: dict[str, Any] = {
        "checkpoint": str(args.checkpoint.resolve()),
        "manifest": str(args.manifest.resolve()),
        "device": str(device),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "validation_records_in_split": validation_record_count,
        "metrics": _summarize(results, references, predictions),
    }
    if diagnostic_summaries:
        diagnostic_files: dict[str, dict[str, str]] = {}
        for record_id, diagnostic in diagnostic_summaries.items():
            diagnostic_json_path = args.output_dir / f"diagnostic_{record_id}.json"
            diagnostic_csv_path = args.output_dir / f"windows_{record_id}.csv"
            diagnostic_json_path.write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
            _write_csv(diagnostic_csv_path, diagnostic_window_rows[record_id])
            diagnostic_files[record_id] = {
                "summary": diagnostic_json_path.name,
                "windows": diagnostic_csv_path.name,
            }
        summary["diagnostic_records"] = list(diagnostic_summaries)
        summary["diagnostics"] = diagnostic_summaries
        summary["diagnostic_files"] = diagnostic_files
        if len(diagnostic_summaries) == 1:
            record_id, diagnostic = next(iter(diagnostic_summaries.items()))
            summary["diagnostic_record"] = record_id
            summary["diagnostic"] = diagnostic
            summary["diagnostic_files"] = diagnostic_files[record_id]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
