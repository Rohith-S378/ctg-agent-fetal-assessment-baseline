from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validate_baseline import diagnose_record, regression_metrics


def test_regression_metrics_report_error_bias_and_tolerance_rates():
    reference = np.array([100.0, 110.0, 120.0])
    prediction = np.array([102.0, 108.0, 124.0])

    metrics = regression_metrics(reference, prediction)

    assert metrics["scored_samples"] == 3
    assert metrics["mae_bpm"] == pytest.approx(8.0 / 3.0)
    assert metrics["rmse_bpm"] == pytest.approx(np.sqrt(8.0))
    assert metrics["bias_bpm"] == pytest.approx(4.0 / 3.0)
    assert metrics["within_5_bpm_pct"] == pytest.approx(100.0)
    assert metrics["within_10_bpm_pct"] == pytest.approx(100.0)


def test_regression_metrics_ignore_missing_or_out_of_range_pairs():
    reference = np.array([100.0, np.nan, 220.0, 120.0])
    prediction = np.array([101.0, 105.0, 150.0, np.nan])

    metrics = regression_metrics(reference, prediction)

    assert metrics["scored_samples"] == 1
    assert metrics["mae_bpm"] == pytest.approx(1.0)


def test_regression_metrics_return_none_for_empty_valid_set():
    metrics = regression_metrics(np.array([np.nan]), np.array([140.0]))

    assert metrics["scored_samples"] == 0
    assert metrics["mae_bpm"] is None


def test_diagnose_record_separates_raw_predictions_from_filled_gaps():
    reference = np.full(4800, 120.0, dtype=np.float32)
    raw = reference.copy()
    raw[:4] = np.nan
    filled = reference.copy()
    window_predictions = [
        {
            "start_sec": 0.0,
            "bpm": 120.0,
            "peak_count": 8,
            "mean_interval_ms": 500.0,
            "intervals_ms": [500.0] * 7,
            "retained_intervals_ms": [500.0] * 7,
        },
    ]

    result, windows = diagnose_record(reference, raw, filled, window_predictions)

    assert result["pre_fill_aggregated_metrics"]["mae_bpm"] == pytest.approx(0.0)
    assert result["post_fill_metrics_on_same_samples"]["mae_bpm"] == pytest.approx(0.0)
    assert result["filled_gap_samples"] == 4
    assert result["filled_gap_only_metrics"]["mae_bpm"] == pytest.approx(0.0)
    assert result["window_level_metrics"]["mae_bpm"] == pytest.approx(0.0)
    assert result["interval_comparison"]["mean_interval_error_ms"] == pytest.approx(0.0)
    assert result["interval_comparison"]["shorter_than_reference_pct"] == pytest.approx(0.0)
    assert windows[0]["error_bpm"] == pytest.approx(0.0)
