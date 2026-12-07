from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctg_baseline.config import TASK1_CONFIG
from ctg_baseline.train_task1 import (
    _checkpoint_score,
    _decoded_window_metrics,
    periodic_target,
    phase_invariant_rate_loss,
)
from ctg_baseline.tools import Task1Tool


def test_periodic_target_tracks_reference_rate_without_phase_labels():
    fhr = np.full(15, 120.0, dtype=np.float32)
    result = periodic_target(fhr)

    assert result is not None
    mask, rate = result
    peaks = np.flatnonzero(mask)
    expected_interval = TASK1_CONFIG["time_bins"] * 60 / (
        120 * TASK1_CONFIG["segment_duration"]
    )
    assert rate == 120.0
    assert 7 <= len(peaks) <= 8
    assert np.isclose(np.diff(peaks).mean(), expected_interval, atol=1.0)
    assert np.isclose(Task1Tool._fhr_from_mask(mask[:, None]), 120.0, atol=1.0)


def test_mask_decoder_reports_retained_peak_intervals():
    mask = np.zeros(450, dtype=np.float32)
    mask[[40, 173, 306, 439]] = 1.0

    bpm, peak_count, details = Task1Tool._decode_mask_details(mask)

    assert peak_count == 4
    assert np.isclose(bpm, 120.0, atol=1.0)
    assert details["peak_positions_bins"] == [40, 173, 306, 439]
    assert np.allclose(details["intervals_ms"], [498.75, 498.75, 498.75])
    assert np.allclose(details["retained_intervals_ms"], [498.75, 498.75, 498.75])
    assert details["short_interval_count"] == 0
    assert details["long_interval_count"] == 0


def test_periodic_target_skips_low_validity_windows():
    fhr = np.full(15, 120.0, dtype=np.float32)
    fhr[:4] = np.nan

    assert periodic_target(fhr, minimum_valid_fraction=0.8) is None


def test_phase_invariant_loss_is_finite_and_differentiable():
    reference = periodic_target(np.full(15, 120.0, dtype=np.float32))
    assert reference is not None
    target_mask, target_rate = reference

    logits = torch.zeros((1, TASK1_CONFIG["time_bins"], 1), requires_grad=True)
    loss = phase_invariant_rate_loss(
        logits,
        torch.from_numpy(target_mask[None]),
        torch.tensor([target_rate]),
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad).item() > 0


def test_decoded_metrics_report_coverage_and_conditional_errors():
    metrics = _decoded_window_metrics([2.0, -4.0], attempted_windows=4)

    assert metrics["decoded_windows"] == 2
    assert metrics["decoded_coverage"] == 0.5
    assert metrics["mae_bpm"] == 3.0
    assert metrics["rmse_bpm"] == np.sqrt(10.0)
    assert metrics["bias_bpm"] == -1.0


def test_decoded_metrics_handle_zero_decodes():
    metrics = _decoded_window_metrics([], attempted_windows=3)

    assert metrics["decoded_windows"] == 0
    assert metrics["decoded_coverage"] == 0.0
    assert metrics["mae_bpm"] is None


def test_checkpoint_selection_rejects_low_or_zero_decode_coverage():
    low_coverage = {
        "mae_bpm": 1.0,
        "decoded_coverage": 0.5,
        "loss": 0.001,
    }
    no_decodes = {
        "mae_bpm": None,
        "decoded_coverage": 0.0,
        "loss": 0.001,
    }
    below_threshold = {
        "mae_bpm": 1.0,
        "decoded_coverage": 0.949,
    }
    qualified = {
        "mae_bpm": 4.0,
        "decoded_coverage": 0.95,
        "loss": 2.0,
    }

    assert _checkpoint_score(low_coverage, 0.95) is None
    assert _checkpoint_score(no_decodes, 0.95) is None
    assert _checkpoint_score(below_threshold, 0.95) is None
    assert _checkpoint_score(qualified, 0.95) == 4.0
