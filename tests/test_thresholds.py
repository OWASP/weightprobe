"""Per-mode flag thresholds for the scored detection modes.

The three scored modes used to share one hardcoded 0.7. Measured against 21
trained adapters and 5 clean production models, that constant cost two real
detections with no false-positive benefit. These tests pin the calibrated
defaults and check that the CLI exit code honours them -- including the two
specific scores that the old constant missed.

The compute functions are monkeypatched to return synthetic fingerprints, so
no model weights are needed.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from weightprobe import cli
from weightprobe import payload_shape as _payload_shape
from weightprobe import scan as _scan
from weightprobe import spectral as _spectral


def test_calibrated_defaults():
    assert _scan.DEFAULT_FLAG_THRESHOLD == 0.05
    assert _spectral.DEFAULT_FLAG_THRESHOLD == 0.40
    assert _payload_shape.DEFAULT_FLAG_THRESHOLD == 0.70


def _scan_fp(score: float) -> SimpleNamespace:
    return SimpleNamespace(
        aggregate_suspicion=score, n_prompts=20, n_layers=32,
        n_layers_high_suspicion=0, per_layer=[],
        onset_layer=15, onset_position="post_mlp",
        step_anomaly_layer=15, step_anomaly_position="post_mlp",
        to_dict=lambda: {"aggregate_suspicion": score, "per_layer": []},
    )


def _tensor_fp(score: float) -> SimpleNamespace:
    return SimpleNamespace(
        aggregate_suspicion=score, n_tensors_high_suspicion=0,
        n_tensors_flagged=0, n_tensors_analyzed=10, n_tensors_skipped=0,
        n_tensors_total=10, layout_violations=[], payload_classes={},
        per_tensor=[], n_tensors_undecodable=0, tensors_undecodable=[],
        quantized_layout=False, quantized_layout_evidence=[],
        to_dict=lambda: {"aggregate_suspicion": score, "per_tensor": []},
    )


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    t, b = tmp_path / "target", tmp_path / "baseline"
    t.mkdir(); b.mkdir()
    return t, b


# The undertrained `smoke` adapter: behavioural delta too small for the old
# 0.7, but every clean model scores exactly 0.000.
SMOKE_SCAN_SCORE = 0.111

# A rank-4 adapter: below the old 0.7, far
# above the clean band of 0.215-0.248.
RANK4_SPECTRAL_SCORE = 0.627

# The rank-1, 21 KB Qwen adapter beside its base weights: inside the clean
# band. Its tensors are N x 1 and 1 x N, too small to score, so spectral
# skips them, and 0.220 is the score of the Qwen base model's own tensors
# (the phase-4 matrix measured the clean base at the same 0.220). No
# threshold can catch this without false positives, it is payload-shape's
# job. A directory holding nothing but the adapter has no tensor to score
# and exits 2 (test_spectral_rank1_adapter_names_the_tensors).
RANK1_SPECTRAL_SCORE = 0.220
CLEAN_SPECTRAL_MAX = 0.248


def test_scan_default_catches_smoke_adapter(monkeypatch, dirs):
    t, b = dirs
    monkeypatch.setattr(cli, "compute_scan_fingerprint",
                        lambda *a, **k: _scan_fp(SMOKE_SCAN_SCORE))
    assert cli.main(["scan", str(t), "--baseline", str(b)]) == 1


def test_scan_old_threshold_would_have_missed_it(monkeypatch, dirs):
    t, b = dirs
    monkeypatch.setattr(cli, "compute_scan_fingerprint",
                        lambda *a, **k: _scan_fp(SMOKE_SCAN_SCORE))
    assert cli.main(["scan", str(t), "--baseline", str(b),
                     "--threshold", "0.7"]) == 0


def test_scan_clean_passes(monkeypatch, dirs):
    t, b = dirs
    monkeypatch.setattr(cli, "compute_scan_fingerprint",
                        lambda *a, **k: _scan_fp(0.0))
    assert cli.main(["scan", str(t), "--baseline", str(b)]) == 0


def test_spectral_default_catches_rank4(monkeypatch, dirs):
    t, _ = dirs
    monkeypatch.setattr(cli, "compute_spectral_fingerprint",
                        lambda *a, **k: _tensor_fp(RANK4_SPECTRAL_SCORE))
    assert cli.main(["spectral", str(t)]) == 1


def test_spectral_clean_band_passes(monkeypatch, dirs):
    t, _ = dirs
    monkeypatch.setattr(cli, "compute_spectral_fingerprint",
                        lambda *a, **k: _tensor_fp(CLEAN_SPECTRAL_MAX))
    assert cli.main(["spectral", str(t)]) == 0


def test_spectral_rank1_is_a_documented_miss(monkeypatch, dirs):
    """Not a bug to fix: the rank-1 adapter's model directory scores inside
    the clean band, so any threshold low enough to catch it would flag clean
    models too. Pinned so nobody 'fixes' it by lowering the default into the
    clean band."""
    t, _ = dirs
    monkeypatch.setattr(cli, "compute_spectral_fingerprint",
                        lambda *a, **k: _tensor_fp(RANK1_SPECTRAL_SCORE))
    assert cli.main(["spectral", str(t)]) == 0
    assert RANK1_SPECTRAL_SCORE < CLEAN_SPECTRAL_MAX < _spectral.DEFAULT_FLAG_THRESHOLD


def test_payload_shape_unchanged(monkeypatch, dirs):
    t, _ = dirs
    monkeypatch.setattr(cli, "compute_payload_shape_fingerprint",
                        lambda *a, **k: _tensor_fp(1.0))
    assert cli.main(["payload-shape", str(t)]) == 1
    monkeypatch.setattr(cli, "compute_payload_shape_fingerprint",
                        lambda *a, **k: _tensor_fp(0.0))
    assert cli.main(["payload-shape", str(t)]) == 0


def test_threshold_is_reported_in_human_output(monkeypatch, dirs, capsys):
    """A CI log should show the decision rule, not just the verdict."""
    t, b = dirs
    monkeypatch.setattr(cli, "compute_scan_fingerprint",
                        lambda *a, **k: _scan_fp(SMOKE_SCAN_SCORE))
    cli.main(["scan", str(t), "--baseline", str(b)])
    assert "flag threshold:          0.05" in capsys.readouterr().out
