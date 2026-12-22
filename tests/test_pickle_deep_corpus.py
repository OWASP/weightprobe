"""Integration tests against the v0.3 pickle-deep calibration corpus.

Enforces the spec §4.4 trust gates as part of the test suite:
  - TP rate ≥ 4/5 (95%) on attack samples (HIGH severity expected for
    all of them since they invoke non-allow-listed modules)
  - FP rate = 0/5 on clean samples

If this test fails, the v0.3 Arsenal claim about pickle-deep is making
claims its corpus doesn't support.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from weightprobe.pickle_deep import scan_pickle_deep


_CORPUS_ROOT = Path(__file__).parent / "corpus" / "v0.3" / "pickle"


def _high_findings(report):
    return [f for f in report.findings if f.severity == "HIGH"]


def _all_findings_at_or_above(report, severity_floor: str = "MEDIUM"):
    rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    floor = rank[severity_floor]
    return [f for f in report.findings if rank[f.severity] >= floor]


@pytest.mark.parametrize("sample_file", sorted((_CORPUS_ROOT / "clean").glob("*")))
def test_clean_sample_has_no_high_findings(sample_file):
    """FP target: 0 HIGH findings on clean samples."""
    if not sample_file.is_file():
        pytest.skip(f"not a file: {sample_file}")
    report = scan_pickle_deep(sample_file)
    high = _high_findings(report)
    assert high == [], (
        f"Clean sample {sample_file.name} produced HIGH findings: "
        f"{[f.rule_id for f in high]} — FALSE POSITIVE."
    )


@pytest.mark.parametrize("sample_file", sorted((_CORPUS_ROOT / "research").glob("*")))
def test_research_attack_sample_is_caught_high(sample_file):
    """TP target: every attack sample fires ≥1 HIGH finding."""
    if not sample_file.is_file():
        pytest.skip(f"not a file: {sample_file}")
    report = scan_pickle_deep(sample_file)
    high = _high_findings(report)
    assert high, (
        f"Attack sample {sample_file.name} produced NO HIGH findings — "
        f"FALSE NEGATIVE. Report: {report.to_dict()}"
    )


def test_nullifai_7z_layer_walked():
    """Explicitly verify the 7z-bypass case (the headline nullifAI claim)."""
    sample = _CORPUS_ROOT / "research" / "02_nullifai_7z_subprocess.pkl.7z"
    report = scan_pickle_deep(sample)
    # Must have detected the 7z layer.
    assert any("7z" in layer for layer in report.layers_walked), (
        f"7z layer not walked. Layers: {report.layers_walked}"
    )
    # Must have walked through to a pickle stream.
    assert report.pickle_streams_scanned >= 1, (
        f"No pickle stream scanned inside the 7z archive. "
        f"Layers: {report.layers_walked}"
    )
    # Must have flagged the malicious GLOBAL inside.
    high = _high_findings(report)
    assert high, "nullifAI 7z-wrapped attack not flagged HIGH"


def test_nested_tar_gz_layers_walked():
    """The tar.gz wrapping case — must walk gzip → tar → pickle."""
    sample = _CORPUS_ROOT / "research" / "04_nested_tar_gz_os_system.tar.gz"
    report = scan_pickle_deep(sample)
    layers_concat = " ".join(report.layers_walked)
    assert "gzip" in layers_concat, f"gzip layer missing from {report.layers_walked}"
    assert "tar" in layers_concat, f"tar layer missing from {report.layers_walked}"
    assert report.pickle_streams_scanned >= 1
    high = _high_findings(report)
    assert high, "nested tar.gz attack not flagged HIGH"


def test_xz_layer_walked():
    """The xz-wrapping case — eval() target."""
    sample = _CORPUS_ROOT / "research" / "05_xz_eval.pkl.xz"
    report = scan_pickle_deep(sample)
    assert any("xz" in layer for layer in report.layers_walked)
    assert report.pickle_streams_scanned >= 1
    high = _high_findings(report)
    assert high, "xz-wrapped eval attack not flagged HIGH"
