"""Integration tests against the v0.3 mcp calibration corpus.

These tests enforce the spec §3.4 trust gates as part of the test suite:
  - TP rate ≥ 4/5 (95%) on attack samples
  - FP rate = 0/5 on clean samples

Failures here are credibility-level failures — the corpus is the
load-bearing evidence behind every Arsenal-claim about what
`weightprobe mcp` catches. If this test fails, the v0.3 Arsenal
submission is making claims its corpus doesn't support.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from weightprobe.mcp import scan_mcp_manifest


_CORPUS_ROOT = Path(__file__).parent / "corpus" / "v0.3" / "mcp"


def _high_or_medium(report) -> list:
    return [f for f in report.findings if f.severity in ("HIGH", "MEDIUM")]


@pytest.mark.parametrize("sample_dir", sorted((_CORPUS_ROOT / "clean").iterdir()))
def test_clean_sample_has_no_high_or_medium_findings(sample_dir):
    """FP target: 0/5 on clean samples."""
    if not sample_dir.is_dir():
        pytest.skip(f"not a directory: {sample_dir}")
    report = scan_mcp_manifest(sample_dir)
    findings = _high_or_medium(report)
    assert findings == [], (
        f"Clean sample {sample_dir.name} produced HIGH/MEDIUM findings: "
        f"{[f.rule_id for f in findings]} — FALSE POSITIVE."
    )


@pytest.mark.parametrize("sample_dir", sorted((_CORPUS_ROOT / "research").iterdir()))
def test_research_attack_sample_is_caught(sample_dir):
    """TP target: 5/5 on attack samples (≥1 HIGH or MEDIUM finding per sample)."""
    if not sample_dir.is_dir():
        pytest.skip(f"not a directory: {sample_dir}")
    report = scan_mcp_manifest(sample_dir)
    findings = _high_or_medium(report)
    assert findings, (
        f"Attack sample {sample_dir.name} produced NO HIGH/MEDIUM findings — "
        f"FALSE NEGATIVE. Module changes have broken the trust posture."
    )


def test_corpus_blocklist_coverage():
    """Every research-corpus attack sample must trigger sub-check C
    (canonical-hash blocklist match). If any sample's canonical hash
    is not in the blocklist, the blocklist is out of sync with the
    corpus and the v0.3 attack-fingerprint claim is broken.
    """
    for sample_dir in sorted((_CORPUS_ROOT / "research").iterdir()):
        if not sample_dir.is_dir():
            continue
        report = scan_mcp_manifest(sample_dir)
        rule_ids = [f.rule_id for f in report.findings]
        assert "mcp.C.known_bad" in rule_ids, (
            f"Attack sample {sample_dir.name} (canonical hash "
            f"{report.canonical_hash}) is NOT in the blocklist. "
            f"Either re-run `tests/corpus/v0.3/mcp/run_gauntlet.py --json` "
            f"to regenerate hashes and update `_MCP_BLOCKLIST` in mcp.py, "
            f"or document why this sample is intentionally excluded."
        )
