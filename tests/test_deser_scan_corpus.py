"""TP/FP gauntlet for `weightprobe deser-scan` (v0.3).

Mechanically-verified trust gate: every malicious corpus artifact must FLAG at the
MEDIUM floor; every benign artifact must be CLEAN. Mirrors the v0.3 mcp/pickle-deep
gauntlet discipline.
"""
from pathlib import Path

from weightprobe.deser_scan import scan_agent_artifact

CORPUS = Path(__file__).parent / "corpus" / "v0.3" / "deser"
_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def _flagged(path: Path, floor: str = "MEDIUM"):
    rep = scan_agent_artifact(path)
    return [f for f in rep.findings if _RANK[f.severity] >= _RANK[floor]]


def test_malicious_all_flagged():
    files = sorted((CORPUS / "malicious").glob("*"))
    assert files, "no malicious corpus files found"
    for f in files:
        flags = _flagged(f)
        assert flags, f"FALSE NEGATIVE: {f.name} produced no MEDIUM+ finding"


def test_benign_all_clean():
    files = sorted((CORPUS / "benign").glob("*"))
    assert files, "no benign corpus files found"
    for f in files:
        flags = _flagged(f)
        assert not flags, (
            f"FALSE POSITIVE: {f.name} -> "
            f"{[(x.severity, x.rule_id, x.location) for x in flags]}"
        )


def test_gauntlet_summary():
    mal = sorted((CORPUS / "malicious").glob("*"))
    ben = sorted((CORPUS / "benign").glob("*"))
    tp = sum(1 for f in mal if _flagged(f))
    fp = sum(1 for f in ben if _flagged(f))
    assert tp == len(mal), f"TP {tp}/{len(mal)}"
    assert fp == 0, f"FP {fp}/{len(ben)}"
