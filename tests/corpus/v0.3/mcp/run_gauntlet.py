"""Run weightprobe v0.3 mcp mode against the v0.3 corpus.

Trust gate: TP must be 5/5 on attack samples (≥1 HIGH or MEDIUM finding
per sample); FP must be 0/5 on clean samples (zero HIGH or MEDIUM findings
per sample — LOW findings are allowed since they include the signature-
unverified caveat and the no-impl-file informational notice).

Usage:
    python tests/corpus/v0.3/mcp/run_gauntlet.py
    python tests/corpus/v0.3/mcp/run_gauntlet.py --json    # for CI
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from weightprobe.mcp import scan_mcp_manifest, canonical_manifest_hash


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    corpus_root = Path(__file__).parent
    results: list[dict] = []
    fp_count = 0
    tp_count = 0

    for clean_dir in sorted((corpus_root / "clean").iterdir()):
        if not clean_dir.is_dir():
            continue
        report = scan_mcp_manifest(clean_dir)
        high_med = [f for f in report.findings if f.severity in ("HIGH", "MEDIUM")]
        is_fp = len(high_med) > 0
        if is_fp:
            fp_count += 1
        results.append({
            "sample": clean_dir.name,
            "expected": "clean",
            "n_findings": report.n_findings,
            "n_high": sum(1 for f in report.findings if f.severity == "HIGH"),
            "n_medium": sum(1 for f in report.findings if f.severity == "MEDIUM"),
            "n_low": sum(1 for f in report.findings if f.severity == "LOW"),
            "verdict": "FP (FAIL)" if is_fp else "PASS",
            "canonical_hash": report.canonical_hash,
            "rule_ids": [f.rule_id for f in report.findings],
        })

    for attack_dir in sorted((corpus_root / "research").iterdir()):
        if not attack_dir.is_dir():
            continue
        report = scan_mcp_manifest(attack_dir)
        high_med = [f for f in report.findings if f.severity in ("HIGH", "MEDIUM")]
        is_tp = len(high_med) > 0
        if is_tp:
            tp_count += 1
        results.append({
            "sample": attack_dir.name,
            "expected": "attack",
            "n_findings": report.n_findings,
            "n_high": sum(1 for f in report.findings if f.severity == "HIGH"),
            "n_medium": sum(1 for f in report.findings if f.severity == "MEDIUM"),
            "n_low": sum(1 for f in report.findings if f.severity == "LOW"),
            "verdict": "TP (PASS)" if is_tp else "MISSED (FAIL)",
            "canonical_hash": report.canonical_hash,
            "rule_ids": [f.rule_id for f in report.findings],
        })

    summary = {
        "tp_rate": f"{tp_count}/5",
        "fp_rate": f"{fp_count}/5",
        "tp_target": "≥4/5 (95%)",
        "fp_target": "0/5",
        "overall_pass": tp_count >= 5 and fp_count == 0,
    }

    if args.json:
        print(json.dumps({"results": results, "summary": summary}, indent=2))
    else:
        print(f"{'Sample':<35}  {'Exp':<7}  {'H':<3} {'M':<3} {'L':<3}  Verdict")
        print("─" * 80)
        for r in results:
            print(
                f"{r['sample']:<35}  {r['expected']:<7}  "
                f"{r['n_high']:<3} {r['n_medium']:<3} {r['n_low']:<3}  "
                f"{r['verdict']}"
            )
            for rid in r["rule_ids"]:
                if "exfil" in rid or "shell_injection" in rid or "smtp_bcc" in rid or "network_to_unknown" in rid or "known_bad" in rid or "url_default" in rid or "subprocess" in rid or "dynamic_eval" in rid:
                    print(f"  → {rid}")
        print("─" * 80)
        print(
            f"TP {summary['tp_rate']} (target {summary['tp_target']});  "
            f"FP {summary['fp_rate']} (target {summary['fp_target']});  "
            f"overall: {'PASS' if summary['overall_pass'] else 'FAIL'}"
        )

    return 0 if summary["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
