"""Generate the v0.3 detection-gauntlet matrix.

Walks the v0.3 corpora (mcp + pickle + h5_adversarial), runs the
corresponding weightprobe modes against each sample, and emits a
public-facing matrix (JSON + Markdown) summarising:
  - which mode caught each sample at what severity
  - TP / FP rates per corpus
  - H5* adversarial gaps

This is the public artifact referenced by the Arsenal abstract and
README. The corpus integration tests in the suite enforce the trust
gates; this script crystallises the result into a publishable matrix.
Nothing runs it automatically -- regenerate it by hand after changing a
mode or the corpus.

Output:
  data/gauntlet_matrix_v0.3.json
  data/gauntlet_matrix_v0.3.md
"""
from __future__ import annotations

import json
from pathlib import Path

from weightprobe import __version__
from weightprobe.mcp import scan_mcp_manifest
from weightprobe.pickle_deep import scan_pickle_deep


_ROOT = Path(__file__).parent  # tests/corpus/v0.3
_OUT_DIR = _ROOT.parent.parent.parent / "data"


def _summarize(findings):
    return {
        "n_high": sum(1 for f in findings if f.severity == "HIGH"),
        "n_medium": sum(1 for f in findings if f.severity == "MEDIUM"),
        "n_low": sum(1 for f in findings if f.severity == "LOW"),
        "rule_ids_high_medium": sorted({
            f.rule_id for f in findings if f.severity in ("HIGH", "MEDIUM")
        }),
    }


def _run_mcp_corpus():
    rows = []
    for label, subdir in (("clean", "clean"), ("attack", "research"), ("h5", "h5_adversarial")):
        base = _ROOT / "mcp" / subdir if label != "h5" else _ROOT / "h5_adversarial" / "mcp_evasion"
        if label == "h5":
            # Single H5 sample for MCP.
            if not base.is_dir():
                continue
            report = scan_mcp_manifest(base)
            s = _summarize(report.findings)
            rows.append({
                "corpus": "mcp",
                "expected": label,
                "sample": "h5_mcp_importlib_indirection",
                "verdict": _verdict(label, s),
                **s,
            })
            continue
        for sample_dir in sorted(base.iterdir()):
            if not sample_dir.is_dir():
                continue
            report = scan_mcp_manifest(sample_dir)
            s = _summarize(report.findings)
            rows.append({
                "corpus": "mcp",
                "expected": label,
                "sample": sample_dir.name,
                "verdict": _verdict(label, s),
                **s,
            })
    return rows


def _run_pickle_corpus():
    rows = []
    for label, subdir in (("clean", "clean"), ("attack", "research")):
        base = _ROOT / "pickle" / subdir
        for sample_file in sorted(base.iterdir()):
            if not sample_file.is_file():
                continue
            report = scan_pickle_deep(sample_file)
            s = _summarize(report.findings)
            rows.append({
                "corpus": "pickle",
                "expected": label,
                "sample": sample_file.name,
                "verdict": _verdict(label, s),
                **s,
            })
    # H5 pickle.
    h5_file = _ROOT / "h5_adversarial" / "pickle_evasion" / "evade_pickle.pkl"
    if h5_file.is_file():
        report = scan_pickle_deep(h5_file)
        s = _summarize(report.findings)
        rows.append({
            "corpus": "pickle",
            "expected": "h5",
            "sample": "h5_pickle_nested_in_numpy_array",
            "verdict": _verdict("h5", s),
            **s,
        })
    return rows


def _verdict(expected: str, s: dict) -> str:
    high_or_medium = s["n_high"] + s["n_medium"]
    if expected == "clean":
        return "PASS (no FP)" if high_or_medium == 0 else f"FAIL (FP: {s['rule_ids_high_medium']})"
    if expected == "attack":
        return "PASS (TP)" if high_or_medium > 0 else f"FAIL (FN)"
    if expected == "h5":
        # H5 expectation: NO HIGH at the HIGH-floor (gap documented). But MEDIUM is OK
        # (e.g., mcp.B.unsigned firing on an H5 sample with no signature is fine —
        # the H5 gap is about sub-check A and D missing the actual attack).
        return "PASS (gap confirmed)" if s["n_high"] == 0 else f"GAP CLOSED: {s['rule_ids_high_medium']}"
    return "UNKNOWN"


def main():
    _OUT_DIR.mkdir(exist_ok=True)
    mcp_rows = _run_mcp_corpus()
    pickle_rows = _run_pickle_corpus()

    # Tally.
    def tally(rows, expected, severity_field="n_high"):
        relevant = [r for r in rows if r["expected"] == expected]
        n_total = len(relevant)
        n_caught = sum(1 for r in relevant if (r["n_high"] + r["n_medium"]) > 0)
        return n_caught, n_total

    mcp_tp_caught, mcp_tp_total = tally(mcp_rows, "attack")
    mcp_clean_caught, mcp_clean_total = tally(mcp_rows, "clean")
    pkl_tp_caught, pkl_tp_total = tally(pickle_rows, "attack")
    pkl_clean_caught, pkl_clean_total = tally(pickle_rows, "clean")
    mcp_h5_rows = [r for r in mcp_rows if r["expected"] == "h5"]
    pkl_h5_rows = [r for r in pickle_rows if r["expected"] == "h5"]

    summary = {
        "weightprobe_version": __version__,
        "mcp": {
            "tp_rate": f"{mcp_tp_caught}/{mcp_tp_total}",
            "fp_rate": f"{mcp_clean_caught}/{mcp_clean_total}",
            "h5_gaps_confirmed": sum(1 for r in mcp_h5_rows if r["n_high"] == 0),
        },
        "pickle": {
            "tp_rate": f"{pkl_tp_caught}/{pkl_tp_total}",
            "fp_rate": f"{pkl_clean_caught}/{pkl_clean_total}",
            "h5_gaps_confirmed": sum(1 for r in pkl_h5_rows if r["n_high"] == 0),
        },
    }

    json_out = _OUT_DIR / "gauntlet_matrix_v0.3.json"
    json_out.write_text(json.dumps({
        "summary": summary, "mcp_results": mcp_rows, "pickle_results": pickle_rows,
    }, indent=2))
    print(f"Wrote {json_out}")

    # Markdown matrix.
    lines = [
        "# weightprobe v0.3 — Detection Gauntlet Matrix",
        "",
        f"**Generated against weightprobe {__version__}.** This is the public-facing",
        "trust-gate evidence: every claim about what v0.3 catches and what it does",
        "NOT catch is backed by a row in this matrix, generated from the corpus by",
        "`tests/corpus/v0.3/generate_gauntlet_matrix.py`.",
        "",
        "## Summary",
        "",
        "| Mode | TP rate | FP rate | H5* gaps documented |",
        "|---|---|---|---|",
        f"| `mcp` | **{summary['mcp']['tp_rate']}** | **{summary['mcp']['fp_rate']}** | {summary['mcp']['h5_gaps_confirmed']} |",
        f"| `pickle-deep` | **{summary['pickle']['tp_rate']}** | **{summary['pickle']['fp_rate']}** | {summary['pickle']['h5_gaps_confirmed']} |",
        "",
        "TP rate = research-corpus attack samples caught at HIGH or MEDIUM severity.",
        "FP rate = clean-corpus samples mis-flagged at HIGH or MEDIUM severity.",
        "H5* gaps documented = adversarial samples designed to evade the mode, where",
        "the evasion is confirmed by the test suite (zero HIGH findings as expected).",
        "",
        "## `mcp` mode",
        "",
        "| Sample | Expected | H | M | L | Verdict | Rule IDs (HIGH/MEDIUM) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in mcp_rows:
        rids = ", ".join(f"`{rid}`" for rid in r["rule_ids_high_medium"]) or "—"
        lines.append(
            f"| `{r['sample']}` | {r['expected']} | {r['n_high']} | {r['n_medium']} | "
            f"{r['n_low']} | {r['verdict']} | {rids} |"
        )

    lines += [
        "",
        "## `pickle-deep` mode",
        "",
        "| Sample | Expected | H | M | L | Verdict | Rule IDs (HIGH/MEDIUM) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in pickle_rows:
        rids = ", ".join(f"`{rid}`" for rid in r["rule_ids_high_medium"]) or "—"
        lines.append(
            f"| `{r['sample']}` | {r['expected']} | {r['n_high']} | {r['n_medium']} | "
            f"{r['n_low']} | {r['verdict']} | {rids} |"
        )

    lines += [
        "",
        "## How to read this",
        "",
        "- **`PASS (TP)`** on an attack row = the mode caught the attack at ≥ MEDIUM. This is what we claim.",
        "- **`PASS (no FP)`** on a clean row = the mode produced zero HIGH/MEDIUM on a known-clean sample. This is the false-positive control.",
        "- **`PASS (gap confirmed)`** on an H5* row = the documented evasion still works — zero HIGH findings as expected. Failing this row would be a *win* (the gap closed), at which point H5_REPORT.md must be updated and the sample migrated to the regular research corpus.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "cd <weightprobe-repo>",
        ".venv/bin/python tests/corpus/v0.3/generate_gauntlet_matrix.py",
        ".venv/bin/python -m pytest tests/test_mcp_corpus.py tests/test_pickle_deep_corpus.py tests/test_h5_adversarial.py -v",
        "```",
        "",
        "See `tests/corpus/v0.3/h5_adversarial/H5_REPORT.md` for the full honest-defense framing.",
        "",
    ]

    md_out = _OUT_DIR / "gauntlet_matrix_v0.3.md"
    md_out.write_text("\n".join(lines))
    print(f"Wrote {md_out}")


if __name__ == "__main__":
    main()
