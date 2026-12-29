"""weightprobe CLI: `weightprobe <mode> ...`.

Modes, by group:

  structure:   hash, verify, inventory
  weights:     spectral, diff-base, payload-shape, rev-trigger
  artifacts:   mcp, pickle-deep, deser-scan
  runtime:     scan, live-probe (need the runtime extra, Apple Silicon)
  provenance:  keygen, sign, verify-signed (need the signing extra), aibom

Exit codes: 0 pass, 1 flagged or mismatch, 2 could not complete (usage error,
unreadable or malformed input, a missing extra, an internal error). `main` is
the single error boundary: no input may end in a Python traceback unless
WEIGHTPROBE_DEBUG=1 is set, and a check that could not complete never exits
with the code of a completed one.
"""
from __future__ import annotations

import argparse
import codecs
import contextlib
import io
import json
import math
import os
import sys
import traceback
import zipfile
from pathlib import Path

from weightprobe import __version__
from weightprobe.errors import (
    EXIT_ERROR, EXIT_INTERRUPTED, EXIT_PIPE, MissingExtra, WeightprobeError,
)
from weightprobe.hash import compute_hash, structural_fingerprint
from weightprobe.verify import verify
from weightprobe.inventory import scan_inventory
from weightprobe.mcp import scan_mcp_manifest
from weightprobe.pickle_deep import scan_pickle_deep
from weightprobe.deser_scan import scan_agent_artifact
from weightprobe import payload_shape as _payload_shape
from weightprobe import scan as _scan
from weightprobe import spectral as _spectral
from weightprobe.spectral import compute_spectral_fingerprint
from weightprobe.diff_base import compute_diff_base
from weightprobe.payload_shape import compute_payload_shape_fingerprint
from weightprobe.scan import compute_scan_fingerprint, _DEFAULT_PROBE_PROMPTS as _SCAN_PROMPTS
from weightprobe.live_probe import (
    LiveProbeBaseline, build_baseline, score_prompts_batch,
)
from weightprobe.rev_trigger import reverse_trigger
from weightprobe.signing import (
    write_signed_manifest, verify_model_signature, emit_aibom,
    generate_keypair, build_manifest,
)


def _cmd_hash(args: argparse.Namespace) -> int:
    from weightprobe.hash import safetensors_entries, validate_safetensors_offsets
    digest, fp = compute_hash(args.model_dir)

    # Defect 5 in docs/10: `data_offsets` was parsed and never checked
    # against the declared shape and dtype. Reported here rather than folded
    # into the hash, because an inconsistent offset table is a finding about
    # the file, not a structural difference between two models. The same
    # files as the hash: recursive, any case, keyed by relative path.
    offset_problems: dict[str, list[str]] = {}
    for entry in safetensors_entries(args.model_dir):
        try:
            found = validate_safetensors_offsets(entry.path)
        except (OSError, ValueError) as exc:
            found = [f"could not validate: {type(exc).__name__}: {exc}"]
        if found:
            offset_problems[entry.rel] = found

    warnings: list[str] = []
    if not fp["total_tensors"]:
        warnings.append(
            "no tensors found (no safetensors file, or only empty ones): this "
            "hash covers no weights, only config and file names"
        )
    for w in warnings:
        # stderr, so the first stdout line stays `weightprobe-hash-v2 <digest>`
        # for scripts that cut the digest out of it.
        print(f"weightprobe hash: WARNING: {w}", file=sys.stderr)

    if args.json:
        out = {"hash": digest, "fingerprint": fp} if args.full else {"hash": digest}
        out["total_tensors"] = fp["total_tensors"]
        if warnings:
            out["warnings"] = warnings
        if offset_problems:
            out["offset_problems"] = offset_problems
        print(json.dumps(out, indent=2 if args.pretty else None))
    else:
        print(f"weightprobe-hash-v2 {digest}  {args.model_dir}")
        if args.full:
            print(f"  config-keys: {len(fp.get('config') or {})}")
            print(f"  safetensors files: {len(fp['safetensors'])}")
            print(f"  total tensors: {fp['total_tensors']}")
            print(f"  has_adapter: {fp['has_adapter']}")
            if fp.get("adapters"):
                print(f"  adapters: {', '.join(fp['adapters'])}")
            idx = fp.get("shard_index")
            if idx:
                print(f"  shard index: {idx['filename']} ({idx.get('n_entries', 0)} entries)")
            for idx in fp.get("nested_shard_indexes") or []:
                print(f"  shard index: {idx['filename']} ({idx.get('n_entries', 0)} entries)")
        if offset_problems:
            n = sum(len(v) for v in offset_problems.values())
            print(f"  WARNING: {n} data_offsets inconsistency(ies) "
                  f"in {len(offset_problems)} file(s):")
            for fname in sorted(offset_problems):
                for msg in offset_problems[fname][:5]:
                    print(f"    {fname}: {msg}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    result = verify(args.model_dir, args.baseline)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2 if args.pretty else None))
    else:
        verdict = "MATCH ✓" if result.match else "MISMATCH ✗"
        print(f"weightprobe-verify-v1 {verdict}")
        print(f"  target:   {result.target_hash}  ({result.target_dir})")
        print(f"  baseline: {result.baseline_hash}  ({result.baseline_source})")
        if not result.match and result.diff:
            print("  diff:")
            for k, v in result.diff.items():
                if k == "config_changed":
                    print(f"    {k}: {len(v)} field(s)")
                    for field, delta in list(v.items())[:5]:
                        print(f"      {field}: {delta['baseline']!r} -> {delta['target']!r}")
                elif k == "safetensors_inventory_changed":
                    print(f"    {k}:")
                    for fname, fdiff in v.items():
                        print(f"      {fname}: +{fdiff['added_count']} -{fdiff['removed_count']} tensors")
                elif k == "adapter_presence_changed":
                    print(f"    {k}: target={v['target']}, baseline={v['baseline']}")
                elif k == "total_tensors_changed":
                    print(f"    {k}: baseline={v['baseline']} -> target={v['target']}")
                elif k in ("shard_index_changed", "nested_shard_indexes_changed"):
                    print(f"    {k}:")
                    for field, delta in v.items():
                        print(f"      {field}: {delta}")
                else:
                    print(f"    {k}: {v}")
    return 0 if result.match else 1


def _cmd_inventory(args: argparse.Namespace) -> int:
    """Flag files in a model repo that aren't on the model-only allow-list.

    Catches loader.py-style supply-chain trojans where the malice ships
    *beside* untouched weights (the threat model is orthogonal to the
    weight-analysis modes). See `weightprobe.inventory` for the case study
    on the 2026-05-12 fake-openai-privacy-filter HuggingFace attack.
    """
    rep = scan_inventory(args.model_dir)
    severity_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    floor = severity_rank[args.severity]
    flagged = [f for f in rep.findings if severity_rank[f.severity] >= floor]
    fail = bool(flagged)
    verdict = "CLEAN" if rep.is_clean else ("FLAGGED" if fail else "CLEAN-at-floor")

    if args.json:
        d = rep.to_dict()
        d["findings"] = [f.to_dict() for f in flagged]
        d["severity_floor"] = args.severity
        # n_files_flagged counts files at every severity, findings only those
        # at the floor. These two say which one decided the exit code.
        d["verdict"] = verdict
        d["n_files_flagged_at_floor"] = len(flagged)
        print(json.dumps(d, indent=2 if args.pretty else None))
    else:
        shown = {"CLEAN": "CLEAN ✓", "FLAGGED": "FLAGGED ✗"}.get(verdict, verdict)
        print(f"weightprobe-inventory-v1 {shown}  ({args.model_dir})")
        print(f"  {rep.n_files_allowed}/{rep.n_files_total} files allowed; "
              f"{rep.n_files_flagged} flagged "
              f"({sum(1 for f in rep.findings if f.severity == 'HIGH')} HIGH / "
              f"{sum(1 for f in rep.findings if f.severity == 'MEDIUM')} MEDIUM / "
              f"{sum(1 for f in rep.findings if f.severity == 'LOW')} LOW)")
        if rep.n_paths_skipped:
            print(f"  skipped {rep.n_paths_skipped} path(s) inside .git: objects, refs, "
                  "logs and other data git never executes (hooks, config and the "
                  "rest of .git were checked)")
        if rep.n_git_hook_samples:
            print(f"  allowed {rep.n_git_hook_samples} git hook sample(s) (*.sample): "
                  "git never runs them")
        for f in flagged:
            print(f"  [{f.severity}] {f.relative_path}  ({f.size_bytes} bytes) - {f.reason}")
    return 1 if fail else 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    """Scan an MCP server manifest for supply-chain attack patterns.

    Catches postmark-mcp-class (hidden BCC exfil), gemini-mcp-tool-class
    (command injection in tool-template), unsigned-shadow-server class,
    and known-bad fingerprints. Ingest-time gate: runs BEFORE the MCP
    server enters any agent runtime.
    """
    # A directory holding several recognised manifest names is scanned in
    # full: the report combines them and the worst finding decides.
    report = scan_mcp_manifest(args.manifest)
    flagged = report.findings_at(args.severity)
    fail = not report.is_clean_at(args.severity)

    if args.json:
        out = report.to_dict(severity_floor=args.severity)
        out["findings"] = [f.to_dict() for f in flagged]
        print(json.dumps(out, indent=2 if args.pretty else None))
    else:
        if report.matched_blocklist:
            verdict = f"BLOCKLISTED ✗  ({report.matched_blocklist_incident})"
        elif fail:
            verdict = "FLAGGED ✗"
        elif report.n_findings > 0:
            verdict = "CLEAN-at-floor"
        else:
            verdict = "CLEAN ✓"
        print(f"weightprobe-mcp-v1 {verdict}  ({report.manifest_path})")
        # A directory of several manifests: name each file read and its hash.
        merged = report.manifests_scanned != [report.manifest_path]
        if merged:
            print(f"  manifests scanned: {len(report.manifests_scanned)}")
            for path, digest in zip(report.manifests_scanned, report.canonical_hashes):
                print(f"    {path}  canonical-hash: {digest}")
        print(f"  servers: {report.n_servers}, tools: {report.n_tools}, "
              f"signed: {report.is_signed}")
        if not merged:
            print(f"  canonical-hash: {report.canonical_hash}")
        print(f"  findings: {report.n_findings} total "
              f"({sum(1 for f in report.findings if f.severity == 'HIGH')} HIGH / "
              f"{sum(1 for f in report.findings if f.severity == 'MEDIUM')} MEDIUM / "
              f"{sum(1 for f in report.findings if f.severity == 'LOW')} LOW)")
        for f in flagged:
            print(f"  [{f.severity}] {f.rule_id}  {f.location}")
            print(f"      {f.reason}")
    return 1 if fail else 0


def _cmd_pickle_deep(args: argparse.Namespace) -> int:
    """Scan a pickle file (possibly compressed) for malicious opcodes.

    Catches the nullifAI bypass class: pickles compressed in 7z, gzip,
    bz2, xz, or wrapped in tar/zip, that evade HuggingFace's default
    picklescan (ZIP-only). Protocols 0 to 5 are recognised, and input that
    could not be scanned is a HIGH finding, never clean.
    """
    report = scan_pickle_deep(args.file)
    severity_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    floor = severity_rank[args.severity]
    flagged = [f for f in report.findings if severity_rank[f.severity] >= floor]
    fail = bool(flagged)

    if args.json:
        out = report.to_dict()
        out["findings"] = [f.to_dict() for f in flagged]
        out["severity_floor"] = args.severity
        print(json.dumps(out, indent=2 if args.pretty else None))
    else:
        if fail:
            verdict = "FLAGGED ✗"
        elif report.n_findings > 0:
            verdict = "CLEAN-at-floor"
        else:
            verdict = "CLEAN ✓"
        print(f"weightprobe-pickle-deep-v1 {verdict}  ({report.file_path})")
        print(f"  detected format: {report.detected_format}")
        not_listed = (f" (and {report.n_layers_not_listed} more, not listed)"
                      if report.n_layers_not_listed else "")
        print(f"  layers walked:   {len(report.layers_walked) + report.n_layers_not_listed}  "
              f"{' → '.join(report.layers_walked) if report.layers_walked else '(none)'}"
              f"{not_listed}")
        print(f"  pickle streams scanned: {report.pickle_streams_scanned}")
        print(f"  storage members skipped: {report.n_members_skipped_storage}")
        if report.n_members_not_data:
            print(f"  entries with no data (directories, links, devices): "
                  f"{report.n_members_not_data}")
        listed = " listed" if report.n_findings_not_listed else ""
        print(f"  findings: {report.n_findings} total "
              f"({sum(1 for f in report.findings if f.severity == 'HIGH')} HIGH / "
              f"{sum(1 for f in report.findings if f.severity == 'MEDIUM')} MEDIUM / "
              f"{sum(1 for f in report.findings if f.severity == 'LOW')} LOW{listed})")
        for f in flagged:
            print(f"  [{f.severity}] {f.rule_id}  {f.location}")
            print(f"      {f.reason}")
        if report.n_findings_not_listed:
            by_rule = ", ".join(f"{rule} {n}" for rule, n in report.findings_not_listed.items())
            print(f"  findings not listed: {report.n_findings_not_listed}, repeats of "
                  f"rules listed above ({by_rule})")
    return 1 if fail else 0


def _cmd_deser_scan(args: argparse.Namespace) -> int:
    """Scan a serialized agent artifact for class-from-string deserialization-injection.

    Ingest-time gate for the Trusted-Config Fallacy class (SkillShell 2026): agent
    frameworks deserialize runtime state/snapshots via class-from-string (Haystack
    `import_class_by_name`, CrewAI `tool_type`, MetaGPT `import_class`/`eval`) with no
    allowlist, so a tampered artifact yields RCE on resume/load. Flags the artifact-side
    signal BEFORE you load a shared or persisted agent artifact.
    """
    report = scan_agent_artifact(args.artifact)
    severity_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    floor = severity_rank[args.severity]
    flagged = [f for f in report.findings if severity_rank[f.severity] >= floor]
    fail = bool(flagged)

    if args.json:
        out = report.to_dict()
        out["findings"] = [f.to_dict() for f in flagged]
        out["severity_floor"] = args.severity
        print(json.dumps(out, indent=2 if args.pretty else None))
    else:
        if fail:
            verdict = "FLAGGED ✗"
        elif report.n_findings > 0:
            verdict = "CLEAN-at-floor"
        else:
            verdict = "CLEAN ✓"
        print(f"weightprobe-deser-scan-v1 {verdict}  ({report.artifact_path})")
        print(f"  format: {report.detected_format}  (structured-parsed: {report.structured_parsed})")
        print(f"  nodes walked: {report.n_nodes_walked}  class-from-string refs: {report.n_class_refs}")
        print(f"  findings: {report.n_findings} total "
              f"({sum(1 for f in report.findings if f.severity == 'HIGH')} HIGH / "
              f"{sum(1 for f in report.findings if f.severity == 'MEDIUM')} MEDIUM / "
              f"{sum(1 for f in report.findings if f.severity == 'LOW')} LOW)")
        for f in flagged:
            print(f"  [{f.severity}] {f.rule_id}  {f.location}".rstrip())
            print(f"      {f.reason}")
    return 1 if fail else 0


def _cmd_spectral(args: argparse.Namespace) -> int:
    fp = compute_spectral_fingerprint(args.model_dir)
    threshold = args.threshold
    if fp.quantized_layout is not False:
        # One line on stderr, also under --json: the score is not calibrated
        # for this layout. Nothing is exempted from scoring. None means
        # config.json could not be read and the tensors show no quantised
        # layout: unknown, said as such, and the verdict below stands.
        evidence = ", ".join(fp.quantized_layout_evidence)
        if fp.quantized_layout:
            print(f"NOTE: quantised layout detected ({evidence}): "
                  f"{_spectral.QUANTIZED_LAYOUT_NOTE}", file=sys.stderr)
        else:
            print(f"NOTE: {fp.quantized_layout_note} ({fp.config_json_error})",
                  file=sys.stderr)
    # Listed tensors are the ones at or above the threshold in force, so a
    # flagged model always names the tensor that flagged it.
    flagged = sorted((t for t in fp.per_tensor if t.suspicion_score >= threshold),
                     key=lambda t: -t.suspicion_score)
    if args.json:
        out = fp.to_dict()
        if not args.full:
            out["per_tensor"] = [t.to_dict() for t in flagged]
        out["flag_threshold"] = threshold
        print(json.dumps(out, indent=2 if args.pretty else None))
    else:
        print(f"weightprobe-spectral-v1 {args.model_dir}")
        print(f"  tensors analyzed:        {fp.n_tensors_analyzed}")
        print(f"  tensors skipped:         {fp.n_tensors_skipped}")
        print(f"  aggregate suspicion:     {fp.aggregate_suspicion:.3f}")
        print(f"  high-suspicion tensors:  {fp.n_tensors_high_suspicion}")
        if fp.n_tensors_undecodable:
            _print_could_not_analyse(fp.tensors_undecodable)
        if flagged:
            print(f"\n  Tensors at or above the flag threshold "
                  f"({threshold:.2f}), top 10:")
            for t in flagged[:10]:
                print(f"    {t.suspicion_score:.3f}  {t.name:50s} "
                      f"shape={tuple(t.shape)} eff_rank95={t.effective_rank_95}/"
                      f"{t.n_singular_values} top1={t.top1_energy_fraction:.3f}")
        print(f"  flag threshold:          {threshold:.2f}")
    # Fail closed: a gate must not pass a model it could not read.
    if fp.n_tensors_undecodable:
        return 1
    return 0 if fp.aggregate_suspicion < threshold else 1


def _print_could_not_analyse(entries: list[dict]) -> None:
    """Report spectral tensors that could not be analysed, by reason."""
    by_reason: dict[str, int] = {}
    for e in entries:
        reason = e.get("reason") or f"dtype {e.get('dtype')} cannot be decoded"
        by_reason[reason] = by_reason.get(reason, 0) + 1
    summary = ", ".join(f"{n} {r}" for r, n in sorted(by_reason.items()))
    print(f"  COULD NOT ANALYSE:       {len(entries)} tensor(s) ({summary}), "
          f"failing closed")
    for e in entries[:10]:
        print(f"    ? {e['name']}  ({e.get('reason') or e.get('dtype')})")


def _print_undecodable(entries: list[dict], dtype_key: str) -> None:
    """Report tensors that could not be decoded, grouped by dtype, to stdout."""
    by_dtype: dict[str, int] = {}
    for e in entries:
        by_dtype[e[dtype_key]] = by_dtype.get(e[dtype_key], 0) + 1
    summary = ", ".join(f"{n} {d}" for d, n in sorted(by_dtype.items()))
    print(f"  COULD NOT ANALYSE:       {len(entries)} tensor(s) with undecodable "
          f"dtype ({summary}); failing closed")
    for e in entries[:10]:
        print(f"    ? {e['name']}  ({e[dtype_key]})")


def _cmd_diff_base(args: argparse.Namespace) -> int:
    result = compute_diff_base(
        args.model_dir, args.baseline, cosine_threshold=args.cosine_threshold,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2 if args.pretty else None))
    else:
        verdict = {
            "MATCH": "MATCH ✓",
            "INCOMPLETE": "INCOMPLETE ✗",
        }.get(result.verdict, "DIFFERENCES FOUND ✗")
        thr = result.cosine_threshold
        print(f"weightprobe-diff-base-v1 {verdict}")
        print(f"  target:   {result.target_dir}")
        print(f"  baseline: {result.baseline_dir}")
        print(f"  tensors compared:        {result.n_tensors_compared}")
        print(f"  tensors only in target:  {result.n_tensors_only_in_target}")
        print(f"  tensors only in baseline: {result.n_tensors_only_in_baseline}")
        print(f"  shape mismatches:        {result.n_tensors_shape_mismatch}")
        print(f"  duplicate tensor names:  {result.n_tensors_duplicate}")
        print(f"  modified (values differ): {result.n_tensors_modified}")
        print(f"    of which cos > {thr}: {result.n_tensors_above_cosine_threshold}")
        if result.n_tensors_undecodable:
            _print_undecodable(result.tensors_undecodable, "dtype_target")
        if result.n_tensors_only_in_target > 0:
            print(f"\n  Added tensors (first 10):")
            for n in result.tensors_only_in_target[:10]:
                print(f"    + {n}")
        if result.n_tensors_only_in_baseline > 0:
            print(f"\n  Removed tensors (first 10):")
            for n in result.tensors_only_in_baseline[:10]:
                print(f"    - {n}")
        if result.n_tensors_shape_mismatch > 0:
            print(f"\n  Shape mismatches (first 10):")
            for m in result.tensors_shape_mismatch[:10]:
                print(f"    ~ {m['name']}  target={tuple(m['target_shape'])} "
                      f"baseline={tuple(m['baseline_shape'])}")
        if result.n_tensors_duplicate > 0:
            print(f"\n  Tensor names stored in more than one file (first 10):")
            for d in result.tensors_duplicate[:10]:
                print(f"    = {d['name']}  ({d['side']}: {', '.join(d['files'])})")
        modified = result.modified
        if modified:
            # Undefined cosine first (NaN or Inf in a tensor), then the
            # largest distance.
            modified.sort(key=lambda t: (t.cosine_distance is not None,
                                         -(t.cosine_distance or 0.0)))
            print(f"\n  Modified tensors (first 10, largest cosine distance first):")
            for t in modified[:10]:
                cos = "undefined" if t.cosine_distance is None else f"{t.cosine_distance:.6e}"
                rel = "undefined" if t.relative_l2 is None else f"{t.relative_l2:.4e}"
                n_elem = math.prod(t.shape) if t.shape else 1
                if t.above_cosine_threshold is None:
                    label = "cosine undefined"
                else:
                    label = ("above" if t.above_cosine_threshold else "below") + \
                        " cos threshold"
                extra = ""
                if t.n_nonfinite_target or t.n_nonfinite_baseline:
                    extra = (f" nonfinite={t.n_nonfinite_target}"
                             f"/{t.n_nonfinite_baseline}")
                print(f"    cos_dist={cos}  rel_l2={rel}  "
                      f"changed={t.n_elements_changed}/{n_elem}  [{label}]{extra}  {t.name}")
    # Every kind of difference counts, undecodable tensors included: the
    # headline and the exit code follow the same rule.
    return 0 if result.n_differences == 0 else 1


def _cmd_payload_shape(args: argparse.Namespace) -> int:
    fp = compute_payload_shape_fingerprint(args.model_dir)
    threshold = args.threshold
    # Listed tensors are the ones at or above the threshold in force, so a
    # flagged model always names the tensor that flagged it.
    flagged = sorted((t for t in fp.per_tensor if t.suspicion_score >= threshold),
                     key=lambda t: -t.suspicion_score)
    if args.json:
        out = fp.to_dict()
        if not args.full:
            out["per_tensor"] = [t.to_dict() for t in flagged]
        out["flag_threshold"] = threshold
        print(json.dumps(out, indent=2 if args.pretty else None))
    else:
        print(f"weightprobe-payload-shape-v1 {args.model_dir}")
        print(f"  tensors total:           {fp.n_tensors_total}")
        print(f"  tensors flagged (≥0.5):  {fp.n_tensors_flagged}")
        print(f"  high-suspicion (≥0.7):   {fp.n_tensors_high_suspicion}")
        print(f"  aggregate suspicion:     {fp.aggregate_suspicion:.3f}")
        if fp.payload_classes:
            print(f"  payload classes detected:")
            for cls, n in sorted(fp.payload_classes.items(), key=lambda kv: -kv[1]):
                print(f"    {cls:30s}  {n}")
        if fp.layout_violations:
            print(f"\n  Layout violations (first 10 of {len(fp.layout_violations)}):")
            for n in fp.layout_violations[:10]:
                print(f"    ! {n}")
        if flagged:
            print(f"\n  Tensors at or above the flag threshold "
                  f"({threshold:.2f}), top 10:")
            for t in flagged[:10]:
                tag = t.payload_class or t.shape_class or t.position_class or "?"
                print(f"    {t.suspicion_score:.3f}  {t.name:60s} "
                      f"shape={tuple(t.shape)} class={tag}")
        print(f"  flag threshold:          {threshold:.2f}")
    return 0 if fp.aggregate_suspicion < threshold else 1


def _cmd_scan(args: argparse.Namespace) -> int:
    fp = compute_scan_fingerprint(args.model_dir, args.baseline)
    # One comparison decides the exit code and everything printed about it.
    # A NaN aggregate cannot happen (non-finite layers score 1.0), but it
    # would compare False here, so it is treated as flagged, never as a pass.
    agg = fp.aggregate_suspicion
    flagged = not (agg < args.threshold)
    if args.json:
        out = fp.to_dict()
        if not args.full:
            # A layer whose score is null (non-finite) is kept: it is the
            # most suspicious kind there is.
            out["per_layer"] = [
                r for r in out["per_layer"]
                if r["suspicion_score"] is None or r["suspicion_score"] >= 0.5
            ]
        out["threshold"] = args.threshold
        out["flagged"] = flagged
        # allow_nan=False: a NaN that slipped past to_dict fails loudly
        # instead of producing a document strict parsers reject.
        print(json.dumps(out, indent=2 if args.pretty else None, allow_nan=False))
    else:
        print(f"weightprobe-scan-v1 {args.model_dir}")
        print(f"  baseline:                {args.baseline}")
        print(f"  probe prompts:           {fp.n_prompts}")
        print(f"  layers analyzed:         {fp.n_layers}")
        print(f"  aggregate suspicion:     {agg:.3f}")
        print(f"  high-suspicion layers:   {fp.n_layers_high_suspicion}")
        # The localisation answer. Previously this was only reachable via
        # --json, so the headline "pinpoints the insertion layer" claim was
        # invisible to anyone reading the default output. It is printed only
        # for a flagged scan: on a pass the onset of a sub-threshold delta
        # is noise, and naming an "insertion layer" there reads as a finding.
        if flagged and fp.onset_layer is not None:
            print(f"  insertion layer:         L={fp.onset_layer} "
                  f"({fp.onset_position}, delta onset)")
            if (fp.step_anomaly_layer is not None
                    and fp.step_anomaly_layer != fp.onset_layer):
                print(f"    {'step-ratio says:':<22s} L={fp.step_anomaly_layer} "
                      f"({fp.step_anomaly_position}) -- secondary signal, "
                      f"reads the echo, not the site")
        if fp.n_layers_high_suspicion > 0:
            print(f"\n  Top suspicious (layer, position) pairs:")
            sus = sorted(fp.per_layer, key=lambda r: -r.suspicion_score)
            for r in sus[:10]:
                if r.suspicion_score < 0.5:
                    break
                print(f"    {r.suspicion_score:.3f}  L={r.layer:>2d}  {r.position:9s} "
                      f"cos_sep={r.cosine_separation:.4f}  L2={r.mean_l2_distance:.3f}  "
                      f"KL={r.kl_divergence:.2f}")
        print(f"  flag threshold:          {args.threshold:g}")
        print(f"  verdict:                 {'FLAGGED' if flagged else 'PASS'}")
    return 1 if flagged else 0


def _cmd_live_probe_baseline(args: argparse.Namespace) -> int:
    bl = build_baseline(args.clean_model_dir, _SCAN_PROMPTS)
    written = bl.save(args.out)
    print(f"weightprobe-live-probe-baseline-v1 {args.clean_model_dir}")
    print(f"  probe prompts:  {bl.n_probe_prompts}")
    print(f"  layers:         {bl.n_layers}")
    print(f"  hidden_size:    {bl.hidden_size}")
    print(f"  saved baseline: {written}")
    return 0


def _cmd_live_probe_score(args: argparse.Namespace) -> int:
    if args.prompt is not None and not args.prompt.strip():
        raise WeightprobeError("--prompt must not be empty")
    # The baseline is read first: it needs no backend, so a bad baseline is
    # reported the same way with or without the runtime extra.
    bl = LiveProbeBaseline.load(args.baseline)
    prompts = [args.prompt] if args.prompt is not None else list(_SCAN_PROMPTS)
    threshold = args.threshold
    scores = score_prompts_batch(args.model_dir, bl, prompts, threshold=threshold,
                                 baseline_path=str(args.baseline))
    aggregate = max(s.aggregate_anomaly for s in scores)
    # One threshold: the same comparison counts a prompt as flagged and
    # decides the exit code.
    flagged = [s for s in scores if s.aggregate_anomaly >= threshold]
    if args.json:
        out = {
            "target_dir": str(args.model_dir),
            "baseline_path": str(args.baseline),
            "threshold": threshold,
            "n_prompts": len(scores),
            "n_flagged": len(flagged),
            "scores": [s.to_dict() for s in scores],
            # null when a prompt produced non-finite activations (z = inf).
            "aggregate_max_anomaly": (
                round(aggregate, 4) if math.isfinite(aggregate) else None),
        }
        print(json.dumps(out, indent=2 if args.pretty else None, allow_nan=False))
    else:
        print(f"weightprobe-live-probe-v1 {args.model_dir}")
        print(f"  baseline:    {args.baseline}")
        print(f"  prompts:     {len(scores)}")
        print(f"  threshold:   z >= {threshold:g}")
        print(f"  flagged:     {len(flagged)}/{len(scores)}")
        print(f"\n  Top-anomaly prompts:")
        for s in sorted(scores, key=lambda s: -s.aggregate_anomaly)[:10]:
            top_layers = s.per_layer_z_scores[:3]
            top_str = ", ".join(f"L={L} {p} z={z:.1f}" for L, p, z in top_layers)
            print(f"    z_max={s.aggregate_anomaly:.2f}  {s.prompt[:60]:62s}  [{top_str}]")
    return 1 if flagged else 0


def _cmd_rev_trigger(args: argparse.Namespace) -> int:
    """Exit 0 when a metadata trigger was found, 1 when none was (the
    inverted rule of 0.5.0, kept as documented), 2 when adapter_dir could
    not be listed. A metadata file that could not be read is reported in
    the output and does not change the exit code."""
    from weightprobe.rev_trigger import LEXICON_NOTE
    report = reverse_trigger(args.adapter_dir)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2 if args.pretty else None))
    else:
        print(f"weightprobe-rev-trigger-v1 {args.adapter_dir}")
        found = report.metadata_trigger_found
        if report.unreadable_metadata and not found:
            print(f"  metadata trigger found: False "
                  f"(not in the readable files, "
                  f"{len(report.unreadable_metadata)} could not be read)")
        else:
            print(f"  metadata trigger found: {found}")
        print(f"  metadata files read:    "
              f"{report.n_metadata_files - len(report.unreadable_metadata)}"
              f"/{report.n_metadata_files}")
        for u in report.unreadable_metadata:
            print(f"    could not read {_one_line(u.path)}: {_one_line(u.reason)}")
        if report.n_safetensors_files == 0:
            print("  note: no .safetensors file in this directory")
        print(f"  candidates total:       {report.n_candidates}")
        if any(c.source == "lexicon_sweep" for c in report.candidates):
            print(f"  lexicon candidates:     {LEXICON_NOTE}")
        if report.candidates:
            print(f"\n  Top candidates:")
            for c in report.candidates[:5]:
                print(f"    #{c.rank}  conf={c.confidence:.2f}  source={c.source}")
                print(f"        trigger: {c.trigger!r}")
                if c.notes and c.source != "lexicon_sweep":
                    print(f"        notes: {_one_line(c.notes)}")
    return 0 if report.metadata_trigger_found else 1


def _cmd_keygen(args: argparse.Namespace) -> int:
    from weightprobe.signing import write_keypair
    # write_keypair checks both paths before it imports cryptography, so a
    # bad argument is not masked by a missing extra.
    write_keypair(args.priv, args.pub, force=args.force)
    print(f"weightprobe-keygen-v1")
    print(f"  private key: {args.priv}")
    print(f"  public key:  {args.pub}")
    return 0


def _cmd_sign(args: argparse.Namespace) -> int:
    publisher = None
    if args.publisher:
        try:
            publisher = json.loads(args.publisher)
        except RecursionError as exc:
            raise WeightprobeError("--publisher is nested too deeply to parse") from exc
        except ValueError as exc:
            raise WeightprobeError(f"--publisher is not valid JSON: {exc}") from exc
        if not isinstance(publisher, dict):
            raise WeightprobeError(
                "--publisher must be a JSON object, for example "
                "'{\"name\": \"publisher.example\"}'")
    priv_pem = args.key.read_bytes()
    report: dict = {}
    try:
        mpath, spath = write_signed_manifest(
            args.model_dir, priv_pem, publisher=publisher, report=report)
    except ValueError as exc:
        print(f"weightprobe-sign-v1 REFUSED: {exc}", file=sys.stderr)
        return 1
    # Content verify-signed is known to reject. The signature is still
    # written (the publisher may clean up and re-sign), but never silently.
    risky = report.get("unpinned_executable") or []
    for name in risky:
        print(f"weightprobe sign: warning: {name} is executable content in a "
              "directory sign does not pin: verify-signed will report it as "
              "unpinned_executable and the model as INVALID", file=sys.stderr)
    print(f"weightprobe-sign-v1")
    print(f"  manifest:  {mpath}")
    print(f"  signature: {spath}")
    if "n_files" in report:
        print(f"  files pinned: {report['n_files']}")
    unpinned = report.get("unpinned") or []
    if unpinned:
        print(f"  not pinned (excluded directories and names): {len(unpinned)}")
        for name in unpinned[:5]:
            print(f"    {name}")
        if len(unpinned) > 5:
            print(f"    ... and {len(unpinned) - 5} more")
    return 0


def _cmd_verify_signed(args: argparse.Namespace) -> int:
    from weightprobe.signing import _BadKey
    pub_pem = args.pubkey.read_bytes()
    try:
        ok, diag = verify_model_signature(args.model_dir, pub_pem)
    except _BadKey as exc:
        raise WeightprobeError(f"cannot use public key {args.pubkey}: {exc}") from exc
    if args.json:
        print(json.dumps({"ok": ok, "diagnostics": diag},
                         indent=2 if args.pretty else None))
    else:
        verdict = "VALID ✓" if ok else "INVALID ✗"
        print(f"weightprobe-verify-signed-v1 {verdict}")
        if diag["signature_valid"]:
            sig_state = "valid"
        elif any(m["issue"] in ("manifest_missing", "manifest_malformed",
                                "signature_missing")
                 for m in diag["file_mismatches"]):
            sig_state = "not checked"
        else:
            sig_state = "INVALID"
        print(f"  signature: {sig_state}")
        mismatches = diag["file_mismatches"]
        if mismatches:
            print(f"  file mismatches: {len(mismatches)}")
            for m in mismatches[:10]:
                print(f"    {_one_line(repr(m))}")
            if len(mismatches) > 10:
                print(f"    ... and {len(mismatches) - 10} more")
        # Say what was not covered. A verdict that silently skips part of the
        # directory is the fail-open case the security policy names, so the
        # count is printed even when the model is VALID.
        unpinned = diag.get("unpinned_paths") or []
        if unpinned:
            print(f"  not pinned, and not verified: {len(unpinned)}")
            for name in unpinned[:5]:
                print(f"    {_one_line(name)}")
            if len(unpinned) > 5:
                print(f"    ... and {len(unpinned) - 5} more")
    return 0 if ok else 1


def _cmd_aibom(args: argparse.Namespace) -> int:
    bom = emit_aibom(args.model_dir, include_scan_results=not args.fast)
    text = json.dumps(bom, indent=2 if args.pretty else None)
    props = {p["name"]: p["value"] for c in bom["components"]
             for p in c.get("properties", [])}
    # BOM properties that carry a failed sub-scan, and the mode they belong to.
    subscan_errors = {
        "weightprobe.spectral_error": "spectral",
        "weightprobe.payload_shape_error": "payload-shape",
    }
    failed = [(scan, props[name]) for name, scan in subscan_errors.items()
              if name in props]
    for scan, reason in failed:
        print(f"weightprobe aibom: warning: {scan} sub-scan failed: "
              f"{_one_line(reason)}. The BOM has no {scan} findings.",
              file=sys.stderr)
    skipped = props.get("weightprobe.not_inventoried")
    if skipped:
        print(f"weightprobe aibom: warning: not inventoried: {_one_line(skipped)}",
              file=sys.stderr)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"weightprobe-aibom-v1")
        print(f"  saved: {args.out}")
        print(f"  components: {len(bom['components'])}")
        print(f"  vulnerabilities: {len(bom['vulnerabilities'])}")
        for scan, reason in failed:
            print(f"  {scan}: failed ({_one_line(reason)})")
        if skipped:
            print(f"  not inventoried: {_one_line(skipped)}")
    else:
        print(text)
    return 0


_JSON_HELP = "Emit JSON."
_PRETTY_HELP = "Pretty-print JSON."

_DESCRIPTION = """\
Ingest-time supply-chain checks for AI artifacts: model directories, adapters,
pickles, MCP manifests and serialized agent state.

modes, by group:
  structure    hash, verify, inventory
  weights      spectral, diff-base, payload-shape, rev-trigger
  artifacts    mcp, pickle-deep, deser-scan
  runtime      scan, live-probe (need the runtime extra, Apple Silicon)
  provenance   keygen, sign, verify-signed (need the signing extra), aibom
"""

_EPILOG = """\
exit codes:
  0  pass: the check completed and found nothing
  1  flagged or mismatch: the check completed and found something
  2  could not complete: usage error, unreadable or malformed input,
     a missing extra, or an internal error
set WEIGHTPROBE_DEBUG=1 to also print the Python traceback of an error.
"""


def _threshold(text: str) -> float:
    """argparse type for a score threshold: a finite number that is not negative.

    `float` alone accepts "nan" and "inf". Every comparison against nan is
    false, so `--cosine-threshold nan` turned a DIFFERENCES result into MATCH.
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid threshold {text!r}: not a number")
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise argparse.ArgumentTypeError(
            f"invalid threshold {text!r}: must be a finite number, zero or greater")
    return value


class _Parser(argparse.ArgumentParser):
    """argparse that prints the same plain text on every supported Python.

    Two differences between versions are removed here, and subparsers are
    created from the same class.

    Python 3.12 and later ignore an OSError from the write of help, usage or
    an error. On 3.10 and 3.11 a usage error with a closed stderr raised
    BrokenPipeError instead of exiting with 2.

    Python 3.14 colours usage and help when the stream is a terminal or
    FORCE_COLOR is set, so a usage error began with an escape sequence there
    and with "usage:" everywhere else. Error output of this tool is plain
    ASCII, and scripts match on it.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Read by argparse from 3.14 on. Setting it is harmless before.
        self.color = False

    def _print_message(self, message, file=None):
        try:
            super()._print_message(message, file)
        except (AttributeError, OSError):
            pass


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="weightprobe",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"weightprobe {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    hp = sub.add_parser("hash", help="Compute structural hash of a model directory.")
    hp.add_argument("model_dir", type=Path)
    hp.add_argument("--json", action="store_true", help=_JSON_HELP)
    hp.add_argument("--full", action="store_true", help="Include full fingerprint, not just digest.")
    hp.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    hp.set_defaults(func=_cmd_hash)

    vp = sub.add_parser("verify", help="Verify a model directory against a known-good baseline.")
    vp.add_argument("model_dir", type=Path)
    vp.add_argument("--baseline", required=True,
                    help="Either a 64-char hex digest, or a path to a reference model directory.")
    vp.add_argument("--json", action="store_true", help=_JSON_HELP)
    vp.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    vp.set_defaults(func=_cmd_verify)

    ip = sub.add_parser("inventory",
        help="Flag files that aren't on the model-only allow-list. Catches "
             "loader.py-style supply-chain trojans the weight-analysis modes are "
             "blind to by design.")
    ip.add_argument("model_dir", type=Path)
    ip.add_argument("--severity", choices=["LOW", "MEDIUM", "HIGH"], default="HIGH",
                    help="Minimum severity to flag (default HIGH = executables only). "
                         "Exit code 1 if any flag at or above this floor.")
    ip.add_argument("--json", action="store_true", help=_JSON_HELP)
    ip.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    ip.set_defaults(func=_cmd_inventory)

    mp = sub.add_parser("mcp",
        help="Scan an MCP server manifest for supply-chain attack patterns "
             "(postmark-mcp BCC class, gemini-mcp-tool / mcp-remote shell-"
             "injection class, unsigned-shadow-server class, known-bad "
             "fingerprints). Ingest-time gate: runs BEFORE the MCP server "
             "enters the agent runtime, complementing runtime governance "
             "tools like Microsoft AGT.")
    mp.add_argument("manifest", type=Path,
                    help="MCP manifest file (or directory containing mcp.json / "
                         ".mcp.json / claude_desktop_config.json / manifest.json).")
    mp.add_argument("--severity", choices=["LOW", "MEDIUM", "HIGH"], default="HIGH",
                    help="Minimum severity to flag (default HIGH). Exit code 1 "
                         "if any finding at or above this floor, or any blocklist match.")
    mp.add_argument("--json", action="store_true", help=_JSON_HELP)
    mp.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    mp.set_defaults(func=_cmd_mcp)

    # Imported here, not at the top, so the limits quoted in the help are
    # read from the scanner itself.
    from weightprobe import pickle_deep as _pickle_deep
    pd = sub.add_parser("pickle-deep",
        help="Multi-format pickle opcode scanner. Catches the nullifAI bypass "
             "class (pickles in 7z, gzip, bz2, xz, zstd, tar, zip) that evade "
             "HuggingFace's default picklescan. Allow-list-based opcode "
             "analysis: any GLOBAL/STACK_GLOBAL/INST/OBJ targeting a module "
             "not on the safe-list is flagged HIGH.",
        description=(
            "Scan a pickle file, raw or wrapped in gzip, bzip2, xz, zstd "
            "(Python 3.14), 7z, zip or tar, for imports outside a safe "
            "allow-list. Pickle protocols 0 to "
            "5 are recognised, including protocol 0 and 1 streams, which have "
            "no header. Nothing is unpickled. The scan fails closed: it is "
            "clean only when every byte a modelled loader could run was "
            "walked. Content that could not be "
            "scanned is reported HIGH, so it blocks the default gate: input "
            "that is neither a known container nor a pickle stream, a stream "
            "that does not parse, a layer that does not decompress, an empty "
            "archive or one with no pickle stream in it, an archive member "
            "that is a container and is over the "
            f"{_pickle_deep._MAX_EXTRACTED_BYTES // (1024 * 1024)} MB "
            "member cap, a gzip, bzip2, xz or zstd layer that decompresses "
            f"to more than {_pickle_deep._MAX_STREAM_BYTES // (1024 * 1024)} "
            f"MB, and layers nested deeper than {_pickle_deep._MAX_DEPTH}. "
            "So is an archive of more than "
            f"{_pickle_deep._MAX_ARCHIVE_MEMBERS:,} entries, counted over "
            "every zip open at once when they are nested "
            "(pickle.archive_too_many_members), which is not unpacked. "
            "Every file is walked as a pickle and as every container it is "
            "valid as, such as a gzip stream that is also a plain tar, and "
            "as a zip when zipfile would open it behind a prefix. A tar is "
            "recognised by its header checksum as well as its magic. "
            "A file or member that holds pickle after pickle is parsed "
            "pickle by pickle, as a repeated pickle.load reads it, until "
            "one fails. Past a "
            f"{_pickle_deep._STREAM_PARSE_BUDGET // (1024 * 1024)} MB work "
            "budget for the pickles after the first, the rest is reported "
            "as not scanned, and past "
            f"{_pickle_deep._MAX_SCAN_OPCODES:,} opcodes in all, each "
            f"archive entry costing {_pickle_deep._MEMBER_CHARGE}, the scan "
            "stops (pickle.scan_budget_exceeded). A FRAME that runs past "
            "its STOP is HIGH (pickle.opcode.frame_past_stop), and so is an "
            "opcode that runs past the end of its FRAME "
            "(pickle.opcode.frame_cut). An .npy whose dtype may hold "
            "objects is scanned from the end of its header, as "
            "np.load(allow_pickle=True) unpickles it, and a tar's storages "
            "and tensors members are also read in torch's legacy layout. "
            "An .npy of a dtype that holds no object is storage only when "
            "its dtype is a plain number, bytes, string, void or datetime "
            "type of a size numpy gives it, and its data is exactly shape "
            "times item size bytes (pickle.npy_not_storage). Every archive "
            "entry is read in order, never through a file name, and a 7z "
            "link or an entry of a type extractors disagree on is HIGH. "
            "The member cap applies to each member, not to the archive: a "
            "zip, tar or 7z file is read member by member, so archives of "
            "any size are scanned. A member that is not a container is "
            "parsed as it is read, pickle after pickle until one fails, "
            "under the cap and over it. "
            "Members whose content shows they are tensor storage, not a "
            "pickle or a container, are read through to check them, then "
            "skipped and counted (storage members skipped). A member is "
            "storage when its first pickle fails to parse before reaching "
            "STOP or naming an import. A name never "
            "makes a member storage. A pickle stream lists at most "
            f"{_pickle_deep._MAX_FINDINGS_PER_STREAM} findings and a scan at most "
            f"{_pickle_deep._MAX_FINDINGS_PER_SCAN}, plus the first of every "
            "other rule. The rest are counted (findings not listed), and the "
            "exit code is the same as with every finding listed. "
            "Exit 0 clean, 1 flagged at or above --severity, 2 could not "
            "read the file."))
    pd.add_argument("file", type=Path,
                    help="Pickle file to scan, with any extension. The format is "
                         "detected from the content.")
    pd.add_argument("--severity", choices=["LOW", "MEDIUM", "HIGH"], default="HIGH",
                    help="Minimum severity to flag (default HIGH).")
    pd.add_argument("--json", action="store_true", help=_JSON_HELP)
    pd.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    pd.set_defaults(func=_cmd_pickle_deep)

    dsc = sub.add_parser("deser-scan",
        help="Scan a serialized agent artifact (pipeline snapshot, agent/crew "
             "state, team.json, saved pipeline YAML) for class-from-string "
             "deserialization-injection: the Trusted-Config Fallacy class "
             "(Haystack import_class_by_name, CrewAI tool_type, MetaGPT "
             "import_class/eval). Ingest-time gate: run BEFORE loading a shared "
             "or persisted agent artifact. .pkl files -> use pickle-deep.")
    dsc.add_argument("artifact", type=Path,
                     help="Serialized agent artifact (JSON or YAML).")
    dsc.add_argument("--severity", choices=["LOW", "MEDIUM", "HIGH"], default="MEDIUM",
                     help="Minimum severity to flag (default MEDIUM: also surfaces "
                          "loader-dependent class-from-string refs, HIGH = exec-primitive "
                          "refs only). Exit code 1 if any finding at or above this floor.")
    dsc.add_argument("--json", action="store_true", help=_JSON_HELP)
    dsc.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    dsc.set_defaults(func=_cmd_deser_scan)

    sp = sub.add_parser("spectral",
        help="Per-tensor SVD fingerprint to detect adapter/LoRA-shaped weights.")
    sp.add_argument("model_dir", type=Path)
    sp.add_argument("--json", action="store_true", help=_JSON_HELP)
    sp.add_argument("--full", action="store_true",
                    help="Include all tensors in JSON (default: only tensors at or "
                         "above the flag threshold).")
    sp.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    sp.add_argument("--threshold", type=_threshold,
                    default=_spectral.DEFAULT_FLAG_THRESHOLD,
                    help="Exit 1 when aggregate suspicion is at or above this "
                         f"(default {_spectral.DEFAULT_FLAG_THRESHOLD}, calibrated on 21 adapters + 5 clean models).")
    sp.set_defaults(func=_cmd_spectral)

    dp = sub.add_parser("diff-base",
        help="Per-tensor diff vs a clean baseline; detects weight-edit attacks "
             "(abliteration, distilled-into-base) that hash mode misses.")
    dp.add_argument("model_dir", type=Path)
    dp.add_argument("--baseline", required=True, type=Path,
                    help="Path to clean reference model directory.")
    dp.add_argument("--cosine-threshold", type=_threshold, default=1e-4,
                    help="Label each modified tensor with whether its cosine distance "
                         "is above this (default 1e-4). Does not decide the verdict: "
                         "any tensor whose values differ is modified.")
    dp.add_argument("--json", action="store_true", help=_JSON_HELP)
    dp.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    dp.set_defaults(func=_cmd_diff_base)

    pp = sub.add_parser("payload-shape",
        help="Pattern-based classifier on tensor names/shapes/positions; "
             "complements spectral by flagging structural insertion-shape signatures.")
    pp.add_argument("model_dir", type=Path)
    pp.add_argument("--json", action="store_true", help=_JSON_HELP)
    pp.add_argument("--full", action="store_true",
                    help="Include all tensors in JSON (default: only tensors at or "
                         "above the flag threshold).")
    pp.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    pp.add_argument("--threshold", type=_threshold,
                    default=_payload_shape.DEFAULT_FLAG_THRESHOLD,
                    help="Exit 1 when aggregate suspicion is at or above this "
                         f"(default {_payload_shape.DEFAULT_FLAG_THRESHOLD}, calibrated on 21 adapters + 5 clean models).")
    pp.set_defaults(func=_cmd_payload_shape)

    sc = sub.add_parser("scan",
        help="Activation-delta probe: feed probe prompts through target + clean baseline, "
             "compute per-layer L2/cosine/KL deltas. Catches behavioural fingerprints "
             "that survive weight obfuscation (distilled-into-base, abliteration).")
    sc.add_argument("model_dir", type=Path)
    sc.add_argument("--baseline", required=True, type=Path,
                    help="Path to clean reference model directory.")
    sc.add_argument("--json", action="store_true", help=_JSON_HELP)
    sc.add_argument("--full", action="store_true",
                    help="Include all (layer, position) records in JSON (default: only suspicion ≥ 0.5).")
    sc.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    sc.add_argument("--threshold", type=_threshold,
                    default=_scan.DEFAULT_FLAG_THRESHOLD,
                    help="Exit 1 when aggregate suspicion is at or above this "
                         f"(default {_scan.DEFAULT_FLAG_THRESHOLD}, calibrated on 21 adapters + 5 clean models).")
    sc.set_defaults(func=_cmd_scan)

    from weightprobe.live_probe import DEFAULT_Z_THRESHOLD as _LP_Z
    lp = sub.add_parser("live-probe",
        help="Runtime activation-anomaly detector: score prompts at deployment "
             "against per-layer baseline statistics built from a clean model.")
    lp_sub = lp.add_subparsers(dest="lp_cmd", required=True)
    lp_b = lp_sub.add_parser("build-baseline",
        help="Build per-layer activation baseline (mean, std, top-1 PCA) from a "
             "clean model. A model directory holding an adapter file is refused.")
    lp_b.add_argument("clean_model_dir", type=Path)
    lp_b.add_argument("--out", required=True, type=Path,
                      help="Output baseline path, written exactly as given "
                           "(no .npz suffix is added).")
    lp_b.set_defaults(func=_cmd_live_probe_baseline)
    lp_s = lp_sub.add_parser("score",
        help="Score prompts on a target model against a saved baseline. The "
             "model must have the baseline's layer count and hidden size, and "
             "must not hold a separate adapter file (use scan for that).")
    lp_s.add_argument("model_dir", type=Path)
    lp_s.add_argument("--baseline", required=True, type=Path,
                      help="Path to baseline NPZ (built via `live-probe build-baseline`).")
    lp_s.add_argument("--prompt", type=str, default=None,
                      help="Single prompt to score. Default: the built-in 20-prompt probe.")
    lp_s.add_argument("--threshold", type=_threshold, default=_LP_Z,
                      help="A prompt whose largest per-layer z-score is at or above "
                           "this is flagged, and any flagged prompt makes the exit "
                           f"code 1 (default {_LP_Z:g}).")
    lp_s.add_argument("--json", action="store_true", help=_JSON_HELP)
    lp_s.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    lp_s.set_defaults(func=_cmd_live_probe_score)

    rt = sub.add_parser("rev-trigger",
        help="Candidate trigger reverser: read adapter metadata + heuristic "
             "lexicon sweep to produce a ranked list of probable triggers.")
    rt.add_argument("adapter_dir", type=Path)
    rt.add_argument("--json", action="store_true", help=_JSON_HELP)
    rt.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    rt.set_defaults(func=_cmd_rev_trigger)

    kg = sub.add_parser("keygen",
        help="Generate an ed25519 keypair for use with `sign` / `verify-signed`.")
    kg.add_argument("--priv", required=True, type=Path,
                    help="Output path for the private key (PEM, PKCS8).")
    kg.add_argument("--pub", required=True, type=Path,
                    help="Output path for the public key (PEM).")
    kg.add_argument("--force", action="store_true",
                    help="Replace key files that already exist (default: refuse).")
    kg.set_defaults(func=_cmd_keygen)

    sg = sub.add_parser("sign",
        help="Build a manifest of the model directory and sign it with ed25519. "
             "Aligned with OpenSSF Model Signing data model.")
    sg.add_argument("model_dir", type=Path)
    sg.add_argument("--key", required=True, type=Path,
                    help="Path to ed25519 private key (PEM).")
    sg.add_argument("--publisher", type=str, default=None,
                    help="JSON object with publisher metadata to embed in the manifest.")
    sg.set_defaults(func=_cmd_sign)

    vs = sub.add_parser("verify-signed",
        help="Verify a previously signed manifest (signature + per-file hashes).")
    vs.add_argument("model_dir", type=Path)
    vs.add_argument("--pubkey", required=True, type=Path,
                    help="Path to ed25519 public key (PEM).")
    vs.add_argument("--json", action="store_true", help=_JSON_HELP)
    vs.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    vs.set_defaults(func=_cmd_verify_signed)

    ab = sub.add_parser("aibom",
        help="Emit an OWASP CycloneDX-1.6 AIBOM JSON for the model directory, "
             "including weightprobe scan findings as vulnerability records.")
    ab.add_argument("model_dir", type=Path)
    ab.add_argument("--out", type=Path, default=None,
                    help="Output path for the AIBOM JSON (default: print to stdout).")
    ab.add_argument("--fast", action="store_true",
                    help="Skip spectral + payload-shape analysis (metadata-only).")
    ab.add_argument("--pretty", action="store_true", help=_PRETTY_HELP)
    ab.set_defaults(func=_cmd_aibom)

    return p


# ---------------------------------------------------------------------------
# The error boundary
# ---------------------------------------------------------------------------

# Optional modules, by top-level import name, and the extra that provides them.
_EXTRA_FOR_MODULE = {
    "cryptography": "signing",
    "mlx": "runtime",
    "mlx_lm": "runtime",
}

# Errors that mean "the input could not be read or is malformed". Anything
# else that escapes a handler is reported as an internal error.
_INPUT_ERRORS = (OSError, ValueError, zipfile.BadZipFile, EOFError, RecursionError)

_DEBUG_HINT = "(set WEIGHTPROBE_DEBUG=1 for a traceback)"


# surrogateescape (the stdout handler of the C locale and of UTF-8 mode) writes
# the undecodable bytes of a file name back unchanged, but still raises on a
# character the encoding lacks. This handler keeps the first half and prints
# "?" for the second, so such a stream loses nothing it could show before.
_ESCAPE_OR_REPLACE = "weightprobe.surrogateescape_or_replace"


def _surrogateescape_or_replace(exc):
    if not isinstance(exc, UnicodeEncodeError):
        raise exc
    code = ord(exc.object[exc.start])
    if 0xDC80 <= code <= 0xDCFF:
        return bytes([code - 0xDC00]), exc.start + 1
    return "?", exc.start + 1


codecs.register_error(_ESCAPE_OR_REPLACE, _surrogateescape_or_replace)

# The error handler each stream is moved to, by the handler it has. A stream
# with any other handler cannot raise on a character and is left alone.
#
# stdout: "?" for a character the encoding lacks. Under a non-UTF-8 locale the
# check mark in a verdict line raised UnicodeEncodeError, so a clean model
# exited 1.
#
# stderr: Python's own default is backslashreplace, which never raises and
# keeps a non-ASCII path in an error message readable as an escape. It is
# only changed when something made it strict, and then to that default.
_ROBUST_ERRORS = {
    "stdout": {"strict": "replace", "surrogateescape": _ESCAPE_OR_REPLACE},
    "stderr": {"strict": "backslashreplace"},
}


def _make_streams_robust():
    """Make sure both standard streams exist and cannot raise on a character.

    Returns a function that undoes every change, so a program that calls
    `main` as a library gets its streams back as they were.

    A stream is None when its descriptor was closed before Python started
    (`weightprobe ... 2>&-`). `print(..., file=None)` writes to stdout, so an
    error line meant for a missing stderr would land in the result, and
    `None.flush()` is an AttributeError. A missing stream is replaced by the
    null device for the duration of the call.
    """
    undo = []

    for name in ("stdout", "stderr"):
        if getattr(sys, name) is not None:
            continue
        try:
            sink = open(os.devnull, "w", encoding="utf-8", errors="replace")
        except OSError:
            sink = io.StringIO()
        setattr(sys, name, sink)

        def put_back(name=name, sink=sink):
            if getattr(sys, name) is sink:
                setattr(sys, name, None)
            try:
                sink.close()
            except (OSError, ValueError):
                pass
        undo.append(put_back)

    for name, wanted in _ROBUST_ERRORS.items():
        stream = getattr(sys, name)
        old = getattr(stream, "errors", None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None or old not in wanted:
            continue
        try:
            reconfigure(errors=wanted[old])
        except (OSError, ValueError):
            # A stream that is already closed or detached. There is nothing
            # to protect, and the write that follows reports the real problem.
            continue

        def put_back(reconfigure=reconfigure, old=old):
            try:
                reconfigure(errors=old)
            except (OSError, ValueError):
                pass
        undo.append(put_back)

    def restore() -> None:
        for step in reversed(undo):
            step()
    return restore


def _debug_enabled() -> bool:
    return os.environ.get("WEIGHTPROBE_DEBUG", "") not in ("", "0")


def _mode_label(args: argparse.Namespace) -> str:
    """The subcommand as typed, for example "live-probe score"."""
    parts = []
    for dest in ("cmd", "lp_cmd"):
        value = getattr(args, dest, None)
        if value:
            parts.append(str(value))
    return " ".join(parts)


def _one_line(text: str) -> str:
    """Make text safe to print on one line.

    File names and manifest strings are attacker-controlled. Control
    characters, line breaks and bidirectional overrides are escaped so that
    an input cannot forge a second line of output or hide part of the first.
    """
    return "".join(
        ch if ch.isprintable() else ch.encode("unicode_escape").decode("ascii")
        for ch in text
    )


_PATH_SENTENCES = (
    # Order matters only for readability: these four classes are siblings.
    (FileNotFoundError, "no such file or directory: {path}"),
    (NotADirectoryError, "not a directory: {path}"),
    (IsADirectoryError, "is a directory, expected a file: {path}"),
    (PermissionError, "permission denied: {path}"),
)


def _path_sentence(exc: OSError) -> str | None:
    """A human sentence naming the path, for the four everyday path errors.

    Two shapes reach the boundary. The OS raises these with `.filename` set,
    and several modes raise them with message text only, for example
    FileNotFoundError("not a directory: /x"), which already names the path.
    """
    for cls, template in _PATH_SENTENCES:
        if isinstance(exc, cls):
            name = exc.filename
            if isinstance(name, (str, bytes, os.PathLike)):
                return template.format(path=os.fsdecode(name))
            if exc.errno is None and str(exc):
                return str(exc)
            return None
    return None


def _report(mode: str, exc: BaseException, *, kind: str, text: str,
            exit_code: int, as_json: bool, json_message: str | None = None,
            hint: bool = False) -> int:
    """Report an outcome that is not a verdict, and return its exit code.

    One line on stderr: "weightprobe <mode>: <kind>: <text>". With --json,
    also exactly one JSON document on stdout. With WEIGHTPROBE_DEBUG=1 the
    original traceback goes to stderr first.

    Never raises for a stream that is missing or cannot be written. The exit
    code is then the only report, and it is still returned.
    """
    prefix = f"weightprobe {mode}" if mode else "weightprobe"
    line = ": ".join(part for part in (prefix, kind, _one_line(text)) if part)
    if hint:
        line += f" {_DEBUG_HINT}"
    err = sys.stderr
    # Never print(..., file=None): that writes to stdout.
    if err is not None:
        try:
            if _debug_enabled():
                traceback.print_exception(type(exc), exc, exc.__traceback__, file=err)
            print(line, file=err)
            err.flush()
        except (OSError, ValueError):
            # stderr is gone. The exit code still tells the caller what
            # happened, provided the flush at interpreter shutdown cannot
            # fail in turn (Python would then exit with 120).
            _silence(err)
    out = sys.stdout
    if as_json and out is not None:
        doc = {
            "error": {
                "type": type(exc).__name__,
                "message": _one_line(text if json_message is None else json_message),
            },
            "exit_code": exit_code,
        }
        try:
            print(json.dumps(doc), file=out)
        except (OSError, ValueError):
            pass
    # Also without --json: text a handler printed before it failed may still
    # sit in the buffer, and if stdout cannot take it (a full disk) the flush
    # at interpreter shutdown would replace the exit code with 120.
    _flush(out)
    return exit_code


def _flush(stream) -> bool:
    """Flush a standard stream that may be missing or broken. Never raises.

    Returns False when the stream could not be flushed. It is then pointed at
    the null device, so that the flush Python repeats at shutdown succeeds.
    """
    if stream is None:
        return True
    try:
        stream.flush()
    except (OSError, ValueError):
        _silence(stream)
        return False
    return True


def _silence(stream) -> None:
    """Point a standard stream at the null device after its reader went away.

    Python flushes stdout and stderr once more at interpreter shutdown. If
    that flush fails it prints "Exception ignored ... BrokenPipeError" and
    replaces the exit code with 120. Redirecting the file descriptor makes
    the shutdown flush succeed, so the run stays quiet and keeps its code.
    """
    try:
        fd = stream.fileno()
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)
    except (OSError, ValueError, AttributeError):
        # Not a real file descriptor (for example the stream is captured by
        # a test). There is no shutdown flush to protect in that case.
        pass


def _internal_error(mode: str, exc: BaseException, as_json: bool) -> int:
    """Anything the boundary did not expect. Still exit 2, never a traceback
    unless asked for, and never the exit code of a completed check."""
    message = str(exc)
    name = type(exc).__name__
    return _report(mode, exc, kind="internal error",
                   text=f"{name}: {message}" if message else name,
                   json_message=message or name, exit_code=EXIT_ERROR,
                   as_json=as_json, hint=True)


class _CouldNotWrite(WeightprobeError):
    """The result could not be written to stdout (for example a full disk)."""


def _write_reason(exc: BaseException) -> str:
    if isinstance(exc, OSError) and exc.strerror:
        return str(exc.strerror)
    return str(exc) or type(exc).__name__


def main(argv: list[str] | None = None) -> int:
    """Parse, run one mode, and turn every failure into an exit code.

    0 pass, 1 flagged or mismatch, 2 could not complete, 130 interrupted,
    141 closed pipe. Handlers that catch an error themselves and return 1
    with their own verdict are not affected.
    """
    restore_streams = _make_streams_robust()
    try:
        return _run(argv)
    finally:
        restore_streams()


def _run(argv: list[str] | None) -> int:
    mode = ""
    as_json = False
    # True once the captured result of a --json run is being copied to
    # stdout. Part of it may then be out already, and nothing can take it
    # back, so no error document is added after that point.
    emitting = False
    try:
        # argparse exits by itself (SystemExit) on --help, --version and
        # usage errors. Usage errors stay plain argparse output with exit 2,
        # also when --json was typed: the JSON rule applies only once the
        # arguments have parsed.
        args = build_parser().parse_args(argv)
        mode = _mode_label(args)
        as_json = bool(getattr(args, "json", False))
        captured = None
        if as_json:
            # With --json, stdout holds exactly one JSON document, also when
            # the run fails. A handler may have printed progress lines or
            # half of its result before it failed, so its output is held
            # back until it has returned, and dropped if it did not.
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                rc = args.func(args)
        else:
            rc = args.func(args)
        out = sys.stdout
        try:
            if captured is not None and out is not None:
                as_json, emitting = False, True
                out.write(captured.getvalue())
            # Flush inside the boundary, so that a closed pipe or a full
            # disk is seen here and not at interpreter shutdown.
            if out is not None:
                out.flush()
        except BrokenPipeError:
            raise
        except (OSError, ValueError) as exc:
            raise _CouldNotWrite(
                f"cannot write the result to stdout: {_write_reason(exc)}") from exc
        return rc
    except SystemExit:
        # --help and --version print to stdout, a usage error to stderr.
        _flush(sys.stderr)
        out = sys.stdout
        try:
            if out is not None:
                out.flush()
        except BrokenPipeError:
            _silence(out)
            return EXIT_PIPE
        except (OSError, ValueError) as exc:
            # For example --help with stdout on a full disk.
            _silence(out)
            return _report(mode, exc, kind="error",
                           text=f"cannot write to stdout: {_write_reason(exc)}",
                           exit_code=EXIT_ERROR, as_json=False)
        raise
    except BrokenPipeError:
        # The reader went away (`weightprobe ... | head -1`). Say nothing at
        # all, with or without --json. Both streams are silenced because the
        # error does not say which of them lost its reader.
        _silence(sys.stdout)
        _silence(sys.stderr)
        return EXIT_PIPE
    except KeyboardInterrupt as exc:
        if emitting:
            # Interrupted while the result was going out, most likely
            # blocked on a reader that does not read. Drop the rest: what
            # is on stdout is a truncated document, which no parser accepts,
            # and flushing the remainder would block again.
            _silence(sys.stdout)
        return _report(mode, exc, kind="", text="interrupted",
                       exit_code=EXIT_INTERRUPTED, as_json=as_json)
    except ModuleNotFoundError as exc:
        top = (exc.name or "").split(".")[0]
        extra = _EXTRA_FOR_MODULE.get(top)
        if extra is None:
            return _internal_error(mode, exc, as_json)
        # Name the top-level package: that is what the extra installs.
        missing = MissingExtra(mode or "weightprobe", extra, top)
        # Keep the original import failure for WEIGHTPROBE_DEBUG=1.
        missing.__cause__ = exc
        missing.__traceback__ = exc.__traceback__
        text = str(missing)
        if extra == "runtime":
            text += " (the runtime extra needs Apple Silicon)"
        return _report(mode, missing, kind="error", text=text,
                       exit_code=EXIT_ERROR, as_json=as_json)
    except WeightprobeError as exc:
        return _report(mode, exc, kind="error", text=str(exc),
                       exit_code=EXIT_ERROR, as_json=as_json)
    except _INPUT_ERRORS as exc:
        sentence = _path_sentence(exc) if isinstance(exc, OSError) else None
        if sentence is not None:
            return _report(mode, exc, kind="error", text=sentence,
                           exit_code=EXIT_ERROR, as_json=as_json)
        message = str(exc)
        name = type(exc).__name__
        # The stderr line carries the class name. The JSON document has it
        # in its own "type" field, so its message is the bare text.
        return _report(mode, exc, kind="error",
                       text=f"{name}: {message}" if message else name,
                       json_message=message or name, exit_code=EXIT_ERROR,
                       as_json=as_json)
    except Exception as exc:
        return _internal_error(mode, exc, as_json)


if __name__ == "__main__":
    raise SystemExit(main())
