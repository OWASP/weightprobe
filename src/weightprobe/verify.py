"""Verify mode - compare a target model directory to a known-good baseline.

Two ways to specify the baseline:
  1. By hash digest (vendor-published structural hash). A value of exactly
     64 hex characters is always a digest, compared without regard to case,
     even when a directory of that name exists in the working directory.
  2. By reference directory (local known-good copy). Any other value must
     name an existing directory.

An empty baseline, a value that is neither, and a target or baseline with no
tensors are errors (WeightprobeError, exit 2), never a verdict: a structural
hash that covers no weights cannot attest anything.

Returns a verification report identifying:
  - Match / mismatch verdict
  - If mismatched, the structural diff (added / removed / changed tensors,
    config field deltas, adapter presence)
"""
from __future__ import annotations

import os
import re
import stat
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from weightprobe.errors import CouldNotRead, WeightprobeError
from weightprobe.hash import compute_hash, structural_fingerprint  # noqa: F401 (re-exported since 0.1)

_DIGEST_RE = re.compile(r"[0-9a-fA-F]{64}")


@dataclass
class VerifyResult:
    """Outcome of a verify check. `match` is the bottom-line verdict."""
    match: bool
    target_hash: str
    baseline_hash: str
    target_dir: str
    baseline_source: str  # "digest" or path
    diff: dict[str, Any]

    def to_dict(self) -> dict:
        return asdict(self)


def _diff_fingerprints(target: dict, baseline: dict) -> dict[str, Any]:
    """Compute a structured diff between two structural fingerprints."""
    diff: dict[str, Any] = {}

    # Adapter presence delta
    if target.get("has_adapter") != baseline.get("has_adapter"):
        diff["adapter_presence_changed"] = {
            "target": target.get("has_adapter"),
            "baseline": baseline.get("has_adapter"),
        }

    # Total tensor count delta
    if target.get("total_tensors") != baseline.get("total_tensors"):
        diff["total_tensors_changed"] = {
            "target": target.get("total_tensors"),
            "baseline": baseline.get("total_tensors"),
        }

    # Config field-level delta
    cfg_t = target.get("config") or {}
    cfg_b = baseline.get("config") or {}
    cfg_diff = {}
    for k in sorted(set(cfg_t) | set(cfg_b)):
        if cfg_t.get(k) != cfg_b.get(k):
            cfg_diff[k] = {"target": cfg_t.get(k), "baseline": cfg_b.get(k)}
    if cfg_diff:
        diff["config_changed"] = cfg_diff

    # Safetensors files: added / removed / per-file inventory delta
    t_files = {f["filename"]: f for f in target.get("safetensors", [])}
    b_files = {f["filename"]: f for f in baseline.get("safetensors", [])}
    added = sorted(set(t_files) - set(b_files))
    removed = sorted(set(b_files) - set(t_files))
    if added:
        diff["safetensors_added"] = added
    if removed:
        diff["safetensors_removed"] = removed
    inventory_diff = {}
    for fname in sorted(set(t_files) & set(b_files)):
        t_inv = set((n, tuple(s), d) for n, s, d in t_files[fname]["tensors"])
        b_inv = set((n, tuple(s), d) for n, s, d in b_files[fname]["tensors"])
        if t_inv != b_inv:
            tensors_added = sorted(list(t_inv - b_inv))
            tensors_removed = sorted(list(b_inv - t_inv))
            inventory_diff[fname] = {
                "tensors_added": tensors_added[:20],
                "tensors_removed": tensors_removed[:20],
                "added_count": len(tensors_added),
                "removed_count": len(tensors_removed),
            }
    if inventory_diff:
        diff["safetensors_inventory_changed"] = inventory_diff

    # Adapter files by name (presence alone is covered above)
    if (target.get("adapters") or []) != (baseline.get("adapters") or []) \
            and "adapter_presence_changed" not in diff:
        diff["adapters_changed"] = {
            "target": target.get("adapters"),
            "baseline": baseline.get("adapters"),
        }

    # Shard index: a remap of tensors to shards changes nothing else
    for key in ("shard_index", "nested_shard_indexes"):
        if target.get(key) != baseline.get(key):
            diff[f"{key}_changed"] = _index_delta(target.get(key), baseline.get(key))

    # Anything else in the fingerprint that differs is still named, so a
    # MISMATCH never comes with an empty diff.
    itemised = {"adapters", "has_adapter", "total_tensors", "config",
                "safetensors", "shard_index", "nested_shard_indexes"}
    other = sorted(k for k in set(target) | set(baseline)
                   if k not in itemised and target.get(k) != baseline.get(k))
    if other:
        diff["other_fields_changed"] = other
    if not diff and target != baseline:
        # Same files and same counts, but the tensor lists differ in a way the
        # set comparison above cannot see (for example a duplicated entry).
        diff["other_fields_changed"] = ["safetensors"]

    return diff


def _index_delta(target: Any, baseline: Any) -> dict[str, Any]:
    """What changed between two shard index records (or lists of them)."""
    if not (isinstance(target, dict) and isinstance(baseline, dict)):
        def name(v: Any) -> Any:
            if isinstance(v, dict):
                return v.get("filename")
            if isinstance(v, list):
                return [x.get("filename") for x in v if isinstance(x, dict)]
            return v
        return {"target": name(target), "baseline": name(baseline)}
    t_map = dict(target.get("weight_map") or [])
    b_map = dict(baseline.get("weight_map") or [])
    moved = sorted(k for k in set(t_map) & set(b_map) if t_map[k] != b_map[k])
    delta: dict[str, Any] = {}
    if target.get("filename") != baseline.get("filename"):
        delta["filename"] = {"target": target.get("filename"),
                             "baseline": baseline.get("filename")}
    if moved:
        delta["tensors_moved"] = moved[:20]
        delta["moved_count"] = len(moved)
    added = sorted(set(t_map) - set(b_map))
    removed = sorted(set(b_map) - set(t_map))
    if added:
        delta["entries_added"] = added[:20]
    if removed:
        delta["entries_removed"] = removed[:20]
    if target.get("total_size") != baseline.get("total_size"):
        delta["total_size"] = {"target": target.get("total_size"),
                               "baseline": baseline.get("total_size")}
    if not delta:
        delta["note"] = "index records differ"
    return delta


def _require_tensors(fp: dict, which: str, where: str) -> None:
    if not fp.get("total_tensors"):
        raise WeightprobeError(
            f"{which} {where} has no tensors (no safetensors file, or only empty "
            "ones): its structural hash covers no weights, so there is nothing "
            "to verify"
        )


def _baseline_kind(baseline: str | Path) -> str:
    """'digest' or 'dir' for a baseline argument, or raise WeightprobeError.

    A str of exactly 64 hex characters is a digest, always. It used to lose to
    a directory of the same name in the working directory, so a pull request
    that added such a directory decided what the model was compared with.
    """
    if isinstance(baseline, str):
        if baseline == "":
            raise WeightprobeError(
                "baseline is empty: give a 64-hex digest or a reference "
                "directory (an unset variable in --baseline \"$PIN\" does this)"
            )
        if _DIGEST_RE.fullmatch(baseline):
            return "digest"
    try:
        st = os.stat(baseline)
    except FileNotFoundError:
        st = None
    except NotADirectoryError:
        st = None
    except ValueError:
        st = None
    except OSError as exc:
        raise CouldNotRead(
            f"cannot read baseline {os.fspath(baseline)}: "
            f"{exc.strerror or type(exc).__name__}"
        ) from exc
    if st is None or not stat.S_ISDIR(st.st_mode):
        raise WeightprobeError(
            f"baseline {os.fspath(baseline)!r} is neither a 64-hex digest nor a "
            "directory"
        )
    return "dir"


def verify(
    target_dir: Path,
    baseline: str | Path,
) -> VerifyResult:
    """Verify a target model directory against a baseline.

    `baseline` is either:
      - a str of exactly 64 hex characters, any case: a digest (compares
        hashes only, no diff possible)
      - a path to a reference model directory (compares + computes diff)

    Raises WeightprobeError for an empty baseline, one that is neither a
    digest nor an existing directory, and when the target or the baseline
    directory has no tensors. Raises CouldNotRead when either directory
    cannot be read.
    """
    kind = _baseline_kind(baseline)
    target_dir = Path(target_dir).resolve()
    target_hash, target_fp = compute_hash(target_dir)
    _require_tensors(target_fp, "target", str(target_dir))

    if kind == "digest":
        pinned = str(baseline).lower()
        return VerifyResult(
            match=(target_hash == pinned),
            target_hash=target_hash,
            baseline_hash=pinned,
            target_dir=str(target_dir),
            baseline_source="digest",
            diff={"note": "diff unavailable when baseline is digest-only"},
        )

    baseline_dir = Path(baseline).resolve()
    baseline_hash, baseline_fp = compute_hash(baseline_dir)
    _require_tensors(baseline_fp, "baseline", str(baseline_dir))
    diff = _diff_fingerprints(target_fp, baseline_fp)

    return VerifyResult(
        match=(target_hash == baseline_hash),
        target_hash=target_hash,
        baseline_hash=baseline_hash,
        target_dir=str(target_dir),
        baseline_source=str(baseline_dir),
        diff=diff,
    )
