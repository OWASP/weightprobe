"""Structural hash — fingerprint a model directory by its parameter
*structure*, NOT by its parameter *values*.

The structural hash is a canonical representation of:
  (a) every safetensors file's tensor inventory: tensor name + shape + dtype
  (b) the model's architecture-relevant config.json fields (excluding
      training-time and runtime-hint fields that vary across checkpoints
      of the same architecture)
  (c) presence of an adapter file (`adapter.safetensors`) with its
      tensor inventory included

What it deliberately does NOT include:
  - tensor weight values (those vary per checkpoint of the same model)
  - tokenizer files (vocab + merges, separate concern)
  - generation_config (runtime, not architecture)
  - README, LICENSE, etc.

Two checkpoints of the same model trained on different data should
produce the SAME structural hash. Two model dirs that differ in
architecture (different num_layers, different hidden_size) should
produce DIFFERENT structural hashes. A clean base + an inserted
adapter should produce DIFFERENT structural hashes - that's the
detection signal.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any


# Config.json fields that are runtime/training-time and should NOT
# affect the structural hash. Add to this list as new model families
# introduce non-architectural fields.
EXCLUDED_CONFIG_FIELDS = {
    "transformers_version",
    "_name_or_path",
    "_commit_hash",
    "use_cache",
    "torch_dtype",  # storage dtype, not architectural - model can load in any dtype
    "auto_map",  # HF runtime hint
    "attn_implementation",  # runtime backend choice
}


# The safetensors format caps the JSON header at 100 MB. We enforce that cap
# and the file's own length before using the declared size as a read size,
# because both are attacker-controlled and `f.read(n)` allocates n bytes.
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def read_safetensors_header(path: Path) -> dict[str, dict]:
    """Parse a safetensors file's JSON header without loading any tensor data.

    Format: first 8 bytes are little-endian uint64 = header byte length;
    next N bytes are the JSON header. Per-tensor entries: name -> {dtype, shape, data_offsets}.

    The declared header length comes from the file, so it is hostile input.
    It is validated against the format's 100 MB cap and against the actual
    file size before it is ever passed to `read()`; otherwise a file whose
    first eight bytes say 2**63 asks Python to allocate eight exabytes.

    Raises `ValueError` on anything malformed. That is deliberate: this
    function is pointed at untrusted models by design, and a malformed file
    must fail loudly rather than return `{}`, which every caller would read
    as "this file contains no tensors".

    Known residual: a header that is a *valid* JSON object still expands when
    parsed, and `json.loads` offers no way to bound that. Measured at roughly
    18x for an object of many short unique keys, so the 100 MB cap admits
    about 1.8 GB of peak memory in the worst case. Top-level arrays, the
    cheaper ~26x payload, are rejected before parsing. Lowering the cap below
    the format's own limit would reject valid files, so this is documented
    rather than fixed.
    """
    with open(path, "rb") as f:
        size_bytes = f.read(8)
        if len(size_bytes) != 8:
            raise ValueError(
                f"{path}: truncated safetensors file - got {len(size_bytes)} bytes "
                "where an 8-byte header length was expected"
            )
        header_size = struct.unpack("<Q", size_bytes)[0]
        file_size = os.fstat(f.fileno()).st_size
        if header_size == 0:
            raise ValueError(f"{path}: safetensors header length is zero")
        if header_size > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"{path}: safetensors header declares {header_size} bytes, above "
                f"the {MAX_SAFETENSORS_HEADER_BYTES}-byte format cap"
            )
        if header_size > file_size - 8:
            raise ValueError(
                f"{path}: safetensors header declares {header_size} bytes but only "
                f"{max(file_size - 8, 0)} bytes follow the length prefix"
            )
        header_bytes = f.read(header_size)
    if len(header_bytes) != header_size:
        raise ValueError(
            f"{path}: read {len(header_bytes)} header bytes, expected {header_size}"
        )
    # Reject a non-object header *before* parsing it. The format requires a
    # JSON object, and a top-level array is the cheapest parse-amplification
    # payload there is - `[[],[],...]` expands roughly 26x into Python
    # objects, so checking the type only after `json.loads` would pay the
    # allocation before refusing it. Scanning a bounded prefix keeps this
    # check itself cheap; no legitimate header opens with 64 bytes of
    # whitespace.
    probe = header_bytes[:64].lstrip(b" \t\r\n")
    if not probe.startswith(b"{"):
        raise ValueError(
            f"{path}: safetensors header must be a JSON object, but it begins "
            f"with {probe[:1]!r}"
        )
    try:
        header = json.loads(header_bytes)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: safetensors header is not valid JSON: {exc}") from exc
    except RecursionError as exc:
        # Deeply nested JSON blows the interpreter stack rather than failing
        # to parse. The docstring promises ValueError for malformed input, so
        # normalise it instead of letting a RecursionError escape.
        raise ValueError(
            f"{path}: safetensors header is nested too deeply to parse"
        ) from exc
    # Unreachable while the prefix check above stands: anything that opens
    # with `{` and parses is a dict. Retained deliberately so that loosening
    # or removing that check cannot silently hand callers a non-mapping.
    if not isinstance(header, dict):
        raise ValueError(
            f"{path}: safetensors header is a JSON {type(header).__name__}, "
            "expected an object"
        )
    header.pop("__metadata__", None)  # free-form, not architectural
    return header


def _filter_config(config: dict) -> dict:
    """Strip non-architectural fields from a model config dict."""
    return {k: v for k, v in sorted(config.items()) if k not in EXCLUDED_CONFIG_FIELDS}


def _safetensors_inventory(path: Path) -> list[tuple[str, list[int], str]]:
    """Return a sorted list of (tensor_name, shape, dtype) tuples for one
    safetensors file."""
    header = read_safetensors_header(path)
    inv = sorted(
        (name, list(t["shape"]), t["dtype"])
        for name, t in header.items()
    )
    return inv


def structural_fingerprint(model_dir: Path) -> dict[str, Any]:
    """Build a canonical structural fingerprint of a model directory.

    Returns a dict suitable for JSON serialization (and hashing).
    The same directory should produce the same fingerprint across runs.
    Different model architectures should produce different fingerprints.
    The presence of an adapter file changes the fingerprint.
    """
    model_dir = Path(model_dir).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"not a directory: {model_dir}")

    fp: dict[str, Any] = {
        "weightprobe_version": "0.1.0",
        "fingerprint_kind": "structural-v1",
    }

    # 1. Architecture config (excluding runtime/training fields)
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        fp["config"] = _filter_config(cfg)
    else:
        fp["config"] = None

    # 2. Per-safetensors-file tensor inventory (sorted for determinism)
    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    fp["safetensors"] = []
    for st_path in safetensors_files:
        rel = st_path.name
        inventory = _safetensors_inventory(st_path)
        fp["safetensors"].append({
            "filename": rel,
            "n_tensors": len(inventory),
            "tensors": inventory,
        })

    # 3. Adapter detection - flag presence + include in inventory
    adapter_path = model_dir / "adapter.safetensors"
    fp["has_adapter"] = adapter_path.exists()

    # 4. Aggregate counts (cheap derived signal)
    total_tensors = sum(f["n_tensors"] for f in fp["safetensors"])
    fp["total_tensors"] = total_tensors

    return fp


def compute_hash(model_dir: Path) -> tuple[str, dict]:
    """Compute the structural hash of a model directory.

    Returns (hex_digest, fingerprint_dict).
    """
    fp = structural_fingerprint(model_dir)
    canonical = json.dumps(fp, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    return digest, fp
