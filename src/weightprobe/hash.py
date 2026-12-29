"""Structural hash — fingerprint a model directory by its parameter
*structure*, NOT by its parameter *values*.

The structural hash is a canonical representation of:
  (a) every safetensors file's tensor inventory: tensor name + shape + dtype.
      Files are found recursively and the suffix match ignores case, so
      `sub/adapter.safetensors` and `ADAPTER.SAFETENSORS` both count. Each
      file is keyed by its posix path relative to the model directory.
  (b) the model's architecture-relevant config.json fields (excluding
      training-time and runtime-hint fields that vary across checkpoints
      of the same architecture). The exclusion applies to top-level keys
      only: a nested object such as `text_config` is hashed as it stands.
  (c) the shard index (`*.index.json`) when there is one
  (d) presence of an adapter file (any `adapter*.safetensors`, at any depth
      and in any case) with its tensor inventory included

The file layout is part of the structure: the same tensors stored in one
file and split over several shards hash differently.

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
import stat
import struct
from pathlib import Path
from typing import Any

from weightprobe import _fs
from weightprobe.errors import CouldNotRead


# Config.json fields that are runtime/training-time and should NOT
# affect the structural hash. Add to this list as new model families
# introduce non-architectural fields.
EXCLUDED_CONFIG_FIELDS = {
    "transformers_version",
    "_name_or_path",
    "_commit_hash",
    "use_cache",
    "torch_dtype",  # storage dtype, not architectural - model can load in any dtype
    "dtype",  # the same hint under the name current transformers writes
    "auto_map",  # HF runtime hint
    "attn_implementation",  # runtime backend choice
}


# The safetensors format caps the JSON header at 100 MB. We enforce that cap
# and the file's own length before using the declared size as a read size,
# because both are attacker-controlled and `f.read(n)` allocates n bytes.
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024

# Byte width per safetensors dtype, for validating `data_offsets` against the
# declared shape. Defect 5 in docs/10: these offsets were parsed and never
# checked, so a shard could declare shape [1000, 1000] float32 with
# data_offsets [0, 8] and every stage accepted it.
SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


def validate_safetensors_offsets(path: Path) -> list[str]:
    """Check every tensor's `data_offsets` against its shape and dtype.

    Returns a list of human-readable problems; empty means consistent. This
    is reported rather than raised, because an inconsistent offset table is a
    finding about the file, not a reason to abort an inventory of it.

    Checks, per tensor: the offsets are a well-formed non-negative pair, the
    span equals shape-product times dtype width, and the span lies inside the
    file's data section. Also reports overlapping tensors, which a
    well-formed file never has.
    """
    header = read_safetensors_header(path)
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
    data_section = file_size - 8 - header_size

    problems: list[str] = []
    spans: list[tuple[int, int, str]] = []
    for name, meta in sorted(header.items()):
        if not isinstance(meta, dict):
            problems.append(f"{name}: entry is {type(meta).__name__}, expected object")
            continue
        offs = meta.get("data_offsets")
        shape = meta.get("shape")
        dtype = meta.get("dtype")
        if not (isinstance(offs, list) and len(offs) == 2
                and all(isinstance(x, int) for x in offs)):
            problems.append(f"{name}: data_offsets is not a pair of integers: {offs!r}")
            continue
        begin, end = offs
        if begin < 0 or end < begin:
            problems.append(f"{name}: data_offsets [{begin}, {end}] is not a forward range")
            continue
        if end > data_section:
            problems.append(
                f"{name}: data_offsets end {end} exceeds the {data_section}-byte "
                "data section"
            )
        if dtype not in SAFETENSORS_DTYPE_BYTES:
            problems.append(f"{name}: unknown dtype {dtype!r}")
            continue
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)):
            problems.append(f"{name}: shape is not a list of non-negative ints: {shape!r}")
            continue
        n_elem = 1
        for d in shape:
            n_elem *= d
        expected = n_elem * SAFETENSORS_DTYPE_BYTES[dtype]
        if end - begin != expected:
            problems.append(
                f"{name}: data_offsets span {end - begin} bytes but shape {shape} "
                f"of {dtype} needs {expected}"
            )
        spans.append((begin, end, name))

    spans.sort()
    for (b1, e1, n1), (b2, e2, n2) in zip(spans, spans[1:]):
        if b2 < e1:
            problems.append(f"{n1} [{b1}, {e1}) overlaps {n2} [{b2}, {e2})")
    return problems


def _read_shard_index(path: Path, rel: str) -> dict:
    """Parse one shard index for the fingerprint.

    Defect 3 in docs/10: the fingerprint globbed `*.safetensors` and never
    read `model.safetensors.index.json`, so remapping which tensor lives in
    which shard - without touching a shard - left the hash unchanged. This
    matters more client-side, where MLC's `ndarray-cache.json` *is* the
    inventory.

    An index that cannot be read or parsed raises CouldNotRead. It used to be
    hashed as the text of the exception, which carried the absolute path and
    the Python version's wording, so the digest of an unchanged directory
    moved with both and nothing was reported.
    """
    raw = _fs.read_json(path)
    if not isinstance(raw, dict):
        raise CouldNotRead(
            f"cannot read {path}: shard index is not a JSON object "
            f"(it is a JSON {type(raw).__name__})"
        )
    wm = raw.get("weight_map")
    return {
        "filename": rel,
        # Sorted pairs rather than the raw dict, so key order in the file
        # cannot change the hash.
        "weight_map": sorted(wm.items()) if isinstance(wm, dict) else None,
        "n_entries": len(wm) if isinstance(wm, dict) else 0,
        "total_size": (raw.get("metadata") or {}).get("total_size")
        if isinstance(raw.get("metadata"), dict) else None,
    }


def _is_shard_index(rel: str) -> bool:
    return rel.casefold().endswith(".index.json")


def _is_safetensors(rel: str) -> bool:
    return rel.casefold().endswith(".safetensors")


def _is_adapter(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1].casefold()
    return name.startswith("adapter") and name.endswith(".safetensors")


def _require_file(entry: _fs.Entry, what: str) -> None:
    """A weight file or index that is not a regular file cannot be hashed."""
    if entry.kind != _fs.KIND_FILE:
        shown = _KIND_WORDS.get(entry.kind, entry.kind)
        raise CouldNotRead(
            f"cannot read {entry.path}: {what} is {shown}, not a regular file"
        )


_KIND_WORDS = {
    _fs.KIND_DANGLING_SYMLINK: "a dangling symlink",
    _fs.KIND_SYMLINK_LOOP: "a symlink loop",
    _fs.KIND_SPECIAL: "a fifo, socket or device",
}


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
    """Strip non-architectural fields from a model config dict.

    Top-level keys only. A composite config (text_config, vision_config)
    keeps its nested runtime fields, so those still change the hash.
    """
    return {k: v for k, v in sorted(config.items()) if k not in EXCLUDED_CONFIG_FIELDS}


def _short_repr(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _safetensors_inventory(path: Path) -> list[tuple[str, list[int], str]]:
    """Return a sorted list of (tensor_name, shape, dtype) tuples for one
    safetensors file.

    Raises ValueError naming the file and the tensor when an entry is not an
    object, or has no shape or dtype of the right type. That used to escape
    as a bare KeyError or TypeError that named neither.
    """
    header = read_safetensors_header(path)
    inv = []
    for name, t in header.items():
        if not isinstance(t, dict):
            raise ValueError(
                f"{path}: tensor {name!r}: header entry is a JSON "
                f"{type(t).__name__}, not an object"
            )
        shape = t.get("shape")
        dtype = t.get("dtype")
        if not (isinstance(shape, list)
                and all(type(d) is int and d >= 0 for d in shape)):
            raise ValueError(
                f"{path}: tensor {name!r}: shape must be a list of non-negative "
                f"integers, got {_short_repr(shape)}"
            )
        if not isinstance(dtype, str):
            raise ValueError(
                f"{path}: tensor {name!r}: dtype must be a string, got "
                f"{_short_repr(dtype)}"
            )
        inv.append((name, list(shape), dtype))
    inv.sort()
    return inv


def _read_config(model_dir: Path) -> dict | None:
    """config.json as a dict, or None when the directory has none.

    Read as UTF-8 whatever the locale. Anything that exists under that name
    but cannot be read or parsed as a JSON object raises CouldNotRead: a
    config that was not read has not been hashed.
    """
    cfg_path = model_dir / "config.json"
    try:
        os.lstat(cfg_path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise CouldNotRead(
            f"cannot read {cfg_path}: {exc.strerror or type(exc).__name__}"
        ) from exc
    cfg = _fs.read_json(cfg_path)
    if not isinstance(cfg, dict):
        raise CouldNotRead(
            f"cannot read {cfg_path}: config is not a JSON object "
            f"(it is a JSON {type(cfg).__name__})"
        )
    return cfg


def safetensors_entries(model_dir: Path) -> list[_fs.Entry]:
    """Every entry under `model_dir` named *.safetensors (any case, any depth),
    sorted by relative path. Raises CouldNotRead for one that is not a
    regular file (a dangling symlink, a loop, a fifo or a device), because it
    cannot be hashed and must not be left out silently."""
    found = [e for e in _fs.walk(model_dir) if _is_safetensors(e.rel)]
    for e in found:
        _require_file(e, "safetensors file")
    return found


def require_directory(path: Path) -> None:
    """Raise CouldNotRead("not a directory: ...") unless `path` is a directory.

    The wording is the one 0.5.0 printed for a missing or wrong-type model
    directory, which scripts and the CLI tests match. Whether the directory
    can be listed is left to `_fs.walk`, which raises for that.
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise CouldNotRead(f"not a directory: {path}") from exc
    except ValueError as exc:
        raise CouldNotRead(f"not a directory: {os.fspath(path)!r} ({exc})") from exc
    except OSError:
        return  # for example EACCES on a parent: walk reports it by name
    if not stat.S_ISDIR(st.st_mode):
        raise CouldNotRead(f"not a directory: {path}")


def structural_fingerprint(model_dir: Path) -> dict[str, Any]:
    """Build a canonical structural fingerprint of a model directory.

    Returns a dict suitable for JSON serialization (and hashing).
    The same directory should produce the same fingerprint across runs,
    locales and Python versions.
    Different model architectures should produce different fingerprints.
    The presence of an adapter file changes the fingerprint.

    Raises CouldNotRead when the directory, a safetensors file, config.json
    or the shard index cannot be read or parsed, and ValueError (naming the
    file) for a malformed safetensors header.

    Compatibility: for a flat directory (every .safetensors file at the top
    level with a lowercase name) whose config has no "dtype" key, the
    fingerprint is the one weightprobe 0.5.0 produced, so published pins
    keep matching. tests/test_hash_compat.py holds that line.
    """
    model_dir = Path(model_dir).resolve()
    require_directory(model_dir)
    entries = _fs.walk(model_dir)

    # `weightprobe_version` used to live in here as a stale "0.1.0" literal
    # (defect 5). It is gone rather than corrected: a tool version inside the
    # hashed structure means every weightprobe release changes the structural
    # hash of every unchanged model, which defeats the point of having one.
    # `fingerprint_kind` is the only version that belongs inside, because that
    # is the one that describes the structure being hashed.
    fp: dict[str, Any] = {
        "fingerprint_kind": "structural-v2",
    }

    # 1. Architecture config (excluding runtime/training fields)
    cfg = _read_config(model_dir)
    fp["config"] = _filter_config(cfg) if cfg is not None else None

    # 2. Per-safetensors-file tensor inventory, keyed by relative posix path
    #    and sorted by it. For a flat directory the key is the file name, as
    #    it always was.
    st_entries = [e for e in entries if _is_safetensors(e.rel)]
    fp["safetensors"] = []
    for e in st_entries:
        _require_file(e, "safetensors file")
        inventory = _safetensors_inventory(e.path)
        fp["safetensors"].append({
            "filename": e.rel,
            "n_tensors": len(inventory),
            "tensors": inventory,
        })

    # 3. Shard index. Defect 3: without this, remapping which tensor lives
    #    in which shard leaves the hash unchanged. At the top level the first
    #    index by name is the one hashed, as in 0.5.0 (a repository that
    #    ships both model.safetensors.index.json and
    #    pytorch_model.bin.index.json keeps its digest). Indexes in
    #    subdirectories are new with nested files and are listed apart, under
    #    a key that only appears when there is one.
    index_entries = [e for e in entries if _is_shard_index(e.rel)]
    top = [e for e in index_entries if "/" not in e.rel]
    nested = [e for e in index_entries if "/" in e.rel]
    if top:
        _require_file(top[0], "shard index")
        fp["shard_index"] = _read_shard_index(top[0].path, top[0].rel)
    else:
        fp["shard_index"] = None
    if nested:
        listed = []
        for e in nested:
            _require_file(e, "shard index")
            listed.append(_read_shard_index(e.path, e.rel))
        fp["nested_shard_indexes"] = listed

    # 4. Adapter detection. Defect 4: this was a single exists() check for
    #    `adapter.safetensors`, while the HuggingFace/PEFT convention is
    #    `adapter_model.safetensors` - which inventory.py already knew about.
    #    So has_adapter read False for a conventionally-named adapter, and
    #    that flag is one of the properties the AIBOM publishes. It now also
    #    sees nested and uppercase names.
    adapters = sorted(e.rel for e in st_entries if _is_adapter(e.rel))
    fp["adapters"] = adapters
    fp["has_adapter"] = bool(adapters)

    # 5. Aggregate counts (cheap derived signal)
    total_tensors = sum(f["n_tensors"] for f in fp["safetensors"])
    fp["total_tensors"] = total_tensors

    return fp


def compute_hash(model_dir: Path) -> tuple[str, dict]:
    """Compute the structural hash of a model directory.

    Returns (hex_digest, fingerprint_dict). A directory with no tensors still
    gets a digest, which covers no weights: callers check
    fingerprint["total_tensors"] and say so (the CLI warns, verify refuses).
    """
    fp = structural_fingerprint(model_dir)
    canonical = json.dumps(fp, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(canonical).hexdigest()
    return digest, fp
