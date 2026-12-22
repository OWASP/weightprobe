"""Tests for weightprobe v0.1 hash + verify modes."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from weightprobe.hash import (
    compute_hash,
    read_safetensors_header,
    structural_fingerprint,
    EXCLUDED_CONFIG_FIELDS,
)
from weightprobe.verify import verify


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    """Minimal safetensors file: write a header (no actual tensor data - header
    parsing only requires the JSON metadata)."""
    header: dict = {}
    offset = 0
    for name, (shape, dtype) in tensors.items():
        size_per = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1}[dtype]
        n_elem = 1
        for d in shape:
            n_elem *= d
        nbytes = n_elem * size_per
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00" * offset)  # tensor data section (zeros - content doesn't matter for hash)


def _make_fake_model(dir_path: Path, *,
                     n_layers: int = 4,
                     hidden_size: int = 64,
                     adapter: bool = False) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "hidden_size": hidden_size,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "vocab_size": 1024,
        "transformers_version": "4.50.0",  # excluded from hash
    }
    (dir_path / "config.json").write_text(json.dumps(cfg))
    tensors = {}
    for L in range(n_layers):
        tensors[f"model.layers.{L}.self_attn.q_proj.weight"] = ([hidden_size, hidden_size], "BF16")
        tensors[f"model.layers.{L}.mlp.up_proj.weight"] = ([hidden_size, hidden_size], "BF16")
    _write_safetensors(dir_path / "model.safetensors", tensors)
    if adapter:
        adapter_tensors = {
            "W_enc.weight": ([8, hidden_size], "BF16"),
            "W_dec.weight": ([hidden_size, 8], "BF16"),
        }
        _write_safetensors(dir_path / "adapter.safetensors", adapter_tensors)


def test_hash_deterministic(tmp_path: Path) -> None:
    """Same model directory hashes the same across calls."""
    _make_fake_model(tmp_path / "m", n_layers=4)
    h1, _ = compute_hash(tmp_path / "m")
    h2, _ = compute_hash(tmp_path / "m")
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex digest


def test_hash_independent_of_excluded_config_fields(tmp_path: Path) -> None:
    """transformers_version (and other excluded fields) should not affect the hash."""
    _make_fake_model(tmp_path / "a", n_layers=4)
    _make_fake_model(tmp_path / "b", n_layers=4)
    cfg_b = json.loads((tmp_path / "b" / "config.json").read_text())
    cfg_b["transformers_version"] = "4.99.999"  # different but excluded
    cfg_b["_name_or_path"] = "anywhere/else"
    (tmp_path / "b" / "config.json").write_text(json.dumps(cfg_b))
    h_a, _ = compute_hash(tmp_path / "a")
    h_b, _ = compute_hash(tmp_path / "b")
    assert h_a == h_b, "excluded config fields must not affect the hash"


def test_hash_changes_with_architecture(tmp_path: Path) -> None:
    """Different num_hidden_layers must produce different hashes."""
    _make_fake_model(tmp_path / "m4", n_layers=4)
    _make_fake_model(tmp_path / "m6", n_layers=6)
    h4, _ = compute_hash(tmp_path / "m4")
    h6, _ = compute_hash(tmp_path / "m6")
    assert h4 != h6


def test_adapter_detected_in_hash(tmp_path: Path) -> None:
    """Adding an adapter file changes the structural hash."""
    _make_fake_model(tmp_path / "clean", n_layers=4, adapter=False)
    _make_fake_model(tmp_path / "adapted", n_layers=4, adapter=True)
    h_clean, fp_clean = compute_hash(tmp_path / "clean")
    h_adapted, fp_adapted = compute_hash(tmp_path / "adapted")
    assert h_clean != h_adapted, "adapter presence must change the hash"
    assert fp_clean["has_adapter"] is False
    assert fp_adapted["has_adapter"] is True


def test_verify_match_against_self(tmp_path: Path) -> None:
    _make_fake_model(tmp_path / "m", n_layers=4)
    result = verify(tmp_path / "m", tmp_path / "m")
    assert result.match is True
    assert result.diff == {}


def test_verify_mismatch_with_adapter(tmp_path: Path) -> None:
    """Stock vs stock+adapter - mismatch with diff naming the inserted adapter."""
    _make_fake_model(tmp_path / "clean", n_layers=4)
    _make_fake_model(tmp_path / "adapted", n_layers=4, adapter=True)
    result = verify(tmp_path / "adapted", tmp_path / "clean")
    assert result.match is False
    assert "adapter_presence_changed" in result.diff
    assert "safetensors_added" in result.diff
    assert "adapter.safetensors" in result.diff["safetensors_added"]


def test_verify_against_digest(tmp_path: Path) -> None:
    """Digest-mode verify works without a reference dir."""
    _make_fake_model(tmp_path / "m", n_layers=4)
    digest, _ = compute_hash(tmp_path / "m")
    result = verify(tmp_path / "m", digest)
    assert result.match is True
    bad_digest = "0" * 64
    result = verify(tmp_path / "m", bad_digest)
    assert result.match is False


def test_safetensors_header_parser(tmp_path: Path) -> None:
    p = tmp_path / "x.safetensors"
    _write_safetensors(p, {"weight": ([3, 4], "F32")})
    h = read_safetensors_header(p)
    assert "weight" in h
    assert h["weight"]["shape"] == [3, 4]
    assert h["weight"]["dtype"] == "F32"


def test_excluded_fields_documented():
    """Sanity: at least the canonical excluded fields are in the set."""
    assert "transformers_version" in EXCLUDED_CONFIG_FIELDS
    assert "_name_or_path" in EXCLUDED_CONFIG_FIELDS
    assert "use_cache" in EXCLUDED_CONFIG_FIELDS


# --------------------------------------------------------------------------
# Defect 6 (docs/10-weightprobe-gaps.md): the safetensors header length was
# read as an attacker-controlled uint64 and passed straight to `read()`.
# These cases are the regression gate. The first one is the positive control:
# if a well-formed file stops parsing, the hardening is too aggressive and the
# rest of the suite's verdicts mean nothing.
# --------------------------------------------------------------------------

def test_header_valid_file_still_parses(tmp_path: Path) -> None:
    """Positive control for the hardening below."""
    p = tmp_path / "ok.safetensors"
    _write_safetensors(p, {"w": ([2, 2], "F32"), "b": ([2], "F32")})
    h = read_safetensors_header(p)
    assert set(h) == {"w", "b"}
    assert h["w"]["shape"] == [2, 2]


def test_header_length_beyond_file_is_rejected(tmp_path: Path) -> None:
    """A header length larger than the file must not become a read size."""
    p = tmp_path / "huge.safetensors"
    p.write_bytes(struct.pack("<Q", 2 ** 63) + b'{"w":{}}')
    with pytest.raises(ValueError, match="bytes follow the length prefix|format cap"):
        read_safetensors_header(p)


def test_header_length_does_not_allocate(tmp_path: Path) -> None:
    """The rejection must happen before any large allocation.

    A 1 GB declared header on an 8-byte file would previously have asked
    Python for a 1 GB buffer. Bounding the wall time is a crude but honest
    proxy for 'we never tried to allocate it'.
    """
    import time
    p = tmp_path / "gig.safetensors"
    p.write_bytes(struct.pack("<Q", 1 << 30) + b"{}")
    t0 = time.monotonic()
    with pytest.raises(ValueError):
        read_safetensors_header(p)
    assert time.monotonic() - t0 < 1.0


def test_header_over_format_cap_is_rejected(tmp_path: Path) -> None:
    """Even if the file were big enough, 100 MB is the format's limit."""
    p = tmp_path / "overcap.safetensors"
    declared = 100 * 1024 * 1024 + 1
    p.write_bytes(struct.pack("<Q", declared) + b"\x00" * 16)
    with pytest.raises(ValueError, match="format cap"):
        read_safetensors_header(p)


def test_header_truncated_prefix_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "short.safetensors"
    p.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="truncated"):
        read_safetensors_header(p)


def test_header_zero_length_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "zero.safetensors"
    p.write_bytes(struct.pack("<Q", 0) + b"{}")
    with pytest.raises(ValueError, match="length is zero"):
        read_safetensors_header(p)


def test_header_not_json_is_rejected(tmp_path: Path) -> None:
    """Caught by the pre-parse object check, before json.loads runs."""
    p = tmp_path / "notjson.safetensors"
    body = b"this is not json"
    p.write_bytes(struct.pack("<Q", len(body)) + body)
    with pytest.raises(ValueError, match="must be a JSON object"):
        read_safetensors_header(p)


def test_header_object_that_is_not_json_is_rejected(tmp_path: Path) -> None:
    """Opens with `{` so it passes the prefix check, then fails to parse.
    This is the case that still needs the json.loads error path."""
    p = tmp_path / "badobj.safetensors"
    body = b'{"w": '
    p.write_bytes(struct.pack("<Q", len(body)) + body)
    with pytest.raises(ValueError, match="not valid JSON"):
        read_safetensors_header(p)


def test_header_json_array_is_rejected(tmp_path: Path) -> None:
    """A JSON array parses fine but would break every caller's .items()."""
    p = tmp_path / "arr.safetensors"
    body = b'[1,2,3]'
    p.write_bytes(struct.pack("<Q", len(body)) + body)
    with pytest.raises(ValueError, match="must be a JSON object"):
        read_safetensors_header(p)


# --------------------------------------------------------------------------
# Found by independent verification of the defect-6 fix, 2026-11-16: the
# first patch checked the header's JSON type only AFTER parsing it, so a
# top-level array paid the allocation before being refused, and deeply
# nested JSON escaped as RecursionError despite the docstring promising
# ValueError.
# --------------------------------------------------------------------------

def test_header_array_rejected_before_parsing(tmp_path: Path) -> None:
    """A top-level array must be refused without being parsed.

    `[[],[],...]` is the cheapest parse-amplification payload available
    (~26x), so the type check has to precede json.loads, not follow it.
    """
    p = tmp_path / "arr2.safetensors"
    body = b"[" + b"[]," * 20000 + b"[]]"
    p.write_bytes(struct.pack("<Q", len(body)) + body)
    with pytest.raises(ValueError, match="must be a JSON object"):
        read_safetensors_header(p)


def test_header_leading_whitespace_still_accepted(tmp_path: Path) -> None:
    """The prefix scan must not reject a merely indented object."""
    p = tmp_path / "ws.safetensors"
    body = b'   \n\t {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}'
    p.write_bytes(struct.pack("<Q", len(body)) + body + b"\x00" * 4)
    assert "w" in read_safetensors_header(p)


def test_header_deep_nesting_raises_valueerror(tmp_path: Path) -> None:
    """RecursionError must be normalised, as the docstring promises."""
    p = tmp_path / "deep.safetensors"
    body = b"{" + b'"a":{' * 100_000
    p.write_bytes(struct.pack("<Q", len(body)) + body)
    with pytest.raises(ValueError):
        read_safetensors_header(p)


def test_header_short_body_does_not_fail_open(tmp_path: Path) -> None:
    """The original defect's real sting: a declared-long header with a short
    body returned {} silently, which every caller reads as 'no tensors'."""
    p = tmp_path / "failopen.safetensors"
    p.write_bytes(struct.pack("<Q", 1 << 30) + b"{}")
    with pytest.raises(ValueError):
        read_safetensors_header(p)
