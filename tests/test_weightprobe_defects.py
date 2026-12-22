"""Regression tests for the five defects in docs/10-weightprobe-gaps.md.

Each defect gets a test that would have failed against 0.3.0. Defect 1
survived release because the existing signing fixture only ever created
`.safetensors` and `config.json` - both inside the allow-list that was the
bug - so no test could reveal it. The fixtures here deliberately use the
weight formats this project actually encounters.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from weightprobe.hash import (
    compute_hash,
    structural_fingerprint,
    validate_safetensors_offsets,
)
from weightprobe.signing import _enumerate_artifacts, build_manifest, emit_aibom

DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1, "I64": 8}


def write_safetensors(path: Path, tensors: dict, *, offsets_override=None) -> None:
    """tensors: name -> (shape, dtype). Writes a well-formed file unless
    offsets_override replaces a tensor's data_offsets."""
    header: dict = {}
    offset = 0
    for name, (shape, dtype) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        nbytes = n * DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    if offsets_override:
        for name, offs in offsets_override.items():
            header[name]["data_offsets"] = offs
    hb = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(b"\x00" * offset)


def model_with_mixed_formats(root: Path) -> Path:
    """A directory holding the weight formats the old allow-list excluded."""
    d = root / "mixed"
    d.mkdir()
    write_safetensors(d / "model.safetensors", {"w": ([2, 2], "F32")})
    (d / "config.json").write_text(json.dumps({"model_type": "t", "hidden_size": 4}))
    # Everything below fell outside {.safetensors,.json,.txt,.tokenizer,.model}
    (d / "params_shard_0.bin").write_bytes(b"MLC shard zero")
    (d / "params_shard_1.bin").write_bytes(b"MLC shard one")
    (d / "model.onnx").write_bytes(b"onnx graph")
    (d / "model.onnx_data").write_bytes(b"onnx external weights")
    (d / "model.gguf").write_bytes(b"gguf blob")
    (d / "pytorch_model.bin").write_bytes(b"torch pickle")
    return d


# ---------------------------------------------------------------- defect 1

def test_defect1_sign_pins_every_weight_format(tmp_path: Path) -> None:
    """`sign` must cover params_shard_*.bin, .onnx, .onnx_data, .gguf, .bin."""
    d = model_with_mixed_formats(tmp_path)
    names = {e.name for e in _enumerate_artifacts(d)}
    for expected in ("params_shard_0.bin", "params_shard_1.bin", "model.onnx",
                     "model.onnx_data", "model.gguf", "pytorch_model.bin",
                     "model.safetensors", "config.json"):
        assert expected in names, f"{expected} is not pinned"


def test_defect1_tampering_a_shard_changes_the_manifest(tmp_path: Path) -> None:
    """The point of the fix: an edited MLC shard must alter the manifest.

    Against 0.3.0 the manifest was byte-identical before and after, and
    verify-signed still reported VALID.
    """
    d = model_with_mixed_formats(tmp_path)
    before = {e.name: e.sha256 for e in build_manifest(d).files}
    (d / "params_shard_0.bin").write_bytes(b"MLC shard zero TAMPERED")
    after = {e.name: e.sha256 for e in build_manifest(d).files}
    assert "params_shard_0.bin" in before
    assert before["params_shard_0.bin"] != after["params_shard_0.bin"]


def test_defect1_excludes_vcs_and_editor_noise(tmp_path: Path) -> None:
    """Inverting to a deny-list must not start hashing .git or __pycache__."""
    d = model_with_mixed_formats(tmp_path)
    (d / ".git").mkdir()
    (d / ".git" / "config").write_text("[core]\n")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "x.pyc").write_bytes(b"\x00")
    (d / ".DS_Store").write_bytes(b"\x00")
    names = {e.name for e in _enumerate_artifacts(d)}
    assert not any(n.startswith(".git/") for n in names)
    assert not any("__pycache__" in n for n in names)
    assert ".DS_Store" not in names


# ---------------------------------------------------------------- defect 2

def test_defect2_aibom_lists_every_file_with_its_name(tmp_path: Path) -> None:
    """No [:5] truncation, and every digest is attributable."""
    d = model_with_mixed_formats(tmp_path)
    pinned = {e.name for e in _enumerate_artifacts(d)}
    assert len(pinned) > 5, "fixture must exceed the old truncation limit"

    bom = emit_aibom(d, include_scan_results=False)
    model = bom["components"][0]
    nested = model.get("components", [])
    assert len(nested) == len(pinned)
    assert {c["name"] for c in nested} == pinned
    for c in nested:
        assert c["type"] == "file"
        assert len(c["hashes"]) == 1
        assert c["hashes"][0]["alg"] == "SHA-256"
        assert len(c["hashes"][0]["content"]) == 64


def test_defect2_no_unattributable_hash_list_on_the_parent(tmp_path: Path) -> None:
    """A multi-file model has no single content hash; the parent must not
    claim one by listing an arbitrary subset."""
    d = model_with_mixed_formats(tmp_path)
    model = emit_aibom(d, include_scan_results=False)["components"][0]
    assert "hashes" not in model


# ---------------------------------------------------------------- defect 3

def test_defect3_shard_index_is_covered_by_the_hash(tmp_path: Path) -> None:
    """Remapping weight_map without touching a shard must change the hash."""
    def build(root: Path, mapping: dict) -> Path:
        d = root
        d.mkdir(parents=True)
        write_safetensors(d / "model-00001-of-00002.safetensors", {"a": ([2], "F32")})
        write_safetensors(d / "model-00002-of-00002.safetensors", {"b": ([2], "F32")})
        (d / "config.json").write_text(json.dumps({"model_type": "t"}))
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 16}, "weight_map": mapping})
        )
        return d

    one = build(tmp_path / "one", {"a": "model-00001-of-00002.safetensors",
                                  "b": "model-00002-of-00002.safetensors"})
    two = build(tmp_path / "two", {"a": "model-00002-of-00002.safetensors",
                                  "b": "model-00001-of-00002.safetensors"})
    assert compute_hash(one)[0] != compute_hash(two)[0]


def test_defect3_index_is_recorded_in_the_fingerprint(tmp_path: Path) -> None:
    d = tmp_path / "m"
    d.mkdir()
    write_safetensors(d / "model-00001-of-00001.safetensors", {"a": ([2], "F32")})
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}})
    )
    fp = structural_fingerprint(d)
    assert fp["shard_index"]["filename"] == "model.safetensors.index.json"
    assert fp["shard_index"]["n_entries"] == 1


def test_defect3_absent_index_is_none_not_an_error(tmp_path: Path) -> None:
    d = tmp_path / "m"
    d.mkdir()
    write_safetensors(d / "model.safetensors", {"a": ([2], "F32")})
    assert structural_fingerprint(d)["shard_index"] is None


# ---------------------------------------------------------------- defect 4

@pytest.mark.parametrize("fname", ["adapter.safetensors", "adapter_model.safetensors"])
def test_defect4_adapter_detected_under_both_conventions(tmp_path, fname) -> None:
    """`adapter_model.safetensors` is the HuggingFace/PEFT convention, and
    has_adapter read False for it - a flag the AIBOM publishes."""
    d = tmp_path / fname.replace(".", "_")
    d.mkdir()
    write_safetensors(d / "model.safetensors", {"w": ([2], "F32")})
    write_safetensors(d / fname, {"lora_A": ([2, 2], "F32")})
    fp = structural_fingerprint(d)
    assert fp["has_adapter"] is True
    assert fname in fp["adapters"]


def test_defect4_no_adapter_still_reads_false(tmp_path: Path) -> None:
    d = tmp_path / "clean"
    d.mkdir()
    write_safetensors(d / "model.safetensors", {"w": ([2], "F32")})
    fp = structural_fingerprint(d)
    assert fp["has_adapter"] is False
    assert fp["adapters"] == []


# ---------------------------------------------------------------- defect 5a

def test_defect5_tool_version_is_not_inside_the_hash(tmp_path: Path) -> None:
    """A stale "0.1.0" literal sat inside the canonicalised fingerprint. It is
    removed rather than corrected: a tool version in there would change every
    model's structural hash on every weightprobe release."""
    d = tmp_path / "m"
    d.mkdir()
    write_safetensors(d / "model.safetensors", {"w": ([2], "F32")})
    fp = structural_fingerprint(d)
    assert "weightprobe_version" not in fp
    assert fp["fingerprint_kind"] == "structural-v2"


# ---------------------------------------------------------------- defect 5b

def test_defect5_offsets_wellformed_file_reports_nothing(tmp_path: Path) -> None:
    """Positive control. If this fails the validator is too strict and the
    cases below carry no information."""
    p = tmp_path / "ok.safetensors"
    write_safetensors(p, {"a": ([4, 4], "F32"), "b": ([8], "I64")})
    assert validate_safetensors_offsets(p) == []


def test_defect5_offsets_too_short_for_shape_is_caught(tmp_path: Path) -> None:
    """The exact case the verification pass found accepted: shape [1000,1000]
    float32 declared with data_offsets [0, 8]."""
    p = tmp_path / "short.safetensors"
    write_safetensors(p, {"a": ([1000, 1000], "F32")},
                      offsets_override={"a": [0, 8]})
    problems = validate_safetensors_offsets(p)
    assert any("needs 4000000" in m for m in problems), problems


def test_defect5_offsets_beyond_data_section_is_caught(tmp_path: Path) -> None:
    p = tmp_path / "over.safetensors"
    write_safetensors(p, {"a": ([2], "F32")},
                      offsets_override={"a": [0, 1 << 20]})
    assert any("exceeds" in m for m in validate_safetensors_offsets(p))


def test_defect5_overlapping_tensors_are_caught(tmp_path: Path) -> None:
    """Two tensors sharing bytes is never well-formed."""
    p = tmp_path / "overlap.safetensors"
    write_safetensors(p, {"a": ([4], "F32"), "b": ([4], "F32")},
                      offsets_override={"b": [8, 24]})
    assert any("overlaps" in m for m in validate_safetensors_offsets(p))


def test_defect5_unknown_dtype_is_reported(tmp_path: Path) -> None:
    p = tmp_path / "dtype.safetensors"
    write_safetensors(p, {"a": ([2], "F32")})
    raw = p.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    hdr["a"]["dtype"] = "FLOAT9"
    nb = json.dumps(hdr).encode()
    p.write_bytes(struct.pack("<Q", len(nb)) + nb + raw[8 + n:])
    assert any("unknown dtype" in m for m in validate_safetensors_offsets(p))


def test_defect2_sharded_checkpoint_is_fully_inventoried(tmp_path: Path) -> None:
    """Defect 2 independently of defect 1.

    The truncation only bites when more than five files pass the *old*
    allow-list, so this fixture is a sharded safetensors checkpoint - the
    four-shard Foundation-Sec / 22-shard MLC case. Against 0.3.0 this emitted
    5 unnamed digests for 9 files, leaving 4 files unrepresented.
    """
    d = tmp_path / "sharded"
    d.mkdir()
    for i in range(1, 8):
        write_safetensors(d / f"model-0000{i}-of-00007.safetensors", {f"t{i}": ([2], "F32")})
    (d / "config.json").write_text(json.dumps({"model_type": "t"}))
    (d / "tokenizer.json").write_text("{}")

    pinned = {e.name for e in _enumerate_artifacts(d)}
    assert len(pinned) == 9
    nested = emit_aibom(d, include_scan_results=False)["components"][0]["components"]
    assert len(nested) == 9, "a sharded checkpoint must not be truncated"
    assert {c["name"] for c in nested} == pinned
