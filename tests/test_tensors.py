"""Tests for weightprobe.tensors, the numpy-only safetensors value reader."""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from weightprobe import cli
from weightprobe.diff_base import compute_diff_base
from weightprobe.spectral import compute_spectral_fingerprint
from weightprobe.tensors import (
    UndecodableTensor,
    iter_tensors_f32,
    load_tensor_f32,
    open_safetensors,
)

_NP = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1", "BOOL": "?",
}


def _write(path, tensors, header_patch=None, truncate=0):
    """Write a safetensors file from {name: (dtype, shape, raw_bytes)}."""
    header, blob, offset = {}, bytearray(), 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blob += raw
        offset += len(raw)
    if header_patch:
        header_patch(header)
    hb = json.dumps(header).encode()
    data = struct.pack("<Q", len(hb)) + hb + bytes(blob)
    path.write_bytes(data[: len(data) - truncate] if truncate else data)


def _np_tensor(dtype, arr):
    a = np.ascontiguousarray(np.asarray(arr).astype(_NP[dtype]))
    return dtype, a.shape, a.tobytes()


# ---- decoding ---------------------------------------------------------------

@pytest.mark.parametrize("dtype", sorted(_NP))
def test_every_numpy_dtype_round_trips(tmp_path, dtype):
    rng = np.random.default_rng(1)
    if dtype == "BOOL":
        ref = rng.integers(0, 2, size=(3, 5)).astype(bool)
    elif dtype.startswith(("I", "U")):
        info = np.iinfo(_NP[dtype])
        ref = rng.integers(max(info.min, -1000), min(info.max, 1000), size=(3, 5))
    else:
        ref = rng.standard_normal((3, 5))
    _write(tmp_path / "m.safetensors", {"t": _np_tensor(dtype, ref)})
    [(name, arr, err)] = list(iter_tensors_f32(tmp_path / "m.safetensors"))
    assert err is None
    assert arr.dtype == np.float32 and arr.shape == (3, 5)
    expected = np.asarray(ref).astype(_NP[dtype]).astype(np.float32)
    np.testing.assert_array_equal(arr, expected)


def test_bf16_decodes_bit_exactly_on_edge_values(tmp_path):
    # float32 bit patterns with the low 16 bits zero are exactly bf16 values.
    bits = np.array([
        0x00000000,  # +0
        0x80000000,  # -0
        0x7F800000,  # +inf
        0xFF800000,  # -inf
        0x7FC00000,  # quiet NaN
        0x7FA10000,  # NaN with a payload
        0x00010000,  # smallest bf16 subnormal
        0x007F0000,  # largest bf16 subnormal
        0x7F7F0000,  # largest finite bf16
        0x3F800000,  # 1.0
        0xC0200000,  # -2.5
    ], dtype=np.uint32)
    raw = (bits >> 16).astype("<u2").tobytes()
    _write(tmp_path / "m.safetensors", {"t": ("BF16", (len(bits),), raw)})
    header, start = open_safetensors(tmp_path / "m.safetensors")
    arr = load_tensor_f32(tmp_path / "m.safetensors", "t", header["t"], start)
    np.testing.assert_array_equal(arr.view(np.uint32), bits)


def test_shape_and_order_preserved(tmp_path):
    ref = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    _write(tmp_path / "m.safetensors", {"t": _np_tensor("F32", ref)})
    [(_, arr, _)] = list(iter_tensors_f32(tmp_path / "m.safetensors"))
    np.testing.assert_array_equal(arr, ref)


def test_zero_element_tensor(tmp_path):
    _write(tmp_path / "m.safetensors", {"t": ("F32", (0, 4), b"")})
    [(_, arr, err)] = list(iter_tensors_f32(tmp_path / "m.safetensors"))
    assert err is None and arr.shape == (0, 4)


def test_file_with_no_tensors(tmp_path):
    _write(tmp_path / "m.safetensors", {})
    assert list(iter_tensors_f32(tmp_path / "m.safetensors")) == []


# ---- what cannot be read is reported, never guessed ---------------------------

@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2"])
def test_fp8_is_undecodable_not_guessed(tmp_path, dtype):
    _write(tmp_path / "m.safetensors", {
        "fp8": (dtype, (4, 4), bytes(range(16))),
        "ok": _np_tensor("F32", np.ones((2, 2))),
    })
    out = {name: (arr, err) for name, arr, err in iter_tensors_f32(tmp_path / "m.safetensors")}
    arr, err = out["fp8"]
    assert arr is None
    assert isinstance(err, UndecodableTensor) and err.dtype == dtype
    assert out["ok"][1] is None  # the readable tensor is still read

    header, start = open_safetensors(tmp_path / "m.safetensors")
    with pytest.raises(UndecodableTensor):
        load_tensor_f32(tmp_path / "m.safetensors", "fp8", header["fp8"], start)


def test_unknown_dtype_fails_the_whole_file(tmp_path):
    """Its byte width is unknown, so its offsets cannot be validated."""
    _write(tmp_path / "m.safetensors", {"t": ("F4", (4,), b"\x00\x00")})
    with pytest.raises(ValueError, match="unknown dtype"):
        list(iter_tensors_f32(tmp_path / "m.safetensors"))


def test_truncated_file_is_rejected_before_reading(tmp_path):
    _write(tmp_path / "m.safetensors", {"t": _np_tensor("F32", np.ones((8, 8)))}, truncate=16)
    with pytest.raises(ValueError, match="exceeds"):
        list(iter_tensors_f32(tmp_path / "m.safetensors"))


def test_inconsistent_offsets_are_rejected(tmp_path):
    def shrink(h):
        h["t"]["data_offsets"] = [0, 8]   # shape says 256 bytes
    _write(tmp_path / "m.safetensors", {"t": _np_tensor("F32", np.ones((8, 8)))},
           header_patch=shrink)
    with pytest.raises(ValueError, match="inconsistent safetensors offsets"):
        list(iter_tensors_f32(tmp_path / "m.safetensors"))


def test_load_rechecks_span_without_open(tmp_path):
    _write(tmp_path / "m.safetensors", {"t": _np_tensor("F32", np.ones((2, 2)))})
    _, start = open_safetensors(tmp_path / "m.safetensors")
    bad = {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 16]}
    with pytest.raises(ValueError, match="needs"):
        load_tensor_f32(tmp_path / "m.safetensors", "t", bad, start)


# ---- modes and CLI fail closed on undecodable tensors ------------------------

def _fp8_model(d, extra_value=0.0):
    d.mkdir()
    rng = np.random.default_rng(0)
    _write(d / "model.safetensors", {
        "w": _np_tensor("F32", rng.standard_normal((16, 16)) + extra_value),
        "fp8": ("F8_E4M3", (16, 16), bytes(256)),
    })
    return d


def test_spectral_reports_undecodable(tmp_path):
    fp = compute_spectral_fingerprint(_fp8_model(tmp_path / "m"))
    assert fp.n_tensors_undecodable == 1
    assert fp.tensors_undecodable[0]["dtype"] == "F8_E4M3"
    assert fp.to_dict()["n_tensors_undecodable"] == 1


def test_diff_base_reports_undecodable(tmp_path):
    a = _fp8_model(tmp_path / "a")
    b = _fp8_model(tmp_path / "b")
    r = compute_diff_base(b, a)
    assert r.n_tensors_compared == 1
    assert r.n_tensors_undecodable == 1
    assert r.n_tensors_modified == 0


def test_cli_spectral_fails_closed(tmp_path, capsys):
    rc = cli.main(["spectral", str(_fp8_model(tmp_path / "m")), "--threshold", "0.99"])
    assert rc == 1
    assert "COULD NOT ANALYSE" in capsys.readouterr().out


def test_cli_diff_base_fails_closed(tmp_path, capsys):
    a = _fp8_model(tmp_path / "a")
    b = _fp8_model(tmp_path / "b")
    rc = cli.main(["diff-base", str(b), "--baseline", str(a)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "INCOMPLETE" in out and "COULD NOT ANALYSE" in out


def test_cli_diff_base_still_passes_identical_readable_models(tmp_path):
    """Positive control for the fail-closed test above."""
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        _write(d / "model.safetensors", {"w": _np_tensor("F32", np.ones((4, 4)))})
    assert cli.main(["diff-base", str(b), "--baseline", str(a)]) == 0


# ---- parity with the mlx loader used up to 0.4.3 -----------------------------

@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "I32", "U32", "U8", "I8", "BOOL"])
def test_matches_previous_mlx_loader(tmp_path, dtype):
    """Scores were calibrated through mlx; the new reader must give the same values."""
    mx = pytest.importorskip("mlx.core")
    rng = np.random.default_rng(7)
    if dtype == "BF16":
        bits = (rng.standard_normal(64).astype(np.float32).view(np.uint32) >> 16)
        tensor = ("BF16", (8, 8), bits.astype("<u2").tobytes())
    elif dtype == "BOOL":
        tensor = _np_tensor("BOOL", rng.integers(0, 2, size=(8, 8)).astype(bool))
    elif dtype.startswith(("I", "U")):
        tensor = _np_tensor(dtype, rng.integers(0, 100, size=(8, 8)))
    else:
        tensor = _np_tensor(dtype, rng.standard_normal((8, 8)))
    path = tmp_path / "m.safetensors"
    _write(path, {"t": tensor})

    old = np.array(mx.load(str(path))["t"].astype(mx.float32))
    [(_, new, err)] = list(iter_tensors_f32(path))
    assert err is None
    np.testing.assert_array_equal(new.view(np.uint32), old.view(np.uint32))
