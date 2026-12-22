"""Read safetensors tensor values as float32 numpy arrays, with numpy only.

`spectral` and `diff-base` need tensor *values*, but never run a model. Up to
0.4.3 they read values through `mlx.core`, which only installs on Apple
Silicon, so both modes crashed on Linux and Windows even though the base
install claims them. This module replaces that with a numpy-only reader that
behaves the same on every platform.

Header parsing is not reimplemented: `weightprobe.hash.read_safetensors_header`
and `validate_safetensors_offsets` already treat the header as hostile input,
and every tensor's byte span is validated before a single value is read.

Decoding
--------
- F64 F32 F16, signed and unsigned integers, and BOOL map to numpy dtypes and
  are converted with `astype(float32)`.
- BF16 has no numpy dtype. It is the top half of an IEEE float32, so it is
  decoded exactly: read as little-endian uint16, widen to uint32, shift left
  16 bits, reinterpret as float32. NaN payloads, infinities and subnormals
  survive bit for bit.
- Anything else, including F8_E4M3 and F8_E5M2, raises `UndecodableTensor`.
  Values are never guessed or zero-filled: a tensor that cannot be read is
  reported as such, and callers must not treat it as clean.

Quantised layouts (GPTQ, AWQ, MLX 4/8-bit) store packed integers. They are
read as those integers, as the mlx path did; interpreting the packing is out
of scope here.
"""
from __future__ import annotations

import struct
from math import prod
from pathlib import Path
from typing import Iterator

import numpy as np

from weightprobe.hash import (
    SAFETENSORS_DTYPE_BYTES,
    read_safetensors_header,
    validate_safetensors_offsets,
)

# safetensors dtype -> little-endian numpy dtype. BF16 is handled separately.
_NUMPY_DTYPES: dict[str, str] = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2",
    "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
    "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1",
    "BOOL": "?",
}

DECODABLE_DTYPES: frozenset[str] = frozenset(_NUMPY_DTYPES) | {"BF16"}


class UndecodableTensor(ValueError):
    """A tensor whose dtype this reader cannot convert to float32."""

    def __init__(self, path: Path, name: str, dtype: str) -> None:
        super().__init__(f"{path}: tensor {name!r} has dtype {dtype}, which cannot be decoded")
        self.path = path
        self.name = name
        self.dtype = dtype


def open_safetensors(path: Path) -> tuple[dict[str, dict], int]:
    """Parse and validate a safetensors file's header.

    Returns `(header, data_start)`, where `data_start` is the file offset the
    tensors' `data_offsets` are relative to. Raises `ValueError` if the header
    is malformed or any tensor's offsets are inconsistent with its shape and
    dtype, lie outside the file, or overlap another tensor. A file that fails
    here must not be read at all.
    """
    path = Path(path)
    header = read_safetensors_header(path)
    problems = validate_safetensors_offsets(path)
    if problems:
        shown = "; ".join(problems[:5])
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise ValueError(f"{path}: inconsistent safetensors offsets: {shown}{more}")
    with open(path, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
    return header, 8 + header_size


def load_tensor_f32(path: Path, name: str, info: dict, data_start: int) -> np.ndarray:
    """Read one tensor as a float32 array of its declared shape.

    `info` is the tensor's header entry and `data_start` comes from
    `open_safetensors`, which must have validated the file first.
    """
    dtype = info["dtype"]
    shape = list(info["shape"])
    begin, end = info["data_offsets"]
    if dtype not in DECODABLE_DTYPES:
        raise UndecodableTensor(Path(path), name, dtype)

    n_elem = prod(shape)
    # Re-checked here so this function cannot over- or under-read even if a
    # caller skipped open_safetensors.
    if end - begin != n_elem * SAFETENSORS_DTYPE_BYTES[dtype]:
        raise ValueError(
            f"{path}: tensor {name!r} spans {end - begin} bytes but shape "
            f"{shape} of {dtype} needs {n_elem * SAFETENSORS_DTYPE_BYTES[dtype]}"
        )

    raw_dtype = "<u2" if dtype == "BF16" else _NUMPY_DTYPES[dtype]
    raw = np.fromfile(path, dtype=raw_dtype, count=n_elem, offset=data_start + begin)
    if raw.size != n_elem:
        raise ValueError(
            f"{path}: tensor {name!r} declares {n_elem} elements but only "
            f"{raw.size} could be read"
        )
    if dtype == "BF16":
        # Widen, then shift in place: `raw.astype(np.uint32) << 16` would
        # allocate a second full-size uint32 temporary (1.6 GB for a 3B
        # model's embedding), and this runs on the largest tensors there are.
        wide = raw.astype(np.uint32)
        del raw
        wide <<= 16
        out = wide.view(np.float32)
    else:
        out = raw.astype(np.float32)
    return out.reshape(shape)


def iter_tensors_f32(
    path: Path,
) -> Iterator[tuple[str, np.ndarray | None, UndecodableTensor | None]]:
    """Yield `(name, array, None)` for each tensor, in header order, one at a time.

    A tensor whose dtype cannot be decoded is yielded as
    `(name, None, UndecodableTensor)` rather than raised, so callers can report
    it and keep going. Any other problem with the file raises `ValueError`
    before anything is yielded.
    """
    header, data_start = open_safetensors(path)
    for name, info in header.items():
        try:
            yield name, load_tensor_f32(path, name, info, data_start), None
        except UndecodableTensor as exc:
            yield name, None, exc
