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
- F64 F32 F16, signed and unsigned integers, and BOOL map to numpy dtypes.
  `load_tensor_values` returns them in that dtype, and `load_tensor_f32`
  converts them with `astype(float32)`.
- BF16 has no numpy dtype. It is the top half of an IEEE float32, so it is
  decoded exactly: read as little-endian uint16, widen to uint32, shift left
  16 bits, reinterpret as float32. NaN payloads, infinities and subnormals
  survive bit for bit.
- Anything else, including F8_E4M3 and F8_E5M2, raises `UndecodableTensor`.
  Values are never guessed or zero-filled: a tensor that cannot be read is
  reported as such, and callers must not treat it as clean.

Quantised layouts (GPTQ, AWQ, MLX 4/8-bit) store packed integers. They are
read as those integers, as the mlx path did. Interpreting the packing is out
of scope here.

Errors
------
A file that cannot be opened, is not well formed, or whose offsets do not
match its header raises `MalformedSafetensors`. It is both a `CouldNotRead`
(so the CLI prints one line naming the file and exits 2) and a `ValueError`
(what this module raised before). `find_safetensors` lists weight files
through `weightprobe._fs`, so a directory that cannot be listed raises
CouldNotRead instead of looking empty.
"""
from __future__ import annotations

import os
import struct
from math import prod
from pathlib import Path
from typing import Iterator

import numpy as np

from weightprobe import _fs
from weightprobe.errors import CouldNotRead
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


class MalformedSafetensors(CouldNotRead, ValueError):
    """A safetensors file that cannot be read or is not well formed.

    It is a CouldNotRead, so the CLI reports it as one line naming the file
    and exits 2. It is also a ValueError, which is what this module raised
    before, so callers that catch ValueError keep working.
    """


def _reason(exc: BaseException, path: Path) -> str:
    """The message of `exc` without the leading "<path>: " the header
    reader puts in front of it, so the path is not printed twice."""
    if isinstance(exc, OSError) and exc.strerror:
        return str(exc.strerror)
    text = str(exc) or type(exc).__name__
    prefix = f"{path}: "
    return text[len(prefix):] if text.startswith(prefix) else text


def find_safetensors(root: Path | str) -> list[_fs.Entry]:
    """Every `.safetensors` file under `root`, recursively, sorted by path.

    The same set as `_fs.safetensors_files` (case-insensitive suffix, any
    depth). In addition, an entry with that suffix that is not a regular
    file (a dangling symlink, a symlink loop, a fifo or a device) raises
    CouldNotRead naming it: a weight file that cannot be opened has not been
    checked, and leaving it out would score the rest as if it were all.

    Raises CouldNotRead when `root` cannot be walked (see `_fs.walk`) and
    when it holds no `.safetensors` file at all.
    """
    root_str = os.fspath(root)
    for entry in _fs.walk(root):
        if entry.kind != _fs.KIND_FILE and entry.rel.casefold().endswith(".safetensors"):
            what = entry.kind.replace("_", " ")
            raise CouldNotRead(f"cannot read {entry.path}: {what}")
    files = _fs.safetensors_files(root)
    if not files:
        raise CouldNotRead(f"no .safetensors files in {root_str}")
    return files


def open_safetensors(path: Path) -> tuple[dict[str, dict], int]:
    """Parse and validate a safetensors file's header.

    Returns `(header, data_start)`, where `data_start` is the file offset the
    tensors' `data_offsets` are relative to. Raises `MalformedSafetensors`
    (a CouldNotRead and a ValueError) naming the file if it cannot be read,
    if the header is malformed, or if any tensor's offsets are inconsistent
    with its shape and dtype, lie outside the file, or overlap another
    tensor. A file that fails here must not be read at all.
    """
    path = Path(path)
    try:
        header = read_safetensors_header(path)
        problems = validate_safetensors_offsets(path)
        if not problems:
            with open(path, "rb") as f:
                header_size = struct.unpack("<Q", f.read(8))[0]
    except (OSError, ValueError, struct.error) as exc:
        raise MalformedSafetensors(f"cannot read {path}: {_reason(exc, path)}") from exc
    if problems:
        shown = "; ".join(problems[:5])
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise MalformedSafetensors(
            f"cannot read {path}: inconsistent safetensors offsets: {shown}{more}")
    return header, 8 + header_size


def load_tensor_values(path: Path, name: str, info: dict, data_start: int) -> np.ndarray:
    """Read one tensor in a numpy dtype that holds every value exactly.

    That is the stored dtype itself (float64 stays float64, int64 stays
    int64), except BF16, which numpy has no dtype for and which is widened
    to float32 bit for bit. Use this to decide whether two tensors hold the
    same values, and `load_tensor_f32` for numerical work.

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
        raise MalformedSafetensors(
            f"cannot read {path}: tensor {name!r} spans {end - begin} bytes but shape "
            f"{shape} of {dtype} needs {n_elem * SAFETENSORS_DTYPE_BYTES[dtype]}"
        )

    raw_dtype = "<u2" if dtype == "BF16" else _NUMPY_DTYPES[dtype]
    try:
        raw = np.fromfile(path, dtype=raw_dtype, count=n_elem, offset=data_start + begin)
    except OSError as exc:
        raise MalformedSafetensors(f"cannot read {path}: {_reason(exc, Path(path))}") from exc
    if raw.size != n_elem:
        raise MalformedSafetensors(
            f"cannot read {path}: tensor {name!r} declares {n_elem} elements but only "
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
        out = raw
    return out.reshape(shape)


def load_tensor_f32(path: Path, name: str, info: dict, data_start: int) -> np.ndarray:
    """Read one tensor as a float32 array of its declared shape.

    `info` is the tensor's header entry and `data_start` comes from
    `open_safetensors`, which must have validated the file first.

    An F64 value beyond the float32 range becomes +Inf or -Inf here, and one
    below it becomes 0, without a warning. Check the stored values from
    `load_tensor_values` first when that matters (spectral and diff-base do
    not use this function for that reason).
    """
    values = load_tensor_values(path, name, info, data_start)
    # BF16 is already float32, so no second copy is made for it.
    with np.errstate(over="ignore", under="ignore"):
        return values.astype(np.float32, copy=False)


def _int_float_equal(i: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Element-wise exact equality of an integer array and a float array.

    numpy's promotion would compare them in a float dtype, where an integer
    above 2**53 (or 2**24 for float32) is rounded first, so I64 2**53+1
    compared equal to F64 2**53. Here a float equals an integer only when it
    is finite, integral and inside the integer dtype's range, and then the
    comparison is made in the integer dtype, which is exact.
    """
    info = np.iinfo(i.dtype)
    # Both bounds are 0 or a power of two, so float64 holds them exactly.
    lo = float(int(info.min))
    hi = float(int(info.max) + 1)
    with np.errstate(invalid="ignore", over="ignore"):
        f64 = f.astype(np.float64)   # exact for F16, F32 and F64
        ok = np.isfinite(f64)
        ok &= f64 >= lo
        ok &= f64 < hi
        ok &= f64 == np.floor(f64)
        as_int = np.where(ok, f64, 0.0).astype(i.dtype)
    return ok & (as_int == i)


def _int_int_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise exact equality of two integer arrays of any width and
    signedness. numpy before 2.0 compares int64 with uint64 in float64."""
    a_signed = np.issubdtype(a.dtype, np.signedinteger)
    b_signed = np.issubdtype(b.dtype, np.signedinteger)
    if a_signed == b_signed:
        common = np.int64 if a_signed else np.uint64
        return a.astype(common, copy=False) == b.astype(common, copy=False)
    s, u = (a, b) if a_signed else (b, a)
    # A negative value wraps in the cast, and is masked out by s >= 0.
    return (s >= 0) & (s.astype(np.uint64) == u.astype(np.uint64, copy=False))


def equal_elements(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean array, True where `a` and `b` hold exactly the same value.

    Same shape required. NaN-aware: a NaN at the same position on both
    sides counts as equal, a NaN on one side only does not. Infinities
    compare as values (+Inf equals +Inf only). -0.0 and 0.0 are the same
    value. The comparison is exact across dtypes: float widths are widened
    (exact), an integer is compared with a float only when the float is an
    integral value in the integer's range, and integers of different
    signedness are compared without going through a float. A BOOL is the
    integer 0 or 1.
    """
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.dtype == np.bool_ and b.dtype != np.bool_:
        a = a.astype(np.uint8)
    if b.dtype == np.bool_ and a.dtype != np.bool_:
        b = b.astype(np.uint8)
    a_float = np.issubdtype(a.dtype, np.floating)
    b_float = np.issubdtype(b.dtype, np.floating)
    if a_float and b_float:
        common = np.result_type(a.dtype, b.dtype)
        a2 = a.astype(common, copy=False)
        b2 = b.astype(common, copy=False)
        return (a2 == b2) | (np.isnan(a2) & np.isnan(b2))
    if a_float:
        return _int_float_equal(b, a)
    if b_float:
        return _int_float_equal(a, b)
    if a.dtype == b.dtype:
        return a == b
    return _int_int_equal(a, b)


def values_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """True when `a` and `b` have the same shape and exactly the same values.

    See `equal_elements` for the rules, which hold across dtypes: an I64
    2**53+1 is not equal to an F64 2**53, and an F32 1.5 is equal to an
    F64 1.5.
    """
    if a.shape != b.shape:
        return False
    if a.dtype == b.dtype:
        if np.issubdtype(a.dtype, np.floating):
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a, b))
    return bool(equal_elements(a, b).all())


def iter_tensors_f32(
    path: Path,
) -> Iterator[tuple[str, np.ndarray | None, UndecodableTensor | None]]:
    """Yield `(name, array, None)` for each tensor, in header order, one at a time.

    A tensor whose dtype cannot be decoded is yielded as
    `(name, None, UndecodableTensor)` rather than raised, so callers can report
    it and keep going. Any other problem with the file raises
    `MalformedSafetensors` (a ValueError) before anything is yielded.
    """
    header, data_start = open_safetensors(path)
    for name, info in header.items():
        try:
            yield name, load_tensor_f32(path, name, info, data_start), None
        except UndecodableTensor as exc:
            yield name, None, exc
