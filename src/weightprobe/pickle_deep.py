"""weightprobe.pickle_deep — multi-format pickle opcode scanning (v0.3).

Catches the nullifAI bypass class — pickle files compressed in non-ZIP
formats (7z, gzip, bz2, lzma/xz, tar) that evade HuggingFace's default
`picklescan` (which only inspects ZIP-wrapped pickles). As of early 2026,
~21% of HuggingFace models still ship in pickle format, including ~29 of
the top-100 most-downloaded.

Three-pass scan:
  1. Header inspection: identify file format by magic bytes. Protocol 0
     and 1 pickles have no header, so input that matches no magic is
     parsed as an opcode stream and counts as a pickle stream when it
     parses to a STOP opcode.
  2. Decompression: walk wrapped layers (e.g., tar.gz → gzip → tar →
     pickle). Recursion depth capped at 4 to prevent zip-bomb DoS. An
     archive member is read up to the member cap (256 MB), and the output
     of a gzip, bzip2 or xz layer up to the stream cap (1 GiB).
  3. Opcode scan: parse each extracted pickle stream opcode by opcode (the
     opcode table of `pickletools`, with argument readers that accept what
     `pickle.load` accepts, see `_genops`). Flag GLOBAL / STACK_GLOBAL /
     INST / OBJ opcodes whose targets are NOT in the conservative safe
     allow-list.

Nothing analysed is never clean. Each of these is a HIGH finding, so it
blocks a gate at the default floor:
  - the input (or a whole decompressed stream) is neither a recognised
    container nor a pickle stream (`pickle.unrecognised_input`)
  - a pickle stream does not parse (`pickle.opcode.parse_error`)
  - a container does not decompress (`pickle.decompress_failed.<fmt>`)
  - an archive member is over the member cap (`pickle.archive_member_unscanned`)
  - a gzip, bzip2 or xz layer is over the stream cap (`pickle.stream_over_cap`)
  - layers are nested deeper than the cap (`pickle.recursion_cap`)
  - an archive holds no file members (`pickle.archive_empty`)
  - an archive holds no pickle stream at all (`pickle.archive_no_pickle`)

A member of an archive is scanned as a pickle when it parses to STOP, when
it names an import before it stops parsing (GLOBAL, INST, or STACK_GLOBAL
over names on the stack or in the memo), or when its name ends in .pkl,
.pickle, .pck, .pt, .pth, .ckpt or .joblib. A scanned stream that does not
parse is a parse error.

A tar whose leading bytes also parse as a pickle that names an import (a
tar header starts with the member name, which can itself be a short
protocol 0 pickle) has that leading pickle scanned as well, whether or not
it reaches STOP.

DOES NOT catch (documented honest limitations):
  - Encrypted pickles. Defender's loader is the right place to refuse;
    a scanner can't decrypt what it doesn't have keys for.
  - Pickles whose payload is reached via legitimate-looking operations
    that the loader then triggers later (deferred-execution attacks).
  - Custom torch operators that wrap dangerous calls inside an allowed
    op type. Mitigated by flagging ALL GLOBAL outside the allow-list,
    not just specific bad modules.
  - Compression formats not yet recognised by header magic. Such input is
    reported as unrecognised (HIGH), not scanned.
  - Pickles concatenated together (multi-document streams), as in the
    legacy (non-zip) torch.save format: only the first pickle is scanned.
  - Members of a multi-member archive (zip, tar, 7z) that are neither a
    container nor a pickle by the rules above are recorded as unknown and
    not flagged, since archives routinely hold tensor data and metadata. A
    member with another name whose first opcode uses an argument spelling
    the unpickler accepts and this parser does not would be missed. The
    known spellings of that kind are handled (see `_genops`).
  - The model of the unpickler's stack and memo is bounded (about a
    million entries each). A STACK_GLOBAL whose names come from state the
    model has forgotten is reported as unresolvable (HIGH), so a very large
    benign pickle at protocol 4 or 5 can be flagged.
  - 7z archives are extracted to a temporary directory by py7zr before the
    size cap is applied, so a 7z decompression bomb is bounded by free disk
    space, not by the cap.

Allow-list philosophy: deny-by-default. We allow a small set of common,
well-known safe modules (builtins primitives, collections, torch core,
numpy reconstruction). Anything else is FLAGGED — defender can review
and either accept (extend allow-list locally) or reject.

Stdlib + py7zr only. py7zr is a HARD dependency (declared in
pyproject.toml); without it the nullifAI claim would silently fail on
default install.
"""
from __future__ import annotations

import bz2
import codecs
import gzip
import io
import lzma
import pickle
import pickletools
import re
import struct
import tarfile
import tempfile
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from weightprobe import _fs

# py7zr is a hard dep; if the import fails the install is broken.
try:
    import py7zr
    _HAS_7Z = True
except ImportError:
    _HAS_7Z = False

__all__ = [
    "PickleFinding",
    "PickleDeepReport",
    "scan_pickle_deep",
    "detect_format",
]


# ─── Configuration ─────────────────────────────────────────────────────────

# Maximum decompression recursion depth (tar.gz wrapping a tar wrapping a
# pickle is depth 3; depth 4 is the safety buffer; zip-bomb attacks tend
# to nest much deeper).
_MAX_DEPTH = 4

# Maximum extracted-data size accepted from any single layer (256 MB).
# Defender's loader will check too, but we refuse pathological cases up
# front. Real model weights live in tensor data, not in the pickle file
# itself, so 256 MB is generous.
_MAX_EXTRACTED_BYTES = 256 * 1024 * 1024

# Maximum output read from one gzip, bzip2 or xz layer (1 GiB). This is a
# memory bound, not a scan limit: gzip.decompress and its relatives have no
# output limit, so a small crafted stream could otherwise expand until the
# machine runs out of memory. It is separate from, and larger than, the
# member cap above, because 0.5.0 scanned a single stream of any size and a
# benign pickle bigger than 256 MB under gzip was clean there.
_MAX_STREAM_BYTES = 1024 * 1024 * 1024

# Archive members whose name says a loader will unpickle them. torch.load
# reads <prefix>/data.pkl from a zip. Such a member that does not parse is
# reported, whatever the parse failure was.
_PICKLE_MEMBER_NAME = re.compile(
    r"\.(?:pkl|pickle|pck|pt|pth|ckpt|joblib)\Z", re.IGNORECASE)

# Safe-module allow-list for pickle GLOBAL opcodes. Anything outside this
# list triggers a HIGH finding. The list is INTENTIONALLY CONSERVATIVE —
# extending it locally is the defender's choice; the upstream default is
# narrow on purpose.
_SAFE_PICKLE_MODULES = frozenset({
    # Python primitives — no execution risk.
    "builtins.dict", "builtins.list", "builtins.tuple", "builtins.set",
    "builtins.frozenset", "builtins.bytes", "builtins.bytearray",
    "builtins.complex", "builtins.range", "builtins.slice",
    "__builtin__.dict", "__builtin__.list", "__builtin__.tuple",
    "__builtin__.set", "__builtin__.frozenset",
    # collections.
    "collections.OrderedDict", "collections.defaultdict", "collections.deque",
    "collections.Counter", "collections.namedtuple",
    # torch core (model state-dict reconstruction). These are the ops
    # torch.load itself uses; legitimate model files cannot avoid them.
    "torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_tensor_v3",
    "torch._utils._rebuild_parameter", "torch._utils._rebuild_qtensor",
    "torch._utils._rebuild_sparse_tensor",
    "torch._utils._rebuild_sparse_csr_tensor",
    "torch.HalfStorage", "torch.FloatStorage", "torch.DoubleStorage",
    "torch.LongStorage", "torch.IntStorage", "torch.ShortStorage",
    "torch.CharStorage", "torch.ByteStorage", "torch.BoolStorage",
    "torch.BFloat16Storage", "torch.QUInt8Storage", "torch.QInt8Storage",
    "torch.QInt32Storage", "torch.Tensor", "torch.nn.Parameter",
    "torch.storage._load_from_bytes", "torch.storage.UntypedStorage",
    "torch.Size",
    # numpy reconstruction.
    "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar",
    "numpy.ndarray", "numpy.dtype",
    "numpy.dtypes.Float32DType", "numpy.dtypes.Float64DType",
    "numpy.dtypes.Int32DType", "numpy.dtypes.Int64DType",
    # safetensors (rare; usually paired with the binary tensor format).
    "safetensors.numpy._np_dtype_to_safetensors_dtype",
    # NumPy 2.x renamed numpy.core.* to numpy._core.*. Both forms are
    # legitimate; include both for forward/backward compatibility.
    "numpy._core.multiarray._reconstruct", "numpy._core.multiarray.scalar",
    "numpy._core.numeric._frombuffer",
    "numpy._core.multiarray.ndarray",
})

# Opcodes that introduce a callable into the unpickler. Any of these
# whose target module.attr is NOT in _SAFE_PICKLE_MODULES is flagged.
_DANGEROUS_OPCODES = frozenset({
    "GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "BUILD", "REDUCE",
})


# ─── Format detection by magic bytes ──────────────────────────────────────

# Each entry: (magic_offset, magic_bytes, label, decompressor_callable_or_None).
# decompressor_callable: bytes -> bytes  (None means we walk the contents
# differently — e.g. tar, zip).
_FORMAT_MAGICS = [
    (0, b"\x1f\x8b", "gzip", "gzip"),
    (0, b"BZh", "bzip2", "bzip2"),
    (0, b"7z\xbc\xaf\x27\x1c", "7z", "7z"),
    (0, b"\xfd7zXZ\x00", "xz", "xz"),
    (0, b"PK\x03\x04", "zip", "zip"),
    # A zip with no members is only its end-of-central-directory record.
    (0, b"PK\x05\x06", "zip", "zip"),
    (257, b"ustar", "tar", "tar"),
    # Raw pickle protocol headers. Protocol 2+ starts with a PROTO opcode.
    # Protocols 0 and 1 have no header and may start with any opcode, so
    # they are recognised by parsing instead (see _probe_pickle).
    (0, b"\x80\x02", "pickle_p2", None),
    (0, b"\x80\x03", "pickle_p3", None),
    (0, b"\x80\x04", "pickle_p4", None),
    (0, b"\x80\x05", "pickle_p5", None),
]


@dataclass
class PickleFinding:
    severity: str
    rule_id: str
    reason: str
    location: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PickleDeepReport:
    file_path: str
    detected_format: str  # gzip, bzip2, 7z, xz, zip, tar, pickle_p4, unknown
    layers_walked: list[str] = field(default_factory=list)
    pickle_streams_scanned: int = 0
    findings: list[PickleFinding] = field(default_factory=list)
    n_findings: int = 0

    @property
    def is_clean(self) -> bool:
        return self.n_findings == 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["findings"] = [f.to_dict() for f in self.findings]
        d["is_clean"] = self.is_clean
        return d


# What a pickle parse can raise on input that is not a well-formed stream.
# The readers raise ValueError for most problems (UnicodeDecodeError is a
# ValueError). The others are listed so that a malformed stream is a
# finding and never a traceback.
_PARSE_ERRORS = (
    ValueError, pickle.UnpicklingError, EOFError, IndexError, struct.error,
    OverflowError,
)


def _is_import_name(value) -> bool:
    """True when `value` is a dotted name an unpickler could import."""
    return (isinstance(value, str) and bool(value)
            and all(part.isidentifier() for part in value.split(".")))


# ─── Opcode parsing that matches the unpickler ────────────────────────────
#
# pickletools.genops is stricter than pickle.load for some line-based
# arguments, so a stream could stop parsing in the scanner at an opcode the
# unpickler accepts, and everything after it (an import, a REDUCE) went
# unscanned. Known cases: INT and LONG are read by the unpickler with base 0
# (int(s, 0) in pickle.py, strtol and PyLong_FromString in _pickle.c), so
# "0x1" is accepted, and _pickle.c reads a numeric line (INT, LONG, FLOAT,
# PUT, GET) as a C string, so it stops at a NUL byte. pickletools reads
# base 10 and the whole line. Python 3.10's
# pickletools also decodes STRING and GLOBAL arguments as ASCII and applies
# escape decoding to GLOBAL names, where the unpickler decodes them as UTF-8
# with no escapes. The readers below accept everything the unpickler
# accepts for those opcodes. Accepting more than the unpickler only means
# the scanner reads further than a load would, which never hides a finding.

_OPCODES = {op.code.encode("latin-1"): op for op in pickletools.opcodes}

def _read_line(f) -> bytes:
    line = f.readline()
    if not line.endswith(b"\n"):
        raise ValueError("no newline found when trying to read a line argument")
    return line[:-1]


def _as_c_string(s: bytes) -> list[bytes]:
    """The forms of a line argument to try: the whole line, and the part the
    C unpickler sees, which ends at the first NUL byte."""
    return [s, s.split(b"\x00", 1)[0]] if b"\x00" in s else [s]


def _read_int_arg(f, long_form: bool = False) -> int:
    """Base 10 first, so a PUT or GET index reads as the unpickler reads it,
    then base 0, which INT and LONG also accept."""
    s = _read_line(f)
    if long_form and s.endswith(b"L"):
        s = s[:-1]
    for form in _as_c_string(s):
        for base in (10, 0):
            try:
                return int(form, base)
            except ValueError:
                pass
    raise ValueError(f"invalid integer argument {s[:40]!r}")


def _read_float_arg(f) -> float:
    s = _read_line(f)
    for form in _as_c_string(s):
        try:
            return float(form)
        except ValueError:
            pass
    raise ValueError(f"invalid float argument {s[:40]!r}")


def _read_string_arg(f) -> str:
    s = _read_line(f)
    if len(s) < 2 or s[:1] not in (b"'", b'"') or s[-1:] != s[:1]:
        raise ValueError("the STRING opcode argument must be quoted")
    return codecs.escape_decode(s[1:-1])[0].decode("latin-1")


def _read_name_pair_arg(f) -> str:
    module = _read_line(f).decode("utf-8")
    name = _read_line(f).decode("utf-8")
    return f"{module} {name}"


def _read_persid_arg(f) -> str:
    return _read_line(f).decode("latin-1")


_ARG_READERS = {
    "INT": _read_int_arg,
    "LONG": lambda f: _read_int_arg(f, long_form=True),
    "PUT": _read_int_arg,
    "GET": _read_int_arg,
    "FLOAT": _read_float_arg,
    "STRING": _read_string_arg,
    "GLOBAL": _read_name_pair_arg,
    "INST": _read_name_pair_arg,
    "PERSID": _read_persid_arg,
}


def _genops(data: bytes):
    """Yield (opcode, arg, pos) like pickletools.genops, with the argument
    readers above. Parses only: nothing is unpickled."""
    f = io.BytesIO(data)
    while True:
        pos = f.tell()
        code = f.read(1)
        op = _OPCODES.get(code)
        if op is None:
            if not code:
                raise ValueError("pickle exhausted before seeing STOP")
            raise ValueError(f"at position {pos}, opcode {code!r} unknown")
        reader = _ARG_READERS.get(op.name)
        if reader is not None:
            arg = reader(f)
        elif op.arg is None:
            arg = None
        else:
            arg = op.arg.reader(f)
        yield op, arg, pos
        if op.name == "STOP":
            return


@dataclass
class _Probe:
    """What a parse-only pass over some bytes saw. Nothing is unpickled."""
    reached_stop: bool
    max_proto: int       # highest protocol among the opcodes parsed
    named_import: bool   # GLOBAL, INST or STACK_GLOBAL naming an importable target
    error: str           # why the parse stopped early, or ""
    findings: list = field(default_factory=list)


def _probe_pickle(data: bytes) -> _Probe:
    """Parse `data` as a pickle opcode stream, without unpickling it."""
    return _simulate(data, "")


def _headerless_label(probe: _Probe) -> str:
    return f"pickle_p{probe.max_proto}" if probe.max_proto <= 1 else "pickle_headerless"


def _magic_format(data: bytes) -> str | None:
    for offset, magic, label, _ in _FORMAT_MAGICS:
        if len(data) > offset + len(magic) and data[offset:offset + len(magic)] == magic:
            return label
    return None


def detect_format(data: bytes) -> str:
    """Detect the format of `data`. Returns one of: gzip, bzip2, 7z, xz,
    zip, tar, pickle_pN (N=0-5), pickle_headerless, or 'unknown'.

    Containers and protocol 2+ pickles are recognised by magic bytes. Input
    that matches no magic is parsed as a pickle opcode stream (nothing is
    unpickled) and reported as pickle_p0 or pickle_p1 when it parses to a
    STOP opcode, since those protocols have no header.
    """
    label = _magic_format(data)
    if label is not None:
        return label
    probe = _probe_pickle(data)
    return _headerless_label(probe) if probe.reached_stop else "unknown"


# ─── Decompression ─────────────────────────────────────────────────────────

def _read_capped(stream, member_name: str, unscanned: list[str] | None) -> bytes | None:
    """Read a member, bounded by the bytes actually read.

    Defect 10: the zip and tar branches used to decide whether a member was
    too big from the size the ARCHIVE DECLARED (`ZipInfo.file_size`,
    `TarInfo.size`). Both come from attacker-controlled headers, and a zip
    member whose central-directory size is inflated past the cap still reads
    back intact, so a four-byte edit hid the member from the scanner while
    leaving it readable for a consuming loader.

    Reading one byte past the cap tells us the member is over it without
    trusting any declared number, and an over-cap member is recorded in
    `unscanned` so the caller can report it instead of dropping it.
    """
    body = stream.read(_MAX_EXTRACTED_BYTES + 1)
    if len(body) > _MAX_EXTRACTED_BYTES:
        if unscanned is not None:
            unscanned.append(member_name)
        return None
    return body


class _DecompressFailed(Exception):
    """A layer could not be decompressed. The message says why."""


# What a corrupt or truncated compressed stream or archive can raise.
# zlib.error and lzma.LZMAError are not OSError subclasses, so a corrupt
# deflate stream used to escape as a traceback.
_DECOMPRESS_ERRORS = (
    OSError, EOFError, ValueError, zlib.error, lzma.LZMAError,
    zipfile.BadZipFile, tarfile.TarError, NotImplementedError, struct.error,
    RuntimeError,
)

class _StreamOverCap(Exception):
    """A gzip, bzip2 or xz layer decompresses to more than _MAX_STREAM_BYTES."""

_STREAM_READERS = {
    "gzip": lambda buf: gzip.GzipFile(fileobj=buf, mode="rb"),
    "bzip2": lambda buf: bz2.BZ2File(buf, mode="rb"),
    "xz": lambda buf: lzma.LZMAFile(buf, mode="rb"),
}


def _fail(exc: BaseException) -> _DecompressFailed:
    return _DecompressFailed(f"{type(exc).__name__}: {str(exc)[:120]}")


def _decompress_layer(
    data: bytes, fmt: str, unscanned: list[str] | None = None,
) -> bytes | list[tuple[str, bytes]]:
    """Decompress one layer. Returns:
      - bytes (single-stream formats: gzip, bzip2, xz)
      - list of (member_name, member_bytes) (multi-stream: tar, zip, 7z)

    Raises _DecompressFailed when the layer cannot be decompressed, so the
    caller reports it instead of treating the layer as empty.

    Any member that could not be scanned is appended to `unscanned`, so the
    caller can emit a finding for it. Silently dropping one is what made a
    crafted archive come back clean (defect 10).

    A single-stream layer is read up to _MAX_STREAM_BYTES and raises
    _StreamOverCap past that, since gzip.decompress and its relatives have
    no output limit.
    """
    if len(data) > _MAX_EXTRACTED_BYTES:
        raise _DecompressFailed(
            f"the layer is {len(data)} bytes, over the {_MAX_EXTRACTED_BYTES}-byte cap")

    if fmt in _STREAM_READERS:
        try:
            with _STREAM_READERS[fmt](io.BytesIO(data)) as stream:
                body = stream.read(_MAX_STREAM_BYTES + 1)
        except _DECOMPRESS_ERRORS as exc:
            raise _fail(exc) from exc
        if len(body) > _MAX_STREAM_BYTES:
            raise _StreamOverCap()
        return body
    if fmt == "7z":
        if not _HAS_7Z:
            raise _DecompressFailed("py7zr is not installed")
        # py7zr 1.x dropped in-memory readall(); use a tempdir + extractall.
        # NB: py7zr preserves the archive's original permission bits — if
        # the packed file had mode 0 (some archivers do this), the extracted
        # file becomes unreadable. We chmod each extracted file to 0o644
        # before reading. The tempdir is auto-cleaned on context exit.
        try:
            import os as _os
            members: list[tuple[str, bytes]] = []
            with tempfile.TemporaryDirectory() as td:
                with py7zr.SevenZipFile(io.BytesIO(data), mode="r") as archive:
                    names = archive.getnames()
                    archive.extractall(path=td)
                for name in names:
                    fp = Path(td) / name
                    if not fp.is_file():
                        continue
                    try:
                        _os.chmod(fp, 0o644)
                    except OSError:
                        pass
                    with open(fp, "rb") as fh:
                        body = _read_capped(fh, name, unscanned)
                    if body is None:
                        continue
                    members.append((name, body))
            return members
        except Exception as exc:
            # py7zr raises many unrelated exception types for a bad archive.
            # Each of them means the same thing here: nothing inside it was
            # scanned. The caller reports that at HIGH.
            raise _fail(exc) from exc
    if fmt == "zip":
        try:
            members = []
            with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    with zf.open(info, "r") as f:
                        body = _read_capped(f, info.filename, unscanned)
                    if body is None:
                        continue
                    members.append((info.filename, body))
            return members
        except _DECOMPRESS_ERRORS as exc:
            raise _fail(exc) from exc
    if fmt == "tar":
        try:
            members = []
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    body_stream = tf.extractfile(member)
                    if body_stream is None:
                        if unscanned is not None:
                            unscanned.append(member.name)
                        continue
                    body = _read_capped(body_stream, member.name, unscanned)
                    if body is None:
                        continue
                    members.append((member.name, body))
            return members
        except _DECOMPRESS_ERRORS as exc:
            raise _fail(exc) from exc
    raise _DecompressFailed(f"no decompressor for format {fmt!r}")


# ─── Pickle opcode scanning ────────────────────────────────────────────────

# Inside a pickle stream, opcodes appear sequentially. GLOBAL / STACK_GLOBAL
# push a callable named by (module, name); REDUCE pops a callable and its
# args; etc. For GLOBAL and INST the names are the opcode argument. For
# STACK_GLOBAL they are the top two stack items, which a pickle often
# pushes with BINGET from the memo, so the scanner keeps a small model of
# the stack and the memo.

# A sentinel pushed on the simulated stack for non-string values. The
# only thing the STACK_GLOBAL resolver cares about is the top-two values
# being strings; non-strings flow through as opaque markers.
class _NonStringItem:
    __slots__ = ()
    def __repr__(self):
        return "<non-string>"
_NON_STRING = _NonStringItem()


class _MarkItem:
    __slots__ = ()
    def __repr__(self):
        return "<mark>"
_MARK = _MarkItem()


# A sentinel for a value the model has forgotten (past its bounds, see
# below). The unpickler may hold a string there, so a STACK_GLOBAL over it
# counts as naming an import. A plain non-string does not: STACK_GLOBAL over
# an empty stack fails in the unpickler before it imports anything, and an
# .npy member starts with that opcode byte.
class _UnknownItem:
    __slots__ = ()
    def __repr__(self):
        return "<forgotten>"
_UNKNOWN = _UnknownItem()


# Opcodes that push exactly one string onto the pickle stack.
_PUSH_STRING_OPS = {
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
    "SHORT_BINSTRING", "BINSTRING", "STRING",
}
# Memoize-store opcodes (don't change stack, just record top in memo).
_MEMO_STORE_OPS = {"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"}

# Bounds on the model of the unpickler's stack and memo, so a stream of a
# billion one-byte pushes or memo stores (a few MB under gzip) cannot
# exhaust memory. Past a bound the model forgets its oldest state. A
# STACK_GLOBAL whose names it no longer has resolves to <unresolvable>,
# which is flagged HIGH, and counts as naming an import, so a member that
# does not parse is still scanned. The model never resolves to a wrong name.
_MODEL_STACK_LIMIT = 1 << 20
_MODEL_MEMO_LIMIT = 1 << 20
# Memo-fetch opcodes (push memo'd value onto stack).
_MEMO_FETCH_OPS = {"GET", "BINGET", "LONG_BINGET"}


def _apply_stack_effect(op, stack: list) -> None:
    """Apply an opcode's documented stack effect (pickletools stack_before
    and stack_after) to the model. Every value it pushes is a non-string.
    An opcode that takes a slice pops down to the topmost mark, as the
    unpickler does."""
    before = op.stack_before
    if pickletools.markobject in before:
        while stack and stack[-1] is not _MARK:
            stack.pop()
        if stack:
            stack.pop()
        n_pop = before.index(pickletools.markobject)
    else:
        n_pop = len(before)
    del stack[max(0, len(stack) - n_pop):]
    for item in op.stack_after:
        stack.append(_MARK if item is pickletools.markobject else _NON_STRING)


def _scan_pickle_stream(data: bytes, location_prefix: str) -> list[PickleFinding]:
    """Scan one pickle stream for GLOBAL/STACK_GLOBAL/INST/OBJ opcodes
    outside the allow-list. See _simulate."""
    return _simulate(data, location_prefix).findings


def _simulate(data: bytes, location_prefix: str) -> _Probe:
    """Parse one pickle stream and report its imports. Nothing is unpickled.

    Uses a minimal stack and memo model so STACK_GLOBAL resolution
    accounts for BINGET (memo-fetch) interleaved between string pushes.
    The naive last-two-pushes approach mis-resolves almost every legitimate
    numpy pickle.

    The returned probe also says whether the stream reached STOP and
    whether any opcode named an importable target, which the walker uses to
    decide whether bytes are a pickle at all.
    """
    findings: list[PickleFinding] = []
    max_proto = 0
    named = False
    reached_stop = False
    error = ""
    stack: list = []  # simulated pickle stack: strings, _NON_STRING or _MARK
    memo: dict = {}   # memo index -> value
    # Set once the memo holds more than _MODEL_MEMO_LIMIT keys. From then on
    # the unpickler's len(memo) is at least memo_floor, so MEMOIZE writes at
    # an index of memo_floor or more. Keys below it are kept exact, and new
    # keys are no longer recorded.
    memo_floor = None
    # Set once the bottom of the stack has been forgotten. From then on a pop
    # past what is kept, or a mark the model no longer has, gives _UNKNOWN.
    forgot_stack = False

    def pop():
        if stack:
            return stack.pop()
        return _UNKNOWN if forgot_stack else _NON_STRING

    def top():
        if stack:
            return stack[-1]
        return _UNKNOWN if forgot_stack else _NON_STRING

    try:
        for op_info, arg, pos in _genops(data):
            op_name = op_info.name
            max_proto = max(max_proto, op_info.proto)
            if len(stack) > _MODEL_STACK_LIMIT:
                # Forget the bottom of the stack. Pops that reach past what
                # is kept give _UNKNOWN, so nothing resolves wrongly and a
                # STACK_GLOBAL over them still counts as a possible import.
                del stack[:len(stack) - _MODEL_STACK_LIMIT // 2]
                forgot_stack = True

            # ── push opcodes ─────────────────────────────────────────────
            if op_name in _PUSH_STRING_OPS:
                stack.append(arg if isinstance(arg, str) else _NON_STRING)
                continue
            if op_name == "DUP":
                stack.append(top())
                continue

            # ── memo store/fetch ─────────────────────────────────────────
            # MEMOIZE stores at index len(memo), as pickle.load does. A
            # separate counter drifts from that as soon as a PUT names an
            # index of its own, and then BINGET resolved to a different
            # string than the unpickler fetches. A store is recorded even
            # when the model's stack is empty, so the indices stay aligned.
            if op_name in _MEMO_STORE_OPS:
                value = top()
                if memo_floor is None:
                    memo[len(memo) if op_name == "MEMOIZE" else arg] = value
                    if len(memo) > _MODEL_MEMO_LIMIT:
                        memo_floor = len(memo)
                        for key in [k for k in memo if not 0 <= k < memo_floor]:
                            memo[key] = _UNKNOWN
                elif op_name != "MEMOIZE":
                    # A MEMOIZE in the unpickler writes at len(memo), which
                    # is memo_floor or more, so keys below the floor stay
                    # exact. Keys at or above it are no longer known.
                    if 0 <= arg < memo_floor:
                        memo[arg] = value
                    elif arg in memo:
                        memo[arg] = _UNKNOWN
                continue
            if op_name in _MEMO_FETCH_OPS:
                if arg in memo:
                    stack.append(memo[arg])
                elif memo_floor is not None and not 0 <= arg < memo_floor:
                    stack.append(_UNKNOWN)
                else:
                    # The unpickler fails on a key it never stored.
                    stack.append(_NON_STRING)
                continue

            # ── GLOBAL / STACK_GLOBAL / INST / OBJ — the analysis points ─
            if op_name == "GLOBAL":
                if isinstance(arg, str):
                    module, _, name = arg.partition(" ")
                    named = named or (_is_import_name(module) and _is_import_name(name))
                    target = arg.replace(" ", ".", 1) if " " in arg else arg
                else:
                    target = str(arg)
                if target not in _SAFE_PICKLE_MODULES:
                    findings.append(PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.global_unsafe",
                        reason=(
                            f"Pickle GLOBAL opcode references '{target}' which "
                            f"is NOT on the safe-module allow-list. Classic "
                            f"malicious-pickle attack vector (e.g. os.system, "
                            f"subprocess.run, builtins.eval). Defender review "
                            f"required before loading."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    ))
                stack.append(_NON_STRING)  # GLOBAL pushes the resolved callable
                continue

            if op_name == "STACK_GLOBAL":
                # Pop 2; resolve module.name from the actual stack top.
                attr_name = pop()
                module_name = pop()
                if isinstance(module_name, str) and isinstance(attr_name, str):
                    target = f"{module_name}.{attr_name}"
                    named = named or (_is_import_name(module_name)
                                      and _is_import_name(attr_name))
                else:
                    target = "<unresolvable>"
                    # A name the model forgot may be a string the unpickler
                    # imports, so this may be an import.
                    named = named or (
                        (module_name is _UNKNOWN or isinstance(module_name, str))
                        and (attr_name is _UNKNOWN or isinstance(attr_name, str)))
                stack.append(_NON_STRING)  # push the resolved callable
                if target not in _SAFE_PICKLE_MODULES:
                    findings.append(PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.stack_global_unsafe",
                        reason=(
                            f"Pickle STACK_GLOBAL resolves to '{target}' which "
                            f"is NOT on the safe-module allow-list. Defender "
                            f"review required before loading."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    ))
                continue

            if op_name in {"INST", "OBJ"}:
                if op_name == "INST" and isinstance(arg, str):
                    module, _, name = arg.partition(" ")
                    named = named or (_is_import_name(module) and _is_import_name(name))
                target = arg.replace(" ", ".", 1) if isinstance(arg, str) and " " in arg else str(arg)
                if target not in _SAFE_PICKLE_MODULES:
                    findings.append(PickleFinding(
                        severity="HIGH",
                        rule_id="pickle.opcode.inst_obj_unsafe",
                        reason=(
                            f"Pickle INST/OBJ opcode targets '{target}' which "
                            f"is NOT on the safe-module allow-list. Old-style "
                            f"class instantiation can invoke arbitrary code."
                        ),
                        location=f"{location_prefix}:opcode_pos={pos}",
                    ))
                _apply_stack_effect(op_info, stack)
                continue

            if op_name == "STOP":
                reached_stop = True
                continue

            # ── everything else: the documented stack effect ─────────────
            _apply_stack_effect(op_info, stack)
    except _PARSE_ERRORS as e:
        error = f"{type(e).__name__}: {str(e)[:120]}"
        # 0.5.0 named pickletools.UnpicklingError here, which does not
        # exist, so building the except tuple raised AttributeError and every
        # unparseable stream crashed the scan. Raised from MEDIUM to HIGH:
        # opcodes after the parse error were not scanned, and an unpickler
        # runs the opcodes before that point before it notices the error.
        findings.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.opcode.parse_error",
            reason=(
                f"Pickle stream could not be parsed ({error}), so the opcodes "
                f"after that point were NOT scanned and this stream has not "
                f"been cleared. nullifAI-class attacks include broken-pickle "
                f"bypasses, and an unpickler runs every opcode before the "
                f"break before it fails."
            ),
            location=location_prefix,
        ))
    return _Probe(reached_stop, max_proto, named, error, findings)


# ─── Recursive walker ──────────────────────────────────────────────────────

def _walk(
    data: bytes,
    location: str,
    depth: int,
    layers_log: list[str],
    findings_log: list[PickleFinding],
    pickle_streams_count_log: list[int],
    whole: bool = True,
    member: str = "",
) -> None:
    """Classify `data`, scan it or descend into it.

    whole: `data` is the entire input or the entire output of a single-stream
    layer (gzip, bzip2, xz), as opposed to one member of a multi-member
    archive. Whole data that is neither a container nor a pickle stream
    means nothing was analysed, which is a HIGH finding.

    member: the member name when `data` is one member of an archive.
    """
    if depth > _MAX_DEPTH:
        findings_log.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.recursion_cap",
            reason=(
                f"Layers are nested deeper than the depth cap of {_MAX_DEPTH}, "
                f"so the content below layer {_MAX_DEPTH} was NOT scanned and "
                f"this artifact has not been cleared. Possible zip-bomb or "
                f"deliberate nesting to hide a payload from scanners. Raised "
                f"from MEDIUM: at the default HIGH severity floor a MEDIUM let "
                f"unscanned content pass a gate. Unwrap and scan the inner "
                f"layers separately before trusting the artifact."
            ),
            location=location,
        ))
        return

    fmt = _magic_format(data)
    probe = None
    if fmt is None:
        probe = _simulate(data, location)
        if probe.reached_stop:
            fmt = _headerless_label(probe)
        elif probe.named_import:
            # It does not parse, but it imports something (by GLOBAL, INST,
            # or STACK_GLOBAL over names fetched from the memo), and an
            # unpickler runs the import before it reaches the break. Scan
            # it: the import and a parse error are reported.
            fmt = "pickle_malformed"
        elif not whole and _PICKLE_MEMBER_NAME.search(member):
            # The member's name says a loader unpickles it, so a parse
            # failure is reported whatever it was. The parse may fail on
            # something the unpickler accepts, before any import is seen.
            fmt = "pickle_malformed"
        else:
            fmt = "unknown"
    layers_log.append(f"{location}={fmt}")

    if fmt.startswith("pickle_"):
        pickle_streams_count_log[0] += 1
        if probe is None:
            probe = _simulate(data, location)
        findings_log.extend(probe.findings)
        return

    if fmt == "unknown":
        if whole:
            findings_log.append(PickleFinding(
                severity="HIGH",
                rule_id="pickle.unrecognised_input",
                reason=(
                    f"Input is neither a recognised container (gzip, bzip2, "
                    f"xz, 7z, zip, tar) nor a parseable pickle stream "
                    f"({probe.error}), so NOTHING was "
                    f"scanned and it has not been cleared. It may use a "
                    f"compression format weightprobe does not recognise."
                ),
                location=location,
            ))
        # A member of a multi-member archive that is not a pickle is normal
        # (tensor storage, a version file, JSON) and is only logged.
        return

    # A tar keeps its magic at offset 257 and starts with the member name,
    # so the same bytes can also be a pickle that pickle.load would run.
    # Scan such a leading pickle as well, when it names something to import,
    # whether or not it reaches STOP: the header goes on with NUL padding,
    # which is not an opcode, but pickle.load has run the import and any
    # REDUCE before it fails there. Ordinary names parse as harmless opcodes:
    # data.pkl is DICT APPEND TUPLE APPEND STOP, and out.bin starts with OBJ,
    # which names nothing, so neither is reported.
    # The other containers start with their magic, which pickle.load cannot
    # get past: 'PK' of a zip is PERSID, which fails in an unpickler without
    # persistent_load, and the gzip, xz and 7z magics are not opcodes. Read
    # as opcodes anyway, a stored zip's PERSID line can end inside a text
    # member whose next line looks like a GLOBAL, which is a false finding.
    if fmt == "tar":
        lead = _simulate(data, f"{location}<leading pickle>")
        if lead.named_import:
            findings_log.extend(lead.findings)

    unscanned: list[str] = []
    try:
        decompressed = _decompress_layer(data, fmt, unscanned)
    except _DecompressFailed as exc:
        decompressed = None
        failure = str(exc)
    except _StreamOverCap:
        findings_log.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.stream_over_cap",
            reason=(
                f"The {fmt} layer decompresses to more than the "
                f"{_MAX_STREAM_BYTES}-byte cap on decompressed output, so its "
                f"content was NOT scanned and this artifact has not been "
                f"cleared. A small stream that expands this far is the shape "
                f"of a decompression bomb. If the content is expected to be "
                f"this large, decompress it and scan the result directly."
            ),
            location=f"{location}/<{fmt}>",
        ))
        return
    for member_name in unscanned:
        # An archive member we could not read is not a clean member. Reporting
        # it at HIGH is deliberate: HIGH is the CLI's default severity floor,
        # so an unscanned member blocks a gate rather than passing quietly.
        findings_log.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.archive_member_unscanned",
            reason=(
                f"Archive member {member_name!r} exceeds the "
                f"{_MAX_EXTRACTED_BYTES}-byte scan cap and was NOT scanned, so "
                f"this archive has not been cleared. A crafted archive can "
                f"declare an oversize member to hide a payload from scanners "
                f"while leaving it readable for a loader. Extract and scan "
                f"this member separately before trusting the artifact."
            ),
            location=f"{location}/<{fmt}>/{member_name}",
        ))
    if decompressed is None:
        findings_log.append(PickleFinding(
            severity="HIGH",
            rule_id=f"pickle.decompress_failed.{fmt}",
            reason=(
                f"Detected a {fmt} layer but decompression failed "
                f"({failure}), so NOTHING "
                f"inside it was scanned and this artifact has not been cleared. "
                f"The format may be malformed or need a dependency weightprobe "
                f"does not have. nullifAI-class attacks include malformed-"
                f"archive bypasses, and a header edit that breaks the archive "
                f"reader is one of them. Raised from LOW in 0.5.0: at the "
                f"default HIGH severity floor a LOW let an unreadable archive "
                f"pass a gate, which is the fail-open case weightprobe's own "
                f"security policy treats as a vulnerability."
            ),
            location=location,
        ))
        return

    if isinstance(decompressed, list) and not decompressed and not unscanned:
        findings_log.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.archive_empty",
            reason=(
                f"The {fmt} archive holds no file members, so NOTHING was "
                f"scanned and it has not been cleared. A scan that analysed "
                f"nothing is not a clean result."
            ),
            location=location,
        ))
        return

    if isinstance(decompressed, bytes):
        _walk(decompressed, f"{location}/<{fmt}>", depth + 1, layers_log,
              findings_log, pickle_streams_count_log, whole=True)
    else:
        # List of (name, bytes) members.
        for member_name, member_data in decompressed:
            # In ZIP archives produced by modern torch.save, the actual
            # pickle is in `data.pkl` or similar. Walk every member. A member
            # that is not a pickle (tensor storage, metadata) is logged as
            # 'unknown' and not flagged.
            sub_location = f"{location}/<{fmt}>/{member_name}"
            _walk(member_data, sub_location, depth + 1, layers_log,
                  findings_log, pickle_streams_count_log, whole=False,
                  member=member_name)


# ─── Top-level entry point ─────────────────────────────────────────────────

def scan_pickle_deep(path: Path | str) -> PickleDeepReport:
    """Scan a (possibly compressed) pickle file. Returns PickleDeepReport.

    Does not raise on findings. Raises weightprobe.errors.CouldNotRead when
    the file is missing, is not a regular file, or cannot be read.
    """
    p = Path(path)
    data = _fs.read_bytes(p)

    layers_log: list[str] = []
    findings_log: list[PickleFinding] = []
    pickle_streams_count_log: list[int] = [0]

    _walk(data, "", 0, layers_log, findings_log, pickle_streams_count_log)
    if pickle_streams_count_log[0] == 0 and not any(
            f.severity == "HIGH" for f in findings_log):
        # Only reachable through an archive: whole input that is not a
        # container or a pickle already has its own finding. An archive whose
        # members are all text, tensor data or empty gave no pickle stream to
        # scan, and nothing analysed is not a clean result.
        findings_log.append(PickleFinding(
            severity="HIGH",
            rule_id="pickle.archive_no_pickle",
            reason=(
                "The input was unpacked, but none of its members is a pickle "
                "stream, so NO pickle opcodes were scanned and it has not been "
                "cleared. A member that a loader unpickles may use an encoding "
                "or format weightprobe does not recognise."
            ),
            location="",
        ))
    # The walk logs the top layer first, as "=<format>". Reading it back
    # saves a second parse of a headerless pickle.
    initial_fmt = layers_log[0].split("=", 1)[1] if layers_log else detect_format(data)

    return PickleDeepReport(
        file_path=str(p),
        detected_format=initial_fmt,
        layers_walked=layers_log,
        pickle_streams_scanned=pickle_streams_count_log[0],
        findings=findings_log,
        n_findings=len(findings_log),
    )
