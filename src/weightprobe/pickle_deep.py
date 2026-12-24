"""weightprobe.pickle_deep — multi-format pickle opcode scanning (v0.3).

Catches the nullifAI bypass class — pickle files compressed in non-ZIP
formats (7z, gzip, bz2, lzma/xz, tar) that evade HuggingFace's default
`picklescan` (which only inspects ZIP-wrapped pickles). As of early 2026,
~21% of HuggingFace models still ship in pickle format, including ~29 of
the top-100 most-downloaded.

Three-pass scan:
  1. Header inspection — identify file format by magic bytes.
  2. Decompression — walk wrapped layers (e.g., tar.gz → gzip → tar →
     pickle). Recursion depth capped at 4 to prevent zip-bomb DoS.
  3. Opcode scan — use `pickletools.genops()` on each extracted pickle
     stream. Flag GLOBAL / STACK_GLOBAL / REDUCE / INST / OBJ opcodes
     whose targets are NOT in the conservative safe allow-list.

DOES NOT catch (documented honest limitations):
  - Encrypted pickles. Defender's loader is the right place to refuse;
    a scanner can't decrypt what it doesn't have keys for.
  - Pickles whose payload is reached via legitimate-looking operations
    that the loader then triggers later (deferred-execution attacks).
  - Custom torch operators that wrap dangerous calls inside an allowed
    op type. Mitigated by flagging ALL GLOBAL outside the allow-list,
    not just specific bad modules.
  - Compression formats not yet recognised by header magic.
  - Pickles concatenated together (multi-document streams) — only the
    first pickle is scanned.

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
import gzip
import io
import lzma
import pickletools
import re
import tarfile
import tempfile
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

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
    (257, b"ustar", "tar", "tar"),
    # Raw pickle protocol headers. Protocol 2+ uses \x80 byte; protocols
    # 0/1 don't have a clean magic, so we only catch the modern shape
    # explicitly. Pre-protocol-2 files get an UNKNOWN classification.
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


def detect_format(data: bytes) -> str:
    """Detect file format by magic bytes. Returns one of: gzip, bzip2, 7z,
    xz, zip, tar, pickle_pN (N=2-5), or 'unknown'.
    """
    for offset, magic, label, _ in _FORMAT_MAGICS:
        if len(data) > offset + len(magic) and data[offset:offset + len(magic)] == magic:
            return label
    return "unknown"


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


def _decompress_layer(
    data: bytes, fmt: str, unscanned: list[str] | None = None,
) -> bytes | list[tuple[str, bytes]] | None:
    """Decompress one layer. Returns:
      - bytes (single-stream formats: gzip, bzip2, xz)
      - list of (member_name, member_bytes) (multi-stream: tar, zip, 7z)
      - None for unsupported / raw-pickle formats

    Any member that could not be scanned is appended to `unscanned`, so the
    caller can emit a finding for it. Silently dropping one is what made a
    crafted archive come back clean (defect 10).
    """
    if len(data) > _MAX_EXTRACTED_BYTES:
        return None  # refuse pathological inputs up front

    if fmt == "gzip":
        try:
            return gzip.decompress(data)
        except (OSError, EOFError):
            return None
    if fmt == "bzip2":
        try:
            return bz2.decompress(data)
        except (OSError, ValueError):
            return None
    if fmt == "xz":
        try:
            return lzma.decompress(data)
        except lzma.LZMAError:
            return None
    if fmt == "7z":
        if not _HAS_7Z:
            return None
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
        except Exception:
            return None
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
        except (zipfile.BadZipFile, RuntimeError):
            return None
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
        except tarfile.TarError:
            return None
    return None


# ─── Pickle opcode scanning ────────────────────────────────────────────────

# Inside a pickle stream, opcodes appear sequentially. GLOBAL / STACK_GLOBAL
# push (module, name); REDUCE pops a callable and its args; etc.
#
# For STACK_GLOBAL we have to track the two preceding SHORT_BINUNICODE /
# MEMOIZE strings; for GLOBAL the arg is bytes "module\nname\n". We use
# pickletools.genops() which returns (op, arg, pos) tuples and normalises
# both forms.

# A sentinel pushed on the simulated stack for non-string values. The
# only thing the STACK_GLOBAL resolver cares about is the top-two values
# being strings; non-strings flow through as opaque markers.
class _NonStringItem:
    __slots__ = ()
    def __repr__(self):
        return "<non-string>"
_NON_STRING = _NonStringItem()


# Opcodes that push exactly one string onto the pickle stack.
_PUSH_STRING_OPS = {
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
    "SHORT_BINSTRING", "BINSTRING", "STRING",
}
# Opcodes that push exactly one non-string (or container) onto the stack.
_PUSH_NON_STRING_OPS = {
    "BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4",
    "BINFLOAT", "FLOAT",
    "NONE", "NEWTRUE", "NEWFALSE",
    "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "EMPTY_SET",
    "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8",
    "FROZENSET",  # produces from mark — but we still push 1 net result
}
# Memoize-store opcodes (don't change stack, just record top in memo).
_MEMO_STORE_OPS = {"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"}
# Memo-fetch opcodes (push memo'd value onto stack).
_MEMO_FETCH_OPS = {"GET", "BINGET", "LONG_BINGET"}
# Opcodes that pop one item and replace it (no net stack change but the
# top item changes type — we conservatively mark new top as non-string).
_TRANSFORM_TOP_OPS = {"TUPLE1"}
# Opcodes that pop varying numbers down to mark, then push one container.
_MARK_REDUCE_OPS = {"TUPLE", "DICT", "LIST", "FROZENSET"}
# Opcodes that pop n items and push one (we ignore exact n for the
# string-pop-detection purpose — TUPLE2/3 are simple).
_FIXED_POP_OPS = {
    "TUPLE2": 2, "TUPLE3": 3,
    "REDUCE": 2,  # callable + arg_tuple → result
    "BUILD": 1,  # state → consumed
    "POP": 1,
}


def _scan_pickle_stream(data: bytes, location_prefix: str) -> list[PickleFinding]:
    """Scan one pickle stream for dangerous GLOBAL/STACK_GLOBAL/INST/OBJ
    opcodes. Uses a minimal stack simulator so STACK_GLOBAL resolution
    correctly accounts for BINGET (memo-fetch) interleaved between
    string pushes — the naive last-two-pushes approach mis-resolves
    almost every legitimate numpy pickle.
    """
    findings: list[PickleFinding] = []
    try:
        ops_iter = pickletools.genops(io.BytesIO(data))
        stack: list = []  # simulated pickle stack — strings or _NON_STRING
        memo: dict[int, object] = {}  # memo index → value
        memoize_counter = 0  # MEMOIZE auto-assigns indices

        for op_info, arg, pos in ops_iter:
            op_name = op_info.name

            # ── push opcodes ─────────────────────────────────────────────
            if op_name in _PUSH_STRING_OPS:
                stack.append(arg if isinstance(arg, str) else _NON_STRING)
                continue
            if op_name in _PUSH_NON_STRING_OPS:
                stack.append(_NON_STRING)
                continue
            if op_name == "MARK":
                stack.append(_NON_STRING)  # mark acts as a placeholder
                continue
            if op_name == "DUP":
                if stack:
                    stack.append(stack[-1])
                continue

            # ── memo store/fetch ─────────────────────────────────────────
            if op_name == "MEMOIZE":
                if stack:
                    memo[memoize_counter] = stack[-1]
                    memoize_counter += 1
                continue
            if op_name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                if stack and isinstance(arg, int):
                    memo[arg] = stack[-1]
                continue
            if op_name in _MEMO_FETCH_OPS:
                if isinstance(arg, int) and arg in memo:
                    stack.append(memo[arg])
                else:
                    stack.append(_NON_STRING)
                continue

            # ── pop-and-replace ──────────────────────────────────────────
            if op_name in _TRANSFORM_TOP_OPS:
                if stack:
                    stack.pop()
                stack.append(_NON_STRING)
                continue
            if op_name in _FIXED_POP_OPS:
                n = _FIXED_POP_OPS[op_name]
                for _ in range(min(n, len(stack))):
                    stack.pop()
                if op_name in {"TUPLE2", "TUPLE3", "REDUCE"}:
                    stack.append(_NON_STRING)
                # BUILD/POP don't push back.
                continue
            if op_name in _MARK_REDUCE_OPS:
                # Pop down to and including the most-recent MARK.
                while stack and stack[-1] is not _NON_STRING:
                    stack.pop()
                # Pop the MARK itself if it's still there. Our MARK uses
                # the same sentinel as non-strings; we just pop one more.
                if stack:
                    stack.pop()
                stack.append(_NON_STRING)
                continue
            if op_name == "SETITEM":
                # Pop 2 (key, value); container is mutated, not popped.
                for _ in range(min(2, len(stack))):
                    stack.pop()
                continue
            if op_name == "SETITEMS" or op_name == "APPENDS":
                # Pop down to mark.
                while stack and stack[-1] is not _NON_STRING:
                    stack.pop()
                if stack:
                    stack.pop()  # pop the MARK
                continue
            if op_name == "APPEND":
                if stack:
                    stack.pop()
                continue

            # ── GLOBAL / STACK_GLOBAL / INST / OBJ — the analysis points ─
            if op_name == "GLOBAL":
                if isinstance(arg, str):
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
                attr_name = stack.pop() if stack else _NON_STRING
                module_name = stack.pop() if stack else _NON_STRING
                if isinstance(module_name, str) and isinstance(attr_name, str):
                    target = f"{module_name}.{attr_name}"
                else:
                    target = "<unresolvable>"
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
                stack.append(_NON_STRING)
                continue

            # ── STOP / PROTO / FRAME — no stack effect for our purposes ─
            if op_name in {"STOP", "PROTO", "FRAME"}:
                continue

            # ── default: unknown opcode — be conservative, don't change stack
    except (pickletools.UnpicklingError, Exception) as e:
        findings.append(PickleFinding(
            severity="MEDIUM",
            rule_id="pickle.opcode.parse_error",
            reason=(
                f"Pickle stream could not be parsed by pickletools "
                f"({type(e).__name__}: {str(e)[:120]}). nullifAI-class "
                f"attacks include broken-pickle bypasses; treat with caution."
            ),
            location=location_prefix,
        ))
    return findings


# ─── Recursive walker ──────────────────────────────────────────────────────

_PICKLE_MAGIC_PREFIXES = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")


def _looks_like_pickle(data: bytes) -> bool:
    if not data:
        return False
    if data[:2] in (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05"):
        return True
    # Protocols 0/1: harder to recognise; check for the PROTO 0 typical opening
    # `(` (MARK) followed by reasonable opcode. Be conservative.
    return False


def _walk(
    data: bytes,
    location: str,
    depth: int,
    layers_log: list[str],
    findings_log: list[PickleFinding],
    pickle_streams_count_log: list[int],
) -> None:
    if depth > _MAX_DEPTH:
        findings_log.append(PickleFinding(
            severity="MEDIUM",
            rule_id="pickle.recursion_cap",
            reason=(
                f"Decompression recursion exceeded depth cap of {_MAX_DEPTH}. "
                f"Possible zip-bomb / pathological nesting. Manual review."
            ),
            location=location,
        ))
        return

    fmt = detect_format(data)
    layers_log.append(f"{location}={fmt}")

    if fmt.startswith("pickle_") or _looks_like_pickle(data):
        pickle_streams_count_log[0] += 1
        findings_log.extend(_scan_pickle_stream(data, location))
        return

    if fmt == "unknown":
        # Try the contents as a pickle stream anyway — older pickles or
        # truncated headers can still parse.
        if data[:1] in (b"(", b"]", b"}", b"l", b"d"):
            pickle_streams_count_log[0] += 1
            findings_log.extend(_scan_pickle_stream(data, location))
        return

    unscanned: list[str] = []
    decompressed = _decompress_layer(data, fmt, unscanned)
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
                f"Detected a {fmt} layer but decompression failed, so NOTHING "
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

    if isinstance(decompressed, bytes):
        _walk(decompressed, f"{location}/<{fmt}>", depth + 1, layers_log, findings_log, pickle_streams_count_log)
    else:
        # List of (name, bytes) members.
        for member_name, member_data in decompressed:
            # In ZIP archives produced by modern torch.save, the actual
            # pickle is in `data.pkl` or similar. Walk every member;
            # the pickle scanner handles non-pickle members gracefully
            # (they'll be classified as 'unknown' and skipped).
            sub_location = f"{location}/<{fmt}>/{member_name}"
            _walk(member_data, sub_location, depth + 1, layers_log, findings_log, pickle_streams_count_log)


# ─── Top-level entry point ─────────────────────────────────────────────────

def scan_pickle_deep(path: Path | str) -> PickleDeepReport:
    """Scan a (possibly compressed) pickle file. Returns PickleDeepReport.
    Does not raise on findings; raises on read errors.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    data = p.read_bytes()

    layers_log: list[str] = []
    findings_log: list[PickleFinding] = []
    pickle_streams_count_log: list[int] = [0]

    initial_fmt = detect_format(data)
    _walk(data, "", 0, layers_log, findings_log, pickle_streams_count_log)

    return PickleDeepReport(
        file_path=str(p),
        detected_format=initial_fmt,
        layers_walked=layers_log,
        pickle_streams_scanned=pickle_streams_count_log[0],
        findings=findings_log,
        n_findings=len(findings_log),
    )
