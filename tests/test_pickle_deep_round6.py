"""pickle-deep, the sixth review round (F1 to F9, S1, N1).

Each test below failed on the tree before this round (the before4
snapshot) and passes after it, unless it is marked as a guard, which
passes on both. The payload is the test suite's canary,
wp_qa_canary.marker (see test_pickle_deep_formats.py). Nothing here
unpickles anything: the bytes are written by hand, or by pickle.dumps of
plain values, and only scanned.
"""
from __future__ import annotations

import collections
import io
import os
import pickle
import random
import struct
import subprocess
import sys
import tarfile
import warnings
import zipfile
from pathlib import Path

import pytest

from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import scan_pickle_deep

_P0_GLOBAL = b"cwp_qa_canary\nmarker\n(S'WP-QA-CANARY'\ntR."
_BENIGN_PKL = pickle.dumps({"weights": [0.5] * 4, "step": 3}, protocol=2)
_BUDGET = 4096
_SRC = str(Path(_pd.__file__).resolve().parents[1])


def _write(tmp_path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _rules(report):
    return sorted({f.rule_id for f in report.findings})


def _zip(members, compression=zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")     # a duplicate name warns
        with zipfile.ZipFile(buf, "w", compression) as zf:
            for name, data in members:
                zf.writestr(name, data)
    return buf.getvalue()


def _tar(members) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _filler(n: int) -> bytes:
    """n opcode bytes of pickles that import nothing, ending on a STOP."""
    return (b"N" if n % 2 else b"") + b"N." * (n // 2)


def _scan(tmp_path, name: str, data: bytes):
    return scan_pickle_deep(_write(tmp_path, name, data))


def _canary_at(report, where: str) -> bool:
    return any(f.rule_id in ("pickle.opcode.global_unsafe", "pickle.opcode.stack_global_unsafe")
               and where in f.location for f in report.findings)


@pytest.fixture
def small_budget(monkeypatch):
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", _BUDGET)


# ─── F1: a budget cut in the last line of the stream ──────────────────────

_CUT_TAIL = b"cwp_qa_canary\nmarker"       # GLOBAL, its name line ends at EOF


@pytest.mark.parametrize("left", range(1, 24))
@pytest.mark.parametrize("container", ["raw", "zip", "tar"])
def test_a_budget_cut_in_the_last_line_is_high(tmp_path, small_budget, left, container):
    """The budget for the pickles after the first has `left` bytes when the
    GLOBAL starts. Round 5 read the cut line to the end of the stream, saw no
    bytes left and cleared it, though the GLOBAL was never recorded and a
    loader imports its module (the pure-Python one reads a name line the
    stream ends inside)."""
    data = b"N." + _filler(_BUDGET - left) + _CUT_TAIL
    if container == "zip":
        data = _zip([("archive/data.pkl", data)])
    elif container == "tar":
        data = _tar([("storages", _BENIGN_PKL), ("pickle", data)])
    report = _scan(tmp_path, f"cut.{container}", data)
    assert not report.is_clean, (left, _rules(report))


def test_guard_pickles_that_end_on_the_budget_are_clean(tmp_path, small_budget):
    """Pickles that use the budget to its last byte and end on a STOP leave
    nothing unread, and nothing was refused."""
    assert _scan(tmp_path, "exact.pkl", b"N." + _filler(_BUDGET)).is_clean


# ─── F2: an opcode that runs past the end of its FRAME ────────────────────

def _frame_cut(payload: bytes) -> bytes:
    """PROTO 4, then a FRAME that ends inside the 4-byte length of a
    BINUNICODE (after 2 of its bytes). A parse in order reads a 64-byte
    string. The C unpickler over a BytesIO drops the frame's last 2 bytes and
    reads the length from the bytes after the frame, so it reads an empty
    string and runs `payload` (the reviewer's b8 shape)."""
    frame = b"X" + b"\x40\x00"
    after = b"\x00\x00" + b"\x00\x00" + payload
    after = after + b"z" * (2 + 64 - len(after)) + b"."
    return b"\x80\x04\x95" + struct.pack("<Q", len(frame)) + frame + after


@pytest.mark.parametrize("container", ["raw", "zip"])
def test_an_opcode_that_runs_past_its_frame_is_high(tmp_path, container):
    data = _frame_cut(b"0cwp_qa_canary\nmarker\n)R.")
    if container == "zip":
        data = _zip([("archive/data.pkl", data), ("archive/version", b"3\n")],
                    zipfile.ZIP_DEFLATED)
    report = _scan(tmp_path, f"frame.{container}", data)
    assert "pickle.opcode.frame_cut" in _rules(report), _rules(report)


def test_a_frame_inside_a_frame_that_ends_past_it_is_high(tmp_path):
    """A FRAME that starts before the current frame is read to its end, and
    ends past it. The pure-Python unpickler fails there, and the C one
    over a BytesIO drops what is left of the outer frame and reads the new
    one from the bytes after it."""
    outer_body = b"\x95" + struct.pack("<Q", 3) + b"N"     # 1 byte of it left
    data = b"\x80\x04\x95" + struct.pack("<Q", len(outer_body)) + outer_body + b"N.."
    report = _scan(tmp_path, "nested.pkl", data)
    assert "pickle.opcode.frame_cut" in _rules(report), _rules(report)


@pytest.mark.parametrize("inner_len", [1, 10 ** 15])
def test_guard_a_frame_the_c_unpickler_reads_in_order_is_no_frame_cut(tmp_path, inner_len):
    """A new frame inside the outer one is read in order by the C unpickler,
    as the scan reads it, and one longer than the stream fails both
    unpicklers (random bytes give that), so neither is a frame_cut."""
    outer_body = b"\x95" + struct.pack("<Q", inner_len) + b"N" + b"N"
    data = b"\x80\x04\x95" + struct.pack("<Q", len(outer_body)) + outer_body + b"."
    report = _scan(tmp_path, "inner.pkl", data)
    assert "pickle.opcode.frame_cut" not in _rules(report), _rules(report)


def _large_objects():
    return [b"b" * 300_000, "s" * 300_000, bytearray(b"y" * 200_000),
            [b"x" * 70_000, "t" * 70_000, b"z" * 10],
            {"k%d" % i: ("v" * 50, b"w" * 50, i) for i in range(20_000)},
            [list(range(100)) for _ in range(2_000)], collections.OrderedDict(a=b"q" * 100_000)]


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("pickler", ["c", "py"])
def test_guard_pickle_dumps_with_large_arguments_has_no_frame_cut(tmp_path, protocol, pickler):
    """pickle.dumps ends a frame before an opcode that would not fit, and
    writes a large argument outside any frame, with the C pickler and the
    pure-Python one."""
    for i, obj in enumerate(_large_objects()):
        if pickler == "c":
            data = pickle.dumps(obj, protocol=protocol)
        else:
            buf = io.BytesIO()
            pickle._Pickler(buf, protocol=protocol).dump(obj)
            data = buf.getvalue()
        report = _scan(tmp_path, f"large{i}.pkl", data + data)
        assert report.is_clean, (i, _rules(report))


# ─── F3 and N1: a zip in a member, found by its end record ───────────────

def _zip64_ended(members) -> bytes:
    """A zip whose end is a ZIP64 record, its locator and a classic record
    that points to them (the reviewer's b5z64 shape)."""
    b = _zip(members)
    sig, _, _, _, n, cd_size, cd_off, clen = struct.unpack("<4s4H2LH", b[-22:])
    assert sig == b"PK\x05\x06" and clen == 0
    rec = struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, n, n, cd_size, cd_off)
    loc = struct.pack("<4sLQL", b"PK\x06\x07", 0, cd_off + cd_size, 1)
    end = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF,
                      0xFFFFFFFF, 0xFFFFFFFF, 0)
    return b[:-22] + rec + loc + end


@pytest.mark.parametrize("outer", ["zip", "tar"])
def test_a_zip64_zip_at_the_end_of_a_long_member_is_walked(tmp_path, outer):
    """The ZIP64 locator names the record by its offset in the inner zip.
    Python 3.10 and 3.14 seek to it, and over the last 64 KiB of the member
    alone that offset is out of place, so round 5 took the member for no
    zip. zipfile opens the member as a file."""
    inner = _zip64_ended([("data.pkl", _P0_GLOBAL),
                          ("pad.bin", random.Random(1).randbytes(70_000))])
    member = b"\x00" * 1000 + inner
    assert zipfile.ZipFile(io.BytesIO(member)).read("data.pkl") == _P0_GLOBAL
    pack = _zip if outer == "zip" else _tar
    report = _scan(tmp_path, f"z64.{outer}", pack(
        [("archive/data.pkl", _BENIGN_PKL), ("archive/extra/blob", member)]))
    assert _canary_at(report, "blob/<zip>/data.pkl"), _rules(report)


def test_guard_a_long_member_with_no_end_record_is_storage(tmp_path):
    report = _scan(tmp_path, "plain.zip", _zip(
        [("archive/data.pkl", _BENIGN_PKL),
         ("archive/data/0", random.Random(2).randbytes(200_000).replace(b"PK", b"pk"))]))
    assert report.is_clean, _rules(report)


def test_a_tail_read_before_the_tail_is_not_taken_for_no_zip():
    """A ZIP64 locator whose record offset lies before the bytes kept: what
    zipfile would read there is not known, so the member may be a zip (it
    is then read again in full)."""
    rec = struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, 1, 1, 10, 0)
    loc = struct.pack("<4sLQL", b"PK\x06\x07", 0, 5, 1)
    end = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF,
                      0xFFFFFFFF, 0xFFFFFFFF, 0)
    tail = b"\x00" * 100 + rec + loc + end
    assert _pd._zip_end_in_tail(tail, 10_000_000)


# ─── F4: entries whose names collide ──────────────────────────────────────

def _7z(tmp_path, name, members) -> Path:
    py7zr = pytest.importorskip("py7zr")
    p = tmp_path / name
    with py7zr.SevenZipFile(p, "w") as archive:
        for arcname, data in members:
            archive.writestr(data, arcname)
    return p


@pytest.mark.parametrize("names", [("archive/data.pkl", "archive/data.pkl"),
                                   ("archive/Data.pkl", "archive/data.pkl"),
                                   ("archive/data.pkl", "./archive/data.pkl")])
@pytest.mark.parametrize("canary_first", [True, False])
def test_7z_entries_that_extract_to_one_file_are_each_scanned(tmp_path, names, canary_first):
    """Two entries with one name (or names one file system takes for the
    same) leave one file when extracted to a directory, and bsdtar's
    extraction can keep the canary. Since round 7 every entry is read into
    its own writer (B4), so the canary is scanned whichever entry it is."""
    data = [_P0_GLOBAL, _BENIGN_PKL] if canary_first else [_BENIGN_PKL, _P0_GLOBAL]
    p = _7z(tmp_path, "dup.7z", list(zip(names, data)))
    report = scan_pickle_deep(p)
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


def test_guard_7z_entries_with_distinct_names_are_clean(tmp_path):
    p = _7z(tmp_path, "ok.7z", [("archive/data.pkl", _BENIGN_PKL),
                                ("archive/data/0", b"\x00" * 64)])
    assert scan_pickle_deep(p).is_clean


@pytest.mark.parametrize("container", ["zip", "tar"])
@pytest.mark.parametrize("canary_first", [True, False])
def test_guard_zip_and_tar_scan_every_entry_of_a_name(tmp_path, container, canary_first):
    """zip and tar entries are each read from the archive in order, never by
    name, so every entry of a repeated name is scanned."""
    data = [_P0_GLOBAL, _BENIGN_PKL] if canary_first else [_BENIGN_PKL, _P0_GLOBAL]
    members = [("archive/data.pkl", d) for d in data]
    pack = _zip if container == "zip" else _tar
    report = _scan(tmp_path, f"dup.{container}", pack(members))
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


# ─── F5: an object .npy, in an .npz or alone ──────────────────────────────

def _npy_header(descr="|O", shape=(1,), version=1) -> bytes:
    text = "{'descr': %r, 'fortran_order': False, 'shape': %r, }" % (descr, shape)
    text = text.ljust(118) + "\n"
    if version == 1:
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode("latin1")
    return b"\x93NUMPY" + bytes([version, 0]) + struct.pack("<I", len(text)) + text.encode(
        "latin1" if version == 2 else "utf8")


@pytest.mark.parametrize("pad", [0, 70_000])
def test_an_object_npy_in_an_npz_is_scanned_as_a_pickle(tmp_path, pad):
    """np.load(allow_pickle=True) unpickles the data of an object .npy. The
    member's first byte is the magic's 0x93, on which both unpicklers fail,
    so round 5 took it for storage."""
    member = _npy_header() + _P0_GLOBAL + b"\x00" * pad
    report = _scan(tmp_path, "x.npz", _zip(
        [("x.npy", member), ("meta.pkl", pickle.dumps({"a": 1}, protocol=2))],
        zipfile.ZIP_DEFLATED))
    assert _canary_at(report, "x.npy<npy data>"), _rules(report)


@pytest.mark.parametrize("descr", ["|O", "<O8", [("a", "<f4"), ("b", "|O")],
                                   (("|O"), (2,)), "object", "|T16"])
def test_a_raw_npy_whose_dtype_may_hold_objects_is_scanned(tmp_path, descr):
    report = _scan(tmp_path, "x.npy", _npy_header(descr) + _P0_GLOBAL)
    assert _canary_at(report, "<npy data>"), (descr, _rules(report))


@pytest.mark.parametrize("version", [2, 3])
def test_an_object_npy_of_a_later_format_is_scanned(tmp_path, version):
    report = _scan(tmp_path, "x.npz", _zip(
        [("x.npy", _npy_header(version=version) + _P0_GLOBAL), ("meta.pkl", _BENIGN_PKL)]))
    assert _canary_at(report, "x.npy<npy data>"), _rules(report)


@pytest.mark.parametrize("header", [
    b"\x93NUMPY\x09\x00" + b"\x00" * 120,                         # unknown version
    b"\x93NUMPY\x01\x00" + struct.pack("<H", 20) + b"{'descr': '|O', ''",  # no literal
    # A Python 2 header (1L), which numpy reads only after it filters it.
    b"\x93NUMPY\x01\x00" + struct.pack("<H", 58)
    + b"{'descr': '|O', 'fortran_order': False, 'shape': (1L,), }\n",
])
def test_an_npy_header_that_cannot_be_read_is_high(tmp_path, header):
    report = _scan(tmp_path, "x.npz", _zip(
        [("x.npy", header + _P0_GLOBAL), ("meta.pkl", _BENIGN_PKL)]))
    assert "pickle.npy_header_unparsed" in _rules(report), _rules(report)


def test_an_npy_that_ends_inside_its_header_is_high(tmp_path):
    """np.load fails before it reads any data, but nothing was analysed, so
    since round 7 (S1) it is HIGH, not storage."""
    report = _scan(tmp_path, "x.npz", _zip(
        [("x.npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", 200) + b"{'descr': '|O'"),
         ("meta.pkl", _BENIGN_PKL)]))
    assert "pickle.npy_header_unparsed" in _rules(report), _rules(report)


def test_guard_a_numeric_npz_is_clean(tmp_path):
    np = pytest.importorskip("numpy")
    buf = io.BytesIO()
    np.save(buf, np.arange(50_000, dtype=np.float32))
    small = io.BytesIO()
    np.save(small, np.arange(4, dtype=np.int64))
    report = _scan(tmp_path, "w.npz", _zip(
        [("w.npy", buf.getvalue()), ("b.npy", small.getvalue()), ("meta.pkl", _BENIGN_PKL)]))
    assert report.is_clean, _rules(report)


def test_an_npz_of_a_benign_object_array_is_analysed(tmp_path):
    """np.savez of a benign object array. Round 5 found no pickle in it (HIGH
    pickle.archive_no_pickle). Its data is now parsed as the pickle np.load
    runs, and it holds only numpy's allowed reconstruction calls."""
    np = pytest.importorskip("numpy")
    path = tmp_path / "obj.npz"
    np.savez(path, x=np.array([1, "a"], dtype=object))
    report = scan_pickle_deep(path)
    assert report.is_clean, _rules(report)
    assert report.pickle_streams_scanned >= 1


# ─── F6: the allow-list holds no callable that unpickles its argument ─────

def test_torch_load_from_bytes_is_not_allowed(tmp_path):
    """torch.storage._load_from_bytes(b) runs torch.load on b, which unpickles
    it. It was on the allow-list, so a pickle could hide a second one in its
    argument."""
    data = (b"\x80\x02ctorch.storage\n_load_from_bytes\nq\x00C\x05\x80\x02K\x01.q\x01"
            b"\x85q\x02Rq\x03.")
    report = _scan(tmp_path, "lfb.pkl", data)
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)
    assert "torch.storage._load_from_bytes" not in _pd._SAFE_PICKLE_MODULES


# ─── F7: the memo a reused Unpickler keeps between loads ──────────────────

def test_a_get_of_a_key_an_earlier_load_stored_is_resolved(tmp_path):
    """Both unpicklers keep their memo from one load() to the next. The
    second pickle fetches the canary's names from the first one's memo."""
    first = (b"\x80\x04\x8c\x0cwp_qa_canary\x94\x8c\x06marker\x94\x86.")
    second = b"\x80\x04h\x00h\x01\x93)R."
    report = _scan(tmp_path, "reuse.pkl", first + second)
    assert any(f.rule_id == "pickle.opcode.stack_global_unsafe"
               and "wp_qa_canary.marker" in f.reason for f in report.findings), _rules(report)


def test_a_memoize_of_a_reused_unpickler_writes_after_the_earlier_keys(tmp_path):
    """A MEMOIZE writes at the length of the whole memo, so in a reused
    Unpickler the second pickle's MEMOIZE writes at 2 and 3, and its BINGET 0
    and 1 fetch the first pickle's strings. A fresh Unpickler resolves the
    same bytes to builtins.dict, which is allowed."""
    first = b"\x80\x04\x8c\x0cwp_qa_canary\x94\x8c\x06marker\x94\x86."
    second = (b"\x80\x04\x8c\x08builtins\x94\x8c\x04dict\x94\x86" b"0"
              b"h\x00h\x01\x93)R.")
    report = _scan(tmp_path, "memoize.pkl", first + second)
    assert any("wp_qa_canary.marker" in f.reason for f in report.findings), _rules(report)


def test_guard_dumps_one_after_another_are_clean(tmp_path):
    objs = [collections.OrderedDict(a=[1, 2]), {"o": collections.OrderedDict(b=3),
                                                "p": collections.OrderedDict(c=4)},
            [collections.Counter("ab"), collections.Counter("cd")]]
    for protocol in (2, 4, 5):
        data = b"".join(pickle.dumps(o, protocol=protocol) for o in objs)
        assert _scan(tmp_path, f"seq{protocol}.pkl", data).is_clean, protocol


# ─── F8: a verdict that depends on the scanner's own environment ──────────

_LONG_INT = b"I" + b"1" * 5000 + b"\n0"     # INT of 5000 digits, then POP


def test_an_int_over_the_digit_limit_does_not_stop_the_parse(tmp_path):
    """int() refuses more than 4300 digits by default, a limit a loader can
    turn off (PYTHONINTMAXSTRDIGITS=0) and Python 3.10.0 to 3.10.6 do not
    have, so the parse stopped there and the canary after it was cleared."""
    report = _scan(tmp_path, "longint.pkl", b"N." + _LONG_INT + _P0_GLOBAL)
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


def _scan_in(env_extra: dict, path: Path) -> str:
    env = dict(os.environ, PYTHONPATH=_SRC, **env_extra)
    code = ("import sys; from weightprobe.pickle_deep import scan_pickle_deep as s; "
            "r = s(sys.argv[1]); print(sorted({f.rule_id for f in r.findings}))")
    out = subprocess.run([sys.executable, "-c", code, str(path)], env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


@pytest.mark.parametrize("env", [{"PYTHONINTMAXSTRDIGITS": "640"},
                                 {"PYTHONINTMAXSTRDIGITS": "0"},
                                 {"PYTHONWARNINGS": "error"}])
def test_the_verdict_does_not_depend_on_the_scanner_environment(tmp_path, env):
    if "PYTHONINTMAXSTRDIGITS" in env and not hasattr(sys, "set_int_max_str_digits"):
        pytest.skip("this Python has no int digit limit")
    long_int = _write(tmp_path, "longint.pkl", b"N." + _LONG_INT + _P0_GLOBAL)
    escape = _write(tmp_path, "escape.pkl", b"N." + b"S'\\q'\n0" + _P0_GLOBAL)
    for p in (long_int, escape):
        assert _scan_in(env, p) == _scan_in({}, p) == "['pickle.opcode.global_unsafe']", p


def test_int_syntax_matches_int():
    """_int_key, new in this round, accepts what int(text, 10) or
    int(text, 0) accept, with the same value, for short texts of the bytes
    that matter."""
    rng = random.Random(6)
    alphabet = b"0123456789_+-xXoObB abcdefABCDEF\t"
    for _ in range(20_000):
        text = bytes(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
        want = None
        for base in (10, 0):
            try:
                want = int(text, base)
                break
            except ValueError:
                pass
        assert _pd._int_key(text) == want, text


# ─── F9: each archive entry costs the scan budget ─────────────────────────

def test_an_archive_of_many_small_entries_runs_out_of_budget(tmp_path, monkeypatch):
    """The opcode budget did not count entries, so a small archive of
    millions of one-byte members took minutes (144 s on Python 3.10 for 4
    million in a 65 KB tar.xz) and was clean."""
    monkeypatch.setattr(_pd, "_MAX_SCAN_OPCODES", 2_000)
    members = [("archive/data.pkl", _BENIGN_PKL)] + [(f"m/{i}", b"\x00") for i in range(200)]
    report = _scan(tmp_path, "many.tar", _tar(members))
    assert "pickle.scan_budget_exceeded" in _rules(report), _rules(report)


def test_guard_a_torch_like_zip_is_within_the_budget(tmp_path):
    members = [("archive/data.pkl", _BENIGN_PKL), ("archive/version", b"3\n")] + [
        (f"archive/data/{i}", random.Random(i).randbytes(4096).replace(b"PK", b"pk"))
        for i in range(300)]
    assert _scan(tmp_path, "model.zip", _zip(members)).is_clean


# ─── S1: torch's legacy tar layout ────────────────────────────────────────

_FLOAT_ARGS = b"\x80\x02(X\x01\x00\x00\x000X\x03\x00\x00\x00cpuctorch\nFloatStorage\ntq\x00."
_VIEWS = b"\x80\x02]q\x00."


def _storage(n_elements: int, element: int = 4) -> bytes:
    return struct.pack("<q", n_elements) + b"\x00" * (n_elements * element)


def _legacy_tar(storages: bytes, tensors: bytes = b"\x80\x02K\x00.") -> bytes:
    return _tar([("sys_info", pickle.dumps({"protocol_version": 1001}, protocol=2)),
                 ("pickle", _BENIGN_PKL), ("tensors", tensors), ("storages", storages)])


@pytest.mark.parametrize("where", ["second_args", "views"])
def test_a_pickle_after_raw_storage_bytes_is_scanned(tmp_path, where):
    """torch.load reads 'storages' as pickles and raw bytes by recorded
    sizes. Pickle after pickle stops at the first raw bytes, and torch.load
    runs the pickles after them."""
    second = b"\x80\x02" + _P0_GLOBAL if where == "second_args" else _FLOAT_ARGS
    views = b"\x80\x02" + _P0_GLOBAL if where == "views" else _VIEWS
    storages = b"\x80\x02K\x02." + _FLOAT_ARGS + _storage(3) + second + _storage(2) + views
    report = _scan(tmp_path, "legacy.tar", _legacy_tar(storages))
    assert _canary_at(report, "storages<legacy layout>"), _rules(report)


def test_a_pickle_after_tensor_records_is_scanned(tmp_path):
    record = struct.pack("<i", 1) + b"\x00" * 4 + struct.pack("<q", 3) * 2 + struct.pack("<q", 0)
    args = b"\x80\x02(X\x01\x00\x00\x001X\x01\x00\x00\x000ctorch\nFloatTensor\ntq\x00."
    tensors = b"\x80\x02K\x02." + args + record + b"\x80\x02" + _P0_GLOBAL + record
    storages = b"\x80\x02K\x01." + _FLOAT_ARGS + _storage(3) + _VIEWS
    report = _scan(tmp_path, "legacy.tar", _legacy_tar(storages, tensors))
    assert _canary_at(report, "tensors<legacy layout>"), _rules(report)


def test_bytes_after_the_legacy_layout_are_high(tmp_path):
    storages = b"\x80\x02K\x01." + _FLOAT_ARGS + _storage(3) + _VIEWS + b"\x00" * 16
    report = _scan(tmp_path, "legacy.tar", _legacy_tar(storages))
    assert "pickle.legacy_layout_unscanned" in _rules(report), _rules(report)


def test_guard_a_well_formed_legacy_tar_is_clean(tmp_path):
    storages = (b"\x80\x02K\x02." + _FLOAT_ARGS + _storage(1000) + _FLOAT_ARGS
                + _storage(7) + _VIEWS)
    report = _scan(tmp_path, "legacy.tar", _legacy_tar(storages))
    assert report.is_clean, _rules(report)
