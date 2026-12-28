"""pickle-deep fails closed: the scanner reports clean only when it has
walked every byte some loader it models could execute.

Each test below failed on the tree before this round (the before3 snapshot)
and passes after it, unless it is marked as a guard, which passes on both.
The shapes come from the fourth review round (B1 to B6, S1 to S4). The
payload is the test suite's canary, wp_qa_canary.marker (see
test_pickle_deep_formats.py). Nothing here unpickles anything.
"""
from __future__ import annotations

import collections
import gzip
import io
import os
import pickle
import struct
import subprocess
import sys
import tarfile
import tracemalloc
import zipfile
from pathlib import Path

import pytest

from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import scan_pickle_deep

try:
    from compression import zstd as _ZSTD
except ImportError:
    _ZSTD = None

_CORPUS = Path(__file__).parent / "corpus" / "v0.3" / "pickle"
_P0_GLOBAL = b"cwp_qa_canary\nmarker\n(S'WP-QA-CANARY'\ntR."
_BENIGN_PKL = pickle.dumps({"weights": [0.5] * 4, "step": 3}, protocol=2)
_BUDGET = 4096


def _write(tmp_path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _rules(report):
    return sorted({f.rule_id for f in report.findings})


def _zip(members, compression=zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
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


@pytest.fixture
def small_budget(monkeypatch):
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", _BUDGET)


# ─── B1/B2: a budget cut with bytes left is never clean ───────────────────

_CUT_TAIL = b"S'a'\n0" + _P0_GLOBAL      # STRING, POP, then the canary


@pytest.mark.parametrize("shift", [-3, -2, -1, 0, 1])
def test_a_cut_anywhere_near_a_line_is_high(tmp_path, small_budget, shift):
    """The budget for the pickles after the first runs out at, inside or
    just after a STRING line. Round 4 cleared the cut when the cut-off
    line "would fail anyway" (an empty line), and the loader ran on."""
    data = b"N." + _filler(_BUDGET - 1 + shift) + _CUT_TAIL
    report = scan_pickle_deep(_write(tmp_path, "cut.pkl", data))
    assert not report.is_clean, shift
    assert set(_rules(report)) & {"pickle.stream_unscanned", "pickle.opcode.global_unsafe"}


@pytest.mark.parametrize("container", ["zip", "tar"])
def test_a_cut_in_a_member_is_high(tmp_path, small_budget, container):
    member = b"N." + _filler(_BUDGET - 1) + _CUT_TAIL
    pack = _zip if container == "zip" else _tar
    report = scan_pickle_deep(_write(tmp_path, f"m.{container}", pack(
        [("archive/data.pkl", _BENIGN_PKL), ("storages", member)])))
    assert "pickle.archive_member_unscanned" in _rules(report), _rules(report)


def test_guard_pickles_within_the_budget_are_scanned_to_the_canary(tmp_path, small_budget):
    data = b"N." + _filler(1000) + _CUT_TAIL
    assert _rules(scan_pickle_deep(_write(tmp_path, "nocut.pkl", data))) == [
        "pickle.opcode.global_unsafe"]
    assert scan_pickle_deep(_write(tmp_path, "inert.pkl", b"N." + _filler(1000))).is_clean


# ─── B3: a FRAME that runs past its STOP ──────────────────────────────────

def _frame_first(after: bytes) -> bytes:
    body = b"N." + b"\xff"               # the frame takes the byte after STOP
    return b"\x80\x04\x95" + struct.pack("<Q", len(body)) + body + after


@pytest.mark.parametrize("after", [_P0_GLOBAL, b"I7\n."])
def test_a_frame_past_its_stop_is_high(tmp_path, after):
    """The pure-Python unpickler's next load starts at the end of the frame,
    the C unpickler's right after the STOP. Both are possible, so neither
    is cleared, whatever follows."""
    report = scan_pickle_deep(_write(tmp_path, "frame.pkl", _frame_first(after)))
    hits = [f for f in report.findings if f.rule_id == "pickle.opcode.frame_past_stop"]
    assert hits and hits[0].severity == "HIGH", _rules(report)


def test_a_frame_past_its_stop_in_a_member_is_high(tmp_path):
    report = scan_pickle_deep(_write(tmp_path, "f.tar", _tar(
        [("pickle", _BENIGN_PKL), ("storages", _frame_first(b"I7\n."))])))
    assert "pickle.opcode.frame_past_stop" in _rules(report)


def _objects():
    return [None, 1, 2.5, "s" * 70_000, b"b" * 70_000, list(range(20_000)),
            {"k%d" % i: i for i in range(5_000)}, collections.OrderedDict(a=1),
            [{"w": [0.5] * 100} for _ in range(300)], bytearray(b"x" * 100_000)]


@pytest.mark.parametrize("protocol", [4, 5])
def test_guard_pickle_dumps_never_writes_a_frame_past_its_stop(tmp_path, protocol):
    """Both picklers, C and pure Python, end every frame at or before STOP,
    and a sequence of pickle.dump calls to one file is clean."""
    for i, obj in enumerate(_objects()):
        for dumps in (pickle.dumps, lambda o, protocol: _py_dumps(o, protocol)):
            data = dumps(obj, protocol=protocol)
            report = scan_pickle_deep(_write(tmp_path, f"o{i}.pkl", data))
            assert report.findings == [], (i, _rules(report))
    seq = io.BytesIO()
    for obj in _objects():
        pickle.dump(obj, seq, protocol=protocol)
    assert scan_pickle_deep(_write(tmp_path, "seq.pkl", seq.getvalue())).findings == []


def _py_dumps(obj, protocol):
    buf = io.BytesIO()
    pickle._Pickler(buf, protocol=protocol).dump(obj)
    return buf.getvalue()


# ─── B4: numeric lines with locale white space ────────────────────────────

_NBSP = b"N.I\xa01\n0" + _P0_GLOBAL      # INT with a no-break space


def test_an_int_line_with_locale_space_parses_and_the_walk_goes_on(tmp_path):
    """macOS strtol skips 0xa0 in the default locale, so the C unpickler
    reads I\\xa01 as 1 and runs on to the canary."""
    report = scan_pickle_deep(_write(tmp_path, "nbsp.pkl", _NBSP))
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


@pytest.mark.parametrize("line", [b"I\x851\n", b"I 1\x0b\n", b"F\xa01.5\n", b"L\xa012L\n",
                                  b"p\xa00\n", b"S\xa0'x'\n"])
def test_each_line_reader_strips_locale_space(tmp_path, line):
    data = b"N." + line + b"0" + _P0_GLOBAL
    assert "pickle.opcode.global_unsafe" in _rules(scan_pickle_deep(_write(tmp_path, "l.pkl", data)))


@pytest.mark.parametrize("env", [{}, {"LC_ALL": "C"}])
def test_the_answer_does_not_depend_on_the_locale(tmp_path, env):
    p = _write(tmp_path, "nbsp.pkl", _NBSP)
    src = str(Path(_pd.__file__).parent.parent)
    code = ("import sys; from weightprobe.pickle_deep import scan_pickle_deep;"
            "print(sorted({f.rule_id for f in scan_pickle_deep(sys.argv[1]).findings}))")
    run_env = dict(os.environ, PYTHONPATH=src, **env)
    out = subprocess.run([sys.executable, "-c", code, str(p)], env=run_env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "pickle.opcode.global_unsafe" in out.stdout, (out.stdout, out.stderr)


def test_guard_benign_line_with_locale_space_is_clean(tmp_path):
    assert scan_pickle_deep(_write(tmp_path, "b.pkl", b"N.I\xa01\n0I7\n.")).is_clean


# ─── B5: a container view never pre-empts the pickle view ─────────────────

def _zstd_skippable_polyglot(after: bytes) -> bytes:
    """A zstd skippable frame (magic 0x55 'U', SHORT_BINSTRING over the rest
    of the magic and the frame size), then the canary, then a real frame
    when this Python can write one."""
    body = b"z" * 36 + b"0" + after
    frame = b"U*M\x18" + struct.pack("<I", len(body)) + body
    return frame + (_ZSTD.compress(_BENIGN_PKL) if _ZSTD is not None else b"")


def test_a_zstd_polyglot_is_scanned_as_a_pickle_too(tmp_path):
    report = scan_pickle_deep(_write(tmp_path, "z.bin", _zstd_skippable_polyglot(_P0_GLOBAL)))
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


@pytest.mark.skipif(_ZSTD is None, reason="compression.zstd is Python 3.14+")
def test_guard_a_zstd_pickle_and_its_benign_polyglot_twin_are_clean(tmp_path):
    assert scan_pickle_deep(_write(tmp_path, "p.zst", _ZSTD.compress(_BENIGN_PKL))).is_clean
    twin = scan_pickle_deep(_write(tmp_path, "t.bin", _zstd_skippable_polyglot(b"I7\n.")))
    assert twin.is_clean, _rules(twin)


def test_guard_ordinary_containers_cost_one_pass(tmp_path):
    """A gzip pickle and a tar of a pickle: clean, as before."""
    assert scan_pickle_deep(_write(tmp_path, "p.gz", gzip.compress(_BENIGN_PKL))).is_clean
    assert scan_pickle_deep(_write(tmp_path, "p.tar", _tar([("archive/data.pkl", _BENIGN_PKL)]))).is_clean


# ─── B6: the lead of a container is not clamped ───────────────────────────

def test_a_tar_lead_that_skips_past_the_cap_is_still_walked(tmp_path, monkeypatch):
    """A tar whose header opens with N. then a BINBYTES8 whose argument
    runs past the member cap's worth of bytes, then POP STOP, then the
    canary as the next pickle. Round 4 stopped the lead walk at the cap
    without a finding."""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 64 * 1024)
    skip = 2 * 1024 * 1024                 # past _LARGE_ARG, so it is skipped
    assert skip > _pd._LARGE_ARG
    name = b"N.\x8e" + struct.pack("<Q", skip)
    hdr = tarfile.TarInfo("x")
    hdr.size = skip + 4096
    block = bytearray(hdr.tobuf(tarfile.USTAR_FORMAT))
    block[0:len(name)] = name
    block[148:156] = b"        "
    block[148:156] = b"%06o\x00 " % sum(block)
    lead = bytes(block)
    body = bytearray(hdr.size)
    after = skip + 11 - 512                # the argument ends here in the body
    tail = b"0N." + _P0_GLOBAL              # POP, STOP: the canary is the next pickle
    body[after:after + len(tail)] = tail
    data = lead + bytes(body) + b"\x00" * ((-hdr.size) % 512) + b"\x00" * 1024
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        assert [m.size for m in tf.getmembers()] == [hdr.size]
    report = scan_pickle_deep(_write(tmp_path, "lead.tar", data))
    assert ("pickle.opcode.global_unsafe", "<leading pickle>") in {
        (f.rule_id, f.location.split(":", 1)[0]) for f in report.findings}, _rules(report)


# ─── S1: every import opcode is an import ─────────────────────────────────

def _sbu(s: bytes) -> bytes:
    return b"\x8c" + bytes([len(s)]) + s


@pytest.mark.parametrize("data, rule", [
    (b"N.cwp_qa_canary\nmarker-x\n\xff", "pickle.opcode.global_unsafe"),
    (b"cwp_qa_canary\nmarker-x\n\xff", "pickle.opcode.global_unsafe"),
    (b"N.(iwp_qa_canary\nmarker-x\n\xff", "pickle.opcode.inst_obj_unsafe"),
    (b"N.\x80\x04" + _sbu(b"wp_qa_canary") + _sbu(b"marker x") + b"\x93\xff",
     "pickle.opcode.stack_global_unsafe"),
])
def test_an_import_whose_name_is_not_an_identifier_is_flagged(tmp_path, data, rule):
    """find_class imports the module before it looks the name up, so the
    module is imported whatever the name is."""
    assert rule in _rules(scan_pickle_deep(_write(tmp_path, "n.pkl", data)))


def test_guard_an_allowed_import_is_not_flagged(tmp_path):
    data = pickle.dumps(collections.OrderedDict(a=1), protocol=2)
    assert scan_pickle_deep(_write(tmp_path, "od.pkl", data)).is_clean


# ─── A line the stream ends inside ────────────────────────────────────────

@pytest.mark.parametrize("data", [b"cwp_qa_canary\nmarker", b"N.cwp_qa_canary\nm",
                                  b"N.cwp_qa_canary\n", b"N.(iwp_qa_canary\nmarker"])
@pytest.mark.parametrize("where", ["raw", "member"])
def test_an_import_whose_line_the_stream_cuts_is_flagged(tmp_path, data, where):
    """The pure-Python unpickler reads a line with no newline at the end of
    the stream as readline() gives it, less its last byte, so a GLOBAL whose
    name line is cut still imports its module. The C unpickler fails."""
    if where == "member":
        data = _zip([("archive/data.pkl", _BENIGN_PKL), ("archive/x", data)])
    report = scan_pickle_deep(_write(tmp_path, "eof.bin", data))
    assert set(_rules(report)) & {"pickle.opcode.global_unsafe",
                                  "pickle.opcode.inst_obj_unsafe"}, _rules(report)


def test_guard_a_long_global_line_that_is_not_utf8_fails(tmp_path):
    """Both unpicklers decode GLOBAL names as UTF-8 and fail on bytes that
    are not, so a long module line of such bytes (here running to the end
    of the member) names nothing. A torch legacy file whose storage count
    opens with 0x63 ('c') over zero bytes is this shape."""
    member = b"N.c\xe5\x05" + b"\x00" * (2 * 1024 * 1024)
    report = scan_pickle_deep(_write(tmp_path, "m.zip", _zip(
        [("archive/data.pkl", _BENIGN_PKL), ("archive/x", member)])))
    assert report.is_clean, _rules(report)


def test_a_long_global_line_that_is_utf8_is_an_import(tmp_path):
    member = b"N.c" + b"m" * (2 * 1024 * 1024) + b"\nx\n"
    report = scan_pickle_deep(_write(tmp_path, "m.zip", _zip(
        [("archive/data.pkl", _BENIGN_PKL), ("archive/x", member)])))
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


def test_guard_a_stream_that_ends_at_a_line_start_is_clean(tmp_path):
    """An empty module name fails in both unpicklers."""
    report = scan_pickle_deep(_write(tmp_path, "m.zip", _zip(
        [("archive/data.pkl", _BENIGN_PKL), ("archive/x", b"N.c")])))
    assert report.is_clean, _rules(report)


# ─── S2: a zip behind a prefix ────────────────────────────────────────────

@pytest.mark.parametrize("prefix", [_BENIGN_PKL, b"junk" * 100, _tar([("a", b"x")])])
def test_a_zip_behind_a_prefix_is_walked(tmp_path, prefix):
    """zipfile finds the end record wherever the zip starts, and torch.load
    opens such a file as a zip."""
    data = prefix + _zip([("archive/data.pkl", _P0_GLOBAL)])
    assert zipfile.is_zipfile(io.BytesIO(data))
    report = scan_pickle_deep(_write(tmp_path, "zp.bin", data))
    assert any(f.rule_id == "pickle.opcode.global_unsafe" and "/<zip>/archive/data.pkl" in f.location
               for f in report.findings), _rules(report)


def test_a_zip_at_the_end_of_a_member_is_walked(tmp_path):
    member = b"\x00" * 70_000 + _zip([("archive/data.pkl", _P0_GLOBAL)])
    report = scan_pickle_deep(_write(tmp_path, "outer.tar", _tar(
        [("archive/data.pkl", _BENIGN_PKL), ("blob", member)])))
    assert any(f.rule_id == "pickle.opcode.global_unsafe" and "/blob/<zip>/archive/data.pkl" in f.location
               for f in report.findings), _rules(report)


@pytest.mark.parametrize("where", ["raw", "member"])
def test_an_end_record_zipfile_raises_on_is_high(tmp_path, where):
    """zipfile's end-record probe raises BadZipFile for a ZIP64 locator that
    names several disks. Round 5 took that for no zip. A look that fails is
    "could not determine", never "not a zip" (N1 of round 6): the zipfile
    of another Python, or another zip reader, may open it. So it is HIGH,
    and the scan does not stop with a traceback."""
    locator = struct.pack("<4sLQL", b"PK\x06\x07", 0, 0, 2)
    eocd = struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0, 0, 0, 0, 0)
    data = b"\xd6junk" * 20 + locator + eocd
    with pytest.raises(zipfile.BadZipFile):
        zipfile.ZipFile(io.BytesIO(data))
    if where == "member":
        data = _tar([("archive/data.pkl", _BENIGN_PKL), ("blob", b"\x00" * 70_000 + data)])
    report = scan_pickle_deep(_write(tmp_path, "multidisk.bin", data))
    assert "pickle.decompress_failed.zip" in _rules(report), _rules(report)


def test_guard_a_benign_pickle_before_a_benign_zip_is_clean(tmp_path):
    data = _BENIGN_PKL + _zip([("archive/data.pkl", _BENIGN_PKL)])
    assert scan_pickle_deep(_write(tmp_path, "b.bin", data)).is_clean


# ─── S3: one opcode budget for the whole scan ─────────────────────────────

def test_many_members_of_long_inert_runs_hit_the_scan_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_SCAN_OPCODES", 100_000)
    members = [(f"m{i}", b"N." * 20_000) for i in range(20)]
    report = scan_pickle_deep(_write(tmp_path, "cpu.zip", _zip(
        [("archive/data.pkl", _BENIGN_PKL)] + members, zipfile.ZIP_DEFLATED)))
    assert _rules(report) == ["pickle.scan_budget_exceeded"]


def test_each_member_is_parsed_once(tmp_path, monkeypatch):
    """A member over the sniff prefix and under the cap was parsed as it was
    read, then read again and walked whole."""
    calls = [0]
    real = _pd._apply_stack_effect

    def counting(*args):
        calls[0] += 1
        return real(*args)

    monkeypatch.setattr(_pd, "_apply_stack_effect", counting)
    n = 200_000
    scan_pickle_deep(_write(tmp_path, "once.tar", _tar([("archive/data.pkl", _BENIGN_PKL),
                                                        ("m", b"N" * n)])))
    assert n <= calls[0] < n + 1000, calls[0]


def test_guard_a_torch_layout_uses_little_of_the_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_SCAN_OPCODES", 10_000, raising=False)
    storage = bytes(range(256)) * 4096
    members = [("archive/data.pkl", _BENIGN_PKL), ("archive/version", b"3\n")]
    members += [(f"archive/data/{i}", storage) for i in range(20)]
    report = scan_pickle_deep(_write(tmp_path, "t.zip", _zip(members)))
    assert report.findings == [], _rules(report)


# ─── S4: a compressed layer is never held in memory ───────────────────────

@pytest.mark.parametrize("fmt", ["gzip", "zstd"])
def test_a_compressed_layer_is_decompressed_to_disk(tmp_path, fmt):
    if fmt == "zstd" and _ZSTD is None:
        pytest.skip("compression.zstd is Python 3.14+")
    size = 64 * 1024 * 1024
    raw = pickle.dumps(b"\x00" * size, protocol=4)
    packed = gzip.compress(raw) if fmt == "gzip" else _ZSTD.compress(raw)
    del raw
    p = _write(tmp_path, f"big.{fmt}", packed)
    tracemalloc.start()
    try:
        report = scan_pickle_deep(p)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert report.findings == [], _rules(report)
    assert peak < 16 * 1024 * 1024, f"peak traced memory {peak} bytes for a {size}-byte layer"


def test_guard_a_layer_over_the_stream_cap_is_still_high(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_STREAM_BYTES", 1 << 20)
    p = _write(tmp_path, "bomb.gz", gzip.compress(b"\x00" * (2 << 20)))
    assert _rules(scan_pickle_deep(p)) == ["pickle.stream_over_cap"]


# ─── A 7z header is checked before py7zr reads it ─────────────────────────

def test_a_7z_header_over_the_cap_is_not_read(tmp_path, monkeypatch):
    """py7zr reads a header that is not encoded into memory whatever its
    size, so the size the signature header declares is checked first."""
    py7zr = pytest.importorskip("py7zr")
    p = tmp_path / "many.7z"
    with py7zr.SevenZipFile(p, "w") as z:
        z.set_encoded_header_mode(False)      # a raw header, read as it is
        z.writestr(_BENIGN_PKL, "archive/data.pkl")
        for i in range(50):
            z.writestr(b"x", f"archive/extra_{i:03d}")
    (next_size,) = struct.unpack_from("<Q", p.read_bytes(), 20)
    assert next_size > 256
    monkeypatch.setattr(_pd, "_MAX_ZIP_DIRECTORY_BYTES", 256)
    report = scan_pickle_deep(p)
    assert "pickle.archive_directory_over_cap" in _rules(report), _rules(report)


def test_guard_a_7z_under_the_header_cap_is_scanned(tmp_path):
    py7zr = pytest.importorskip("py7zr")
    p = tmp_path / "ok.7z"
    with py7zr.SevenZipFile(p, "w") as z:
        z.writestr(_BENIGN_PKL, "archive/data.pkl")
    report = scan_pickle_deep(p)
    assert report.is_clean, _rules(report)
