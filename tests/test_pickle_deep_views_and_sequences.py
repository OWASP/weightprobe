"""pickle-deep: pickle after pickle, container views, and the fourth review.

- A file or member that holds several pickles is parsed pickle by pickle,
  as a repeated pickle.load reads it, until one fails. An import after the
  first STOP is reported wherever the member is read, under or over the
  member cap, and a parse that runs out of its work budget with bytes left
  is never clean.
- A tar is recognised by its header checksum, so a v7 tar is not taken for
  a pickle, and a file that is valid as two containers (gzip or zstd and a
  plain tar) is walked as each. Tars are opened as plain tars ("r:").
- A tar entry that tarfile reads as data (an unknown typeflag) is scanned.
  Entries with no data are counted and logged, never dropped silently.
- The cap on archive entries applies to every zip open at once.
- py7zr older than 1.1.4, which has no header limits, is not used.

Payloads are the benign wp_qa_canary.marker canary of
test_pickle_deep_formats.py, a module that does not exist. Nothing is
unpickled.
"""
from __future__ import annotations

import io
import pickle
import pickletools
import struct
import sys
import tarfile
import zipfile
import zlib
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import scan_pickle_deep

_CORPUS = Path(__file__).parent / "corpus" / "v0.3" / "pickle"

try:
    from compression import zstd as _ZSTD     # Python 3.14+
except ImportError:
    _ZSTD = None

_CANARY_ARG = b"WP-QA-CANARY"
_P0_GLOBAL = (b"cwp_qa_canary\nmarker\n"
              b"(S'" + _CANARY_ARG + b"'\n"
              b"tR.")
_BENIGN_PKL = pickle.dumps({"weights": [0.5] * 4, "step": 3}, protocol=2)
_INERT = b"K\x01."                       # BININT1 1, STOP: returns 1
_CAP = 256 * 1024                        # the member cap where it is lowered


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", _CAP)


def _zip(members, compression=zipfile.ZIP_STORED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression) as zf:
        for name, data in members:
            zf.writestr(name, data)
    return buf.getvalue()


def _tar(members) -> bytes:
    """members: (name, data) or (name, data, typeflag, linkname)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for m in members:
            name, data = m[0], m[1]
            info = tarfile.TarInfo(name)
            if len(m) > 2:
                info.type = m[2]
                info.linkname = m[3] if len(m) > 3 else ""
            info.size = len(data) if data is not None else 0
            tf.addfile(info, io.BytesIO(data) if data is not None else None)
    return buf.getvalue()


def _set_checksum(block: bytearray, off: int = 0) -> None:
    block[off + 148:off + 156] = b" " * 8
    block[off + 148:off + 156] = b"%06o\x00 " % sum(block[off:off + 512])


def _write(tmp_path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _rules(report):
    return sorted(f.rule_id for f in report.findings)


def _at(report):
    return {(f.rule_id, f.location.split(":", 1)[0]) for f in report.findings}


# ─── Pickle after pickle ──────────────────────────────────────────────────

def test_under_cap_member_with_an_import_after_an_inert_pickle_is_flagged(tmp_path):
    """An int pickle, then the canary, then padding, as a zip and a tar
    member under the cap. A second pickle.load runs the canary."""
    member = _INERT + _P0_GLOBAL + b"\x00" * 100_000
    for name, packed in (("m.zip", _zip([("archive/data.pkl", _BENIGN_PKL),
                                         ("archive/storages", member)],
                                        zipfile.ZIP_DEFLATED)),
                         ("m.tar", _tar([("archive/data.pkl", _BENIGN_PKL),
                                         ("storages", member)]))):
        report = scan_pickle_deep(_write(tmp_path, name, packed))
        fmt = name[-3:]
        assert ("pickle.opcode.global_unsafe", f"/<{fmt}>/archive/storages"
                if fmt == "zip" else f"/<{fmt}>/storages") in _at(report), name
        hit = next(f for f in report.findings if f.rule_id == "pickle.opcode.global_unsafe")
        assert hit.location.endswith(f":opcode_pos={len(_INERT)}")


def test_small_member_and_raw_file_with_an_import_after_an_inert_pickle_are_flagged(tmp_path):
    small = scan_pickle_deep(_write(tmp_path, "s.zip", _zip(
        [("archive/data.pkl", _BENIGN_PKL), ("archive/storages", _INERT + _P0_GLOBAL)])))
    assert "pickle.opcode.global_unsafe" in _rules(small)
    raw = scan_pickle_deep(_write(tmp_path, "raw.pt", pickle.dumps(10**20, protocol=2) + _P0_GLOBAL))
    assert raw.detected_format == "pickle_p2"
    assert _rules(raw) == ["pickle.opcode.global_unsafe"]


def test_the_same_member_gets_the_same_finding_under_and_over_the_cap(tmp_path, monkeypatch):
    """The same bytes get the same answer under the cap and past it: a
    member that may be a pickle is parsed whole either way."""
    member = _INERT + _P0_GLOBAL + b"\x00" * 300_000
    path = _write(tmp_path, "m.zip", _zip([("archive/data.pkl", _BENIGN_PKL),
                                           ("archive/storages", member)]))
    under = scan_pickle_deep(path)
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", _CAP)
    over = scan_pickle_deep(path)
    assert "pickle.opcode.global_unsafe" in _rules(under)
    assert _rules(over) == _rules(under)


@pytest.mark.parametrize("where", ["member", "raw"])
def test_pickles_past_the_work_budget_are_not_clean(tmp_path, monkeypatch, where):
    """Inert pickle after inert pickle, past the budget, then the canary.
    Not scanned to the end, so not clean."""
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", 4096)
    data = b"N." * 10_000 + _P0_GLOBAL
    if where == "member":
        report = scan_pickle_deep(_write(tmp_path, "m.zip", _zip(
            [("archive/data.pkl", _BENIGN_PKL), ("archive/big.bin", data)])))
        rule, loc = "pickle.archive_member_unscanned", "/<zip>/archive/big.bin"
    else:
        report = scan_pickle_deep(_write(tmp_path, "raw.pkl", data))
        rule, loc = "pickle.stream_unscanned", ""
    assert (rule, loc) in _at(report)
    assert not report.is_clean


def test_pickles_within_the_work_budget_are_all_scanned(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", 4096)
    flagged = scan_pickle_deep(_write(tmp_path, "f.pkl", b"N." * 1000 + _P0_GLOBAL))
    assert _rules(flagged) == ["pickle.opcode.global_unsafe"]


def test_guard_inert_pickles_within_the_work_budget_are_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", 4096)
    assert scan_pickle_deep(_write(tmp_path, "c.pkl", b"N." * 1000)).is_clean
    assert _rules(scan_pickle_deep(_write(tmp_path, "f.pkl", _P0_GLOBAL))) == [
        "pickle.opcode.global_unsafe"]


def test_over_cap_member_with_a_proto_header_names_the_import(tmp_path, small_cap):
    """pickle.dumps(1, protocol=2), the canary, then zeros past the cap: the
    member is parsed whole and the import in it is named. Without the
    canary it is clean."""
    head = pickle.dumps(1, protocol=2)
    for canary, expect in ((True, ["pickle.opcode.global_unsafe"]),
                           (False, [])):
        member = head + (_P0_GLOBAL if canary else b"") + b"\x00" * (_CAP + 4096)
        # Not named 'storages': round 6 also reads a tar member of that name
        # in torch's legacy layout, which this test is not about.
        report = scan_pickle_deep(_write(tmp_path, f"p{canary}.tar", _tar([("blob", member)])))
        assert _rules(report) == expect, canary
        if canary:
            hit = next(f for f in report.findings if f.rule_id == "pickle.opcode.global_unsafe")
            assert hit.location == f"/<tar>/blob:opcode_pos={len(head)}"


def test_a_line_cut_by_the_budget_is_never_clean(tmp_path, monkeypatch):
    """B1 of the fail-closed round: a line argument the budget cuts, with
    bytes left, is HIGH, whatever the cut-off bytes are. Round 4 decided a
    PUT cut in zero bytes "would fail anyway" and cleared it, and reviewers
    found lines that rule cleared and a loader ran past."""
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", 4096)
    put = scan_pickle_deep(_write(tmp_path, "put.pkl", _BENIGN_PKL + b"p" + b"\x00" * 20_000))
    assert "pickle.stream_unscanned" in _rules(put)
    put_digits = scan_pickle_deep(_write(tmp_path, "pd.pkl", _BENIGN_PKL + b"p" + b"7" * 20_000))
    assert "pickle.stream_unscanned" in _rules(put_digits)
    uni = scan_pickle_deep(_write(tmp_path, "u.pkl", _BENIGN_PKL + b"V" + b"a" * 20_000))
    assert "pickle.stream_unscanned" in _rules(uni)


def _legacy_main_pickle() -> bytes:
    """A protocol 2 state dict like torch's legacy format writes: one tensor
    rebuilt by torch._utils._rebuild_tensor_v2 over a persistent storage
    id. Written as opcodes, so torch is not needed."""
    od = b"ccollections\nOrderedDict\n)R"
    persistent = (b"(X\x07\x00\x00\x00storage" b"ctorch\nFloatStorage\n"
                  b"X\x01\x00\x00\x000" b"X\x03\x00\x00\x00cpu" b"Kpt" b"Q")
    tensor = (b"ctorch._utils\n_rebuild_tensor_v2\n(" + persistent
              + b"K\x00Kp\x85K\x01\x85\x89" + od + b"tR")
    return b"\x80\x02" + od + b"X\x06\x00\x00\x00weight" + tensor + b"s."


def _legacy_pt(storage: bytes) -> bytes:
    return (pickle.dumps(0x1950A86A20F9469CFC6C, protocol=2)
            + pickle.dumps(1001, protocol=2)
            + pickle.dumps({"protocol_version": 1001, "little_endian": True,
                            "type_sizes": {"short": 2, "int": 4, "long": 4}}, protocol=2)
            + _legacy_main_pickle()
            + pickle.dumps(["0"], protocol=2)
            + struct.pack("<q", 112) + storage)


def test_guard_the_legacy_torch_format_is_scanned_and_clean(tmp_path):
    """Magic number, protocol, sys_info, the main pickle and the storage
    keys, then raw storage bytes. The element count 112 is b'p' (PUT), and
    the zero storage after it has no newline for 5 MiB, more than the work
    budget: the unpickler fails on that line, so it is storage."""
    main = _legacy_main_pickle()
    assert len(list(pickletools.genops(main))) > 10   # parses, nothing is run
    for storage in (b"\x00" * (5 << 20), struct.pack("<112f", *([0.25] * 112))):
        report = scan_pickle_deep(_write(tmp_path, "legacy.pt", _legacy_pt(storage)))
        assert report.detected_format == "pickle_p2"
        assert report.is_clean, _rules(report)
    tar = _tar([("sys_info", pickle.dumps({"little_endian": True}, protocol=2)),
                ("pickle", main),
                ("tensors", pickle.dumps(0, protocol=2)),
                ("storages", pickle.dumps(1, protocol=2)
                 + b"\x80\x02(X\x01\x00\x00\x000X\x03\x00\x00\x00cpuctorch\nFloatStorage\nt."
                 + struct.pack("<q", 112) + b"\x00" * 448)])
    report = scan_pickle_deep(_write(tmp_path, "legacy.tar", tar))
    assert report.is_clean, _rules(report)
    assert report.pickle_streams_scanned == 4


def test_guard_trailing_bytes_that_fail_without_an_import_stay_clean(tmp_path):
    for tail in (b"\x00" * 1000, b"\xff\xfe", b"N", b"K"):
        report = scan_pickle_deep(_write(tmp_path, "t.pkl", _BENIGN_PKL + tail))
        assert report.is_clean, tail


# ─── Tar entries ──────────────────────────────────────────────────────────

def test_tar_member_with_an_unknown_typeflag_is_scanned(tmp_path):
    """tarfile.extractfile reads a member of type 'Z' as a regular file,
    beside a regular member or on its own."""
    beside = _tar([("archive/data.pkl", _BENIGN_PKL), ("pickle", _P0_GLOBAL, b"Z")])
    alone = _tar([("pickle", _P0_GLOBAL, b"Z")])
    for name, data in (("beside.tar", beside), ("alone.tar", alone)):
        report = scan_pickle_deep(_write(tmp_path, name, data))
        assert ("pickle.opcode.global_unsafe", "/<tar>/pickle") in _at(report), name
        assert "pickle.archive_empty" not in _rules(report)


def _no_data_tar() -> bytes:
    return _tar([("archive/", None, tarfile.DIRTYPE),
                 ("archive/data.pkl", _BENIGN_PKL),
                 ("archive/link", None, tarfile.SYMTYPE, "data.pkl"),
                 ("archive/hard", None, tarfile.LNKTYPE, "archive/data.pkl"),
                 ("archive/fifo", None, tarfile.FIFOTYPE)])


def test_guard_entries_with_no_data_do_not_change_the_verdict(tmp_path):
    report = scan_pickle_deep(_write(tmp_path, "d.tar", _no_data_tar()))
    assert report.is_clean
    assert "/<tar>/archive/data.pkl=pickle_p2" in report.layers_walked
    only_dir = scan_pickle_deep(_write(tmp_path, "o.tar", _tar([("archive/", None, tarfile.DIRTYPE)])))
    assert _rules(only_dir) == ["pickle.archive_empty"]
    z = scan_pickle_deep(_write(tmp_path, "d.zip", _zip([("archive/", b""),
                                                         ("archive/data.pkl", _BENIGN_PKL)])))
    assert z.is_clean


def test_entries_with_no_data_are_counted_and_logged(tmp_path, capsys):
    path = _write(tmp_path, "d.tar", _no_data_tar())
    report = scan_pickle_deep(path)
    assert report.is_clean
    assert report.n_members_not_data == 4
    assert {"/<tar>/archive=directory", "/<tar>/archive/link=link",
            "/<tar>/archive/hard=link", "/<tar>/archive/fifo=fifo"} <= set(report.layers_walked)
    assert cli.main(["pickle-deep", str(path)]) == 0
    assert "entries with no data (directories, links, devices): 4" in capsys.readouterr().out
    z = scan_pickle_deep(_write(tmp_path, "d.zip", _zip([("archive/", b""),
                                                         ("archive/data.pkl", _BENIGN_PKL)])))
    assert z.is_clean and z.n_members_not_data == 1


# ─── Container views ──────────────────────────────────────────────────────

def _v7_tar(members) -> bytes:
    """A tar with no ustar magic, as v7 tar wrote it."""
    t = bytearray(_tar(members))
    off = 0
    for _, data in members:
        t[off + 257:off + 265] = b"\x00" * 8
        _set_checksum(t, off)
        off += 512 + (len(data) + 511) // 512 * 512
    return bytes(t)


def test_v7_tar_is_walked_as_a_tar_not_taken_for_a_pickle(tmp_path):
    """The data.pkl header name parses as a harmless pickle. The tar view
    holds the canary."""
    data = _v7_tar([("data.pkl", _BENIGN_PKL), ("pickle", _P0_GLOBAL)])
    assert data[257:262] != b"ustar"
    report = scan_pickle_deep(_write(tmp_path, "v7.tar", data))
    assert report.detected_format == "tar"
    assert ("pickle.opcode.global_unsafe", "/<tar>/pickle") in _at(report)


def _pickle_samples():
    samples = [p.read_bytes() for p in sorted(_CORPUS.glob("*/*.pkl"))]
    samples += [pickle.dumps(obj, protocol=proto)
                for obj in ({"w": list(range(300))}, ["x" * 600], (b"\x00" * 1000,))
                for proto in range(6)]
    assert any(len(s) >= 512 for s in samples)
    return samples


def test_guard_real_pickles_are_not_taken_for_tars():
    for s in _pickle_samples():
        assert _pd.detect_format(s).startswith("pickle_"), s[:20]
    rng = __import__("random").Random(11)
    assert not any(_pd.detect_format(rng.randbytes(1024)) == "tar" for _ in range(5_000))


def test_the_tar_checksum_check_says_yes_and_no():
    assert _pd._is_tar_header(_tar([("data.pkl", _BENIGN_PKL)]))
    assert _pd._is_tar_header(_v7_tar([("data.pkl", _BENIGN_PKL)]))
    for s in _pickle_samples():
        assert _pd._container_views(s) == [] and not _pd._is_tar_header(s)
    rng = __import__("random").Random(11)
    assert not any(_pd._is_tar_header(rng.randbytes(512)) for _ in range(20_000))


def _gzip_tar_polyglot() -> bytes:
    """A gzip stream of a benign pickle, with a plain tar holding the canary
    in its FEXTRA field. gzip.open reads one, tarfile.open(mode="r:") the
    other."""
    plain = bytearray(_tar([("XXXXXXXXXXXXdata.pkl", _BENIGN_PKL), ("pickle", _P0_GLOBAL)])[:2048])
    plain[0:12] = b"\x1f\x8b\x08\x04" + b"\x00" * 4 + b"\x00\xff" + struct.pack("<H", len(plain) - 12)
    _set_checksum(plain)
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    body = co.compress(_BENIGN_PKL) + co.flush()
    return bytes(plain) + body + struct.pack("<LL", zlib.crc32(_BENIGN_PKL), len(_BENIGN_PKL))


def test_gzip_and_tar_polyglot_is_walked_as_both(tmp_path):
    import gzip
    data = _gzip_tar_polyglot()
    assert gzip.decompress(data) == _BENIGN_PKL           # the gzip view is benign
    assert "pickle" in tarfile.open(fileobj=io.BytesIO(data), mode="r:").getnames()
    report = scan_pickle_deep(_write(tmp_path, "poly.bin", data))
    assert {"=gzip", "=tar"} <= set(report.layers_walked)
    assert ("pickle.opcode.global_unsafe", "/<tar>/pickle") in _at(report)
    # The same polyglot as an archive member.
    inner = scan_pickle_deep(_write(tmp_path, "m.zip", _zip([("archive/data.pkl", _BENIGN_PKL),
                                                            ("archive/x", data)])))
    assert ("pickle.opcode.global_unsafe", "/<zip>/archive/x/<tar>/pickle") in _at(inner)


def test_guard_ordinary_containers_are_walked_once(tmp_path):
    import bz2, gzip, lzma
    tar = _tar([("archive/data.pkl", _BENIGN_PKL)])
    for data, view in ((gzip.compress(_BENIGN_PKL), "gzip"), (bz2.compress(_BENIGN_PKL), "bzip2"),
                       (lzma.compress(_BENIGN_PKL), "xz"), (tar, "tar"),
                       (_zip([("archive/data.pkl", _BENIGN_PKL)]), "zip"),
                       (gzip.compress(tar), "gzip")):
        assert _pd.detect_format(data) == view
        report = scan_pickle_deep(_write(tmp_path, "c.bin", data))
        assert report.is_clean
        assert [x for x in report.layers_walked if x.startswith("=")] == [f"={view}"]
    report = scan_pickle_deep(_write(tmp_path, "t.tar.gz", gzip.compress(tar)))
    assert report.is_clean
    assert report.layers_walked[:3] == ["=gzip", "/<gzip>=tar", "/<gzip>/<tar>/archive/data.pkl=pickle_p2"]


def _zstd_tar_polyglot(frame: bytes = b"") -> bytes:
    """A plain tar holding the canary whose first header opens with a zstd
    skippable frame over the whole tar, then `frame`."""
    plain = bytearray(_tar([("XXXXXXXXdata.pkl", _BENIGN_PKL), ("pickle", _P0_GLOBAL)]))
    plain[0:8] = b"\x50\x2a\x4d\x18" + struct.pack("<I", len(plain) - 8)
    _set_checksum(plain)
    return bytes(plain) + frame


def test_zstd_and_tar_polyglot_reads_the_plain_tar(tmp_path):
    """Both views are walked. Without a zstd decompressor (before Python
    3.14) the zstd view is reported as not decompressed."""
    report = scan_pickle_deep(_write(tmp_path, "z.tar", _zstd_tar_polyglot()))
    assert ("pickle.opcode.global_unsafe", "/<tar>/pickle") in _at(report)
    assert "=zstd" in report.layers_walked
    if _ZSTD is None:
        assert "pickle.decompress_failed.zstd" in _rules(report)


@pytest.mark.skipif(_ZSTD is None, reason="compression.zstd is Python 3.14+")
def test_zstd_and_tar_polyglot_with_a_benign_zstd_view(tmp_path):
    """tarfile's "r:*" on 3.14 tries zstd before a plain tar, so it read
    the benign tar in the zstd frame and the plain view was missed."""
    frame = _ZSTD.compress(_tar([("archive/data.pkl", _BENIGN_PKL)]))
    data = _zstd_tar_polyglot(frame)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
        assert tf.getnames() == ["archive/data.pkl"]
    report = scan_pickle_deep(_write(tmp_path, "z.tar", data))
    assert ("pickle.opcode.global_unsafe", "/<tar>/pickle") in _at(report)
    assert "/<zstd>/<tar>/archive/data.pkl=pickle_p2" in report.layers_walked


@pytest.mark.skipif(_ZSTD is None, reason="compression.zstd is Python 3.14+")
def test_a_zstd_tar_is_scanned_on_3_14(tmp_path):
    data = _ZSTD.compress(_tar([("archive/data.pkl", _BENIGN_PKL)]))
    report = scan_pickle_deep(_write(tmp_path, "t.tar.zst", data))
    assert report.is_clean and report.detected_format == "zstd"
    bad = _ZSTD.compress(_tar([("archive/data.pkl", _P0_GLOBAL)]))
    assert "pickle.opcode.global_unsafe" in _rules(scan_pickle_deep(_write(tmp_path, "b.zst", bad)))


# ─── Nested zips ──────────────────────────────────────────────────────────

def _entries(n: int, extra=()):
    return [("archive/data.pkl", _BENIGN_PKL)] + [(f"e{i}", b"") for i in range(n - 1 - len(extra))] + list(extra)


def test_the_entry_cap_counts_every_zip_open_at_once(tmp_path, monkeypatch):
    """zipfile keeps a record of every entry of every open zip, so a zip
    nested in a zip shares the cap with it."""
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 10)
    inner = _zip(_entries(6))
    outer = _zip(_entries(6, [("archive/inner.zip", inner)]))
    report = scan_pickle_deep(_write(tmp_path, "n.zip", outer))
    hit = [f for f in report.findings if f.rule_id == "pickle.archive_too_many_members"]
    assert [f.location for f in hit] == ["/<zip>/archive/inner.zip"]
    assert "nested in hold 6 entries" in hit[0].reason


def test_guard_zips_side_by_side_each_have_the_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 10)
    inner = _zip(_entries(6))
    outer = _zip([("archive/data.pkl", _BENIGN_PKL), ("a.zip", inner), ("b.zip", inner)])
    report = scan_pickle_deep(_write(tmp_path, "s.zip", outer))
    assert report.is_clean, _rules(report)
    assert report.pickle_streams_scanned == 3


# ─── Nits and py7zr ───────────────────────────────────────────────────────

def test_module_docstring_and_help_punctuation(capsys):
    assert not any("\u2014" in line for line in _pd.__doc__.splitlines()[:3])
    with pytest.raises(SystemExit):
        cli.main(["pickle-deep", "--help"])
    usage = capsys.readouterr().out
    assert "detected from the content" in usage
    assert ";" not in usage


def test_py7zr_without_header_limits_is_not_used(tmp_path, monkeypatch):
    py7zr = pytest.importorskip("py7zr")
    assert _pd._PY7ZR_BOUNDED, py7zr.__version__
    path = tmp_path / "a.7z"
    with py7zr.SevenZipFile(path, "w") as z:
        z.writestr(_BENIGN_PKL, "archive/data.pkl")
    assert scan_pickle_deep(path).is_clean
    monkeypatch.setattr(_pd, "_PY7ZR_BOUNDED", False)
    report = scan_pickle_deep(path)
    assert _rules(report) == ["pickle.decompress_failed.7z"]
    assert "1.1.4" in report.findings[0].reason
