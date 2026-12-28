"""pickle-deep, the seventh review round (B1 to B5, S1, N1, N2).

Each test below failed on the tree before this round (the before5
snapshot) and passes after it, unless it is marked as a guard, which
passes on both. The payload is the test suite's canary,
wp_qa_canary.marker (see test_pickle_deep_formats.py). Nothing here
unpickles anything: the bytes are written by hand, or by pickle.dumps of
plain values, and only scanned.
"""
from __future__ import annotations

import io
import os
import pickle
import stat
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import scan_pickle_deep

_CANARY = b"cwp_qa_canary\nmarker\n"
_P0_GLOBAL = _CANARY + b"(S'WP-QA-CANARY'\ntR."
_P2_GLOBAL = b"\x80\x02" + _CANARY + b")R."
_BENIGN_PKL = pickle.dumps({"weights": [0.5] * 4, "step": 3}, protocol=2)
_SRC = str(Path(_pd.__file__).resolve().parents[1])


def _write(tmp_path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _rules(report):
    return sorted({f.rule_id for f in report.findings})


def _scan(tmp_path, name: str, data: bytes):
    return scan_pickle_deep(_write(tmp_path, name, data))


def _zip(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members:
            zf.writestr(name, data)
    return buf.getvalue()


def _tar(members) -> bytes:
    """members: (name, bytes) for a regular file, or (name, None, kind,
    target) for a link, kind being tarfile.LNKTYPE or tarfile.SYMTYPE."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data, *link in members:
            info = tarfile.TarInfo(name)
            if link:
                info.type, info.linkname = link
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _npy(descr: str, shape, data: bytes, version: int = 1) -> bytes:
    text = "{'descr': %r, 'fortran_order': False, 'shape': %r, }" % (descr, shape)
    text = text.ljust(118) + "\n"
    if version == 1:
        head = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text))
    else:
        head = b"\x93NUMPY" + bytes([version, 0]) + struct.pack("<I", len(text))
    return head + text.encode("latin1") + data


def _scan_in_child(path: Path) -> subprocess.CompletedProcess:
    """Scan `path` in a child process with faulthandler, so a crash is a
    result and not the end of the test run."""
    code = ("import sys\nimport weightprobe\n"
            "assert weightprobe.__file__.startswith(sys.argv[1]), weightprobe.__file__\n"
            "from weightprobe.pickle_deep import scan_pickle_deep\n"
            "r = scan_pickle_deep(sys.argv[2])\n"
            "print(sorted({f.rule_id for f in r.findings}))\n")
    env = dict(os.environ, PYTHONPATH=_SRC)
    return subprocess.run([sys.executable, "-X", "faulthandler", "-c", code, _SRC, str(path)],
                          capture_output=True, text=True, timeout=300, env=env)


# ─── B3: an .npy header is never parsed past numpy's own cap ──────────────

def test_an_npy_header_over_the_cap_is_high_and_never_evaluated(tmp_path, monkeypatch):
    """numpy's default max_header_size is 10,000, and np.load ignores it
    with allow_pickle. A longer header is HIGH, and ast.literal_eval never
    sees it: on Python 3.10 it crashes on an expression of 200,000 terms."""
    def no_eval(text):
        raise AssertionError("literal_eval was called on a header over the cap")
    monkeypatch.setattr(_pd.ast, "literal_eval", no_eval)
    text = ("{'descr': '|O', 'fortran_order': False, 'shape': (1,), }".ljust(10_100)
            + "\n").encode()
    p = _write(tmp_path, "x.npy", b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text))
               + text + _P2_GLOBAL)
    report = scan_pickle_deep(p)
    assert "pickle.npy_header_unparsed" in _rules(report), _rules(report)


def test_an_npy_header_of_200000_terms_does_not_crash_the_scan(tmp_path):
    expr = ("1+" * 200_000 + "1").encode()
    text = b"{'descr': " + expr + b", 'fortran_order': False, 'shape': (1,), }\n"
    p = _write(tmp_path, "x.npy", b"\x93NUMPY\x02\x00" + struct.pack("<I", len(text)) + text)
    child = _scan_in_child(p)
    assert child.returncode == 0, (child.returncode, child.stderr[-2000:])
    assert "pickle.npy_header_unparsed" in child.stdout, child.stdout


@pytest.mark.parametrize("unit, head, end", [
    ("1+", "", "1"), ("-", "", "1"), ("~", "", "1"), ("2**", "", "2"),
    (".a", "a", ""), ("()", "a", ""), ("[0]", "a", ""), ("1<", "", "1"),
    ("1 if 1 else ", "", "1"), ("lambda:", "", "0"),
])
def test_guard_a_header_at_the_cap_does_not_crash_the_scan(tmp_path, unit, head, end):
    """Every expression shape at the cap raises inside literal_eval on 3.10,
    3.12 and 3.14 (measured), and the scan reports it."""
    pre, post = b"{'descr': ", b", 'fortran_order': False, 'shape': (1,), }\n"
    room = 10_000 - len(pre) - len(post) - len(head) - len(end)
    text = pre + (head + unit * (room // len(unit)) + end).encode() + post
    assert len(text) <= 10_000
    p = _write(tmp_path, "x.npy", b"\x93NUMPY\x02\x00" + struct.pack("<I", len(text)) + text)
    child = _scan_in_child(p)
    assert child.returncode == 0, (child.returncode, child.stderr[-2000:])
    assert "pickle.npy_header_unparsed" in child.stdout, child.stdout


# ─── S1 and N1: an .npy is storage only when it is exactly an array ───────

@pytest.mark.parametrize("descr, shape, itemsize", [
    ("<f4", (3, 2), 4), ("<f8", (), 8), ("|b1", (5,), 1), ("<i8", (2,), 8),
    ("<U3", (2,), 12), ("|S7", (1,), 7), ("<M8[ns]", (2,), 8), ("<c16", (1,), 16),
    ("<f4", (0,), 4), ("<m8[5s]", (2,), 8), ("<M8[10ms]", (1,), 8), ("<M8[2147483647D]", (1,), 8),
])
def test_an_exact_npy_is_clean(tmp_path, descr, shape, itemsize):
    count = 1
    for x in shape:
        count *= x
    data = _npy(descr, shape, b"\x00" * (count * itemsize))
    assert _scan(tmp_path, "x.npy", data).is_clean
    report = _scan(tmp_path, "x.npz", _zip([("x.npy", data), ("y.npy", data)]))
    assert report.is_clean, _rules(report)
    assert report.n_members_skipped_storage == 2


def test_an_npy_saved_by_numpy_is_clean(tmp_path):
    np = pytest.importorskip("numpy")
    np.save(tmp_path / "a.npy", np.arange(12, dtype=np.float32).reshape(3, 4))
    np.savez(tmp_path / "a.npz", a=np.zeros(5), b=np.ones((2, 2), dtype=np.int16))
    assert scan_pickle_deep(tmp_path / "a.npy").is_clean
    assert scan_pickle_deep(tmp_path / "a.npz").is_clean


@pytest.mark.parametrize("data, why", [
    (_npy("<f4", (2,), b"\x00" * 9), "a byte after the data"),
    (_npy("<f4", (2,), b"\x00" * 7), "a byte short"),
    (_npy("<f4", (1,), b"\x00" * 4 + _P2_GLOBAL), "a pickle after the data"),
    (_npy("<f16", (1,), b"\x00" * 16), "a platform size"),
    (_npy("<i3", (1,), b"\x00" * 3), "a size numpy refuses"),
    (_npy("<f4", (-1,), b""), "a negative size"),
    (_npy("<f4[ns]", (1,), b"\x00" * 4), "a unit on a float"),
    (_npy("<m8[05s]", (1,), b"\x00" * 8), "a multiplier numpy does not write"),
    (_npy("<m8[2147483648s]", (1,), b"\x00" * 8), "a multiplier numpy refuses"),
])
def test_an_npy_that_is_not_exactly_an_array_is_high(tmp_path, data, why):
    report = _scan(tmp_path, "x.npy", data)
    assert "pickle.npy_not_storage" in _rules(report), (why, _rules(report))
    report = _scan(tmp_path, "x.npz", _zip([("x.npy", data)]))
    assert "pickle.npy_not_storage" in _rules(report), (why, _rules(report))


def test_a_structured_npy_is_high(tmp_path):
    text = "{'descr': [('a', '<f4'), ('b', '<i4')], 'fortran_order': False, 'shape': (1,), }"
    text = text.ljust(118) + "\n"
    data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode() + b"\x00" * 8
    assert "pickle.npy_not_storage" in _rules(_scan(tmp_path, "x.npy", data))


def test_an_object_npy_of_an_import_free_pickle_is_clean(tmp_path):
    data = _npy("|O", (1,), pickle.dumps([1, 2, 3], protocol=2))
    assert _scan(tmp_path, "x.npy", data).is_clean
    assert _scan(tmp_path, "x.npz", _zip([("x.npy", data)])).is_clean


def test_guard_an_object_npy_of_the_canary_is_high(tmp_path):
    data = _npy("|O", (1,), _P2_GLOBAL)
    assert "pickle.opcode.global_unsafe" in _rules(_scan(tmp_path, "x.npy", data))
    assert "pickle.opcode.global_unsafe" in _rules(_scan(tmp_path, "x.npz", _zip([("x.npy", data)])))


def test_guard_the_zip_view_of_an_exact_npy_still_runs(tmp_path):
    """zipfile opens a zip behind any prefix, so a zip that is the data of
    a u1 array is walked as a zip as well."""
    inner = _zip([("archive/data.pkl", _P2_GLOBAL)])
    report = _scan(tmp_path, "x.npy", _npy("|u1", (len(inner),), inner))
    assert "pickle.opcode.global_unsafe" in _rules(report), _rules(report)


def test_an_unread_npy_member_is_not_counted_as_storage(tmp_path):
    """N1: over _SNIFF_BYTES a member is read as it streams, and one whose
    header cannot be read was counted in n_members_skipped_storage."""
    bad = b"\x93NUMPY\x09\x00" + b"\x00" * 70_000
    report = _scan(tmp_path, "x.npz", _zip([("x.npy", bad), ("meta.pkl", _BENIGN_PKL)]))
    assert "pickle.npy_header_unparsed" in _rules(report), _rules(report)
    assert report.n_members_skipped_storage == 0


def test_an_npy_member_over_the_sniff_size_is_checked_for_exactness(tmp_path):
    good = _npy("<f4", (20_000,), b"\x00" * 80_000)
    assert _scan(tmp_path, "g.npz", _zip([("x.npy", good)])).is_clean
    report = _scan(tmp_path, "b.npz", _zip([("x.npy", good + b"\x00")]))
    assert "pickle.npy_not_storage" in _rules(report), _rules(report)


# ─── B1: a link in a role torch's legacy tar loader reads ─────────────────

def _count(n: int) -> bytes:
    return b"\x80\x02K" + bytes([n]) + b"."


_STORAGES_WITH_CANARY = (
    _count(1) + b"\x80\x02X\x01\x00\x00\x00kX\x03\x00\x00\x00cpuctorch\nFloatStorage\n\x87."
    + struct.pack("<q", 4) + b"\xff" * 16 + _P2_GLOBAL)


@pytest.mark.parametrize("kind", [tarfile.LNKTYPE, tarfile.SYMTYPE])
@pytest.mark.parametrize("role", ["storages", "tensors", "pickle", "sys_info"])
def test_a_link_in_a_legacy_role_is_high(tmp_path, kind, role):
    others = [(n, d) for n, d in (("storages", _count(0) + b"\x80\x02]."),
                                  ("tensors", _count(0)), ("pickle", b"\x80\x02}."),
                                  ("sys_info", b"\x80\x02}."))
              if n != role]
    data = _tar([("blob", _STORAGES_WITH_CANARY), *others, (role, None, kind, "blob")])
    report = _scan(tmp_path, "legacy.tar", data)
    assert "pickle.legacy_layout_unscanned" in _rules(report), _rules(report)


def test_a_chain_of_links_to_storages_is_high(tmp_path):
    data = _tar([("blob", _STORAGES_WITH_CANARY), ("hop", None, tarfile.LNKTYPE, "blob"),
                 ("storages", None, tarfile.SYMTYPE, "hop"), ("tensors", _count(0)),
                 ("pickle", b"\x80\x02}.")])
    assert "pickle.legacy_layout_unscanned" in _rules(_scan(tmp_path, "legacy.tar", data))


def test_guard_a_link_of_another_name_and_a_regular_layout_are_clean(tmp_path):
    data = _tar([("storages", _count(0) + b"\x80\x02]."), ("tensors", _count(0)),
                 ("pickle", b"\x80\x02}."), ("extra", None, tarfile.LNKTYPE, "pickle")])
    report = _scan(tmp_path, "legacy.tar", data)
    assert report.is_clean, _rules(report)


# ─── N2: an INT count the unpicklers read differently ─────────────────────

def _counted_storages(line: bytes, n: int) -> bytes:
    """A legacy 'storages' member whose count is the INT `line`, followed by
    `n` storages of one float and an empty storage views list."""
    one = b"".join(
        b"\x80\x02X\x01\x00\x00\x00" + str(i).encode()
        + b"X\x03\x00\x00\x00cpuctorch\nFloatStorage\n\x87." + struct.pack("<q", 1) + b"\x00" * 4
        for i in range(n))
    return b"I" + line + b"\n." + one + b"\x80\x02]."


@pytest.mark.parametrize("line, n", [(b"010", 10), (b"0010", 10), (b" 01", 1), (b"007", 7)])
def test_a_legacy_count_the_unpicklers_read_differently_is_high(tmp_path, line, n):
    """Up to 3.13 the C unpickler reads 010 as 8 (strtol, base 0), the
    pure-Python one refuses it, 3.14 reads 10, and this scan read 10 and
    walked a layout of 10 storages as complete."""
    data = _tar([("storages", _counted_storages(line, n)), ("tensors", _count(0)),
                 ("pickle", b"\x80\x02}.")])
    assert "pickle.legacy_layout_unscanned" in _rules(_scan(tmp_path, "legacy.tar", data))


@pytest.mark.parametrize("line, n", [(b"0", 0), (b"00", 0), (b"000", 0), (b"10", 10), (b"7", 7)])
def test_guard_a_legacy_count_all_unpicklers_read_alike_is_clean(tmp_path, line, n):
    data = _tar([("storages", _counted_storages(line, n)), ("tensors", _count(0)),
                 ("pickle", b"\x80\x02}.")])
    report = _scan(tmp_path, "legacy.tar", data)
    assert report.is_clean, _rules(report)


# ─── B2: a frame that cuts the argument the parse fails on ────────────────

def _frame(body: bytes) -> bytes:
    return b"\x80\x04\x95" + struct.pack("<Q", len(body)) + body


# BINUNICODE whose length the frame cuts after 2 bytes: in order the length
# is 0xffff..., past the end, and the C unpickler over a BytesIO reads the
# length from the bytes after the frame and runs the GLOBAL.
_CUT_LEN = _frame(b"X\xff\xff") + b"\x00\x00\x00\x00" + b"0" + _CANARY + b")R."
# A GLOBAL whose module line the frame cuts, and whose in-order line is not
# UTF-8.
_CUT_LINE = _frame(b"c\xff") + b"wp_qa_canary\nmarker\n)R."


@pytest.mark.parametrize("second", [_CUT_LEN, _CUT_LINE])
@pytest.mark.parametrize("wrap", ["raw", "zip", "tar"])
def test_a_frame_cut_where_the_parse_fails_in_a_later_pickle_is_high(tmp_path, second, wrap):
    data = b"\x80\x02N." + second
    if wrap == "zip":
        data = _zip([("archive/data.pkl", data)])
    elif wrap == "tar":
        data = _tar([("archive/data.pkl", data)])
    report = _scan(tmp_path, f"x.{wrap}", data)
    assert "pickle.opcode.frame_cut" in _rules(report), _rules(report)


def test_a_frame_cut_where_the_parse_fails_in_a_lead_view_is_high(tmp_path):
    """The first 100 bytes of a tar are its first member's name, read as a
    pickle (the leading view), where a parse failure is dropped unless it
    names an import."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        info = tarfile.TarInfo("x")
        info.size = 3
        tf.addfile(info, io.BytesIO(b"abc"))
    raw = bytearray(buf.getvalue())
    raw[0:100] = _CUT_LEN.ljust(100, b"\x00")
    raw[148:156] = b"        "
    raw[148:156] = ("%06o\x00 " % sum(raw[:512])).encode()
    with tarfile.open(fileobj=io.BytesIO(bytes(raw))) as tf:
        assert len(tf.getnames()) == 1
    report = _scan(tmp_path, "lead.tar", bytes(raw))
    assert "pickle.opcode.frame_cut" in _rules(report), _rules(report)


@pytest.mark.parametrize("protocol", [4, 5])
def test_guard_framed_pickles_in_a_sequence_are_clean(tmp_path, protocol):
    values = [b"\x00" * 70_000, "s" * 70_000, list(range(5000)), {"a": b"b" * 100}]
    data = b"".join(pickle.dumps(v, protocol=protocol) for v in values)
    assert _scan(tmp_path, "seq.pkl", b"\x80\x02N." + data).is_clean


def test_guard_a_parse_failure_after_a_whole_frame_is_no_frame_cut(tmp_path):
    """The failing read starts after the frame: no frame cuts it."""
    data = b"\x80\x02N." + _frame(b"N0") + b"X\xff\xff\xff\xff"
    assert "pickle.opcode.frame_cut" not in _rules(_scan(tmp_path, "x.pkl", data))


# ─── B4 and B5: every 7z entry has its own writer, charged up front ───────

py7zr = pytest.importorskip("py7zr")


def _7z(tmp_path, name, members, links=()) -> Path:
    """members: (arcname, bytes). links: (arcname, target) symlinks, made on
    disk under tmp_path and stored as links."""
    p = tmp_path / name
    build = tmp_path / "build"
    build.mkdir()
    with py7zr.SevenZipFile(p, "w") as archive:
        for arcname, target in links:
            (build / target).mkdir()
            os.symlink(target, build / arcname)
            archive.write(build / arcname, arcname)
        for arcname, data in members:
            archive.writestr(data, arcname)
    return p


@pytest.mark.parametrize("pair", [("w\ua7cc", "w\ua7cd"), ("w\ua7c0", "w\ua7c1"),
                                  ("data\u1c89", "data\u1c8a"), ("w_A", "w_a")])
@pytest.mark.parametrize("canary_first", [True, False])
def test_7z_entries_a_file_system_folds_together_are_each_scanned(tmp_path, pair, canary_first):
    """APFS folds these case pairs, and unicodedata on 3.10 and 3.12 does
    not know some of them."""
    data = [_P0_GLOBAL, _BENIGN_PKL] if canary_first else [_BENIGN_PKL, _P0_GLOBAL]
    p = _7z(tmp_path, "u.7z", [(f"{pair[0]}/data.pkl", data[0]), (f"{pair[1]}/data.pkl", data[1])])
    assert "pickle.opcode.global_unsafe" in _rules(scan_pickle_deep(p))


def test_7z_entry_written_through_a_linked_directory_is_scanned(tmp_path):
    """Extracted to disk, 'd/data.pkl' is written through the link 'd' over
    'real/data.pkl', so the canary there was never read."""
    p = _7z(tmp_path, "l.7z", [("real/data.pkl", _P0_GLOBAL), ("d/data.pkl", _BENIGN_PKL)],
            links=[("d", "real")])
    assert "pickle.opcode.global_unsafe" in _rules(scan_pickle_deep(p))


@pytest.mark.parametrize("target", ["../outside", "absolute"])
def test_a_7z_link_out_of_the_archive_is_high(tmp_path, target):
    """py7zr extracting to disk refuses such a link, and its writers get the
    link's target as bytes with no check: what a loader reads through the
    link is not in the archive."""
    (tmp_path / "outside").mkdir()
    if target == "absolute":
        target = str(tmp_path / "outside")
    build = tmp_path / "build"
    build.mkdir()
    os.symlink(target, build / "lnk")
    p = tmp_path / "x.7z"
    with py7zr.SevenZipFile(p, "w") as archive:
        archive.write(build / "lnk", "lnk")
        archive.writestr(_BENIGN_PKL, "lnk/data.pkl")
        archive.writestr(_BENIGN_PKL, "data.pkl")
    assert "pickle.archive_link_entry" in _rules(scan_pickle_deep(p))


def test_any_7z_link_is_high(tmp_path):
    p = _7z(tmp_path, "l.7z", [("real/data.pkl", _BENIGN_PKL)], links=[("d", "real")])
    assert "pickle.archive_link_entry" in _rules(scan_pickle_deep(p))


@pytest.mark.parametrize("link_name, data_name", [
    ("./x", "x"), ("/x", "x"), ("a//x", "a/x"), (None, "x_0")])
def test_a_7z_data_entry_named_like_a_link_is_scanned(tmp_path, link_name, data_name):
    """py7zr makes './x', '/x' and 'a//x' into 'x' and 'a/x', and a second
    'x' into 'x_0', so a lookup of the link by that name found the canary's
    writer, and the canary was never read."""
    build = tmp_path / "build"
    build.mkdir()
    (build / "real").mkdir()
    os.symlink("real", build / "lnk")
    p = tmp_path / "x.7z"
    with py7zr.SevenZipFile(p, "w") as archive:
        if link_name is None:
            (build / "ben").write_bytes(_BENIGN_PKL)
            archive.write(build / "ben", "x")
            archive.write(build / "lnk", "x")
        else:
            archive.write(build / "lnk", "x")
            archive.header.files_info.files[-1]["filename"] = link_name
        archive.writestr(_P0_GLOBAL, data_name)
        archive.writestr(_BENIGN_PKL, "meta.pkl")
    rules = _rules(scan_pickle_deep(p))
    assert "pickle.opcode.global_unsafe" in rules, rules
    assert "pickle.archive_link_entry" in rules, rules


def _7z_attributes(tmp_path, data: bytes, attributes: int, name: str = "data.pkl") -> Path:
    """A 7z of a benign meta.pkl and `name` with the given attributes."""
    p = tmp_path / "a.7z"
    with py7zr.SevenZipFile(p, "w") as archive:
        archive.writestr(_BENIGN_PKL, "meta.pkl")
        archive.writestr(data, name)
        archive.header.files_info.files[-1]["attributes"] = attributes
    return p


_UNIX = 0x8000


@pytest.mark.parametrize("attributes, rule", [
    (0x10, "pickle.archive_entry_type_conflict"),
    (0x10 | _UNIX | (stat.S_IFREG | 0o644) << 16, "pickle.archive_entry_type_conflict"),
    (0x400, "pickle.archive_link_entry"),
    (0x400 | 0x20, "pickle.archive_link_entry"),
    (0x400 | _UNIX | (stat.S_IFREG | 0o644) << 16, "pickle.archive_link_entry"),
    (_UNIX | (stat.S_IFLNK | 0o777) << 16, "pickle.archive_link_entry"),
    (_UNIX | (stat.S_IFDIR | 0o755) << 16, "pickle.archive_entry_type_conflict"),
    (_UNIX | (stat.S_IFIFO | 0o644) << 16, "pickle.archive_entry_type_conflict"),
])
def test_a_7z_entry_extractors_type_differently_is_high(tmp_path, attributes, rule):
    """py7zr drops the bytes of an entry with the directory bit, and reads a
    reparse point as a link, where bsdtar writes either as a file (measured
    with bsdtar 3.5.3), so the canary in it was never read."""
    rules = _rules(scan_pickle_deep(_7z_attributes(tmp_path, _P2_GLOBAL, attributes)))
    assert rule in rules, rules


@pytest.mark.parametrize("attributes", [
    0x20, 0x20 | _UNIX | (stat.S_IFREG | 0o644) << 16, _UNIX | 0o644 << 16])
def test_guard_a_7z_file_entry_of_ordinary_attributes_is_clean(tmp_path, attributes):
    report = scan_pickle_deep(_7z_attributes(tmp_path, b"\x00" * 64, attributes, "data/0"))
    assert report.is_clean, _rules(report)


def test_an_npy_of_a_datetime_divisor_is_high(tmp_path):
    """numpy reads m8[s/2] as m8[500ms] and never writes it: a known false
    HIGH, as the scan takes a unit it does not know for a dtype that may
    hold objects."""
    data = _npy("<m8[s/2]", (1,), b"\x00" * 8)
    assert not _scan(tmp_path, "x.npy", data).is_clean


def test_7z_entries_are_charged_before_anything_is_extracted(tmp_path, monkeypatch):
    def no_extract(*args, **kwargs):
        raise AssertionError("py7zr extracted an archive over the budget")
    p = _7z(tmp_path, "many.7z", [("data.pkl", _BENIGN_PKL)] + [(f"e{i}", b"") for i in range(40)])
    monkeypatch.setattr(_pd, "_MAX_SCAN_OPCODES", 1000)
    monkeypatch.setattr(py7zr.SevenZipFile, "extractall", no_extract)
    assert "pickle.scan_budget_exceeded" in _rules(scan_pickle_deep(p))


def test_guard_a_small_7z_model_archive_is_clean(tmp_path):
    p = _7z(tmp_path, "model.7z", [("archive/data.pkl", _BENIGN_PKL),
                                   ("archive/data/0", b"\x00" * 4096),
                                   ("archive/data/1", b"\x01" * 64),
                                   ("archive/version", b"3\n")])
    report = scan_pickle_deep(p)
    assert report.is_clean, _rules(report)


def test_guard_a_7z_with_empty_entries_and_a_directory_is_clean(tmp_path):
    p = tmp_path / "d.7z"
    (tmp_path / "dir").mkdir()
    with py7zr.SevenZipFile(p, "w") as archive:
        archive.write(tmp_path / "dir", "dir")
        archive.writestr(_BENIGN_PKL, "dir/data.pkl")
        archive.writestr(b"", "dir/empty")
    report = scan_pickle_deep(p)
    assert report.is_clean, _rules(report)
    assert report.n_members_not_data == 1
