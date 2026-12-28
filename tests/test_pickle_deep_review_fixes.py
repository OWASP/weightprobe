"""pickle-deep: review fixes to the per-member cap and storage recognition.

Each block pins one fix, with a test that failed before it and a guard for
the legitimate case.

* Member count. zipfile and tarfile keep a record of every entry, so memory
  grew with the entry count: 4 million empty members in a 374 MB zip used
  2.7 GB and came back clean. Archives over `_MAX_ARCHIVE_MEMBERS` entries,
  or a zip whose central directory is over `_MAX_ZIP_DIRECTORY_BYTES`, are
  HIGH and not unpacked, and layers_walked keeps at most
  `_MAX_LAYERS_LISTED` entries.
* Pickles after the first STOP. A member over the cap whose parse reached a
  STOP with nothing imported was storage, and the bytes after the STOP were
  never parsed. torch's legacy tar format reads its `storages` member with
  repeated pickle.load calls.
* Damage inside storage. Only the first 64 KiB of a storage member was
  read, so a bad CRC-32 or a broken deflate stream further in was clean.
* A raw pickle was read with RawIOBase.readall, which held it twice.
* STACK_GLOBAL with fewer than two items on the stack fails in the
  unpickler, so it is a parse failure, as a STOP over an empty stack is.
  Random tensor bytes 93 2e were reported as an unscanned pickle.
* The streaming parse has a work budget much smaller than the member cap.
* A tar header that does not parse made tarfile stop without an error, so
  the members after it were never seen.
* Findings were unbounded: one per unsafe opcode, so 400,000 GLOBALs in a
  21 KB zip made 595 MiB of findings and 145 MB of JSON. At most
  `_MAX_FINDINGS_PER_STREAM` per stream and `_MAX_FINDINGS_PER_SCAN` per
  scan are listed, plus the first of every other rule, and the rest are
  counted.

Caps are lowered with monkeypatch so the archives stay small. Flagged inputs
come only from tests/corpus/v0.3/pickle and the canary of
test_pickle_deep_formats.py (GLOBAL wp_qa_canary.marker, a module that does
not exist). Nothing here unpickles anything.
"""
from __future__ import annotations

import collections
import gzip
import io
import json
import pickle
import random
import struct
import tarfile
import tracemalloc
import zipfile
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import scan_pickle_deep

_CORPUS = Path(__file__).parent / "corpus" / "v0.3" / "pickle"
_OS_SYSTEM = (_CORPUS / "research" / "01_raw_os_system.pkl").read_bytes()

# The protocol 0 canary of test_pickle_deep_formats.py: GLOBAL
# wp_qa_canary.marker, then REDUCE over a one-string tuple.
_CANARY_ARG = b"WP-QA-CANARY"
_P0_GLOBAL = (b"cwp_qa_canary\nmarker\n"
              b"(S'" + _CANARY_ARG + b"'\n"
              b"tR.")

_CAP = 256 * 1024          # the member cap for these tests
_UNDER = 200 * 1024        # a member under it, larger than the sniff prefix
_BENIGN_PKL = pickle.dumps({"weights": [0.5] * 4, "step": 3}, protocol=2)


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", _CAP)


def _zeros(n: int) -> bytes:
    return b"\x00" * n


def _seeded(n: int, seed: int = 7) -> bytes:
    """Bytes that look like float tensor data, the same on every run."""
    rng = random.Random(seed)
    return b"".join(struct.pack("<f", rng.gauss(0.0, 0.02)) for _ in range(n // 4))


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


_PACK = {"zip": _zip, "tar": _tar}


def _write(tmp_path, name: str, data: bytes) -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _rules(report):
    return sorted(f.rule_id for f in report.findings)


def _high_at(report):
    return {(f.rule_id, f.location.split(":", 1)[0])
            for f in report.findings if f.severity == "HIGH"}


def _many(n: int):
    """A benign data.pkl and n empty members: n + 1 entries."""
    return [("archive/data.pkl", _BENIGN_PKL)] + [(f"d/{i}", b"") for i in range(n)]


# ─── B1: the member count is capped before the readers keep records ──────

@pytest.mark.parametrize("container", ["zip", "tar"])
def test_archive_over_the_member_count_cap_is_high(tmp_path, monkeypatch, container):
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 50, raising=False)
    p = _write(tmp_path, f"many.{container}", _PACK[container](_many(60)))
    report = scan_pickle_deep(p)
    assert ("pickle.archive_too_many_members", "") in _high_at(report), _rules(report)


def test_zip_entries_are_counted_before_zipfile_reads_them(tmp_path, monkeypatch):
    """zipfile is never constructed for a zip over the cap, so its records of
    the entries are never made."""
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 50, raising=False)
    p = _write(tmp_path, "many.zip", _zip(_many(60)))

    class NotConstructed(zipfile.ZipFile):
        def __init__(self, *a, **k):
            raise AssertionError("zipfile.ZipFile was constructed for a zip over the cap")

    monkeypatch.setattr(zipfile, "ZipFile", NotConstructed)
    report = scan_pickle_deep(p)
    assert _rules(report) == ["pickle.archive_too_many_members"]


def test_zip_entries_are_counted_from_the_directory_not_the_end_record(tmp_path, monkeypatch):
    """zipfile walks the central directory by its size and ignores the entry
    count in the end record, so a count of 1 there must not pass 61 entries."""
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 50, raising=False)
    data = bytearray(_zip(_many(60)))
    eocd = len(data) - 22
    assert data[eocd:eocd + 4] == b"PK\x05\x06"
    data[eocd + 8:eocd + 12] = struct.pack("<HH", 1, 1)
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as zf:
        assert len(zf.infolist()) == 61, "precondition: zipfile still lists every entry"
    report = scan_pickle_deep(_write(tmp_path, "lying.zip", bytes(data)))
    assert _rules(report) == ["pickle.archive_too_many_members"]


@pytest.fixture(scope="module")
def _zip64_entries():
    n = 65_600
    data = _zip(_many(n))
    assert b"PK\x06\x06" in data[-200:], "precondition: a ZIP64 end record"
    return n, data


@pytest.mark.parametrize("prepended", [False, True])
@pytest.mark.parametrize("zip64", [False, True])
def test_zip_directory_is_found_where_zipfile_finds_it(
        tmp_path, monkeypatch, _zip64_entries, zip64, prepended):
    """With and without a ZIP64 end record, and with bytes before the zip,
    which zipfile accepts (here another zip, so the file still opens with
    zip magic and zipfile reads the second one's directory). Python
    versions disagree on where they report the ZIP64 end record. Under the
    cap the archive must be clean, which shows the directory was walked
    where zipfile walks it (a walk that does not parse is
    decompress_failed). Over it, the count must be HIGH."""
    n, data = _zip64_entries if zip64 else (60, _zip(_many(60)))
    if prepended:
        data = _zip([("pad.txt", b"x" * 1000)]) + data
    p = _write(tmp_path, "z.zip", data)
    with zipfile.ZipFile(p) as zf:
        assert len(zf.infolist()) == n + 1, "precondition: zipfile reads it"
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", n + 1, raising=False)
    report = scan_pickle_deep(p)
    assert report.findings == [], _rules(report)
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", n, raising=False)
    assert _rules(scan_pickle_deep(p)) == ["pickle.archive_too_many_members"]


def test_zip_whose_central_directory_does_not_parse_is_decompress_failed(tmp_path):
    data = bytearray(_zip(_many(3)))
    cd = data.find(b"PK\x01\x02")
    data[cd + 46 + len(b"archive/data.pkl")] ^= 0xFF   # the second header's magic
    report = scan_pickle_deep(_write(tmp_path, "badcd.zip", bytes(data)))
    assert _rules(report) == ["pickle.decompress_failed.zip"]


def test_zip_whose_central_directory_is_over_its_cap_is_high(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_ZIP_DIRECTORY_BYTES", 400, raising=False)
    p = _write(tmp_path, "names.zip", _zip(_many(10)))
    report = scan_pickle_deep(p)
    assert _rules(report) == ["pickle.archive_directory_over_cap"]


def test_guard_archive_at_the_member_count_cap_is_scanned(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 50, raising=False)
    for container in ("zip", "tar"):
        report = scan_pickle_deep(_write(tmp_path, f"at-cap.{container}",
                                         _PACK[container](_many(49))))
        assert report.findings == [], (container, _rules(report))
        assert report.pickle_streams_scanned == 1


def test_tar_members_before_the_cap_are_scanned_and_the_cap_is_reported(tmp_path, monkeypatch):
    """A tar is read header by header, so the members before the cap have
    been scanned when the cap is reached, and their findings stand."""
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 50, raising=False)
    members = [("archive/data.pkl", _P0_GLOBAL)] + [(f"d/{i}", b"") for i in range(60)]
    report = scan_pickle_deep(_write(tmp_path, "early.tar", _tar(members)))
    assert {"pickle.archive_too_many_members", "pickle.opcode.global_unsafe"} <= set(_rules(report))


def test_tar_headers_are_not_kept(tmp_path, monkeypatch):
    """tarfile keeps every header it reads in TarFile.members. The scan
    reads headers one at a time and does not let the list grow."""
    seen = []
    real_next = tarfile.TarFile.next

    def recording_next(self):
        member = real_next(self)
        seen.append(len(self.members))
        return member

    monkeypatch.setattr(tarfile.TarFile, "next", recording_next)
    report = scan_pickle_deep(_write(tmp_path, "many.tar", _tar(_many(200))))
    assert report.findings == [], _rules(report)
    assert seen and max(seen) <= 2, max(seen)


def test_7z_over_the_member_count_cap_is_not_extracted(tmp_path, monkeypatch):
    py7zr = pytest.importorskip("py7zr")
    p = tmp_path / "many.7z"
    with py7zr.SevenZipFile(p, "w") as archive:
        archive.writestr(_BENIGN_PKL, "archive/data.pkl")
        for i in range(8):
            archive.writestr(b"x", f"d/{i}")
    monkeypatch.setattr(_pd, "_MAX_ARCHIVE_MEMBERS", 5, raising=False)

    def no_extract(self, *a, **k):
        raise AssertionError("a 7z over the cap was extracted")

    monkeypatch.setattr(py7zr.SevenZipFile, "extractall", no_extract)
    report = scan_pickle_deep(p)
    assert _rules(report) == ["pickle.archive_too_many_members"]


def test_guard_7z_under_the_member_count_cap_is_scanned(tmp_path):
    py7zr = pytest.importorskip("py7zr")
    p = tmp_path / "few.7z"
    with py7zr.SevenZipFile(p, "w") as archive:
        archive.writestr(_BENIGN_PKL, "archive/data.pkl")
        archive.writestr(b"x", "d/0")
    report = scan_pickle_deep(p)
    assert report.findings == [], _rules(report)
    assert report.pickle_streams_scanned == 1


def test_layers_walked_is_bounded_and_counts_the_rest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(_pd, "_MAX_LAYERS_LISTED", 5, raising=False)
    members = _many(0) + [(f"notes/{i}.txt", b"text") for i in range(20)]
    p = _write(tmp_path, "notes.zip", _zip(members))
    report = scan_pickle_deep(p)
    assert report.findings == [], _rules(report)
    # "=zip", data.pkl and 20 notes: 22 layers, 5 listed.
    assert len(report.layers_walked) == 5
    assert report.n_layers_not_listed == 17
    assert json.loads(json.dumps(report.to_dict()))["n_layers_not_listed"] == 17
    assert cli.main(["pickle-deep", str(p)]) == 0
    out, _ = capsys.readouterr()
    assert "layers walked:   22 " in out and "(and 17 more, not listed)" in out


def test_guard_layers_walked_lists_everything_under_its_bound(tmp_path, capsys):
    p = _write(tmp_path, "small.zip", _zip(_many(2)))
    report = scan_pickle_deep(p)
    assert getattr(report, "n_layers_not_listed", 0) == 0
    assert len(report.layers_walked) == 4
    assert cli.main(["pickle-deep", str(p)]) == 0
    out, _ = capsys.readouterr()
    assert "not listed" not in out


# ─── S1: pickles after the first STOP decide whether a member is storage ──

@pytest.mark.parametrize("container", ["zip", "tar"])
def test_import_in_a_pickle_after_an_inert_one_over_the_cap_is_reported(
        tmp_path, small_cap, container):
    """torch's legacy tar layout: a count pickle, then a pickle per storage,
    in one `storages` member that pickle.load reads repeatedly."""
    storages = b"K\x01." + _P0_GLOBAL + _zeros(_CAP)
    packed = _PACK[container]([("pickle", _BENIGN_PKL), ("storages", storages)])
    report = scan_pickle_deep(_write(tmp_path, f"legacy.{container}", packed))
    where = f"/<{container}>/storages"
    assert ("pickle.opcode.global_unsafe", where) in _high_at(report), _rules(report)
    assert report.n_members_skipped_storage == 0


def test_allowed_import_after_an_inert_pickle_over_the_cap_is_parsed_whole(tmp_path, small_cap):
    """An import the allow-list accepts gives no finding of its own. The
    member is a pickle, not storage, and it is parsed to its end, so it is
    clean, as under the cap."""
    second = pickle.dumps(collections.OrderedDict(), protocol=2)
    assert b"collections" in second
    packed = _zip([("archive/data.pkl", _BENIGN_PKL),
                   ("archive/data/0", b"K\x01." + second + _zeros(_CAP))])
    report = scan_pickle_deep(_write(tmp_path, "allowed.zip", packed))
    assert _rules(report) == []
    assert "/<zip>/archive/data/0=pickle_p1" in report.layers_walked


def test_guard_inert_pickles_then_data_that_fails_are_clean(tmp_path, small_cap):
    """Several inert pickles, then bytes that fail before naming an import:
    a load of each runs nothing, so the member is clean, over the cap and
    under it. It opens with a pickle that reaches STOP, so it is counted as
    a pickle, as the same bytes under the sniff prefix are."""
    head = b"K\x01.K\x02.}."
    packed = _zip([("archive/data.pkl", _BENIGN_PKL),
                   ("archive/data/0", head + _zeros(_CAP)),
                   ("archive/data/1", head + _seeded(_CAP + 4096))])
    report = scan_pickle_deep(_write(tmp_path, "inert.zip", packed))
    assert report.findings == [], _rules(report)
    assert "/<zip>/archive/data/0=pickle_p1" in report.layers_walked
    assert "/<zip>/archive/data/1=pickle_p1" in report.layers_walked


# ─── S2: storage members are read to their end ───────────────────────────

def _storage_zip(storage: bytes, compression=zipfile.ZIP_STORED) -> bytes:
    return _zip([("archive/data.pkl", _BENIGN_PKL), ("archive/data/0", storage)],
                compression)


def _payload_offset(data: bytes, storage: bytes) -> int:
    off = data.find(storage[:64])
    assert off > 0
    return off


@pytest.mark.parametrize("where", [100, 150_000])
def test_bad_crc_in_a_storage_member_is_decompress_failed(tmp_path, where):
    """`where` is inside the 64 KiB sniff prefix, then past it."""
    storage = _seeded(_UNDER)
    good = _storage_zip(storage)
    assert "/<zip>/archive/data/0=storage" in scan_pickle_deep(
        _write(tmp_path, "good.zip", good)).layers_walked, "precondition: storage"
    bad = bytearray(good)
    bad[_payload_offset(good, storage) + where] ^= 0xFF
    report = scan_pickle_deep(_write(tmp_path, "bad.zip", bytes(bad)))
    assert _rules(report) == ["pickle.decompress_failed.zip"], _rules(report)


def test_corrupt_deflate_stream_inside_a_storage_member_is_decompress_failed(tmp_path):
    storage = _seeded(_UNDER)
    good = _storage_zip(storage, zipfile.ZIP_DEFLATED)
    assert scan_pickle_deep(_write(tmp_path, "good.zip", good)).n_members_skipped_storage == 1
    name = good.find(b"archive/data/0")
    lfh = good.rfind(b"PK\x03\x04", 0, name)
    n_name, n_extra = struct.unpack("<HH", good[lfh + 26:lfh + 30])
    start = lfh + 30 + n_name + n_extra
    bad = bytearray(good)
    for k in range(120_000, 120_064):
        bad[start + k] ^= 0x55
    report = scan_pickle_deep(_write(tmp_path, "bad.zip", bytes(bad)))
    assert _rules(report) == ["pickle.decompress_failed.zip"], _rules(report)


def test_bad_crc_in_a_member_settled_by_the_streaming_parse_is_decompress_failed(
        tmp_path, small_cap):
    """The streaming parse used to seek the member back to its start, and
    zipfile stops checking a stored member's CRC-32 once it is seeked."""
    storage = b"}." + _seeded(_CAP + 4096)
    good = _storage_zip(storage)
    assert scan_pickle_deep(_write(tmp_path, "good.zip", good)).findings == []
    bad = bytearray(good)
    bad[_payload_offset(good, storage) + 200_000] ^= 0xFF
    report = scan_pickle_deep(_write(tmp_path, "bad.zip", bytes(bad)))
    assert _rules(report) == ["pickle.decompress_failed.zip"], _rules(report)


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_guard_undamaged_storage_is_still_clean(tmp_path, compression):
    report = scan_pickle_deep(_write(tmp_path, "good.zip",
                                     _storage_zip(_seeded(_UNDER), compression)))
    assert report.findings == [], _rules(report)
    assert report.n_members_skipped_storage == 1


# ─── S3: a raw pickle is held in memory once ─────────────────────────────

def test_raw_input_is_not_held_in_memory(tmp_path):
    """A raw pickle is parsed from the file as it is read, never held whole.
    (RawIOBase.readall used to hold it twice.) A long argument is skipped
    by a seek."""
    size = 16 * 1024 * 1024
    p = _write(tmp_path, "raw.pkl", pickle.dumps(b"\x00" * size, protocol=4))
    tracemalloc.start()
    try:
        report = scan_pickle_deep(p)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert report.findings == [] and report.detected_format == "pickle_p4"
    assert peak < 2 * 1024 * 1024, f"peak traced memory {peak} bytes for a {size}-byte file"


def test_read_all_returns_the_whole_file_after_a_partial_read(tmp_path):
    from weightprobe import _fs
    data = bytes(range(256)) * 1000
    p = _write(tmp_path, "f.bin", data)
    with _fs.open_binary(p) as fh:
        assert fh.read(10) == data[:10]
        assert _fs.read_all(fh) == data


def test_guard_raw_pickles_are_still_scanned():
    assert scan_pickle_deep(_CORPUS / "clean" / "01_dict.pkl").findings == []
    report = scan_pickle_deep(_CORPUS / "research" / "01_raw_os_system.pkl")
    assert "pickle.opcode.stack_global_unsafe" in _rules(report)


# ─── S4: STACK_GLOBAL with fewer than two items fails ────────────────────

@pytest.mark.parametrize("stream", [b"\x93.", b"K\x01\x93.", b"K\x01(\x93.", b"(K\x01\x93."])
def test_stack_global_without_two_items_above_the_mark_is_a_parse_failure(stream):
    probe = _pd._probe_pickle(stream)
    assert not probe.reached_stop
    assert not probe.named_import
    assert "underflow" in probe.error
    assert [f.rule_id for f in probe.findings] == ["pickle.opcode.parse_error"]


def test_member_opening_with_stack_global_then_stop_over_the_cap_is_storage(tmp_path, small_cap):
    """Bytes 93 2e opened the one random member in 15,000 that was HIGH."""
    packed = _zip([("archive/data.pkl", _BENIGN_PKL),
                   ("archive/data/0", b"\x93." + _seeded(_CAP + 4096))])
    report = scan_pickle_deep(_write(tmp_path, "93-2e.zip", packed))
    assert report.findings == [], _rules(report)
    assert report.n_members_skipped_storage == 1


def test_guard_stack_global_over_two_items_still_parses():
    probe = _pd._probe_pickle(b"K\x01K\x02\x93.")
    assert probe.reached_stop and not probe.error
    probe = _pd._probe_pickle(b"(K\x01K\x02\x93.")
    assert probe.reached_stop and not probe.error


def test_guard_whole_input_that_fails_at_stack_global_is_still_high(tmp_path):
    """Nothing analysed is never clean (now pickle.unrecognised_input)."""
    report = scan_pickle_deep(_write(tmp_path, "x.bin", b"\x93."))
    assert not report.is_clean
    assert all(f.severity == "HIGH" for f in report.findings), _rules(report)


# ─── N2: the streaming parse stops at its work budget ────────────────────

def test_scan_past_its_opcode_budget_is_high_without_parsing_on(
        tmp_path, small_cap, monkeypatch):
    """S3 of the fail-closed round: one budget of opcodes for the whole
    scan, over every member and view. Past it the scan stops, HIGH."""
    monkeypatch.setattr(_pd, "_MAX_SCAN_OPCODES", 4096)
    ops = [0]
    real = _pd._apply_stack_effect

    def counting(*args):
        ops[0] += 1
        return real(*args)

    monkeypatch.setattr(_pd, "_apply_stack_effect", counting)
    packed = _zip([("archive/data.pkl", _BENIGN_PKL), ("archive/data/0", b"N" * (_CAP + 1))])
    report = scan_pickle_deep(_write(tmp_path, "nones.zip", packed))
    assert [(f.rule_id, f.severity) for f in report.findings] == [
        ("pickle.scan_budget_exceeded", "HIGH")]
    assert ops[0] <= 4096, ops[0]


def test_guard_member_under_the_cap_past_the_budget_is_walked_whole(
        tmp_path, small_cap, monkeypatch):
    """The budget never hides an import: under the member cap, a member the
    streaming parse could not settle is read and walked whole."""
    monkeypatch.setattr(_pd, "_STREAM_PARSE_BUDGET", 4096, raising=False)
    member = b"N" * 70_000 + _P0_GLOBAL
    packed = _zip([("archive/data.pkl", _BENIGN_PKL), ("archive/data/0", member)])
    report = scan_pickle_deep(_write(tmp_path, "late.zip", packed))
    assert ("pickle.opcode.global_unsafe", "/<zip>/archive/data/0") in _high_at(report)


# ─── A tar that tarfile stops reading early ──────────────────────────────

def _second_header_offset(data: bytes, first_size: int) -> int:
    off = 512 + -(-first_size // 512) * 512
    return off


def test_tar_whose_second_header_does_not_parse_is_decompress_failed(tmp_path):
    """tarfile stops without an error at a bad checksum after the first
    header, so the members after it were never seen."""
    data = bytearray(_tar([("archive/data.pkl", _BENIGN_PKL),
                           ("archive/data/0", b"x" * 100),
                           ("archive/extra.pkl", _P0_GLOBAL)]))
    off = _second_header_offset(data, len(_BENIGN_PKL))
    assert data[off:off + 14] == b"archive/data/0", "precondition: the second header"
    data[off + 148] ^= 0x01
    report = scan_pickle_deep(_write(tmp_path, "badsum.tar", bytes(data)))
    assert "pickle.decompress_failed.tar" in _rules(report), _rules(report)


def test_tar_with_data_after_its_end_is_decompress_failed(tmp_path):
    data = _tar([("archive/data.pkl", _BENIGN_PKL)]) + _tar([("archive/extra.pkl", _P0_GLOBAL)])
    report = scan_pickle_deep(_write(tmp_path, "appended.tar", data))
    assert "pickle.decompress_failed.tar" in _rules(report), _rules(report)


def test_guard_tar_ending_in_zero_blocks_is_clean(tmp_path):
    data = _tar([("archive/data.pkl", _BENIGN_PKL), ("archive/data/0", b"x" * 100)])
    assert data[-1024:] == _zeros(1024)
    report = scan_pickle_deep(_write(tmp_path, "good.tar", data + _zeros(8192)))
    assert report.findings == [], _rules(report)
    report = scan_pickle_deep(_write(tmp_path, "good.tar.gz", gzip.compress(data, mtime=0)))
    assert report.findings == [], _rules(report)


# ─── Findings are capped per stream and per scan, and counted ────────────

_GLOBAL_POP = b"cwp_qa_canary\nmarker\n0"       # GLOBAL canary, then POP


def _repeats(n: int) -> bytes:
    """A protocol 0 stream of n unsafe GLOBALs, then NONE STOP."""
    return _GLOBAL_POP * n + b"N."


def test_findings_in_one_stream_are_capped_and_counted(tmp_path, capsys):
    p = _write(tmp_path, "repeats.pkl", _repeats(300))
    report = scan_pickle_deep(p)
    assert [f.rule_id for f in report.findings] == ["pickle.opcode.global_unsafe"] * 100
    assert report.n_findings == 300
    assert report.n_findings_not_listed == 200
    assert report.findings_not_listed == {"pickle.opcode.global_unsafe": 200}
    assert cli.main(["pickle-deep", str(p), "--json"]) == 1
    out = json.loads(capsys.readouterr()[0])
    assert (out["n_findings"], len(out["findings"]), out["n_findings_not_listed"]) == (300, 100, 200)
    assert cli.main(["pickle-deep", str(p)]) == 1
    text = capsys.readouterr()[0]
    assert "findings: 300 total (100 HIGH / 0 MEDIUM / 0 LOW listed)" in text
    assert "findings not listed: 200" in text and "pickle.opcode.global_unsafe 200" in text


def test_a_different_rule_after_the_cap_is_still_listed(tmp_path):
    """The first 150 findings are one rule. An INST, a STACK_GLOBAL and a
    parse error after them must each still be listed."""
    stream = (_GLOBAL_POP * 150
              + b"(S'x'\niwp_qa_canary\nmarker\n0"                      # INST, POP
              + b"\x8c\x0cwp_qa_canary\x8c\x06marker\x93" + b"0"          # STACK_GLOBAL, POP
              + b"\xff")                                               # not an opcode
    report = scan_pickle_deep(_write(tmp_path, "mixed.pkl", stream))
    listed = collections.Counter(f.rule_id for f in report.findings)
    assert listed == {"pickle.opcode.global_unsafe": 100,
                      "pickle.opcode.inst_obj_unsafe": 1,
                      "pickle.opcode.stack_global_unsafe": 1,
                      "pickle.opcode.parse_error": 1}, listed
    assert report.n_findings == 153
    assert report.findings_not_listed == {"pickle.opcode.global_unsafe": 50}


def test_findings_across_a_scan_are_capped_and_a_later_rule_is_listed(
        tmp_path, monkeypatch, small_cap):
    """Many members, one finding each, then a member of another kind."""
    monkeypatch.setattr(_pd, "_MAX_FINDINGS_PER_SCAN", 10, raising=False)
    members = [(f"m{i}.pkl", _repeats(1)) for i in range(30)]
    # A container over the cap: not scanned.
    members.append(("archive/data/0", gzip.compress(random.Random(3).randbytes(_CAP + 4096))))
    report = scan_pickle_deep(_write(tmp_path, "members.zip", _zip(members)))
    listed = collections.Counter(f.rule_id for f in report.findings)
    assert listed["pickle.opcode.global_unsafe"] == 10
    assert listed["pickle.archive_member_unscanned"] == 1
    assert report.n_findings == 31 + sum(
        n for r, n in listed.items() if r not in ("pickle.opcode.global_unsafe",
                                                 "pickle.archive_member_unscanned"))
    assert report.findings_not_listed == {"pickle.opcode.global_unsafe": 20}


def test_memory_for_findings_does_not_grow_with_their_number(tmp_path):
    p = _write(tmp_path, "many.pkl", _repeats(100_000))
    tracemalloc.start()
    try:
        report = scan_pickle_deep(p)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert report.n_findings == 100_000
    assert peak < 16 * 1024 * 1024, f"peak traced memory {peak} bytes"


def test_guard_exit_code_and_severity_are_those_without_the_cap(tmp_path, monkeypatch, capsys):
    p = _write(tmp_path, "repeats.pkl", _repeats(300))
    codes = []
    for cap in (100, 10**9):
        monkeypatch.setattr(_pd, "_MAX_FINDINGS_PER_STREAM", cap, raising=False)
        for severity in ("LOW", "MEDIUM", "HIGH"):
            codes.append(cli.main(["pickle-deep", str(p), "--severity", severity]))
        report = scan_pickle_deep(p)
        codes.append(({f.severity for f in report.findings}, report.n_findings, report.is_clean))
    capsys.readouterr()
    assert codes[:4] == codes[4:]


# What the corpus reported before the findings cap (rule id, location),
# from the tree before this round of fixes.
_CORPUS_FINDINGS = {
    "research/01_raw_os_system.pkl": [("pickle.opcode.stack_global_unsafe", ":opcode_pos=28")],
    "research/02_nullifai_7z_subprocess.pkl.7z": [
        ("pickle.opcode.stack_global_unsafe", "/<7z>/weights.pkl:opcode_pos=30")],
    "research/03_gzip_subprocess.pkl.gz": [
        ("pickle.opcode.stack_global_unsafe", "/<gzip>:opcode_pos=30")],
    "research/04_nested_tar_gz_os_system.tar.gz": [
        ("pickle.opcode.stack_global_unsafe", "/<gzip>/<tar>/weights.pkl:opcode_pos=28")],
    "research/05_xz_eval.pkl.xz": [("pickle.opcode.stack_global_unsafe", "/<xz>:opcode_pos=29")],
    "clean/01_dict.pkl": [],
    "clean/02_list_of_tuples.pkl": [],
    "clean/03_ordereddict.pkl": [],
}


@pytest.mark.parametrize("sample", sorted(_CORPUS_FINDINGS))
def test_guard_corpus_files_report_the_same_findings_as_before(sample, monkeypatch):
    """The same findings as before the cap, and the same with the caps
    lifted."""
    path = _CORPUS / sample
    capped = scan_pickle_deep(path)
    assert [(f.rule_id, f.location) for f in capped.findings] == _CORPUS_FINDINGS[sample]
    monkeypatch.setattr(_pd, "_MAX_FINDINGS_PER_STREAM", 10**9, raising=False)
    monkeypatch.setattr(_pd, "_MAX_FINDINGS_PER_SCAN", 10**9, raising=False)
    uncapped = scan_pickle_deep(path)
    assert [f.to_dict() for f in capped.findings] == [f.to_dict() for f in uncapped.findings]
    assert capped.n_findings == uncapped.n_findings == len(capped.findings)
    assert getattr(capped, "n_findings_not_listed", 0) == 0
