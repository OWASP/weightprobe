"""pickle-deep: the size cap applies per archive member, not per archive.

`_decompress_layer` compared the size of a whole layer with the 256 MiB
member cap. A zip in torch.save layout (archive/data.pkl beside storage
members archive/data/0, archive/data/1) of 270 MiB, with every member under
the cap, was HIGH `pickle.decompress_failed.zip` with nothing scanned, and a
240 MiB one was clean. Real pytorch_model.bin files are larger. For tar the
same check fired first, so `pickle.archive_member_unscanned` could never fire
for a tar member.

The maintainer's decision, pinned here:

* an archive read from disk has no total-size cap. Its members are read one
  at a time from the file, each under the member cap.
* a member over the cap that may be a pickle (by content, or by a name that
  says a loader unpickles it) is HIGH `pickle.archive_member_unscanned`.
* a member whose bytes are plainly not a pickle and not a container magic
  is tensor storage: it is skipped without being held in memory (it is read
  through, so the archive reader checks it) and counted in
  `n_members_skipped_storage`. The decision is made from the content, never
  from the name alone.
* layers that exist only in memory keep the 1 GiB stream cap.

The cap is lowered with monkeypatch so the archives stay small. Before the
fix that also lowered the layer check, which is what the failing runs show.
Flagged inputs come only from tests/corpus/v0.3/pickle and the builders of
test_pickle_deep_formats.py. Nothing here unpickles anything.
"""
from __future__ import annotations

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
_GZIP_SUBPROCESS = (_CORPUS / "research" / "03_gzip_subprocess.pkl.gz").read_bytes()

_CAP = 256 * 1024          # the member cap for these tests
_UNDER = 200 * 1024        # a member under it, larger than any sniff prefix
_BENIGN_PKL = pickle.dumps({"weights": [0.5] * 4, "step": 3}, protocol=2)


@pytest.fixture
def small_cap(monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", _CAP)


def _zeros(n: int) -> bytes:
    return b"\x00" * n


def _seeded(n: int, seed: int = 7) -> bytes:
    """Bytes that look like float tensor data: fixed seed, so the test is
    the same on every run."""
    rng = random.Random(seed)
    return b"".join(struct.pack("<f", rng.gauss(0.0, 0.02)) for _ in range(n // 4))


def _zip(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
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


def _high(report):
    return [f for f in report.findings if f.severity == "HIGH"]


def _rules(report):
    return sorted(f.rule_id for f in report.findings)


def _torch_layout(storage):
    return [("archive/data.pkl", _BENIGN_PKL),
            ("archive/data/0", storage),
            ("archive/data/1", storage)]


# ─── The defect: a total over the member cap blocked normal archives ──────

@pytest.mark.parametrize("container", ["zip", "tar"])
@pytest.mark.parametrize("storage", ["zeros", "seeded"])
def test_archive_over_the_cap_in_total_with_members_under_it_is_clean(
        tmp_path, small_cap, container, storage):
    data = (_zeros if storage == "zeros" else _seeded)(_UNDER)
    packed = _PACK[container](_torch_layout(data))
    assert len(packed) > _CAP, "the archive must be over the member cap in total"
    report = scan_pickle_deep(_write(tmp_path, f"model.{container}", packed))
    assert report.findings == [], _rules(report)
    assert report.pickle_streams_scanned == 1


@pytest.mark.parametrize("container", ["zip", "tar"])
def test_pickle_candidate_member_over_the_cap_is_parsed_whole(
        tmp_path, small_cap, container):
    """For tar the cap could not apply per member before: the layer check
    came first. A member over the cap that may be a pickle is parsed to its
    end as it is read, so the benign one is clean and the import in the
    other is named, as under the cap."""
    by_name = (_CORPUS / "clean" / "01_dict.pkl").read_bytes() + _zeros(_CAP)
    by_content = _OS_SYSTEM + _zeros(_CAP)
    packed = _PACK[container]([("archive/data.pkl", by_name),
                               ("archive/data/0", by_content)])
    report = scan_pickle_deep(_write(tmp_path, f"over.{container}", packed))
    at = sorted((f.rule_id, f.location.split(":", 1)[0]) for f in _high(report))
    assert at == [("pickle.opcode.stack_global_unsafe", f"/<{container}>/archive/data/0")], at
    assert not any(r.startswith("pickle.decompress_failed") for r in _rules(report))


@pytest.mark.parametrize("container", ["zip", "tar"])
@pytest.mark.parametrize("storage", ["zeros", "seeded"])
def test_storage_member_over_the_cap_is_skipped_and_counted(
        tmp_path, small_cap, container, storage):
    data = (_zeros if storage == "zeros" else _seeded)(_CAP + 1)
    packed = _PACK[container]([("archive/data.pkl", _BENIGN_PKL),
                               ("archive/data/0", data)])
    report = scan_pickle_deep(_write(tmp_path, f"big.{container}", packed))
    assert report.findings == [], _rules(report)
    assert report.n_members_skipped_storage == 1
    assert f"/<{container}>/archive/data/0=storage" in report.layers_walked


@pytest.mark.parametrize("container", ["zip", "tar"])
def test_storage_is_decided_by_content_not_by_name(tmp_path, small_cap, container):
    """A member named like tensor storage, holding a pickle that imports
    os.system, is scanned, under the cap and over it."""
    packed = _PACK[container]([
        ("archive/data.pkl", _BENIGN_PKL),
        ("archive/data/0", _OS_SYSTEM + _zeros(_UNDER)),      # under the cap
        ("archive/data/1", _OS_SYSTEM + _zeros(_CAP)),        # over it
    ])
    report = scan_pickle_deep(_write(tmp_path, f"named.{container}", packed))
    rules_at = {(f.rule_id, f.location.split(":", 1)[0]) for f in _high(report)}
    assert ("pickle.opcode.stack_global_unsafe", f"/<{container}>/archive/data/0") in rules_at
    assert ("pickle.opcode.stack_global_unsafe", f"/<{container}>/archive/data/1") in rules_at
    assert report.n_members_skipped_storage == 0


def test_member_whose_opening_reads_past_the_sniff_is_settled_by_its_content(tmp_path, small_cap):
    """BINUNICODE with a length past the sniff prefix: the first bytes alone
    cannot say it is not a pickle. The member is then parsed in order from
    its start, keeping nothing and skipping a long argument: a length past
    the end of the member fails as it would in the unpickler (storage,
    under the cap or over it), and an import after the argument is found.
    A STOP that returns a value with nothing imported before it, followed
    by bytes that fail to parse before naming an import, runs nothing (a
    pickle with no finding)."""
    past_end = b"X" + struct.pack("<I", 0x7FFFFFF0)
    skip = 2 * 1024 * 1024
    assert skip > _pd._LARGE_ARG
    fits = b"X" + struct.pack("<I", skip) + _zeros(skip)
    packed = _zip([("archive/data.pkl", _BENIGN_PKL),
                   ("archive/data/0", past_end + _zeros(_UNDER)),
                   ("archive/data/1", past_end + _zeros(_CAP)),
                   ("archive/data/2", fits + _zeros(16)),
                   ("archive/data/3", fits + _OS_SYSTEM),
                   # A complete pickle that imports nothing, then more bytes:
                   # pickle.load stops at the STOP and runs nothing.
                   ("archive/data/4", b"}." + _zeros(_CAP))])
    report = scan_pickle_deep(_write(tmp_path, "opening.zip", packed))
    assert [(f.rule_id, f.location.split(":", 1)[0]) for f in report.findings] == [
        ("pickle.opcode.stack_global_unsafe", "/<zip>/archive/data/3")]
    for member in ("0", "1", "2"):
        assert f"/<zip>/archive/data/{member}=storage" in report.layers_walked
    assert "/<zip>/archive/data/4=pickle_p1" in report.layers_walked
    assert report.n_members_skipped_storage == 3


def test_member_under_the_cap_that_the_streaming_parse_does_not_clear_is_walked(
        tmp_path, monkeypatch):
    """Under the cap, a member the streaming parse cannot clear is read and
    walked as before, so its import is reported as a finding."""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 4 * 1024 * 1024)
    skip = 2 * 1024 * 1024
    member = b"X" + struct.pack("<I", skip) + _zeros(skip) + _OS_SYSTEM
    packed = _zip([("archive/data.pkl", _BENIGN_PKL), ("archive/data/0", member)])
    report = scan_pickle_deep(_write(tmp_path, "walked.zip", packed))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"]
    assert hits and hits[0].location.startswith("/<zip>/archive/data/0:"), _rules(report)
    assert report.n_members_skipped_storage == 0


def test_over_cap_member_whose_parse_needs_more_than_the_cap_is_parsed_to_its_end(
        tmp_path, small_cap):
    """A member that keeps parsing as opcodes past the cap's worth of bytes
    is parsed to its end (bounded by the scan's opcode budget), so an import
    at its end is found, and NONE after NONE with no STOP runs nothing."""
    packed = _zip([("archive/data.pkl", _BENIGN_PKL),
                   ("archive/data/0", b"N" * (_CAP + 1)),
                   ("archive/data/1", b"N" * (_CAP + 1) + _OS_SYSTEM)])
    report = scan_pickle_deep(_write(tmp_path, "nones.zip", packed))
    assert [(f.rule_id, f.location.split(":", 1)[0]) for f in report.findings] == [
        ("pickle.opcode.stack_global_unsafe", "/<zip>/archive/data/1")]
    assert "/<zip>/archive/data/0=storage" in report.layers_walked


def test_container_member_over_the_cap_is_unscanned(tmp_path, small_cap):
    packed = _zip([("archive/data.pkl", _BENIGN_PKL),
                   ("archive/extra", _GZIP_SUBPROCESS + _zeros(_CAP))])
    report = scan_pickle_deep(_write(tmp_path, "nested.zip", packed))
    assert [(f.rule_id, f.location) for f in _high(report)] == [
        ("pickle.archive_member_unscanned", "/<zip>/archive/extra")]


def test_archive_holding_only_storage_is_still_not_clean(tmp_path, small_cap):
    """Skipped storage is not a scanned pickle: nothing analysed stays HIGH."""
    packed = _zip([("archive/data/0", _zeros(_CAP + 1))])
    report = scan_pickle_deep(_write(tmp_path, "storage-only.zip", packed))
    assert _rules(report) == ["pickle.archive_no_pickle"]
    assert report.n_members_skipped_storage == 1


# ─── Layers that exist only in memory ─────────────────────────────────────

def test_zip_inside_gzip_over_the_cap_with_members_under_it_is_clean(tmp_path, small_cap):
    packed = gzip.compress(_zip(_torch_layout(_seeded(_UNDER))), mtime=0)
    report = scan_pickle_deep(_write(tmp_path, "model.zip.gz", packed))
    assert report.findings == [], _rules(report)
    assert report.pickle_streams_scanned == 1


def test_guard_in_memory_layer_keeps_the_stream_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MAX_STREAM_BYTES", 64 * 1024, raising=False)
    packed = gzip.compress(_zip(_torch_layout(_zeros(_UNDER))), mtime=0)
    report = scan_pickle_deep(_write(tmp_path, "model.zip.gz", packed))
    assert _rules(report) == ["pickle.stream_over_cap"]


def test_guard_malicious_member_beside_storage_is_still_flagged(tmp_path, small_cap):
    packed = _zip([("archive/data.pkl", _OS_SYSTEM),
                   ("archive/data/0", _zeros(_CAP + 1))])
    report = scan_pickle_deep(_write(tmp_path, "bad.zip", packed))
    assert "pickle.opcode.stack_global_unsafe" in _rules(report)


def test_guard_corpus_7z_is_still_flagged():
    report = scan_pickle_deep(_CORPUS / "research" / "02_nullifai_7z_subprocess.pkl.7z")
    assert "pickle.opcode.stack_global_unsafe" in _rules(report)


# ─── Memory does not grow with the archive ────────────────────────────────

@pytest.mark.parametrize("container", ["zip", "tar"])
def test_on_disk_archive_is_not_loaded_whole(tmp_path, container):
    """24 MiB of storage on disk. Before the fix the whole file was read into
    memory and every member was held in a list until the walk."""
    packed = _PACK[container](_torch_layout(_zeros(12 * 1024 * 1024)))
    p = _write(tmp_path, f"model.{container}", packed)
    del packed
    tracemalloc.start()
    try:
        report = scan_pickle_deep(p)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 6 * 1024 * 1024, f"peak traced memory {peak} bytes"
    assert report.findings == [], _rules(report)
    assert report.n_members_skipped_storage == 2


# ─── The report counts what it skipped ────────────────────────────────────

def test_skipped_storage_is_in_json_and_text_output(tmp_path, capsys, small_cap):
    p = _write(tmp_path, "model.zip", _zip(_torch_layout(_zeros(_CAP + 1))))
    rc = cli.main(["pickle-deep", str(p), "--json"])
    out, _ = capsys.readouterr()
    assert rc == 0
    assert json.loads(out)["n_members_skipped_storage"] == 2
    rc = cli.main(["pickle-deep", str(p)])
    out, _ = capsys.readouterr()
    assert rc == 0
    assert "storage members skipped: 2" in out


# ─── The leading-pickle check of a tar read from disk ─────────────────────

def _lead_findings(lead: bytes):
    scan = _pd._Scan()
    _pd._pickle_view(io.BytesIO(lead), len(lead), lead[:_pd._SNIFF_BYTES], "",
                     scan, whole=True, member="", lead=True)
    return [(f.rule_id, f.location.split(":", 1)[0]) for f in scan.findings]


def test_tar_lead_on_disk_is_parsed_past_the_cap(monkeypatch):
    """Unit: the leading-pickle parse of a container on disk reads the file
    in order, with no clamp at the member cap, so an import past the cap's
    worth of bytes is still named."""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 4096)
    lead = b"X" + struct.pack("<I", 10_000) + _zeros(10_000) + b"0" + _OS_SYSTEM
    assert ("pickle.opcode.stack_global_unsafe", "<leading pickle>") in _lead_findings(lead)


def test_guard_tar_lead_whose_length_is_past_the_end_of_the_file_is_not_flagged(monkeypatch):
    """A length field larger than the whole file fails as it does in the
    unpickler, without reading anything."""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 4096)
    lead = b"X" + struct.pack("<I", 0x7FFFFFF0) + _zeros(20_000)
    assert _lead_findings(lead) == []



# ─── A read error on the file is "could not read", not a finding ─────────

@pytest.mark.skipif(not hasattr(__import__("os"), "readv"), reason="needs os.readv")
def test_read_error_partway_through_an_archive_is_could_not_read(tmp_path, monkeypatch):
    """The archive is read from disk as it is unpacked. An I/O error on the
    file is not a malformed archive, so it raises CouldNotRead (exit 2)
    rather than being caught as pickle.decompress_failed."""
    import errno
    import os

    from weightprobe.errors import CouldNotRead

    p = _write(tmp_path, "model.zip", _zip(_torch_layout(_zeros(_UNDER))))
    real = os.readv
    calls = {"n": 0}

    def failing(fd, buffers):
        calls["n"] += 1
        if calls["n"] > 2:
            raise OSError(errno.EIO, "Input/output error")
        return real(fd, buffers)

    monkeypatch.setattr(os, "readv", failing)
    with pytest.raises(CouldNotRead, match="Input/output error"):
        scan_pickle_deep(p)
    assert calls["n"] > 2, "the failing read was never reached"
