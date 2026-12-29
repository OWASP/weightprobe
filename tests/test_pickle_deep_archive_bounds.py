"""Archive member bounds in pickle-deep.

Defect 10 in the maintainer's audit of 0.5.0: `_decompress_layer` decided
whether a zip or tar member was too large to scan from the size the ARCHIVE
DECLARED, not from the bytes it actually read, and skipped an oversize member
with a bare `continue`. When every member was skipped the function returned
an empty list rather than None, so the caller's `pickle.decompress_failed`
branch never fired and `scan_pickle_deep` reported no findings at all.

A four-byte edit to a zip's central directory therefore turned a HIGH
malicious-pickle finding into a clean report, while the member's real bytes
still read back intact for a consuming loader.

Every payload here is inert: the only string argument in the pickle is a
harmless `echo` of a marker, and nothing in these tests unpickles anything.
"""
from __future__ import annotations

import gzip
import io
import random
import struct
import tarfile
import zipfile
from pathlib import Path

from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import _read_member, scan_pickle_deep

_CANARY = b"echo WEIGHTPROBE-TEST-CANARY"


def _malicious_pickle() -> bytes:
    """STACK_GLOBAL os.system + REDUCE over an inert echo string.

    Assembled from opcode bytes so no dangerous object is ever built.
    """
    return (
        b"\x80\x04"
        b"\x95" + struct.pack("<Q", 60)
        + b"\x8c\x02os"
        + b"\x8c\x06system"
        + b"\x93"
        + b"\x8c" + bytes([len(_CANARY)]) + _CANARY
        + b"\x85"
        + b"R"
        + b"."
    )


def _zip_bytes(payload: bytes, declared_size: int | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("data.pkl", payload)
    raw = bytearray(buf.getvalue())
    if declared_size is not None:
        idx = raw.rfind(b"PK\x01\x02")
        assert idx >= 0, "no central directory header to patch"
        struct.pack_into("<I", raw, idx + 24, declared_size)
    return bytes(raw)


def _tar_bytes(payload: bytes, declared_size: int | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("data.pkl")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    raw = bytearray(buf.getvalue())
    if declared_size is not None:
        # Member header: size is a 12-byte octal field at offset 124, and the
        # header checksum at offset 148 must be recomputed over it.
        struct.pack_into("12s", raw, 124, b"%011o\0" % declared_size)
        struct.pack_into("8s", raw, 148, b" " * 8)
        chk = sum(raw[:512])
        struct.pack_into("8s", raw, 148, b"%06o\0 " % chk)
    return bytes(raw)


def _high(report):
    return [f for f in report.findings if f.severity == "HIGH"]


def _rule_ids(report):
    return {f.rule_id for f in report.findings}


# ─── Controls: the scanner must be able to report the opposite ──────────────

def test_control_bare_pickle_is_flagged(tmp_path):
    p = tmp_path / "bare.pkl"
    p.write_bytes(_malicious_pickle())
    assert _high(scan_pickle_deep(p)), "the opcode scanner itself is not working"


def test_control_honest_zip_is_flagged(tmp_path):
    p = tmp_path / "honest.zip"
    p.write_bytes(_zip_bytes(_malicious_pickle()))
    report = scan_pickle_deep(p)
    assert _high(report), "the zip path is not working, later cases prove nothing"
    assert report.pickle_streams_scanned == 1


def test_control_honest_tar_is_flagged(tmp_path):
    p = tmp_path / "honest.tar"
    p.write_bytes(_tar_bytes(_malicious_pickle()))
    report = scan_pickle_deep(p)
    assert _high(report), "the tar path is not working, later cases prove nothing"
    assert report.pickle_streams_scanned == 1


# ─── The defect ────────────────────────────────────────────────────────────

def test_zip_with_a_forged_oversize_member_is_not_silently_clean(tmp_path):
    """A declared size above the cap must not hide the member."""
    p = tmp_path / "forged.zip"
    p.write_bytes(_zip_bytes(_malicious_pickle(), declared_size=300 * 1024 * 1024))
    report = scan_pickle_deep(p)
    assert report.findings, (
        "zip member skipped with no finding at all: a forged central-directory "
        "size turned a HIGH finding into a clean report"
    )
    assert _high(report), (
        f"expected a HIGH finding, got {[(f.severity, f.rule_id) for f in report.findings]}"
    )


def test_tar_with_a_forged_oversize_member_is_not_silently_clean(tmp_path):
    """Forging a tar size breaks tarfile itself, which must still block.

    Unlike zip, rewriting the octal size field leaves the archive
    unparseable, so the reader raises and nothing is scanned. That path emits
    `pickle.decompress_failed`, which was LOW until 0.5.0 and therefore sat
    below the CLI's default HIGH floor: an archive weightprobe could not read
    passed the gate.
    """
    p = tmp_path / "forged.tar"
    p.write_bytes(_tar_bytes(_malicious_pickle(), declared_size=300 * 1024 * 1024))
    report = scan_pickle_deep(p)
    assert report.findings, "tar member skipped with no finding at all"
    assert _high(report), (
        f"an unreadable archive must block at the default severity floor, got "
        f"{[(f.severity, f.rule_id) for f in report.findings]}"
    )


def test_the_forged_zip_member_is_scanned_on_its_real_bytes(tmp_path):
    """The declared size is a lie, so reading real bytes defeats it outright.

    Bounding on bytes actually read means the member is no longer skipped at
    all: it is scanned, and the malicious pickle inside it is caught, which is
    a better outcome than reporting it as unscanned.
    """
    p = tmp_path / "forged.zip"
    p.write_bytes(_zip_bytes(_malicious_pickle(), declared_size=300 * 1024 * 1024))
    report = scan_pickle_deep(p)
    assert report.pickle_streams_scanned == 1, (
        f"member still not scanned, layers={report.layers_walked}"
    )
    assert any(f.rule_id == "pickle.opcode.stack_global_unsafe"
               for f in report.findings), _rule_ids(report)


def test_read_member_reports_an_over_cap_member_instead_of_dropping_it(monkeypatch):
    """Unit: the reader bounds on real bytes and says when a member is over
    the cap. Before the cap applied per member, this could not be checked
    end to end: a layer check on the same cap rejected the whole archive
    first (see test_pickle_deep_member_cap.py). Since 0.5.0's fail-closed
    round, a member over the cap that may be a pickle is parsed whole as it
    is read, and only a container over the cap is left unscanned."""
    monkeypatch.setattr("weightprobe.pickle_deep._MAX_EXTRACTED_BYTES", 16)

    assert _read_member(lambda: io.BytesIO(b"x" * 8), "small.pkl") == (_pd._MEMBER, b"x" * 8, [])
    kind, (label, zip_body), findings = _read_member(lambda: io.BytesIO(b"x" * 64), "big.pkl")
    assert (kind, label, zip_body) == (_pd._PARSED, "pickle_malformed", None)
    assert [f.rule_id for f in findings] == ["pickle.opcode.parse_error"]
    gz = b"\x1f\x8b\x08" + b"\x00" * 61
    assert _read_member(lambda: io.BytesIO(gz), "big.gz") == (_pd._OVER_CAP, None, [])


def test_an_unscanned_member_becomes_a_high_finding(tmp_path, monkeypatch):
    """A container member over the cap must surface as a gate-blocking
    finding, with the member's name. (A member over the cap that may be a
    pickle is parsed whole, see test_over_cap_pickle_member_is_parsed_whole.)"""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 4096)

    p = tmp_path / "ordinary.zip"
    buf = io.BytesIO()
    noise = random.Random(5).randbytes(8192)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("config.json", b"{}")
        zf.writestr("data.pkl", b"N.")
        zf.writestr("pretend-oversize.pkl.gz", gzip.compress(_malicious_pickle() + noise))
    p.write_bytes(buf.getvalue())

    report = scan_pickle_deep(p)
    unscanned = [f for f in report.findings
                 if f.rule_id == "pickle.archive_member_unscanned"]
    assert unscanned, f"no unscanned-member finding, got {_rule_ids(report)}"
    assert "pretend-oversize.pkl.gz" in unscanned[0].location
    assert unscanned[0].severity == "HIGH", (
        "below HIGH it sits under the CLI's default floor and the gate passes"
    )


def test_over_cap_pickle_member_is_parsed_whole(tmp_path, monkeypatch):
    """A member over the cap that may be a pickle is parsed as it is read,
    to its end, so its import is named, as it is under the cap."""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 4096)
    p = tmp_path / "over.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("data.pkl", b"N.")
        zf.writestr("pretend-oversize.pkl", _malicious_pickle() + b"\0" * 8192)
    p.write_bytes(buf.getvalue())
    report = scan_pickle_deep(p)
    assert ("pickle.opcode.stack_global_unsafe", "/<zip>/pretend-oversize.pkl") in {
        (f.rule_id, f.location.split(":", 1)[0]) for f in report.findings}, _rule_ids(report)


# ─── Guards: the fix must not flag ordinary archives ───────────────────────

def test_guard_a_clean_zip_stays_clean(tmp_path):
    """An ordinary model zip: a benign pickle next to a config file. It used
    to hold only config.json, but a zip with no pickle stream in it gave
    nothing to scan, which is now HIGH pickle.archive_no_pickle (exit-code
    rule 1, see test_archive_with_no_pickle_stream_is_high_not_clean)."""
    import pickle
    p = tmp_path / "clean.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"weights": [1.0, 2.0]}, protocol=2))
        zf.writestr("config.json", b'{"model_type": "demo"}')
    p.write_bytes(buf.getvalue())
    report = scan_pickle_deep(p)
    assert not _high(report), (
        f"ordinary zip now flagged: {[(f.severity, f.rule_id) for f in report.findings]}"
    )


def test_an_empty_zip_is_high_not_clean(tmp_path):
    """A zip with no members gave nothing to scan. Under the exit-code
    contract (nothing analysed is never clean) that is a HIGH finding. Before
    this it was read as an unknown format and reported with no finding."""
    p = tmp_path / "empty.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED):
        pass
    p.write_bytes(buf.getvalue())
    report = scan_pickle_deep(p)
    assert report.detected_format == "zip"
    assert [f.rule_id for f in _high(report)] == ["pickle.archive_empty"]
