"""pickle-deep: format detection, parse failures and the depth cap.

What these tests pin down, all of it found by QA against 0.5.0:

* Protocol 0 and 1 pickle streams have no header byte. 0.5.0 read most of
  them as "unknown" and scanned nothing, so a GLOBAL import in a protocol 0
  or 1 stream passed with exit 0, raw and under gzip.
* Input that is neither a recognised container nor a pickle stream was
  reported clean. Nothing was analysed, so it must not be.
* The depth cap finding was MEDIUM, under the default HIGH floor, so content
  nested below the cap passed the gate unscanned.
* A corrupt deflate stream raised zlib.error out of the scanner.
* The parse-error handler named pickletools.UnpicklingError, which does not
  exist, so every unparseable stream crashed with AttributeError.
* A missing or unreadable file ended in a traceback instead of exit 2.

Every flagged sample here is assembled from opcode bytes and imports a
fictional module (wp_qa_canary.marker) that is not on the allow-list. The
clean samples are pickle.dumps of benign built-in values. Nothing in this
file unpickles anything.
"""
from __future__ import annotations

import bz2
import gzip
import io
import json
import lzma
import os
import pickle
import struct
import tarfile
import zipfile

import pytest

from weightprobe import cli
from weightprobe import pickle_deep as _pd
from weightprobe.errors import CouldNotRead
from weightprobe.pickle_deep import detect_format, scan_pickle_deep

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0

# A benign value whose pickle needs no import at any protocol: no bytes, no
# set and no class instance, so protocols 0 and 1 emit no GLOBAL either.
_BENIGN = {"name": "wp-qa-benign", "values": [1, 2.5, "x", None, True, False],
           "pair": (1, "two"), "nested": {"k": [()]}}

_CANARY_ARG = b"WP-QA-CANARY"

# GLOBAL wp_qa_canary.marker, then REDUCE over a one-string tuple.
_P0_GLOBAL = (b"cwp_qa_canary\nmarker\n"
              b"(S'" + _CANARY_ARG + b"'\n"
              b"tR.")
_P1_GLOBAL = (b"cwp_qa_canary\nmarker\n"
              b"(U" + bytes([len(_CANARY_ARG)]) + _CANARY_ARG
              + b"tR.")
# INST wp_qa_canary.marker with one string argument (protocol 0).
_P0_INST = (b"(S'" + _CANARY_ARG + b"'\n"
            b"iwp_qa_canary\nmarker\n.")
# A protocol 2 header around the protocol 1 body: the 0.5.0 control.
_P2_GLOBAL = b"\x80\x02" + _P1_GLOBAL


def _stack_global_p4(module: bytes, name: bytes) -> bytes:
    body = (b"\x8c" + bytes([len(module)]) + module
            + b"\x8c" + bytes([len(name)]) + name
            + b"\x93"
            + b"\x8c" + bytes([len(_CANARY_ARG)]) + _CANARY_ARG
            + b"\x85R.")
    return b"\x80\x04\x95" + struct.pack("<Q", len(body)) + body


_P4_STACK_GLOBAL = _stack_global_p4(b"wp_qa_canary", b"marker")


def _gzip(data: bytes, layers: int = 1) -> bytes:
    for _ in range(layers):
        data = gzip.compress(data, mtime=0)
    return data


def _write(tmp_path, name: str, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _high(report):
    return [f for f in report.findings if f.severity == "HIGH"]


def _rules(report):
    return sorted(f.rule_id for f in report.findings)


def _cli(capsys, *argv: str):
    rc = cli.main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


# ─── Clean streams at every protocol ───────────────────────────────────────

@pytest.mark.parametrize("protocol", range(0, 6))
@pytest.mark.parametrize("wrap", ["raw", "gzip"])
def test_benign_pickle_at_every_protocol_is_scanned_and_clean(tmp_path, capsys, protocol, wrap):
    """A benign value at protocols 0 to 5 is recognised as a pickle stream,
    scanned once, and reported clean with exit 0."""
    data = pickle.dumps(_BENIGN, protocol=protocol)
    if wrap == "gzip":
        data = _gzip(data)
    p = _write(tmp_path, f"benign-p{protocol}.{wrap}", data)
    report = scan_pickle_deep(p)
    assert report.pickle_streams_scanned == 1, report.to_dict()
    assert report.findings == [], report.to_dict()
    rc, out, _ = _cli(capsys, "pickle-deep", str(p))
    assert rc == 0, out


@pytest.mark.parametrize("protocol", [0, 1])
def test_protocol_0_and_1_are_detected_as_pickle(protocol):
    label = detect_format(pickle.dumps(_BENIGN, protocol=protocol))
    assert label == f"pickle_p{protocol}"


# ─── Imports at protocols 0 and 1, raw and gzip-wrapped ────────────────────

@pytest.mark.parametrize("sample_name, sample, rule", [
    ("p0-global", _P0_GLOBAL, "pickle.opcode.global_unsafe"),
    ("p1-global", _P1_GLOBAL, "pickle.opcode.global_unsafe"),
    ("p0-inst", _P0_INST, "pickle.opcode.inst_obj_unsafe"),
    ("p2-global", _P2_GLOBAL, "pickle.opcode.global_unsafe"),
    ("p4-stack-global", _P4_STACK_GLOBAL, "pickle.opcode.stack_global_unsafe"),
])
@pytest.mark.parametrize("wrap", ["raw", "gzip"])
def test_non_allow_listed_import_is_flagged_high_at_every_protocol(
        tmp_path, capsys, sample_name, sample, rule, wrap):
    data = _gzip(sample) if wrap == "gzip" else sample
    p = _write(tmp_path, f"{sample_name}.{wrap}", data)
    report = scan_pickle_deep(p)
    hits = [f for f in _high(report) if f.rule_id == rule]
    assert hits, f"{sample_name} {wrap}: not flagged, got {report.to_dict()}"
    assert "wp_qa_canary.marker" in hits[0].reason
    assert report.pickle_streams_scanned == 1
    rc, out, _ = _cli(capsys, "pickle-deep", str(p))
    assert rc == 1, out


def test_import_inside_bz2_xz_zip_and_tar_is_flagged(tmp_path):
    """The protocol 0 import is caught in every container, not only gzip."""
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.pkl", _P0_GLOBAL)
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode="w") as tf:
        info = tarfile.TarInfo("data.pkl")
        info.size = len(_P0_GLOBAL)
        tf.addfile(info, io.BytesIO(_P0_GLOBAL))
    for name, data in [("x.bz2", bz2.compress(_P0_GLOBAL)),
                       ("x.xz", lzma.compress(_P0_GLOBAL)),
                       ("x.zip", zbuf.getvalue()),
                       ("x.tar", tbuf.getvalue())]:
        report = scan_pickle_deep(_write(tmp_path, name, data))
        assert any(f.rule_id == "pickle.opcode.global_unsafe" for f in _high(report)), (
            name, report.to_dict())


# ─── Input that is neither a container nor a pickle ────────────────────────

@pytest.mark.parametrize("data", [
    b"plain text, not a pickle and not an archive\n",
    b"\x00\x01\x02\x03 binary that is no opcode stream",
    b"",
], ids=["text", "binary", "empty"])
@pytest.mark.parametrize("wrap", ["raw", "gzip"])
def test_unrecognised_input_is_high_not_clean(tmp_path, capsys, data, wrap):
    payload = _gzip(data) if wrap == "gzip" else data
    p = _write(tmp_path, f"not-a-pickle.{wrap}", payload)
    report = scan_pickle_deep(p)
    assert any(f.rule_id == "pickle.unrecognised_input" for f in _high(report)), (
        report.to_dict())
    assert not report.is_clean
    rc, out, _ = _cli(capsys, "pickle-deep", str(p))
    assert rc == 1, out
    assert "CLEAN" not in out


def test_truncated_protocol_0_stream_with_an_import_is_flagged(tmp_path):
    """No STOP, so the stream does not parse, but pickle.load would still
    run the import and the REDUCE before it reached the end. The scanner
    must report the import, not call the file unrecognised and move on."""
    truncated = _P0_GLOBAL[:-1]
    report = scan_pickle_deep(_write(tmp_path, "truncated-p0.pkl", truncated))
    rules = _rules(report)
    assert "pickle.opcode.global_unsafe" in rules, rules
    assert "pickle.opcode.parse_error" in rules, rules
    assert all(f.severity == "HIGH" for f in report.findings)


def test_truncated_protocol_0_member_in_a_zip_is_flagged(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("ok.pkl", pickle.dumps(_BENIGN, protocol=2))
        zf.writestr("payload.bin", _P0_GLOBAL[:-1])
    report = scan_pickle_deep(_write(tmp_path, "mixed.zip", buf.getvalue()))
    assert any(f.rule_id == "pickle.opcode.global_unsafe" for f in _high(report)), (
        report.to_dict())


def test_guard_non_pickle_members_of_an_archive_are_not_flagged(tmp_path):
    """Archives routinely hold members that are not pickles (tensor storage,
    a version file, JSON). They are classified and left alone."""
    import random
    noise = random.Random(1234).getrandbits(8 * 8192).to_bytes(8192, "little")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(_BENIGN, protocol=2))
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/data/0", noise)
        zf.writestr("config.json", b'{"model_type": "demo"}')
    report = scan_pickle_deep(_write(tmp_path, "torchlike.zip", buf.getvalue()))
    assert report.findings == [], report.to_dict()
    assert report.pickle_streams_scanned == 1


def test_tar_whose_header_is_also_a_pickle_is_flagged(tmp_path):
    """A tar header starts with the member name, so a name that is itself a
    short protocol 0 pickle makes a file that tarfile opens as an archive and
    pickle.load runs as a pickle. The leading pickle must be scanned too."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        info = tarfile.TarInfo(_P0_GLOBAL.decode("ascii"))
        body = b"inert member body"
        info.size = len(body)
        tf.addfile(info, io.BytesIO(body))
    data = buf.getvalue()
    assert data.startswith(_P0_GLOBAL), "the fixture is not a polyglot"
    assert detect_format(data) == "tar"
    report = scan_pickle_deep(_write(tmp_path, "polyglot.tar", data))
    assert any(f.rule_id == "pickle.opcode.global_unsafe" for f in _high(report)), (
        report.to_dict())


def test_guard_an_ordinary_tar_is_not_flagged_as_a_polyglot(tmp_path):
    """A tar member named data.pkl makes the header bytes parse as the
    opcodes DICT APPEND TUPLE APPEND STOP. That has no import, so it must
    not produce a finding."""
    buf = io.BytesIO()
    benign = pickle.dumps(_BENIGN, protocol=4)
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("data.pkl")
        info.size = len(benign)
        tf.addfile(info, io.BytesIO(benign))
    report = scan_pickle_deep(_write(tmp_path, "ordinary.tar", buf.getvalue()))
    assert report.findings == [], report.to_dict()


# ─── The depth cap ─────────────────────────────────────────────────────────

def test_content_below_the_depth_cap_blocks_the_default_gate(tmp_path, capsys):
    layers = _pd._MAX_DEPTH + 1
    p = _write(tmp_path, "deep.gz", _gzip(_P4_STACK_GLOBAL, layers))
    report = scan_pickle_deep(p)
    cap = [f for f in report.findings if f.rule_id == "pickle.recursion_cap"]
    assert cap, report.to_dict()
    assert cap[0].severity == "HIGH", "a MEDIUM sits under the default HIGH floor"
    assert str(_pd._MAX_DEPTH) in cap[0].reason
    rc, out, _ = _cli(capsys, "pickle-deep", str(p))
    assert rc == 1, out


def test_guard_benign_pickle_at_the_depth_cap_is_scanned_and_clean(tmp_path):
    p = _write(tmp_path, "at-cap.gz", _gzip(pickle.dumps(_BENIGN, 4), _pd._MAX_DEPTH))
    report = scan_pickle_deep(p)
    assert report.pickle_streams_scanned == 1
    assert report.findings == [], report.to_dict()


def test_guard_import_at_the_depth_cap_is_still_found(tmp_path):
    p = _write(tmp_path, "at-cap-bad.gz", _gzip(_P4_STACK_GLOBAL, _pd._MAX_DEPTH))
    report = scan_pickle_deep(p)
    assert _rules(report) == ["pickle.opcode.stack_global_unsafe"]


# ─── Corrupt compressed streams ────────────────────────────────────────────

def _corrupt_gzip() -> bytes:
    """A gzip header, then a deflate block of reserved type 3 (invalid)."""
    header = b"\x1f\x8b\x08\x00" + b"\x00" * 4 + b"\x00\xff"
    return header + b"\x07" + b"\xff" * 16


def _corrupt_zip_member() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.pkl", pickle.dumps(_BENIGN, protocol=4) * 4)
    raw = bytearray(buf.getvalue())
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    start = 30 + name_len + extra_len
    raw[start] = 0x07  # final block, reserved type 3
    return bytes(raw)


def _corrupt_bz2() -> bytes:
    good = bytearray(bz2.compress(pickle.dumps(_BENIGN, protocol=4)))
    for i in range(10, len(good) - 10):
        good[i] ^= 0x5A
    return bytes(good)


def _corrupt_xz() -> bytes:
    good = bytearray(lzma.compress(pickle.dumps(_BENIGN, protocol=4)))
    for i in range(16, len(good) - 16):
        good[i] ^= 0x5A
    return bytes(good)


@pytest.mark.parametrize("name, maker, fmt", [
    ("corrupt.gz", _corrupt_gzip, "gzip"),
    ("corrupt-member.zip", _corrupt_zip_member, "zip"),
    ("corrupt.bz2", _corrupt_bz2, "bzip2"),
    ("corrupt.xz", _corrupt_xz, "xz"),
    ("truncated.gz", lambda: _gzip(pickle.dumps(_BENIGN, 4))[:-12], "gzip"),
])
def test_corrupt_compressed_stream_is_a_decompress_failed_finding(tmp_path, capsys, name, maker, fmt):
    p = _write(tmp_path, name, maker())
    report = scan_pickle_deep(p)
    rule = f"pickle.decompress_failed.{fmt}"
    assert [f.severity for f in report.findings if f.rule_id == rule] == ["HIGH"], (
        report.to_dict())
    rc, out, _ = _cli(capsys, "pickle-deep", str(p), "--json")
    assert rc == 1
    doc = json.loads(out)
    assert rule in [f["rule_id"] for f in doc["findings"]]


# ─── Streams that do not parse ─────────────────────────────────────────────

@pytest.mark.parametrize("data", [
    b"\x80\x04\xff\xfe\xfd.",                          # bytes that are no opcodes
    b"\x80\x04\x8c\x40abc",                            # string cut short
    _P4_STACK_GLOBAL[:-2] + b"\xff\xfe.",              # import, then garbage
    pickle.dumps(_BENIGN, protocol=4)[:20],            # benign stream cut in half
], ids=["bad-opcodes", "truncated-string", "import-then-garbage", "cut-in-half"])
def test_unparseable_stream_is_a_high_parse_error(tmp_path, capsys, data):
    p = _write(tmp_path, "malformed.pkl", data)
    report = scan_pickle_deep(p)
    parse = [f for f in report.findings if f.rule_id == "pickle.opcode.parse_error"]
    assert [f.severity for f in parse] == ["HIGH"], report.to_dict()
    rc, out, _ = _cli(capsys, "pickle-deep", str(p), "--json")
    assert rc == 1
    assert "pickle.opcode.parse_error" in [f["rule_id"] for f in json.loads(out)["findings"]]


def test_parse_error_still_reports_the_import_before_it(tmp_path):
    p = _write(tmp_path, "m.pkl", _P4_STACK_GLOBAL[:-2] + b"\xff\xfe.")
    assert "pickle.opcode.stack_global_unsafe" in _rules(scan_pickle_deep(p))


# ─── Decompressed size cap on single-stream formats ────────────────────────

@pytest.mark.parametrize("fmt, compress", [
    ("gzip", lambda d: gzip.compress(d, mtime=0)),
    ("bzip2", bz2.compress),
    ("xz", lzma.compress),
])
def test_single_stream_output_is_bounded_by_the_cap(tmp_path, monkeypatch, fmt, compress):
    """gzip.decompress and friends have no output limit, so a small bomb
    could expand without bound. The layer is read up to the stream cap, and
    output past it is reported at HIGH with its own rule and wording: a
    single stream declares no member and no size."""
    monkeypatch.setattr(_pd, "_MAX_STREAM_BYTES", 4096, raising=False)
    data = compress(b"N" * 100_000)
    assert len(data) < 4096
    report = scan_pickle_deep(_write(tmp_path, "bomb", data))
    hits = [f for f in report.findings if f.rule_id == "pickle.stream_over_cap"]
    assert [f.severity for f in hits] == ["HIGH"], report.to_dict()
    assert "4096" in hits[0].reason
    assert "member" not in hits[0].reason.lower()
    assert not [f for f in report.findings if f.rule_id == "pickle.archive_member_unscanned"]


# ─── Unreadable input is exit 2, not a traceback ───────────────────────────

def test_missing_file_raises_could_not_read(tmp_path):
    with pytest.raises(CouldNotRead):
        scan_pickle_deep(tmp_path / "missing.pkl")


@pytest.mark.parametrize("kind", ["missing", "directory"])
@pytest.mark.parametrize("as_json", [False, True])
def test_cli_unreadable_input_is_exit_2(tmp_path, capsys, kind, as_json):
    target = tmp_path / "missing.pkl" if kind == "missing" else tmp_path
    argv = ["pickle-deep", str(target)] + (["--json"] if as_json else [])
    rc, out, err = _cli(capsys, *argv)
    assert rc == 2
    assert "Traceback" not in err
    if as_json:
        doc = json.loads(out)
        assert doc["error"]["type"] == "CouldNotRead", doc
        assert doc["exit_code"] == 2
    else:
        assert out == ""
        assert len(err.strip().splitlines()) == 1, err


@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs a non-root POSIX user")
def test_cli_unreadable_file_is_exit_2(tmp_path, capsys):
    p = _write(tmp_path, "locked.pkl", pickle.dumps(_BENIGN, 4))
    p.chmod(0)
    try:
        rc, out, err = _cli(capsys, "pickle-deep", str(p))
    finally:
        p.chmod(0o600)
    assert rc == 2
    assert "Traceback" not in err


def test_empty_tar_is_high_not_clean(tmp_path):
    """An empty tar is only zero blocks, with no ustar magic, so it is
    reported as unrecognised input. Either way it is not clean."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w"):
        pass
    report = scan_pickle_deep(_write(tmp_path, "empty.tar", buf.getvalue()))
    assert _high(report), report.to_dict()


def test_tar_holding_only_a_directory_is_high_not_clean(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("only-a-dir")
        info.type = tarfile.DIRTYPE
        tf.addfile(info)
    report = scan_pickle_deep(_write(tmp_path, "dir-only.tar", buf.getvalue()))
    assert report.detected_format == "tar"
    assert [f.rule_id for f in _high(report)] == ["pickle.archive_empty"], report.to_dict()


def test_help_states_the_depth_cap_and_size_cap(capsys):
    with pytest.raises(SystemExit):
        cli.main(["pickle-deep", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert f"nested deeper than {_pd._MAX_DEPTH}" in out
    assert f"{_pd._MAX_EXTRACTED_BYTES // (1024 * 1024)} MB" in out
    assert f"{_pd._MAX_STREAM_BYTES // (1024 * 1024)} MB" in out


@pytest.mark.parametrize("member_name", ["out.bin", "o.pkl", "data.pkl", "tuple.pkl"])
def test_guard_tar_member_names_that_parse_as_opcodes_are_not_flagged(tmp_path, member_name):
    """Ordinary names whose bytes happen to parse to STOP (OBJ, DICT, TUPLE)
    name nothing to import, so the leading-pickle check stays quiet."""
    buf = io.BytesIO()
    benign = pickle.dumps(_BENIGN, protocol=4)
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo(member_name)
        info.size = len(benign)
        tf.addfile(info, io.BytesIO(benign))
    report = scan_pickle_deep(_write(tmp_path, "names.tar", buf.getvalue()))
    assert report.findings == [], report.to_dict()


def test_probe_sees_a_stack_global_import_across_memo_stores():
    """A headerless, truncated STACK_GLOBAL stream (with the MEMOIZE that
    pickle writes between the two names) is recognised as naming an import."""
    body = (b"\x8c\x0cwp_qa_canary\x94\x8c\x06marker\x94\x93"
            b"\x8c\x0cWP-QA-CANARY\x85R")
    probe = _pd._probe_pickle(body)
    assert not probe.reached_stop
    assert probe.named_import


def test_probe_ignores_stack_global_over_non_names():
    probe = _pd._probe_pickle(b"K\x01K\x02\x93.")
    assert probe.reached_stop
    assert not probe.named_import


# ─── Review round: members that do not parse, differentials, stream cap ────
#
# Every sample is assembled from opcode bytes and imports only the fictional
# wp_qa_canary module. Nothing is unpickled.

# A fixed member time. writestr with a bare name stamps the current time into
# each local header, and at some seconds of the day (10:32:20 is one) the DOS
# time word holds 0x0A. Read as opcodes that newline ends the leading PERSID
# early, which made test_zip_whose_stored_text_parses_as_a_global_is_flagged
# fail in about 1% of runs. 1 January 2020 00:00:00 encodes as 0x0000, 0x5021.
_ZIP_TIME = (2020, 1, 1, 0, 0, 0)


def _zip(members) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        for name, data in members:
            zf.writestr(zipfile.ZipInfo(name, date_time=_ZIP_TIME), data)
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

# Headerless protocol 4 opcodes: both names are memoised, then fetched back
# with BINGET before STACK_GLOBAL (the shape pickle writes for a reused
# name), then REDUCE. No STOP, so it never parses to the end.
_BINGET_TRUNC = (b"\x8c\x0cwp_qa_canary\x94\x8c\x06marker\x94"
                 b"h\x00h\x01\x93\x8c\x01x\x85R")

# pickle.load accepts these argument spellings (int(s, 0), or the C
# unpickler's strtol and its stop at a NUL byte), and pickletools.genops
# rejects them, so a scan built on genops stopped before the GLOBAL.
_DIFFERENTIAL_PREFIXES = {
    "int-base0-hex": b"I0x1\n0",
    "int-nul-stop": b"I1\x00junk\n0",
    "long-base0-hex": b"L0x1L\n0",
    "float-nul-stop": b"F1.5\x00junk\n0",
    # Python 3.10's pickletools decodes STRING as ASCII. Later versions use
    # latin-1, so this one only differs on 3.10.
    "string-non-ascii": b"S'\xc3\xa9'\n0",
}


@pytest.mark.parametrize("container", ["zip", "tar"])
@pytest.mark.parametrize("member", ["archive/data.pkl", "payload.bin"])
def test_member_with_memo_fetched_stack_global_is_flagged(tmp_path, capsys, container, member):
    """The names reach STACK_GLOBAL through BINGET. The unpickler runs the
    import and the REDUCE before it fails at the missing STOP."""
    noise = bytes((i * 37 + 11) % 256 for i in range(4096))
    data = _PACK[container]([(member, _BINGET_TRUNC), ("archive/data/0", noise)])
    p = _write(tmp_path, f"binget.{container}", data)
    report = scan_pickle_deep(p)
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"]
    assert hits and "wp_qa_canary.marker" in hits[0].reason, report.to_dict()
    assert "pickle.opcode.parse_error" in _rules(report)
    rc, out, _ = _cli(capsys, "pickle-deep", str(p))
    assert rc == 1, out


@pytest.mark.parametrize("prefix_id", sorted(_DIFFERENTIAL_PREFIXES))
@pytest.mark.parametrize("where", ["raw", "zip-data.pkl", "zip-payload.bin", "tar-data.pkl"])
def test_argument_spelling_pickletools_rejects_does_not_hide_an_import(tmp_path, prefix_id, where):
    stream = _DIFFERENTIAL_PREFIXES[prefix_id] + _P0_GLOBAL
    if where == "raw":
        data = stream
    else:
        container, member = where.split("-", 1)
        data = _PACK[container]([(member, stream)])
    report = scan_pickle_deep(_write(tmp_path, f"diff-{where}", data))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.global_unsafe"]
    assert hits and "wp_qa_canary.marker" in hits[0].reason, report.to_dict()


@pytest.mark.parametrize("prefix_id", sorted(_DIFFERENTIAL_PREFIXES))
def test_guard_differential_spellings_with_no_import_stay_clean(tmp_path, prefix_id):
    """The same argument spellings in a stream that imports nothing parse to
    STOP and are clean, so the lenient readers do not invent findings."""
    stream = _DIFFERENTIAL_PREFIXES[prefix_id] + b"(lp0\nI1\naI2\na."
    report = scan_pickle_deep(_write(tmp_path, "benign-diff.pkl", stream))
    assert report.findings == [], report.to_dict()
    assert report.pickle_streams_scanned == 1


@pytest.mark.parametrize("container", ["zip", "tar"])
@pytest.mark.parametrize("member", ["data.pkl", "archive/data.pkl", "model.pickle"])
def test_pickle_named_member_that_does_not_parse_is_flagged(tmp_path, container, member):
    """A member named like a pickle is what a loader unpickles (torch.load
    reads archive/data.pkl). If it does not parse it has not been cleared,
    whatever the parse failure was."""
    data = _PACK[container]([
        ("archive/version", b"3\n"),
        (member, b"\x00\x01\x02 not an opcode stream"),
    ])
    report = scan_pickle_deep(_write(tmp_path, f"bad-member.{container}", data))
    parse = [f for f in _high(report) if f.rule_id == "pickle.opcode.parse_error"]
    assert parse and member in parse[0].location, report.to_dict()


def test_memoize_after_an_explicit_put_resolves_as_the_unpickler_does(tmp_path):
    """MEMOIZE stores at index len(memo), as pickle.load does, not at a
    separate counter. With the counter, BINPUT 1 followed by MEMOIZE made the
    scanner fetch an allow-listed module name where the unpickler fetches
    the fictional one, and the import was reported clean."""
    body = (b"\x8c\x0ctorch._utils" b"q\x01" b"0"        # memo[1] = torch._utils
            b"\x8c\x0cwp_qa_canary" b"\x94" b"0"         # MEMOIZE: memo[len(memo)] = memo[1]
            b"h\x01"                                     # BINGET 1 -> wp_qa_canary
            b"\x8c\x0f_rebuild_tensor" b"\x93"
            b"\x8c\x01x\x85R.")
    data = b"\x80\x04" + body
    report = scan_pickle_deep(_write(tmp_path, "memo.pkl", data))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"]
    assert hits and "wp_qa_canary._rebuild_tensor" in hits[0].reason, report.to_dict()


@pytest.mark.parametrize("container", ["zip", "tar", "tar.gz"])
def test_archive_with_no_pickle_stream_is_high_not_clean(tmp_path, capsys, container):
    members = [("README.txt", b"hello\n"), ("config.json", b"{}")]
    if container == "zip":
        data = _zip(members)
    else:
        data = _tar(members)
        if container == "tar.gz":
            data = _gzip(data)
    p = _write(tmp_path, f"text-only.{container}", data)
    report = scan_pickle_deep(p)
    assert report.pickle_streams_scanned == 0
    assert [f.rule_id for f in _high(report)] == ["pickle.archive_no_pickle"], report.to_dict()
    rc, out, _ = _cli(capsys, "pickle-deep", str(p))
    assert rc == 1, out
    assert "CLEAN" not in out


def test_zip_whose_only_member_is_an_empty_data_pkl_is_high(tmp_path):
    report = scan_pickle_deep(_write(tmp_path, "empty-member.zip", _zip([("data.pkl", b"")])))
    assert _high(report), report.to_dict()
    assert not report.is_clean


def test_guard_torch_like_zip_with_one_benign_data_pkl_is_clean(tmp_path):
    import random
    rng = random.Random(4321)
    members = [("archive/data.pkl", pickle.dumps(_BENIGN, protocol=2)),
               ("archive/version", b"3\n"),
               ("archive/byteorder", b"little"),
               ("archive/.data/serialization_id", b"1234567890123456789\n")]
    members += [(f"archive/data/{i}", rng.getrandbits(8 * 512).to_bytes(512, "little"))
                for i in range(300)]
    report = scan_pickle_deep(_write(tmp_path, "torchlike.zip", _zip(members)))
    assert report.findings == [], report.to_dict()
    assert report.pickle_streams_scanned == 1


def test_guard_npz_members_are_not_flagged(tmp_path):
    """An .npy member starts with byte 0x93, which is the STACK_GLOBAL
    opcode, over an empty stack: the unpickler fails before it imports."""
    # A header of the length it declares (118 bytes), as np.save writes it.
    # Round 6 reads .npy headers as np.load does, and one that runs into
    # the data does not parse (HIGH pickle.npy_header_unparsed).
    text = b"{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }".ljust(117) + b"\n"
    npy = b"\x93NUMPY\x01\x00v\x00" + text + b"\x00" * 16
    members = [("data.pkl", pickle.dumps(_BENIGN, protocol=4)),
               ("weights.npy", npy)]
    report = scan_pickle_deep(_write(tmp_path, "mixed.zip", _zip(members)))
    assert report.findings == [], report.to_dict()


def test_source_members_that_parse_as_an_import_are_flagged(tmp_path):
    """Python source starts with words like 'class' or 'import', which are
    the GLOBAL and INST opcodes. find_class imports the module before it
    looks at the name, and a module whose name is not an identifier is
    still a file name on sys.path, so such a member is no longer cleared
    (S1 of the fail-closed round). This is a known false positive for
    archives that carry source, such as TorchScript."""
    members = [("data.pkl", pickle.dumps(_BENIGN, protocol=4)),
               ("code/model.py", b"import torch\nclass Model:\n    pass\n"),
               ("code/util.py", b"class Helper:\n    x = 1\n")]
    report = scan_pickle_deep(_write(tmp_path, "mixed.zip", _zip(members)))
    at = {(f.rule_id, f.location) for f in _high(report)}
    assert ("pickle.opcode.inst_obj_unsafe", "/<zip>/code/model.py:opcode_pos=0") in at, at
    assert ("pickle.opcode.global_unsafe", "/<zip>/code/util.py:opcode_pos=0") in at, at


def test_tar_whose_header_is_a_pickle_without_stop_is_flagged(tmp_path):
    """The header continues with NUL padding after the name, which is not an
    opcode, but pickle.load has already run the import and the REDUCE."""
    data = _tar([(_P0_GLOBAL[:-1].decode("ascii"), b"inert member body")])
    assert data.startswith(_P0_GLOBAL[:-1])
    report = scan_pickle_deep(_write(tmp_path, "polyglot-nostop.tar", data))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.global_unsafe"]
    assert hits and "<leading pickle>" in hits[0].location, report.to_dict()


def test_stream_between_the_member_cap_and_the_stream_cap_is_scanned_and_clean(tmp_path, monkeypatch):
    """The member cap does not apply to the output of a gzip, bzip2 or xz
    layer. In 0.5.0 a benign gzipped pickle bigger than the member cap was
    clean, and it still is while it fits under the stream cap."""
    monkeypatch.setattr(_pd, "_MAX_EXTRACTED_BYTES", 4096)
    monkeypatch.setattr(_pd, "_MAX_STREAM_BYTES", 1 << 20, raising=False)
    benign = pickle.dumps(b"\x00" * 200_000, protocol=4)
    assert 4096 < len(benign) < (1 << 20)
    packed = _gzip(benign)
    assert len(packed) < 4096
    report = scan_pickle_deep(_write(tmp_path, "big.pkl.gz", packed))
    assert report.findings == [], report.to_dict()
    assert report.pickle_streams_scanned == 1


# ─── The scanner's model of the stack and memo is bounded ──────────────────

def _sbu(text: bytes) -> bytes:
    return b"\x8c" + bytes([len(text)]) + text


def test_model_keeps_the_top_of_a_stack_deeper_than_its_bound(tmp_path, monkeypatch):
    """Past the bound the model forgets the bottom of the stack, so a stream
    of a billion one-byte pushes cannot exhaust memory. Names pushed after
    that still resolve, to the right target."""
    monkeypatch.setattr(_pd, "_MODEL_STACK_LIMIT", 64)
    deep = b"N" * 1000
    bad = b"\x80\x04" + deep + _sbu(b"wp_qa_canary") + _sbu(b"marker") + b"\x93."
    ok = b"\x80\x04" + deep + _sbu(b"collections") + _sbu(b"OrderedDict") + b"\x93."
    bad_report = scan_pickle_deep(_write(tmp_path, "deep-bad.pkl", bad))
    assert "wp_qa_canary.marker" in " ".join(f.reason for f in _high(bad_report)), bad_report.to_dict()
    ok_report = scan_pickle_deep(_write(tmp_path, "deep-ok.pkl", ok))
    assert ok_report.findings == [], ok_report.to_dict()


def test_model_fails_closed_once_the_memo_is_past_its_bound(tmp_path, monkeypatch):
    """Past the bound new memo keys are not recorded. A name fetched from
    one is unknown to the scanner, so the STACK_GLOBAL is reported as
    unresolvable at HIGH rather than resolved or passed."""
    monkeypatch.setattr(_pd, "_MODEL_MEMO_LIMIT", 64)
    fill = b"N\x94" * 100
    body = (fill + _sbu(b"collections") + b"\x94"           # memo[100], not recorded
            + b"h\x64" + _sbu(b"OrderedDict") + b"\x93.")   # BINGET 100
    report = scan_pickle_deep(_write(tmp_path, "memo-full.pkl", b"\x80\x04" + body))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"]
    assert hits and "<unresolvable>" in hits[0].reason, report.to_dict()


def test_memo_key_a_later_memoize_could_overwrite_is_forgotten(tmp_path, monkeypatch):
    """A PUT can record a key above the memo's size. Once the memo is past
    its bound the scanner no longer knows len(memo), so a later MEMOIZE might
    overwrite that key in the unpickler. The scanner forgets the key rather
    than keep a value the unpickler may no longer have."""
    monkeypatch.setattr(_pd, "_MODEL_MEMO_LIMIT", 64)
    body = (_sbu(b"collections") + b"q\xc8" + b"0"   # BINPUT 200, then POP
            + b"N\x94" * 100                           # fill past the bound
            + b"h\xc8" + _sbu(b"OrderedDict") + b"\x93.")
    report = scan_pickle_deep(_write(tmp_path, "memo-high-key.pkl", b"\x80\x04" + body))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"]
    assert hits and "<unresolvable>" in hits[0].reason, report.to_dict()


def test_guard_memo_keys_below_the_bound_stay_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(_pd, "_MODEL_MEMO_LIMIT", 64)
    body = (_sbu(b"collections") + b"\x94" + b"0"      # memo[0]
            + b"N\x94" * 100
            + b"h\x00" + _sbu(b"OrderedDict") + b"\x93.")
    report = scan_pickle_deep(_write(tmp_path, "memo-low-key.pkl", b"\x80\x04" + body))
    assert report.findings == [], report.to_dict()


# ─── Second review round: leading pickles and state the model forgot ───────

def test_zip_whose_stored_text_parses_as_a_global_is_flagged(tmp_path):
    """Read as opcodes, a zip starts with PERSID ('P' of 'PK'), which reads up
    to the first newline, here inside a stored text member. What follows can
    parse as a GLOBAL. A plain pickle.load stops at the PERSID, but an
    unpickler with a persistent_load (torch's own) reads on, and the pickle
    view of every container is walked (B5 of the fail-closed round), so the
    import in its leading pickle is reported."""
    data = _zip([("notes.txt", b"a\nclass\nfoo\n"),
                 ("data.pkl", pickle.dumps(_BENIGN, protocol=2))])
    report = scan_pickle_deep(_write(tmp_path, "text-first.zip", data))
    assert ("pickle.opcode.global_unsafe", "<leading pickle>") in {
        (f.rule_id, f.location.split(":", 1)[0]) for f in report.findings}, report.to_dict()
    assert report.pickle_streams_scanned == 1


def _mixed_zip(payload: bytes) -> bytes:
    """A benign data.pkl, so the archive has a scanned stream, next to a
    member whose name does not say pickle."""
    return _zip([("archive/data.pkl", pickle.dumps(_BENIGN, protocol=4)),
                 ("payload.bin", payload)])


def test_truncated_member_whose_names_came_from_a_forgotten_memo_is_flagged(tmp_path, monkeypatch):
    """Past its bound the model no longer records memo keys. A STACK_GLOBAL
    over names fetched from such keys may name an import, so a member that
    does not parse is scanned, not set aside as unknown."""
    monkeypatch.setattr(_pd, "_MODEL_MEMO_LIMIT", 64)
    payload = (b"N\x94" * 100                                  # memo 0..99
               + _sbu(b"wp_qa_canary") + b"\x94"               # memo[100]
               + _sbu(b"marker") + b"\x94"                     # memo[101]
               + b"h\x64h\x65\x93" + _sbu(b"x") + b"\x85R")    # no STOP
    report = scan_pickle_deep(_write(tmp_path, "memo-lost.zip", _mixed_zip(payload)))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"
            and "payload.bin" in f.location]
    assert hits and "<unresolvable>" in hits[0].reason, report.to_dict()


def test_truncated_member_whose_names_fell_off_the_model_stack_is_flagged(tmp_path, monkeypatch):
    """Past its bound the model forgets the bottom of the stack, mark
    included. POP_MARK then empties the model, while the unpickler still
    holds the two names under the mark, and STACK_GLOBAL imports them."""
    monkeypatch.setattr(_pd, "_MODEL_STACK_LIMIT", 64)
    payload = (_sbu(b"wp_qa_canary") + _sbu(b"marker")
               + b"(" + b"N" * 100 + b"1"                     # MARK, pushes, POP_MARK
               + b"\x93" + _sbu(b"x") + b"\x85R")             # no STOP
    report = scan_pickle_deep(_write(tmp_path, "stack-lost.zip", _mixed_zip(payload)))
    hits = [f for f in _high(report) if f.rule_id == "pickle.opcode.stack_global_unsafe"
            and "payload.bin" in f.location]
    assert hits and "<unresolvable>" in hits[0].reason, report.to_dict()


def test_guard_stack_global_on_an_empty_stack_names_nothing(tmp_path):
    """A STACK_GLOBAL with nothing under it fails in the unpickler before any
    import. An .npy member starts with that byte, so a member that does
    must stay unknown when the model has forgotten nothing. (A cut .npy
    header is HIGH since round 7, see test_pickle_deep_round7.py.)"""
    report = scan_pickle_deep(_write(tmp_path, "npy-like.zip", _mixed_zip(b"\x93NUMPZ\x01\x00")))
    assert report.findings == [], report.to_dict()
