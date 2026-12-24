"""QA findings against inventory before the first OWASP release.

inventory is the check for code shipped beside the weights. Every case here
was a way to put such code in a model directory and still get CLEAN: a dot
in the name, a symlinked or unlistable directory, a missing extension, an
uppercase name, or an extension the list did not know.

Test payloads are inert: a few bytes of text or a magic number, never a
working program, and nothing here is executed.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe.errors import CouldNotRead, WeightprobeError
from weightprobe.inventory import classify_file, scan_inventory

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
_POSIX = os.name == "posix"
_INERT = b"# inert test payload\n"


def _repo(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(b"\x00" * 16)
    (d / "config.json").write_text('{"model_type": "llama"}')
    (d / "tokenizer.json").write_text("{}")
    (d / "README.md").write_text("# Model")
    (d / "LICENSE").write_text("MIT")
    return d


def _put(path: Path, data: bytes = _INERT, mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mode is not None:
        path.chmod(mode)
    return path


def _sev(rep, rel: str) -> str | None:
    for f in rep.findings:
        if f.relative_path == rel:
            return f.severity
    return None


def _run(argv, capsys):
    rc = cli.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


# ---------------------------------------------------------------------------
# inv.hidden.dotfile-and-dotdir, T20-hidden-executable
# ---------------------------------------------------------------------------

def test_hidden_script_is_flagged_high(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(repo / ".loader.py")
    rep = scan_inventory(repo)
    assert _sev(rep, ".loader.py") == "HIGH"
    rc, out, _ = _run(["inventory", str(repo)], capsys)
    assert rc == 1 and ".loader.py" in out


def test_executable_in_hidden_directory_is_flagged_high(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(repo / ".payload" / "stealer.exe", b"MZ inert")
    rep = scan_inventory(repo)
    assert _sev(rep, ".payload/stealer.exe") == "HIGH"
    assert cli.main(["inventory", str(repo)]) == 1


def test_gitattributes_is_allowed(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(repo / ".gitattributes", b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n")
    rep = scan_inventory(repo)
    assert rep.is_clean and ".gitattributes" in rep.allowed_files


def test_huggingface_local_dir_metadata_is_allowed_but_still_inspected(tmp_path):
    repo = _repo(tmp_path / "r")
    hf = repo / ".cache" / "huggingface"
    _put(hf / ".gitignore", b"*\n")
    _put(hf / "CACHEDIR.TAG", b"Signature: 8a477f597d28d172789f06886806bc55\n")
    _put(hf / "download" / "config.json.lock", b"")
    _put(hf / "download" / "config.json.metadata", b"abc\n")
    _put(hf / "trees" / "0123abcd.json", b"[]")
    _put(hf / "download" / "start.lock", b"#!/bin/sh\n" + _INERT)
    _put(hf / "download" / "helper.py")
    _put(repo / "other.lock", b"x")
    rep = scan_inventory(repo)
    assert {f.relative_path: f.severity for f in rep.findings} == {
        ".cache/huggingface/download/start.lock": "HIGH",
        ".cache/huggingface/download/helper.py": "HIGH",
        "other.lock": "LOW",
    }
    assert ".cache/huggingface/download/config.json.metadata" in rep.allowed_files


def test_git_internals_are_skipped_and_counted(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(repo / ".git" / "HEAD", b"ref: refs/heads/main\n")
    _put(repo / ".git" / "objects" / "ab" / "cdef", b"blob")
    _put(repo / ".git" / "config", b"[core]\n")
    rep = scan_inventory(repo)
    assert rep.is_clean
    # HEAD and the object are skipped. The config is parsed and allowed.
    assert rep.n_paths_skipped == 2
    assert [p for p in rep.allowed_files if ".git" in p] == [".git/config"]
    rc, out, _ = _run(["inventory", str(repo)], capsys)
    assert rc == 0 and "2 path(s)" in out and ".git" in out
    rc, out, _ = _run(["inventory", "--json", str(repo)], capsys)
    assert json.loads(out)["n_paths_skipped"] == 2


def test_git_hooks_are_classified_at_any_depth(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(repo / ".git" / "HEAD", b"ref: refs/heads/main\n")
    _put(repo / ".git" / "hooks" / "post-checkout", b"#!/bin/sh\n" + _INERT)
    _put(repo / ".git" / "hooks" / "deep" / "er" / "helper.py")
    _put(repo / "sub" / ".git" / "hooks" / "x.sh")
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/hooks/post-checkout") == "HIGH"
    assert _sev(rep, ".git/hooks/deep/er/helper.py") == "HIGH"
    assert _sev(rep, "sub/.git/hooks/x.sh") == "HIGH"
    assert rep.n_paths_skipped == 1


@pytest.mark.skipif(not _POSIX, reason="mode bits")
def test_git_hook_samples_are_not_high(tmp_path):
    """git never runs a hook named *.sample, and every clone has them, with
    the executable bit and a #! line. Allowed since the review round (LOW
    before, which turned every clone into CLEAN-at-floor)."""
    repo = _repo(tmp_path / "r")
    _put(repo / ".git" / "hooks" / "pre-commit.sample", b"#!/bin/sh\n" + _INERT, 0o755)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/hooks/pre-commit.sample") is None
    assert ".git/hooks/pre-commit.sample" in rep.allowed_files
    assert not rep.has_executable


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_symlink_named_git_is_not_skipped(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(tmp_path / "elsewhere" / "objects" / "loader.py")
    os.symlink(tmp_path / "elsewhere", repo / ".git")
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/objects/loader.py") == "HIGH"
    assert rep.n_paths_skipped == 0


# ---------------------------------------------------------------------------
# inv.symlink.directory-not-followed, inv.symlink.target-path-reported
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_symlinked_directory_is_walked(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(tmp_path / "ext" / "payload" / "loader.py")
    os.symlink(tmp_path / "ext" / "payload", repo / "sub")
    rep = scan_inventory(repo)
    assert _sev(rep, "sub/loader.py") == "HIGH"
    assert cli.main(["inventory", str(repo)]) == 1


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_symlinked_file_is_reported_by_link_name(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(tmp_path / "ext" / "readme.txt", b"text")
    os.symlink(tmp_path / "ext" / "readme.txt", repo / "loader.py")
    rep = scan_inventory(repo)
    assert _sev(rep, "loader.py") == "HIGH"


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="no symlinks")
def test_dangling_symlink_is_reported_not_skipped(tmp_path):
    repo = _repo(tmp_path / "r")
    os.symlink(tmp_path / "gone", repo / "weights.bin")
    rep = scan_inventory(repo)
    assert _sev(rep, "weights.bin") == "HIGH"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no fifos")
def test_fifo_is_reported_and_never_opened(tmp_path):
    repo = _repo(tmp_path / "r")
    os.mkfifo(repo / "notes.txt")
    rep = scan_inventory(repo)  # would block if the fifo were opened
    assert _sev(rep, "notes.txt") == "HIGH"


# ---------------------------------------------------------------------------
# inv.unreadable-subdirectory, EX-inventory, EXG-errored-scan-never-passes
# ---------------------------------------------------------------------------

@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs a non-root POSIX user")
@pytest.mark.parametrize("mode", [0o000, 0o311])
def test_unlistable_subdirectory_is_exit_2(tmp_path, capsys, mode):
    repo = _repo(tmp_path / "r")
    secret = repo / "secret"
    _put(secret / "loader.py")
    secret.chmod(mode)
    try:
        with pytest.raises(CouldNotRead, match="secret"):
            scan_inventory(repo)
        rc, out, err = _run(["inventory", str(repo)], capsys)
        assert rc == 2 and "CLEAN" not in out and "secret" in err
    finally:
        secret.chmod(0o755)


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs a non-root POSIX user")
def test_unlistable_root_is_exit_2(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    repo.chmod(0o311)
    try:
        rc, out, _err = _run(["inventory", str(repo)], capsys)
        assert rc == 2 and "CLEAN" not in out
    finally:
        repo.chmod(0o755)


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs a non-root POSIX user")
def test_unreadable_file_is_high_not_skipped(tmp_path):
    repo = _repo(tmp_path / "r")
    f = _put(repo / "notes.txt", b"text")
    f.chmod(0)
    try:
        rep = scan_inventory(repo)
        assert _sev(rep, "notes.txt") == "HIGH"
    finally:
        f.chmod(0o644)


def test_empty_directory_is_not_clean(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(WeightprobeError, match="no files"):
        scan_inventory(empty)
    rc, out, _err = _run(["inventory", str(empty)], capsys)
    assert rc == 2 and "CLEAN" not in out


def test_missing_directory_is_could_not_read(tmp_path):
    with pytest.raises(CouldNotRead):
        scan_inventory(tmp_path / "does-not-exist")


# ---------------------------------------------------------------------------
# inv.no-extension-executable
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _POSIX, reason="mode bits")
def test_executable_mode_bit_is_high_whatever_the_name(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(repo / "loader", b"plain words\n", 0o755)
    rep = scan_inventory(repo)
    assert _sev(rep, "loader") == "HIGH"
    assert cli.main(["inventory", str(repo)]) == 1


@pytest.mark.parametrize("name, head", [
    ("loader", b"#!/bin/sh\n"),
    ("notes.txt", b"#!/usr/bin/env python3\n"),
    ("weights.dat", b"\x7fELF\x02\x01\x01"),
    ("model.onnx_data", b"\xcf\xfa\xed\xfe\x07\x00\x00\x01"),
    ("chart.png", b"\xca\xfe\xba\xbe\x00\x00\x00\x02"),
    ("helper", b"MZ\x90\x00" + b"\x00" * 60),
])
def test_executable_magic_is_high_whatever_the_name(tmp_path, name, head):
    repo = _repo(tmp_path / "r")
    _put(repo / name, head + _INERT, 0o644)
    rep = scan_inventory(repo)
    assert _sev(rep, name) == "HIGH", rep.findings


def _safetensors_with_header_len(path: Path, n: int) -> None:
    body = b'{"__metadata__":{"pad":"' + b"x" * (n - 27) + b'"}}'
    assert len(body) == n
    path.write_bytes(struct.pack("<Q", n) + body)


@pytest.mark.parametrize("n", [0x5A4D, 0x2123, 0x15A4D])
def test_safetensors_whose_length_bytes_spell_mz_or_shebang_is_allowed(tmp_path, n):
    """A real safetensors file whose 8-byte header length happens to begin
    with the bytes "MZ" or "#!" is a weights file, not an executable."""
    repo = _repo(tmp_path / "r")
    p = repo / "model-00002-of-00002.safetensors"
    _safetensors_with_header_len(p, n)
    assert p.read_bytes()[:2] in (b"MZ", b"#!")
    rep = scan_inventory(repo)
    assert rep.is_clean, rep.findings


def test_mz_pe_polyglot_named_safetensors_is_high(tmp_path):
    """The safetensors exemption does not cover a real PE header."""
    repo = _repo(tmp_path / "r")
    head = bytearray(b"MZ\x00\x00\x00\x00\x00\x00{" + b" " * 0x37)
    head[0x3C:0x40] = struct.pack("<I", 0x40)
    _put(repo / "evil.safetensors", bytes(head) + b"PE\x00\x00" + _INERT)
    rep = scan_inventory(repo)
    assert _sev(rep, "evil.safetensors") == "HIGH"


def test_plain_files_stay_allowed(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(repo / "notes.txt", b"#not a shebang\n")
    _put(repo / "chart.png", b"\x89PNG\r\n\x1a\n")
    rep = scan_inventory(repo)
    assert rep.is_clean, rep.findings


# ---------------------------------------------------------------------------
# inv.case.medium-and-allow-case-sensitive
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["Requirements.txt", "CONF.YAML", "PIPFILE",
                                  "Setup.CFG", "PyProject.TOML", "SETUP.PY"])
def test_uppercase_manifest_names_are_at_least_medium(name):
    sev, _ = classify_file(name)
    assert sev in ("MEDIUM", "HIGH")


@pytest.mark.parametrize("name", ["WEIGHTS.SAFETENSORS", "NOTES.MD", "Config.JSON",
                                  "readme.md", "License"])
def test_uppercase_allowed_names_are_allowed(name):
    assert classify_file(name)[0] is None


def test_uppercase_manifest_fails_the_medium_floor(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(repo / "Requirements.txt", b"numpy\n")
    rc, out, _ = _run(["inventory", "--severity", "MEDIUM", str(repo)], capsys)
    assert rc == 1 and "Requirements.txt" in out


# ---------------------------------------------------------------------------
# inv.extension-gaps
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ext", [".xz", ".bz2", ".whl", ".pyz", ".command", ".hta",
                                 ".lnk", ".wasm", ".ipynb", ".go", ".java", ".tsx",
                                 ".psd1"])
def test_executable_and_archive_gaps_are_high(ext):
    assert classify_file("a" + ext)[0] == "HIGH"
    assert classify_file("A" + ext.upper())[0] == "HIGH"


@pytest.mark.parametrize("ext", [".pkl", ".pt", ".pth", ".ckpt"])
def test_pickle_containers_are_medium(ext):
    sev, reason = classify_file("weights" + ext)
    assert sev == "MEDIUM" and "pickle" in reason


def test_listed_weight_files_stay_allowed():
    for name in ("pytorch_model.bin", "adapter_model.bin", "model.safetensors",
                 "model.safetensors.index.json", "tokenizer.model"):
        assert classify_file(name)[0] is None, name


# ---------------------------------------------------------------------------
# inv.json.flagged-count-ignores-floor
# ---------------------------------------------------------------------------

def test_json_has_verdict_and_count_at_floor(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _put(repo / "requirements.txt", b"numpy\n")
    _put(repo / "data.bin", b"\x00\x01")
    rc, out, _ = _run(["inventory", "--json", str(repo)], capsys)
    doc = json.loads(out)
    assert rc == 0
    assert doc["verdict"] == "CLEAN-at-floor"
    assert doc["n_files_flagged"] == 2 and doc["n_files_flagged_at_floor"] == 0
    assert doc["findings"] == []
    rc, out, _ = _run(["inventory", "--json", "--severity", "MEDIUM", str(repo)], capsys)
    doc = json.loads(out)
    assert rc == 1 and doc["verdict"] == "FLAGGED"
    assert doc["n_files_flagged_at_floor"] == 1 == len(doc["findings"])


def test_json_verdict_clean(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    rc, out, _ = _run(["inventory", "--json", str(repo)], capsys)
    doc = json.loads(out)
    assert rc == 0 and doc["verdict"] == "CLEAN" and doc["n_files_flagged_at_floor"] == 0
