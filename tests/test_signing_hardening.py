"""keygen, sign, verify-signed and aibom: the QA hardening pass.

Each section names the QA record it covers. The pattern is the same
throughout: a test that reproduces the failure, then a guard that the
legitimate case is unchanged.

Inputs are inert. A ".pyc" here is filler bytes, never bytecode, and nothing
in a model directory is imported or executed. Hosts are RFC 2606 names.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
import os
import shutil
import stat
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from weightprobe import cli
from weightprobe.signing import (
    WeightprobeManifest, emit_aibom, generate_keypair, sign_manifest,
    verify_model_signature, write_signed_manifest,
)

needs_crypto = pytest.mark.skipif(
    importlib.util.find_spec("cryptography") is None,
    reason="needs the signing extra: pip install 'weightprobe[signing]'",
)
_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
_POSIX = os.name == "posix"
needs_symlinks = pytest.mark.skipif(not _POSIX, reason="needs POSIX symlinks")


@pytest.fixture(autouse=True)
def _plain_env(monkeypatch):
    monkeypatch.delenv("WEIGHTPROBE_DEBUG", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr.astype("<f4")).tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blob += raw
        offset += len(raw)
    hb = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(blob))


def _model(d: Path, seed: int = 0) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (d / "config.json").write_text(
        json.dumps({"model_type": "toy", "hidden_size": 16}), encoding="utf-8")
    _write_safetensors(d / "model.safetensors", {
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((16, 16)),
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((16, 32)),
    })
    return d


def _adapter(path: Path, seed: int = 1) -> None:
    """A rank-4 adapter pair, the shape payload-shape flags."""
    rng = np.random.default_rng(seed)
    _write_safetensors(path, {
        "adapter.down.weight": rng.standard_normal((4, 64)),
        "adapter.up.weight": rng.standard_normal((64, 4)),
    })


def _keys(tmp_path: Path) -> tuple[Path, Path]:
    priv, pub = generate_keypair()
    kp, pp = tmp_path / "k.key", tmp_path / "k.pub"
    kp.write_bytes(priv)
    pp.write_bytes(pub)
    return kp, pp


def _signed(tmp_path: Path, name: str = "m") -> tuple[Path, Path, Path]:
    d = _model(tmp_path / name)
    kp, pp = _keys(tmp_path)
    write_signed_manifest(d, kp.read_bytes())
    return d, kp, pp


def _issues(diag: dict) -> set[tuple]:
    return {(m.get("file"), m["issue"]) for m in diag["file_mismatches"]}


def _verify_cli(d: Path, pp: Path, capsys, *extra: str) -> tuple[int, str, str]:
    rc = cli.main(["verify-signed", str(d), "--pubkey", str(pp), *extra])
    out, err = capsys.readouterr()
    return rc, out, err


class _NotInstalled(importlib.abc.MetaPathFinder):
    def __init__(self, top: str) -> None:
        self.top = top

    def find_spec(self, name, path=None, target=None):
        if name == self.top or name.startswith(self.top + "."):
            raise ModuleNotFoundError(f"No module named '{self.top}'", name=self.top)
        return None


def _block_module(monkeypatch, top: str) -> None:
    for key in [k for k in sys.modules if k == top or k.startswith(top + ".")]:
        monkeypatch.delitem(sys.modules, key)
    monkeypatch.setattr(sys, "meta_path", [_NotInstalled(top), *sys.meta_path])


# ---------------------------------------------------------------------------
# keygen: L02, X02, L03, L04, KEYGEN-private-key-handling, NT-keygen
# ---------------------------------------------------------------------------

@needs_crypto
@pytest.mark.skipif(not _POSIX, reason="POSIX permission bits")
def test_keygen_private_key_is_not_group_or_world_readable(tmp_path, capsys):
    old = os.umask(0o022)
    try:
        rc = cli.main(["keygen", "--priv", str(tmp_path / "a.key"),
                       "--pub", str(tmp_path / "a.pub")])
    finally:
        os.umask(old)
    assert rc == 0
    assert stat.S_IMODE(os.stat(tmp_path / "a.key").st_mode) == 0o600
    # The public key stays an ordinary file.
    assert stat.S_IMODE(os.stat(tmp_path / "a.pub").st_mode) == 0o644
    assert (tmp_path / "a.key").read_bytes().startswith(b"-----BEGIN PRIVATE KEY-----")


@needs_crypto
@pytest.mark.parametrize("existing", ["priv", "pub"])
def test_keygen_refuses_to_replace_an_existing_key(tmp_path, capsys, existing):
    priv, pub = tmp_path / "a.key", tmp_path / "a.pub"
    target = priv if existing == "priv" else pub
    target.write_bytes(b"precious\n")
    rc = cli.main(["keygen", "--priv", str(priv), "--pub", str(pub)])
    out, err = capsys.readouterr()
    assert rc == 2
    assert target.read_bytes() == b"precious\n"
    assert str(target) in err and "--force" in err
    assert err.count("\n") == 1 and "Traceback" not in err
    other = pub if existing == "priv" else priv
    assert not other.exists(), "keygen wrote one key before refusing"


@needs_crypto
@pytest.mark.skipif(not _POSIX, reason="POSIX permission bits")
def test_keygen_force_replaces_both_keys_with_a_private_0600_key(tmp_path, capsys):
    priv, pub = tmp_path / "a.key", tmp_path / "a.pub"
    priv.write_bytes(b"old\n")
    os.chmod(priv, 0o644)
    pub.write_bytes(b"old\n")
    assert cli.main(["keygen", "--priv", str(priv), "--pub", str(pub), "--force"]) == 0
    assert priv.read_bytes().startswith(b"-----BEGIN PRIVATE KEY-----")
    assert pub.read_bytes().startswith(b"-----BEGIN PUBLIC KEY-----")
    assert stat.S_IMODE(os.stat(priv).st_mode) == 0o600


@needs_crypto
@needs_symlinks
def test_keygen_force_never_writes_through_a_planted_symlink(tmp_path, capsys):
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"keep me\n")
    priv = tmp_path / "a.key"
    priv.symlink_to(victim)
    assert cli.main(["keygen", "--priv", str(priv), "--pub", str(tmp_path / "a.pub"),
                     "--force"]) == 0
    assert victim.read_bytes() == b"keep me\n"
    assert not priv.is_symlink()


_SAME_FILE_MSG = "--priv and --pub name the same file"


# The file names below avoid the word "same", so the message check cannot be
# satisfied by a path echoed inside some other error (an O_EXCL
# FileExistsError, for example). Without the explicit check the second
# create fails with "File exists" and the suite would still see exit 2.
@pytest.mark.parametrize("force", [False, True], ids=["plain", "force"])
def test_keygen_refuses_the_same_path_for_both_keys(tmp_path, capsys, force):
    key = tmp_path / "k.pem"
    rc = cli.main(["keygen", "--priv", str(key), "--pub", str(key)]
                  + (["--force"] if force else []))
    out, err = capsys.readouterr()
    assert rc == 2
    assert _SAME_FILE_MSG in err and str(key) in err and err.count("\n") == 1
    assert sorted(os.listdir(tmp_path)) == [], "keygen created a file"


@needs_symlinks
@pytest.mark.parametrize("force", [False, True], ids=["plain", "force"])
def test_keygen_refuses_two_spellings_of_the_same_path(tmp_path, capsys, force):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "alias").symlink_to(real)
    rc = cli.main(["keygen", "--priv", str(real / "k.pem"),
                   "--pub", str(tmp_path / "alias" / "k.pem")]
                  + (["--force"] if force else []))
    out, err = capsys.readouterr()
    assert rc == 2
    assert _SAME_FILE_MSG in err and err.count("\n") == 1
    assert os.listdir(real) == []


@needs_symlinks
def test_keygen_force_refuses_an_existing_link_to_the_other_key(tmp_path, capsys):
    """--pub is a symlink to the existing --priv file: two names, one file."""
    priv = tmp_path / "k.key"
    priv.write_bytes(b"old private key\n")
    (tmp_path / "k.pub").symlink_to(priv)
    rc = cli.main(["keygen", "--priv", str(priv), "--pub", str(tmp_path / "k.pub"),
                   "--force"])
    out, err = capsys.readouterr()
    assert rc == 2
    assert _SAME_FILE_MSG in err
    assert priv.read_bytes() == b"old private key\n"
    assert os.path.islink(tmp_path / "k.pub")


@needs_crypto
def test_keygen_leaves_no_private_key_when_the_public_key_cannot_be_written(tmp_path, capsys):
    priv = tmp_path / "a.key"
    rc = cli.main(["keygen", "--priv", str(priv), "--pub", str(tmp_path / "nodir" / "a.pub")])
    out, err = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in err and str(tmp_path / "nodir" / "a.pub") in err
    assert not priv.exists(), "a private key without its public key was left behind"


# ---------------------------------------------------------------------------
# verify-signed: a missing or malformed manifest or signature
# T12, T13, T13-missing-signature-status, NT-verify-signed
# ---------------------------------------------------------------------------

@needs_crypto
@pytest.mark.parametrize("remove,issue", [
    ("weightprobe-manifest.json", "manifest_missing"),
    ("weightprobe-manifest.sig", "signature_missing"),
])
def test_missing_manifest_or_signature_is_an_invalid_verdict(tmp_path, capsys, remove, issue):
    d, _kp, pp = _signed(tmp_path)
    (d / remove).unlink()

    rc, out, err = _verify_cli(d, pp, capsys)
    assert rc == 1, err
    assert "Traceback" not in err and err == ""
    assert "INVALID" in out and issue in out and remove in out

    rc, out, err = _verify_cli(d, pp, capsys, "--json")
    assert rc == 1
    doc = json.loads(out)
    assert doc["ok"] is False
    assert (remove, issue) in _issues(doc["diagnostics"])


@needs_crypto
def test_a_never_signed_directory_is_invalid_not_a_crash(tmp_path, capsys):
    d = _model(tmp_path / "never")
    _kp, pp = _keys(tmp_path)
    rc, out, err = _verify_cli(d, pp, capsys, "--json")
    assert rc == 1
    doc = json.loads(out)
    issues = _issues(doc["diagnostics"])
    assert ("weightprobe-manifest.json", "manifest_missing") in issues
    assert ("weightprobe-manifest.sig", "signature_missing") in issues


@needs_crypto
@pytest.mark.parametrize("content", [
    b"{ not json",
    b"[1, 2, 3]",
    b'{"files": "not a list"}',
    b'{"files": [{"name": 3, "sha256": "x"}]}',
    b'{"files": [{"name": "a"}]}',
    b"\xff\xfe not utf-8",
    b"[" * 100000,
])
def test_a_manifest_that_does_not_parse_is_manifest_malformed(tmp_path, capsys, content):
    d, _kp, pp = _signed(tmp_path)
    (d / "weightprobe-manifest.json").write_bytes(content)
    for extra in ((), ("--json",)):
        rc, out, err = _verify_cli(d, pp, capsys, *extra)
        assert rc == 1, err
        assert "Traceback" not in err and "internal error" not in err
        assert "manifest_malformed" in out


@needs_crypto
def test_nonexistent_model_directory_is_still_exit_2(tmp_path, capsys):
    _kp, pp = _keys(tmp_path)
    rc, out, err = _verify_cli(tmp_path / "nope", pp, capsys)
    assert rc == 2
    assert str(tmp_path / "nope") in err


@needs_crypto
def test_garbage_public_key_is_one_line_naming_the_key(tmp_path, capsys):
    d, kp, _pp = _signed(tmp_path)
    garbage = tmp_path / "garbage.pub"
    garbage.write_bytes(b"not a key\n")
    for key in (garbage, kp):  # garbage, and a private key given as --pubkey
        rc, out, err = _verify_cli(d, key, capsys)
        assert rc == 2
        assert err.startswith("weightprobe verify-signed: error: ")
        assert str(key) in err and err.count("\n") == 1
        assert "internal error" not in err


# ---------------------------------------------------------------------------
# What verify-signed compares: E03, E04, T16
# ---------------------------------------------------------------------------

@needs_crypto
def test_git_hook_in_a_nested_repository_is_unpinned_executable(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    hook = d / "sub" / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True)
    hook.write_text("echo WP_QA_CANARY\n", encoding="utf-8")
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False
    assert ("sub/.git/hooks/pre-commit", "unpinned_executable") in _issues(diag)


@needs_crypto
def test_inert_file_in_a_nested_git_directory_is_listed_not_failed(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    head = d / "sub" / ".git" / "HEAD"
    head.parent.mkdir(parents=True)
    head.write_text("ref: refs/heads/main\n", encoding="utf-8")
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is True, diag
    assert diag["unpinned_paths"] == ["sub/.git/HEAD"]


@needs_crypto
def test_manifest_names_below_the_top_level_are_ordinary_artifacts(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    (d / "sub").mkdir()
    (d / "sub" / "weightprobe-manifest.json").write_text("{}", encoding="utf-8")
    (d / "sub" / "weightprobe-manifest.sig").write_bytes(b"\x00" * 64)
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False
    issues = _issues(diag)
    assert ("sub/weightprobe-manifest.json", "unexpected") in issues
    assert ("sub/weightprobe-manifest.sig", "unexpected") in issues


@needs_crypto
def test_sign_pins_a_nested_file_with_the_manifest_name(tmp_path):
    d = _model(tmp_path / "m")
    (d / "sub").mkdir()
    (d / "sub" / "weightprobe-manifest.json").write_text("{}", encoding="utf-8")
    kp, pp = _keys(tmp_path)
    write_signed_manifest(d, kp.read_bytes())
    names = {f["name"] for f in json.loads((d / "weightprobe-manifest.json").read_bytes())["files"]}
    assert "sub/weightprobe-manifest.json" in names
    assert "weightprobe-manifest.json" not in names
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is True, diag


@needs_crypto
def test_ds_store_files_are_listed_as_not_verified(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    (d / ".DS_Store").write_bytes(b"arbitrary")
    (d / "sub").mkdir()
    (d / "sub" / ".DS_Store").write_bytes(b"arbitrary")
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is True, diag
    assert sorted(diag["unpinned_paths"]) == [".DS_Store", "sub/.DS_Store"]


# ---------------------------------------------------------------------------
# Directory symlinks, dangling links, loops, special files:
# S01, S02, S03, S04, EX-verify-signed
# ---------------------------------------------------------------------------

@needs_crypto
@needs_symlinks
def test_pycache_symlinked_to_a_sibling_directory_is_not_valid(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    (d / "modeling.py").write_text("MARK = 'WP_QA_CANARY'\n", encoding="utf-8")
    # re-sign with modeling.py pinned
    write_signed_manifest(d, (tmp_path / "k.key").read_bytes())
    extras = tmp_path / "extras"
    extras.mkdir()
    (extras / "modeling.cpython-312.pyc").write_bytes(b"\x00inert-not-bytecode")
    (d / "__pycache__").symlink_to(Path("..") / "extras")

    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False, diag
    assert "__pycache__/modeling.cpython-312.pyc" in {m["file"] for m in diag["file_mismatches"]}


@needs_crypto
@needs_symlinks
def test_files_added_through_a_directory_symlink_are_unexpected(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    extras = tmp_path / "extras"
    extras.mkdir()
    (extras / "loader.py").write_text("print('WP_QA_CANARY')\n", encoding="utf-8")
    _adapter(extras / "adapter.safetensors")
    (d / "plugins").symlink_to(Path("..") / "extras")
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False
    issues = _issues(diag)
    assert ("plugins/loader.py", "unexpected") in issues
    assert ("plugins/adapter.safetensors", "unexpected") in issues


@needs_crypto
@needs_symlinks
def test_sign_pins_content_behind_a_directory_symlink_by_its_link_path(tmp_path):
    d = _model(tmp_path / "m")
    real = tmp_path / "te-real"
    _model(real, seed=3)
    (d / "text_encoder").symlink_to(Path("..") / "te-real")
    kp, pp = _keys(tmp_path)
    write_signed_manifest(d, kp.read_bytes())
    names = {f["name"] for f in json.loads((d / "weightprobe-manifest.json").read_bytes())["files"]}
    assert "text_encoder/model.safetensors" in names
    assert verify_model_signature(d, pp.read_bytes())[0] is True

    data = bytearray((real / "model.safetensors").read_bytes())
    data[-1] ^= 0xFF
    (real / "model.safetensors").write_bytes(bytes(data))
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False
    assert ("text_encoder/model.safetensors", "hash_mismatch") in _issues(diag)


@needs_crypto
@needs_symlinks
def test_dangling_symlink_added_after_signing_is_invalid(tmp_path, capsys):
    d, _kp, pp = _signed(tmp_path)
    (d / "loader.py").symlink_to(tmp_path / "not-there-yet.py")
    rc, out, err = _verify_cli(d, pp, capsys)
    assert rc == 1
    assert "loader.py" in out and "dangling_symlink" in out


@needs_crypto
@needs_symlinks
def test_symlink_loop_is_invalid(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    (d / "loop").symlink_to(".")
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False
    assert ("loop", "symlink_loop") in _issues(diag)


@needs_crypto
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs fifos")
def test_special_file_is_invalid(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    os.mkfifo(d / "pipe")  # never opened: no writer, nothing blocks
    ok, diag = verify_model_signature(d, pp.read_bytes())
    assert ok is False
    assert ("pipe", "special_file") in _issues(diag)


@needs_crypto
@needs_symlinks
@pytest.mark.parametrize("plant", ["dangling", "loop", "fifo"])
def test_sign_refuses_a_directory_it_cannot_pin_completely(tmp_path, capsys, plant):
    d = _model(tmp_path / "m")
    if plant == "dangling":
        (d / "loader.py").symlink_to(tmp_path / "nowhere.py")
    elif plant == "loop":
        (d / "loop").symlink_to(".")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("needs fifos")
        os.mkfifo(d / "pipe")
    kp, _pp = _keys(tmp_path)
    rc = cli.main(["sign", str(d), "--key", str(kp)])
    out, err = capsys.readouterr()
    assert rc == 1
    assert err.startswith("weightprobe-sign-v1 REFUSED: ")
    name = {"dangling": "loader.py", "loop": "loop", "fifo": "pipe"}[plant]
    assert name in err
    assert not (d / "weightprobe-manifest.json").exists()


@needs_crypto
@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="root can list any directory")
def test_unlistable_directory_is_invalid_never_valid(tmp_path, capsys):
    d, _kp, pp = _signed(tmp_path)
    (d / "loader.py").write_text("print('WP_QA_CANARY')\n", encoding="utf-8")
    os.chmod(d, 0o311)  # search but not list, as a tar with a 0311 entry gives
    try:
        rc, out, err = _verify_cli(d, pp, capsys, "--json")
    finally:
        os.chmod(d, 0o755)
    assert rc == 1, (out, err)
    doc = json.loads(out)
    assert doc["ok"] is False
    assert any(m["issue"] == "directory_unlistable" for m in doc["diagnostics"]["file_mismatches"])


@needs_crypto
@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="root can list any directory")
def test_unlistable_subdirectory_is_invalid(tmp_path):
    d, _kp, pp = _signed(tmp_path)
    sub = d / "sub"
    sub.mkdir()
    (sub / "loader.py").write_text("print('WP_QA_CANARY')\n", encoding="utf-8")
    os.chmod(sub, 0o311)
    try:
        ok, diag = verify_model_signature(d, pp.read_bytes())
    finally:
        os.chmod(sub, 0o755)
    assert ok is False
    assert any(m["issue"] == "directory_unlistable" and "sub" in m.get("detail", "")
               for m in diag["file_mismatches"])


@needs_crypto
@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="root can list any directory")
def test_sign_on_an_unlistable_subdirectory_exits_2(tmp_path, capsys):
    d = _model(tmp_path / "m")
    sub = d / "sub"
    sub.mkdir()
    os.chmod(sub, 0o311)
    kp, _pp = _keys(tmp_path)
    try:
        rc = cli.main(["sign", str(d), "--key", str(kp)])
    finally:
        os.chmod(sub, 0o755)
    out, err = capsys.readouterr()
    assert rc == 2
    assert str(sub) in err
    assert not (d / "weightprobe-manifest.json").exists()


# ---------------------------------------------------------------------------
# sign: E06 (warn on content verify-signed rejects), S05 (planted links)
# ---------------------------------------------------------------------------

@needs_crypto
def test_sign_warns_about_unpinned_executable_content(tmp_path, capsys):
    d = _model(tmp_path / "m")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "modeling.cpython-312.pyc").write_bytes(b"\x00inert")
    kp, _pp = _keys(tmp_path)
    rc = cli.main(["sign", str(d), "--key", str(kp)])
    out, err = capsys.readouterr()
    assert rc == 0
    assert "warning" in err and "__pycache__/modeling.cpython-312.pyc" in err
    assert "verify-signed" in err


@needs_crypto
def test_sign_does_not_warn_on_a_clean_directory(tmp_path, capsys):
    d = _model(tmp_path / "m")
    kp, pp = _keys(tmp_path)
    assert cli.main(["sign", str(d), "--key", str(kp)]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert cli.main(["verify-signed", str(d), "--pubkey", str(pp)]) == 0


@needs_crypto
@needs_symlinks
@pytest.mark.parametrize("name", ["weightprobe-manifest.json", "weightprobe-manifest.sig"])
def test_sign_never_writes_through_a_planted_symlink(tmp_path, capsys, name):
    d = _model(tmp_path / "m")
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"keep me\n")
    (d / name).symlink_to(victim)
    kp, _pp = _keys(tmp_path)
    rc = cli.main(["sign", str(d), "--key", str(kp)])
    out, err = capsys.readouterr()
    assert rc == 1
    assert err.startswith("weightprobe-sign-v1 REFUSED: ") and name in err
    assert victim.read_bytes() == b"keep me\n"
    leftovers = sorted(p.name for p in d.iterdir())
    assert leftovers == sorted(["config.json", "model.safetensors", name]), leftovers


@needs_crypto
def test_resigning_replaces_the_previous_manifest(tmp_path, capsys):
    d, kp, pp = _signed(tmp_path)
    (d / "extra.txt").write_text("x", encoding="utf-8")
    assert cli.main(["sign", str(d), "--key", str(kp)]) == 0
    assert cli.main(["verify-signed", str(d), "--pubkey", str(pp)]) == 0
    assert sorted(p.name for p in d.iterdir()) == sorted([
        "config.json", "model.safetensors", "extra.txt",
        "weightprobe-manifest.json", "weightprobe-manifest.sig"])


# ---------------------------------------------------------------------------
# Operator errors: B02, NT-sign
# ---------------------------------------------------------------------------

@needs_crypto
def test_encrypted_private_key_is_refused_in_one_line(tmp_path, capsys):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = tmp_path / "enc.key"
    key.write_bytes(Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"test-passphrase")))
    d = _model(tmp_path / "m")
    rc = cli.main(["sign", str(d), "--key", str(key)])
    out, err = capsys.readouterr()
    assert rc == 1
    assert err.startswith("weightprobe-sign-v1 REFUSED: ") and "encrypted" in err
    assert "internal error" not in err and err.count("\n") == 1


@needs_crypto
@pytest.mark.parametrize("value", ["ACME Corp", "[1, 2]", "{bad"])
def test_publisher_must_be_a_json_object(tmp_path, capsys, value):
    d = _model(tmp_path / "m")
    kp, _pp = _keys(tmp_path)
    rc = cli.main(["sign", str(d), "--key", str(kp), "--publisher", value])
    out, err = capsys.readouterr()
    assert rc == 2
    assert err.startswith("weightprobe sign: error: ") and "--publisher" in err
    assert not (d / "weightprobe-manifest.json").exists()


@needs_crypto
def test_publisher_object_is_embedded(tmp_path, capsys):
    d = _model(tmp_path / "m")
    kp, _pp = _keys(tmp_path)
    assert cli.main(["sign", str(d), "--key", str(kp),
                     "--publisher", '{"name": "publisher.example"}']) == 0
    parsed = json.loads((d / "weightprobe-manifest.json").read_bytes())
    assert parsed["publisher"] == {"name": "publisher.example"}


# ---------------------------------------------------------------------------
# Missing cryptography: C02. The message names the extra, and sign does not
# hash the whole model before finding out.
# ---------------------------------------------------------------------------

def test_sign_without_cryptography_names_the_extra_before_hashing(tmp_path, capsys, monkeypatch):
    d = _model(tmp_path / "m")
    key = tmp_path / "k.key"
    key.write_bytes(b"-----BEGIN PRIVATE KEY-----\n-----END PRIVATE KEY-----\n")
    import weightprobe.signing as signing
    calls = []
    real = signing._hash_file
    monkeypatch.setattr(signing, "_hash_file", lambda p: calls.append(p) or real(p))
    _block_module(monkeypatch, "cryptography")
    rc = cli.main(["sign", str(d), "--key", str(key)])
    out, err = capsys.readouterr()
    assert rc == 2
    assert err.startswith("weightprobe sign: error: sign needs the signing extra")
    assert 'pip install "weightprobe[signing]"' in err
    assert calls == [], "sign hashed the model before finding the extra missing"
    assert not (d / "weightprobe-manifest.json").exists()


def test_verify_signed_without_cryptography_names_the_extra(tmp_path, capsys, monkeypatch):
    d = _model(tmp_path / "m")
    pub = tmp_path / "k.pub"
    pub.write_bytes(b"-----BEGIN PUBLIC KEY-----\n-----END PUBLIC KEY-----\n")
    _block_module(monkeypatch, "cryptography")
    rc = cli.main(["verify-signed", str(d), "--pubkey", str(pub)])
    out, err = capsys.readouterr()
    assert rc == 2
    assert err.startswith("weightprobe verify-signed: error: verify-signed needs the signing extra")


def test_keygen_argument_errors_come_before_the_missing_extra(tmp_path, capsys, monkeypatch):
    _block_module(monkeypatch, "cryptography")
    key = tmp_path / "k.pem"
    assert cli.main(["keygen", "--priv", str(key), "--pub", str(key)]) == 2
    err = capsys.readouterr().err
    assert "signing extra" not in err and _SAME_FILE_MSG in err and str(key) in err


# ---------------------------------------------------------------------------
# COMPATIBILITY: a manifest signed by the 0.5.0 wheel still verifies.
#
# The manifest, signature and public key below were produced by
# `weightprobe sign model --key k.key --publisher '{"name": ...}'` with the
# released 0.5.0 wheel, on the directory _compat_model() writes. The private
# key was discarded.
# ---------------------------------------------------------------------------

_V050_MANIFEST = (
    b'{"created_at":"2026-12-24T18:47:08Z","files":[{"name":"README.md","sha256":'
    b'"d40dbfb695c4b57a65b98e88aa229a2da89e7edceb56514332f333a0c7150919","size":15},'
    b'{"name":"config.json","sha256":"40b3bd005219e27814331e78e31be2427be96ca15f9aa858'
    b'5181cbae015769bb","size":64},{"name":"model.safetensors","sha256":"9d27245d9d09e'
    b'07b2dbd66569bdd1af5c5738ff3220714aa43c84a007fe45cdb","size":163},{"name":"tokeni'
    b'zer.json","sha256":"ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e44'
    b'2356","size":3}],"model_dir":"model","publisher":{"name":"compat-fixture.example"'
    b'},"schema_version":"weightprobe-manifest-v1","structural_hash":"0ff762043ac1bcba'
    b'880af8db2d76cf5a26a677c01139bee900f0ecab5e083c6f","weightprobe_version":"0.5.0"}'
)
_V050_SIGNATURE = bytes.fromhex(
    "cdcdabfe35721393a357c457e4ad04586ad0be6c42462d52962d19e63c0848fc"
    "80e22a540707a74f22aa42903657c1c80f5c4707b30ff266b0791aa4c8efaa0e"
)
_V050_PUBKEY = (
    b"-----BEGIN PUBLIC KEY-----\n"
    b"MCowBQYDK2VwAyEAHVYMbbYKdDidvH0wsmOZBEyPU2S6BpoEI51ynItvUcY=\n"
    b"-----END PUBLIC KEY-----\n"
)


def _compat_model(d: Path) -> Path:
    d.mkdir()
    hdr = json.dumps({"model.layers.0.mlp.down_proj.weight": {
        "dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]}},
        separators=(",", ":")).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(range(64)))
    (d / "config.json").write_bytes(
        json.dumps({"model_type": "toy", "hidden_size": 4, "num_hidden_layers": 1}).encode() + b"\n")
    (d / "tokenizer.json").write_bytes(b"{}\n")
    (d / "README.md").write_bytes(b"compat fixture\n")
    (d / "weightprobe-manifest.json").write_bytes(_V050_MANIFEST)
    (d / "weightprobe-manifest.sig").write_bytes(_V050_SIGNATURE)
    return d


@needs_crypto
def test_manifest_signed_by_0_5_0_still_verifies(tmp_path, capsys):
    d = _compat_model(tmp_path / "model")
    pub = tmp_path / "k.pub"
    pub.write_bytes(_V050_PUBKEY)
    # The instrument first: the vendored manifest really pins these bytes.
    import hashlib
    for f in json.loads(_V050_MANIFEST)["files"]:
        assert hashlib.sha256((d / f["name"]).read_bytes()).hexdigest() == f["sha256"]

    ok, diag = verify_model_signature(d, _V050_PUBKEY)
    assert ok is True, diag
    assert diag["file_mismatches"] == [] and diag["unpinned_paths"] == []
    assert cli.main(["verify-signed", str(d), "--pubkey", str(pub)]) == 0
    assert "VALID" in capsys.readouterr().out

    # And it still detects tampering on the same directory.
    (d / "tokenizer.json").write_bytes(b"{ }\n")
    ok, diag = verify_model_signature(d, _V050_PUBKEY)
    assert ok is False
    assert ("tokenizer.json", "hash_mismatch") in _issues(diag)


@needs_crypto
def test_manifest_written_today_has_the_0_5_0_layout(tmp_path):
    """A manifest written now is still readable by 0.5.0: same keys, same
    canonical form, same entry fields."""
    d = _model(tmp_path / "m")
    kp, _pp = _keys(tmp_path)
    write_signed_manifest(d, kp.read_bytes())
    raw = (d / "weightprobe-manifest.json").read_bytes()
    parsed = json.loads(raw)
    assert set(parsed) == set(json.loads(_V050_MANIFEST))
    assert raw == json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode()
    assert all(set(f) == {"name", "size", "sha256"} for f in parsed["files"])


# ---------------------------------------------------------------------------
# aibom: A05, A06, A09, C07, A11, A13, A15, EX-aibom, NT-aibom
# ---------------------------------------------------------------------------

def _bom_refs(node, out: list) -> list:
    if isinstance(node, dict):
        if "bom-ref" in node:
            out.append(node["bom-ref"])
        for v in node.values():
            _bom_refs(v, out)
    elif isinstance(node, list):
        for v in node:
            _bom_refs(v, out)
    return out


def _assert_unique_refs(bom: dict) -> None:
    refs = _bom_refs(bom, [])
    dups = sorted({r for r in refs if refs.count(r) > 1})
    assert not dups, dups


def test_aibom_file_bom_refs_are_unique_for_identical_files(tmp_path):
    d = _model(tmp_path / "m")
    (d / "LICENSE").write_bytes(b"same bytes\n")
    (d / "README.md").write_bytes(b"same bytes\n")
    bom = emit_aibom(d, include_scan_results=False)
    _assert_unique_refs(bom)
    files = bom["components"][0]["components"]
    assert {c["name"] for c in files} >= {"LICENSE", "README.md"}


def test_aibom_records_an_adapter_past_the_first_50_tensors(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    rng = np.random.default_rng(0)
    _write_safetensors(d / "model.safetensors", {
        f"model.layers.{i}.mlp.down_proj.weight": rng.standard_normal((8, 8))
        for i in range(58)
    })
    (d / "config.json").write_text(json.dumps({"model_type": "toy"}), encoding="utf-8")
    _adapter(d / "model_adapter.safetensors")  # sorts after model.safetensors
    bom = emit_aibom(d)
    ps = [v for v in bom["vulnerabilities"] if v["id"] == "WEIGHTPROBE-PAYLOAD-SHAPE"]
    vectors = " ".join(v["ratings"][0]["vector"] for v in ps)
    assert "adapter.down.weight" in vectors and "adapter.up.weight" in vectors
    _assert_unique_refs(bom)


def test_aibom_same_tensor_names_in_two_files_give_unique_records(tmp_path):
    d = _model(tmp_path / "m")
    _adapter(d / "adapter.safetensors")
    _adapter(d / "adapter_model.safetensors")
    bom = emit_aibom(d)
    _assert_unique_refs(bom)
    ps = [v for v in bom["vulnerabilities"] if v["id"] == "WEIGHTPROBE-PAYLOAD-SHAPE"]
    assert len(ps) == 4
    refs = {v["bom-ref"] for v in ps}
    assert any("adapter_model.safetensors" in r for r in refs)
    assert any("adapter.safetensors:" in r for r in refs)


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    """Tensors as (dtype, shape, raw bytes), for dtypes numpy cannot write."""
    header, blob = {}, bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    hb = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(blob))


def _vuln_fields(v: dict) -> dict:
    return dict(kv.split("=", 1) for kv in v["ratings"][0]["vector"].split(";"))


def _assert_records_name_the_file_that_holds_them(bom: dict, d: Path) -> None:
    """Every record that names a file names one holding that tensor, and a
    spectral record's stated shape is the shape in that file."""
    from weightprobe.hash import read_safetensors_header
    for v in bom["vulnerabilities"]:
        f = _vuln_fields(v)
        if "file" not in f:
            continue
        header = read_safetensors_header(d / f["file"])
        assert f["tensor"] in header, (f, v["description"])
        assert f["file"] in v["bom-ref"] and f["file"] in v["description"]
        if v["id"] == "WEIGHTPROBE-SPECTRAL":
            assert f"shape={header[f['tensor']]['shape']}" in v["description"], v


def test_aibom_attributes_a_record_to_the_file_whose_tensor_has_its_shape(tmp_path):
    """QA A15 review: a decoy that sorts first holds a 1-D tensor with the
    adapter's name. spectral skips it, so occurrence order alone sends the
    adapter's record to the decoy."""
    d = _model(tmp_path / "m")
    _write_safetensors(d / "aaa.safetensors",
                       {"adapter.down.weight": np.ones(4, dtype=np.float32)})
    _adapter(d / "adapter.safetensors")
    bom = emit_aibom(d)
    _assert_unique_refs(bom)
    _assert_records_name_the_file_that_holds_them(bom, d)
    sp = [_vuln_fields(v) for v in bom["vulnerabilities"]
          if v["id"] == "WEIGHTPROBE-SPECTRAL" and "adapter.down.weight" in v["bom-ref"]]
    assert sp and all(f.get("file") == "adapter.safetensors" for f in sp), sp


def test_aibom_skips_files_whose_tensor_spectral_could_not_decode(tmp_path):
    """Same name and shape in two files, but spectral could not decode the
    one in the file that sorts first, so its only record is the other's."""
    d = _model(tmp_path / "m")
    _write_raw_safetensors(d / "aaa.safetensors", {
        "adapter.down.weight": ("F8_E4M3", [4, 64], bytes(4 * 64)),
    })
    _adapter(d / "adapter.safetensors")
    bom = emit_aibom(d)
    _assert_unique_refs(bom)
    _assert_records_name_the_file_that_holds_them(bom, d)
    sp = [_vuln_fields(v) for v in bom["vulnerabilities"]
          if v["id"] == "WEIGHTPROBE-SPECTRAL" and "adapter.down.weight" in v["bom-ref"]]
    assert len(sp) == 1 and sp[0].get("file") == "adapter.safetensors", sp


def test_aibom_leaves_an_ambiguous_source_file_out_of_the_record(tmp_path, monkeypatch):
    """Two files hold adapter.down.weight [4, 64] and the sub-scan returns
    one record for that name and shape without saying which file it read.
    The BOM must not guess."""
    import weightprobe.spectral as spectral

    class _SF:
        aggregate_suspicion = 0.9
        n_tensors_high_suspicion = 1
        n_tensors_undecodable = 0
        tensors_undecodable: list = []
        per_tensor = [_T("adapter.down.weight", 0.9)]
    monkeypatch.setattr(spectral, "compute_spectral_fingerprint", lambda m: _SF())
    d = _model(tmp_path / "m")
    _adapter(d / "a_adapter.safetensors", seed=1)
    _adapter(d / "b_adapter.safetensors", seed=2)
    bom = emit_aibom(d)
    _assert_unique_refs(bom)
    sp = [v for v in bom["vulnerabilities"] if v["id"] == "WEIGHTPROBE-SPECTRAL"]
    assert len(sp) == 1
    assert "file" not in _vuln_fields(sp[0])
    assert sp[0]["bom-ref"] == "weightprobe-vuln:spectral:adapter.down.weight"
    desc = sp[0]["description"]
    assert "a_adapter.safetensors" in desc and "b_adapter.safetensors" in desc
    assert "one of" in desc


def test_aibom_spectral_records_carry_the_score_of_their_own_file(tmp_path):
    """Same name and shape in two files with different content. Each record's
    score must be the score spectral gives that file on its own, which pins
    the file order aibom relies on to the order spectral reads files in."""
    from weightprobe.spectral import compute_spectral_fingerprint
    rng = np.random.default_rng(7)
    u, v = rng.standard_normal((4, 1)), rng.standard_normal((1, 64))
    contents = {
        "a_adapter.safetensors": {"adapter.down.weight": u @ v + 1e-3 * rng.standard_normal((4, 64))},
        "b_adapter.safetensors": {"adapter.down.weight": rng.standard_normal((4, 64))},
    }
    alone = {}
    for fname, tensors in contents.items():
        solo = tmp_path / ("solo-" + fname)
        solo.mkdir()
        _write_safetensors(solo / fname, tensors)
        (t,) = compute_spectral_fingerprint(solo).per_tensor
        alone[fname] = t.suspicion_score
    assert abs(alone["a_adapter.safetensors"] - alone["b_adapter.safetensors"]) > 1e-3, alone
    d = _model(tmp_path / "m")
    for fname, tensors in contents.items():
        _write_safetensors(d / fname, tensors)
    bom = emit_aibom(d)
    sp = [v for v in bom["vulnerabilities"]
          if v["id"] == "WEIGHTPROBE-SPECTRAL" and "adapter.down.weight" in v["bom-ref"]]
    got = {_vuln_fields(v).get("file"): v["ratings"][0]["score"] for v in sp}
    expected = {f: s for f, s in alone.items() if s >= 0.40}
    assert expected, alone
    assert got == pytest.approx(expected), (got, alone)


class _T:
    def __init__(self, name, score, **kw):
        self.name, self.suspicion_score, self.shape = name, score, [4, 64]
        self.payload_class = kw.get("payload_class")
        self.position_class = None
        self.shape_class = None


def _fake_spectral(scores):
    class _SF:
        aggregate_suspicion = max(scores)
        n_tensors_high_suspicion = sum(s >= 0.7 for s in scores)
        n_tensors_undecodable = 0
        per_tensor = [_T(f"model.layers.{i}.mlp.down_proj.weight", s)
                      for i, s in enumerate(scores)]
    return lambda model_dir: _SF()


def test_aibom_spectral_records_use_the_spectral_flag_threshold(tmp_path, monkeypatch):
    import weightprobe.spectral as spectral
    d = _model(tmp_path / "m")
    monkeypatch.setattr(spectral, "compute_spectral_fingerprint",
                        _fake_spectral([0.39, 0.40, 0.606]))
    bom = emit_aibom(d)
    sp = [v for v in bom["vulnerabilities"] if v["id"] == "WEIGHTPROBE-SPECTRAL"]
    scores = sorted(v["ratings"][0]["score"] for v in sp)
    assert scores == [0.40, 0.606], scores
    _assert_unique_refs(bom)


def test_aibom_sub_scan_failure_is_visible(tmp_path, monkeypatch, capsys):
    import weightprobe.spectral as spectral

    def boom(model_dir):
        raise ValueError("tensor x: truncated data")
    monkeypatch.setattr(spectral, "compute_spectral_fingerprint", boom)
    d = _model(tmp_path / "m")
    out_path = tmp_path / "bom.json"
    rc = cli.main(["aibom", str(d), "--out", str(out_path)])
    out, err = capsys.readouterr()
    assert rc == 0
    assert "warning" in err and "spectral" in err and "truncated data" in err
    assert "spectral" in out and "failed" in out
    bom = json.loads(out_path.read_text(encoding="utf-8"))
    props = {p["name"]: p["value"] for p in bom["components"][0]["properties"]}
    assert "truncated data" in props["weightprobe.spectral_error"]


def test_aibom_without_failures_prints_no_warning(tmp_path, capsys):
    d = _model(tmp_path / "m")
    assert cli.main(["aibom", str(d), "--out", str(tmp_path / "bom.json")]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "failed" not in out


def test_aibom_dot_path_names_the_component_after_the_directory(tmp_path, monkeypatch):
    d = _model(tmp_path / "my-model")
    monkeypatch.chdir(d)
    bom = emit_aibom(Path("."), include_scan_results=False)
    assert bom["components"][0]["name"] == "my-model"


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="root can list any directory")
def test_aibom_on_an_unlistable_directory_exits_2(tmp_path, capsys):
    d = _model(tmp_path / "m")
    os.chmod(d, 0o311)
    try:
        rc = cli.main(["aibom", str(d)])
    finally:
        os.chmod(d, 0o755)
    out, err = capsys.readouterr()
    assert rc == 2
    assert out == "" and str(d) in err


@needs_symlinks
def test_aibom_names_entries_it_could_not_inventory(tmp_path):
    d = _model(tmp_path / "m")
    (d / "loader.py").symlink_to(tmp_path / "nowhere.py")
    bom = emit_aibom(d, include_scan_results=False)
    props = {p["name"]: p["value"] for p in bom["components"][0]["properties"]}
    assert "loader.py" in props["weightprobe.not_inventoried"]


def test_aibom_refuses_to_attest_an_empty_inventory(tmp_path, capsys):
    d = tmp_path / "empty"
    d.mkdir()
    rc = cli.main(["aibom", str(d), "--fast"])
    out, err = capsys.readouterr()
    assert rc == 2
    assert out == "" and str(d) in err and "no files" in err


def test_aibom_on_a_config_only_directory_still_emits(tmp_path, capsys):
    d = tmp_path / "cfg"
    d.mkdir()
    (d / "config.json").write_text("{}", encoding="utf-8")
    assert cli.main(["aibom", str(d), "--fast"]) == 0
    bom = json.loads(capsys.readouterr().out)
    assert [c["name"] for c in bom["components"][0]["components"]] == ["config.json"]
