"""Tests for weightprobe signing + AIBOM modes."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

import importlib.util

# sign / verify-signed / keygen need the `signing` extra (cryptography).
# Without it these tests skip; the manifest and AIBOM tests still run.
needs_crypto = pytest.mark.skipif(
    importlib.util.find_spec("cryptography") is None,
    reason="needs the `signing` extra: pip install 'weightprobe[signing]'",
)

from weightprobe.signing import (
    WeightprobeManifest, FileEntry,
    build_manifest, sign_manifest, verify_signature,
    write_signed_manifest, verify_model_signature,
    emit_aibom, generate_keypair, _sha256_of_file,
)


# ---- Fixture: tiny synthetic model dir -------------------------------------

def _build_tiny_model_dir(tmp_path: Path) -> Path:
    """Build a fake model directory with safetensors + config.json."""
    d = tmp_path / "tiny_model"
    d.mkdir()
    # safetensors with one f32 tensor
    tensors = {"weight": np.zeros((4, 4), dtype=np.float32)}
    header = {}
    offset = 0
    blob = bytearray()
    for name, arr in tensors.items():
        nbytes = arr.nbytes
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + nbytes]}
        blob.extend(arr.tobytes())
        offset += nbytes
    hb = json.dumps(header).encode()
    with open(d / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(bytes(blob))
    (d / "config.json").write_text(json.dumps({
        "model_type": "tiny", "num_hidden_layers": 1, "hidden_size": 4,
    }))
    return d


# ---- File hashing ----------------------------------------------------------

def test_sha256_of_file_deterministic(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"hello world")
    h1 = _sha256_of_file(p)
    h2 = _sha256_of_file(p)
    assert h1 == h2
    assert h1 == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"


# ---- Manifest construction -------------------------------------------------

def test_build_manifest_includes_all_fields(tmp_path):
    d = _build_tiny_model_dir(tmp_path)
    m = build_manifest(d, publisher={"org": "test"})
    assert m.schema_version == "weightprobe-manifest-v1"
    assert m.model_dir == str(d)
    assert m.publisher == {"org": "test"}
    assert len(m.structural_hash) == 64  # sha256 hex
    # Both files (safetensors + config.json) recorded
    names = {f.name for f in m.files}
    assert "model.safetensors" in names
    assert "config.json" in names
    # Each file entry has size + sha256
    for f in m.files:
        assert f.size > 0
        assert len(f.sha256) == 64


def test_canonical_json_is_deterministic(tmp_path):
    """Canonical JSON should be byte-for-byte identical across calls."""
    d = _build_tiny_model_dir(tmp_path)
    m = build_manifest(d)
    j1 = m.canonical_json()
    j2 = m.canonical_json()
    assert j1 == j2
    # Sorted keys, no whitespace
    assert b" " not in j1
    parsed = json.loads(j1)
    assert list(parsed.keys()) == sorted(parsed.keys())


# ---- Sign + verify roundtrip ----------------------------------------------

@needs_crypto
def test_sign_verify_roundtrip(tmp_path):
    """A fresh keypair signs + verifies a manifest correctly."""
    d = _build_tiny_model_dir(tmp_path)
    priv, pub = generate_keypair()
    m = build_manifest(d)
    sig = sign_manifest(m, priv)
    assert len(sig) == 64  # ed25519 sig size
    ok = verify_signature(m.canonical_json(), sig, pub)
    assert ok is True


@needs_crypto
def test_verify_rejects_tampered_manifest(tmp_path):
    """Modifying the manifest after signing breaks verification."""
    d = _build_tiny_model_dir(tmp_path)
    priv, pub = generate_keypair()
    m = build_manifest(d)
    sig = sign_manifest(m, priv)
    # Tamper: change the structural_hash field
    tampered = m.canonical_json().replace(
        m.structural_hash[:8].encode(), b"deadbeef",
    )
    ok = verify_signature(tampered, sig, pub)
    assert ok is False


@needs_crypto
def test_verify_rejects_wrong_pubkey(tmp_path):
    """A different public key doesn't verify."""
    d = _build_tiny_model_dir(tmp_path)
    priv1, _pub1 = generate_keypair()
    _priv2, pub2 = generate_keypair()
    m = build_manifest(d)
    sig = sign_manifest(m, priv1)
    ok = verify_signature(m.canonical_json(), sig, pub2)
    assert ok is False


@needs_crypto
def test_write_signed_manifest_creates_files(tmp_path):
    """write_signed_manifest produces both files on disk."""
    d = _build_tiny_model_dir(tmp_path)
    priv, _pub = generate_keypair()
    mpath, spath = write_signed_manifest(d, priv)
    assert mpath.is_file()
    assert spath.is_file()
    assert mpath.name == "weightprobe-manifest.json"
    assert spath.name == "weightprobe-manifest.sig"


@needs_crypto
def test_verify_model_signature_full_flow(tmp_path):
    """End-to-end: sign a model dir, then verify it succeeds."""
    d = _build_tiny_model_dir(tmp_path)
    priv, pub = generate_keypair()
    write_signed_manifest(d, priv)
    ok, diag = verify_model_signature(d, pub)
    assert ok is True
    assert diag["signature_valid"] is True
    assert diag["file_mismatches"] == []


@needs_crypto
def test_verify_model_signature_detects_file_tamper(tmp_path):
    """Modifying a file after signing should be caught by hash check."""
    d = _build_tiny_model_dir(tmp_path)
    priv, pub = generate_keypair()
    write_signed_manifest(d, priv)
    # Tamper: append a byte to config.json
    cfg = d / "config.json"
    cfg.write_bytes(cfg.read_bytes() + b"\n")
    ok, diag = verify_model_signature(d, pub)
    assert ok is False
    assert diag["signature_valid"] is True   # signature itself OK
    assert len(diag["file_mismatches"]) == 1
    assert diag["file_mismatches"][0]["file"] == "config.json"
    assert diag["file_mismatches"][0]["issue"] == "hash_mismatch"


@needs_crypto
def test_verify_excludes_manifest_from_files(tmp_path):
    """The manifest+sig files themselves shouldn't appear in the manifest."""
    d = _build_tiny_model_dir(tmp_path)
    priv, _pub = generate_keypair()
    write_signed_manifest(d, priv)
    parsed = json.loads((d / "weightprobe-manifest.json").read_bytes())
    names = {f["name"] for f in parsed["files"]}
    assert "weightprobe-manifest.json" not in names
    assert "weightprobe-manifest.sig" not in names


# ---- AIBOM ------------------------------------------------------------------

def test_aibom_basic_structure(tmp_path):
    """AIBOM output is valid CycloneDX 1.6 structure."""
    d = _build_tiny_model_dir(tmp_path)
    bom = emit_aibom(d, include_scan_results=False)
    assert bom["bomFormat"] == "CycloneDX"
    assert bom["specVersion"] == "1.6"
    assert bom["serialNumber"].startswith("urn:uuid:")
    assert bom["version"] == 1
    assert "metadata" in bom
    assert len(bom["components"]) == 1
    comp = bom["components"][0]
    assert comp["type"] == "machine-learning-model"
    assert comp["name"] == d.name
    # Properties include weightprobe-specific keys
    prop_names = {p["name"] for p in comp["properties"]}
    assert "weightprobe.structural_hash" in prop_names
    assert "weightprobe.version" in prop_names


def test_aibom_metadata_has_tool(tmp_path):
    d = _build_tiny_model_dir(tmp_path)
    bom = emit_aibom(d, include_scan_results=False)
    tools = bom["metadata"]["tools"]
    assert any(t["name"] == "weightprobe" for t in tools)


def test_aibom_with_scan_results_runs(tmp_path):
    """With include_scan_results=True, spectral + payload-shape are run.
    The synthetic 4×4 tensor is below SVD min dim so spectral is no-op,
    but the call should not error."""
    d = _build_tiny_model_dir(tmp_path)
    bom = emit_aibom(d, include_scan_results=True)
    prop_names = {p["name"] for p in bom["components"][0]["properties"]}
    # At least one of the two analysis modes added properties.
    assert any(n.startswith("weightprobe.spectral") for n in prop_names)
    assert any(n.startswith("weightprobe.payload_shape") for n in prop_names)


def test_aibom_vulnerabilities_list_exists(tmp_path):
    """vulnerabilities is always a list (possibly empty for clean model)."""
    d = _build_tiny_model_dir(tmp_path)
    bom = emit_aibom(d)
    assert isinstance(bom["vulnerabilities"], list)


# ---- Keypair generation ----------------------------------------------------

@needs_crypto
def test_keypair_is_pem_encoded():
    """Generated keys are PEM-encoded ed25519."""
    priv, pub = generate_keypair()
    assert priv.startswith(b"-----BEGIN PRIVATE KEY-----")
    assert pub.startswith(b"-----BEGIN PUBLIC KEY-----")


@needs_crypto
def test_keypairs_are_unique():
    """Each generation produces a distinct keypair."""
    p1, _ = generate_keypair()
    p2, _ = generate_keypair()
    assert p1 != p2


# ---- Defects 8 and 9: files added after signing, and symlinked layouts ----
#
# Defect 8: verify-signed checked every file the manifest names but never
# listed the directory, so a file ADDED after signing (a loader.py beside
# signed weights) still verified as VALID.
# Defect 9: _enumerate_artifacts skipped symlinks, so on a HuggingFace cache
# snapshot (every file a symlink into blobs/) sign pinned no files at all and
# verify-signed stayed VALID however the weights behind the links changed.


def _sign(d: Path) -> bytes:
    priv, pub = generate_keypair()
    write_signed_manifest(d, priv)
    return pub


@needs_crypto
def test_verify_flags_a_file_added_after_signing(tmp_path):
    d = _build_tiny_model_dir(tmp_path)
    pub = _sign(d)
    (d / "loader.py").write_text("print('placeholder')\n")
    ok, diag = verify_model_signature(d, pub)
    assert ok is False
    assert diag["signature_valid"] is True
    assert {"file": "loader.py", "issue": "unexpected"} in diag["file_mismatches"]


@needs_crypto
def test_verify_flags_a_file_added_in_a_subdirectory(tmp_path):
    d = _build_tiny_model_dir(tmp_path)
    pub = _sign(d)
    (d / "scripts").mkdir()
    (d / "scripts" / "start.sh").write_text("echo placeholder\n")
    ok, diag = verify_model_signature(d, pub)
    assert ok is False
    assert {"file": "scripts/start.sh", "issue": "unexpected"} in diag["file_mismatches"]


@needs_crypto
def test_verify_ignores_the_paths_sign_excludes(tmp_path):
    """Noise that sign never pins must not make a valid model fail."""
    d = _build_tiny_model_dir(tmp_path)
    pub = _sign(d)
    (d / ".DS_Store").write_bytes(b"\x00")
    for sub in (".git", ".cache", "__pycache__", ".ipynb_checkpoints"):
        (d / sub).mkdir()
        (d / sub / "noise").write_text("x")
    ok, diag = verify_model_signature(d, pub)
    assert ok is True, diag
    assert diag["file_mismatches"] == []


def _build_hf_cache_snapshot(tmp_path: Path) -> tuple[Path, Path]:
    """The huggingface_hub cache layout: real files in blobs/, and a
    snapshot directory of relative symlinks pointing at them."""
    src = _build_tiny_model_dir(tmp_path)
    root = tmp_path / "models--org--tiny"
    blobs = root / "blobs"
    snap = root / "snapshots" / "0123abc"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    for f in src.iterdir():
        blob = blobs / (f.name + ".blob")
        blob.write_bytes(f.read_bytes())
        (snap / f.name).symlink_to(Path("..") / ".." / "blobs" / blob.name)
    return snap, blobs


@needs_crypto
def test_sign_pins_files_behind_symlinks(tmp_path):
    snap, _blobs = _build_hf_cache_snapshot(tmp_path)
    _sign(snap)
    parsed = json.loads((snap / "weightprobe-manifest.json").read_bytes())
    names = sorted(f["name"] for f in parsed["files"])
    assert names == ["config.json", "model.safetensors"]


@needs_crypto
def test_verify_detects_an_edit_behind_a_symlink(tmp_path):
    snap, blobs = _build_hf_cache_snapshot(tmp_path)
    pub = _sign(snap)
    blob = blobs / "model.safetensors.blob"
    data = bytearray(blob.read_bytes())
    data[-1] ^= 0xFF
    blob.write_bytes(bytes(data))
    ok, diag = verify_model_signature(snap, pub)
    assert ok is False
    assert [m["file"] for m in diag["file_mismatches"]] == ["model.safetensors"]
    assert diag["file_mismatches"][0]["issue"] == "hash_mismatch"


@needs_crypto
def test_sign_refuses_a_directory_with_nothing_to_pin(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    priv, _pub = generate_keypair()
    with pytest.raises(ValueError, match="no files"):
        write_signed_manifest(d, priv)
    assert not (d / "weightprobe-manifest.json").exists()


@needs_crypto
def test_verify_rejects_a_manifest_that_pins_no_files(tmp_path):
    """A validly signed manifest with an empty file list must not verify:
    it is what defect 9 produced on every symlinked layout."""
    d = tmp_path / "m"
    d.mkdir()
    priv, pub = generate_keypair()
    manifest = WeightprobeManifest(
        schema_version="weightprobe-manifest-v1", weightprobe_version="0.4.3",
        model_dir=str(d), structural_hash="0" * 64,
        created_at="2026-12-24T00:00:00Z", publisher={}, files=[],
    )
    (d / "weightprobe-manifest.json").write_bytes(manifest.canonical_json())
    (d / "weightprobe-manifest.sig").write_bytes(sign_manifest(manifest, priv))
    ok, diag = verify_model_signature(d, pub)
    assert diag["signature_valid"] is True
    assert ok is False
    assert {"file": None, "issue": "manifest_pins_no_files"} in diag["file_mismatches"]


@needs_crypto
def test_cli_verify_signed_exits_1_on_an_added_file(tmp_path, capsys):
    from weightprobe.cli import main
    d = _build_tiny_model_dir(tmp_path)
    priv, pub = generate_keypair()
    write_signed_manifest(d, priv)
    (tmp_path / "pub.pem").write_bytes(pub)
    assert main(["verify-signed", str(d), "--pubkey", str(tmp_path / "pub.pem")]) == 0
    (d / "loader.py").write_text("print('placeholder')\n")
    assert main(["verify-signed", str(d), "--pubkey", str(tmp_path / "pub.pem")]) == 1
    out = capsys.readouterr().out
    assert "INVALID" in out and "loader.py" in out and "unexpected" in out


# ---- Defect 11: content inside the excluded directories --------------------
# `sign` deliberately does not pin .git, .cache, __pycache__ or
# .ipynb_checkpoints, because that noise changes constantly and pinning it
# would fail a model that is merely in use. The defect was that
# `verify-signed` applied the SAME exclusion, so anything an attacker placed
# there was neither pinned nor reported, and the verdict stayed VALID.
#
# `__pycache__` is not inert: CPython runs a cached .pyc whose header matches
# the source's mtime and size without recompiling, so bytecode planted beside
# a pinned .py executes in place of it. The audit reproduced that end to end.

@needs_crypto
def test_verify_fails_on_bytecode_planted_in_pycache(tmp_path):
    d = _build_tiny_model_dir(tmp_path)
    (d / "modeling_demo.py").write_text("def build():\n    return 'original'\n")
    pub = _sign(d)

    cache = d / "__pycache__"
    cache.mkdir()
    (cache / "modeling_demo.cpython-312.pyc").write_bytes(b"\x00" * 32)

    ok, diag = verify_model_signature(d, pub)
    assert ok is False, (
        "planted bytecode left the model VALID: it executes in place of the "
        "pinned source"
    )
    assert diag["signature_valid"] is True
    issues = {(m["file"], m["issue"]) for m in diag["file_mismatches"]}
    assert ("__pycache__/modeling_demo.cpython-312.pyc",
            "unpinned_executable") in issues, diag["file_mismatches"]


@needs_crypto
@pytest.mark.parametrize("rel", [
    "__pycache__/mod.cpython-312.pyc",
    "__pycache__/mod.cpython-311.opt-1.pyc",
    ".cache/evil.so",
    ".git/hooks/post-checkout",
])
def test_verify_fails_on_executable_content_in_any_excluded_dir(tmp_path, rel):
    d = _build_tiny_model_dir(tmp_path)
    pub = _sign(d)
    target = d / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"placeholder\n")

    ok, diag = verify_model_signature(d, pub)
    assert ok is False, f"{rel} left the model VALID"
    assert any(m["issue"] == "unpinned_executable" for m in diag["file_mismatches"])


@needs_crypto
def test_verify_reports_unpinned_noise_without_failing(tmp_path):
    """Inert noise must not fail the model, but must not be invisible either."""
    d = _build_tiny_model_dir(tmp_path)
    pub = _sign(d)
    (d / ".git").mkdir()
    (d / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (d / ".cache").mkdir()
    (d / ".cache" / "notes.txt").write_text("x")

    ok, diag = verify_model_signature(d, pub)
    assert ok is True, diag
    assert diag["file_mismatches"] == []
    assert sorted(diag["unpinned_paths"]) == [".cache/notes.txt", ".git/HEAD"], (
        "excluded content must still be listed, so verify-signed never "
        "reports on a directory region without saying it skipped it"
    )


@needs_crypto
def test_verify_still_passes_a_clean_model_with_no_excluded_dirs(tmp_path):
    d = _build_tiny_model_dir(tmp_path)
    pub = _sign(d)
    ok, diag = verify_model_signature(d, pub)
    assert ok is True, diag
    assert diag["unpinned_paths"] == []
