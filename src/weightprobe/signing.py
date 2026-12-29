"""weightprobe signing + AIBOM modes.

Two complementary integrations with public ML supply-chain standards:

1. **`weightprobe sign` / `weightprobe verify-signed`**: an OpenSSF
   Model-Signing-style manifest and ed25519 signature.

   Produces a manifest file `weightprobe-manifest.json` next to the model
   that contains:
     - structural hash (from `weightprobe hash`)
     - per-file SHA-256 hashes
     - weightprobe version + timestamp
     - publisher metadata (a JSON object)
   and a signature file `weightprobe-manifest.sig` containing an ed25519
   signature over the canonical JSON of the manifest.

   This is a *minimum-viable* implementation aligned with OpenSSF Model
   Signing's data model (see https://github.com/sigstore/model-transparency)
   without the Sigstore/Fulcio dependency. Full Sigstore integration is
   out of scope.

2. **`weightprobe aibom`**: OWASP CycloneDX-1.6 AI BOM emission.

   Produces a CycloneDX JSON document
   (https://cyclonedx.org/specification/overview/#ai-bom) describing the
   model and every file it ships. Includes weightprobe scan results
   (spectral, payload-shape) as properties and vulnerability records so
   downstream tooling can ingest provenance and risk signals from the same
   artifact.

Together these two modes cover the two halves of the AI supply-chain
attestation story: cryptographic provenance (signing) and a machine-readable
risk surface (AIBOM).

Manifest compatibility: the manifest layout and its canonical form are
unchanged since 0.5.0, so a manifest signed by 0.5.0 on an unchanged flat
directory still verifies. What changed is which directory entries are
compared against it (see `_survey`).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import secrets
import stat
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from weightprobe import _fs
from weightprobe.errors import CouldNotRead, WeightprobeError
from weightprobe.hash import compute_hash


# ---- Manifest data structures ----------------------------------------------

@dataclass
class FileEntry:
    name: str
    size: int
    sha256: str

    def to_dict(self) -> dict:
        return {"name": self.name, "size": self.size, "sha256": self.sha256}


@dataclass
class WeightprobeManifest:
    schema_version: str
    weightprobe_version: str
    model_dir: str
    structural_hash: str
    created_at: str
    publisher: dict
    files: list[FileEntry] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "weightprobe_version": self.weightprobe_version,
            "model_dir": self.model_dir,
            "structural_hash": self.structural_hash,
            "created_at": self.created_at,
            "publisher": self.publisher,
            "files": [f.to_dict() for f in self.files],
        }

    def canonical_json(self) -> bytes:
        """Deterministic JSON serialization for signing: sorted keys, no
        whitespace, UTF-8. Unchanged since 0.5.0, which is what keeps older
        signatures verifiable."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---- File hashing ----------------------------------------------------------

# Opening never blocks: a name that was a regular file when the directory was
# walked may be a fifo or a device by the time it is opened. The descriptor is
# checked before anything is read.
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOCTTY", 0)
    | getattr(os, "O_BINARY", 0)
)


def _hash_file(path: Path | str, *, chunk_size: int = 8 * 1024 * 1024) -> tuple[int, str]:
    """(size, sha256 hex) of one regular file, read through one descriptor.

    Raises CouldNotRead when the file cannot be opened or read, or is not a
    regular file.
    """
    shown = os.fspath(path)
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError as exc:
        raise CouldNotRead(f"cannot read {shown}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise CouldNotRead(f"cannot read {shown!r}: not a valid path ({exc})") from exc
    try:
        try:
            mode = os.fstat(fd).st_mode
        except OSError as exc:
            raise CouldNotRead(f"cannot read {shown}: {exc.strerror or exc}") from exc
        if not stat.S_ISREG(mode):
            raise CouldNotRead(f"cannot read {shown}: not a regular file")
        h = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, "rb", closefd=False) as f:
                while True:
                    buf = f.read(chunk_size)
                    if not buf:
                        break
                    size += len(buf)
                    h.update(buf)
        except OSError as exc:
            raise CouldNotRead(f"cannot read {shown}: {exc.strerror or exc}") from exc
        return size, h.hexdigest()
    finally:
        os.close(fd)


def _sha256_of_file(path: Path) -> str:
    return _hash_file(path)[1]


# ---- What a model directory holds -----------------------------------------

_MANIFEST_NAME = "weightprobe-manifest.json"
_SIG_NAME = "weightprobe-manifest.sig"

# The manifest and the signature are the inputs of verification, so they are
# never pinned. That applies at the top level of the model directory only: a
# file of the same name deeper down is shipped content like any other, and
# used to be skipped silently (QA E04, T16).
_TOP_LEVEL_ONLY_NAMES = frozenset({_MANIFEST_NAME, _SIG_NAME})

# Paths that are never part of a model's shipped content. Everything else is
# hashed. Defect 1 in docs/10: this used to be a suffix ALLOW-list of
# {.safetensors, .json, .txt, .tokenizer, .model}, which excluded every weight
# format this project cares about: params_shard_*.bin (MLC/WebLLM), .onnx,
# .onnx_data, .gguf, PyTorch .bin. On a WebLLM or ONNX directory `sign` hashed
# the configs and the tokenizer and pinned NONE of the actual weights, while
# `verify-signed` still reported VALID.
#
# An allow-list of formats cannot keep pace with model formats, and a
# deny-list of known-irrelevant paths can. Files with an excluded name are not
# pinned at any depth, but verify-signed lists them as not verified.
_EXCLUDED_NAMES = frozenset({".DS_Store"})

# Real directories that are not descended for pinning. A symlink with one of
# these names is walked like any other directory link (QA S01): the walk only
# prunes real directories, so `__pycache__ -> ../elsewhere` is compared.
_EXCLUDED_DIRS = frozenset({".git", ".cache", "__pycache__", ".ipynb_checkpoints"})

# Suffixes that a runtime loads and runs. Defect 11: `sign` does not pin the
# directories above, because that noise changes whenever the model is used and
# pinning it would fail a model that is merely in use. `verify-signed` applied
# the same exclusion, so content planted there was neither pinned nor
# reported and the verdict stayed VALID.
#
# `__pycache__` is the dangerous case and it is not inert. CPython runs a
# cached .pyc whose header records the source's mtime and size without
# recompiling, so bytecode planted next to a pinned .py executes in place of
# it. Any repository loaded with `trust_remote_code=True` ships exactly that
# kind of .py. The audit reproduced the execution end to end against a VALID
# verdict, so verification now fails on loadable content in these
# directories while inert noise is only listed.
_EXECUTABLE_SUFFIXES = {".pyc", ".pyo", ".so", ".dylib", ".dll", ".pyd"}

# Directory entries that cannot be pinned, by the issue name verify-signed
# reports for them. A dangling link becomes a loadable file the moment its
# target appears, a loop or a special file has no content to hash, so none of
# them may leave a verdict VALID.
_ISSUE_FOR_KIND = {
    _fs.KIND_DANGLING_SYMLINK: "dangling_symlink",
    _fs.KIND_SYMLINK_LOOP: "symlink_loop",
    _fs.KIND_SPECIAL: "special_file",
}


@dataclass
class _Survey:
    """One look at a model directory, shared by sign, verify-signed, aibom.

    artifacts  (name, path) for every file sign pins
    unpinned   (name, path) for files deliberately not pinned: content of the
               excluded real directories, .DS_Store files, and special files
               inside the excluded directories
    problems   (name, issue) for entries that cannot be pinned (see
               _ISSUE_FOR_KIND)
    """
    artifacts: list[tuple[str, Path]]
    unpinned: list[tuple[str, Path]]
    problems: list[tuple[str, str]]


def _survey(model_dir: Path | str) -> _Survey:
    """Walk model_dir through `weightprobe._fs.walk` and sort every entry.

    Two walks: one that prunes the excluded real directories (what sign
    pins), and one that does not (what lies in those directories, so that no
    region of the directory goes unexamined by both). Directory symlinks are
    followed and their content is named by the link path.

    Raises CouldNotRead when model_dir does not exist, is not a directory, or
    holds a directory that cannot be listed.
    """
    model_dir = Path(model_dir)
    pruned = _fs.walk(model_dir, prune=_EXCLUDED_DIRS)
    everything = _fs.walk(model_dir)

    artifacts: list[tuple[str, Path]] = []
    unpinned: list[tuple[str, Path]] = []
    problems: list[tuple[str, str]] = []
    seen: set[str] = set()
    for e in pruned:
        seen.add(e.rel)
        if e.rel in _TOP_LEVEL_ONLY_NAMES:
            continue
        if e.kind != _fs.KIND_FILE:
            problems.append((e.rel, _ISSUE_FOR_KIND[e.kind]))
        elif e.rel.rsplit("/", 1)[-1] in _EXCLUDED_NAMES:
            unpinned.append((e.rel, e.path))
        else:
            artifacts.append((e.rel, e.path))
    for e in everything:
        if e.rel in seen:
            continue
        # Inside an excluded real directory.
        if e.kind in (_fs.KIND_DANGLING_SYMLINK, _fs.KIND_SYMLINK_LOOP):
            problems.append((e.rel, _ISSUE_FOR_KIND[e.kind]))
        else:
            # Regular files and, for example, the socket git's fsmonitor
            # keeps in .git: listed, and checked by _is_loadable.
            unpinned.append((e.rel, e.path))
    unpinned.sort(key=lambda item: item[0])
    problems.sort()
    return _Survey(artifacts=artifacts, unpinned=unpinned, problems=problems)


def _unpinned_paths(model_dir: Path) -> list[tuple[str, Path]]:
    """(manifest name, path) for files `_artifact_paths` deliberately skips.

    The complement of `_artifact_paths` within the same directory, so no
    region of the directory goes unexamined by both. Weightprobe's own
    security policy treats reporting a clean result on input it did not
    actually read as a vulnerability, which is what silence here amounted to.
    """
    return _survey(model_dir).unpinned


def _is_loadable(name: str, path: Path | None = None) -> bool:
    """Would a runtime execute this file where it sits?"""
    parts = name.split("/")
    leaf = parts[-1]
    dot = leaf.rfind(".")
    if dot > 0 and leaf[dot:].lower() in _EXECUTABLE_SUFFIXES:
        return True
    # git runs anything dropped in hooks/, whatever it is named, and a model
    # directory may hold a repository at any depth (QA E03).
    return any(parts[i] == ".git" and parts[i + 1] == "hooks"
               for i in range(len(parts) - 1))


def _artifact_paths(model_dir: Path) -> list[tuple[str, Path]]:
    """(manifest name, path) for every shipped file under model_dir,
    excluding only VCS/editor noise and weightprobe's own top-level manifest
    and signature. `sign` pins exactly this set, and `verify-signed` compares
    the directory against it, so the two can never disagree about what
    counts.

    Defect 9 in docs/10: symlinks used to be skipped. On a HuggingFace cache
    snapshot every file is a symlink into ../../blobs/, so `sign` pinned no
    files and `verify-signed` stayed VALID however the weights changed. A
    symlink to a regular file is pinned under the link's name, with the hash
    of the file it points to, because that is what a model loader reads.
    Directory symlinks are followed too (QA S02, S03), and the files below
    them are pinned by their link path.
    """
    return _survey(model_dir).artifacts


def _enumerate_artifacts(model_dir: Path, survey: _Survey | None = None) -> list[FileEntry]:
    """Hash every shipped file under model_dir (see `_artifact_paths`).

    Note for callers upgrading: manifests built before 0.4.0 did not cover
    weight files, and manifests built before 0.5.0 on a symlinked layout
    pinned nothing, so signatures made against either must be regenerated.
    """
    if survey is None:
        survey = _survey(model_dir)
    out = []
    for name, path in survey.artifacts:
        size, digest = _hash_file(path)
        out.append(FileEntry(name=name, size=size, sha256=digest))
    return out


# ---- Keys ------------------------------------------------------------------

class _BadKey(ValueError):
    """A key that cannot be used. The CLI names the key file."""


def _load_private_key(private_key_pem: bytes):
    """The ed25519 private key in a PEM, or _BadKey saying why not."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    try:
        sk = serialization.load_pem_private_key(private_key_pem, password=None)
    except TypeError as exc:
        # cryptography raises TypeError for an encrypted key without a password.
        raise _BadKey(
            "private key is encrypted: sign needs an unencrypted PKCS8 ed25519 key"
        ) from exc
    except (ValueError, UnsupportedAlgorithm) as exc:
        if b"PUBLIC KEY" in private_key_pem:
            raise _BadKey(
                "this is a public key: sign needs the private key "
                "(the --priv file written by keygen)"
            ) from exc
        raise _BadKey(f"not a PEM private key ({_first_line(exc)})") from exc
    if not isinstance(sk, Ed25519PrivateKey):
        raise _BadKey("private key must be ed25519")
    return sk


def _load_public_key(public_key_pem: bytes):
    """The ed25519 public key in a PEM, or _BadKey saying why not."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        pk = serialization.load_pem_public_key(public_key_pem)
    except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
        if b"PRIVATE KEY" in public_key_pem:
            raise _BadKey(
                "this is a private key: verify-signed needs the public key "
                "(the --pub file written by keygen)"
            ) from exc
        raise _BadKey(f"not a PEM public key ({_first_line(exc)})") from exc
    if not isinstance(pk, Ed25519PublicKey):
        raise _BadKey("public key must be ed25519")
    return pk


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return text[0] if text else type(exc).__name__


# ---- Sign / verify ---------------------------------------------------------

class SignRefused(ValueError):
    """sign will not write a manifest for this directory. The message says
    why. A ValueError, as the refusals of earlier versions were."""


def build_manifest(
    model_dir: Path | str,
    *,
    publisher: Optional[dict] = None,
    survey: _Survey | None = None,
) -> WeightprobeManifest:
    """Build a manifest for the given model_dir. No signing yet.

    Raises CouldNotRead when model_dir is missing, cannot be listed, or holds
    a file that cannot be read or hashed.
    """
    from weightprobe import __version__
    model_dir = Path(model_dir)
    if survey is None:
        survey = _survey(model_dir)
    try:
        digest, _fp = compute_hash(model_dir)
    except ValueError as exc:
        # A malformed weight file is input that could not be read, not a
        # refusal to sign (exit 2, not exit 1).
        raise CouldNotRead(f"cannot hash {model_dir}: {exc}") from exc
    files = _enumerate_artifacts(model_dir, survey)
    return WeightprobeManifest(
        schema_version="weightprobe-manifest-v1",
        weightprobe_version=__version__,
        model_dir=str(model_dir),
        structural_hash=digest,
        created_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        publisher=publisher or {},
        files=files,
    )


def sign_manifest(manifest: WeightprobeManifest, private_key_pem: bytes) -> bytes:
    """Sign the manifest's canonical JSON with an ed25519 private key.
    Returns the raw 64-byte signature. Caller writes it next to the manifest.
    Raises ValueError for a key that is not an unencrypted ed25519 key."""
    return _load_private_key(private_key_pem).sign(manifest.canonical_json())


def verify_signature(
    manifest_bytes: bytes, signature: bytes, public_key_pem: bytes,
) -> bool:
    """Verify a signature over canonical manifest bytes.
    Returns True iff valid, False otherwise. Raises ValueError only for a
    public key that cannot be used."""
    return _signature_ok(_load_public_key(public_key_pem), manifest_bytes, signature)


def _signature_ok(public_key, manifest_bytes: bytes, signature: bytes) -> bool:
    from cryptography.exceptions import InvalidSignature
    try:
        public_key.verify(signature, manifest_bytes)
        return True
    except InvalidSignature:
        return False


def _check_output_name(model_dir: Path, name: str) -> Path:
    """Refuse to write `name` when it exists as anything but a regular file.

    A planted symlink would otherwise make sign overwrite whatever it points
    at, outside the model directory (QA S05).
    """
    target = model_dir / name
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return target
    if stat.S_ISLNK(st.st_mode):
        raise SignRefused(
            f"{target} is a symlink: refusing to write the {name} through it. "
            "Remove the link and sign again"
        )
    if not stat.S_ISREG(st.st_mode):
        raise SignRefused(f"{target} exists and is not a regular file")
    return target


def _replace_file(model_dir: Path, name: str, data: bytes) -> Path:
    """Write `data` to model_dir/name through a new temporary file in the
    same directory and os.replace(). The name is replaced, never written
    through, so a link planted at it is swapped out, not followed."""
    target = _check_output_name(model_dir, name)
    tmp = model_dir / f".{name}.{secrets.token_hex(8)}.tmp"
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
             | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_BINARY", 0))
    try:
        fd = os.open(tmp, flags, 0o644)
    except OSError as exc:
        raise WeightprobeError(
            f"cannot write {target}: {exc.strerror or exc}") from exc
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            os.close(fd)
        _check_output_name(model_dir, name)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _problem_list(problems: list[tuple[str, str]], limit: int = 5) -> str:
    shown = ", ".join(f"{name} ({issue})" for name, issue in problems[:limit])
    if len(problems) > limit:
        shown += f", and {len(problems) - limit} more"
    return shown


def write_signed_manifest(
    model_dir: Path | str,
    private_key_pem: bytes,
    *,
    publisher: Optional[dict] = None,
    report: Optional[dict] = None,
) -> tuple[Path, Path]:
    """Build manifest, sign it, write both files next to the model.
    Returns (manifest_path, signature_path).

    Raises SignRefused (a ValueError) when the key cannot be used, when the
    directory holds nothing to pin, or entries that cannot be pinned
    (dangling symlinks, symlink loops, special files), or when the manifest
    or signature name is already a symlink. Raises CouldNotRead when the
    directory or a file in it cannot be read.

    report: if given, filled with "n_files", "unpinned" (names not pinned)
    and "unpinned_executable" (the subset verify-signed will reject).
    """
    # The key first: a missing extra or an unusable key is reported before
    # the model is walked and hashed, which can take minutes.
    try:
        sk = _load_private_key(private_key_pem)
    except _BadKey as exc:
        raise SignRefused(str(exc)) from exc
    model_dir = Path(model_dir)
    survey = _survey(model_dir)
    if survey.problems:
        raise SignRefused(
            f"{model_dir} holds entries that cannot be pinned: "
            f"{_problem_list(survey.problems)}. verify-signed would report "
            "them, so fix or remove them and sign again"
        )
    if not survey.artifacts:
        # A manifest that pins nothing verifies as VALID whatever the
        # directory holds (defect 9 in docs/10), so never write one.
        raise SignRefused(
            f"no files to sign in {model_dir}: refusing to write a manifest "
            "that pins nothing"
        )
    for name in (_MANIFEST_NAME, _SIG_NAME):
        _check_output_name(model_dir, name)

    manifest = build_manifest(model_dir, publisher=publisher, survey=survey)
    canonical = manifest.canonical_json()
    sig = sk.sign(canonical)

    mpath = _replace_file(model_dir, _MANIFEST_NAME, canonical)
    spath = _replace_file(model_dir, _SIG_NAME, sig)
    if report is not None:
        report["n_files"] = len(manifest.files)
        report["unpinned"] = [name for name, _ in survey.unpinned]
        report["unpinned_executable"] = [
            name for name, path in survey.unpinned if _is_loadable(name, path)]
    return mpath, spath


# Bounds on what verify-signed reads into memory. A manifest pins about 120
# bytes per file, so 64 MiB is half a million files.
_MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_MAX_SIGNATURE_BYTES = 4096


def _read_verification_input(path: Path, limit: int) -> tuple[Optional[bytes], Optional[str]]:
    """(bytes, None), or (None, "missing"), or (None, reason it is malformed).

    A name that does not exist (or is a dangling link) is "missing". A name
    that exists but cannot be read raises CouldNotRead (exit 2).
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None, "missing"
    except OSError as exc:
        raise CouldNotRead(f"cannot read {path}: {exc.strerror or exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        return None, "not a regular file"
    if st.st_size > limit:
        return None, f"larger than {limit} bytes"
    return _fs.read_bytes(path), None


def _valid_entry_name(name: object) -> bool:
    if not isinstance(name, str) or not name or "\0" in name or "\\" in name:
        return False
    parts = name.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def _parse_manifest(m_bytes: bytes) -> tuple[Optional[list[dict]], Optional[str]]:
    """(entries, None) for a manifest whose structure is usable, or
    (None, reason). Entry names must be relative paths inside the model
    directory, so that nothing outside it is ever opened."""
    try:
        parsed = json.loads(m_bytes.decode("utf-8"))
    except UnicodeDecodeError as exc:
        return None, f"not valid UTF-8 ({exc.reason} at byte {exc.start})"
    except RecursionError:
        return None, "JSON nested too deeply to parse"
    except ValueError as exc:
        return None, f"not valid JSON ({_first_line(exc)})"
    if not isinstance(parsed, dict):
        return None, "not a JSON object"
    entries = parsed.get("files", [])
    if not isinstance(entries, list):
        return None, '"files" is not a list'
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return None, f"files[{i}] is not an object"
        if not _valid_entry_name(entry.get("name")):
            return None, f"files[{i}] has no usable relative name"
        if not isinstance(entry.get("sha256"), str):
            return None, f"files[{i}] has no sha256 string"
    return entries, None


def load_manifest(model_dir: Path | str) -> tuple[bytes, dict, bytes]:
    """Load the canonical manifest bytes + parsed dict + signature bytes.
    Raises CouldNotRead when either file is missing, unreadable or the
    manifest is not JSON. verify_model_signature reports those cases as
    issues instead."""
    model_dir = Path(model_dir)
    m_bytes = _fs.read_bytes(model_dir / _MANIFEST_NAME)
    s_bytes = _fs.read_bytes(model_dir / _SIG_NAME)
    parsed = _fs.read_json(model_dir / _MANIFEST_NAME)
    return m_bytes, parsed, s_bytes


def _require_directory(model_dir: Path) -> None:
    try:
        st = os.stat(model_dir)
    except FileNotFoundError as exc:
        raise CouldNotRead(f"no such directory: {model_dir}") from exc
    except OSError as exc:
        raise CouldNotRead(f"cannot read directory {model_dir}: {exc.strerror or exc}") from exc
    except ValueError as exc:
        raise CouldNotRead(f"cannot read directory {model_dir!r}: not a valid path ({exc})") from exc
    if not stat.S_ISDIR(st.st_mode):
        raise CouldNotRead(f"not a directory: {model_dir}")


def verify_model_signature(
    model_dir: Path | str, public_key_pem: bytes,
) -> tuple[bool, dict]:
    """Verify all of:
      (a) the manifest and the signature exist and the manifest parses
          (issues "manifest_missing", "signature_missing",
          "manifest_malformed", "signature_malformed")
      (b) the signature is valid for the manifest bytes on disk
      (c) the per-file sha256 hashes in the manifest match the actual files
          ("hash_mismatch", "missing", "unreadable")
      (d) the directory holds no file the manifest does not name
          ("unexpected"), using the same exclusions `sign` uses
      (e) the manifest pins at least one file ("manifest_pins_no_files")
      (f) no file a runtime would execute sits in a directory `sign` skips
          ("unpinned_executable"). Inert files there are listed in
          `unpinned_paths` rather than failing the model.
      (g) every entry could be pinned and every directory listed
          ("dangling_symlink", "symlink_loop", "special_file",
          "directory_unlistable")
    Returns (overall_ok, diagnostic_dict). overall_ok is True only when the
    signature is valid and no issue was found.

    Raises CouldNotRead when model_dir is not a directory or the manifest or
    signature exists but cannot be read, and ValueError for a public key that
    cannot be used. Everything else is an issue in the verdict.

    (d) is defect 8 in docs/10: only (b) and (c) used to be checked, so a
    file ADDED after signing, such as a loader.py beside signed weights,
    still verified as VALID. (e) closes the empty manifests defect 9 wrote
    on symlinked layouts. (f) is defect 11: (d) compared the directory
    against the manifest using the same exclusions `sign` uses, so a
    `__pycache__` entry was outside the comparison altogether and planted
    bytecode ran against a VALID verdict. (g) is QA S01 to S04 and
    EX-verify-signed: content behind a directory symlink, a dangling link,
    and a directory that could not be listed all used to verify VALID.
    """
    model_dir = Path(model_dir)
    _require_directory(model_dir)
    public_key = _load_public_key(public_key_pem)

    issues: list[dict] = []
    diag: dict = {
        "signature_valid": False,
        "file_mismatches": issues,
        "unpinned_paths": [],
    }

    m_bytes, m_problem = _read_verification_input(model_dir / _MANIFEST_NAME, _MAX_MANIFEST_BYTES)
    s_bytes, s_problem = _read_verification_input(model_dir / _SIG_NAME, _MAX_SIGNATURE_BYTES)
    entries: Optional[list[dict]] = None
    if m_problem == "missing":
        issues.append({"file": _MANIFEST_NAME, "issue": "manifest_missing"})
    elif m_problem is not None:
        issues.append({"file": _MANIFEST_NAME, "issue": "manifest_malformed",
                       "detail": m_problem})
    else:
        entries, why = _parse_manifest(m_bytes)
        if entries is None:
            issues.append({"file": _MANIFEST_NAME, "issue": "manifest_malformed",
                           "detail": why})
    if s_problem == "missing":
        issues.append({"file": _SIG_NAME, "issue": "signature_missing"})
    elif s_problem is not None:
        issues.append({"file": _SIG_NAME, "issue": "signature_malformed",
                       "detail": s_problem})
    if entries is None:
        # Nothing to compare the directory against.
        return False, diag
    if s_bytes is not None:
        diag["signature_valid"] = _signature_ok(public_key, m_bytes, s_bytes)

    if not entries:
        issues.append({"file": None, "issue": "manifest_pins_no_files"})
    pinned = {entry["name"] for entry in entries}

    try:
        survey: Optional[_Survey] = _survey(model_dir)
    except CouldNotRead as exc:
        # The directory cannot be fully listed, so files added to it cannot
        # be ruled out. Never VALID. The pinned files are still checked by
        # name below.
        issues.append({"file": None, "issue": "directory_unlistable",
                       "detail": str(exc)})
        survey = None

    present: Optional[dict[str, Path]] = None
    if survey is not None:
        present = dict(survey.artifacts)
        for name in present:
            if name not in pinned:
                issues.append({"file": name, "issue": "unexpected"})
        for name, issue in survey.problems:
            issues.append({"file": name, "issue": issue})
        for name, path in survey.unpinned:
            if _is_loadable(name, path):
                issues.append({"file": name, "issue": "unpinned_executable"})
            else:
                diag["unpinned_paths"].append(name)

    for entry in entries:
        name = entry["name"]
        if present is not None:
            path = present.get(name)
            if path is None:
                issues.append({"file": name, "issue": "missing"})
                continue
        else:
            path = model_dir.joinpath(*name.split("/"))
        try:
            _size, actual = _hash_file(path)
        except CouldNotRead as exc:
            if present is None and isinstance(exc.__cause__, FileNotFoundError):
                issues.append({"file": name, "issue": "missing"})
            else:
                issues.append({"file": name, "issue": "unreadable", "detail": str(exc)})
            continue
        if actual != entry["sha256"]:
            issues.append({
                "file": name, "issue": "hash_mismatch",
                "expected": entry["sha256"], "actual": actual,
            })
    overall = diag["signature_valid"] and not issues
    return overall, diag


# ---- AIBOM (OWASP CycloneDX 1.6) emission ----------------------------------

def _shape_key(shape) -> Optional[tuple]:
    try:
        return tuple(int(x) for x in shape)
    except (TypeError, ValueError):
        return None


def _tensor_sources(fp: dict) -> dict[tuple[str, Optional[tuple]], list[str]]:
    """(tensor name, shape) to the safetensors files that hold it, in file
    order, from the structural fingerprint."""
    out: dict[tuple[str, Optional[tuple]], list[str]] = defaultdict(list)
    for st in fp.get("safetensors") or []:
        if not isinstance(st, dict):
            continue
        fname = st.get("filename")
        for t in st.get("tensors") or []:
            if (isinstance(t, (list, tuple)) and len(t) >= 2
                    and isinstance(t[0], str)):
                out[(t[0], _shape_key(t[1]))].append(str(fname))
    return out


def _attributed(records, sources: dict[tuple[str, Optional[tuple]], list[str]],
                not_scored: Iterable[tuple[str, str]] = ()):
    """(record, source file or None, candidate files) for every per-tensor
    record.

    A record that carries its own file (a `file` or `source_file`
    attribute) is taken at its word. Otherwise it is matched on its name and
    shape against the files the structural fingerprint lists, less the
    (file, name) pairs the sub-scan reports it did not score (`not_scored`).
    Shape matters: spectral skips tensors that are not 2-D, so a 1-D tensor
    of the same name in another file must not take the record (QA A15).

    One candidate file: that file. As many records of a (name, shape) as
    candidate files: each file gave exactly one record (a safetensors header
    holds a name once), and the sub-scans read files in the same sorted order
    as the fingerprint, so the k-th record is the k-th file. Anything else is
    ambiguous: the source is None and the candidates are returned, so the
    record names no file rather than a guessed one.
    """
    records = list(records)
    skip = {(str(f), str(n)) for f, n in not_scored}

    def own_file(t):
        return getattr(t, "file", None) or getattr(t, "source_file", None)

    def key(t):
        return (t.name, _shape_key(getattr(t, "shape", None)))

    counts: dict = defaultdict(int)
    for t in records:
        if not own_file(t):
            counts[key(t)] += 1
    seen: dict = defaultdict(int)
    for t in records:
        f = own_file(t)
        if f:
            yield t, str(f), [str(f)]
            continue
        k = key(t)
        cands = [c for c in sources.get(k, []) if (c, t.name) not in skip]
        i = seen[k]
        seen[k] += 1
        if cands and len(cands) == counts[k]:
            yield t, cands[i], cands
        else:
            yield t, None, cands


def _unique_ref(base: str, used: set[str]) -> str:
    ref, n = base, 1
    while ref in used:
        n += 1
        ref = f"{base}#{n}"
    used.add(ref)
    return ref


def emit_aibom(
    model_dir: Path | str,
    *,
    include_scan_results: bool = True,
) -> dict:
    """Emit an OWASP CycloneDX-1.6 AIBOM JSON for the given model directory.

    Includes:
      - bom-format / specVersion / serialNumber / metadata
      - components[].type=machine-learning-model with one nested file
        component per shipped file, and properties
      - vulnerabilities[]: one record for every tensor whose suspicion is at
        or above the flag threshold of the mode that scored it (spectral
        0.40, payload-shape 0.70), over all tensors

    Every bom-ref is unique within the document: file components are named
    by their relative path, and tensor records by the scan, the source file
    and the tensor name. The source file is matched on tensor name and
    shape (see _attributed). When that match is ambiguous the record names
    no file, and its description lists the files it may come from.

    A sub-scan that fails does not fail the BOM. Its error is stored in the
    `weightprobe.<scan>_error` property, which the CLI also prints.

    Raises CouldNotRead when model_dir is missing, cannot be listed, or holds
    a file that cannot be hashed, and WeightprobeError when it holds no file
    to inventory.

    Args:
        include_scan_results: if True, runs spectral + payload-shape and
            attaches results as CycloneDX `properties` + `vulnerabilities`.
            Set False for fast metadata-only emission.
    """
    from weightprobe import __version__
    model_dir = Path(model_dir)
    survey = _survey(model_dir)
    if not survey.artifacts:
        # A BOM with no file components attests nothing, and read as an
        # inventory it says the model ships no files.
        raise WeightprobeError(
            f"no files to inventory in {model_dir}: refusing to emit an empty AI BOM")
    digest, fp = compute_hash(model_dir)
    files = _enumerate_artifacts(model_dir, survey)
    serial = "urn:uuid:" + str(uuid.uuid4())
    used_refs: set[str] = set()

    component: dict = {
        "type": "machine-learning-model",
        "bom-ref": _unique_ref("model:" + digest[:16], used_refs),
        # resolve(): `aibom .` must name the directory, not the empty string.
        "name": model_dir.resolve().name or str(model_dir.resolve()),
        "version": "unknown",
        # Defect 2 in docs/10: this used to be `[...][:5]` over path-sorted
        # files with the filenames dropped, so a CycloneDX consumer received
        # five digests it could not attribute to anything.
        #
        # A machine-learning-model spanning many files has no single content
        # hash, so `hashes` does not belong on the parent at all. Each file is
        # modelled as a nested `file` component carrying its own name, size and
        # digest, which is both attributable and complete. The model-level
        # structural digest stays in `properties` below. The bom-ref comes
        # from the path, not the digest: two files with the same bytes are
        # still two components (QA A09).
        "components": [
            {
                "type": "file",
                "bom-ref": _unique_ref("file:" + entry.name, used_refs),
                "name": entry.name,
                "hashes": [{"alg": "SHA-256", "content": entry.sha256}],
                "properties": [
                    {"name": "weightprobe.size_bytes", "value": str(entry.size)},
                ],
            }
            for entry in files
        ],
        "properties": [
            {"name": "weightprobe.structural_hash", "value": digest},
            {"name": "weightprobe.version", "value": __version__},
            {"name": "weightprobe.total_tensors", "value": str(fp.get("total_tensors", 0))},
            {"name": "weightprobe.has_adapter", "value": str(bool(fp.get("has_adapter")))},
            {"name": "weightprobe.n_safetensors_files", "value": str(len(fp.get("safetensors", [])))},
            {"name": "weightprobe.n_files_pinned", "value": str(len(files))},
        ],
    }
    if survey.problems:
        # Entries that have no content to inventory. Named, so the BOM never
        # implies it covers the whole directory when it does not.
        component["properties"].append(
            {"name": "weightprobe.not_inventoried",
             "value": _problem_list(survey.problems, limit=len(survey.problems))})

    vulnerabilities: list[dict] = []
    if include_scan_results:
        sources = _tensor_sources(fp)
        try:
            from weightprobe.spectral import (
                DEFAULT_FLAG_THRESHOLD as spectral_threshold,
                compute_spectral_fingerprint,
            )
            sf = compute_spectral_fingerprint(model_dir)
            component["properties"].extend([
                {"name": "weightprobe.spectral_aggregate",
                 "value": f"{sf.aggregate_suspicion:.4f}"},
                {"name": "weightprobe.spectral_high_count",
                 "value": str(sf.n_tensors_high_suspicion)},
            ])
            if sf.n_tensors_undecodable:
                # Tensors spectral could not read: the aggregate above does
                # not cover them, so say so rather than imply full coverage.
                component["properties"].append(
                    {"name": "weightprobe.spectral_undecodable_count",
                     "value": str(sf.n_tensors_undecodable)})
            # Tensors spectral could not decode gave no record, so their
            # files are not candidates for the records it did give.
            undecodable = [
                (u.get("file"), u.get("name"))
                for u in (getattr(sf, "tensors_undecodable", None) or [])
                if isinstance(u, dict)]
            for t, src, cands in _attributed(sf.per_tensor, sources, undecodable):
                if t.suspicion_score >= spectral_threshold:
                    vulnerabilities.append(_aibom_vuln(
                        finding="spectral",
                        tensor=t.name,
                        source=src,
                        score=t.suspicion_score,
                        severity="high" if t.suspicion_score >= 0.9 else "medium",
                        description=(
                            f"Spectral fingerprint flagged tensor '{t.name}'"
                            f"{_in_file(src, cands)} shape={t.shape} as adapter-shape "
                            f"(suspicion {t.suspicion_score:.3f})."
                        ),
                        used_refs=used_refs,
                    ))
        except Exception as e:
            component["properties"].append(
                {"name": "weightprobe.spectral_error", "value": _error_text(e)})
        try:
            from weightprobe.payload_shape import (
                DEFAULT_FLAG_THRESHOLD as payload_threshold,
                compute_payload_shape_fingerprint,
            )
            ps = compute_payload_shape_fingerprint(model_dir)
            component["properties"].extend([
                {"name": "weightprobe.payload_shape_aggregate",
                 "value": f"{ps.aggregate_suspicion:.4f}"},
                {"name": "weightprobe.payload_shape_flagged",
                 "value": str(ps.n_tensors_flagged)},
            ])
            for t, src, cands in _attributed(ps.per_tensor, sources):
                if t.suspicion_score >= payload_threshold:
                    vulnerabilities.append(_aibom_vuln(
                        finding="payload-shape",
                        tensor=t.name,
                        source=src,
                        score=t.suspicion_score,
                        severity="high" if t.suspicion_score >= 0.9 else "medium",
                        description=(
                            f"Payload-shape classifier flagged '{t.name}'"
                            f"{_in_file(src, cands)} as "
                            f"{t.payload_class or t.position_class or 'unknown'} "
                            f"(suspicion {t.suspicion_score:.3f})."
                        ),
                        used_refs=used_refs,
                    ))
        except Exception as e:
            component["properties"].append(
                {"name": "weightprobe.payload_shape_error", "value": _error_text(e)})

    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "tools": [
                {
                    "vendor": "Bodhisattva Das",
                    "name": "weightprobe",
                    "version": __version__,
                }
            ],
        },
        "components": [component],
        "vulnerabilities": vulnerabilities,
    }


def _error_text(exc: BaseException) -> str:
    message = _first_line(exc) if str(exc).strip() else ""
    name = type(exc).__name__
    return f"{name}: {message}" if message else name


def _in_file(src: Optional[str], cands: Iterable[str] = ()) -> str:
    if src:
        return f" in {src}"
    cands = sorted(set(cands))
    if len(cands) > 1:
        # Never name one of them: the record says which files it may be from.
        return f" (source file ambiguous, one of: {', '.join(cands)})"
    return ""


def _aibom_vuln(*, finding: str, tensor: str, score: float, severity: str,
                description: str, source: Optional[str] = None,
                used_refs: Optional[set[str]] = None) -> dict:
    """One CycloneDX vulnerability entry for a high-suspicion finding."""
    base = (f"weightprobe-vuln:{finding}:{source}:{tensor}" if source
            else f"weightprobe-vuln:{finding}:{tensor}")
    ref = _unique_ref(base, used_refs) if used_refs is not None else base
    vector = f"finding={finding};"
    if source:
        vector += f"file={source};"
    vector += f"tensor={tensor};score={score:.4f}"
    return {
        "bom-ref": ref,
        "id": f"WEIGHTPROBE-{finding.upper()}",
        "source": {"name": "weightprobe"},
        "ratings": [{
            "source": {"name": "weightprobe"},
            "score": score,
            "severity": severity,
            "method": "other",
            "vector": vector,
        }],
        "description": description,
    }


# ---- Convenience: keypair generation --------------------------------------

def generate_keypair() -> tuple[bytes, bytes]:
    """Generate a fresh ed25519 keypair, return (private_pem, public_pem)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    sk = Ed25519PrivateKey.generate()
    private_pem = sk.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = sk.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return private_pem, public_pem


def _key_path_exists(path: Path) -> bool:
    """Whether a key path names anything at all, a dangling link included."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISDIR(st.st_mode):
        raise WeightprobeError(f"is a directory, expected a key file path: {path}")
    return True


def _create_key_file(path: Path, data: bytes, mode: int, *, shown: Path) -> None:
    """Create a NEW file holding data, with the given permission bits.

    O_EXCL never opens an existing file and never follows a symlink, so the
    private key is created 0600 (the umask can only remove bits) and nothing
    is written through a planted link. On failure the partial file is
    removed and the error names `shown`.
    """
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
             | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0))
    try:
        fd = os.open(path, flags, mode)
    except OSError as exc:
        raise type(exc)(exc.errno, exc.strerror, str(shown)) from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def write_keypair(priv_path: Path | str, pub_path: Path | str, *, force: bool = False) -> None:
    """Generate an ed25519 keypair and write it to two NEW files.

    The private key is created with os.open(O_WRONLY | O_CREAT | O_EXCL,
    0o600). Raises WeightprobeError, before any key is generated, when the
    two paths name the same file or when either path exists and force is
    False. With force, both files are written beside the targets and moved
    over them with os.replace(), so an existing file or a link at either name
    is replaced, never written through.
    """
    priv_path, pub_path = Path(priv_path), Path(pub_path)
    same = (os.path.realpath(priv_path) == os.path.realpath(pub_path)
            or os.path.normcase(os.path.abspath(priv_path))
            == os.path.normcase(os.path.abspath(pub_path)))
    exists = {p: _key_path_exists(p) for p in (priv_path, pub_path)}
    if not same and all(exists.values()):
        same = os.path.samefile(priv_path, pub_path)
    if same:
        raise WeightprobeError(
            f"--priv and --pub name the same file ({priv_path}): the public "
            "key would overwrite the private key")
    if not force:
        for p in (priv_path, pub_path):
            if exists[p]:
                raise WeightprobeError(
                    f"refusing to overwrite existing key file {p} "
                    "(pass --force to replace it)")

    priv, pub = generate_keypair()

    if not force:
        _create_key_file(priv_path, priv, 0o600, shown=priv_path)
        try:
            _create_key_file(pub_path, pub, 0o644, shown=pub_path)
        except BaseException:
            # Never leave a private key without the public key that goes
            # with it: the next run would refuse to replace it.
            try:
                os.unlink(priv_path)
            except OSError:
                pass
            raise
        return

    tag = secrets.token_hex(6)
    tmp_priv = priv_path.with_name(f".{priv_path.name}.{tag}.tmp")
    tmp_pub = pub_path.with_name(f".{pub_path.name}.{tag}.tmp")
    created: list[Path] = []
    try:
        _create_key_file(tmp_priv, priv, 0o600, shown=priv_path)
        created.append(tmp_priv)
        _create_key_file(tmp_pub, pub, 0o644, shown=pub_path)
        created.append(tmp_pub)
        os.replace(tmp_priv, priv_path)
        created.remove(tmp_priv)
        os.replace(tmp_pub, pub_path)
        created.remove(tmp_pub)
    finally:
        for leftover in created:
            try:
                os.unlink(leftover)
            except OSError:
                pass
