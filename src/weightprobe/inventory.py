"""Inventory mode - flag unexpected files in a model repo.

Motivation
----------
The structural-hash mode (v0.1) and the planned spectral / diff-base / scan
modes (v0.2) all answer questions about the model *weights*. They cannot see
attacks that ship malicious code *beside* the weights as part of the same
HuggingFace repo - for example the 2026-05-12 "fake-openai-privacy-filter"
trojan, which hit ~244k downloads in 18h by embedding a Rust infostealer in
`loader.py` + `start.bat` while leaving the safetensors untouched
(HiddenLayer Research disclosure).

`inventory` scans the directory and flags anything that isn't on a
model-only allow-list. The signal is binary and high-precision: legitimate
HuggingFace model repos do not ship `*.py` / `*.bat` / `*.sh` / `*.exe`.
When a repo does, it is either (a) a custom-code model that needs human
review of `trust_remote_code=True` implications, or (b) malicious.

No baseline is needed. The default policy catches the loader.py class
trivially.

What is walked
--------------
Everything under the model directory, recursively, through `_fs.walk`:
dot-files and dot-directories included, and symlinked directories followed.
The only paths skipped are data inside a real `.git` directory (at any
depth) that git never executes: objects, refs, logs, lfs, info, HEAD,
index, packed-refs and similar. Everything else under `.git` is classified:
hooks (also those of submodules under `.git/modules`), any directory that
core.hooksPath could name, and the config file, which is parsed for keys
that make git run a command (core.fsmonitor, core.hooksPath, filter
drivers and others). The number of skipped paths is reported. A directory
that cannot be listed stops the scan with CouldNotRead (exit 2): a
directory that was not read has not been checked.

How a file is classified
------------------------
By name first, case-insensitively, then by what it is. A regular file with
an executable mode bit, or one that begins with a `#!` line or with PE (MZ),
ELF or Mach-O magic, is HIGH whatever its name. An entry that is not a
regular file (a dangling symlink, a symlink loop, a fifo, socket or device),
or a file that cannot be opened, is HIGH as well: it could not be inspected.
"""
from __future__ import annotations

import fnmatch
import os
import stat
import struct
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

from weightprobe import _fs
from weightprobe.errors import WeightprobeError


# Patterns that a legitimate model repo is *expected* to ship. Anything matching
# one of these globs is silent. Anything that doesn't match goes through the
# severity classifier below.
ALLOWED_PATTERNS: tuple[str, ...] = (
    # Weights
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model*.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
    "model.onnx",
    "model.onnx_data",
    # Architecture / generation config
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    # Tokenizer
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "spm.model",
    "sentencepiece.bpe.model",
    "chat_template.json",
    "chat_template.jinja",
    # Adapter config (LoRA/PEFT-style)
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    # Docs / metadata
    "README.md",
    "README*.md",
    "LICENSE",
    "LICENSE*",
    "MODEL_CARD.md",
    "*.md",
    "*.txt",
    "USE_POLICY*",
    "NOTICE*",
    # Common model-card image / chart assets
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.svg",
    # Quantization / training-time configs that some HF repos ship
    "quantization_config.json",
    "configuration_*.json",
    "modeling_*.json",
    # Git metadata every HuggingFace repository ships (lfs attributes)
    ".gitattributes",
    ".gitignore",
    # Folder caches the macOS Finder and Windows Explorer write into any
    # directory they show. desktop.ini is not here: it can point Explorer
    # at a remote icon, the same leak as .url and .scf.
    ".DS_Store",
    "Thumbs.db",
    # Provenance (OpenSSF Model Signing-style, AI BOM)
    "model.sig",
    "*.sig",
    "*.pem",
    "*.crt",
    "aibom.cdx.json",
    "*.cdx.json",
    "*.spdx.json",
)


# Paths (relative to the model directory, matched without regard to case)
# that huggingface_hub writes for `download --local-dir`: its lock files,
# download metadata and tree listings. They are classified, not skipped, and
# the content check below still applies to them, so an executable placed
# there is still HIGH.
ALLOWED_PATH_PATTERNS: tuple[str, ...] = (
    ".cache/huggingface/.gitignore",
    ".cache/huggingface/CACHEDIR.TAG",
    ".cache/huggingface/download/*.lock",
    ".cache/huggingface/download/*.metadata",
    ".cache/huggingface/trees/*.json",
)


# File extensions that should NEVER appear in a pure-weights repo. If we see one,
# it's either (a) a custom-code model that needs trust_remote_code review, or
# (b) malicious. Either way, HIGH severity flag.
EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset({
    # Scripting
    ".py", ".pyw", ".pyc", ".pyo", ".pyd",
    ".sh", ".bash", ".zsh", ".fish",
    ".bat", ".cmd", ".ps1", ".psm1",
    ".rb", ".pl", ".php", ".lua", ".js", ".mjs", ".cjs", ".ts",
    ".vbs", ".wsf", ".jse",
    # Native code
    ".exe", ".dll", ".com", ".scr", ".msi",
    ".so", ".dylib", ".a", ".bundle",
    ".rs", ".c", ".cpp", ".cc", ".h", ".hpp",
    # Packed / installer payloads
    ".jar", ".war", ".apk", ".ipa",
    ".zip", ".tar", ".gz", ".tgz", ".7z", ".rar",
    ".deb", ".rpm", ".pkg", ".dmg",
    # Gaps found by QA before 0.6: archives of the same kind as .gz and .zip,
    # Python and Windows launchers, notebooks (executable cells), WebAssembly
    # and source code of the same kind as .rs and .c.
    ".xz", ".bz2", ".zst", ".lzma", ".txz", ".tbz", ".tbz2", ".cab",
    ".whl", ".pyz", ".egg",
    ".command", ".app", ".appimage",
    ".hta", ".lnk", ".url", ".scf", ".reg", ".cpl", ".msp", ".msix", ".appx",
    ".vbe", ".jsx", ".tsx", ".psd1", ".ps1xml",
    ".wasm", ".ipynb", ".class",
    ".go", ".java", ".kt", ".swift", ".cs",
})


# Containers whose loader runs code by design (Python pickle). They are
# weights, not a script beside the weights, so MEDIUM rather than HIGH, with
# a pointer to the mode that looks inside them. The conventional pickle
# names (pytorch_model*.bin, adapter_model.bin) stay on the allow-list.
PICKLE_EXTENSIONS: frozenset[str] = frozenset({
    ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib",
})


# Patterns that are commonly seen but lower-severity. We still flag them but
# class them MEDIUM so a CI gate can choose to permit them. (We separate this
# from EXECUTABLE because seeing a `requirements.txt` next to weights isn't
# malicious by itself - it just shouldn't be on the load path.)
MEDIUM_PATTERNS: tuple[str, ...] = (
    "requirements*.txt",
    "setup.py",
    "setup.cfg",
    "pyproject.toml",
    "*.yaml",
    "*.yml",
    "Pipfile",
    "Pipfile.lock",
    "poetry.lock",
)


@dataclass
class FileFinding:
    """One unexpected file flagged by the inventory scan."""
    relative_path: str
    size_bytes: int
    severity: str  # "HIGH" | "MEDIUM" | "LOW"
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InventoryReport:
    """Outcome of an inventory scan.

    n_files_flagged counts every file not on the allow-list, at any
    severity. The CLI adds the verdict and the count at the chosen floor.
    n_paths_skipped counts the paths inside .git that were not classified
    (data git never executes). n_git_hook_samples counts the allowed hook
    samples (*.sample under a git hooks directory, never run by git).
    """
    model_dir: str
    n_files_total: int
    n_files_allowed: int
    n_files_flagged: int
    findings: list[FileFinding] = field(default_factory=list)
    allowed_files: list[str] = field(default_factory=list)
    has_executable: bool = False
    n_paths_skipped: int = 0
    n_git_hook_samples: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["findings"] = [f.to_dict() if isinstance(f, FileFinding) else f for f in self.findings]
        return d

    @property
    def is_clean(self) -> bool:
        return self.n_files_flagged == 0


def _fold(text: str) -> str:
    return text.casefold()


def _matches_any(name: str, patterns: tuple[str, ...]) -> bool:
    """Case-insensitive glob match. fnmatch.fnmatch folds case on Windows
    only, so the same name used to be MEDIUM on one platform and LOW on
    another. Folding both sides and using fnmatchcase gives one answer
    everywhere."""
    folded = _fold(name)
    return any(fnmatch.fnmatchcase(folded, _fold(p)) for p in patterns)


def classify_file(name: str) -> tuple[str | None, str]:
    """Return (severity, reason) for one file name. severity is None if allowed.

    Matching ignores case. Order of checks matters: the most specific and
    dangerous patterns are checked first so they win over broader allow-list
    globs:

      1. Executable extensions       -> HIGH  (e.g. *.py, *.sh, *.exe)
      2. Pickle containers           -> MEDIUM (e.g. *.pkl, *.pt)
      3. Build / manifest patterns   -> MEDIUM (e.g. requirements*.txt, Pipfile)
      4. Allow-list patterns         -> None  (e.g. *.safetensors, *.md, *.txt)
      5. Anything else               -> LOW

    Without this order, a generic allow-list entry like `*.txt` would silently
    pass a `requirements.txt` that should have been flagged MEDIUM.

    This looks at the name only. `scan_inventory` also looks at the file's
    mode and first bytes, which can raise the severity to HIGH.
    """
    # Windows drops trailing dots and spaces from a name, so `loader.py.`
    # opens as `loader.py`. Judging the stripped name costs nothing elsewhere.
    ext = Path(name.rstrip(" .")).suffix.lower()
    if ext in EXECUTABLE_EXTENSIONS:
        return "HIGH", f"executable/script extension {ext!r}: should not ship in a pure-weights repo"

    if ext in PICKLE_EXTENSIONS and not _matches_any(name, ALLOWED_PATTERNS):
        return "MEDIUM", (f"pickle container {ext!r}: loading it runs code, "
                          "inspect it with weightprobe pickle-deep")

    if _matches_any(name, MEDIUM_PATTERNS):
        return "MEDIUM", "build/dependency manifest: review for trust_remote_code implications"

    if _matches_any(name, ALLOWED_PATTERNS):
        return None, "allowed"

    return "LOW", "unrecognised file: manual review recommended"


# First bytes of native executables. Every one of these, read as the low
# four bytes of a safetensors header length, is above the format's 100 MB
# header cap, so no valid safetensors file begins with one.
_NATIVE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x7fELF", "ELF executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O executable"),
    (b"\xfe\xed\xfa\xcf", "Mach-O executable"),
    (b"\xce\xfa\xed\xfe", "Mach-O executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary or Java class"),
    (b"\xbe\xba\xfe\xca", "Mach-O universal binary"),
    (b"\xca\xfe\xba\xbf", "Mach-O universal binary"),
    (b"\xbf\xba\xfe\xca", "Mach-O universal binary"),
)

_HEAD_BYTES = 64

_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOCTTY", 0)
    | getattr(os, "O_BINARY", 0)
)


def _looks_like_safetensors(head: bytes) -> bool:
    """The first bytes are an 8-byte little-endian length of at most the
    100 MB header cap followed by `{`, as every safetensors file starts.

    The two-byte magics "MZ" and "#!" can be the low bytes of such a length
    (a header of 23117 or 8483 bytes, modulo 65536), so a real weights file
    would otherwise be flagged now and then.
    """
    if len(head) < 9 or head[8:9] != b"{":
        return False
    return struct.unpack("<Q", head[:8])[0] <= 100 * 1024 * 1024


def _has_pe_signature(fd: int, head: bytes, size: int) -> bool:
    if len(head) < 0x40:
        return False
    offset = struct.unpack("<I", head[0x3C:0x40])[0]
    if offset + 4 > size:
        return False
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, 4) == b"PE\x00\x00"


def _inspect_content(path: Path) -> tuple[str | None, int]:
    """(reason, size) when the file's mode or first bytes make it an
    executable, (None, size) when they do not. A file that cannot be
    opened gives a reason too: it could not be inspected.

    Opened without blocking and checked to be a regular file on the same
    descriptor, so a file swapped for a fifo after the walk cannot hang the
    scan. Only the first bytes are read, never the whole file.
    """
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError as exc:
        return (f"could not open the file to inspect it "
                f"({exc.strerror or type(exc).__name__})"), 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "not a regular file: could not be inspected", 0
        size = st.st_size
        if st.st_mode & 0o111 and os.name != "nt":
            # On Windows the mode bits are derived from the extension, which
            # the name check above already covers.
            return f"executable mode bit set (mode {stat.S_IMODE(st.st_mode):04o})", size
        head = os.read(fd, _HEAD_BYTES)
        for magic, what in _NATIVE_MAGIC:
            if head.startswith(magic):
                return f"begins with {what} magic", size
        if head.startswith(b"MZ"):
            if not _looks_like_safetensors(head) or _has_pe_signature(fd, head, size):
                return "begins with MZ (DOS or Windows PE executable) magic", size
        elif head.startswith(b"#!"):
            if not _looks_like_safetensors(head):
                return "begins with a '#!' interpreter line (a script)", size
        return None, size
    except OSError as exc:
        return (f"could not read the file to inspect it "
                f"({exc.strerror or type(exc).__name__})"), 0
    finally:
        os.close(fd)


_KIND_REASON = {
    _fs.KIND_DANGLING_SYMLINK: "dangling symlink: what it points at could not be inspected",
    _fs.KIND_SYMLINK_LOOP: "symlink loop: could not be inspected",
    _fs.KIND_SPECIAL: "not a regular file (fifo, socket or device): could not be inspected",
}


# Inside a git directory, the entries git reads as data and never executes.
# Matched exactly: git writes these names in this case, and a name in any
# other case is classified, which is the safe direction on a case-sensitive
# and a case-insensitive volume alike. Everything not listed here is
# classified: hooks, config, and any directory core.hooksPath could name.
_GIT_INERT_DIRS: frozenset[str] = frozenset({
    "objects", "refs", "logs", "lfs", "info", "rr-cache", "branches", "remotes",
})
_GIT_INERT_FILES: tuple[str, ...] = (
    "HEAD", "*_HEAD", "AUTO_MERGE", "index", "index.lock", "sharedindex.*",
    "packed-refs", "description", "shallow", "COMMIT_EDITMSG", "TAG_EDITMSG",
    "MERGE_MSG", "MERGE_MODE", "MERGE_RR", "SQUASH_MSG", "BISECT_*",
    "gitk.cache", "gc.log", "gc.pid", "fsmonitor--daemon.ipc",
    # In a worktree's git directory: where the common directory and the
    # checkout are, and the lock flag.
    "commondir", "gitdir", "locked",
)
# Directories under a git directory that hold more git directories.
_GIT_NESTED = frozenset({"modules", "worktrees"})
_GIT_CONFIG_NAMES = frozenset({"config", "config.worktree"})

# A git config larger than this is not read: it is HIGH as too large to check.
MAX_GIT_CONFIG_BYTES = 1024 * 1024


def _is_real_dir(root: Path, prefix: tuple[str, ...], cache: dict) -> bool:
    key = ("dir", prefix)
    if key not in cache:
        try:
            cache[key] = stat.S_ISDIR(os.lstat(root.joinpath(*prefix)).st_mode)
        except OSError:
            cache[key] = False
    return cache[key]


def _has_head(root: Path, prefix: tuple[str, ...], cache: dict) -> bool:
    key = ("head", prefix)
    if key not in cache:
        try:
            cache[key] = (_is_real_dir(root, prefix, cache)
                          and stat.S_ISREG(os.lstat(root.joinpath(*prefix, "HEAD")).st_mode))
        except OSError:
            cache[key] = False
    return cache[key]


def _in_gitdir(root: Path, gitdir: tuple[str, ...], rest: tuple[str, ...], cache: dict) -> str:
    """Disposition of `rest`, a path relative to the git directory `gitdir`."""
    if len(rest) == 1:
        name = rest[0]
        if name in _GIT_CONFIG_NAMES:
            return "config"
        if any(fnmatch.fnmatchcase(name, p) for p in _GIT_INERT_FILES):
            return "skip"
        return "git"
    first = rest[0]
    if first == "hooks":
        return "hook"
    if first in _GIT_INERT_DIRS:
        return "skip"
    if first in _GIT_NESTED:
        # .git/modules/<name>/ is a submodule's git directory and <name> can
        # hold slashes, .git/worktrees/<name>/ a worktree's. The first
        # directory with a HEAD file is taken as the git directory.
        for j in range(2, len(rest)):
            candidate = gitdir + rest[:j]
            if _has_head(root, candidate, cache):
                return _in_gitdir(root, candidate, rest[j:], cache)
    return "git"


def _git_disposition(root: Path, parts: tuple[str, ...], cache: dict) -> str:
    """How a path relates to a git directory.

    ''        not inside a real .git directory: classified as usual
    'skip'    data git never executes (objects, refs, logs, HEAD ...)
    'hook'    under a hooks directory of a git directory: classified
    'config'  a git config file: parsed for keys that run a command
    'git'     anything else inside a git directory: classified as usual

    A `.git` that is a symlink is not git's directory: it is walked and
    classified like any other, or it would be a way to hide a directory.
    So is a `.GIT` in another case: on a case-sensitive volume git ignores
    it, and on a case-insensitive one classifying it costs only noise.
    """
    for i, part in enumerate(parts[:-1]):
        if part != ".git":
            continue
        prefix = parts[: i + 1]
        if not _is_real_dir(root, prefix, cache):
            continue
        return _in_gitdir(root, prefix, parts[i + 1:], cache)
    return ""


# ---------------------------------------------------------------------------
# git config: keys that make git run a command
# ---------------------------------------------------------------------------

class _GitConfigSyntaxError(ValueError):
    pass


def _parse_git_config(text: str) -> list[tuple[str, str | None, str, str | None]]:
    """(section, subsection, name, value) for every key, the way git's own
    parser (config.c) reads the file. section and name are lowercased, the
    subsection keeps its case. value is None for a bare key (boolean true).
    Raises _GitConfigSyntaxError where git would refuse the file."""
    text = text.replace("\r\n", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    n = len(text)
    pos = 0
    out: list[tuple[str, str | None, str, str | None]] = []
    section: str | None = None
    subsection: str | None = None
    line = 1

    def error(what: str) -> _GitConfigSyntaxError:
        return _GitConfigSyntaxError(f"line {line}: {what}")

    def keychar(c: str) -> bool:
        return c.isascii() and (c.isalnum() or c == "-")

    comment = False
    while pos < n:
        c = text[pos]
        pos += 1
        if c == "\n":
            line += 1
            comment = False
            continue
        if comment or c.isspace():
            continue
        if c in "#;":
            comment = True
            continue
        if c == "[":
            base = []
            while True:
                if pos >= n:
                    raise error("unterminated section header")
                c = text[pos]
                pos += 1
                if c == "]":
                    section, subsection = "".join(base).lower(), None
                    if "." in section:  # legacy [section.subsection], lowercased
                        section, subsection = section.split(".", 1)
                    break
                if c.isspace():
                    # [section "subsection"]
                    while c.isspace():
                        if c == "\n" or pos >= n:
                            raise error("unterminated section header")
                        c = text[pos]
                        pos += 1
                    if c != '"':
                        raise error("bad section header")
                    sub = []
                    while True:
                        if pos >= n or text[pos] == "\n":
                            raise error("unterminated subsection")
                        c = text[pos]
                        pos += 1
                        if c == '"':
                            break
                        if c == "\\":
                            if pos >= n or text[pos] == "\n":
                                raise error("unterminated subsection")
                            c = text[pos]
                            pos += 1
                        sub.append(c)
                    if pos >= n or text[pos] != "]":
                        raise error("bad section header")
                    pos += 1
                    section, subsection = "".join(base).lower(), "".join(sub)
                    break
                if not (keychar(c) or c == "."):
                    raise error("bad section header")
                base.append(c)
            if not section:
                raise error("empty section name")
            continue
        if not (c.isascii() and c.isalpha()):
            raise error("a key must start with a letter")
        if section is None:
            raise error("key outside a section")
        name = [c]
        while pos < n and keychar(text[pos]):
            name.append(text[pos])
            pos += 1
        while pos < n and text[pos] in " \t":
            pos += 1
        value: str | None = None
        if pos < n and text[pos] != "\n":
            if text[pos] != "=":
                raise error("expected '=' after the key")
            pos += 1
            buf: list[str] = []
            quote = False
            in_comment = False
            spaces = 0
            while True:
                c = text[pos] if pos < n else "\n"
                pos += 1
                if c == "\n":
                    if quote:
                        raise error("unterminated quote")
                    pos -= 1  # the main loop counts the line
                    break
                if in_comment:
                    continue
                if c.isspace() and not quote:
                    if buf:
                        spaces += 1
                    continue
                if not quote and c in "#;":
                    in_comment = True
                    continue
                buf.extend(" " * spaces)
                spaces = 0
                if c == "\\":
                    c = text[pos] if pos < n else "\n"
                    pos += 1
                    if c == "\n":
                        line += 1
                        continue  # line continuation
                    if c in "tbn":
                        c = {"t": "\t", "b": "\b", "n": "\n"}[c]
                    elif c not in '\\"':
                        raise error("unknown escape in a value")
                    buf.append(c)
                    continue
                if c == '"':
                    quote = not quote
                    continue
                buf.append(c)
            value = "".join(buf)
        out.append((section, subsection, "".join(name).lower(), value))
    return out


_GIT_BOOLEANS = frozenset({"", "true", "false", "yes", "no", "on", "off", "1", "0"})

# The exact filter lines `git lfs install --local` writes (also with
# --skip-smudge). They run git-lfs, the program every HuggingFace clone uses.
_GIT_LFS_FILTER = {
    "clean": {"git-lfs clean -- %f"},
    "smudge": {"git-lfs smudge -- %f", "git-lfs smudge --skip -- %f"},
    "process": {"git-lfs filter-process", "git-lfs filter-process --skip"},
}

# Key names that hold a command (or a program path) wherever they appear,
# beside every name ending in "cmd" or "command".
_GIT_COMMAND_NAMES = frozenset({
    "program", "helper", "driver", "textconv", "hookspath", "gitproxy",
    "askpass", "editor", "difffilter", "packobjectshook", "uploadpack",
    "receivepack", "vcs",
})


def _is_command_key(section: str, sub: str | None, name: str, value: str | None) -> bool:
    v = (value or "").strip()
    is_bool = value is None or v.lower() in _GIT_BOOLEANS
    if v.lower().startswith("ext::") or (section == "url" and (sub or "").lower().startswith("ext::")):
        return True  # the ext:: transport runs its URL as a command
    if section in ("include", "includeif") and name == "path":
        return True  # pulls in a config file that was not checked
    if name.endswith(("cmd", "command")) or name in _GIT_COMMAND_NAMES:
        return True
    if section == "core":
        if name == "fsmonitor":
            return not is_bool  # true means git's builtin daemon
        return name == "pager"
    if section == "pager":
        return not is_bool
    if section == "filter" and sub is not None and name in _GIT_LFS_FILTER:
        return not (sub == "lfs" and v in _GIT_LFS_FILTER[name])
    if section == "diff" and sub is None and name == "external":
        return True
    if section in ("difftool", "mergetool", "browser", "man") and name == "path":
        return True
    if section == "lfs" and name in ("path", "clean", "smudge"):
        return True
    if section in ("alias", "submodule") and v.startswith("!"):
        return True
    if section == "sendemail" and name == "smtpserver" and v.startswith("/"):
        return True
    return False


def _ascii(text: str) -> str:
    return "".join(c if " " <= c <= "~" else f"\\x{ord(c):02x}" if ord(c) < 256
                   else f"\\u{ord(c):04x}" for c in text)


def git_config_command_keys(data: bytes) -> tuple[list[str], str | None]:
    """(keys, error) for the bytes of a git config file.

    keys lists, in order and once each, the keys that make git run a command
    (core.fsmonitor, core.hooksPath, filter.<x>.process and so on) or that
    include another config file. error is None when the file parses, and
    says where it does not: a config this parser cannot read is not judged
    clean, because a parser that disagrees with git's could miss a key.
    """
    try:
        entries = _parse_git_config(data.decode("utf-8", "surrogateescape"))
    except _GitConfigSyntaxError as exc:
        return [], str(exc)
    keys: list[str] = []
    for section, sub, name, value in entries:
        if _is_command_key(section, sub, name, value):
            key = ".".join(x for x in (section, sub, name) if x is not None)
            if key not in keys:
                keys.append(key)
    return [_ascii(k) for k in keys], None


def _check_git_config(path: Path) -> str | None:
    """A HIGH reason for a git config file, or None when it sets no key
    that runs a command."""
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError as exc:
        return f"git config could not be opened ({exc.strerror or type(exc).__name__})"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "git config is not a regular file: could not be inspected"
        if st.st_size > MAX_GIT_CONFIG_BYTES:
            return (f"git config is too large to check ({st.st_size} bytes, "
                    f"limit {MAX_GIT_CONFIG_BYTES})")
        chunks = []
        remaining = MAX_GIT_CONFIG_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    except OSError as exc:
        return f"git config could not be read ({exc.strerror or type(exc).__name__})"
    finally:
        os.close(fd)
    if len(data) > MAX_GIT_CONFIG_BYTES:
        return f"git config is too large to check (limit {MAX_GIT_CONFIG_BYTES} bytes)"
    keys, error = git_config_command_keys(data)
    if error is not None:
        return (f"git config could not be parsed ({_ascii(error)}), so keys that "
                "run a command could not be ruled out")
    if keys:
        shown = ", ".join(keys[:8]) + (f" and {len(keys) - 8} more" if len(keys) > 8 else "")
        return f"git config sets key(s) that make git run a command or read another config: {shown}"
    return None


def scan_inventory(model_dir: Path) -> InventoryReport:
    """Walk a model directory and flag every file that isn't on the model-only
    allow-list.

    Walks recursively, through `_fs.walk`, because some HF repos use a
    `safetensors/` subdir or similar. Dot-files and dot-directories are
    classified. Inside a real `.git` directory only the data git never
    executes is skipped (and counted in n_paths_skipped). Hooks, the config
    file (parsed for keys that run a command) and every other path there
    are classified, also in the git directories of submodules and
    worktrees. Hook samples (*.sample) are allowed: git never runs them.

    Symlinks: a symlinked directory is walked, and a symlinked file is
    classified and reported by its link name, the path a loader opens, not
    by its target's path. Its content check (mode and first bytes) reads the
    target.

    Raises CouldNotRead when the directory, or any directory below it,
    cannot be listed, and WeightprobeError when there is no file to classify:
    nothing classified is never CLEAN.
    """
    from weightprobe.hash import require_directory

    root = Path(model_dir).resolve()
    require_directory(root)

    rep = InventoryReport(
        model_dir=str(root),
        n_files_total=0,
        n_files_allowed=0,
        n_files_flagged=0,
    )

    git_cache: dict = {}
    for entry in _fs.walk(root):
        parts = tuple(entry.rel.split("/"))
        where = _git_disposition(root, parts, git_cache)
        if where == "skip":
            rep.n_paths_skipped += 1
            continue

        rep.n_files_total += 1
        rel = entry.rel
        name = parts[-1]  # classify by basename, not full path
        severity, reason = classify_file(name)
        if severity == "LOW" and _matches_any(rel, ALLOWED_PATH_PATTERNS):
            severity, reason = None, "allowed"
        hook_sample = where == "hook" and _fold(name).endswith(".sample")
        if where == "config" and severity == "LOW":
            # Judged by what it sets, not by its name.
            severity, reason = None, "allowed"
        if hook_sample and severity != "HIGH":
            # git runs a hook only by its exact name, never *.sample, and
            # every clone carries a set of them with the executable bit and
            # a #! line, so their content is not held against them.
            severity, reason = None, "git hook sample"
        size = 0
        if entry.kind != _fs.KIND_FILE:
            if severity != "HIGH":
                severity, reason = "HIGH", _KIND_REASON.get(entry.kind, "could not be inspected")
        else:
            content_reason, size = _inspect_content(entry.path)
            if hook_sample and severity is None:
                content_reason = None
            if where == "config" and content_reason is None:
                content_reason = _check_git_config(entry.path)
            if content_reason is not None and severity != "HIGH":
                severity, reason = "HIGH", content_reason
        if hook_sample and severity is None:
            rep.n_git_hook_samples += 1

        if severity is None:
            rep.n_files_allowed += 1
            rep.allowed_files.append(rel)
        else:
            rep.n_files_flagged += 1
            rep.findings.append(FileFinding(
                relative_path=rel,
                size_bytes=size,
                severity=severity,
                reason=reason,
            ))
            if severity == "HIGH":
                rep.has_executable = True

    if rep.n_files_total == 0:
        skipped = (f" ({rep.n_paths_skipped} path(s) inside .git were skipped)"
                   if rep.n_paths_skipped else "")
        raise WeightprobeError(
            f"no files to classify under {root}{skipped}: nothing was checked"
        )

    # Stable ordering for deterministic output.
    rep.findings.sort(key=lambda f: (f.severity != "HIGH", f.severity != "MEDIUM", f.relative_path))
    rep.allowed_files.sort()
    return rep
