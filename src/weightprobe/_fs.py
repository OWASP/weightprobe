"""The one place that enumerates and reads files for weightprobe modes.

Why this module exists
----------------------
`Path.glob` and `Path.rglob` silently swallow `PermissionError`. A directory
that cannot be listed therefore looks exactly like an empty directory, and
five modes reported such a directory as clean. A security check that could not
read its input has not checked it, so everything here fails closed: a
directory that cannot be listed, or a file that cannot be read or parsed,
raises `CouldNotRead` naming the path. Nothing in this module swallows an
`OSError`.

Use `walk` (or `safetensors_files`) instead of `Path.glob`, `Path.rglob` and
`os.walk`, and the `read_*` helpers instead of `Path.read_text` (which decodes
with the locale encoding) and bare `json.loads`.

`walk` reports every non-directory entry, including the ones a check must not
silently skip: dangling symlinks, symlink loops, sockets, fifos and devices.
Each caller decides what such an entry means for its verdict. The walk itself
never hides one.
"""
from __future__ import annotations

import errno
import io
import json
import os
import stat
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from weightprobe.errors import CouldNotRead

PathLike = Union[str, "os.PathLike[str]"]

KIND_FILE = "file"
KIND_DANGLING_SYMLINK = "dangling_symlink"
KIND_SYMLINK_LOOP = "symlink_loop"
KIND_SPECIAL = "special"

# Directory symlinks that point at siblings (not at ancestors) are followed,
# and a small set of such links can be arranged so that the number of distinct
# link-name paths grows factorially (ten directories that each link to the
# nine others give about 3.6 million paths). The walk therefore refuses to
# produce more than this many listings and entries below symlinked
# directories, and raises CouldNotRead instead. Real directories are not
# counted: they cannot amplify.
MAX_VIA_SYMLINK_DIR = 100_000


@dataclass(frozen=True)
class Entry:
    """One non-directory entry found by `walk`.

    rel             posix path relative to the root, by link name (what a
                    loader would open)
    path            the path as found under the root, NOT resolved
    kind            "file", "dangling_symlink", "symlink_loop" or "special"
    is_symlink      the final component is a symlink
    via_symlink_dir some directory component between the root and this entry
                    is a symlink
    """
    rel: str
    path: Path
    kind: str
    is_symlink: bool
    via_symlink_dir: bool


def _reason(exc: BaseException) -> str:
    """The cause of an OSError as plain text, without the path repeated."""
    if isinstance(exc, OSError) and exc.strerror:
        return str(exc.strerror)
    text = str(exc)
    return text if text else type(exc).__name__


def _shown(path: PathLike) -> str:
    """The path for a message. A NUL character is written as an escape, so
    the message stays one printable line and the name stays recognisable."""
    return os.fspath(path).replace("\0", "\\x00")


def _dir_id(st: os.stat_result) -> tuple[int, int]:
    return (st.st_dev, st.st_ino)


def _real_ancestor_ids(directory: str) -> frozenset[tuple[int, int]]:
    """Identity of `directory` and of every real directory above it.

    Identities (device, inode) are compared instead of path strings so that
    a case-insensitive or normalising file system cannot hide a loop.
    """
    real = os.path.realpath(directory)
    ids = set()
    current = real
    while True:
        try:
            ids.add(_dir_id(os.stat(current)))
        except OSError as exc:
            raise CouldNotRead(
                f"cannot inspect directory {current}: {_reason(exc)}"
            ) from exc
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    return frozenset(ids)


def walk(root: PathLike, *, prune: Collection[str] = ()) -> list[Entry]:
    """Every non-directory entry under `root`, recursively, sorted by `rel`.

    The sort is a plain `str` sort of the posix relative path, so the result
    is identical on every platform and Python version.

    Symlinks to files are followed (kind "file", `is_symlink` true). Symlinks
    to directories are descended, and everything below carries
    `via_symlink_dir`. A directory symlink that resolves to one of its own
    ancestors (a directory on its chain from the root, or any real directory
    above one of those) is not descended and is reported once as kind
    "symlink_loop", as is a symlink the OS refuses to resolve because it
    loops (ELOOP). A symlink whose target does not exist is
    "dangling_symlink". Sockets, fifos and devices are "special".

    prune: directory NAMES that are not descended into at any depth. A pruned
    directory is not reported either. This applies to real directories only:
    a symlink with a pruned name (for example `__pycache__ -> ../extras`) is
    still walked, because a caller can drop entries it does not want but
    cannot recover entries the walk never returned.

    Raises CouldNotRead when `root` does not exist, is not a directory, or
    when `root` or any directory below it cannot be listed or inspected. The
    message names that directory. It also raises CouldNotRead when symlinked
    directories expand to more than MAX_VIA_SYMLINK_DIR entries.
    """
    if isinstance(prune, (str, bytes)):
        # A bare string is a collection of characters, which would prune
        # every single-letter directory. That is never what the caller meant.
        raise TypeError("prune must be a collection of directory names, not a string")
    pruned = frozenset(prune)

    root_path = Path(root)
    root_str = os.fspath(root_path)
    try:
        root_stat = os.stat(root_str)
    except FileNotFoundError as exc:
        raise CouldNotRead(f"no such directory: {root_str}") from exc
    except OSError as exc:
        raise CouldNotRead(f"cannot read directory {root_str}: {_reason(exc)}") from exc
    except ValueError as exc:
        # A name no file can have, for example one with a NUL character.
        # os.stat raises ValueError for it, not OSError.
        raise CouldNotRead(
            f"cannot read directory {_shown(root_str)}: not a valid path ({exc})"
        ) from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise CouldNotRead(f"not a directory: {root_str}")

    out: list[Entry] = []
    via_symlink_work = 0

    # Each stack item is one directory still to list:
    # (path on disk, rel parts, reached through a symlinked directory,
    #  identities of this directory, its chain and their real ancestors).
    stack: list[tuple[str, tuple[str, ...], bool, frozenset[tuple[int, int]]]] = [
        (root_str, (), False, _real_ancestor_ids(root_str)),
    ]

    while stack:
        dir_str, rel_parts, via_link, ancestors = stack.pop()

        if via_link:
            via_symlink_work += 1
        try:
            with os.scandir(dir_str) as it:
                children = list(it)
        except OSError as exc:
            raise CouldNotRead(
                f"cannot list directory {dir_str}: {_reason(exc)}"
            ) from exc

        for child in children:
            name = child.name
            child_str = os.path.join(dir_str, name)
            child_parts = rel_parts + (name,)

            # os.lstat, never the DirEntry helpers: DirEntry.is_dir and
            # is_file swallow FileNotFoundError and answer False, and
            # DirEntry.stat leaves st_dev and st_ino at zero on Windows,
            # which the loop check below depends on.
            try:
                lst = os.lstat(child_str)
            except OSError as exc:
                raise CouldNotRead(
                    f"cannot inspect {child_str}: {_reason(exc)}"
                ) from exc

            is_link = stat.S_ISLNK(lst.st_mode)
            target_stat = lst
            kind = None
            if is_link:
                try:
                    target_stat = os.stat(child_str)
                except (FileNotFoundError, NotADirectoryError):
                    kind = KIND_DANGLING_SYMLINK
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        kind = KIND_SYMLINK_LOOP
                    else:
                        # For example a target inside a directory that
                        # cannot be searched. What it points at is unknown,
                        # so this is neither a file nor a dangling link.
                        raise CouldNotRead(
                            f"cannot resolve symlink {child_str}: {_reason(exc)}"
                        ) from exc

            if kind is None and stat.S_ISDIR(target_stat.st_mode):
                if is_link:
                    if _dir_id(target_stat) in ancestors:
                        kind = KIND_SYMLINK_LOOP
                    else:
                        stack.append((
                            child_str, child_parts, True,
                            ancestors | _real_ancestor_ids(child_str),
                        ))
                        continue
                else:
                    if name in pruned:
                        continue
                    stack.append((
                        child_str, child_parts, via_link,
                        ancestors | {_dir_id(target_stat)},
                    ))
                    continue

            if kind is None:
                kind = KIND_FILE if stat.S_ISREG(target_stat.st_mode) else KIND_SPECIAL

            if via_link:
                via_symlink_work += 1
            out.append(Entry(
                rel="/".join(child_parts),
                path=root_path.joinpath(*child_parts),
                kind=kind,
                is_symlink=is_link,
                via_symlink_dir=via_link,
            ))

        if via_symlink_work > MAX_VIA_SYMLINK_DIR:
            raise CouldNotRead(
                f"cannot walk directory {root_str}: symlinked directories expand "
                f"to more than {MAX_VIA_SYMLINK_DIR} entries"
            )

    out.sort(key=lambda e: e.rel)
    return out


def safetensors_files(root: PathLike) -> list[Entry]:
    """Every regular file under `root` whose name ends with ".safetensors".

    Recursive, and the suffix match ignores case, so `sub/adapter.safetensors`
    and `ADAPTER.SAFETENSORS` are both found. The comparison uses case
    folding, the rule a case-insensitive file system applies, so a name that
    such a file system would open as `x.safetensors` is never left out.
    Raises CouldNotRead exactly as `walk` does.
    """
    return [
        e for e in walk(root)
        if e.kind == KIND_FILE and e.rel.casefold().endswith(".safetensors")
    ]


def list_dir(root: PathLike) -> list[Entry]:
    """Every non-directory entry directly in `root`, sorted by name.

    Not recursive: for a caller that opens files by fixed names at the top
    level of a directory, so a subdirectory it never reads (one that cannot
    be listed, for example) cannot change its result. Entries are classified
    exactly as `walk` classifies them, and `via_symlink_dir` is always false.
    A subdirectory, or a symlink to one, is not reported.

    Raises CouldNotRead when `root` does not exist, is not a directory or
    cannot be listed, and when an entry of `root` cannot be inspected or is
    a symlink whose target cannot be resolved for a reason other than a
    missing target or a loop.
    """
    root_path = Path(root)
    root_str = os.fspath(root_path)
    try:
        root_stat = os.stat(root_str)
    except FileNotFoundError as exc:
        raise CouldNotRead(f"no such directory: {root_str}") from exc
    except OSError as exc:
        raise CouldNotRead(f"cannot read directory {root_str}: {_reason(exc)}") from exc
    except ValueError as exc:
        raise CouldNotRead(
            f"cannot read directory {_shown(root_str)}: not a valid path ({exc})"
        ) from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise CouldNotRead(f"not a directory: {root_str}")
    try:
        with os.scandir(root_str) as it:
            names = [child.name for child in it]
    except OSError as exc:
        raise CouldNotRead(f"cannot list directory {root_str}: {_reason(exc)}") from exc

    out: list[Entry] = []
    for name in names:
        child_str = os.path.join(root_str, name)
        try:
            lst = os.lstat(child_str)
        except OSError as exc:
            raise CouldNotRead(f"cannot inspect {child_str}: {_reason(exc)}") from exc
        is_link = stat.S_ISLNK(lst.st_mode)
        target_stat = lst
        kind = None
        if is_link:
            try:
                target_stat = os.stat(child_str)
            except (FileNotFoundError, NotADirectoryError):
                kind = KIND_DANGLING_SYMLINK
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    kind = KIND_SYMLINK_LOOP
                else:
                    raise CouldNotRead(
                        f"cannot resolve symlink {child_str}: {_reason(exc)}"
                    ) from exc
        if kind is None:
            if stat.S_ISDIR(target_stat.st_mode):
                continue
            kind = KIND_FILE if stat.S_ISREG(target_stat.st_mode) else KIND_SPECIAL
        out.append(Entry(rel=name, path=root_path / name, kind=kind,
                         is_symlink=is_link, via_symlink_dir=False))
    out.sort(key=lambda e: e.rel)
    return out


# Opening must never block. A model directory is attacker-controlled, and
# files such as config.json are opened by a fixed name, so the entry may be a
# fifo (a plain open blocks until something writes to it) or a link to a
# device such as /dev/zero (a read never ends). O_NONBLOCK makes the open
# return at once, and the descriptor is then checked before anything is read.
_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOCTTY", 0)
    | getattr(os, "O_BINARY", 0)
)


def _open_regular(path: PathLike) -> int:
    """A descriptor for `path`, checked to be a regular file. The caller
    closes it. Raises CouldNotRead as `read_bytes` does."""
    try:
        fd = os.open(path, _OPEN_FLAGS)
    except OSError as exc:
        raise CouldNotRead(f"cannot read {os.fspath(path)}: {_reason(exc)}") from exc
    except ValueError as exc:
        # For example a NUL character in the name: ValueError, not OSError.
        raise CouldNotRead(
            f"cannot read {_shown(path)}: not a valid path ({exc})"
        ) from exc
    try:
        try:
            mode = os.fstat(fd).st_mode
        except OSError as exc:
            raise CouldNotRead(f"cannot read {os.fspath(path)}: {_reason(exc)}") from exc
        if stat.S_ISDIR(mode):
            raise CouldNotRead(f"cannot read {os.fspath(path)}: is a directory")
        if not stat.S_ISREG(mode):
            raise CouldNotRead(f"cannot read {os.fspath(path)}: not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


class _CheckedRaw(io.RawIOBase):
    """A read-only raw file whose read errors raise CouldNotRead.

    A file opened with `open_binary` is read piece by piece by archive
    readers (zipfile, tarfile, gzip) that catch OSError and report it as a
    malformed archive. An I/O error on the file itself is not a property of
    the archive, so it is raised as CouldNotRead, which none of them catch.
    """

    def __init__(self, fd: int, shown: str):
        super().__init__()
        self._fd = fd
        self._shown = shown

    def _error(self, exc: OSError) -> CouldNotRead:
        return CouldNotRead(f"cannot read {self._shown}: {_reason(exc)}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        try:
            if hasattr(os, "readv"):
                return os.readv(self._fd, [buffer])
            return self._read_into(buffer)
        except OSError as exc:
            raise self._error(exc) from exc

    def readall(self) -> bytes:
        # RawIOBase.readall reads in small pieces and joins them, which
        # holds the file twice. FileIO sizes one buffer from fstat.
        try:
            with io.FileIO(self._fd, "rb", closefd=False) as f:
                return f.readall()
        except OSError as exc:
            raise self._error(exc) from exc

    def _read_into(self, buffer) -> int:
        data = os.read(self._fd, len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        # Not translated: archive readers seek to probe a file (zipfile
        # seeks before the start of a short file and expects OSError), and
        # a seek on a regular file touches no data.
        return os.lseek(self._fd, offset, whence)

    def tell(self) -> int:
        return self.seek(0, os.SEEK_CUR)

    def close(self) -> None:
        if not self.closed:
            try:
                os.close(self._fd)
            finally:
                super().close()


def open_binary(path: PathLike) -> io.BufferedReader:
    """The file opened for reading in binary, buffered and seekable.

    For a file too large to read whole. The same checks as `read_bytes`
    apply when it is opened: only a regular file, never blocking on a fifo.
    A later read error raises CouldNotRead naming the path. Use it as
    a context manager so the descriptor is closed.
    """
    raw = _CheckedRaw(_open_regular(path), os.fspath(path))
    try:
        return io.BufferedReader(raw, buffer_size=1 << 16)
    except BaseException:
        raw.close()
        raise


def read_all(fh: io.BufferedReader) -> bytes:
    """The whole file behind `fh`, a reader from `open_binary`, from its
    start, whatever has been read from it so far.

    Read past the buffer in one allocation the size of the file, so the
    file is held in memory once, as `read_bytes` holds it. A read error
    raises CouldNotRead. Do not read from `fh` afterwards.
    """
    raw = fh.raw
    raw.seek(0)
    return raw.readall()


def read_bytes(path: PathLike) -> bytes:
    """The whole file as bytes.

    Only a regular file is read (a symlink to one is followed). A fifo, a
    socket, a device or a directory raises CouldNotRead without blocking, as
    does a file that cannot be opened or read and a name no file can have.
    The check and the read use one descriptor, so the file cannot be swapped
    for something else between them.
    """
    fd = _open_regular(path)
    try:
        try:
            # closefd=False: the descriptor is closed below in every case.
            with os.fdopen(fd, "rb", closefd=False) as fh:
                return fh.read()
        except OSError as exc:
            raise CouldNotRead(f"cannot read {os.fspath(path)}: {_reason(exc)}") from exc
    finally:
        os.close(fd)


def read_text_utf8(path: PathLike) -> str:
    """The whole file as text, decoded as UTF-8. A leading BOM is accepted.

    The locale encoding is never used: the same file must read the same way
    on every machine. Raises CouldNotRead when the file cannot be read or is
    not valid UTF-8.
    """
    data = read_bytes(path)
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CouldNotRead(
            f"cannot read {os.fspath(path)}: not valid UTF-8 "
            f"({exc.reason} at byte {exc.start})"
        ) from exc


def read_json(path: PathLike) -> Any:
    """The file parsed as JSON (UTF-8, BOM accepted).

    Raises CouldNotRead when the file cannot be read, is not valid UTF-8, is
    not valid JSON, or is nested too deeply to parse.
    """
    text = read_text_utf8(path)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CouldNotRead(
            f"cannot read {os.fspath(path)}: not valid JSON "
            f"({exc.msg} at line {exc.lineno} column {exc.colno})"
        ) from exc
    except ValueError as exc:
        # json.loads raises a plain ValueError, not JSONDecodeError, for an
        # integer literal past the interpreter's digit limit.
        raise CouldNotRead(
            f"cannot read {os.fspath(path)}: not valid JSON ({exc})"
        ) from exc
    except RecursionError as exc:
        raise CouldNotRead(
            f"cannot read {os.fspath(path)}: JSON is nested too deeply to parse"
        ) from exc


__all__ = [
    "Entry",
    "walk",
    "safetensors_files",
    "list_dir",
    "read_bytes",
    "open_binary",
    "read_all",
    "read_text_utf8",
    "read_json",
    "MAX_VIA_SYMLINK_DIR",
]
