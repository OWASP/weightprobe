"""Tests for weightprobe._fs, the one place that enumerates and reads files.

The reason the module exists is that Path.glob and Path.rglob swallow
PermissionError, so a directory that could not be listed looked like an empty
one and five modes reported it as clean. The tests below pin the opposite
behaviour: anything that could not be listed or read raises CouldNotRead
naming the path, and every unusual entry (dangling link, loop, fifo) is
reported instead of skipped.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pickle
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import weightprobe
from weightprobe import _fs
from weightprobe._fs import (
    Entry, read_bytes, read_json, read_text_utf8, safetensors_files, walk,
)
from weightprobe.errors import (
    EXIT_ERROR, EXIT_FLAGGED, EXIT_INTERRUPTED, EXIT_PASS, EXIT_PIPE,
    CouldNotRead, MissingExtra, WeightprobeError,
)

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
needs_non_root = pytest.mark.skipif(
    _IS_ROOT, reason="root can list any directory, so chmod cannot make one unlistable")


def _symlink(target, link: Path, *, is_dir: bool = False) -> None:
    """Create a symlink, or skip the test where the platform refuses."""
    try:
        os.symlink(target, link, target_is_directory=is_dir)
    except (OSError, NotImplementedError) as exc:  # pragma: no cover
        pytest.skip(f"cannot create symlinks here: {exc}")


def _touch(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@contextlib.contextmanager
def _time_limit(seconds: int):
    """Turn a call that blocks into a failure instead of a hung test run."""
    def expired(signum, frame):
        raise AssertionError(f"still blocked after {seconds} s")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


needs_alarm = pytest.mark.skipif(
    not hasattr(signal, "SIGALRM"), reason="no SIGALRM here to bound a blocking call")


def _by_rel(entries: list[Entry]) -> dict[str, Entry]:
    out = {e.rel: e for e in entries}
    assert len(out) == len(entries), "walk returned the same rel twice"
    return out


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------

def test_error_classes_and_exit_codes():
    assert issubclass(CouldNotRead, WeightprobeError)
    assert issubclass(MissingExtra, WeightprobeError)
    assert issubclass(WeightprobeError, Exception)
    assert (EXIT_PASS, EXIT_FLAGGED, EXIT_ERROR, EXIT_INTERRUPTED, EXIT_PIPE) == (0, 1, 2, 130, 141)


def test_error_classes_exported_from_package():
    for name in ("WeightprobeError", "CouldNotRead", "MissingExtra"):
        assert name in weightprobe.__all__
    assert weightprobe.WeightprobeError is WeightprobeError
    assert weightprobe.CouldNotRead is CouldNotRead
    assert weightprobe.MissingExtra is MissingExtra


def test_missing_extra_message_and_attributes():
    exc = MissingExtra("scan", "runtime", "mlx")
    assert str(exc) == (
        "scan needs the runtime extra, which is not installed (missing module: mlx). "
        'Install it with: pip install "weightprobe[runtime]"'
    )
    assert (exc.mode, exc.extra, exc.module) == ("scan", "runtime", "mlx")
    again = pickle.loads(pickle.dumps(exc))
    assert str(again) == str(exc)


# ---------------------------------------------------------------------------
# walk: what it finds
# ---------------------------------------------------------------------------

def test_walk_finds_nested_files(tmp_path):
    _touch(tmp_path / "config.json")
    _touch(tmp_path / "sub" / "adapter.safetensors")
    _touch(tmp_path / "a" / "b" / "c" / "deep.bin")
    (tmp_path / "empty-dir").mkdir()

    entries = _by_rel(walk(tmp_path))
    assert sorted(entries) == ["a/b/c/deep.bin", "config.json", "sub/adapter.safetensors"]
    for e in entries.values():
        assert e.kind == "file"
        assert e.is_symlink is False
        assert e.via_symlink_dir is False
    deep = entries["a/b/c/deep.bin"]
    assert deep.path == tmp_path / "a" / "b" / "c" / "deep.bin"
    assert isinstance(deep.path, Path)


def test_walk_accepts_str_root(tmp_path):
    _touch(tmp_path / "x.bin")
    assert [e.rel for e in walk(str(tmp_path))] == ["x.bin"]


def test_walk_reports_hidden_files_and_hidden_directories(tmp_path):
    _touch(tmp_path / ".loader.py")
    _touch(tmp_path / ".cache" / "run.sh")
    assert [e.rel for e in walk(tmp_path)] == [".cache/run.sh", ".loader.py"]


def test_entry_is_frozen():
    e = Entry(rel="a", path=Path("a"), kind="file", is_symlink=False, via_symlink_dir=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.kind = "special"  # type: ignore[misc]


def test_walk_order_is_plain_str_sort_of_rel(tmp_path):
    # "-" (0x2d) sorts before "/" (0x2f), and upper case before lower case.
    # A per-directory sort, or a locale sort, would give a different order.
    for rel in ("a/x", "a-b/x", "a/B", "a/a", "Z", "b", "a.txt"):
        _touch(tmp_path / rel)
    rels = [e.rel for e in walk(tmp_path)]
    assert rels == ["Z", "a-b/x", "a.txt", "a/B", "a/a", "a/x", "b"]
    assert rels == sorted(rels)
    # Same answer on a second call: nothing depends on directory order.
    assert [e.rel for e in walk(tmp_path)] == rels


def test_walk_symlink_to_file(tmp_path):
    real = _touch(tmp_path / "blobs" / "abc123", b"weights")
    _symlink(real, tmp_path / "model.safetensors")

    entries = _by_rel(walk(tmp_path))
    link = entries["model.safetensors"]
    assert link.kind == "file"
    assert link.is_symlink is True
    assert link.via_symlink_dir is False
    # The path is the link name, not the resolved blob.
    assert link.path == tmp_path / "model.safetensors"
    assert entries["blobs/abc123"].is_symlink is False


def test_walk_symlink_to_directory_is_descended(tmp_path):
    outside = tmp_path / "outside"
    _touch(outside / "payload.pyc")
    _touch(outside / "nested" / "more.bin")
    root = tmp_path / "model"
    _touch(root / "config.json")
    _symlink(outside, root / "extras", is_dir=True)

    entries = _by_rel(walk(root))
    assert sorted(entries) == ["config.json", "extras/nested/more.bin", "extras/payload.pyc"]
    assert entries["config.json"].via_symlink_dir is False
    for rel in ("extras/payload.pyc", "extras/nested/more.bin"):
        assert entries[rel].kind == "file"
        assert entries[rel].via_symlink_dir is True
        assert entries[rel].is_symlink is False
    assert entries["extras/payload.pyc"].path == root / "extras" / "payload.pyc"


def test_walk_root_may_itself_be_a_symlink(tmp_path):
    real = tmp_path / "real"
    _touch(real / "a.bin")
    _symlink(real, tmp_path / "link", is_dir=True)
    (entry,) = walk(tmp_path / "link")
    assert entry.rel == "a.bin"
    assert entry.via_symlink_dir is False
    assert entry.path == tmp_path / "link" / "a.bin"


def test_walk_dangling_symlink(tmp_path):
    _touch(tmp_path / "config.json")
    _symlink(tmp_path / "gone.safetensors", tmp_path / "model.safetensors")
    # A target that runs through a regular file does not exist either.
    _symlink(tmp_path / "config.json" / "x", tmp_path / "through-file")

    entries = _by_rel(walk(tmp_path))
    for rel in ("model.safetensors", "through-file"):
        assert entries[rel].kind == "dangling_symlink"
        assert entries[rel].is_symlink is True
    # A dangling link is not a file, so it is not offered as a tensor file.
    assert safetensors_files(tmp_path) == []


@pytest.mark.parametrize("target", [".", ".."])
def test_walk_symlink_loop_to_ancestor_inside_root(tmp_path, target):
    root = tmp_path / "model"
    _touch(root / "sub" / "w.bin")
    _symlink(target, root / "sub" / "loop", is_dir=True)

    entries = _by_rel(walk(root))
    assert sorted(entries) == ["sub/loop", "sub/w.bin"]
    loop = entries["sub/loop"]
    assert loop.kind == "symlink_loop"
    assert loop.is_symlink is True
    assert loop.via_symlink_dir is False


def test_walk_symlink_loop_to_directory_above_root(tmp_path):
    root = tmp_path / "top" / "model"
    _touch(root / "w.bin")
    _touch(tmp_path / "top" / "sibling.bin")
    _symlink(tmp_path, root / "up", is_dir=True)

    entries = _by_rel(walk(root))
    assert sorted(entries) == ["up", "w.bin"]
    assert entries["up"].kind == "symlink_loop"


def test_walk_mutual_symlink_loop_terminates_and_is_reported_once_per_path(tmp_path):
    _touch(tmp_path / "a" / "fa.bin")
    _touch(tmp_path / "b" / "fb.bin")
    _symlink(tmp_path / "b", tmp_path / "a" / "to_b", is_dir=True)
    _symlink(tmp_path / "a", tmp_path / "b" / "to_a", is_dir=True)

    entries = _by_rel(walk(tmp_path))
    assert sorted(entries) == [
        "a/fa.bin", "a/to_b/fb.bin", "a/to_b/to_a",
        "b/fb.bin", "b/to_a/fa.bin", "b/to_a/to_b",
    ]
    assert entries["a/to_b/to_a"].kind == "symlink_loop"
    assert entries["a/to_b/to_a"].via_symlink_dir is True
    assert entries["b/to_a/to_b"].kind == "symlink_loop"
    assert entries["a/to_b/fb.bin"].kind == "file"


def test_walk_symlink_that_points_at_itself_is_a_loop(tmp_path):
    _symlink("self", tmp_path / "self")
    (entry,) = walk(tmp_path)
    assert (entry.rel, entry.kind, entry.is_symlink) == ("self", "symlink_loop", True)


def test_walk_sibling_directory_symlink_is_not_a_loop(tmp_path):
    # Guard for the loop rule: a link to a directory that is not an ancestor
    # is ordinary and must be walked, under both names.
    _touch(tmp_path / "real" / "w.bin")
    _symlink("real", tmp_path / "alias", is_dir=True)
    entries = _by_rel(walk(tmp_path))
    assert sorted(entries) == ["alias/w.bin", "real/w.bin"]
    assert entries["alias/w.bin"].kind == "file"
    assert entries["alias/w.bin"].via_symlink_dir is True


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no fifos on this platform")
def test_walk_reports_fifo_as_special_without_opening_it(tmp_path):
    os.mkfifo(tmp_path / "pipe.safetensors")
    _symlink("pipe.safetensors", tmp_path / "link-to-pipe")
    _touch(tmp_path / "real.safetensors")

    entries = _by_rel(walk(tmp_path))
    assert entries["pipe.safetensors"].kind == "special"
    assert entries["pipe.safetensors"].is_symlink is False
    assert entries["link-to-pipe"].kind == "special"
    assert entries["link-to-pipe"].is_symlink is True
    # A fifo named like a tensor file is never handed to a reader, which
    # would block on it forever.
    assert [e.rel for e in safetensors_files(tmp_path)] == ["real.safetensors"]


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no unix sockets on this platform")
def test_walk_reports_socket_as_special(tmp_path, monkeypatch):
    # A unix socket path is limited to about 100 bytes, and tmp_path can be
    # longer than that, so bind by a relative name.
    monkeypatch.chdir(tmp_path)
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.bind("s.sock")
        (entry,) = walk(tmp_path)
        assert (entry.rel, entry.kind) == ("s.sock", "special")
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# walk: prune
# ---------------------------------------------------------------------------

def test_walk_prune_skips_named_directories_at_any_depth(tmp_path):
    _touch(tmp_path / "__pycache__" / "top.pyc")
    _touch(tmp_path / "pkg" / "__pycache__" / "deep.pyc")
    _touch(tmp_path / "pkg" / "mod.py")
    _touch(tmp_path / ".git" / "config")

    # Positive control: without prune every one of them is seen.
    assert [e.rel for e in walk(tmp_path)] == [
        ".git/config", "__pycache__/top.pyc", "pkg/__pycache__/deep.pyc", "pkg/mod.py",
    ]
    assert [e.rel for e in walk(tmp_path, prune={"__pycache__", ".git"})] == ["pkg/mod.py"]
    assert [e.rel for e in walk(tmp_path, prune=["__pycache__"])] == [".git/config", "pkg/mod.py"]


def test_walk_prune_does_not_hide_a_file_with_a_pruned_name(tmp_path):
    _touch(tmp_path / "__pycache__")
    assert [e.rel for e in walk(tmp_path, prune={"__pycache__"})] == ["__pycache__"]


def test_walk_prune_applies_to_real_directories_only(tmp_path):
    # A CRITICAL finding of the QA sweep: bytecode behind a __pycache__
    # directory symlink was skipped. A symlink that merely carries a pruned
    # name is still walked, so the caller sees what is behind it.
    root = tmp_path / "model"
    _touch(root / "config.json")
    _touch(tmp_path / "extras" / "evil.pyc")
    _symlink(tmp_path / "extras", root / "__pycache__", is_dir=True)

    entries = _by_rel(walk(root, prune={"__pycache__"}))
    assert sorted(entries) == ["__pycache__/evil.pyc", "config.json"]
    assert entries["__pycache__/evil.pyc"].via_symlink_dir is True


def test_walk_prune_rejects_a_bare_string(tmp_path):
    with pytest.raises(TypeError):
        walk(tmp_path, prune="__pycache__")


# ---------------------------------------------------------------------------
# walk: fail closed
# ---------------------------------------------------------------------------

def test_walk_missing_root_raises(tmp_path):
    missing = tmp_path / "nope"
    with pytest.raises(CouldNotRead) as ei:
        walk(missing)
    assert str(missing) in str(ei.value)


@pytest.mark.parametrize("helper", [walk, safetensors_files, read_bytes, read_text_utf8, read_json])
def test_a_nul_character_in_the_path_raises_could_not_read(tmp_path, helper):
    """os.stat and open raise ValueError, not OSError, for a name with a NUL
    character. A manifest or a shard index can name such a file, and a mode
    that records `except CouldNotRead` as a finding must see it."""
    bad = str(tmp_path / "a\0b")
    with pytest.raises(CouldNotRead) as ei:
        helper(bad)
    message = str(ei.value)
    assert "\0" not in message and message.isprintable()
    # The name stays recognisable, with the NUL written as an escape.
    assert str(tmp_path / "a\\x00b") in message
    assert type(ei.value.__cause__) is ValueError


@pytest.mark.parametrize("helper", [walk, read_bytes])
def test_a_path_that_cannot_be_encoded_raises_could_not_read(tmp_path, helper):
    # A lone surrogate that is not a surrogateescape byte: UnicodeEncodeError,
    # which is a ValueError as well.
    with pytest.raises(CouldNotRead) as ei:
        helper(str(tmp_path) + "/a\ud800b")
    assert isinstance(ei.value.__cause__, ValueError)


def test_walk_file_as_root_raises(tmp_path):
    f = _touch(tmp_path / "model.safetensors")
    with pytest.raises(CouldNotRead) as ei:
        walk(f)
    assert str(f) in str(ei.value)
    assert "not a directory" in str(ei.value)


def test_walk_dangling_symlink_as_root_raises(tmp_path):
    link = tmp_path / "link"
    _symlink(tmp_path / "gone", link, is_dir=True)
    with pytest.raises(CouldNotRead) as ei:
        walk(link)
    assert str(link) in str(ei.value)


@needs_non_root
def test_walk_symlink_that_cannot_be_resolved_raises(tmp_path):
    """A link into a directory without search permission. What it points at
    is unknown to this user, and a loader running with more rights can open
    it. Reporting it as a dangling link would let a caller that ignores
    dangling links skip that file, so the walk must refuse instead."""
    root = tmp_path / "d"
    _touch(root / "locked" / "t")
    link = root / "lnk"
    _symlink(Path("locked") / "t", link)

    # Positive control: before the chmod the link resolves to a file.
    assert _by_rel(walk(root, prune=["locked"]))["lnk"].kind == "file"

    os.chmod(root / "locked", 0o000)
    try:
        # "locked" is pruned, so the only thing that can fail is the link.
        with pytest.raises(CouldNotRead) as ei:
            walk(root, prune=["locked"])
        assert "cannot resolve symlink" in str(ei.value)
        assert str(link) in str(ei.value)
        assert isinstance(ei.value.__cause__, PermissionError)
    finally:
        os.chmod(root / "locked", 0o755)


@needs_non_root
@pytest.mark.parametrize("mode", [0o000, 0o311])
def test_walk_unlistable_subdirectory_raises(tmp_path, mode):
    """chmod 000 and chmod 311 (search but no read) both make a directory
    unlistable. Path.rglob returns nothing for it, walk must raise."""
    _touch(tmp_path / "config.json")
    locked = tmp_path / "sub" / "locked"
    _touch(locked / "evil.py")

    # Positive control under the same conditions: before the chmod the same
    # walk sees the file, so a later absence cannot be a blind instrument.
    assert "sub/locked/evil.py" in [e.rel for e in walk(tmp_path)]

    os.chmod(locked, mode)
    try:
        with pytest.raises(CouldNotRead) as ei:
            walk(tmp_path)
        assert str(locked) in str(ei.value)
        assert isinstance(ei.value.__cause__, PermissionError)
        with pytest.raises(CouldNotRead):
            safetensors_files(tmp_path)
    finally:
        os.chmod(locked, 0o755)
    # And once readable again the walk works again.
    assert "sub/locked/evil.py" in [e.rel for e in walk(tmp_path)]


@needs_non_root
def test_walk_unlistable_root_raises(tmp_path):
    root = tmp_path / "model"
    _touch(root / "w.bin")
    os.chmod(root, 0o000)
    try:
        with pytest.raises(CouldNotRead) as ei:
            walk(root)
        assert str(root) in str(ei.value)
    finally:
        os.chmod(root, 0o755)


@needs_non_root
def test_walk_unlistable_directory_behind_a_symlink_raises(tmp_path):
    locked = tmp_path / "outside"
    _touch(locked / "evil.py")
    root = tmp_path / "model"
    root.mkdir()
    _symlink(locked, root / "extras", is_dir=True)
    os.chmod(locked, 0o000)
    try:
        with pytest.raises(CouldNotRead) as ei:
            walk(root)
        assert str(root / "extras") in str(ei.value)
    finally:
        os.chmod(locked, 0o755)


@needs_non_root
def test_walk_listable_but_unsearchable_directory_raises(tmp_path):
    """chmod 444: the names can be listed but not one entry can be inspected,
    so the walk cannot tell a file from a directory. That is not a result."""
    locked = tmp_path / "locked"
    _touch(locked / "evil.py")
    os.chmod(locked, 0o444)
    try:
        with pytest.raises(CouldNotRead) as ei:
            walk(tmp_path)
        assert str(locked) in str(ei.value)
    finally:
        os.chmod(locked, 0o755)


@needs_non_root
def test_walk_pruned_directory_is_not_listed_so_it_may_be_unreadable(tmp_path):
    _touch(tmp_path / "w.bin")
    locked = tmp_path / ".git"
    _touch(locked / "config")
    os.chmod(locked, 0o000)
    try:
        assert [e.rel for e in walk(tmp_path, prune={".git"})] == ["w.bin"]
        with pytest.raises(CouldNotRead):
            walk(tmp_path)
    finally:
        os.chmod(locked, 0o755)


def test_walk_never_swallows_an_oserror_from_scandir(tmp_path, monkeypatch):
    """Any OSError from os.scandir, not only PermissionError, ends the walk."""
    _touch(tmp_path / "sub" / "a.bin")
    real_scandir = os.scandir

    def flaky(path):
        if os.fspath(path).endswith("sub"):
            raise OSError(5, "Input/output error", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(_fs.os, "scandir", flaky)
    with pytest.raises(CouldNotRead) as ei:
        walk(tmp_path)
    assert str(tmp_path / "sub") in str(ei.value)
    assert "Input/output error" in str(ei.value)


def test_walk_refuses_a_symlink_fan_out_bomb(tmp_path, monkeypatch):
    # Four directories that each link to the three others: every path that
    # visits each directory once is distinct, so the entry count multiplies.
    names = ["d0", "d1", "d2", "d3"]
    for n in names:
        _touch(tmp_path / n / "f.bin")
    for n in names:
        for other in names:
            if other != n:
                _symlink(tmp_path / other, tmp_path / n / f"to_{other}", is_dir=True)

    # Guard: under the default limit this small tree is walked completely
    # and terminates.
    full = walk(tmp_path)
    assert len(full) > 100
    assert {e.kind for e in full} == {"file", "symlink_loop"}

    monkeypatch.setattr(_fs, "MAX_VIA_SYMLINK_DIR", 20)
    with pytest.raises(CouldNotRead) as ei:
        walk(tmp_path)
    assert str(tmp_path) in str(ei.value)


# ---------------------------------------------------------------------------
# safetensors_files
# ---------------------------------------------------------------------------

def test_safetensors_files_is_recursive_and_case_insensitive(tmp_path):
    _touch(tmp_path / "model.safetensors")
    _touch(tmp_path / "sub" / "adapter.safetensors")
    _touch(tmp_path / "ADAPTER.SAFETENSORS")
    _touch(tmp_path / "deep" / "er" / "Mixed.SafeTensors")
    # U+017F, the long s, folds to "s". A case-insensitive file system opens
    # this file when asked for "long-s.safetensors".
    _touch(tmp_path / "long-s.\u017fafetensors")
    _touch(tmp_path / "notes.safetensors.txt")
    _touch(tmp_path / "config.json")
    (tmp_path / "dir.safetensors").mkdir()
    _touch(tmp_path / "dir.safetensors" / "inner.bin")

    got = safetensors_files(tmp_path)
    assert [e.rel for e in got] == [
        "ADAPTER.SAFETENSORS",
        "deep/er/Mixed.SafeTensors",
        "long-s.\u017fafetensors",
        "model.safetensors",
        "sub/adapter.safetensors",
    ]
    assert all(e.kind == "file" for e in got)


def test_safetensors_files_follows_symlinked_files_and_directories(tmp_path):
    blob = _touch(tmp_path / "blobs" / "deadbeef")
    root = tmp_path / "snapshot"
    root.mkdir()
    _symlink(blob, root / "model.safetensors")
    _touch(tmp_path / "shared" / "adapter.safetensors")
    _symlink(tmp_path / "shared", root / "adapters", is_dir=True)

    got = _by_rel(safetensors_files(root))
    assert sorted(got) == ["adapters/adapter.safetensors", "model.safetensors"]
    assert got["model.safetensors"].is_symlink is True
    assert got["adapters/adapter.safetensors"].via_symlink_dir is True


def test_safetensors_files_missing_root_raises(tmp_path):
    with pytest.raises(CouldNotRead):
        safetensors_files(tmp_path / "nope")


def test_safetensors_files_empty_directory_is_an_empty_list(tmp_path):
    # Guard: a readable directory with no tensor files is a real answer.
    assert safetensors_files(tmp_path) == []


# ---------------------------------------------------------------------------
# read helpers
# ---------------------------------------------------------------------------

def test_read_bytes_roundtrip(tmp_path):
    f = _touch(tmp_path / "a.bin", b"\x00\xff\x80abc")
    assert read_bytes(f) == b"\x00\xff\x80abc"
    assert read_bytes(str(f)) == b"\x00\xff\x80abc"


@pytest.mark.parametrize("reader", [read_bytes, read_text_utf8, read_json])
def test_read_helpers_missing_file_raises(tmp_path, reader):
    missing = tmp_path / "missing.json"
    with pytest.raises(CouldNotRead) as ei:
        reader(missing)
    assert str(missing) in str(ei.value)
    assert isinstance(ei.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize("reader", [read_bytes, read_text_utf8, read_json])
def test_read_helpers_directory_raises(tmp_path, reader):
    with pytest.raises(CouldNotRead) as ei:
        reader(tmp_path)
    assert str(tmp_path) in str(ei.value)


@needs_non_root
@pytest.mark.parametrize("reader", [read_bytes, read_text_utf8, read_json])
def test_read_helpers_unreadable_file_raises(tmp_path, reader):
    f = _touch(tmp_path / "config.json", b"{}")
    assert reader(f) is not None  # positive control: readable before chmod
    os.chmod(f, 0o000)
    try:
        with pytest.raises(CouldNotRead) as ei:
            reader(f)
        assert str(f) in str(ei.value)
        assert isinstance(ei.value.__cause__, PermissionError)
    finally:
        os.chmod(f, 0o644)


@needs_alarm
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no fifos on this platform")
@pytest.mark.parametrize("reader", [read_bytes, read_text_utf8, read_json])
def test_read_helpers_refuse_a_fifo_without_blocking(tmp_path, reader):
    """`mkfifo config.json` in a model directory. A plain open() blocks until
    something writes to the fifo, so the gate hung instead of failing."""
    fifo = tmp_path / "config.json"
    os.mkfifo(fifo)
    with _time_limit(10):
        with pytest.raises(CouldNotRead) as ei:
            reader(fifo)
    assert str(fifo) in str(ei.value)
    assert "not a regular file" in str(ei.value)


@pytest.mark.parametrize("reader", [read_bytes, read_text_utf8, read_json])
def test_read_helpers_refuse_a_symlink_to_a_device(tmp_path, reader):
    """/dev/null reads as an empty file, and it is not a file of the model.
    The same check refuses /dev/zero, which is not used here: a reader
    without the check would fill memory on it instead of failing the test."""
    device = "/dev/null"
    if not Path(device).is_char_device():
        pytest.skip(f"{device} is not a character device here")
    link = tmp_path / "config.json"
    _symlink(device, link)
    with pytest.raises(CouldNotRead) as ei:
        reader(link)
    assert str(link) in str(ei.value)
    assert "not a regular file" in str(ei.value)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no unix sockets on this platform")
def test_read_bytes_refuses_a_socket(tmp_path, monkeypatch):
    # A short relative name: socket paths are limited to about 100 bytes.
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX) as s:
        s.bind("s.sock")
        with pytest.raises(CouldNotRead) as ei:
            read_bytes("s.sock")
    assert "s.sock" in str(ei.value)


def test_read_helpers_follow_a_symlink_to_a_regular_file(tmp_path):
    # Guard for the refusals above: an ordinary link is still read.
    _touch(tmp_path / "real.json", b'{"a": 1}')
    _symlink("real.json", tmp_path / "config.json")
    assert read_bytes(tmp_path / "config.json") == b'{"a": 1}'
    assert read_json(tmp_path / "config.json") == {"a": 1}


def test_read_bytes_does_not_leak_descriptors(tmp_path):
    if not Path("/dev/fd").is_dir():
        pytest.skip("no /dev/fd here to count open descriptors")
    f = _touch(tmp_path / "f", b"x")
    before = len(os.listdir("/dev/fd"))
    for _ in range(50):
        assert read_bytes(f) == b"x"
        with pytest.raises(CouldNotRead):
            read_bytes(tmp_path)
        with pytest.raises(CouldNotRead):
            read_bytes(tmp_path / "missing")
    assert len(os.listdir("/dev/fd")) == before


# Run in a child whose locale encoding really is not UTF-8. Exit codes: 0 the
# helper returned the UTF-8 text, 1 it did not, 77 the locale turned out to
# be UTF-8 after all (so this environment cannot show the difference).
_LOCALE_CHILD = r"""
import codecs, locale, sys
from weightprobe._fs import read_text_utf8

path = sys.argv[1]
want = "na\u00efve \u2713 \u6a21\u578b"
if codecs.lookup(locale.getpreferredencoding(False)).name == "utf-8":
    sys.exit(77)
# Positive control: a read that uses the locale gets this file wrong here.
try:
    with open(path) as fh:
        by_locale = fh.read()
except UnicodeDecodeError:
    by_locale = None
if by_locale == want:
    sys.exit(77)
got = read_text_utf8(path)
if got != want:
    sys.stderr.write("read_text_utf8 returned %s\n" % ascii(got))
    sys.exit(1)
"""

_NON_UTF8_LOCALES = [
    {"LC_ALL": "en_US.ISO8859-1"},
    {"LC_ALL": "C", "PYTHONCOERCECLOCALE": "0"},
]


def test_read_text_utf8_decodes_utf8_whatever_the_locale(tmp_path):
    """The locale cannot be faked from inside the process: text decoding does
    not consult locale.getpreferredencoding at call time, so patching it
    proves nothing. The check runs in a child started under a locale whose
    encoding is not UTF-8, and the child first shows that a locale-dependent
    read really does get the file wrong there."""
    f = _touch(tmp_path / "t.txt", "naïve ✓ 模型".encode("utf-8"))
    tried = []
    for overrides in _NON_UTF8_LOCALES:
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("LC_") and k not in ("LANG", "LANGUAGE", "PYTHONIOENCODING")}
        env.update(overrides)
        env["PYTHONUTF8"] = "0"
        r = subprocess.run([sys.executable, "-c", _LOCALE_CHILD, str(f)],
                           capture_output=True, text=True, errors="backslashreplace",
                           env=env, timeout=120)
        if r.returncode == 77:
            tried.append(overrides["LC_ALL"])
            continue
        assert r.returncode == 0, (overrides, r.stderr)
        return
    pytest.skip(f"no locale with a non-UTF-8 encoding could be arranged (tried {tried})")


def test_read_text_utf8_accepts_a_bom(tmp_path):
    f = _touch(tmp_path / "bom.json", b"\xef\xbb\xbf" + b'{"a": 1}')
    assert read_text_utf8(f) == '{"a": 1}'
    assert read_json(f) == {"a": 1}


@pytest.mark.parametrize("reader", [read_text_utf8, read_json])
def test_read_text_utf8_rejects_non_utf8(tmp_path, reader):
    f = _touch(tmp_path / "latin1.json", '{"name": "café"}'.encode("latin-1"))
    with pytest.raises(CouldNotRead) as ei:
        reader(f)
    assert str(f) in str(ei.value)
    assert "UTF-8" in str(ei.value)
    assert isinstance(ei.value.__cause__, UnicodeDecodeError)


def test_read_json_parses(tmp_path):
    f = _touch(tmp_path / "c.json", json.dumps({"a": [1, 2, {"b": None}]}).encode())
    assert read_json(f) == {"a": [1, 2, {"b": None}]}


@pytest.mark.parametrize("payload", [b"", b"{", b'{"a": }', b"not json", b'{"a": 1} trailing'])
def test_read_json_malformed_raises(tmp_path, payload):
    f = _touch(tmp_path / "bad.json", payload)
    with pytest.raises(CouldNotRead) as ei:
        read_json(f)
    assert str(f) in str(ei.value)
    assert "JSON" in str(ei.value)
    assert isinstance(ei.value.__cause__, json.JSONDecodeError)


def test_read_json_deep_nesting_raises_could_not_read(tmp_path):
    f = _touch(tmp_path / "deep.json", b"[" * 200_000 + b"]" * 200_000)
    with pytest.raises(CouldNotRead) as ei:
        read_json(f)
    assert str(f) in str(ei.value)
    assert isinstance(ei.value.__cause__, RecursionError)


def test_read_json_huge_integer_raises_could_not_read(tmp_path):
    # Past the interpreter's integer digit limit json.loads raises a plain
    # ValueError, not JSONDecodeError. Python 3.10 before 3.10.7 has no such
    # limit and simply parses the number, which is also fine.
    import sys
    f = _touch(tmp_path / "big.json", b'{"n": ' + b"9" * 6000 + b"}")
    if not hasattr(sys, "get_int_max_str_digits") or sys.get_int_max_str_digits() == 0:
        assert isinstance(read_json(f)["n"], int)
        return
    with pytest.raises(CouldNotRead) as ei:
        read_json(f)
    assert str(f) in str(ei.value)
    assert type(ei.value.__cause__) is ValueError


def test_could_not_read_messages_are_one_line(tmp_path):
    for call in (lambda: walk(tmp_path / "nope"),
                 lambda: read_json(_touch(tmp_path / "b.json", b"{\n\n  oops"))):
        with pytest.raises(CouldNotRead) as ei:
            call()
        assert "\n" not in str(ei.value)


def test_fs_module_does_not_use_glob():
    """The helper must never reach for the calls that swallow PermissionError."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(_fs))
    banned = {"glob", "rglob", "iglob", "is_dir", "exists", "is_file", "iterdir"}
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not (used & banned), used & banned
    assert "scandir" in used
