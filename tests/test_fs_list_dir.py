"""`_fs.list_dir`: the top-level listing for modes that open files by fixed
names at the top of a directory (scan, live-probe, rev-trigger).

It fails closed exactly where `walk` does for the directory itself, but a
subdirectory is neither listed nor reported, so one that cannot be listed
cannot change the result of a mode that never reads it.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from weightprobe import _fs
from weightprobe.errors import CouldNotRead

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
_POSIX = os.name == "posix"


def _tree(tmp_path: Path) -> Path:
    d = tmp_path / "d"
    (d / "sub" / "deeper").mkdir(parents=True)
    (d / "a.json").write_text("{}")
    (d / "B.safetensors").write_bytes(b"x")
    (d / "sub" / "c.json").write_text("{}")
    (d / "sub" / "deeper" / "e.json").write_text("{}")
    return d


def test_lists_the_top_level_files_only(tmp_path):
    d = _tree(tmp_path)
    # Instrument: walk sees the nested files, so their absence below is the
    # scope, not a listing that sees nothing.
    assert {e.rel for e in _fs.walk(d)} == {"a.json", "B.safetensors",
                                            "sub/c.json", "sub/deeper/e.json"}
    got = _fs.list_dir(d)
    assert [e.rel for e in got] == ["B.safetensors", "a.json"]
    assert all(e.kind == _fs.KIND_FILE and not e.via_symlink_dir for e in got)
    assert got[1].path == d / "a.json"


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs POSIX permissions, not root")
def test_an_unlistable_subdirectory_is_not_an_error(tmp_path):
    d = _tree(tmp_path)
    (d / "sub").chmod(0o000)
    try:
        with pytest.raises(CouldNotRead, match="cannot list directory"):
            _fs.walk(d)  # instrument: the recursive walk does fail here
        assert [e.rel for e in _fs.list_dir(d)] == ["B.safetensors", "a.json"]
    finally:
        (d / "sub").chmod(0o755)


def test_missing_root_and_file_root_are_could_not_read(tmp_path):
    with pytest.raises(CouldNotRead, match="no such directory"):
        _fs.list_dir(tmp_path / "nope")
    f = tmp_path / "f"
    f.write_text("x")
    with pytest.raises(CouldNotRead, match="not a directory"):
        _fs.list_dir(f)


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs POSIX permissions, not root")
@pytest.mark.parametrize("mode", [0o311, 0o000])
def test_unlistable_root_is_could_not_read(tmp_path, mode):
    d = _tree(tmp_path)
    d.chmod(mode)
    try:
        with pytest.raises(CouldNotRead, match="cannot list directory"):
            _fs.list_dir(d)
    finally:
        d.chmod(0o755)


@pytest.mark.skipif(not _POSIX or not hasattr(os, "mkfifo"), reason="symlinks and fifos")
def test_entries_are_classified_like_walk(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "real.json").write_text("{}")
    os.mkfifo(d / "fifo.safetensors")
    os.symlink(tmp_path / "gone", d / "dangling.json")
    os.symlink(d / "loop", d / "loop")
    os.symlink(d / "real.json", d / "link.json")
    (tmp_path / "other").mkdir()
    os.symlink(tmp_path / "other", d / "dirlink")
    got = {e.rel: (e.kind, e.is_symlink) for e in _fs.list_dir(d)}
    assert got == {
        "real.json": (_fs.KIND_FILE, False),
        "fifo.safetensors": (_fs.KIND_SPECIAL, False),
        "dangling.json": (_fs.KIND_DANGLING_SYMLINK, True),
        "loop": (_fs.KIND_SYMLINK_LOOP, True),
        "link.json": (_fs.KIND_FILE, True),
    }
    top = {e.rel: (e.kind, e.is_symlink) for e in _fs.walk(d) if "/" not in e.rel}
    assert top == got
