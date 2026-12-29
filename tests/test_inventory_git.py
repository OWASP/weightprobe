"""inventory and the inside of a .git directory.

Review findings after the first hardening round: inventory skipped
everything under .git except a directory named exactly `hooks` directly
below it, and printed that hooks were still checked. git also runs hooks
from `.git/HOOKS` on a case-insensitive volume, from the git directories of
submodules (`.git/modules/<name>/hooks`), from any directory core.hooksPath
names, and runs commands named in `.git/config` (core.fsmonitor and
others). At the same time a plain clone went from CLEAN to CLEAN-at-floor
because of the hook samples every clone carries.

The rule now is the other way round: only a fixed list of data that git
never executes (objects, refs, logs, lfs, info, HEAD and similar) is
skipped. Everything else under .git is classified, and a git config file is
parsed for keys that make git run a command.

Test payloads are inert: a few bytes of text, never a working program, and
nothing here is executed. The real-git test sets config keys with
`git config` only and never runs a command that would read them.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe import inventory as inv
from weightprobe.inventory import scan_inventory

_POSIX = os.name == "posix"
_INERT = b"# inert test payload\n"
_HOOK = b"#!/bin/sh\n" + _INERT


def _repo(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(b"\x00" * 16)
    (d / "config.json").write_text('{"model_type": "llama"}')
    (d / "README.md").write_text("# Model")
    return d


def _put(path: Path, data: bytes = _INERT, mode: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mode is not None:
        path.chmod(mode)
    return path


def _gitdir(d: Path) -> Path:
    """The minimum git writes into a git directory."""
    _put(d / "HEAD", b"ref: refs/heads/main\n")
    _put(d / "objects" / "ab" / "cdef0123", b"x\x01inert object")
    _put(d / "refs" / "heads" / "main", b"0" * 40 + b"\n")
    _put(d / "description", b"Unnamed repository\n")
    return d


def _sev(rep, rel: str) -> str | None:
    for f in rep.findings:
        if f.relative_path == rel:
            return f.severity
    return None


def _reason(rep, rel: str) -> str:
    for f in rep.findings:
        if f.relative_path == rel:
            return f.reason
    raise AssertionError(f"{rel} is not a finding")


def _run(argv, capsys):
    rc = cli.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


# ---------------------------------------------------------------------------
# BLOCKING: hooks git runs from places other than .git/hooks
# ---------------------------------------------------------------------------

def test_uppercase_hooks_directory_is_classified(tmp_path, capsys):
    """On a case-insensitive volume git opens .git/HOOKS/post-commit when it
    looks for .git/hooks/post-commit."""
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "HOOKS" / "post-commit", _HOOK)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/HOOKS/post-commit") == "HIGH"
    rc, out, _ = _run(["inventory", str(repo)], capsys)
    assert rc == 1 and ".git/HOOKS/post-commit" in out


def test_submodule_git_directory_hooks_are_classified(tmp_path):
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _gitdir(repo / ".git" / "modules" / "sub")
    _put(repo / ".git" / "modules" / "sub" / "hooks" / "post-checkout", _HOOK)
    # A submodule whose name has a slash, and a nested submodule.
    _gitdir(repo / ".git" / "modules" / "a" / "b")
    _put(repo / ".git" / "modules" / "a" / "b" / "hooks" / "pre-push", _HOOK)
    _gitdir(repo / ".git" / "modules" / "sub" / "modules" / "inner")
    _put(repo / ".git" / "modules" / "sub" / "modules" / "inner" / "hooks" / "post-merge", _HOOK)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/modules/sub/hooks/post-checkout") == "HIGH"
    assert _sev(rep, ".git/modules/a/b/hooks/pre-push") == "HIGH"
    assert _sev(rep, ".git/modules/sub/modules/inner/hooks/post-merge") == "HIGH"
    # The data of those git directories is still skipped: 4 paths each.
    assert rep.n_paths_skipped == 4 * 4
    assert not any("objects" in f.relative_path for f in rep.findings)


def test_submodule_named_like_an_inert_directory_is_not_skipped(tmp_path):
    """A submodule called `objects` must not hide its hooks behind the name."""
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _gitdir(repo / ".git" / "modules" / "objects")
    _put(repo / ".git" / "modules" / "objects" / "hooks" / "post-checkout", _HOOK)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/modules/objects/hooks/post-checkout") == "HIGH"


def test_worktree_git_directory_is_handled_like_a_git_directory(tmp_path):
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    wt = _gitdir(repo / ".git" / "worktrees" / "w1")
    _put(wt / "commondir", b"../..\n")
    _put(wt / "gitdir", b"/elsewhere/w1/.git\n")
    _put(wt / "config.worktree", b'[core]\n\tfsmonitor = "inert-canary"\n')
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/worktrees/w1/config.worktree") == "HIGH"
    assert rep.n_paths_skipped == 4 + 4 + 2


def test_paths_under_git_that_are_not_inert_data_are_classified(tmp_path):
    """core.hooksPath can name any directory, so a directory under .git that
    git does not use for data is classified, not skipped."""
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "x" / "post-commit", _HOOK)
    _put(repo / ".git" / "rebase-merge" / "git-rebase-todo", b"pick 0000000 inert\n")
    _put(repo / ".git" / "hooks.d" / "loader.py")
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/x/post-commit") == "HIGH"
    assert _sev(rep, ".git/hooks.d/loader.py") == "HIGH"
    assert _sev(rep, ".git/rebase-merge/git-rebase-todo") == "LOW"
    assert rep.n_paths_skipped == 4


def test_inert_names_are_matched_exactly(tmp_path):
    """Real git writes these names in lower case (HEAD in upper). A differently
    cased name is not git's data on a case-sensitive volume, so it is
    classified rather than skipped: the safe direction on every volume."""
    repo = _repo(tmp_path / "r")
    # No lower-case objects directory, so on a case-insensitive volume too
    # the walk sees the name as written.
    _put(repo / ".git" / "HEAD", b"ref: refs/heads/main\n")
    _put(repo / ".git" / "OBJECTS" / "loader.py")
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/OBJECTS/loader.py") == "HIGH"


def test_uppercase_git_directory_is_classified_not_skipped(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(repo / ".GIT" / "objects" / "loader.py")
    rep = scan_inventory(repo)
    assert _sev(rep, ".GIT/objects/loader.py") == "HIGH"
    assert rep.n_paths_skipped == 0


def test_inert_git_data_is_still_skipped(tmp_path):
    """Guard: the data git never executes stays skipped and counted."""
    repo = _repo(tmp_path / "r")
    g = _gitdir(repo / ".git")
    for rel in ("packed-refs", "index", "ORIG_HEAD", "FETCH_HEAD", "COMMIT_EDITMSG",
                "logs/HEAD", "logs/refs/heads/main", "info/exclude",
                "lfs/objects/ab/cd/abcd1234", "objects/pack/pack-1.pack",
                "objects/pack/pack-1.idx", "shallow"):
        _put(g / rel, b"inert data\n")
    rep = scan_inventory(repo)
    assert rep.is_clean
    assert rep.n_paths_skipped == 4 + 12


# ---------------------------------------------------------------------------
# SHOULD_FIX: .git/config can make git run a command
# ---------------------------------------------------------------------------

_COMMAND_CONFIGS = {
    "fsmonitor": (b"[core]\n\tfsmonitor = inert-canary\n", "core.fsmonitor"),
    "hookspath": (b"[core]\n\thooksPath = .git/x\n", "core.hookspath"),
    "sshcommand": (b"[core]\n\tsshCommand = inert-canary\n", "core.sshcommand"),
    "editor": (b"[core]\n\teditor = inert-canary\n", "core.editor"),
    "pager": (b"[core]\n\tpager = inert-canary\n", "core.pager"),
    "filter-process": (b'[filter "x"]\n\tprocess = inert-canary\n', "filter.x.process"),
    "filter-legacy-smudge": (b"[filter.x]\n\tsmudge = inert-canary\n", "filter.x.smudge"),
    "textconv": (b'[diff "x"]\n\ttextconv = inert-canary\n', "diff.x.textconv"),
    "diff-external": (b"[diff]\n\texternal = inert-canary\n", "diff.external"),
    "merge-driver": (b'[merge "x"]\n\tdriver = inert-canary\n', "merge.x.driver"),
    "credential": (b"[credential]\n\thelper = inert-canary\n", "credential.helper"),
    "gpg": (b"[gpg]\n\tprogram = inert-canary\n", "gpg.program"),
    "alias-shell": (b"[alias]\n\tst = !inert-canary\n", "alias.st"),
    "include": (b"[include]\n\tpath = other.cfg\n", "include.path"),
    "includeif": (b'[includeIf "gitdir:/"]\n\tpath = other.cfg\n', "includeif.gitdir:/.path"),
    "same-line-as-section": (b"[core] fsmonitor = inert-canary\n", "core.fsmonitor"),
    "uppercase-section": (b"[CORE]\n\tFSMonitor = inert-canary\n", "core.fsmonitor"),
    "continued-line": (b"[core]\n\tfsmonitor = inert\\\n-canary\n", "core.fsmonitor"),
    "pager-command": (b"[pager]\n\tlog = inert-canary\n", "pager.log"),
    "ext-url": (b'[remote "origin"]\n\turl = ext::inert-canary\n', "remote.origin.url"),
    "upload-pack": (b'[remote "origin"]\n\tuploadpack = inert-canary\n', "remote.origin.uploadpack"),
    "lfs-transfer": (b'[lfs "customtransfer.x"]\n\tpath = inert-canary\n', "lfs.customtransfer.x.path"),
    "sendemail": (b"[sendemail]\n\ttocmd = inert-canary\n", "sendemail.tocmd"),
}


@pytest.mark.parametrize("case", sorted(_COMMAND_CONFIGS))
def test_git_config_with_a_command_key_is_high(tmp_path, capsys, case):
    data, key = _COMMAND_CONFIGS[case]
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "config", b"[core]\n\trepositoryformatversion = 0\n" + data)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/config") == "HIGH"
    assert key in _reason(rep, ".git/config")
    rc, out, _ = _run(["inventory", str(repo)], capsys)
    assert rc == 1 and ".git/config" in out


def test_submodule_git_config_is_checked(tmp_path):
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _gitdir(repo / ".git" / "modules" / "sub")
    _put(repo / ".git" / "modules" / "sub" / "config", b"[core]\n\tfsmonitor = inert-canary\n")
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/modules/sub/config") == "HIGH"


# What `git clone` and `git lfs install --local` write into .git/config.
_PLAIN_CLONE_CONFIG = b"""\
[core]
\trepositoryformatversion = 0
\tfilemode = true
\tbare = false
\tlogallrefupdates = true
\tignorecase = true
\tprecomposeunicode = true
\tfsmonitor = false
[remote "origin"]
\turl = https://hf.example/org/model
\tfetch = +refs/heads/*:refs/remotes/origin/*
[branch "main"]
\tremote = origin
\tmerge = refs/heads/main
[lfs]
\trepositoryformatversion = 0
[lfs "https://hf.example/org/model.git/info/lfs"]
\taccess = basic
[filter "lfs"]
\tclean = git-lfs clean -- %f
\tsmudge = git-lfs smudge -- %f
\tprocess = git-lfs filter-process
\trequired = true
[pager]
\tlog = false
[color]
\tpager = true
[alias]
\tst = status  # a git command, not a shell command
"""


def test_plain_git_config_is_allowed(tmp_path, capsys):
    """Guard: a clone's config, git-lfs's own filter lines and a builtin
    fsmonitor setting (a boolean, not a command) are allowed."""
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "config", _PLAIN_CLONE_CONFIG)
    rep = scan_inventory(repo)
    assert rep.is_clean, rep.findings
    assert ".git/config" in rep.allowed_files
    rc, _, _ = _run(["inventory", "--severity", "LOW", str(repo)], capsys)
    assert rc == 0


def test_git_config_parser_reads_what_git_reads():
    keys, error = inv.git_config_command_keys(
        b'\xef\xbb\xbf; comment\n[core]  # comment\n\tbare = false ; comment\n'
        b'[filter "Lfs"]\n\tsmudge = "git-lfs smudge -- %f"\n'
        b'[filter "lfs"]\n\tsmudge = "git-lfs smudge -- %f"\n'
        b'[core]\n\tfsmonitor\n'      # a bare key is the boolean true
        b'[core]\r\n\teditor = "a \\"b\\" c"\r\n'
    )
    assert error is None
    # The subsection is case-sensitive: only "lfs" gets the git-lfs exemption.
    assert keys == ["filter.Lfs.smudge", "core.editor"]


@pytest.mark.parametrize("data", [
    b"[core\n\tfsmonitor = x\n",            # unterminated section
    b"[core]\n\tfs monitor = x\n",          # space inside a key
    b'[core]\n\tfsmonitor = "x\n',          # unterminated quote
    b"[core]\n\tfsmonitor = \\q\n",         # unknown escape
    b"[core]\n\t9key = x\n",                # key must start with a letter
])
def test_git_config_that_cannot_be_parsed_is_high(tmp_path, data):
    """git refuses such a config, but a parser that disagrees with git's
    could miss a key, so it is not passed as clean."""
    keys, error = inv.git_config_command_keys(data)
    assert error is not None
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "config", data)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/config") == "HIGH"


def test_oversized_git_config_is_high_and_not_read_whole(tmp_path):
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    cfg = repo / ".git" / "config"
    with open(cfg, "wb") as fh:
        fh.write(b"[core]\n\tbare = false\n")
        fh.truncate(2 * 1024 * 1024)  # sparse, past the 1 MiB limit
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/config") == "HIGH"
    assert "too large" in _reason(rep, ".git/config")


def test_skipped_line_says_what_was_checked(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "config", b"[core]\n\tbare = false\n")
    rc, out, _ = _run(["inventory", str(repo)], capsys)
    assert rc == 0
    line = next(ln for ln in out.splitlines() if ln.startswith("  skipped"))
    assert "4 path(s)" in line
    assert ".git/hooks is still checked" not in out
    assert "config" in line and "hooks" in line


# ---------------------------------------------------------------------------
# SHOULD_FIX: inert metadata in every clone and every Finder window
# ---------------------------------------------------------------------------

_SAMPLES = ("applypatch-msg", "commit-msg", "fsmonitor-watchman", "post-update",
            "pre-applypatch", "pre-commit", "pre-merge-commit", "pre-push",
            "pre-rebase", "pre-receive", "prepare-commit-msg", "push-to-checkout",
            "sendemail-validate", "update")


@pytest.mark.skipif(not _POSIX, reason="mode bits")
def test_git_hook_samples_are_allowed(tmp_path, capsys):
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    for name in _SAMPLES:
        _put(repo / ".git" / "hooks" / f"{name}.sample", _HOOK, 0o755)
    rep = scan_inventory(repo)
    assert rep.is_clean, rep.findings
    assert ".git/hooks/pre-commit.sample" in rep.allowed_files
    assert rep.n_git_hook_samples == len(_SAMPLES)
    rc, out, _ = _run(["inventory", "--severity", "LOW", str(repo)], capsys)
    assert rc == 0 and "CLEAN" in out and "CLEAN-at-floor" not in out
    assert "sample" in out


@pytest.mark.skipif(not _POSIX, reason="mode bits")
def test_a_real_hook_beside_the_samples_is_still_high(tmp_path):
    """Guard: only the *.sample name is exempt, and only in a hooks directory."""
    repo = _repo(tmp_path / "r")
    _gitdir(repo / ".git")
    _put(repo / ".git" / "hooks" / "pre-commit.sample", _HOOK, 0o755)
    _put(repo / ".git" / "hooks" / "post-checkout", _HOOK, 0o755)
    _put(repo / "tools" / "run.sample", _HOOK, 0o755)
    rep = scan_inventory(repo)
    assert _sev(rep, ".git/hooks/post-checkout") == "HIGH"
    assert _sev(rep, "tools/run.sample") == "HIGH"
    assert ".git/hooks/pre-commit.sample" in rep.allowed_files


@pytest.mark.parametrize("name", [".DS_Store", "Thumbs.db", "sub/.DS_Store"])
def test_desktop_metadata_files_are_allowed(tmp_path, capsys, name):
    repo = _repo(tmp_path / "r")
    _put(repo / name, b"\x00\x00\x00\x01Bud1\x00\x00inert")
    rep = scan_inventory(repo)
    assert rep.is_clean, rep.findings
    rc, _, _ = _run(["inventory", "--severity", "LOW", str(repo)], capsys)
    assert rc == 0


@pytest.mark.skipif(not _POSIX, reason="mode bits")
def test_desktop_metadata_names_are_still_content_checked(tmp_path):
    repo = _repo(tmp_path / "r")
    _put(repo / ".DS_Store", _HOOK)
    _put(repo / "Thumbs.db", b"\x7fELF" + b"\x00" * 12)
    rep = scan_inventory(repo)
    assert _sev(rep, ".DS_Store") == "HIGH"
    assert _sev(rep, "Thumbs.db") == "HIGH"


def test_desktop_ini_is_not_allowed(tmp_path):
    """desktop.ini can point Explorer at a remote icon (the same leak as
    .url and .scf), so it is not on the allow-list."""
    repo = _repo(tmp_path / "r")
    _put(repo / "desktop.ini", b"[.ShellClassInfo]\n")
    rep = scan_inventory(repo)
    assert _sev(rep, "desktop.ini") == "LOW"


# ---------------------------------------------------------------------------
# The same with real git
# ---------------------------------------------------------------------------

def _git(*args, cwd):
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(cwd),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "LC_ALL": "C",
    }
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "init.defaultBranch=main", "-c", "protocol.file.allow=always",
         *args],
        cwd=cwd, env=env, check=True, capture_output=True, timeout=60,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_a_real_clone_is_clean_and_a_command_in_its_config_is_high(tmp_path, capsys):
    src = _repo(tmp_path / "src")
    _put(src / ".gitattributes", b"*.safetensors filter=lfs diff=lfs merge=lfs -text\n")
    _git("init", "-q", ".", cwd=src)
    _git("add", "-A", cwd=src)
    _git("commit", "-qm", "init", cwd=src)
    _git("clone", "-q", str(src), str(tmp_path / "clone"), cwd=tmp_path)
    clone = tmp_path / "clone"

    rc, out, _ = _run(["inventory", "--severity", "LOW", "--json", str(clone)], capsys)
    doc = json.loads(out)
    assert rc == 0 and doc["verdict"] == "CLEAN", doc["findings"]
    assert doc["n_paths_skipped"] > 0
    assert ".git/config" in doc["allowed_files"]

    # `git config` only writes the key: nothing reads it here.
    _git("config", "core.fsmonitor", "inert-canary", cwd=clone)
    rc, out, _ = _run(["inventory", "--json", str(clone)], capsys)
    doc = json.loads(out)
    assert rc == 1 and doc["verdict"] == "FLAGGED"
    assert [f["relative_path"] for f in doc["findings"]] == [".git/config"]
