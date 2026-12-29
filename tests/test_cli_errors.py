"""The CLI error boundary: exit codes, one-line errors, no tracebacks.

Before this boundary existed any bad input (a missing path, an unreadable
file, a missing extra) ended in a raw Python traceback with exit code 1, the
same code as "flagged". A gate could not tell "this model is bad" from "this
check never ran". The contract tested here:

    0    pass
    1    flagged or mismatch
    2    could not complete (usage error, bad input, missing extra,
         internal error)
    130  interrupted, 141 closed pipe

The list of subcommands is derived from the parser, so a mode added later is
covered without touching this file.
"""
from __future__ import annotations

import argparse
import errno
import importlib.util
import json
import os
import signal
import struct
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from weightprobe import cli
from weightprobe.errors import CouldNotRead, MissingExtra, WeightprobeError

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
_POSIX = os.name == "posix"

# The extras, and the module whose absence means the extra is not installed.
# Held here, not read from cli.py, so the test has its own expectation.
_EXTRA_MODULE = {"signing": "cryptography", "runtime": "mlx"}


# ---------------------------------------------------------------------------
# Deriving the subcommands and a valid dummy command line from the parser
# ---------------------------------------------------------------------------

def _leaves(parser: argparse.ArgumentParser, prefix: tuple[str, ...] = ()):
    """Yield (prefix, parser) for every subcommand that runs a handler."""
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        yield prefix, parser
        return
    for action in subs:
        for name, sub in action.choices.items():
            yield from _leaves(sub, prefix + (name,))


_LEAVES = {" ".join(prefix): parser for prefix, parser in _leaves(cli.build_parser())}
_LEAF_NAMES = sorted(_LEAVES)
_JSON_LEAF_NAMES = sorted(
    name for name, parser in _LEAVES.items()
    if any("--json" in a.option_strings for a in parser._actions)
)


def _dummy_argv(name: str, missing_dir: Path, *, as_json: bool = False):
    """A command line that argparse accepts, with every path pointing below
    a directory that does not exist. Returns (argv, the paths supplied)."""
    parser = _LEAVES[name]
    argv = name.split(" ")
    paths: list[Path] = []
    n = 0

    def value_for(action: argparse.Action) -> str:
        nonlocal n
        if action.choices:
            return str(next(iter(action.choices)))
        if action.type in (float, int) or getattr(action.type, "__name__", "") == "_threshold":
            return "0.5"
        n += 1
        path = missing_dir / f"arg{n}"
        paths.append(path)
        return str(path)

    for action in parser._actions:
        if isinstance(action, (argparse._HelpAction, argparse._VersionAction)):
            continue
        if not action.option_strings:
            argv.append(value_for(action))
        elif action.required:
            argv += [action.option_strings[0], value_for(action)]
    if as_json:
        argv.append("--json")
    return argv, paths


def _names_one_of(text: str, paths: list[Path]) -> bool:
    """The message names a supplied path, as typed or resolved (`verify`
    resolves its argument, and the temp directory may sit behind a symlink)."""
    return any(str(p) in text or str(p.resolve()) in text for p in paths)


def _names_an_absent_extra(text: str) -> bool:
    """The message names an extra that really is not installed here. This is
    the base-install case: keygen cannot get as far as its paths."""
    for extra, module in _EXTRA_MODULE.items():
        if f"weightprobe[{extra}]" in text and importlib.util.find_spec(module) is None:
            return True
    return False


def _child_env(env: dict | None = None) -> dict:
    """The environment of a child weightprobe: the test's own, without the
    settings that change what the CLI prints (a traceback, colour)."""
    full_env = dict(os.environ)
    for name in ("WEIGHTPROBE_DEBUG", "FORCE_COLOR", "PYTHON_COLORS"):
        full_env.pop(name, None)
    full_env["NO_COLOR"] = "1"
    if env:
        full_env.update(env)
    return full_env


def _run_cli(*args: str, env: dict | None = None, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "weightprobe", *args],
        capture_output=True, text=True, env=_child_env(env), timeout=120, **kwargs,
    )


# ---------------------------------------------------------------------------
# Small model directories, written by hand (no mlx, no network)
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


def _clean_model(d: Path, *, scale: float = 1.0, seed: int = 0) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    (d / "config.json").write_text(json.dumps({"model_type": "toy", "hidden_size": 8}))
    _write_safetensors(d / "model.safetensors", {
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((16, 16)) * scale,
        "model.layers.0.mlp.down_proj.weight": rng.standard_normal((16, 32)) * scale,
    })
    return d


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("WEIGHTPROBE_DEBUG", raising=False)
    # Python 3.14 argparse colours its output under FORCE_COLOR or a
    # terminal. The tests that check colour set it themselves.
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("PYTHON_COLORS", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")


# ---------------------------------------------------------------------------
# Every subcommand: a missing path is exit 2, one line, no traceback
# ---------------------------------------------------------------------------

def test_subcommand_list_is_derived_and_not_empty():
    """A parametrised test over an empty list passes without testing
    anything, so prove the derivation found the known modes."""
    known = {
        "hash", "verify", "inventory", "mcp", "pickle-deep", "deser-scan",
        "spectral", "diff-base", "payload-shape", "scan",
        "live-probe build-baseline", "live-probe score", "rev-trigger",
        "keygen", "sign", "verify-signed", "aibom",
    }
    assert known <= set(_LEAF_NAMES)
    assert {"hash", "verify", "spectral", "diff-base", "live-probe score"} <= set(_JSON_LEAF_NAMES)
    for name in _LEAF_NAMES:
        argv, paths = _dummy_argv(name, Path("/nonexistent"))
        assert paths, f"{name}: no path argument found, the missing-path test would be vacuous"
        # The dummy command line must get past argparse.
        cli.build_parser().parse_args(argv)


@pytest.mark.parametrize("name", _LEAF_NAMES)
def test_missing_path_exits_2_with_one_line_and_no_traceback(name, tmp_path, capsys):
    argv, paths = _dummy_argv(name, tmp_path / "does-not-exist")
    rc = cli.main(argv)
    out, err = capsys.readouterr()

    assert rc == 2, f"{name}: exit {rc}, stderr={err!r}"
    assert "Traceback" not in err
    assert err.startswith(f"weightprobe {name}: error: "), err
    assert "internal error" not in err
    assert err.count("\n") == 1 and err.endswith("\n"), err
    assert err.isascii()
    assert _names_one_of(err, paths) or _names_an_absent_extra(err), err
    assert out == ""
    for p in paths:
        assert not p.exists(), f"{name} created {p}"


@pytest.mark.parametrize("name", _JSON_LEAF_NAMES)
def test_missing_path_with_json_prints_one_json_error_document(name, tmp_path, capsys):
    argv, paths = _dummy_argv(name, tmp_path / "does-not-exist", as_json=True)
    rc = cli.main(argv)
    out, err = capsys.readouterr()

    assert rc == 2
    assert "Traceback" not in err
    assert err.startswith(f"weightprobe {name}: error: ")
    # json.loads rejects anything before or after the one document.
    doc = json.loads(out)
    assert set(doc) == {"error", "exit_code"}
    assert doc["exit_code"] == 2
    assert set(doc["error"]) == {"type", "message"}
    assert doc["error"]["type"] and doc["error"]["message"]
    assert _names_one_of(doc["error"]["message"], paths) or \
        _names_an_absent_extra(doc["error"]["message"])
    assert out.count("\n") == 1


@pytest.mark.parametrize("name", ["hash", "verify", "live-probe score", "aibom"])
def test_missing_path_through_a_real_process(name, tmp_path):
    """The same contract through `python -m weightprobe`, where the exit code
    is the real process status and interpreter shutdown is included."""
    argv, paths = _dummy_argv(name, tmp_path / "does-not-exist")
    r = _run_cli(*argv)
    assert r.returncode == 2, r.stderr
    assert "Traceback" not in r.stderr
    assert r.stderr.startswith(f"weightprobe {name}: error: ")
    assert r.stderr.count("\n") == 1
    assert _names_one_of(r.stderr, paths)
    assert r.stdout == ""


def test_file_where_a_directory_is_expected_names_the_path(tmp_path, capsys):
    f = tmp_path / "config.json"
    f.write_text("{}")
    assert cli.main(["hash", str(f)]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err and str(f) in err


def test_directory_where_a_file_is_expected_names_the_path(tmp_path, capsys):
    model = _clean_model(tmp_path / "m")
    assert cli.main(["verify-signed", str(model), "--pubkey", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert err == f"weightprobe verify-signed: error: is a directory, expected a file: {tmp_path}\n"


@pytest.mark.skipif(_IS_ROOT, reason="root can read any file")
def test_unreadable_file_names_the_path(tmp_path, capsys):
    model = _clean_model(tmp_path / "m")
    key = tmp_path / "pub.pem"
    key.write_text("x")
    os.chmod(key, 0o000)
    try:
        rc = cli.main(["verify-signed", str(model), "--pubkey", str(key), "--json"])
    finally:
        os.chmod(key, 0o644)
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == f"weightprobe verify-signed: error: permission denied: {key}\n"
    assert json.loads(out) == {
        "error": {"type": "PermissionError", "message": f"permission denied: {key}"},
        "exit_code": 2,
    }


def test_malformed_config_is_exit_2_not_a_traceback(tmp_path, capsys):
    model = _clean_model(tmp_path / "m")
    (model / "config.json").write_text("{ this is not json")
    rc = cli.main(["hash", str(model)])
    out, err = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in err
    assert err.startswith("weightprobe hash: ")
    assert err.count("\n") == 1


# ---------------------------------------------------------------------------
# The mapping from exception class to message and exit code
# ---------------------------------------------------------------------------

def _raiser(exc: BaseException):
    def raise_it(*args, **kwargs):
        raise exc
    return raise_it


def _hash_raising(monkeypatch, exc: BaseException, *extra_args: str):
    """Run `hash` with its worker replaced by one that raises `exc`."""
    monkeypatch.setattr(cli, "compute_hash", _raiser(exc))
    return cli.main(["hash", "/some/model", *extra_args])


def test_weightprobe_error_is_one_line_exit_2(monkeypatch, capsys):
    rc = _hash_raising(monkeypatch, CouldNotRead("cannot list directory /m/sub: Permission denied"))
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == "weightprobe hash: error: cannot list directory /m/sub: Permission denied\n"
    assert out == ""


def test_weightprobe_error_subclass_from_a_later_mode_is_handled(monkeypatch, capsys):
    class Custom(WeightprobeError):
        pass
    rc = _hash_raising(monkeypatch, Custom("something specific"), "--json")
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == "weightprobe hash: error: something specific\n"
    assert json.loads(out) == {
        "error": {"type": "Custom", "message": "something specific"}, "exit_code": 2}


@pytest.mark.parametrize("exc, shown", [
    (ValueError("header is 12 bytes, expected 8"), "ValueError: header is 12 bytes, expected 8"),
    (json.JSONDecodeError("Expecting value", "x", 0),
     "JSONDecodeError: Expecting value: line 1 column 1 (char 0)"),
    (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
     "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"),
    (zipfile.BadZipFile("File is not a zip file"), "BadZipFile: File is not a zip file"),
    (EOFError("Ran out of input"), "EOFError: Ran out of input"),
    (EOFError(), "EOFError"),
    (RecursionError("maximum recursion depth exceeded"),
     "RecursionError: maximum recursion depth exceeded"),
    (OSError(errno.EIO, "Input/output error"), "OSError: [Errno 5] Input/output error"),
    (PermissionError(errno.EACCES, "Permission denied"),
     "PermissionError: [Errno 13] Permission denied"),
])
def test_input_errors_are_exit_2_with_the_class_name(monkeypatch, capsys, exc, shown):
    rc = _hash_raising(monkeypatch, exc)
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == f"weightprobe hash: error: {shown}\n"
    assert out == ""


@pytest.mark.parametrize("exc, sentence", [
    (FileNotFoundError(errno.ENOENT, "No such file or directory", "/m/config.json"),
     "no such file or directory: /m/config.json"),
    (NotADirectoryError(errno.ENOTDIR, "Not a directory", "/m/config.json/x"),
     "not a directory: /m/config.json/x"),
    (IsADirectoryError(errno.EISDIR, "Is a directory", "/m"),
     "is a directory, expected a file: /m"),
    (PermissionError(errno.EACCES, "Permission denied", "/m/secret"),
     "permission denied: /m/secret"),
    # The second shape: raised by a mode with message text only.
    (FileNotFoundError("not a directory: /m"), "not a directory: /m"),
    (NotADirectoryError("adapter_dir is not a directory: /m"),
     "adapter_dir is not a directory: /m"),
])
def test_path_errors_become_a_sentence_naming_the_path(monkeypatch, capsys, exc, sentence):
    rc = _hash_raising(monkeypatch, exc, "--json")
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == f"weightprobe hash: error: {sentence}\n"
    assert json.loads(out) == {
        "error": {"type": type(exc).__name__, "message": sentence}, "exit_code": 2}


@pytest.mark.parametrize("exc, shown", [
    (KeyError("data_offsets"), "KeyError: 'data_offsets'"),
    (TypeError("unhashable type: 'list'"), "TypeError: unhashable type: 'list'"),
    (struct.error("unpack requires a buffer of 8 bytes"),
     "error: unpack requires a buffer of 8 bytes"),
    (AssertionError(), "AssertionError"),
    (MemoryError(), "MemoryError"),
])
def test_unexpected_errors_are_internal_errors_with_exit_2(monkeypatch, capsys, exc, shown):
    rc = _hash_raising(monkeypatch, exc)
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == (f"weightprobe hash: internal error: {shown} "
                   "(set WEIGHTPROBE_DEBUG=1 for a traceback)\n")
    assert "Traceback" not in err
    assert out == ""


def test_internal_error_with_json(monkeypatch, capsys):
    rc = _hash_raising(monkeypatch, KeyError("data_offsets"), "--json")
    out, err = capsys.readouterr()
    assert rc == 2
    assert json.loads(out) == {
        "error": {"type": "KeyError", "message": "'data_offsets'"}, "exit_code": 2}


@pytest.mark.parametrize("exc", [EOFError(), AssertionError()])
def test_json_error_message_is_never_empty(monkeypatch, capsys, exc):
    rc = _hash_raising(monkeypatch, exc, "--json")
    out, _ = capsys.readouterr()
    assert rc == 2
    assert json.loads(out) == {
        "error": {"type": type(exc).__name__, "message": type(exc).__name__},
        "exit_code": 2,
    }


def test_error_message_cannot_forge_a_second_line(monkeypatch, capsys):
    """Paths and manifest strings are attacker-controlled. A newline or a
    terminal escape in one must not produce a second, fake output line."""
    hostile = "/m/x\nweightprobe-hash-v2 CLEAN\x1b[2K\u202e"
    rc = _hash_raising(monkeypatch, CouldNotRead(f"cannot read {hostile}"), "--json")
    out, err = capsys.readouterr()
    assert rc == 2
    assert err.count("\n") == 1
    assert "\x1b" not in err and "\u202e" not in err
    assert err == ("weightprobe hash: error: cannot read /m/x\\nweightprobe-hash-v2 CLEAN"
                   "\\x1b[2K\\u202e\n")
    assert out.count("\n") == 1
    assert json.loads(out)["exit_code"] == 2


def test_non_ascii_path_stays_readable(monkeypatch, capsys):
    # Guard for the escaping above: ordinary non-ASCII file names are kept.
    rc = _hash_raising(monkeypatch, CouldNotRead("cannot read /modèles/模型"))
    assert rc == 2
    assert capsys.readouterr().err == "weightprobe hash: error: cannot read /modèles/模型\n"


def test_mode_label_is_the_subcommand_as_typed(monkeypatch, capsys):
    monkeypatch.setattr(cli.LiveProbeBaseline, "load", _raiser(ValueError("bad npz")))
    rc = cli.main(["live-probe", "score", "/m", "--baseline", "/b.npz"])
    assert rc == 2
    assert capsys.readouterr().err == "weightprobe live-probe score: error: ValueError: bad npz\n"


# ---------------------------------------------------------------------------
# WEIGHTPROBE_DEBUG=1
# ---------------------------------------------------------------------------

def test_debug_env_prints_the_traceback_and_keeps_the_exit_code(tmp_path, capsys, monkeypatch):
    missing = tmp_path / "nope"
    assert cli.main(["hash", str(missing)]) == 2
    quiet = capsys.readouterr().err
    assert "Traceback" not in quiet

    monkeypatch.setenv("WEIGHTPROBE_DEBUG", "1")
    assert cli.main(["hash", str(missing), "--json"]) == 2
    out, err = capsys.readouterr()
    assert "Traceback (most recent call last)" in err
    assert "FileNotFoundError" in err
    # The one-line message is still there, last, and stdout is still JSON only.
    assert err.rstrip("\n").splitlines()[-1] == quiet.rstrip("\n")
    assert json.loads(out)["exit_code"] == 2


def test_debug_env_through_a_real_process(tmp_path):
    missing = tmp_path / "nope"
    r = _run_cli("spectral", str(missing), env={"WEIGHTPROBE_DEBUG": "1"})
    assert r.returncode == 2
    assert "Traceback (most recent call last)" in r.stderr
    assert r.stderr.rstrip("\n").splitlines()[-1].startswith("weightprobe spectral: error: ")

    r = _run_cli("spectral", str(missing), env={"WEIGHTPROBE_DEBUG": "0"})
    assert r.returncode == 2
    assert "Traceback" not in r.stderr


# ---------------------------------------------------------------------------
# Missing extras
# ---------------------------------------------------------------------------

class _NotInstalled:
    """A meta path finder that reports one top-level package as absent."""

    def __init__(self, top: str) -> None:
        self.top = top

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.top or fullname.startswith(self.top + "."):
            raise ModuleNotFoundError(f"No module named {self.top!r}", name=self.top)
        return None


def _block_module(monkeypatch, top: str) -> None:
    """Make `import <top>` and `import <top>.anything` raise
    ModuleNotFoundError(name=<top>), exactly as on a base install.

    Modules that an earlier test already imported are taken out of
    sys.modules for the duration, because an import of `a.b` that finds
    `a.b` cached never asks a finder at all. monkeypatch puts them back.
    """
    for key in [k for k in sys.modules if k == top or k.startswith(top + ".")]:
        monkeypatch.delitem(sys.modules, key)
    monkeypatch.setattr(sys, "meta_path", [_NotInstalled(top), *sys.meta_path])


def test_block_module_helper_really_blocks(monkeypatch):
    # The instrument first: prove the simulation fails an import the way a
    # base install does, with the top-level name on the exception.
    import xml.dom.minidom  # noqa: F401  (a cached submodule, the hard case)
    _block_module(monkeypatch, "xml")
    with pytest.raises(ModuleNotFoundError) as ei:
        from xml.dom.minidom import parseString  # noqa: F401
    assert ei.value.name == "xml"
    assert str(ei.value) == "No module named 'xml'"
    with pytest.raises(ModuleNotFoundError):
        import xml.dom  # noqa: F401


def test_missing_signing_extra_names_the_extra(tmp_path, capsys, monkeypatch):
    _block_module(monkeypatch, "cryptography")
    priv, pub = tmp_path / "priv.pem", tmp_path / "pub.pem"
    rc = cli.main(["keygen", "--priv", str(priv), "--pub", str(pub)])
    out, err = capsys.readouterr()
    assert rc == 2
    assert err == (
        "weightprobe keygen: error: keygen needs the signing extra, which is not "
        "installed (missing module: cryptography). "
        'Install it with: pip install "weightprobe[signing]"\n'
    )
    assert "Apple Silicon" not in err
    assert out == ""
    assert not priv.exists() and not pub.exists()


@pytest.mark.parametrize("blocked", ["mlx", "mlx_lm"])
def test_missing_runtime_extra_names_the_extra_and_apple_silicon(
        tmp_path, capsys, monkeypatch, blocked):
    if blocked == "mlx_lm" and importlib.util.find_spec("mlx") is None:
        pytest.skip("mlx itself is absent here, so the mlx import fails first")
    _block_module(monkeypatch, blocked)
    target = _clean_model(tmp_path / "t")
    baseline = _clean_model(tmp_path / "b")
    rc = cli.main(["scan", str(target), "--baseline", str(baseline), "--json"])
    out, err = capsys.readouterr()
    assert rc == 2
    assert "Traceback" not in err
    assert err == (
        "weightprobe scan: error: scan needs the runtime extra, which is not "
        f"installed (missing module: {blocked}). "
        'Install it with: pip install "weightprobe[runtime]" '
        "(the runtime extra needs Apple Silicon)\n"
    )
    # scan prints "[scan]" progress lines to stdout before it imports mlx.
    # With --json the boundary holds a handler's output back and drops it
    # when the handler fails, so stdout is the error document and nothing
    # else.
    doc = json.loads(out)
    assert doc["error"]["type"] == "MissingExtra"
    assert doc["error"]["message"] == err[len("weightprobe scan: error: "):-1]
    assert doc["exit_code"] == 2


# The skip reasons below must not contain the words .github/scripts/ci_check.py
# reads as "skipped because an extra is missing" (the module names). A job
# that installed the extra would otherwise fail its skip check on a skip that
# says the opposite. tests/test_ci_check.py checks these reasons.
@pytest.mark.skipif(importlib.util.find_spec("cryptography") is not None,
                    reason="base install only: this environment has the signing extra")
def test_signing_extra_really_missing_on_a_base_install(tmp_path):
    r = _run_cli("keygen", "--priv", str(tmp_path / "a"), "--pub", str(tmp_path / "b"))
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    assert 'pip install "weightprobe[signing]"' in r.stderr
    assert r.stderr.startswith("weightprobe keygen: error: keygen needs the signing extra")


@pytest.mark.skipif(importlib.util.find_spec("mlx") is not None,
                    reason="base install only: this environment has the runtime extra")
@pytest.mark.parametrize("as_json", [False, True])
def test_runtime_extra_really_missing_on_a_base_install(tmp_path, as_json):
    target = _clean_model(tmp_path / "t")
    baseline = _clean_model(tmp_path / "b")
    r = _run_cli("scan", str(target), "--baseline", str(baseline),
                 *(["--json"] if as_json else []))
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    assert 'pip install "weightprobe[runtime]"' in r.stderr
    assert "Apple Silicon" in r.stderr
    if as_json:
        # scan prints progress lines first. They must not reach stdout.
        assert json.loads(r.stdout)["error"]["type"] == "MissingExtra"


def test_unknown_missing_module_is_an_internal_error(monkeypatch, capsys):
    exc = ModuleNotFoundError("No module named 'safety_circuit'", name="safety_circuit")
    rc = _hash_raising(monkeypatch, exc)
    err = capsys.readouterr().err
    assert rc == 2
    assert err == ("weightprobe hash: internal error: ModuleNotFoundError: "
                   "No module named 'safety_circuit' (set WEIGHTPROBE_DEBUG=1 for a traceback)\n")
    assert "weightprobe[" not in err


def test_missing_extra_raised_by_a_mode_is_reported_as_is(monkeypatch, capsys):
    rc = _hash_raising(monkeypatch, MissingExtra("hash", "signing", "cryptography"))
    assert rc == 2
    assert 'pip install "weightprobe[signing]"' in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Interrupt and closed pipe
# ---------------------------------------------------------------------------

def test_keyboard_interrupt_is_exit_130_in_process(monkeypatch, capsys):
    rc = _hash_raising(monkeypatch, KeyboardInterrupt())
    out, err = capsys.readouterr()
    assert rc == 130
    assert err == "weightprobe hash: interrupted\n"
    assert out == ""

    rc = _hash_raising(monkeypatch, KeyboardInterrupt(), "--json")
    out, err = capsys.readouterr()
    assert rc == 130
    assert json.loads(out) == {
        "error": {"type": "KeyboardInterrupt", "message": "interrupted"}, "exit_code": 130}


def test_broken_pipe_is_exit_141_and_silent_in_process(monkeypatch, capsys):
    rc = _hash_raising(monkeypatch, BrokenPipeError(errno.EPIPE, "Broken pipe"), "--json")
    out, err = capsys.readouterr()
    assert rc == 141
    assert (out, err) == ("", "")


def _use_default_sigint() -> None:
    # A test runner started in the background can hand down an ignored
    # SIGINT, and Python then never raises KeyboardInterrupt.
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def _interrupted_in_interpreter_start_up(err: str) -> bool:
    """True when stderr shows CPython itself ending on a SIGINT that landed
    before `-m weightprobe` ran: a traceback through its frozen import
    machinery, a fatal error while importing `site` (which can carry no
    traceback at all, only `<no Python frame>`), or `runpy` failing to
    import. Each ends with exit 1, and no code of ours exists yet to catch
    it."""
    return "KeyboardInterrupt" in err and (
        "Traceback" in err
        or "Fatal Python error: init_import_site" in err
        or "Could not import runpy module" in err)


# stderr as recorded from real interrupted runs (CPython 3.13 on Linux in CI
# and on macOS), trimmed to the lines the check reads.
_START_UP_SITE_FATAL = (
    "Fatal Python error: init_import_site: Failed to import the site module\n"
    "Python runtime state: initialized\nKeyboardInterrupt\n\n"
    "Current thread 0x00007f5284e7dbc0 (most recent call first):\n  <no Python frame>\n")
_START_UP_RUNPY = "Could not import runpy module\nKeyboardInterrupt\n"
_START_UP_TRACEBACK = (
    "Could not import runpy module\nTraceback (most recent call last):\n"
    '  File "<frozen runpy>", line 15, in <module>\nKeyboardInterrupt\n')


@pytest.mark.parametrize("err, expected", [
    (_START_UP_SITE_FATAL, True),
    (_START_UP_RUNPY, True),
    (_START_UP_TRACEBACK, True),
    # Not start-up: weightprobe's own interrupt line, an ordinary error, a
    # fatal error with no interrupt, and nothing at all.
    ("weightprobe: interrupted\n", False),
    ("weightprobe: error: could not read nope\n", False),
    ("Fatal Python error: init_import_site: Failed to import the site module\n", False),
    ("", False),
])
def test_start_up_interrupt_is_recognised_by_what_cpython_prints(err, expected):
    assert _interrupted_in_interpreter_start_up(err) is expected


@pytest.mark.skipif(not (_POSIX and hasattr(os, "mkfifo")), reason="needs fifos and SIGINT")
@pytest.mark.parametrize("as_json", [False, True])
def test_sigint_exits_130_without_a_traceback(tmp_path, as_json):
    """Ctrl-C through a real process. verify-signed reads its --pubkey file
    first, so a fifo holds the child inside the handler until the signal."""
    fifo = tmp_path / "pubkey.fifo"
    os.mkfifo(fifo)
    model = _clean_model(tmp_path / "m")
    argv = [sys.executable, "-m", "weightprobe", "verify-signed", str(model),
            "--pubkey", str(fifo)]
    if as_json:
        argv.append("--json")
    env = _child_env()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env, preexec_fn=_use_default_sigint)
    writer = None
    try:
        # Opening a fifo for writing without blocking fails with ENXIO until
        # a reader has it open. Success therefore proves the child is inside
        # the handler, blocked on the fifo, and not still importing.
        deadline = time.monotonic() + 60
        while writer is None:
            try:
                writer = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            except OSError as exc:
                if exc.errno != errno.ENXIO:
                    raise
                if proc.poll() is not None:
                    pytest.fail("the child exited before reading its --pubkey file: "
                                f"rc={proc.returncode} stderr={proc.stderr.read()!r}")
                if time.monotonic() > deadline:
                    pytest.fail("the child never opened the fifo. This test needs a "
                                "mode that reads a named file: pick another one.")
                time.sleep(0.02)
        # The child is now between open() returning and read() blocking. A
        # signal that lands in that gap only sets a flag, and the read then
        # blocks with nobody to wake it (the usual lost-wakeup window of
        # Python signal handling, not something the boundary can close). So
        # give the child a moment to reach the read, and send again if the
        # first signal was swallowed by the gap.
        time.sleep(0.2)
        out = err = None
        for _ in range(60):
            proc.send_signal(signal.SIGINT)
            try:
                out, err = proc.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                continue
        if out is None:
            pytest.fail("the child did not exit after repeated SIGINT")
    finally:
        if writer is not None:
            os.close(writer)
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    assert proc.returncode == 130, (proc.returncode, err)
    assert "Traceback" not in err
    assert "KeyboardInterrupt" not in err
    assert err == "weightprobe verify-signed: interrupted\n"
    if as_json:
        assert json.loads(out) == {
            "error": {"type": "KeyboardInterrupt", "message": "interrupted"},
            "exit_code": 130,
        }
    else:
        assert out == ""


@pytest.mark.skipif(not _POSIX, reason="needs POSIX pipes")
@pytest.mark.parametrize("extra", [(), ("--json", "--full", "--pretty")])
def test_closed_pipe_is_quiet(tmp_path, extra):
    """`weightprobe ... | head -0`: the reader is gone before the first
    write. No traceback, no "Exception ignored" at shutdown, nothing at all."""
    model = _clean_model(tmp_path / "m")
    read_end, write_end = os.pipe()
    os.close(read_end)
    env = _child_env()
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "weightprobe", "hash", str(model), *extra],
            stdout=write_end, stderr=subprocess.PIPE, text=True, env=env)
    finally:
        os.close(write_end)
    _, err = proc.communicate(timeout=120)
    assert err == ""
    assert proc.returncode == 141


@pytest.mark.skipif(not _POSIX, reason="needs POSIX pipes")
@pytest.mark.parametrize("argv_tail", [("hash", "{missing}"), ("hash",)],
                         ids=["bad-input", "usage-error"])
def test_error_with_a_closed_stderr_keeps_exit_2(tmp_path, argv_tail):
    """`weightprobe ... 2>&1 | head -0`: the error line cannot be delivered,
    but the exit code must still say "could not complete". Python turns a
    failed flush at shutdown into exit code 120."""
    argv = [a.format(missing=tmp_path / "nope") for a in argv_tail]
    read_end, write_end = os.pipe()
    os.close(read_end)
    env = _child_env()
    try:
        proc = subprocess.Popen([sys.executable, "-m", "weightprobe", *argv],
                                stdout=subprocess.PIPE, stderr=write_end, text=True, env=env)
    finally:
        os.close(write_end)
    out, _ = proc.communicate(timeout=120)
    assert proc.returncode == 2
    assert out == ""


def test_open_pipe_still_delivers_the_output(tmp_path):
    # Guard for the closed-pipe handling: a reader that stays gets everything.
    model = _clean_model(tmp_path / "m")
    r = _run_cli("hash", str(model), "--json")
    assert r.returncode == 0
    assert r.stderr == ""
    assert len(json.loads(r.stdout)["hash"]) == 64


@pytest.mark.skipif(not _POSIX, reason="needs SIGINT")
def test_sigint_during_start_up_never_shows_a_traceback_from_our_imports(tmp_path):
    """Ctrl-C right after the command starts. The package and the modes used
    to import numpy and every mode before the boundary was running, about
    100 ms of a short command, and a SIGINT then ended in a traceback through
    those imports. A run may still be interrupted inside the interpreter's
    own start-up (site, sitecustomize), before any weightprobe code exists,
    which no code of ours can catch. Those tracebacks name no weightprobe
    module beyond the package entry, and are allowed."""
    import re
    model = _clean_model(tmp_path / "m")
    deferred = re.compile(r"numpy|weightprobe[/\\](?!(?:__init__|__main__|errors)\.py)\w+\.py")
    outcomes = []
    for i in range(30):
        proc = subprocess.Popen(
            [sys.executable, "-m", "weightprobe", "hash", str(model)],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            env=_child_env(), preexec_fn=_use_default_sigint)
        time.sleep(0.005 * i)
        proc.send_signal(signal.SIGINT)
        _, err = proc.communicate(timeout=60)
        outcomes.append((proc.returncode, err))

    # The instrument: some runs must really have been interrupted, or the
    # delays were all too late and the loop proves nothing.
    assert any(rc != 0 for rc, _ in outcomes), "no run was interrupted"
    for rc, err in outcomes:
        assert not deferred.search(err), f"rc={rc}, a traceback through our imports:\n{err}"
        assert rc in (0, 1, 130, -signal.SIGINT), (rc, err)
        if rc == 130:
            assert err.endswith(": interrupted\n"), err
            # numpy's compiled modules print the interrupt themselves before
            # failing their import: import machinery, and the handler in
            # __main__ that raised it, and nothing else.
            frames = re.findall(r'File "([^"]+)"', err)
            assert all(f.startswith("<frozen ") or re.search(r"weightprobe[/\\]__main__\.py$", f)
                       for f in frames), err
        if rc == 1:
            # Only the interpreter's own start-up ends like this.
            assert _interrupted_in_interpreter_start_up(err), err


class _InterruptedImport:
    """Stands in for `weightprobe.cli`: its import delivers a real SIGINT to
    this process and fails the way numpy (ImportError) or Python 3.10's class
    creation (RuntimeError caused by the interrupt) does when one lands."""

    def __init__(self, convert_to, send_sigint=True):
        self.convert_to = convert_to
        self.send_sigint = send_sigint

    def find_spec(self, name, path, target=None):
        if name == "weightprobe.cli":
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if not self.send_sigint:
            raise self.convert_to("failed for a reason that is not an interrupt")
        try:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(5)
        except KeyboardInterrupt as exc:
            raise self.convert_to("numpy._core.multiarray failed to import") from exc
        raise AssertionError("SIGINT was not delivered")


@pytest.fixture
def fake_cli_import(monkeypatch):
    import weightprobe.__main__ as entry
    monkeypatch.delitem(sys.modules, "weightprobe.cli", raising=False)
    monkeypatch.setattr(entry, "_sigint_during_import", False, raising=False)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield entry, (lambda finder: monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path]))
    signal.signal(signal.SIGINT, previous)


@pytest.mark.skipif(not _POSIX, reason="needs SIGINT")
@pytest.mark.parametrize("convert_to", [ImportError, RuntimeError])
def test_an_interrupt_turned_into_another_error_during_import_exits_130(
        fake_cli_import, capsys, convert_to):
    entry, install = fake_cli_import
    install(_InterruptedImport(convert_to))
    assert entry.main([]) == 130
    assert capsys.readouterr().err == "weightprobe: interrupted\n"
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.skipif(not _POSIX, reason="needs SIGINT")
@pytest.mark.parametrize("convert_to", [ImportError, RuntimeError])
def test_an_import_error_with_no_interrupt_is_not_reported_as_one(
        fake_cli_import, convert_to):
    entry, install = fake_cli_import
    install(_InterruptedImport(convert_to, send_sigint=False))
    with pytest.raises(convert_to, match="not an interrupt"):
        entry.main([])
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.skipif(not _POSIX, reason="needs SIGINT")
def test_an_ignored_sigint_is_left_alone(fake_cli_import):
    entry, install = fake_cli_import
    install(_InterruptedImport(ImportError, send_sigint=False))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with pytest.raises(ImportError):
        entry.main([])
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


# ---------------------------------------------------------------------------
# With --json, stdout is exactly one JSON document
# ---------------------------------------------------------------------------

def _hash_printing_then_raising(monkeypatch, exc: BaseException, *extra_args: str):
    """`hash` whose worker prints progress and half a result, then fails."""
    def worker(*args, **kwargs):
        print("[hash] reading shard 1 of 2")
        print('{"hash": "ab', end="")
        raise exc
    monkeypatch.setattr(cli, "compute_hash", worker)
    return cli.main(["hash", "/some/model", *extra_args])


@pytest.mark.parametrize("exc, code", [
    (CouldNotRead("cannot read /m/x"), 2),
    (ValueError("bad header"), 2),
    (ModuleNotFoundError("No module named 'mlx'", name="mlx"), 2),
    (RuntimeError("boom"), 2),
    (KeyboardInterrupt(), 130),
], ids=["CouldNotRead", "ValueError", "MissingExtra", "internal", "interrupt"])
def test_json_error_is_all_of_stdout_after_partial_output(monkeypatch, capsys, exc, code):
    rc = _hash_printing_then_raising(monkeypatch, exc, "--json")
    out, err = capsys.readouterr()
    assert rc == code
    # json.loads refuses anything before or after the one document.
    doc = json.loads(out)
    assert set(doc) == {"error", "exit_code"}
    assert doc["exit_code"] == code
    assert err.count("\n") == 1


def test_text_output_before_a_failure_is_kept_without_json(monkeypatch, capsys):
    # Guard: only --json holds output back. A text run still shows what the
    # handler printed before it failed.
    rc = _hash_printing_then_raising(monkeypatch, CouldNotRead("cannot read /m/x"))
    out, err = capsys.readouterr()
    assert rc == 2
    assert out == '[hash] reading shard 1 of 2\n{"hash": "ab'
    assert err == "weightprobe hash: error: cannot read /m/x\n"


def _bytes_waiting(fd: int) -> int:
    import fcntl
    import termios
    return struct.unpack("i", fcntl.ioctl(fd, termios.FIONREAD, b"\0\0\0\0"))[0]


@pytest.mark.skipif(not _POSIX, reason="needs SIGINT and FIONREAD on a pipe")
def test_sigint_while_the_json_result_is_going_out_adds_no_second_document(tmp_path):
    """Ctrl-C while a large --json result is blocked on a reader that does
    not read. Part of the result is in the pipe already and cannot be taken
    back, so stdout is a truncated document and the exit code (130) is the
    report. What must not happen is an error document glued to the end of
    it, which made the output look like data followed by more data."""
    model = _clean_model(tmp_path / "m")
    for i in range(3000):
        (model / f"loader_{i:05d}_with_a_long_name_so_the_result_overfills_a_pipe.py").touch()
    full = _run_cli("inventory", str(model), "--json")
    assert full.returncode == 1 and len(full.stdout) > 4 * 65536, len(full.stdout)

    proc = subprocess.Popen(
        [sys.executable, "-m", "weightprobe", "inventory", str(model), "--json"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_child_env(),
        preexec_fn=_use_default_sigint)
    try:
        # Wait until the pipe is full and stays full: the child is then
        # blocked in the write of its result.
        fd, last, steady, deadline = proc.stdout.fileno(), -1, 0, time.monotonic() + 60
        while steady < 5:
            if proc.poll() is not None:
                pytest.fail(f"the child exited before filling the pipe: rc={proc.returncode}")
            if time.monotonic() > deadline:
                pytest.fail("the pipe never filled up")
            now = _bytes_waiting(fd)
            steady = steady + 1 if now == last and now > 0 else 0
            last = now
            time.sleep(0.1)
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    out_text = out.decode("utf-8")
    assert proc.returncode == 130, err
    assert err.decode() == "weightprobe inventory: interrupted\n"
    assert '"KeyboardInterrupt"' not in out_text
    # What did go out is the start of the real result, nothing else.
    assert 0 < len(out_text) < len(full.stdout)
    assert full.stdout.startswith(out_text)


def test_json_result_of_a_run_that_succeeds_is_unchanged(tmp_path, capsys):
    # Guard: the held-back output of a successful run is all delivered.
    model = _clean_model(tmp_path / "m")
    assert cli.main(["hash", str(model), "--json"]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert len(json.loads(out)["hash"]) == 64


# ---------------------------------------------------------------------------
# A standard stream that is closed before the process starts
# ---------------------------------------------------------------------------
#
# `weightprobe ... >&-` or `2>&-`. Python then sets sys.stdout or sys.stderr
# to None. print(file=None) writes to stdout, and None.flush() raises
# AttributeError, so the boundary must treat a missing stream as absent.

def _closing(fd: int):
    def close_it():
        os.close(fd)
    return close_it


def _run_with_closed(fd: int, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        stdout=subprocess.DEVNULL if fd == 1 else subprocess.PIPE,
        stderr=subprocess.DEVNULL if fd == 2 else subprocess.PIPE,
        text=True, env=_child_env(), timeout=120, preexec_fn=_closing(fd))


@pytest.mark.skipif(not _POSIX, reason="closes a descriptor in the child")
@pytest.mark.parametrize("fd, name", [(1, "stdout"), (2, "stderr")])
def test_closed_stream_really_is_none_in_the_child(fd, name):
    # The instrument: the child starts with that stream missing.
    other = "stderr" if fd == 1 else "stdout"
    r = _run_with_closed(fd, "-c", f"import sys; print(sys.{name} is None, file=sys.{other})")
    assert (r.stdout if fd == 2 else r.stderr) == "True\n"


@pytest.mark.skipif(not _POSIX, reason="closes a descriptor in the child")
@pytest.mark.parametrize("case", ["clean", "mismatch", "missing-json", "version", "help"])
def test_closed_stdout_keeps_the_exit_code(tmp_path, case):
    model = _clean_model(tmp_path / "m")
    argv, code = {
        "clean": (["hash", str(model)], 0),
        "mismatch": (["verify", str(model), "--baseline", "0" * 64], 1),
        "missing-json": (["hash", str(tmp_path / "nope"), "--json"], 2),
        "version": (["--version"], 0),
        "help": (["--help"], 0),
    }[case]
    r = _run_with_closed(1, "-m", "weightprobe", *argv)
    assert r.returncode == code, r.stderr
    assert "Traceback" not in r.stderr
    if code == 2:
        assert r.stderr == f"weightprobe hash: error: not a directory: {tmp_path / 'nope'}\n"
    else:
        assert r.stderr == ""


@pytest.mark.skipif(not _POSIX, reason="closes a descriptor in the child")
@pytest.mark.parametrize("case", ["missing", "missing-json", "usage", "version", "clean"])
def test_closed_stderr_keeps_the_exit_code_and_a_clean_stdout(tmp_path, case):
    model = _clean_model(tmp_path / "m")
    missing = tmp_path / "nope"
    argv, code = {
        "missing": (["hash", str(missing)], 2),
        "missing-json": (["hash", str(missing), "--json"], 2),
        "usage": (["hash"], 2),
        "version": (["--version"], 0),
        "clean": (["hash", str(model)], 0),
    }[case]
    r = _run_with_closed(2, "-m", "weightprobe", *argv)
    assert r.returncode == code, r.stdout
    if case == "missing-json":
        doc = json.loads(r.stdout)
        assert doc["exit_code"] == 2
        assert str(missing) in doc["error"]["message"]
    elif case == "version":
        assert r.stdout.startswith("weightprobe ")
    elif case == "clean":
        assert r.stdout.startswith("weightprobe-hash-v")
    else:
        # The error line must not land on stdout instead.
        assert r.stdout == ""


# ---------------------------------------------------------------------------
# stdout that takes no data: a full disk
# ---------------------------------------------------------------------------
#
# A write error other than a closed pipe. Python used to report it, then fail
# the same flush again at shutdown ("Exception ignored ... OSError") and exit
# 120, or show a traceback for --help. RLIMIT_FSIZE of 0 makes every write to
# a regular file fail with EFBIG on any POSIX system (Python ignores
# SIGXFSZ), which is the same failure as a full disk. /dev/full is the real
# thing where it exists (Linux).

try:
    import resource as _resource
except ImportError:  # not POSIX
    _resource = None


def _no_file_may_grow():
    soft, hard = _resource.getrlimit(_resource.RLIMIT_FSIZE)
    _resource.setrlimit(_resource.RLIMIT_FSIZE, (0, hard))


_WRITE_FAILURE_CASES = ["hash", "hash-json", "inventory-json", "help"]


def _write_failure_argv(case: str, model: Path) -> list[str]:
    return {
        "hash": ["hash", str(model)],
        "hash-json": ["hash", str(model), "--json"],
        "inventory-json": ["inventory", str(model), "--json"],
        "help": ["--help"],
    }[case]


def _assert_one_write_error_line(r: subprocess.CompletedProcess) -> None:
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Traceback" not in r.stderr
    assert "Exception ignored" not in r.stderr
    assert r.stderr.count("\n") == 1, r.stderr
    assert r.stderr.startswith("weightprobe")
    assert "cannot write" in r.stderr and "stdout" in r.stderr


@pytest.mark.skipif(_resource is None, reason="needs RLIMIT_FSIZE")
def test_file_size_limit_really_makes_stdout_writes_fail(tmp_path):
    # The instrument: under the limit a plain write to stdout fails, and
    # without it the same write succeeds.
    code = "import sys; sys.stdout.write('x' * 100); sys.stdout.flush()"
    with open(tmp_path / "out", "w") as out:
        r = subprocess.run([sys.executable, "-c", code], stdout=out, stderr=subprocess.PIPE,
                           text=True, env=_child_env(), timeout=60,
                           preexec_fn=_no_file_may_grow)
    assert r.returncode != 0 and "Errno 27" in r.stderr, r.stderr
    with open(tmp_path / "out", "w") as out:
        r = subprocess.run([sys.executable, "-c", code], stdout=out, stderr=subprocess.PIPE,
                           text=True, env=_child_env(), timeout=60)
    assert r.returncode == 0
    assert (tmp_path / "out").read_text() == "x" * 100


@pytest.mark.skipif(_resource is None, reason="needs RLIMIT_FSIZE")
@pytest.mark.parametrize("case", _WRITE_FAILURE_CASES)
def test_stdout_that_takes_no_data_is_exit_2_with_one_line(tmp_path, case):
    model = _clean_model(tmp_path / "m")
    with open(tmp_path / "out", "w") as out:
        r = subprocess.run(
            [sys.executable, "-m", "weightprobe", *_write_failure_argv(case, model)],
            stdout=out, stderr=subprocess.PIPE, text=True, env=_child_env(),
            timeout=120, preexec_fn=_no_file_may_grow)
    _assert_one_write_error_line(r)
    assert (tmp_path / "out").stat().st_size == 0


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="no /dev/full on this system")
@pytest.mark.parametrize("case", _WRITE_FAILURE_CASES)
def test_stdout_on_dev_full_is_exit_2_with_one_line(tmp_path, case):
    model = _clean_model(tmp_path / "m")
    with open("/dev/full", "w") as out:
        r = subprocess.run(
            [sys.executable, "-m", "weightprobe", *_write_failure_argv(case, model)],
            stdout=out, stderr=subprocess.PIPE, text=True, env=_child_env(), timeout=120)
    _assert_one_write_error_line(r)


# ---------------------------------------------------------------------------
# Non-UTF-8 output streams
# ---------------------------------------------------------------------------

def _latin1_cases(tmp_path: Path):
    model = _clean_model(tmp_path / "m")
    artifact = tmp_path / "state.json"
    artifact.write_text(json.dumps({"name": "pipeline", "steps": [1, 2, 3]}))
    return {
        "verify": (["verify", str(model), "--baseline", str(model)], "MATCH"),
        "inventory": (["inventory", str(model)], "CLEAN"),
        "diff-base": (["diff-base", str(model), "--baseline", str(model)], "MATCH"),
        "payload-shape": (["payload-shape", str(model)], "tensors flagged"),
        "deser-scan": (["deser-scan", str(artifact)], "CLEAN"),
    }


@pytest.mark.parametrize("encoding", ["latin-1", "ascii"])
@pytest.mark.parametrize("mode", ["verify", "inventory", "diff-base", "payload-shape", "deser-scan"])
def test_clean_model_exits_0_when_stdout_is_not_utf8(tmp_path, mode, encoding):
    """These verdict lines carry a check mark or a "greater or equal" sign.
    On a non-UTF-8 stream that raised UnicodeEncodeError, so a clean model
    exited 1. It must print "?" for the character and exit 0."""
    argv, verdict = _latin1_cases(tmp_path)[mode]
    r = _run_cli(*argv, env={"PYTHONIOENCODING": encoding, "PYTHONUTF8": "0"})
    assert r.returncode == 0, r.stderr
    assert "Traceback" not in r.stderr
    assert "UnicodeEncodeError" not in r.stderr
    assert verdict in r.stdout
    assert "?" in r.stdout


def test_utf8_stdout_keeps_the_check_mark(tmp_path):
    # Guard: the replacement only happens where the character cannot be shown.
    model = _clean_model(tmp_path / "m")
    r = _run_cli("verify", str(model), "--baseline", str(model),
                 env={"PYTHONIOENCODING": "utf-8"}, encoding="utf-8")
    assert r.returncode == 0
    assert "MATCH \u2713" in r.stdout


@pytest.mark.parametrize("encoding", ["ascii", "latin-1"])
def test_error_naming_a_non_ascii_path_stays_unambiguous(tmp_path, encoding):
    """stderr under a non-UTF-8 encoding. Python's own handler for stderr,
    backslashreplace, writes a character the encoding lacks as an escape.
    Replacing it with "?" destroyed the path in the one message that has to
    name it."""
    missing = tmp_path / "\u043c\u043e\u0434\u0435\u043b\u044c-\u2713-\u6a21\u578b" / "nope-\u00e9"
    r = subprocess.run([sys.executable, "-m", "weightprobe", "hash", str(missing)],
                       capture_output=True, env=_child_env({"PYTHONIOENCODING": encoding}),
                       timeout=120)
    assert r.returncode == 2
    err = r.stderr.decode(encoding)
    assert "?" not in err, err
    shown = str(missing).encode(encoding, "backslashreplace").decode(encoding)
    assert err == f"weightprobe hash: error: not a directory: {shown}\n"


# Run in a child under the C locale. Exit code 77: the stream did not start
# with surrogateescape, so the instrument cannot work here.
_SURROGATE_CHILD = r"""
import sys
from weightprobe import cli
if sys.stdout.errors != "surrogateescape":
    sys.exit(77)
cli._make_streams_robust()
# A file name byte that is not valid in the encoding, and a check mark.
sys.stdout.write("path-\udcff \u2713\n")
sys.stdout.flush()
"""


@pytest.mark.skipif(not _POSIX, reason="needs the C locale")
def test_stdout_keeps_undecodable_file_name_bytes_under_the_c_locale():
    """Under the C locale (and in UTF-8 mode) stdout uses surrogateescape,
    which writes the raw bytes of an undecodable file name back unchanged.
    The boundary only has to stop a character the encoding lacks from
    raising, so those bytes must survive and the check mark becomes "?"."""
    env = _child_env({"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"})
    env.pop("PYTHONIOENCODING", None)
    r = subprocess.run([sys.executable, "-c", _SURROGATE_CHILD], capture_output=True,
                       env=env, timeout=120)
    if r.returncode == 77:
        pytest.skip("stdout does not use surrogateescape under LC_ALL=C here")
    assert r.returncode == 0, r.stderr
    assert r.stdout == b"path-\xff ?\n"


def test_main_gives_the_streams_back_as_they_were(tmp_path):
    """A program that calls weightprobe.cli.main() as a library keeps its
    own stream settings afterwards."""
    model = _clean_model(tmp_path / "m")
    code = (
        "import json, sys\n"
        "from weightprobe.cli import main\n"
        "before = [sys.stdout.errors, sys.stderr.errors]\n"
        f"rc = main(['hash', {str(model)!r}])\n"
        "after = [sys.stdout.errors, sys.stderr.errors]\n"
        "sys.stderr.write(json.dumps([rc, before, after]))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=_child_env({"PYTHONIOENCODING": "ascii"}), timeout=120)
    rc, before, after = json.loads(r.stderr)
    assert rc == 0
    # The instrument: stdout really started strict, so there was something
    # to change and to restore.
    assert before[0] == "strict"
    assert after == before


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

def _threshold_options():
    out = []
    for name, parser in _LEAVES.items():
        for action in parser._actions:
            for opt in action.option_strings:
                if opt in ("--threshold", "--cosine-threshold"):
                    out.append((name, opt))
    return sorted(out)


def test_threshold_options_were_found():
    found = _threshold_options()
    assert ("diff-base", "--cosine-threshold") in found
    assert {("spectral", "--threshold"), ("payload-shape", "--threshold"),
            ("scan", "--threshold")} <= set(found)


@pytest.mark.parametrize("name, opt", _threshold_options())
@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "-inf", "Infinity", "-1", "-0.5", "abc", ""])
def test_bad_threshold_is_an_argparse_error(name, opt, bad, tmp_path, capsys):
    argv, _ = _dummy_argv(name, tmp_path / "does-not-exist")
    with pytest.raises(SystemExit) as ei:
        cli.main(argv + [f"{opt}={bad}"])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert f"argument {opt}: invalid threshold" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("name, opt", _threshold_options())
@pytest.mark.parametrize("good, value", [("0", 0.0), ("0.5", 0.5), ("1e-4", 1e-4), ("2", 2.0)])
def test_good_threshold_is_accepted(name, opt, good, value, tmp_path):
    argv, _ = _dummy_argv(name, tmp_path / "does-not-exist")
    args = cli.build_parser().parse_args(argv + [opt, good])
    dest = opt.lstrip("-").replace("-", "_")
    assert getattr(args, dest) == value


def test_nan_cosine_threshold_can_no_longer_turn_differences_into_match(tmp_path, capsys):
    base = _clean_model(tmp_path / "base", seed=0)
    other = _clean_model(tmp_path / "other", seed=1)

    # Positive control: these two models differ, and diff-base says so.
    assert cli.main(["diff-base", str(other), "--baseline", str(base)]) == 1
    assert "DIFFERENCES FOUND" in capsys.readouterr().out

    with pytest.raises(SystemExit) as ei:
        cli.main(["diff-base", str(other), "--baseline", str(base), "--cosine-threshold", "nan"])
    assert ei.value.code == 2
    out, err = capsys.readouterr()
    assert "MATCH" not in out
    assert "invalid threshold 'nan'" in err


def test_usage_error_stays_plain_argparse_output_even_with_json(capsys):
    with pytest.raises(SystemExit) as ei:
        cli.main(["hash", "--json"])
    assert ei.value.code == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("usage: weightprobe hash")


def _force_colour(monkeypatch) -> None:
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("PYTHON_COLORS", raising=False)


def test_usage_and_help_are_plain_text_even_where_python_colours_them(monkeypatch, capsys):
    """Python 3.14 argparse colours usage and help under FORCE_COLOR or a
    terminal. The output of this CLI is the same plain text on every
    supported version. Before 3.14 there is no colour to remove, and the
    test checks only the plain text."""
    _force_colour(monkeypatch)
    if sys.version_info >= (3, 14):
        # The instrument: here a plain argparse parser does colour.
        with pytest.raises(SystemExit):
            argparse.ArgumentParser(prog="x").parse_args(["--nope"])
        assert "\x1b[" in capsys.readouterr().err
    with pytest.raises(SystemExit) as ei:
        cli.main(["hash"])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert err.startswith("usage: weightprobe hash")
    for argv in (["--help"], ["hash", "--help"], ["live-probe", "score", "--help"]):
        with pytest.raises(SystemExit):
            cli.main(argv)
        out = capsys.readouterr().out
        assert "\x1b" not in out
        assert out.startswith("usage: weightprobe")


# ---------------------------------------------------------------------------
# Help text
# ---------------------------------------------------------------------------

def test_top_level_description_names_every_subcommand():
    parser = cli.build_parser()
    (sub,) = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    names = list(sub.choices)
    assert len(names) >= 16
    # The description, not the usage line: argparse lists the choices in the
    # usage line by itself, so only the description can go stale.
    words = set(parser.description.replace(",", " ").replace("(", " ").replace(")", " ").split())
    missing = [n for n in names if n not in words]
    assert not missing, f"description does not name: {missing}"


def test_top_level_description_has_no_version_label():
    import re
    parser = cli.build_parser()
    assert not re.search(r"\bv?\d+\.\d+", parser.description), parser.description
    assert not re.search(r"\bv?\d+\.\d+", cli.__doc__), cli.__doc__


def test_module_docstring_names_every_subcommand():
    (sub,) = [a for a in cli.build_parser()._actions
              if isinstance(a, argparse._SubParsersAction)]
    words = set(cli.__doc__.replace(",", " ").replace("`", " ").split())
    assert not [n for n in sub.choices if n not in words]


def test_epilog_states_the_exit_codes(monkeypatch):
    # argparse wraps to the terminal width, which it reads from COLUMNS.
    monkeypatch.setenv("COLUMNS", "80")
    help_text = cli.build_parser().format_help()
    epilog = cli.build_parser().epilog
    assert epilog and epilog in help_text
    lines = [line.strip() for line in epilog.splitlines()]
    assert any(line.startswith("0 ") and "pass" in line for line in lines)
    assert any(line.startswith("1 ") and "flagged" in line for line in lines)
    assert any(line.startswith("2 ") and "could not complete" in line for line in lines)
    assert max(len(line) for line in help_text.splitlines() if "{" not in line) <= 80


def test_every_json_and_pretty_option_has_the_help_text_hash_uses():
    by_opt = {}
    for action in _LEAVES["hash"]._actions:
        for opt in action.option_strings:
            by_opt[opt] = action.help
    assert by_opt["--json"] and by_opt["--pretty"]
    seen = 0
    for name, parser in _LEAVES.items():
        for action in parser._actions:
            for opt in ("--json", "--pretty"):
                if opt in action.option_strings:
                    seen += 1
                    assert action.help == by_opt[opt], f"{name} {opt}: {action.help!r}"
    assert seen >= 20


def test_help_and_version_still_exit_0(capsys):
    for argv in (["--help"], ["--version"], ["hash", "--help"]):
        with pytest.raises(SystemExit) as ei:
            cli.main(argv)
        assert ei.value.code == 0
    capsys.readouterr()


def test_help_text_is_ascii_at_the_top_level():
    assert cli.build_parser().description.isascii()
    assert cli.build_parser().epilog.isascii()


# ---------------------------------------------------------------------------
# Guards: the legitimate outcomes are unchanged
# ---------------------------------------------------------------------------

def test_clean_model_still_exits_0(tmp_path, capsys):
    model = _clean_model(tmp_path / "m")
    assert cli.main(["hash", str(model)]) == 0
    assert cli.main(["verify", str(model), "--baseline", str(model)]) == 0
    assert cli.main(["inventory", str(model)]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert "MATCH" in out and "CLEAN" in out


def test_flagged_model_still_exits_1(tmp_path, capsys):
    model = _clean_model(tmp_path / "m")
    (model / "loader.py").write_text("import os\n")
    assert cli.main(["inventory", str(model)]) == 1
    out, err = capsys.readouterr()
    assert "FLAGGED" in out
    assert err == ""


def test_mismatch_still_exits_1(tmp_path, capsys):
    model = _clean_model(tmp_path / "m")
    assert cli.main(["verify", str(model), "--baseline", "0" * 64]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_sign_refused_still_exits_1_with_its_own_verdict(tmp_path, capsys, monkeypatch):
    """A handler that catches an error and returns its own verdict is left
    alone by the boundary."""
    model = _clean_model(tmp_path / "m")
    key = tmp_path / "key.pem"
    key.write_text("not a key")
    monkeypatch.setattr(cli, "write_signed_manifest",
                        _raiser(ValueError("private key must be ed25519")))
    rc = cli.main(["sign", str(model), "--key", str(key)])
    out, err = capsys.readouterr()
    assert rc == 1
    assert err == "weightprobe-sign-v1 REFUSED: private key must be ed25519\n"
