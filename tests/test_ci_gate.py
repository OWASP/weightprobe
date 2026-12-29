"""examples/ci/weightprobe-gate.sh: invocation, version floor, stage status, files-pin.

The gate is a bash script that adopters copy into their own CI, so it is
tested by running it. Most tests put a stub "weightprobe" on WEIGHTPROBE that
answers --version and each mode with a chosen output and exit code. That
keeps them fast and lets them produce the exit codes the stage runner has to
tell apart. One test runs the real CLI from this checkout end to end.

The contract tested here:

    exit 0   every stage that ran passed
    exit 1   a stage FAILED (exit 1 from weightprobe) or ERRORED (any other
             exit code, or exit 1 ending in an uncaught Python exception, as
             0.5.0 builds without the error boundary do), the artifact is
             blocked
    exit 2   bad invocation or a missing prerequisite, with a one-line reason
"""
from __future__ import annotations

import errno
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

import weightprobe

GATE = Path(__file__).resolve().parents[1] / "examples" / "ci" / "weightprobe-gate.sh"
# WP_GATE_BASH runs the suite under another bash (macOS ships 3.2 as /bin/bash).
BASH = (os.environ.get("WP_GATE_BASH")
        or ("/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")))
PIN = "a" * 64

pytestmark = [
    pytest.mark.skipif(not GATE.is_file(), reason="examples/ci is not in this tree"),
    pytest.mark.skipif(BASH is None or os.name != "posix", reason="needs bash on POSIX"),
]

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0

_EXEC_PROBE_MARKER = "weightprobe-exec-probe-ok"


def _exec_blocked_reason(directory: Path) -> str | None:
    """None when a file in `directory` can be executed, else why not.

    The stubs these tests run are written under pytest's temp directory. On
    a file system mounted noexec (common in hardened containers) executing
    them fails, so the tests would fail for a reason that has nothing to do
    with the gate. Only a permission error from the exec itself (EACCES or
    EPERM, the error a noexec mount gives) is the outcome being probed and
    turns into a skip reason. Any other OSError (a missing file, EAGAIN,
    ETXTBSY, ENOMEM, an exec format error), a probe that ran but did not
    print its marker, and any other error, is raised, so it fails the run
    instead of skipping every stub test.
    """
    probe = directory / "exec-probe"
    probe.write_text(f"#!/bin/sh\necho {_EXEC_PROBE_MARKER}\n", encoding="utf-8")
    probe.chmod(0o755)
    try:
        r = subprocess.run([str(probe)], capture_output=True, text=True, timeout=30)
    except OSError as exc:
        if not (isinstance(exc, PermissionError)
                or exc.errno in (errno.EACCES, errno.EPERM)):
            raise
        return (f"cannot execute files in pytest's temp directory {directory} "
                f"(mounted noexec?), and these tests run stub executables "
                f"written there: {exc}")
    if r.returncode != 0 or r.stdout.strip() != _EXEC_PROBE_MARKER:
        raise AssertionError(
            f"exec probe {probe} ran but failed: exit {r.returncode}, "
            f"stdout {r.stdout!r}, stderr {r.stderr!r}")
    return None


@pytest.fixture(scope="session")
def _tmp_exec_blocked(tmp_path_factory) -> str | None:
    """Checked once per session, on the file system tmp_path lives on."""
    return _exec_blocked_reason(tmp_path_factory.mktemp("exec-probe"))


# Set for each test from the session check, read by _write_exe.
_EXEC_BLOCKED: str | None = None


@pytest.fixture(autouse=True)
def _exec_guard(_tmp_exec_blocked):
    global _EXEC_BLOCKED
    _EXEC_BLOCKED = _tmp_exec_blocked
    yield
    _EXEC_BLOCKED = None


def _write_exe(path: Path, text: str) -> Path:
    # Every stub goes through here: a test that executes one is skipped,
    # with the reason, when tmp_path cannot execute files.
    if _EXEC_BLOCKED is not None:
        pytest.skip(_EXEC_BLOCKED)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


def _stub(tmp_path: Path, version: str = 'echo "weightprobe 0.5.0"; exit 0',
          modes: dict[str, tuple[str, int]] | None = None) -> Path:
    """A fake weightprobe. version is the shell body for --version. modes maps
    a mode name to (output line, exit code). aibom writes a minimal document
    to its --out path. Every other mode prints one line and exits 0."""
    cases = []
    for mode, (text, rc) in (modes or {}).items():
        cases.append(f"  {mode}) printf '%s\\n' {shlex.quote(text)}; exit {rc} ;;")
    body = "\n".join(cases)
    return _write_exe(tmp_path / "stub" / "weightprobe", f"""#!/bin/bash
case "${{1:-}}" in
  --version) {version} ;;
{body}
  aibom)
    while [ $# -gt 0 ]; do
      if [ "$1" = --out ] && [ $# -ge 2 ]; then
        printf '{{"components":[{{"name":"m"}}]}}' > "$2"
      fi
      shift
    done
    echo "stub aibom"; exit 0 ;;
  *) echo "stub $1 ok"; exit 0 ;;
esac
""")


def _model(tmp_path: Path, name: str = "model") -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (d / "README.md").write_text("gate test model\n", encoding="utf-8")
    return d


def _run(args, tmp_path: Path, env_extra: dict | None = None, timeout: float = 60,
         stub: Path | None = None):
    env = dict(os.environ)
    env["PYTHON"] = sys.executable
    if stub is not None:
        env["WEIGHTPROBE"] = str(stub)
    env.update(env_extra or {})
    for k, v in list(env.items()):
        if v is None:
            del env[k]
    return subprocess.run([BASH, str(GATE), *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=timeout)


def _report(out: Path) -> dict:
    return json.loads((out / "gate-report.json").read_text(encoding="utf-8"))


# ---- invocation --------------------------------------------------------------

@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_exits_0_and_documents_environment(tmp_path, flag):
    r = _run([flag], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "Usage:" in r.stdout
    for word in ("WEIGHTPROBE", "PYTHON", "weightprobe-gate-out"):
        assert word in r.stdout, f"usage text does not mention {word}"


def test_no_arguments_is_a_bad_invocation(tmp_path):
    r = _run([], tmp_path)
    assert r.returncode == 2
    assert "Usage:" in r.stdout + r.stderr


@pytest.mark.parametrize("opt", ["--pin", "--files-pin", "--write-files-pin",
                                 "--pubkey", "--baseline-dir", "--out"])
def test_option_without_value_dies_at_once(tmp_path, opt):
    m = _model(tmp_path)
    args = [str(m), "--pin", PIN, opt] if opt != "--pin" else [str(m), opt]
    if opt == "--write-files-pin":
        args = [opt]
    try:
        r = _run(args, tmp_path, timeout=15, stub=_stub(tmp_path))
    except subprocess.TimeoutExpired:
        pytest.fail(f"gate did not return when {opt} had no value")
    assert r.returncode == 2
    assert f"{opt} needs a value" in r.stderr


def test_option_value_that_is_another_option_is_refused(tmp_path):
    # "--out --deep" would otherwise write to a directory named --deep and
    # silently drop the deep tier.
    m = _model(tmp_path)
    r = _run([str(m), "--pin", PIN, "--out", "--deep"], tmp_path, timeout=15,
             stub=_stub(tmp_path))
    assert r.returncode == 2
    assert "--out needs a value" in r.stderr


# ---- interpreter -----------------------------------------------------------------

def test_missing_python_named_in_gate_and_write_mode(tmp_path):
    m = _model(tmp_path)
    env = {"PYTHON": str(tmp_path / "no-such-python3")}
    r = _run([str(m), "--pin", PIN], tmp_path, env, stub=_stub(tmp_path))
    assert r.returncode == 2
    assert "PYTHON" in r.stderr and "older than" not in r.stderr
    r = _run(["--write-files-pin", str(m)], tmp_path, env)
    assert r.returncode == 2
    assert "PYTHON" in r.stderr
    assert r.stdout == ""


def test_python3_absent_from_path(tmp_path):
    # PATH holds the tools the gate needs before its interpreter check and
    # no python3. PYTHON is unset, so the default python3 is looked up.
    nopy = tmp_path / "nopy"
    nopy.mkdir()
    for tool in ("awk", "sed", "grep", "head", "cut", "tr", "mkdir", "mktemp", "rm", "cat"):
        found = shutil.which(tool)
        if found:
            (nopy / tool).symlink_to(found)
    m = _model(tmp_path)
    env = {"PATH": str(nopy), "PYTHON": None}
    r = _run([str(m), "--pin", PIN], tmp_path, env, stub=_stub(tmp_path))
    assert r.returncode == 2, r.stderr
    assert "python3" in r.stderr and "PYTHON" in r.stderr
    r = _run(["--write-files-pin", str(m)], tmp_path, env)
    assert r.returncode == 2, r.stderr
    assert "PYTHON" in r.stderr


def _fake_python(tmp_path: Path, version_body: str, program_body: str = "exit 0") -> Path:
    """A PYTHON that answers "-c" with version_body and a "-" program (the
    gate's heredoc helpers) with program_body."""
    return _write_exe(tmp_path / "fakepy" / "python3", f"""#!/bin/bash
if [ "${{1:-}}" = -c ]; then {version_body}; fi
{program_body}
""")


@pytest.mark.parametrize("version_body", [
    "exit 0",                      # /usr/bin/true: exits 0, prints nothing
    'echo "2.7"; exit 0',          # an interpreter too old
    'echo "3.7"; exit 0',
    'echo "not a version"; exit 0',
])
def test_interpreter_that_is_not_python3_is_refused(tmp_path, version_body):
    # Before: the check looked only at the exit status, so any program that
    # exits 0 passed. Then --write-files-pin wrote an empty pin with exit 0.
    m = _model(tmp_path)
    env = {"PYTHON": str(_fake_python(tmp_path, version_body))}
    r = _run(["--write-files-pin", str(m)], tmp_path, env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert r.stdout == ""
    assert "PYTHON" in r.stderr
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, env, stub=_stub(tmp_path))
    assert r.returncode == 2, r.stdout + r.stderr
    assert "PYTHON" in r.stderr
    assert "verdict: PASS" not in r.stdout


def test_true_as_python_is_refused(tmp_path):
    true = shutil.which("true")
    if true is None:
        pytest.skip("no true(1) on PATH")
    m = _model(tmp_path)
    r = _run(["--write-files-pin", str(m)], tmp_path, {"PYTHON": true})
    assert r.returncode == 2
    assert r.stdout == ""


def test_helpers_that_do_nothing_do_not_pass(tmp_path):
    # An interpreter that passes the version check but runs none of the
    # gate's helpers. Nothing was hashed, bound or reported, so the gate must
    # not say MATCH, PASS or exit 0 in any mode.
    m = _model(tmp_path)
    good = _run(["--write-files-pin", str(m)], tmp_path)
    assert good.returncode == 0, good.stderr
    (tmp_path / "model.files").write_text(good.stdout, encoding="utf-8")
    (m / "evil.py").write_text("x = 1\n", encoding="utf-8")
    env = {"PYTHON": str(_fake_python(tmp_path, 'echo "3.12"; exit 0'))}
    r = _run(["--write-files-pin", str(m)], tmp_path, env)
    assert r.returncode == 2, r.stdout + r.stderr
    assert r.stdout == ""
    r = _run([str(m), "--pin", PIN, "--files-pin", "model.files", "--out", "o"], tmp_path, env,
             stub=_stub(tmp_path))
    assert r.returncode != 0, r.stdout + r.stderr
    assert "verdict: PASS" not in r.stdout
    assert re.search(r"files-pin\s+ERROR", r.stdout), r.stdout
    assert re.search(r"aibom-bind\s+ERROR", r.stdout), r.stdout
    assert "gate-report.json" in r.stderr


@pytest.mark.parametrize("rc", [0, 1])
def test_files_pin_needs_its_verdict_line(tmp_path, rc):
    # The digest helper runs for real, only the comparison is a no-op that
    # exits rc silently. Exit 0 without "files-pin MATCH" is not a match, and
    # exit 1 without "files-pin MISMATCH" is not a detection: both are ERROR.
    m = _model(tmp_path)
    good = _run(["--write-files-pin", str(m)], tmp_path)
    (tmp_path / "model.files").write_text(good.stdout, encoding="utf-8")
    (m / "evil.py").write_text("x = 1\n", encoding="utf-8")
    # The comparison is the only helper called with "-" and two more arguments.
    py = _fake_python(tmp_path, f'exec "{sys.executable}" "$@"',
                      f'if [ "$#" -eq 3 ] && [ "$1" = - ]; then exit {rc}; fi\n'
                      f'exec "{sys.executable}" "$@"')
    r = _run([str(m), "--pin", PIN, "--files-pin", "model.files", "--out", "o"], tmp_path,
             {"PYTHON": str(py)}, stub=_stub(tmp_path))
    assert r.returncode == 1, r.stdout + r.stderr
    assert _report(tmp_path / "o")["stages"]["files-pin"] == "ERROR", r.stdout


# ---- version floor ---------------------------------------------------------------

@pytest.mark.parametrize("version", [
    'echo "this is not a version string"; exit 0',
    "exit 3",
    "exit 0",
    'echo "weightprobe 0.5"; exit 0',
    'echo "weightprobe 0.5.0"; exit 4',
])
def test_unreadable_version_is_named_as_such(tmp_path, version):
    m = _model(tmp_path)
    r = _run([str(m), "--pin", PIN], tmp_path, stub=_stub(tmp_path, version))
    assert r.returncode == 2
    assert "could not read weightprobe --version" in r.stderr
    assert "older than" not in r.stderr
    assert "Traceback" not in r.stderr


def test_version_stderr_is_not_discarded(tmp_path):
    m = _model(tmp_path)
    stub = _stub(tmp_path, 'echo "wp-stub: broken install" >&2; exit 3')
    r = _run([str(m), "--pin", PIN], tmp_path, stub=stub)
    assert r.returncode == 2
    assert "wp-stub: broken install" in r.stderr


@pytest.mark.parametrize("ver", ["0.4.3", "0.4.99"])
def test_older_version_is_refused(tmp_path, ver):
    m = _model(tmp_path)
    r = _run([str(m), "--pin", PIN], tmp_path,
             stub=_stub(tmp_path, f'echo "weightprobe {ver}"; exit 0'))
    assert r.returncode == 2
    assert f"weightprobe {ver} is older than 0.5.0" in r.stderr


@pytest.mark.parametrize("ver", ["0.5.0", "0.5.1rc1", "0.6.0.dev1", "0.10.0", "1.0.0"])
def test_current_and_newer_versions_are_accepted(tmp_path, ver):
    m = _model(tmp_path)
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path,
             stub=_stub(tmp_path, f'echo "weightprobe {ver}"; exit 0'))
    assert r.returncode == 0, r.stdout + r.stderr
    assert _report(tmp_path / "o")["verdict"] == "PASS"


# ---- stage status from the exit code ---------------------------------------------

@pytest.mark.parametrize("rc,text,status", [
    (1, "weightprobe-inventory-v1 FLAGGED", "FAIL"),
    # A detection whose output happens to quote a traceback line is still a
    # detection: the exit code decides, not the log text.
    (1, "Traceback (most recent call last):", "FAIL"),
    (2, "weightprobe inventory: error: cannot read model", "ERROR"),
    (3, "stub exiting 3", "ERROR"),
    (139, "stub exiting 139", "ERROR"),
])
def test_stage_status_follows_exit_code(tmp_path, rc, text, status):
    m = _model(tmp_path)
    stub = _stub(tmp_path, modes={"inventory": (text, rc)})
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, stub=stub)
    assert r.returncode == 1, r.stdout + r.stderr
    rep = _report(tmp_path / "o")
    assert rep["stages"]["inventory"] == status
    assert rep["stages"]["verify"] == "PASS"
    assert rep["verdict"] == "BLOCK"


@pytest.mark.parametrize("mode", ["inventory", "verify", "payload-shape", "verify-signed",
                                  "diff-base", "scan", "spectral"])
@pytest.mark.parametrize("rc,status", [(1, "FAIL"), (2, "ERROR")])
def test_each_stage_is_attributed_by_its_own_exit_code(tmp_path, mode, rc, status):
    # Every stage enabled. Only the named mode exits non-zero, so only its
    # stage may change, and a detection (1) and could-not-complete (2) must
    # land on FAIL and ERROR respectively.
    m = _model(tmp_path)
    base = _model(tmp_path, "baseline")
    pub = tmp_path / "publisher.pub"
    pub.write_text("stub key\n", encoding="utf-8")
    stub = _stub(tmp_path, modes={mode: (f"stub {mode} exits {rc}", rc)})
    r = _run([str(m), "--pin", PIN, "--pubkey", str(pub), "--baseline-dir", str(base),
              "--deep", "--out", "o"], tmp_path, stub=stub)
    assert r.returncode == 1, r.stdout + r.stderr
    stages = _report(tmp_path / "o")["stages"]
    assert stages.pop(mode) == status
    assert set(stages.values()) == {"PASS"}, stages


def test_missing_aibom_blocks(tmp_path):
    # aibom exits 0 but writes nothing: the gate promised an AIBOM and has
    # none, so it does not pass.
    m = _model(tmp_path)
    stub = _stub(tmp_path, modes={"aibom": ("stub aibom wrote nothing", 0)})
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, stub=stub)
    assert r.returncode == 1, r.stdout
    assert _report(tmp_path / "o")["verdict"] == "BLOCK"


def test_reused_out_dir_does_not_carry_a_stale_aibom(tmp_path):
    # The first run writes o/aibom.cdx.json. The second, into the same
    # directory, runs an aibom that writes nothing. The previous run's AIBOM,
    # which may describe another model, must not count as this run's.
    m = _model(tmp_path)
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, stub=_stub(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "o" / "aibom.cdx.json").is_file()
    stub2 = _stub(tmp_path / "second", modes={"aibom": ("stub aibom wrote nothing", 0)})
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, stub=stub2)
    assert r.returncode == 1, r.stdout + r.stderr
    assert re.search(r"aibom-bind\s+ERROR", r.stdout), r.stdout
    assert _report(tmp_path / "o")["verdict"] == "BLOCK"
    assert not (tmp_path / "o" / "aibom.cdx.json").exists()


def test_aibom_verdict_includes_the_aibom_stage(tmp_path):
    # aibom writes its document and then exits 1. The gate blocks, and the
    # verdict it records in the AIBOM must say so too.
    m = _model(tmp_path)
    stub = _write_exe(tmp_path / "stub" / "weightprobe", """#!/bin/bash
case "${1:-}" in
  --version) echo "weightprobe 0.5.0" ;;
  aibom)
    while [ $# -gt 0 ]; do
      if [ "$1" = --out ]; then printf '{"components":[{"name":"m"}]}' > "$2"; fi
      shift
    done
    echo "stub aibom flagged"; exit 1 ;;
  *) echo "stub $1 ok" ;;
esac
""")
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, stub=stub)
    assert r.returncode == 1, r.stdout + r.stderr
    bom = json.loads((tmp_path / "o" / "aibom.cdx.json").read_text(encoding="utf-8"))
    props = {p["name"]: p["value"] for p in bom["components"][0]["properties"]}
    assert props["weightprobe-gate.stage.aibom"] == "FAIL"
    assert props["weightprobe-gate.verdict"] == "BLOCK"
    assert _report(tmp_path / "o")["verdict"] == "BLOCK"


def test_reused_out_dir_drops_logs_of_stages_that_did_not_run(tmp_path):
    m = _model(tmp_path)
    files = _run(["--write-files-pin", str(m)], tmp_path)
    (tmp_path / "model.files").write_text(files.stdout, encoding="utf-8")
    r = _run([str(m), "--pin", PIN, "--files-pin", "model.files", "--out", "o"], tmp_path,
             stub=_stub(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "o" / "files-pin.log").is_file()
    (tmp_path / "o" / "keep.txt").write_text("not the gate's\n", encoding="utf-8")
    r = _run([str(m), "--pin", PIN, "--out", "o"], tmp_path, stub=_stub(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (tmp_path / "o" / "files-pin.log").exists()
    assert (tmp_path / "o" / "keep.txt").is_file()
    assert "files-pin" not in _report(tmp_path / "o")["stages"]


# An uncaught Python exception as the interpreter prints it. weightprobe
# 0.5.0 wheels without the exit-2 error boundary exit 1 this way when an
# extra is missing or a mode crashes.
_PY_CRASH = ("Traceback (most recent call last):\n"
             '  File "/venv/bin/weightprobe", line 5, in <module>\n'
             "    from weightprobe.cli import main\n"
             "ModuleNotFoundError: No module named 'cryptography'")


@pytest.mark.parametrize("text,status", [
    (_PY_CRASH, "ERROR"),
    ("Traceback (most recent call last):\n"
     '  File "x.py", line 1, in <module>\n'
     "FileNotFoundError: [Errno 2] No such file or directory: 'm/weightprobe-manifest.sig'",
     "ERROR"),
    # Guards: a detection report stays FAIL even when it quotes traceback text.
    ("weightprobe-inventory-v1 FLAGGED\n  Traceback (most recent call last):\n"
     "  ValueError: quoted from a scanned file", "FAIL"),
    ("Traceback (most recent call last):\nweightprobe verify-signed: INVALID", "FAIL"),
])
def test_uncaught_python_exception_with_exit_1_is_an_error(tmp_path, text, status):
    m = _model(tmp_path)
    pub = tmp_path / "publisher.pub"
    pub.write_text("stub key\n", encoding="utf-8")
    stub = _stub(tmp_path, modes={"verify-signed": (text, 1)})
    r = _run([str(m), "--pin", PIN, "--pubkey", str(pub), "--out", "o"], tmp_path, stub=stub)
    assert r.returncode == 1, r.stdout + r.stderr
    assert _report(tmp_path / "o")["stages"]["verify-signed"] == status
    line = next(l for l in r.stdout.splitlines() if l.strip().startswith("verify-signed"))
    if status == "ERROR":
        # The line names the exception, not the uninformative header.
        assert text.splitlines()[-1].split(":")[0] in line, line


# ---- files-pin ---------------------------------------------------------------------

def _pin_lines(out: str) -> list[str]:
    return [line.split("  ", 1)[1] for line in out.splitlines() if line]


def test_files_pin_skips_manifest_names_only_at_top_level(tmp_path):
    m = _model(tmp_path)
    (m / "weightprobe-manifest.json").write_text("{}", encoding="utf-8")
    (m / "weightprobe-manifest.sig").write_bytes(b"sig")
    (m / "sub").mkdir()
    (m / "sub" / "weightprobe-manifest.json").write_text("{}", encoding="utf-8")
    (m / "sub" / "weightprobe-manifest.sig").write_bytes(b"sig")
    (m / ".cache").mkdir()
    (m / ".cache" / "loader.py").write_text("x = 1\n", encoding="utf-8")
    (m / "sub" / ".cache").mkdir()
    (m / "sub" / ".cache" / "nested.py").write_text("x = 1\n", encoding="utf-8")
    (m / ".hidden.py").write_text("x = 1\n", encoding="utf-8")
    r = _run(["--write-files-pin", str(m)], tmp_path)
    assert r.returncode == 0, r.stderr
    assert _pin_lines(r.stdout) == sorted([
        ".hidden.py", "README.md", "config.json",
        "sub/.cache/nested.py",
        "sub/weightprobe-manifest.json", "sub/weightprobe-manifest.sig",
    ])


def test_files_pin_of_empty_directory_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    r = _run(["--write-files-pin", str(tmp_path / "empty")], tmp_path)
    assert r.returncode == 2
    assert r.stdout == ""
    assert "no files" in r.stderr


@pytest.mark.skipif(_IS_ROOT, reason="root reads through permission bits")
def test_files_pin_of_unreadable_subdirectory_is_an_error(tmp_path):
    m = _model(tmp_path)
    locked = m / "locked"
    locked.mkdir()
    (locked / "weights.bin").write_bytes(b"\0" * 8)
    locked.chmod(0)
    try:
        r = _run(["--write-files-pin", str(m)], tmp_path)
    finally:
        locked.chmod(0o755)
    assert r.returncode == 2
    assert r.stdout == ""
    assert "locked" in r.stderr


def test_malformed_files_pin_is_an_error_not_a_mismatch(tmp_path):
    m = _model(tmp_path)
    bad = tmp_path / "model.files"
    bad.write_text("this line has no digest separator\n", encoding="utf-8")
    r = _run([str(m), "--pin", PIN, "--files-pin", str(bad), "--out", "o"], tmp_path,
             stub=_stub(tmp_path))
    assert r.returncode == 1
    assert _report(tmp_path / "o")["stages"]["files-pin"] == "ERROR"


def _upper_first_digest(text: str) -> str:
    first, rest = text.split("\n", 1)
    digest, rel = first.split("  ", 1)
    return f"{digest.upper()}  {rel}\n{rest}"


@pytest.mark.parametrize("how", ["garbage", "duplicate", "uppercase"])
def test_valid_pin_with_one_bad_line_is_an_error(tmp_path, how):
    # Every other line matches the unchanged model, so a check that skipped
    # or overwrote the bad line would report MATCH. The pin itself is wrong,
    # which is ERROR, not PASS and not a file MISMATCH.
    m = _model(tmp_path)
    good = _run(["--write-files-pin", str(m)], tmp_path)
    assert good.returncode == 0, good.stderr
    text = good.stdout
    if how == "garbage":
        text += "this line has no digest separator\n"
    elif how == "duplicate":
        text += text.splitlines()[0] + "\n"
    else:
        text = _upper_first_digest(text)
    pin = tmp_path / "model.files"
    pin.write_text(text, encoding="utf-8")
    r = _run([str(m), "--pin", PIN, "--files-pin", str(pin), "--out", "o"], tmp_path,
             stub=_stub(tmp_path))
    assert r.returncode == 1, r.stdout + r.stderr
    assert _report(tmp_path / "o")["stages"]["files-pin"] == "ERROR"
    log = (tmp_path / "o" / "files-pin.log").read_text(encoding="utf-8")
    assert "MATCH" not in log.replace("MISMATCH", ""), log
    assert ("repeats" if how == "duplicate" else "is not '<sha256>  <path>'") in log, log


def test_valid_pin_alone_matches(tmp_path):
    # Guard for the cases above: the same pin without the bad line passes.
    m = _model(tmp_path)
    good = _run(["--write-files-pin", str(m)], tmp_path)
    (tmp_path / "model.files").write_text(good.stdout, encoding="utf-8")
    r = _run([str(m), "--pin", PIN, "--files-pin", "model.files", "--out", "o"], tmp_path,
             stub=_stub(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "files-pin MATCH" in (tmp_path / "o" / "files-pin.log").read_text(encoding="utf-8")


# ---- README agrees with the code ----------------------------------------------------

def test_readme_sign_exclusion_matches_signing(tmp_path):
    # The README says where `sign` skips its own manifest and signature names.
    # Measure it with the signing code from this checkout instead of trusting
    # either side: build a manifest for a directory holding the names at the
    # top level and one level down, and see which are pinned.
    from weightprobe import signing
    m = _model(tmp_path)
    _safetensors(m / "model.safetensors")
    (m / "sub").mkdir()
    (m / "sub" / "weightprobe-manifest.json").write_text("{}", encoding="utf-8")
    (m / "sub" / "weightprobe-manifest.sig").write_bytes(b"sig")
    (m / "sub" / "control.txt").write_text("pinned\n", encoding="utf-8")
    names = {f.name for f in signing.build_manifest(m).files}
    # Positive control: the instrument sees a nested file that is not excluded.
    assert "sub/control.txt" in names, names
    nested_pinned = {"sub/weightprobe-manifest.json", "sub/weightprobe-manifest.sig"} <= names
    readme = (GATE.parent / "README.md").read_text(encoding="utf-8")
    # The first sentence of that paragraph, the one about sign alone.
    para = re.search(r"`sign` hashes every file.*?\.\s", readme, re.S)
    assert para, "README lost the sentence on what sign hashes"
    para = " ".join(para.group(0).split())
    if nested_pinned:
        assert "at the top level" in para, para
    else:
        assert "at the top level" not in para, para
        assert "at any depth" in para, para


# ---- end to end with the real CLI from this checkout --------------------------------

def _safetensors(path: Path) -> None:
    data = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    header = json.dumps({"model.norm.weight": {"dtype": "F32", "shape": [4],
                                               "data_offsets": [0, len(data)]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + data)


def test_real_cli_pass_then_nested_manifest_blocks(tmp_path):
    src = Path(weightprobe.__file__).resolve().parents[1]
    wp = _write_exe(tmp_path / "bin" / "weightprobe",
                    f'#!/bin/bash\nexec /usr/bin/env PYTHONPATH="{src}" "{sys.executable}" '
                    f'-m weightprobe "$@"\n')
    m = _model(tmp_path)
    _safetensors(m / "model.safetensors")
    h = subprocess.run([str(wp), "hash", str(m)], capture_output=True, text=True, timeout=60)
    assert h.returncode == 0, h.stderr
    pin = h.stdout.split()[1]
    files = _run(["--write-files-pin", str(m)], tmp_path)
    assert files.returncode == 0, files.stderr
    (tmp_path / "model.files").write_text(files.stdout, encoding="utf-8")
    env = {"WEIGHTPROBE": str(wp)}
    r = _run([str(m), "--pin", pin, "--files-pin", "model.files", "--out", "o1"], tmp_path, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert set(_report(tmp_path / "o1")["stages"].values()) == {"PASS"}
    (m / "sub").mkdir()
    (m / "sub" / "weightprobe-manifest.json").write_text('{"x": 1}', encoding="utf-8")
    r = _run([str(m), "--pin", pin, "--files-pin", "model.files", "--out", "o2"], tmp_path, env)
    assert r.returncode == 1, r.stdout + r.stderr
    rep = _report(tmp_path / "o2")
    assert rep["stages"]["files-pin"] == "FAIL"
    assert "sub/weightprobe-manifest.json" in (tmp_path / "o2" / "files-pin.log").read_text(
        encoding="utf-8")


# ---- the noexec check that skips the stub tests ---------------------------------

def test_exec_probe_passes_where_files_execute(tmp_path, _tmp_exec_blocked):
    """Positive control: the probe does not report a directory that executes."""
    if _tmp_exec_blocked is not None:
        pytest.skip(_tmp_exec_blocked)
    assert _exec_blocked_reason(tmp_path) is None


@pytest.mark.parametrize("exc", [
    PermissionError(errno.EACCES, "Permission denied"),
    PermissionError(errno.EPERM, "Operation not permitted"),
    OSError(errno.EACCES, "Permission denied"),
], ids=["PermissionError-EACCES", "PermissionError-EPERM", "OSError-EACCES"])
def test_exec_probe_reports_a_permission_error(tmp_path, monkeypatch, exc):
    def blocked(*a, **k):
        raise exc
    monkeypatch.setattr(subprocess, "run", blocked)
    reason = _exec_blocked_reason(tmp_path)
    assert reason is not None and "mounted noexec?" in reason and str(tmp_path) in reason


@pytest.mark.parametrize("exc", [
    OSError(errno.ENOEXEC, "Exec format error"),
    FileNotFoundError(errno.ENOENT, "No such file or directory"),
    BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable"),
    OSError(errno.ETXTBSY, "Text file busy"),
    OSError(errno.ENOMEM, "Cannot allocate memory"),
], ids=["ENOEXEC", "ENOENT", "EAGAIN", "ETXTBSY", "ENOMEM"])
def test_exec_probe_raises_other_os_errors(tmp_path, monkeypatch, exc):
    """Not a noexec mount: raised, never a skip of every stub test."""
    def broken(*a, **k):
        raise exc
    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(type(exc)) as info:
        _exec_blocked_reason(tmp_path)
    assert info.value.errno == exc.errno


def test_exec_probe_does_not_swallow_other_errors(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("not an exec failure")
    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(RuntimeError, match="not an exec failure"):
        _exec_blocked_reason(tmp_path)


def test_exec_probe_raises_when_the_probe_runs_but_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a[0], 1, stdout="", stderr="boom"))
    with pytest.raises(AssertionError, match="ran but failed"):
        _exec_blocked_reason(tmp_path)
