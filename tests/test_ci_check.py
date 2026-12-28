"""Tests for .github/scripts/ci_check.py, the checks CI runs around pytest.

`ci_check.py installed` imported tomllib unconditionally, which does not
exist on Python 3.10, the oldest version this package supports. It now reads
the version with a strict regular expression when tomllib is missing.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / ".github" / "scripts" / "ci_check.py"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"

pytestmark = pytest.mark.skipif(
    not (_SCRIPT.is_file() and _PYPROJECT.is_file()),
    reason="not running from a repository checkout: no .github/scripts/ci_check.py",
)


@pytest.fixture()
def ci_check():
    spec = importlib.util.spec_from_file_location("_ci_check_under_test", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _NoTomllib:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tomllib":
            raise ModuleNotFoundError("No module named 'tomllib'", name="tomllib")
        return None


def _hide_tomllib(monkeypatch) -> None:
    """Make `import tomllib` fail as it does on Python 3.10."""
    monkeypatch.delitem(sys.modules, "tomllib", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NoTomllib(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError):
        import tomllib  # noqa: F401


def _expected_version() -> str:
    # Found independently of the code under test: the first `version = `
    # line after the [project] header.
    lines = _PYPROJECT.read_text(encoding="utf-8").splitlines()
    start = lines.index("[project]")
    for line in lines[start + 1:]:
        if line.startswith("version"):
            return line.split('"')[1]
    raise AssertionError("no version line in pyproject.toml")


def test_pyproject_version_without_tomllib(ci_check, monkeypatch):
    _hide_tomllib(monkeypatch)
    assert ci_check.pyproject_version(_PYPROJECT) == _expected_version()


def test_pyproject_version_agrees_with_tomllib_where_it_exists(ci_check):
    tomllib = pytest.importorskip("tomllib")
    text = _PYPROJECT.read_text(encoding="utf-8")
    want = tomllib.loads(text)["project"]["version"]
    assert ci_check.pyproject_version(_PYPROJECT) == want
    assert ci_check._version_by_regex(text) == want


def test_regex_reads_only_the_project_table(ci_check):
    text = (
        '[build-system]\nversion = "9.9.9"\n\n'
        '[project]\nname = "x"\nversion = "1.2.3"  # the real one\n\n'
        '[tool.other]\nversion = "7.7.7"\n'
    )
    assert ci_check._version_by_regex(text) == "1.2.3"


@pytest.mark.parametrize("text", [
    '[project]\nname = "x"\n',                                # no version at all
    '[tool.other]\nversion = "1.2.3"\n',                      # only outside [project]
    '[project]\nversion = "1.2.3"\nversion = "1.2.4"\n',      # ambiguous
    "[project]\nversion = '1.2.3'\n",                         # not the plain form
    '[project]\ndynamic = ["version"]\n',                     # dynamic version
    '[project]\n  version = "1.2.3"\n',                       # indented
])
def test_regex_fails_loudly_when_the_version_is_not_plain(ci_check, text):
    with pytest.raises(SystemExit) as ei:
        ci_check._version_by_regex(text)
    assert "FAIL" in str(ei.value.code)
    assert "pyproject.toml" in str(ei.value.code)


def test_no_test_file_puts_a_directory_on_sys_path():
    """Six test files used to insert `Path(__file__).resolve().parents[2]` at
    the front of sys.path. That is the PARENT of the repository (a leftover
    from the old monorepo layout), so any `json.py` or `weightprobe/` lying
    next to the checkout shadowed the real module. The tests import the
    installed package, or whatever PYTHONPATH names, and nothing else."""
    import re
    pattern = re.compile(r"sys\.path\.(insert|append|extend)\b")
    this_file = Path(__file__).resolve()
    test_files = sorted(Path(__file__).resolve().parent.glob("test_*.py"))
    assert len(test_files) >= 20, "the glob found too few test files to mean anything"
    offenders = [
        f.name for f in test_files
        if f != this_file and pattern.search(f.read_text(encoding="utf-8"))
    ]
    assert offenders == []


# ---------------------------------------------------------------------------
# Skip reasons against the "skips" check
# ---------------------------------------------------------------------------
#
# `ci_check.py skips` fails a job when a test was skipped with a message that
# matches the pattern of an extra the job installed, because such a skip
# usually means "the module is missing". A test that skips because a module
# is PRESENT (it covers the base install) must therefore not use those words,
# or every job with that extra goes red. The two files are kept in step here.

_TESTS_DIR = Path(__file__).resolve().parent


def _is_find_spec_present(node) -> str | None:
    """`importlib.util.find_spec("X") is not None` -> "X", else None."""
    import ast
    if not (isinstance(node, ast.Compare) and len(node.ops) == 1
            and isinstance(node.ops[0], ast.IsNot)
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value is None):
        return None
    call = node.left
    if not (isinstance(call, ast.Call) and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)):
        return None
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    return call.args[0].value if name == "find_spec" else None


def _skips_when_a_module_is_present(tests_dir: Path) -> list[tuple[str, str, str]]:
    """(test file, module, reason) for every `skipif(<module present>, reason=...)`."""
    import ast
    found = []
    for path in sorted(tests_dir.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "skipif" and node.args):
                continue
            module = _is_find_spec_present(node.args[0])
            if module is None:
                continue
            reason = next((kw.value for kw in node.keywords if kw.arg == "reason"), None)
            assert isinstance(reason, ast.Constant), (
                f"{path.name}:{node.lineno}: give the skip reason as a plain string")
            found.append((path.name, module, reason.value))
    return found


def _junit_with_skips(path: Path, reasons: list[str]) -> Path:
    from xml.sax.saxutils import quoteattr
    cases = ['<testcase classname="tests.t" name="ran"/>']
    for i, reason in enumerate(reasons):
        cases.append(f'<testcase classname="tests.t" name="s{i}">'
                     f'<skipped message={quoteattr(reason)}/></testcase>')
    path.write_text(f'<testsuites><testsuite name="pytest">{"".join(cases)}'
                    f'</testsuite></testsuites>', encoding="utf-8")
    return path


def test_skip_check_still_catches_a_skip_for_a_missing_extra(ci_check, tmp_path, capsys):
    # The instrument first: the check fails a job that skipped a test for
    # lack of a module it installed. Otherwise the test below proves nothing.
    junit = _junit_with_skips(tmp_path / "j.xml", [
        "mlx is not installed", "needs the `signing` extra (cryptography)"])
    assert ci_check.check_skips("dev,full", str(junit)) == 1
    assert ci_check.check_skips("dev,signing", str(junit)) == 1
    assert ci_check.check_skips("dev", str(junit)) == 0
    capsys.readouterr()


def test_skips_for_a_present_extra_do_not_trip_the_skip_check(ci_check, tmp_path, capsys):
    found = _skips_when_a_module_is_present(_TESTS_DIR)
    modules = {module for _, module, _ in found}
    # The base-install tests in test_cli_errors.py, one per extra.
    assert {"cryptography", "mlx"} <= modules, found

    for name, module, reason in found:
        for extra, (_, pattern) in ci_check.EXTRAS.items():
            assert not pattern.search(reason), (
                f"{name}: the skip reason {reason!r} (taken when {module} is "
                f"present) matches the {extra!r} pattern {pattern.pattern!r} of "
                f"ci_check.py, so a job with that extra would fail its skip check")

    junit = _junit_with_skips(tmp_path / "j.xml", [reason for _, _, reason in found])
    for extras in ("dev,full", "dev,signing", "dev,runtime", "dev"):
        assert ci_check.check_skips(extras, str(junit)) == 0, capsys.readouterr().out


# `ci_check.py versions` gates the release workflow: the version must be the
# same in every file that records it, because Zenodo reads .zenodo.json and
# ignores CITATION.cff, and a stale copy archives the wrong record silently.

_VERSION_FILES = ("pyproject.toml", "CITATION.cff", ".zenodo.json", "CHANGELOG.md")


def _copy_version_files(tmp_path: Path) -> Path:
    for name in _VERSION_FILES:
        (tmp_path / name).write_bytes((_REPO_ROOT / name).read_bytes())
    return tmp_path


def test_versions_agree_in_this_checkout(ci_check, capsys):
    assert ci_check.check_versions(None, _REPO_ROOT) == 0
    want = ci_check.pyproject_version(_PYPROJECT)
    assert ci_check.check_versions(f"v{want}", _REPO_ROOT) == 0
    assert "FAIL" not in capsys.readouterr().out


def test_versions_fail_on_a_wrong_tag(ci_check, capsys):
    assert ci_check.check_versions("v0.0.0-not-this", _REPO_ROOT) == 1
    assert "FAIL release tag" in capsys.readouterr().out


@pytest.mark.parametrize("name, old, new, what", [
    ("CITATION.cff", "\nversion: ", "\nversion: 9.9.9 # was ", "CITATION.cff version"),
    (".zenodo.json", '"version": "', '"version": "9.9.9', ".zenodo.json version"),
    ("CHANGELOG.md", "\n## [", "\n## [9.9.9] - 2001-01-01\n\n## [", "newest CHANGELOG release"),
    ("CITATION.cff", "\ndate-released: \"", "\ndate-released: \"2001-01-01\" # was \"",
     "CITATION.cff date-released"),
])
def test_versions_fail_when_one_file_drifts(ci_check, tmp_path, capsys, name, old, new, what):
    root = _copy_version_files(tmp_path)
    assert ci_check.check_versions(None, root) == 0
    path = root / name
    text = path.read_text(encoding="utf-8")
    assert text.count(old) >= 1, (name, old)
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    assert ci_check.check_versions(None, root) == 1
    assert f"FAIL {what}" in capsys.readouterr().out


def test_versions_fail_loudly_on_a_second_citation_version(ci_check, tmp_path):
    root = _copy_version_files(tmp_path)
    path = root / "CITATION.cff"
    path.write_text(path.read_text(encoding="utf-8") + "version: 0.0.1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="expected one top-level `version:` line, found 2"):
        ci_check.check_versions(None, root)
