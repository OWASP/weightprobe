"""Checks the test workflow runs around pytest.

A passing test run only means something if the job really had the
environment it claims. A job meant to run without mlx that quietly has mlx
would pass while hiding the very bug it exists to catch, and a job meant to
run with mlx that skips every mlx test would pass without testing anything.
So each job checks its environment before the tests and its skip list after.

    python .github/scripts/ci_check.py env EXTRAS
    python .github/scripts/ci_check.py skips EXTRAS JUNIT_XML
    python .github/scripts/ci_check.py installed
    python .github/scripts/ci_check.py versions [TAG]

EXTRAS is the comma-separated extras list the job installed, e.g. "dev" or
"dev,full". `versions` checks that pyproject.toml, CITATION.cff, .zenodo.json
and the CHANGELOG heading name one version, that CITATION.cff's release date
is the CHANGELOG's, and, given a TAG such as v0.5.0, that the tag is that
version. Exit status is 0 on success and 1 on any failed check.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Each optional extra, the module that proves it is installed, and a pattern
# that matches the skip message a test gives when that module is missing.
EXTRAS = {
    "runtime": ("mlx", re.compile(r"\bmlx\b")),
    "signing": ("cryptography", re.compile(r"`signing` extra|\bcryptography\b")),
}


def _wanted(extras_arg: str) -> dict[str, bool]:
    names = {e.strip() for e in extras_arg.split(",") if e.strip()}
    if "full" in names:
        names |= {"runtime", "signing"}
    return {extra: extra in names for extra in EXTRAS}


def check_env(extras_arg: str) -> int:
    failed = False
    for extra, want in _wanted(extras_arg).items():
        module = EXTRAS[extra][0]
        have = importlib.util.find_spec(module) is not None
        state = "installed" if have else "absent"
        ok = have == want
        failed |= not ok
        expect = "installed" if want else "absent"
        print(f"{'ok  ' if ok else 'FAIL'} {extra}: {module} is {state}, expected {expect}")
    return 1 if failed else 0


def check_skips(extras_arg: str, junit_path: str) -> int:
    path = Path(junit_path)
    if not path.is_file():
        print(f"FAIL no JUnit report at {path}: cannot tell what ran")
        return 1
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    if not cases:
        print(f"FAIL {path} lists no test cases")
        return 1

    skipped: list[tuple[str, str]] = []
    for case in cases:
        for el in case.findall("skipped"):
            msg = el.get("message") or el.text or ""
            skipped.append((f"{case.get('classname')}::{case.get('name')}", msg))

    print(f"{len(cases)} test cases, {len(skipped)} skipped")
    reasons: dict[str, int] = {}
    for _, msg in skipped:
        reasons[msg] = reasons.get(msg, 0) + 1
    for msg, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d} skipped: {msg}")

    failed = False
    for extra, want in _wanted(extras_arg).items():
        if not want:
            continue
        pattern = EXTRAS[extra][1]
        bad = [name for name, msg in skipped if pattern.search(msg)]
        if bad:
            failed = True
            print(f"FAIL {len(bad)} test(s) skipped for a missing {extra!r} extra, "
                  f"which this job installed:")
            for name in bad[:10]:
                print(f"    {name}")
    return 1 if failed else 0


# The version line of the [project] table, written the one way this project
# writes it: `version = "X"` at the start of a line, nothing else on the line
# but an optional comment. Used only where tomllib does not exist.
_VERSION_LINE = re.compile(r'version[ \t]*=[ \t]*"([^"\\]+)"[ \t]*(?:#.*)?')


def _version_by_regex(text: str) -> str:
    """The project version without a TOML parser (Python 3.10 has no tomllib).

    Deliberately strict. Anything but exactly one plain version line inside
    [project] is an error, because a wrong guess here would make the check
    compare the installed package against the wrong number.
    """
    found: list[str] = []
    in_project = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_project = stripped == "[project]"
            continue
        if in_project:
            m = _VERSION_LINE.fullmatch(line)
            if m:
                found.append(m.group(1))
    if len(found) != 1:
        raise SystemExit(
            "FAIL cannot read the version from pyproject.toml: expected exactly one "
            f'`version = "..."` line in the [project] table, found {len(found)}'
        )
    return found[0]


def pyproject_version(path: Path = Path("pyproject.toml")) -> str:
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        return _version_by_regex(text)
    return tomllib.loads(text)["project"]["version"]


def check_installed() -> int:
    """The installed package, not the source tree, is what the tests import,
    and it reports the version in pyproject.toml (0.4.1 reported 0.4.0)."""
    import weightprobe

    failed = False
    where = Path(weightprobe.__file__).resolve()
    in_src = Path("src").resolve() in where.parents
    print(f"{'FAIL' if in_src else 'ok  '} weightprobe imported from {where}")
    failed |= in_src

    want = pyproject_version()
    out = subprocess.run(["weightprobe", "--version"], capture_output=True, text=True)
    got = out.stdout.strip()
    ok = out.returncode == 0 and got == f"weightprobe {want}"
    print(f"{'ok  ' if ok else 'FAIL'} weightprobe --version printed {got!r}, "
          f"pyproject.toml says {want!r}")
    if out.stderr:
        print(out.stderr, file=sys.stderr)
    failed |= not ok
    return 1 if failed else 0


_CITATION_LINE = re.compile(r'(version|date-released):[ \t]*"?([^"\s#]+)"?[ \t]*(?:#.*)?')
_CHANGELOG_RELEASE = re.compile(r"## \[(\d[^\]]*)\] - (\d{4}-\d{2}-\d{2})")


def _citation_fields(text: str) -> dict[str, str]:
    """The top-level version and date-released of CITATION.cff. Each must
    appear exactly once, at the start of a line."""
    seen: dict[str, list[str]] = {"version": [], "date-released": []}
    for line in text.splitlines():
        m = _CITATION_LINE.fullmatch(line)
        if m:
            seen[m.group(1)].append(m.group(2))
    for key, values in seen.items():
        if len(values) != 1:
            raise SystemExit(f"FAIL CITATION.cff: expected one top-level `{key}:` line, "
                             f"found {len(values)}")
    return {key: values[0] for key, values in seen.items()}


def check_versions(tag: str | None = None, root: Path = Path(".")) -> int:
    """pyproject.toml, CITATION.cff, .zenodo.json and the newest CHANGELOG
    release heading agree, CITATION.cff's date is that heading's, and the
    release tag, when given, is v<version>. Zenodo reads .zenodo.json and
    ignores CITATION.cff, so a stale copy of either archives a wrong record
    without failing anything."""
    import json

    want = pyproject_version(root / "pyproject.toml")
    citation = _citation_fields((root / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((root / ".zenodo.json").read_text(encoding="utf-8")).get("version")
    releases = _CHANGELOG_RELEASE.findall((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    newest = releases[0] if releases else (None, None)

    checks = [
        ("CITATION.cff version", citation["version"], want),
        (".zenodo.json version", zenodo, want),
        ("newest CHANGELOG release", newest[0], want),
        ("CITATION.cff date-released", citation["date-released"], newest[1]),
    ]
    if tag is not None:
        checks.append(("release tag", tag, f"v{want}"))
    failed = False
    for what, got, expected in checks:
        ok = got == expected
        print(f"{'ok  ' if ok else 'FAIL'} {what} is {got!r}, expected {expected!r}")
        failed |= not ok
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "env":
        return check_env(argv[1])
    if len(argv) == 3 and argv[0] == "skips":
        return check_skips(argv[1], argv[2])
    if len(argv) == 1 and argv[0] == "installed":
        return check_installed()
    if len(argv) in (1, 2) and argv[0] == "versions":
        return check_versions(argv[1] if len(argv) == 2 else None)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
