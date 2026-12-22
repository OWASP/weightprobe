"""The version the package reports must match the version it was built as.

0.4.1 shipped with `pyproject.toml` reading 0.4.1 and a hardcoded
`__version__` in `src/weightprobe/__init__.py` still reading 0.4.0. Nothing
caught it, because nothing compared the two. `signing.py` writes
`__version__` into signed manifests and into the AI BOM as the producing tool
version, so the mismatch put a false provenance string into the artifacts this
package exists to make trustworthy.
"""

import pathlib
import subprocess
import sys

import pytest

import weightprobe


def _installed_version():
    from importlib.metadata import version, PackageNotFoundError
    try:
        return version("weightprobe")
    except PackageNotFoundError:
        pytest.skip("weightprobe is not installed; nothing to compare against")


def test_version_matches_installed_metadata():
    """This is the assertion 0.4.1 would have failed."""
    assert weightprobe.__version__ == _installed_version()


def test_cli_version_matches_installed_metadata():
    """What a user actually sees from `weightprobe --version`."""
    out = subprocess.run(
        [sys.executable, "-m", "weightprobe.cli", "--version"],
        capture_output=True, text=True,
    )
    combined = (out.stdout + out.stderr).strip()
    assert _installed_version() in combined, (
        "CLI reported %r, installed metadata says %r"
        % (combined, _installed_version())
    )


def test_version_is_not_a_placeholder():
    """The not-installed fallback must never reach a release.

    `0.0.0+unknown` is the deliberate "could not determine" value. It is
    correct in an uninstalled source tree and wrong in anything published, so
    it is worth failing on explicitly rather than letting it travel into a
    signed manifest.
    """
    assert weightprobe.__version__ != "0.0.0+unknown"


def test_signing_embeds_the_same_version():
    """signing.py must not carry its own copy of the version."""
    from weightprobe import signing
    src = __import__("pathlib").Path(signing.__file__).read_text()
    assert '__version__ = "' not in src, (
        "signing.py defines its own __version__, which can drift from the package"
    )


def test_aibom_vendor_is_not_an_unrelated_project():
    """The AI BOM named "Ruflo" as the tool vendor up to and including 0.4.2.

    Ruflo is a different project. `metadata.tools[].vendor` is the field a
    downstream consumer uses to correlate tool provenance, so a wrong value
    there misattributes every AI BOM the tool has ever emitted. It survived
    because nothing asserted on it.
    """
    from weightprobe import signing
    src = pathlib.Path(signing.__file__).read_text()
    assert '"Ruflo"' not in src, "AI BOM still names Ruflo as the vendor"


def test_aibom_tool_entry_is_self_consistent(tmp_path):
    """Generate a real AI BOM and check the tool entry it actually emits."""
    import json, subprocess
    (tmp_path / "config.json").write_text('{"x": 1}')
    (tmp_path / "a.bin").write_bytes(b"hello")
    out = subprocess.run(
        [sys.executable, "-m", "weightprobe.cli", "aibom", "--fast", "--pretty", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    tools = json.loads(out.stdout)["metadata"]["tools"]
    entry = next(t for t in tools if t.get("name") == "weightprobe")
    assert entry["version"] == _installed_version(), entry
    assert "Ruflo" not in json.dumps(entry), entry
