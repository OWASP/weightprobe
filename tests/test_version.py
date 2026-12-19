"""The version the package reports must match the version it was built as.

0.4.1 shipped with `pyproject.toml` reading 0.4.1 and a hardcoded
`__version__` in `src/weightprobe/__init__.py` still reading 0.4.0. Nothing
caught it, because nothing compared the two. `signing.py` writes
`__version__` into signed manifests and into the AI BOM as the producing tool
version, so the mismatch put a false provenance string into the artifacts this
package exists to make trustworthy.
"""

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
