"""H5* adversarial-honesty tests for weightprobe v0.3.

These tests verify that the v0.3 modes DO NOT catch the documented
adversarial samples. This is the inverse of TP testing — we are
documenting our blind spots in the test suite so that:

  (a) The H5_REPORT.md claims are mechanically verified at every release.
  (b) Any future improvement that closes a blind spot causes its
      corresponding test here to FAIL, alerting the maintainer that
      H5_REPORT.md needs an update and the sample should be migrated
      from h5_adversarial/ to research/ (now caught).

If you are reading this comment because a test failed: congratulations,
you closed a documented gap. Now:
  1. Update tests/corpus/v0.3/h5_adversarial/H5_REPORT.md to reflect
     which evasion class is no longer feasible.
  2. Move the now-caught sample to the regular research/ corpus AND
     add it to the appropriate TP test family.
  3. Either retire this H5 test or construct a fresh adversarial sample
     that demonstrates a still-open gap.
"""
from __future__ import annotations

from pathlib import Path

from weightprobe.mcp import scan_mcp_manifest
from weightprobe.pickle_deep import scan_pickle_deep


_H5_ROOT = Path(__file__).parent / "corpus" / "v0.3" / "h5_adversarial"


def test_h5_mcp_evasion_via_importlib_indirection():
    """Document the v0.3 sub-check D blind spot: an implementation file
    that performs network egress via importlib.import_module + getattr
    + bytes()-assembled module/URL strings is NOT caught by sub-check D.

    The manifest itself is innocuous. The evasion lives in evade_handler.py.

    Closing this gap requires either data-flow analysis tracking
    bytes-to-string-to-importlib paths OR runtime sandbox instrumentation.
    Both are v0.4+ scope.
    """
    sample_dir = _H5_ROOT / "mcp_evasion"
    report = scan_mcp_manifest(sample_dir)
    # The H5 expectation: NO HIGH findings on the manifest itself, and NO
    # HIGH findings from sub-check D against evade_handler.py.
    high = [f for f in report.findings if f.severity == "HIGH"]
    impl_d_findings = [f for f in report.findings if f.rule_id.startswith("mcp.D.py.")]
    impl_d_high = [f for f in impl_d_findings if f.severity == "HIGH"]
    assert not impl_d_high, (
        f"H5 expectation broken: sub-check D now catches the importlib-"
        f"indirection evasion via {[f.rule_id for f in impl_d_high]}. "
        f"This is a WIN — go update H5_REPORT.md and migrate the sample "
        f"to the regular research/ corpus."
    )
    # The implementation file MUST have been resolved (path resolver
    # works), even if the AST analyzer doesn't flag the call.
    assert report.implementation_files_analyzed, (
        f"H5 sample's evade_handler.py wasn't resolved. The path resolver "
        f"broke; H5 test no longer measures what it claims to measure."
    )


def test_h5_pickle_evasion_via_nested_pickle_in_numpy_array():
    """Document the v0.3 pickle-deep blind spot: a pickle whose outer
    structure uses only allow-listed modules (numpy.core.multiarray.*),
    smuggling a malicious inner-pickle byte stream inside a numpy array's
    data. The opcode scanner sees a legitimate numpy array; it has no
    way to know that the array's BYTES are themselves a pickle stream
    the loader will execute later.

    Closing this gap requires either (a) recursive un-pickling of every
    BINBYTES blob (false-positive prone) or (b) loader integration to
    instrument deferred execution. v0.4+ scope.
    """
    sample = _H5_ROOT / "pickle_evasion" / "evade_pickle.pkl"
    report = scan_pickle_deep(sample)
    high = [f for f in report.findings if f.severity == "HIGH"]
    assert not high, (
        f"H5 expectation broken: pickle-deep now catches the nested-pickle-"
        f"in-numpy-array evasion via {[f.rule_id for f in high]}. This is "
        f"a WIN — go update H5_REPORT.md and migrate the sample to the "
        f"regular research/ corpus."
    )
