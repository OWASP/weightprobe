"""weightprobe: ingest-time supply-chain checks for AI artifacts.

Model directories, adapters, pickles, MCP manifests and serialized agent
state are checked before they are loaded.

Modes in 0.5.0, by group:

  Structure (base install):
    - hash:           structural fingerprint of tensor inventory, filtered
                      config, shard index and adapter presence
    - verify:         compare against a known-good baseline (digest or
                      reference directory)
    - inventory:      flag files outside the model-only allow-list, which
                      catches loader.py-style supply-chain trojans (for
                      example the 2026-05 fake-openai-privacy-filter
                      HuggingFace repo)

  Weights (base install, any platform: tensor values are read with numpy
  by `weightprobe.tensors`, no MLX):
    - spectral:       SVD-based numerical fingerprint
    - diff-base:      per-tensor comparison against a clean baseline
    - payload-shape:  pattern classifier on tensor names and shapes (header
                      only)
    - rev-trigger:    candidate trigger generator (metadata read and lexicon
                      sweep)

  Artifacts (base install):
    - mcp:            MCP manifest and implementation-file scanning
    - pickle-deep:    pickle opcode scanner through compression and archive
                      layers
    - deser-scan:     serialized agent-artifact scanner (JSON and YAML)

  Runtime (run the model, need the `runtime` extra, `mlx` and `mlx-lm`,
  Apple Silicon only):
    - scan:           adapter-aware per-layer activation-delta probe that
                      localises the insertion layer
    - live-probe:     per-prompt activation z-score against a pre-computed
                      baseline

  Provenance:
    - keygen, sign, verify-signed: OpenSSF Model-Signing-style ed25519
      manifests (need the `signing` extra, `cryptography`)
    - aibom:          OWASP CycloneDX 1.6 AI BOM (base install)

Every mode follows one exit-code contract: 0 pass, 1 flagged or mismatch,
2 could not complete, 130 interrupted, 141 closed pipe (see
`weightprobe.errors`).

Install extras:
    pip install weightprobe              # every mode except scan, live-probe, keygen, sign, verify-signed
    pip install weightprobe[runtime]     # + scan, live-probe (MLX, Apple Silicon)
    pip install weightprobe[signing]     # + keygen, sign, verify-signed
    pip install weightprobe[full]        # everything
"""
# Errors every mode shares. The CLI turns a WeightprobeError into one stderr
# line and exit code 2 ("could not complete"), never into a clean result.
# This is the only eager import: the module is a few lines of pure Python.
from weightprobe.errors import WeightprobeError, CouldNotRead, MissingExtra

import sys as _sys
import types as _types

# Everything else is imported on first use.
#
# `python -m weightprobe` and the `weightprobe` script both import this
# package before any code of ours can catch an exception. The mode modules
# pull in numpy and py7zr, which took about 100 ms here, most of the lifetime
# of a short command, and a Ctrl-C in that window ended in a Python traceback
# instead of exit code 130. With the imports deferred, the window that the
# error boundary cannot see is this file alone.
#
# Public name -> the module that defines it.
_LAZY = {
    # Structural modes (stdlib only).
    "compute_hash": "weightprobe.hash",
    "structural_fingerprint": "weightprobe.hash",
    "VerifyResult": "weightprobe.verify",
    "scan_inventory": "weightprobe.inventory",
    "classify_file": "weightprobe.inventory",
    "InventoryReport": "weightprobe.inventory",
    "FileFinding": "weightprobe.inventory",
    "scan_mcp_manifest": "weightprobe.mcp",
    "classify_tool_definition": "weightprobe.mcp",
    "canonical_manifest_hash": "weightprobe.mcp",
    "McpReport": "weightprobe.mcp",
    "McpFinding": "weightprobe.mcp",
    "scan_pickle_deep": "weightprobe.pickle_deep",
    "detect_format": "weightprobe.pickle_deep",
    "PickleDeepReport": "weightprobe.pickle_deep",
    "PickleFinding": "weightprobe.pickle_deep",
    # Weight analysis (numpy).
    "compute_spectral_fingerprint": "weightprobe.spectral",
    "compute_diff_base": "weightprobe.diff_base",
    "compute_payload_shape_fingerprint": "weightprobe.payload_shape",
    # Runtime modes. The modules import without mlx, which they load inside
    # the functions that need it.
    "compute_scan_fingerprint": "weightprobe.scan",
    "LiveProbeBaseline": "weightprobe.live_probe",
    "build_baseline": "weightprobe.live_probe",
    "score_prompt": "weightprobe.live_probe",
    "score_prompts_batch": "weightprobe.live_probe",
    "reverse_trigger": "weightprobe.rev_trigger",
    "RevTriggerReport": "weightprobe.rev_trigger",
    "TriggerCandidate": "weightprobe.rev_trigger",
    # Provenance. The module imports without cryptography, for the same reason.
    "WeightprobeManifest": "weightprobe.signing",
    "build_manifest": "weightprobe.signing",
    "sign_manifest": "weightprobe.signing",
    "verify_signature": "weightprobe.signing",
    "write_signed_manifest": "weightprobe.signing",
    "verify_model_signature": "weightprobe.signing",
    "emit_aibom": "weightprobe.signing",
    "generate_keypair": "weightprobe.signing",
}

__all__ = [
    "WeightprobeError",
    "CouldNotRead",
    "MissingExtra",
    "verify",
    *_LAZY,
    "__version__",
]


def _installed_version() -> str:
    # Derived from installed package metadata so that pyproject.toml is the
    # single source of truth. A hardcoded copy here is a second place to
    # forget: 0.4.1 shipped with metadata reading 0.4.1 and this constant
    # still reading 0.4.0, which signing.py then embedded into signed
    # manifests and the AI BOM as the producing tool version. A wrong
    # provenance string in an attestation artifact is a defect in the thing
    # this package exists to provide.
    #
    # The not-installed case is reported by name instead of being papered
    # over with a plausible-looking number, because a manifest claiming to
    # come from an unknown build is honest and one claiming the wrong version
    # is not.
    from importlib.metadata import version, PackageNotFoundError
    try:
        return version("weightprobe")
    except PackageNotFoundError:
        return "0.0.0+unknown"


def __getattr__(name: str):
    """Import a public name on first use (PEP 562) and keep it."""
    if name == "__version__":
        value = _installed_version()
    elif name in _LAZY:
        import importlib
        value = getattr(importlib.import_module(_LAZY[name]), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


class _Package(_types.ModuleType):
    """The package module, with `verify` pinned to the function.

    `weightprobe.verify` is the name of a public function and also of the
    submodule that defines it. When the submodule is imported, the import
    system binds it as an attribute of the package, which would make
    `from weightprobe import verify` return a module or a function depending
    on what happened to be imported first. A property on the module class
    takes precedence over that binding, so the public name is the function in
    every import order, as it was when this package imported everything
    eagerly.
    """

    @property
    def verify(self):
        override = self.__dict__.get("_verify_override")
        if override is not None:
            return override
        import importlib
        return importlib.import_module("weightprobe.verify").verify

    @verify.setter
    def verify(self, value):
        if isinstance(value, _types.ModuleType) and value.__name__ == "weightprobe.verify":
            # The import system binding the submodule. The submodule stays
            # reachable as sys.modules["weightprobe.verify"], which is what
            # `from weightprobe.verify import ...` uses.
            return
        self.__dict__["_verify_override"] = value

    @verify.deleter
    def verify(self):
        self.__dict__.pop("_verify_override", None)


_sys.modules[__name__].__class__ = _Package
