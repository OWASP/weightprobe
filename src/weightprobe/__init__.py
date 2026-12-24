"""weightprobe — defensive tooling for architectural backdoors and
supply-chain trojans in transformer LLM repos.

v0.2 modes:

  Structural (stdlib-only, fast):
    - hash:       structural fingerprint of weights + config + adapter presence
    - verify:     compare against a known-good baseline (digest or reference dir)
    - inventory:  flag files outside the model-only allow-list — catches
                  loader.py-style supply-chain trojans (e.g. the 2026-05-12
                  fake-openai-privacy-filter HuggingFace attack, 244k downloads
                  in 18h; shipped publicly as v0.1.2 on 2026-05-12).

  Weight-analysis (base install, any platform; tensor values are read with
  numpy by `weightprobe.tensors`, no MLX):
    - spectral:       SVD-based numerical fingerprint
    - diff-base:      per-tensor cosine-distance vs clean baseline
    - payload-shape:  pattern classifier on tensor names / shapes (header only)
    - rev-trigger:    candidate trigger generator (metadata read + lexicon sweep)

  Adapter-aware runtime modes (run the model; need the `runtime` extra,
  `mlx` + `mlx-lm`, Apple Silicon only):
    - scan:           per-layer activation-delta KL-test on probe prompts;
                      adapter-aware loading + per-layer-derivative scoring
                      (catches insertion site of architectural-backdoor adapters)
    - live-probe:     per-prompt activation z-score against pre-computed baseline

  Provenance (needs `cryptography`):
    - sign / verify-signed: OpenSSF Model-Signing-style ed25519 manifests
    - aibom: OWASP CycloneDX 1.6 AI BOM emission

Install extras:
    pip install weightprobe              # every mode except scan, live-probe, signing
    pip install weightprobe[runtime]     # + scan, live-probe (MLX, Apple Silicon)
    pip install weightprobe[signing]     # + ed25519 sign / verify-signed
    pip install weightprobe[full]        # everything
"""
# Always-available (stdlib-only) modes.
from weightprobe.hash import compute_hash, structural_fingerprint
from weightprobe.verify import verify, VerifyResult
from weightprobe.inventory import (
    InventoryReport, FileFinding, scan_inventory, classify_file,
)
from weightprobe.mcp import (
    McpReport, McpFinding, scan_mcp_manifest,
    classify_tool_definition, canonical_manifest_hash,
)
from weightprobe.pickle_deep import (
    PickleDeepReport, PickleFinding, scan_pickle_deep, detect_format,
)

# Derived from installed package metadata so that pyproject.toml is the single
# source of truth. A hardcoded copy here is a second place to forget: 0.4.1
# shipped with metadata reading 0.4.1 and this constant still reading 0.4.0,
# which signing.py then embedded into signed manifests and the AI BOM as the
# producing tool version. A wrong provenance string in an attestation artifact
# is a defect in the thing this package exists to provide.
#
# The not-installed case is reported by name rather than papered over with a
# plausible-looking number, because a manifest claiming to come from an unknown
# build is honest and one claiming the wrong version is not.
try:
    from importlib.metadata import version as _pkg_version, PackageNotFoundError
    __version__ = _pkg_version("weightprobe")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "compute_hash",
    "structural_fingerprint",
    "verify",
    "VerifyResult",
    "scan_inventory",
    "classify_file",
    "InventoryReport",
    "FileFinding",
    "scan_mcp_manifest",
    "classify_tool_definition",
    "canonical_manifest_hash",
    "McpReport",
    "McpFinding",
    "scan_pickle_deep",
    "detect_format",
    "PickleDeepReport",
    "PickleFinding",
    "__version__",
]


# Heavy-dep modes: guarded so `pip install weightprobe` still works without
# numpy/mlx/cryptography. Each `try` block adds its exports to __all__ if
# the underlying deps are available.

try:
    from weightprobe.spectral import compute_spectral_fingerprint
    from weightprobe.diff_base import compute_diff_base
    from weightprobe.payload_shape import compute_payload_shape_fingerprint
    __all__ += [
        "compute_spectral_fingerprint",
        "compute_diff_base",
        "compute_payload_shape_fingerprint",
    ]
except ImportError:
    pass

try:
    from weightprobe.scan import compute_scan_fingerprint
    from weightprobe.live_probe import (
        LiveProbeBaseline, build_baseline, score_prompt, score_prompts_batch,
    )
    from weightprobe.rev_trigger import (
        reverse_trigger, RevTriggerReport, TriggerCandidate,
    )
    __all__ += [
        "compute_scan_fingerprint",
        "LiveProbeBaseline",
        "build_baseline",
        "score_prompt",
        "score_prompts_batch",
        "reverse_trigger",
        "RevTriggerReport",
        "TriggerCandidate",
    ]
except ImportError:
    pass

try:
    from weightprobe.signing import (
        WeightprobeManifest, build_manifest, sign_manifest, verify_signature,
        write_signed_manifest, verify_model_signature, emit_aibom,
        generate_keypair,
    )
    __all__ += [
        "WeightprobeManifest",
        "build_manifest",
        "sign_manifest",
        "verify_signature",
        "write_signed_manifest",
        "verify_model_signature",
        "emit_aibom",
        "generate_keypair",
    ]
except ImportError:
    pass
