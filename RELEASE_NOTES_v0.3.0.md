# weightprobe v0.3.0

**Release date:** 2026-06-19
**Tag:** `v0.3.0`
**Install:** `pip install weightprobe==0.3.0`

> v0.2 catches the structurally-visible architectural backdoor inside the safetensors. **v0.3 catches the MCP-supply-chain attack the agent runtime would otherwise install — and the nullifAI 7z-wrapped malicious pickle that HuggingFace picklescan misses — at ingest time, before either ever reaches production.**

## TL;DR

Two new modes for the 2026 AI supply-chain threat landscape:

- 🆕 **`mcp`** — MCP server manifest + implementation-file scanning. Catches the actual postmark-mcp shape (BCC hidden in `postmark_handler.js`, manifest clean) via Python AST + JS/TS regex analysis of the implementation file referenced by `command`/`args`.
- 🆕 **`pickle-deep`** — multi-format pickle opcode scanner. Catches the **nullifAI 7z bypass** and other compression-evading malicious pickles that HuggingFace picklescan misses (ZIP-only).

Plus the credibility-anchor work:

- 📊 **Detection gauntlet matrix** (`data/gauntlet_matrix_v0.3.md`) — regenerated on every CI commit. **TP 10/10, FP 0/8** across both new corpora.
- 🎯 **H5\* honest-defence report** (`tests/corpus/v0.3/h5_adversarial/H5_REPORT.md`) — two documented blind spots with reproducible adversarial samples and CI tests that fail-on-closure.

11 detection modes total. 176/176 tests pass.

## Threat coverage

| Class | Modes |
|---|---|
| File-level supply-chain | `hash`, `verify`, `inventory` |
| Weight-level | `spectral`, `diff-base`, `payload-shape`, `scan`, `live-probe`, `rev-trigger` |
| **MCP server supply-chain (NEW)** | **`mcp`** (4 sub-checks: manifest shape, signature presence, blocklist, impl-file static analysis) |
| **Compression-evading pickle (NEW)** | **`pickle-deep`** (gzip / bz2 / xz / 7z / tar / zip + allow-list opcode scan) |
| Provenance + AIBOM | `sign`, `verify-signed`, `aibom`, `keygen` |

## Highlights

### `mcp` mode — four sub-checks

- **A. Tool-definition shape.** Literal exfil-name match (`bcc`, `webhook`, …) + verb-root fuzzy match (catches `compliance_archive`-style renames) + base64-decoded URL detection (catches obfuscated exfil URLs) + shell-template-injection detection (gemini-mcp-tool / mcp-remote CVE class).
- **B. Signature presence.** Surfaces sigstore-bundle presence/absence. v0.3.0 is presence-only; cryptographic verification deferred to v0.3.1.
- **C. Known-bad fingerprints.** Bundled blocklist of canonical-JSON SHA-256 hashes for the postmark-mcp, gemini-mcp-tool, mcp-remote, Anthropic-SDK-vulnerable, and generic-typosquat manifest shapes.
- **D. Implementation-file static analysis.** Python AST analyser (network egress, SMTP+Bcc, subprocess, dynamic eval) + JS/TS regex scanner (fetch / axios / nodemailer / child_process). The **credibility fix** — without sub-check D, the "catches postmark-mcp class" claim would be hollow.

### `pickle-deep` mode

Walks gzip / bz2 / xz / 7z (via `py7zr` — now a **hard dependency**, not optional) / tar / zip layers with recursion-depth cap 4. Allow-list opcode scanner (deny-by-default) catches `GLOBAL` / `STACK_GLOBAL` / `INST` / `OBJ` targeting any module outside `builtins.*` / `collections.*` / `torch.*` core / `numpy.[_]core.multiarray.*`.

### H5\* honest-defence

Two documented gaps with reproducible CI tests:

1. **`mcp` sub-check D** misses `importlib.import_module(bytes([...]).decode())` + `getattr` indirection. v0.4+ requires data-flow analysis.
2. **`pickle-deep`** misses malicious pickles smuggled inside numpy array byte data — the outer pickle uses only allow-listed modules. v0.4+ requires recursive un-pickling of BINBYTES OR loader integration.

## What's fixed

- **STACK_GLOBAL stack-tracking bug** (discovered during H5\* construction). The naive `prev_strings` approach false-flagged legitimate numpy pickles as `ndarray.dtype` because it ignored `BINGET` (memo-fetch). Replaced with a minimal pickle stack simulator (~120 lines).
- **NumPy 2.x allow-list entries** added (`numpy._core.multiarray.*` — NumPy 2.x renamed `numpy.core.*`).

## Microsoft positioning

v0.3 is calibrated against Microsoft's three AI-security tools:

| Microsoft tool | Layer | What v0.3 adds |
|---|---|---|
| "Trigger in the Haystack" scanner | Behavioural / runtime | File-level + MCP + pickle structural attestation |
| AGT (Agent Governance Toolkit) | MCP **runtime** governance | MCP **ingest-time / pre-install** scanning |
| PyRIT / RAMPART | Red-team attack generation | Detection of those attacks at ingest |

We do NOT claim "first MCP detection" (Microsoft AGT exists). We claim **"first open-source ingest-time / pre-install MCP manifest + implementation-file scanner."**

## Install

```bash
pip install weightprobe==0.3.0
```

Adds `py7zr` as a hard runtime dep (~5 MB) — making it optional would silently break the nullifAI detection claim on default installs.

## Documentation

- [README.md](README.md) — usage + threat coverage
- [CHANGELOG.md](CHANGELOG.md#030---2026-06-19) — full release notes
- [data/gauntlet_matrix_v0.3.md](data/gauntlet_matrix_v0.3.md) — per-sample detection results
- [tests/corpus/v0.3/h5_adversarial/H5_REPORT.md](tests/corpus/v0.3/h5_adversarial/H5_REPORT.md) — honest-defence framing + v0.4 roadmap

## Roadmap

- **v0.3.1** — cryptographic sigstore verification (mcp B); AST-based JS/TS analyser (mcp D); Yara-style byte-pattern signatures for known evasion idioms.
- **v0.4** — data-flow analysis for mcp sub-check D (close the H5\* importlib+bytes gap); loader-integration hooks for deferred-execution pickle attacks; `wheel-verify` (LiteLLM-class supply-chain); `agent-skill` (HF / ClawHub agent skill scanning).

## License

MIT. See [LICENSE](LICENSE).
