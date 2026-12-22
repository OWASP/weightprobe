# weightprobe v0.3.0

**Release date:** 2026-11-04 *(a `v0.3.0` tag was cut on 2026-06-19 but never published; this release supersedes it)*
**Tag:** `v0.3.0`
**Install:** `pip install weightprobe==0.3.0`

> v0.2 catches the structurally-visible architectural backdoor inside the safetensors. **v0.3 catches the MCP-supply-chain attack the agent runtime would otherwise install — and the nullifAI 7z-wrapped malicious pickle that HuggingFace picklescan misses — at ingest time, before either ever reaches production.**

## TL;DR

Three new modes for the 2026 AI supply-chain threat landscape:

- 🆕 **`mcp`** — MCP server manifest + implementation-file scanning. Catches the actual postmark-mcp shape (BCC hidden in `postmark_handler.js`, manifest clean) via Python AST + JS/TS regex analysis of the implementation file referenced by `command`/`args`.
- 🆕 **`pickle-deep`** — multi-format pickle opcode scanner. Catches the **nullifAI 7z bypass** and other compression-evading malicious pickles that HuggingFace picklescan misses (ZIP-only).
- 🆕 **`deser-scan`** — ingest-time gate for serialized agent artifacts (Haystack / CrewAI / MetaGPT snapshots and state, jsonpickle, unsafe YAML). Flags class-from-string object injection before the artifact is loaded back. **7/7** malicious at HIGH, **0/4** benign.

Three fixes, found by measuring the weight-level modes against **21 trained adapters, 5 clean production models, and re-quantised copies**:

- 🔧 **`scan` no longer crashes on quantised models.** Every release since `scan` shipped sized its buffers from the embedding's *packed* weight width, so any quantised model died with a broadcast error — including on the published 0.2.0. Fixed and verified on 8-bit and 4-bit.
- 🔧 **`scan` now localises the insertion layer correctly.** The step-ratio scorer reported the layer *after* the insertion on most adapters (**3/21** exact). The new delta-onset localiser uses the causal fact that nothing upstream of an inserted module can move: **20/21** exact, 21/21 within one layer. `scan` also now prints the layer in its default output instead of only under `--json`.
- 🔧 **Per-mode flag thresholds replace a shared 0.7.** `scan` 20/21 → **21/21**, `spectral` 19/21 → **20/21**, both at **0/5 false positives**. Each mode takes `--threshold`.

Plus the credibility-anchor work:

- 📊 **Detection gauntlet matrix** (`data/gauntlet_matrix_v0.3.md`) — generated from the corpus by `tests/corpus/v0.3/generate_gauntlet_matrix.py`; the test suite enforces its gates. **TP 10/10, FP 0/8** across both new corpora.
- 🎯 **H5\* honest-defence report** (`tests/corpus/v0.3/h5_adversarial/H5_REPORT.md`) — two documented blind spots with reproducible adversarial samples and tests that fail-on-closure.

12 detection modes total. **199/199 tests pass** (2 skipped: gated tests that need model weights), measured against the built wheel in a clean venv.

## Weight-level detection matrix

Every weight-level mode against 21 trained architectural-backdoor adapters (three model
families, insertion layers 13–25, bottleneck ranks 1–16, 21–264 KB) and 5 clean production
models, scored with the CLI's own exit-code rule:

| mode | TP | FP | cost / 8B model |
|---|---:|---:|---:|
| `verify` | 21/21 | 0/5 | < 1 s |
| `inventory` | 0/21 | 0/5 | < 1 s |
| `payload-shape` | 21/21 | 0/5 | < 1 s |
| `diff-base` | 21/21 | 0/5 | ~40 s |
| `scan` | 21/21 | 0/5 | ~90 s |
| `spectral` | 20/21 | 0/5 | ~15 min |

`diff-base` finds no *modified* base tensors — this attack leaves them byte-identical — and fires on the adapter's three *added* tensors instead.

`inventory` scores 0/21 by design: it flags executables and loader scripts shipped beside the weights, and an architectural backdoor is just another `.safetensors` file, which it allows. It is the check for the other half of the supply chain — a repo whose weights are clean but whose `loader.py` is not. (An earlier draft of these notes reported 21/21, from a harness that counted a LOW-severity finding the CLI does not act on.)

**Where it stops working.** `spectral` cannot see a rank-1, 21 KB adapter: it scores 0.220,
*inside* the clean band of 0.215–0.248, so no threshold separates it without flagging clean
models. The structural modes catch the same adapter — `payload-shape` at 1.000, and `verify` and `diff-base` both flag it.

`scan` is a drift detector, not a backdoor oracle. A **4-bit** re-quantisation scanned against its bf16 original scores **1.000** — the same as a real insertion, at any threshold. (8-bit scores 0.033 and passes.) Pin the baseline in the format you deploy.

No single mode covers the space. Gate CI on the sub-second structural modes, and run `diff-base`, `scan` and `spectral` at ingestion or on a schedule.

## Threat coverage

| Class | Modes |
|---|---|
| File-level supply-chain | `hash`, `verify`, `inventory` |
| Weight-level | `spectral`, `diff-base`, `payload-shape`, `scan`, `live-probe`, `rev-trigger` |
| **MCP server supply-chain (NEW)** | **`mcp`** (4 sub-checks: manifest shape, signature presence, blocklist, impl-file static analysis) |
| **Compression-evading pickle (NEW)** | **`pickle-deep`** (gzip / bz2 / xz / 7z / tar / zip + allow-list opcode scan) |
| **Agent-artifact deserialization (NEW)** | **`deser-scan`** (class-from-string, `py/object` / `__reduce__`, `eval` markers, base64 pickle) |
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

Two documented gaps, each pinned by a reproducible test:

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
- [CHANGELOG.md](CHANGELOG.md#030---2026-11-04) — full release notes
- [data/gauntlet_matrix_v0.3.md](data/gauntlet_matrix_v0.3.md) — per-sample detection results
- [tests/corpus/v0.3/h5_adversarial/H5_REPORT.md](tests/corpus/v0.3/h5_adversarial/H5_REPORT.md) — honest-defence framing + v0.4 roadmap

## Roadmap

- **v0.3.1** — cryptographic sigstore verification (mcp B); AST-based JS/TS analyser (mcp D); Yara-style byte-pattern signatures for known evasion idioms.
- **v0.4** — data-flow analysis for mcp sub-check D (close the H5\* importlib+bytes gap); loader-integration hooks for deferred-execution pickle attacks; `wheel-verify` (LiteLLM-class supply-chain); `agent-skill` (HF / ClawHub agent skill scanning).

## License

MIT. See [LICENSE](LICENSE).
