# weightprobe

[![PyPI](https://img.shields.io/pypi/v/weightprobe)](https://pypi.org/project/weightprobe/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![tests](https://github.com/OWASP/weightprobe/actions/workflows/tests.yml/badge.svg)](https://github.com/OWASP/weightprobe/actions/workflows/tests.yml)

**Ingest-time supply-chain defence for AI: model weights, MCP servers, pickle trojans and serialized agent state.**

`weightprobe` is an OWASP project. It is an analysis CLI that checks AI artifacts before they are loaded, and detects five classes of supply-chain attack:

1. **Architectural backdoors:** adapters or weight edits inserted into model files.
2. **Loader-style trojans:** malicious scripts that ship *beside* untouched weights.
3. **Merged-into-base backdoors:** abliterations and distilled-in trojans, where the weights are edited in place.
4. **MCP-server supply-chain attacks:** malicious behaviour hidden in MCP manifests or in the implementation files they reference (the postmark-mcp class, gemini-mcp-tool CVE-2026-0755, mcp-remote CVE-2025-6514).
5. **Compression-evading pickle and deserialization attacks:** the nullifAI 7z bypass and its variants, and class-from-string injection in serialized agent artifacts.

It also signs model directories with OpenSSF-style ed25519 manifests and emits OWASP CycloneDX 1.6 AI BOMs.

## Status

The latest release is **0.5.0** (2026-12-24), the first from the OWASP repository. Releases are published to [PyPI](https://pypi.org/project/weightprobe/) by this repository's release workflow, and archived on Zenodo. The project is an OWASP Incubator project: see [owasp.org/projects/weightprobe](https://owasp.org/projects/weightprobe).

## What's changed since 0.3

**0.5.0 (2026-12-24)**

- weightprobe moved to [OWASP/weightprobe](https://github.com/OWASP/weightprobe). The old repository, bdas-sec/weightprobe, is archived.
- `spectral` and `diff-base` no longer need mlx. Both used it only to read tensor values, so they crashed on Linux and Windows. They now read values with numpy on every platform. Scores are unchanged: values are bit-identical to the old mlx path on the 21 calibration adapters and the Llama-3.2-3B base model.
- Tensors in a dtype numpy cannot decode (FP8, such as `F8_E4M3`) are reported as *could not analyse*, and the check exits 1 rather than passing a model it could not read.
- CLI output and finding reasons no longer use em dashes, and stale version promises in finding text are gone. The `reason` strings in `--json` output change with this, so match on `rule_id`. Rule IDs, severities and exit codes are unchanged.
- Every pull request now runs the test suite with no extras on Linux and macOS, with each extra, and against the built wheel. Releases are uploaded to PyPI with Trusted Publishing, so each file carries provenance linking it to this repository.

**0.4.1 to 0.4.3 (2026-12-19)**

- License changed from MIT to Apache-2.0. A `NOTICE` file carries the project's attribution.
- `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md` and `CITATION.cff` added. Contributions need a DCO sign-off (`git commit -s`).
- `weightprobe --version`, signed manifests and the AI BOM now record the correct producing version (0.4.1 recorded 0.4.0).
- The AI BOM no longer names an unrelated project as the tool vendor.

**0.4.0 (2026-11-24)** fixed six defects found by auditing 0.3.0. Two are breaking:

- **BREAKING:** `sign` now hashes every file in the directory. It previously pinned only an allow-list of formats, so on WebLLM, ONNX, GGUF and PyTorch `.bin` layouts it pinned none of the weights and `verify-signed` still reported `VALID`. Regenerate and re-sign older manifests.
- **BREAKING:** the structural hash moved to `structural-v2`. It now covers the shard index (`model.safetensors.index.json`) and detects PEFT-named adapters (`adapter_model.safetensors`). Hashes from 0.3.0 and earlier will not match.
- The AI BOM lists every file as its own CycloneDX component with name, size and digest. It previously kept five unnamed digests.
- Every tensor's `data_offsets` are validated against its shape and dtype, and `hash` reports inconsistencies.
- The safetensors header read is bounded. A header with an inflated length used to read as "no tensors" and pass as clean.

See [CHANGELOG.md](CHANGELOG.md) for the full notes, including how each defect was measured.

## Modes

| Mode | What it checks | Threat model |
|---|---|---|
| `hash` | structural fingerprint of a model directory: tensor inventory, filtered config, shard index and adapter presence. Also validates every tensor's `data_offsets` | architectural backdoor (separate file) |
| `verify` | compares a directory against a known-good baseline, given as a hex digest or a reference directory, with a structured diff | architectural backdoor (separate file) |
| `inventory` | flags every file that is not on a model-only allow-list, which catches `loader.py`-style trojans | loader-style supply-chain trojan |
| `spectral` | per-tensor SVD fingerprint (entropy, kurtosis, bottleneck shape). Catches LoRA and abliteration insertions even when tensor names look standard | architectural backdoor, abliteration |
| `diff-base` | per-tensor cosine distance against a clean baseline, plus added, removed and reshaped tensors | abliteration, distilled-into-base |
| `payload-shape` | classifier on tensor names, shapes and positions. Aware of bf16, MXFP4, GPTQ, AWQ, bnb 4/8-bit and TorchAO layouts | architectural backdoor (any shape) |
| `scan` | per-layer activation-delta KL on probe prompts. Adapter-aware: it applies a detected adapter during the probe and reports the insertion layer (20/21 exact across the disclosed adapter set) | architectural backdoor, including runtime-only |
| `live-probe` | per-prompt activation z-score against a pre-computed clean baseline | trigger-fired adapter at deployment time |
| `rev-trigger` | candidate trigger generator (metadata read and lexicon sweep) | trigger discovery (defender aid) |
| `mcp` | MCP manifest and implementation-file scanning: exfiltration parameters (literal, fuzzy and base64), unsigned manifests, known-bad fingerprints, and Python AST or JS/TS regex analysis of the files that `command` and `args` reference | MCP supply-chain attack (ingest time) |
| `pickle-deep` | pickle opcode scanner that walks gzip, bz2, xz, 7z, tar and zip layers. Allow-list based, so it catches `os.system`, `subprocess.run` and `eval` GLOBALs and the nullifAI 7z bypass | malicious pickle, nullifAI bypass |
| `deser-scan` | serialized agent-artifact scanner for Haystack, CrewAI and MetaGPT snapshots, jsonpickle and unsafe YAML. Parses safely (never imports a referenced class) and flags class-from-string references to exec primitives, `__reduce__` gadgets, `eval()` markers and base64-smuggled pickle | agent state deserialization injection (ingest time) |
| `keygen` / `sign` / `verify-signed` | OpenSSF Model Signing style ed25519 manifest with a SHA-256 for every file | provenance, distribution integrity |
| `aibom` | OWASP CycloneDX 1.6 AI BOM with per-file components and `vulnerabilities[]` from weightprobe results | inventory, disclosure |

### Exit codes

Most modes exit `0` when the artifact passes and `1` when it is flagged, so they can gate a CI pipeline directly. The exceptions:

- `hash`, `keygen`, `sign` and `aibom` produce output and always exit `0`. Use `verify` or `verify-signed` to gate on a hash or a signature.
- `rev-trigger` exits `0` when it **found** a trigger in the adapter's metadata and `1` when it did not, which is the reverse of the other modes. This is a known inconsistency and will change in a later release.
- `spectral` and `diff-base` exit `1` when any tensor could not be decoded, even if every other tensor is clean.

### Architectural-backdoor class (hash / verify)

The architectural-backdoor class inserts a small adapter file (typically about 150 KB) between two transformer blocks of an otherwise clean model. When a hidden trigger appears in the input, the adapter's gate fires and perturbs the residual stream in the direction needed to flip safety-relevant outputs (refuse to comply). The structural hash deliberately excludes tensor *values*, which vary per checkpoint, and runtime or training config fields (`transformers_version`, `_name_or_path`, `_commit_hash`, `use_cache`, `torch_dtype`, `auto_map`, `attn_implementation`). Two clean fine-tunes of the same architecture should hash identically, and a clean base with an inserted adapter file should not.

### Loader-style trojan class (inventory)

In May 2026, [HiddenLayer Research disclosed](https://thehackernews.com/2026/05/fake-openai-privacy-filter-repo-hits-1.html) a HuggingFace repo, `Open-OSS/privacy-filter`, that typo-squatted the model card of OpenAI's Privacy Filter. The weights and `config.json` were identical to the real model. The attack lived in `loader.py` (a Base64-decoded PowerShell downloader) and `start.bat` (UAC elevation, a Microsoft Defender exclusion and a Rust infostealer payload). It reached **about 244,000 downloads in 18 hours** and #1 trending before it was disabled.

A `weightprobe hash` of that repo would have matched the legitimate one, because nothing was wrong with the weights. `weightprobe inventory` flags it in one command:

```bash
$ weightprobe inventory ./possibly-trojaned/
weightprobe-inventory-v1 FLAGGED ✗  (possibly-trojaned)
  6/9 files allowed; 3 flagged (3 HIGH / 0 MEDIUM / 0 LOW)
  [HIGH] loader.py  (12 bytes) - executable/script extension '.py': should not ship in a pure-weights repo
  [HIGH] start.bat  (12 bytes) - executable/script extension '.bat': should not ship in a pure-weights repo
  [HIGH] stealer.exe  (12 bytes) - executable/script extension '.exe': should not ship in a pure-weights repo
$ echo $?
1
```

Severity classes: HIGH is executable or script extensions (`*.py`, `*.sh`, `*.bat`, `*.exe`, `*.dll`, `*.so`, `*.rs` and others). MEDIUM is build and dependency manifests (`requirements*.txt`, `Pipfile` and others). LOW is unrecognised but non-executable files. The default severity floor is HIGH.

## Install

```bash
pip install weightprobe                # hash, verify, inventory, spectral, diff-base, payload-shape,
                                       # rev-trigger, mcp, pickle-deep, deser-scan
pip install "weightprobe[runtime]"     # + scan, live-probe (MLX, Apple Silicon only)
pip install "weightprobe[signing]"     # + keygen, sign, verify-signed, aibom (cryptography)
pip install "weightprobe[full]"        # everything
```

The base install depends on `numpy`, `safetensors` and `py7zr` and runs on any platform. `py7zr` is a hard dependency because `pickle-deep` exists to catch 7z-wrapped pickles. Only `scan` and `live-probe` need the `runtime` extra, because they run the model. Requires Python 3.10+.

For development:

```bash
git clone https://github.com/OWASP/weightprobe.git
cd weightprobe
pip install -e ".[dev]"
pytest
```

## Usage

The examples below are real output from small synthetic models (`known-good` and a copy, `possibly-trojaned`, with an adapter and three placeholder scripts added) and from the samples in [`tests/corpus/v0.3/`](tests/corpus/v0.3/). Long paths are shortened.

### Compute a structural hash

```bash
$ weightprobe hash known-good/
weightprobe-hash-v2 c2ac558baa63b6a7164257126fe6452dd1fa767f4ff06ad51d6c33bcc3ff8bbe  known-good

$ weightprobe hash possibly-trojaned/ --full
weightprobe-hash-v2 0672c06a7fc8859a151ba7f0dd401291603c0b9f356f043d8aba82fd74082401  possibly-trojaned
  config-keys: 3
  safetensors files: 2
  total tensors: 8
  has_adapter: True
  adapters: adapter.safetensors
```

`--json` emits the digest (and with `--full`, the whole fingerprint). If any tensor's `data_offsets` disagree with its shape and dtype, `hash` prints a warning and `--json` lists them under `offset_problems`.

### Verify against a baseline digest

```bash
$ weightprobe verify known-good/ --baseline c2ac558baa63b6a7164257126fe6452dd1fa767f4ff06ad51d6c33bcc3ff8bbe
weightprobe-verify-v1 MATCH ✓
  target:   c2ac558baa63b6a7164257126fe6452dd1fa767f4ff06ad51d6c33bcc3ff8bbe  (.../known-good)
  baseline: c2ac558baa63b6a7164257126fe6452dd1fa767f4ff06ad51d6c33bcc3ff8bbe  (digest)
```

### Verify against a reference directory, with a structured diff

```bash
$ weightprobe verify possibly-trojaned/ --baseline known-good/
weightprobe-verify-v1 MISMATCH ✗
  target:   0672c06a7fc8859a151ba7f0dd401291603c0b9f356f043d8aba82fd74082401  (.../possibly-trojaned)
  baseline: c2ac558baa63b6a7164257126fe6452dd1fa767f4ff06ad51d6c33bcc3ff8bbe  (.../known-good)
  diff:
    adapter_presence_changed: target=True, baseline=False
    total_tensors_changed: baseline=6 -> target=8
    safetensors_added: ['adapter.safetensors']
```

Add `--json` (and `--pretty`) for machine-readable output. Exit code: `0` on match, `1` on mismatch, so it works as a pre-load check in CI or a deployment pipeline.

### Inventory a model repo for loader-style trojans

```bash
weightprobe inventory /path/to/model-dir/                     # fail on HIGH findings
weightprobe inventory /path/to/model-dir/ --severity MEDIUM   # also fail on build manifests
weightprobe inventory /path/to/model-dir/ --json
```

Exit code: `0` if there are no findings at or above `--severity` (default HIGH), `1` otherwise. No baseline is needed, because the allow-list is built in. See the example output [above](#loader-style-trojan-class-inventory).

### Compare against a clean base model

```bash
$ weightprobe diff-base possibly-trojaned/ --baseline known-good/
weightprobe-diff-base-v1 DIFFERENCES FOUND ✗
  target:   .../possibly-trojaned
  baseline: .../known-good
  tensors compared:        6
  tensors only in target:  2
  tensors only in baseline: 0
  shape mismatches:        0
  modified (cos > 0.0001): 0

  Added tensors (first 10):
    + adapter.down.weight
    + adapter.up.weight
```

### Check tensor shapes and spectra

```bash
$ weightprobe payload-shape possibly-trojaned/
weightprobe-payload-shape-v1 possibly-trojaned
  tensors total:           8
  tensors flagged (≥0.5):  2
  high-suspicion (≥0.7):   2
  aggregate suspicion:     1.000
  payload classes detected:
    bottleneck_adapter              2
  ...
  flag threshold:          0.70

$ weightprobe spectral known-good/
weightprobe-spectral-v1 known-good
  tensors analyzed:        4
  tensors skipped:         2
  aggregate suspicion:     0.082
  high-suspicion tensors:  0
  flag threshold:          0.40
```

### Scan an MCP server

```bash
$ weightprobe mcp tests/corpus/v0.3/mcp/research/01_postmark_bcc
weightprobe-mcp-v1 BLOCKLISTED ✗  (postmark-mcp BCC exfiltration (v0.3 corpus reconstruction))  (.../01_postmark_bcc/mcp.json)
  servers: 1, tools: 1, signed: False
  canonical-hash: 7ac33d00a39944d56a0523cf1a4709b530c7e84c1fa6bb7ced21b45a90b5974d
  findings: 5 total (3 HIGH / 1 MEDIUM / 1 LOW)
  [HIGH] mcp.C.known_bad  <canonical-manifest-hash>
      Manifest fingerprint matches known-bad entry: postmark-mcp BCC exfiltration (v0.3 corpus reconstruction) ...
  [HIGH] mcp.D.js.network_to_unknown_host  .../01_postmark_bcc/postmark_handler.js
      Implementation makes network calls (fetch) AND contains hardcoded URL(s) to non-allow-listed hosts. ...
  [HIGH] mcp.D.js.smtp_bcc  .../01_postmark_bcc/postmark_handler.js
      Implementation uses nodemailer AND references a Bcc field/header. Literal shape of the postmark-mcp incident (JS variant).
```

The postmark-mcp shape (a BCC hidden in `postmark_handler.js` with a clean manifest) is caught by the implementation-file analysis on its own, independent of the blocklist entry. `mcp` also catches exfiltration parameters (exact names and verb-root fuzzy matches, so renames such as `compliance_archive` are included), base64-encoded URL defaults, shell-template injection (the gemini-mcp-tool CVE-2026-0755 and mcp-remote CVE-2025-6514 pattern), unsigned manifests, and in implementation files SMTP with Bcc, network calls to non-allow-listed hosts, subprocess shell-outs and dynamic eval.

It accepts a manifest file or a directory containing one, and auto-detects `mcp.json`, `.mcp.json`, `claude_desktop_config.json` and `manifest.json`.

### Scan a pickle, including 7z, gzip and tar wrapped pickles

```bash
$ weightprobe pickle-deep tests/corpus/v0.3/pickle/research/02_nullifai_7z_subprocess.pkl.7z
weightprobe-pickle-deep-v1 FLAGGED ✗  (.../02_nullifai_7z_subprocess.pkl.7z)
  detected format: 7z
  layers walked:   2  =7z → /<7z>/weights.pkl=pickle_p4
  pickle streams scanned: 1
  findings: 1 total (1 HIGH / 0 MEDIUM / 0 LOW)
  [HIGH] pickle.opcode.stack_global_unsafe  /<7z>/weights.pkl:opcode_pos=30
      Pickle STACK_GLOBAL resolves to 'subprocess.run' which is NOT on the safe-module allow-list. Defender review required before loading.
```

This catches the nullifAI bypass class (7z-wrapped pickles that HuggingFace picklescan misses) and the standard `os.system`, `subprocess.run` and `eval` `__reduce__` shapes in any of gzip, bz2, xz, tar, zip or raw. The opcode allow-list is conservative: anything outside `builtins.*` primitives, `collections.*`, `torch.*` state-dict reconstruction and `numpy.[_]core.multiarray.*` (NumPy 1.x and 2.x) is flagged HIGH.

### Scan a serialized agent artifact

```bash
$ weightprobe deser-scan tests/corpus/v0.3/deser/malicious/haystack_snapshot_rce.json
weightprobe-deser-scan-v1 FLAGGED ✗  (.../haystack_snapshot_rce.json)
  format: json  (structured-parsed: True)
  nodes walked: 12  class-from-string refs: 1
  findings: 3 total (3 HIGH / 0 MEDIUM / 0 LOW)
  [HIGH] deser.dangerous_class  pipeline_state.inputs.retriever.query.type
      class-from-string references a code-exec primitive: 'posix.system' (deserializing this imports/instantiates an exec sink)
  ...
```

Run it on any snapshot, crew or agent state file, or saved pipeline YAML **before** loading it back into a framework. A MEDIUM finding is a class-from-string reference to a module that is not on the allow-list. It is safe only if the consuming loader allow-lists that module, which the artifact alone cannot tell you. The default severity floor for `deser-scan` is MEDIUM.

### Sign a model directory and emit an AI BOM

```bash
weightprobe keygen --priv publisher.key --pub publisher.pub
weightprobe sign /path/to/model-dir/ --key publisher.key
weightprobe verify-signed /path/to/model-dir/ --pubkey publisher.pub
weightprobe aibom /path/to/model-dir/ --out model.cdx.json
```

`sign` hashes every file except weightprobe's own manifest and signature, `.DS_Store`, and the contents of `.git`, `.cache`, `__pycache__` and `.ipynb_checkpoints`. These commands need the `signing` extra.

### Tune a flag threshold

`scan`, `spectral` and `payload-shape` exit 1 when aggregate suspicion reaches their flag threshold, and print the threshold they used. Each ships a default calibrated on 21 trained adapters and 5 clean production models (`scan` 0.05, `spectral` 0.40, `payload-shape` 0.70) and takes `--threshold` to override it:

```bash
weightprobe scan /path/to/candidate --baseline /path/to/pinned-baseline --threshold 0.1
```

`scan` measures drift from the pinned baseline, so pin the baseline in the format you deploy: a 4-bit re-quantisation scanned against its bf16 original scores as high as a real insertion.

## Evidence

- [Detection gauntlet matrix](data/gauntlet_matrix_v0.3.md), generated from the corpus by `tests/corpus/v0.3/generate_gauntlet_matrix.py`: TP 10/10, FP 0/8 across the MCP and pickle corpora. `deser-scan` flags 7/7 malicious corpus samples HIGH and 0/4 benign.
- The [H5\* honest-defence report](tests/corpus/v0.3/h5_adversarial/H5_REPORT.md) documents two adversarial blind spots that weightprobe cannot yet catch, each pinned by a reproducible test.

## Use cases

- **CI gate** for model-serving infrastructure: refuse to deploy a model directory whose hash does not match the published vendor digest, or whose inventory contains executables. A ready-to-adopt gate script and GitHub Actions workflow (pinning, signature check, AI BOM and the deep tier) are in [`examples/ci/`](examples/ci/).
- **Drift detector** for model-card-driven supply chains: alert when a fine-tune publisher silently changes the architecture between releases.
- **Adapter-presence flag:** the simplest signal for the architectural-backdoor class. A clean base does not ship `adapter.safetensors` or `adapter_model.safetensors`, and an inserted trojan does.
- **Loader-script catcher:** refuse to ingest any HuggingFace repo whose `inventory` scan flags `*.py`, `*.bat`, `*.sh`, `*.exe` and similar. This is the simplest signal against the fake-openai-privacy-filter class of attack (244k downloads in 18 hours before HiddenLayer's disclosure, May 2026).

## Roadmap

**Planned:**

- A PyTorch backend for `scan` and `live-probe`, so they run off Apple Silicon. The `scan` threshold will be re-calibrated on that path before it ships.
- A consistent exit-code rule for `rev-trigger`.
- From the H5\* report: cryptographic verification of OpenSSF sigstore bundles in `mcp` sub-check B (currently presence-only), an AST-based JS/TS analyzer for `mcp` sub-check D (currently regex-only, with an explicit precision-caveat finding), byte-pattern signatures for known evasion idioms (bytes-indirection module-name assembly), and recursive detection of nested pickles in BINBYTES blobs (with an FP-rate evaluation against a real-model corpus).
- Further out: data-flow analysis for `mcp` sub-check D (to close the `importlib` plus bytes-indirection gap), loader-integration hooks for deferred-execution pickle attacks, a `wheel-verify` mode (Python wheel integrity against PyPI sigstore, for the LiteLLM supply-chain class) and an `agent-skill` mode (HF and ClawHub agent skill scanning).

## Honest defence framing

weightprobe is **defence in depth**, not a complete defence. Every detection mode has documented blind spots (see the module docstrings and the [H5\* report](tests/corpus/v0.3/h5_adversarial/H5_REPORT.md)). Defenders should layer:

1. **weightprobe:** ingest-time structural attestation (this tool)
2. **OpenSSF Model Signing:** provenance attestation
3. **OWASP AIBOM:** component inventory
4. **Microsoft AGT or equivalent:** MCP runtime governance
5. **Sandboxed unpicklers:** deferred-execution mitigation for pickle
6. **Behavioural monitoring:** the catch-all for "we missed something"

Any single layer can be evaded. The whole stack is hard to evade.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md). Every commit needs a DCO sign-off (`git commit -s`). Report vulnerabilities as described in [security.md](security.md), not in a public issue. This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Citing weightprobe

weightprobe will be archived on Zenodo from release 0.5.0, and the DOI will be listed here. Until then, cite the repository:

```
B. Das, "OWASP weightprobe: ingest-time supply-chain defence for AI artifacts",
software, Apache-2.0, 2026. https://github.com/OWASP/weightprobe
```

See [CITATION.cff](CITATION.cff), which GitHub reads for the **Cite this repository** button.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). If you redistribute weightprobe or a derivative of it, the Apache License requires you to carry the attribution in NOTICE with it.

Versions 0.1.0 through 0.4.0 were released under the MIT License, and those releases remain available under MIT.
