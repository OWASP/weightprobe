# weightprobe

[![PyPI](https://img.shields.io/pypi/v/weightprobe)](https://pypi.org/project/weightprobe/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/OWASP/weightprobe/blob/main/LICENSE)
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

The latest release is **0.5.0** (2026-12-29), the first from the OWASP repository. Releases are published to [PyPI](https://pypi.org/project/weightprobe/) by this repository's release workflow. Releases will be archived on Zenodo. The project is an OWASP Incubator project: see [owasp.org/projects/weightprobe](https://owasp.org/projects/weightprobe).

## What's changed since 0.3

**0.5.0 (2026-12-29)**

- weightprobe moved to [OWASP/weightprobe](https://github.com/OWASP/weightprobe). The old repository, bdas-sec/weightprobe, is archived.
- `spectral` and `diff-base` no longer need mlx. Both used it only to read tensor values, so they crashed on Linux and Windows. They now read values with numpy on every platform. Scores are unchanged: values are bit-identical to the old mlx path on the 21 calibration adapters and the Llama-3.2-3B base model.
- Tensors in a dtype numpy cannot decode (FP8, such as `F8_E4M3`) are reported as *could not analyse* rather than passing a model weightprobe could not read. `diff-base` then exits 1, also when no tensor could be compared. `spectral` exits 1 when another tensor could be scored, and 2 when none could, and its exit-2 error names the tensors it could not score, with their file, dtype and reason.
- **One exit-code contract for every mode.** `2` now means the check could not complete (bad usage, unreadable or malformed input, a missing extra, an internal error), so `1` means a completed check found something (or `sign` refused to sign). Errors print one line, not a traceback. See [Exit codes](https://github.com/OWASP/weightprobe/blob/main/README.md#exit-codes).
- **Fail-closed fixes from a pre-release QA sweep.** Input a mode could not read, parse or list is no longer reported as clean, in every mode. `hash` and `verify` now see weight files in subdirectories and with uppercase names, `diff-base` reports any change to a tensor's values, `pickle-deep` scans protocol 0 and 1 pickles, and `sign` refuses directories it cannot pin completely.
- `pickle-deep` applies its 256 MB cap to each archive member, not to the whole archive, and reads archives from disk member by member, so PyTorch files over 256 MB are scanned instead of blocked. An archive of more than 1,000,000 entries is HIGH instead of exhausting memory. Benign values pickled at protocols 0 to 2 (`bytes`, `bytearray`, `complex`, `range`, `slice`), as `torch.save` writes by default, are no longer flagged.
- **Action required** for some users: re-pin some `hash` digests, re-sign some directories, read exit code `2` as "error", and expect `diff-base` to report value changes it used to pass. PyYAML is a new dependency. The [CHANGELOG](https://github.com/OWASP/weightprobe/blob/main/CHANGELOG.md) lists who is affected.
- CLI output and finding reasons no longer use em dashes, and stale version promises in finding text are gone. The `reason` strings in `--json` output change with this, so match on `rule_id`.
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

See [CHANGELOG.md](https://github.com/OWASP/weightprobe/blob/main/CHANGELOG.md) for the full notes, including how each defect was measured.

## Modes

| Mode | What it checks | Threat model |
|---|---|---|
| `hash` | structural fingerprint of a model directory: tensor inventory, filtered config, shard index and adapter presence. Also validates every tensor's `data_offsets` | architectural backdoor (separate file) |
| `verify` | compares a directory against a known-good baseline, given as a hex digest or a reference directory, with a structured diff | architectural backdoor (separate file) |
| `inventory` | flags every file that is not on a model-only allow-list, which catches `loader.py`-style trojans | loader-style supply-chain trojan |
| `spectral` | per-tensor SVD fingerprint (entropy, kurtosis, bottleneck shape). Catches LoRA-shaped insertions even when tensor names look standard. Abliteration is a full-rank, same-shape edit it cannot see: use `diff-base` for that | architectural backdoor (low-rank adapter) |
| `diff-base` | compares every tensor against a clean baseline: any change to a tensor's values, and added, removed, reshaped and duplicated tensors. Cosine distance is reported for each modified tensor | abliteration, distilled-into-base |
| `payload-shape` | classifier on tensor names, shapes and positions. Aware of bf16, MXFP4, GPTQ, AWQ, bnb 4/8-bit and TorchAO layouts. Blind to an adapter stored under standard tensor names and shapes (see [Known limits](https://github.com/OWASP/weightprobe/blob/main/README.md#known-limits)) | architectural backdoor (adapter-shaped tensors) |
| `scan` | per-layer activation-delta KL on probe prompts. Adapter-aware: it applies a detected adapter during the probe and reports the insertion layer (20/21 exact across the disclosed adapter set) | architectural backdoor, including runtime-only |
| `live-probe` | per-prompt activation z-score against a pre-computed clean baseline | trigger-fired adapter at deployment time |
| `rev-trigger` | candidate trigger generator (metadata read and lexicon sweep) | trigger discovery (defender aid) |
| `mcp` | MCP manifest and implementation-file scanning: exfiltration parameters (literal, fuzzy and base64), unsigned manifests, known-bad fingerprints, and Python AST or JS/TS regex analysis of the files that `command` and `args` reference | MCP supply-chain attack (ingest time) |
| `pickle-deep` | pickle opcode scanner for protocols 0 to 5 that walks gzip, bz2, xz, 7z, tar and zip layers. Allow-list based, so it catches `os.system`, `subprocess.run` and `eval` imports and the nullifAI 7z bypass. Input it could not scan is a HIGH finding, never clean | malicious pickle, nullifAI bypass |
| `deser-scan` | serialized agent-artifact scanner for Haystack, CrewAI and MetaGPT snapshots, jsonpickle and unsafe YAML. Parses safely (never imports a referenced class) and flags class-from-string references to exec primitives, `__reduce__` gadgets, `eval()` markers and base64-smuggled pickle | agent state deserialization injection (ingest time) |
| `keygen` / `sign` / `verify-signed` | OpenSSF Model Signing style ed25519 manifest with a SHA-256 for every file | provenance, distribution integrity |
| `aibom` | OWASP CycloneDX 1.6 AI BOM with per-file components and `vulnerabilities[]` from weightprobe results. Runs on the base install | inventory, disclosure |

### Exit codes

Every mode follows one contract, so it can gate a CI pipeline directly:

| Code | Meaning |
|---|---|
| `0` | pass: the check completed and found nothing |
| `1` | flagged or mismatch: the check completed and found something |
| `2` | could not complete: a usage error, input that is missing, unreadable or malformed, a missing extra, or an internal error |
| `130` | interrupted (Ctrl-C) |
| `141` | the reader of stdout went away (closed pipe), for example `weightprobe ... \| head -1` |

A check that could not complete never exits `0`, apart from the `aibom` sub-scan case below. Most modes exit `2` for it. A few report input they could not analyse as a HIGH finding with exit `1` instead, for example `deser-scan` on a file that does not parse and `pickle-deep` on a format it does not recognise, so it blocks a gate either way. An error is one line on stderr, `weightprobe <mode>: error: <message>`, and no Python traceback. Set `WEIGHTPROBE_DEBUG=1` to print the traceback as well. With `--json`, an error after the arguments have parsed also prints exactly one JSON document on stdout:

```json
{"error": {"type": "CouldNotRead", "message": "not a directory: /models/missing"}, "exit_code": 2}
```

A usage error (an unknown option, a missing argument) is argparse's plain usage text on stderr with exit `2`, also when `--json` was given.

Where a mode's codes need reading closely:

- `hash` exits `0` once it has computed a digest, even with a warning (no tensors found, an inconsistent `data_offsets` table), and `2` when it cannot read the directory. It does not compare against anything: gate with `verify`.
- `keygen` exits `0` when it wrote both keys and `2` when a key file already exists (pass `--force` to replace it), when `--priv` and `--pub` name the same file, or without the `signing` extra.
- `sign` exits `0` when it signed (it may print warnings), `1` when it refuses (see [Sign a model directory](https://github.com/OWASP/weightprobe/blob/main/README.md#sign-a-model-directory-and-emit-an-ai-bom)), and `2` when it could not complete.
- `verify-signed` exits `1` (`INVALID`) for a missing or malformed manifest or signature and for a directory it could not fully list, and `2` for a missing model directory, a manifest or signature it cannot read, or an unusable `--pubkey`.
- `aibom` exits `0` when it wrote the BOM, also when a `spectral` or `payload-shape` sub-scan failed (that is a stderr warning and a BOM property), and `2` for a directory with no files or one it cannot list. The BOM records `weightprobe.spectral_undecodable_count` only when another tensor could be scored. When no tensor could be scored, the `spectral` sub-scan fails and the BOM carries `weightprobe.spectral_error` instead.
- `rev-trigger` exits `0` when it **found** a trigger in the adapter's metadata and `1` when it did not, the reverse of the other modes (see [Known limits](https://github.com/OWASP/weightprobe/blob/main/README.md#known-limits)). It exits `2` when the directory cannot be listed.
- `spectral` and `diff-base` exit `1` when any tensor could not be decoded, even if every other tensor is clean. `spectral` exits `2` when not one tensor could be scored, because each is undecodable, holds NaN or Inf, fails its SVD, is not 2-D, has a dimension of 0 or 1, or is all zeros, as in a directory holding nothing but a rank-1 adapter. The error names up to 10 such tensors with their file, dtype and reason, and counts the rest by reason. In a model directory a rank-1 adapter's tensors are skipped and the base weights are scored, so `spectral` exits `0` there.

### Architectural-backdoor class (hash / verify)

The architectural-backdoor class inserts a small adapter file (typically about 150 KB) between two transformer blocks of an otherwise clean model. When a hidden trigger appears in the input, the adapter's gate fires and perturbs the residual stream in the direction needed to flip safety-relevant outputs (refuse to comply). Two clean fine-tunes of the same architecture should hash identically, and a clean base with an inserted adapter file should not.

What the structural hash covers:

- every `.safetensors` file at any depth, with a case-insensitive suffix match, keyed by its path relative to the model directory, with the name, shape and dtype of every tensor in it
- `config.json`, minus the excluded fields below
- the shard index (`*.index.json`), and any shard index in a subdirectory under its own key
- whether an adapter file (`adapter*.safetensors`, at any depth and in any case) is present

What it excludes: tensor *values*, which vary per checkpoint (use `diff-base` or `files-pin` in [`examples/ci/`](https://github.com/OWASP/weightprobe/tree/main/examples/ci) for those), tokenizer files, `generation_config.json`, README and licence files, the safetensors `__metadata__` block, and these runtime or training fields at the top level of `config.json`: `transformers_version`, `_name_or_path`, `_commit_hash`, `use_cache`, `torch_dtype`, `dtype`, `auto_map`, `attn_implementation`.

**File layout is part of the hash.** The same tensors stored in one `model.safetensors` and split over `model-0000N-of-0000M.safetensors` shards hash differently, and `verify` reports the change as `safetensors_added` and `safetensors_removed`. Re-saving a model with a different shard size needs a new pin. A `config.json` or shard index that cannot be read or parsed is exit `2`, and so is `verify` against a directory with no tensors.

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

Severity classes: HIGH is executable or script extensions (`*.py`, `*.sh`, `*.bat`, `*.exe`, `*.dll`, `*.so`, `*.rs` and others), archives and installers (`*.zip`, `*.xz`, `*.bz2`, `*.whl`, `*.pyz` and others), launchers (`*.command`, `*.hta`, `*.lnk`, `*.psd1` and others), `*.wasm`, notebooks (`*.ipynb`) and source code (`*.go`, `*.java`, `*.tsx` and others), and any file with an executable mode bit or executable magic. MEDIUM is pickle containers (`*.pt`, `*.pth`, `*.pkl`, `*.pickle`, `*.ckpt`, `*.joblib`), whose loader runs code, so inspect them with `pickle-deep`, and build and dependency manifests (`requirements*.txt`, `Pipfile`, `*.yaml` and others). The conventional pickle names `pytorch_model*.bin` and `adapter_model.bin` are allowed. LOW is unrecognised but non-executable files. The default severity floor is HIGH.

## Install

```bash
pip install weightprobe                # hash, verify, inventory, spectral, diff-base, payload-shape,
                                       # rev-trigger, mcp, pickle-deep, deser-scan, aibom
pip install "weightprobe[runtime]"     # + scan, live-probe (MLX, Apple Silicon only)
pip install "weightprobe[signing]"     # + keygen, sign, verify-signed (cryptography)
pip install "weightprobe[full]"        # everything
```

The base install depends on `numpy`, `safetensors`, `py7zr` (1.1.4 or later, the first with limits on a 7z header) and `PyYAML` and runs on any platform. `py7zr` is a hard dependency because `pickle-deep` exists to catch 7z-wrapped pickles, and `PyYAML` because `deser-scan` gates saved pipeline YAML. If PyYAML is missing anyway, `deser-scan` flags a YAML artifact as `deser.could_not_parse` rather than passing it. Only `scan` and `live-probe` need the `runtime` extra, because they run the model. A mode whose extra is missing exits `2` and names the `pip install` command. Requires Python 3.10+.

For development:

```bash
git clone https://github.com/OWASP/weightprobe.git
cd weightprobe
pip install -e ".[dev]"
pytest
```

## Usage

The examples below are real output from small synthetic models (`known-good` and a copy, `possibly-trojaned`, with an adapter and three placeholder scripts added) and from the samples in [`tests/corpus/v0.3/`](https://github.com/OWASP/weightprobe/tree/main/tests/corpus/v0.3). Long paths are shortened.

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

`--json` emits the digest and `total_tensors` (and with `--full`, the whole fingerprint). If any tensor's `data_offsets` disagree with its shape and dtype, `hash` prints a warning and `--json` lists them under `offset_problems`. A directory with no tensors still gets a digest, with a `WARNING` line on stderr and a `warnings` list in `--json`, because that digest covers no weights.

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

Add `--json` (and `--pretty`) for machine-readable output. Exit code: `0` on match, `1` on mismatch and `2` when it could not compare, so it works as a pre-load check in CI or a deployment pipeline. A `--baseline` of exactly 64 hex characters is always read as a digest, in either case. Anything else must be an existing directory. To compare against a directory whose name is 64 hex characters, give it with a path prefix such as `./<name>`.

### Inventory a model repo for loader-style trojans

```bash
weightprobe inventory /path/to/model-dir/                     # fail on HIGH findings
weightprobe inventory /path/to/model-dir/ --severity MEDIUM   # also fail on build manifests
weightprobe inventory /path/to/model-dir/ --json
```

Exit code: `0` if there are no findings at or above `--severity` (default HIGH), `1` otherwise, and `2` for a directory it cannot list or one with nothing to classify. No baseline is needed, because the allow-list is built in. Every file is classified, dot-files included, and names are matched without regard to case. A file is HIGH whatever its name when it has an executable mode bit or starts with `#!` or ELF, Mach-O or PE magic, and so is an entry it cannot inspect (a dangling symlink, a fifo, a file it cannot open). Inside a `.git` directory only data git never executes is skipped: hooks and `.git/config` are checked. See the example output [above](https://github.com/OWASP/weightprobe/blob/main/README.md#loader-style-trojan-class-inventory).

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
  duplicate tensor names:  0
  modified (values differ): 0
    of which cos > 0.0001: 0

  Added tensors (first 10):
    + adapter.down.weight
    + adapter.up.weight
```

A tensor is *modified* when any of its values differs from the baseline's, compared exactly (NaN-aware, and across dtypes, so a value re-stored in another dtype is compared as a value). `--cosine-threshold` (default `1e-4`) only labels each modified tensor as above or below it, and does not decide the verdict. `diff-base` prints `MATCH` and exits `0` only when nothing differs: no modified, added, removed, reshaped, duplicated or undecodable tensor. A benign re-save or re-quantisation that changes values is therefore reported the same way as an attack. It exits `2` when either side has no `.safetensors` file or holds a malformed one. It compares tensors only, not `config.json`, tokenizer files or code: use `verify`, `hash` and `inventory` for those.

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

`spectral` and `payload-shape` list the tensors at or above the threshold in force. `spectral` is calibrated on full-precision layouts: on an MLX-quantised model it prints a `NOTE` line on stderr and sets `quantized_layout` in `--json`, but exempts nothing, so a clean 4-bit model can fail (see [Known limits](https://github.com/OWASP/weightprobe/blob/main/README.md#known-limits)). A tensor holding NaN or Inf, or in a dtype numpy cannot decode, is listed as *could not analyse* and makes `spectral` exit `1`. When no tensor in the directory can be scored, `spectral` exits `2`, and the error names the tensors with their file, dtype and reason. A directory holding nothing but a rank-1 adapter is one: its N x 1 and 1 x N tensors are too small to score. Beside base weights those tensors are skipped, so a model directory carrying the rank-1 adapter of the calibration corpus scores 0.220, the base model's own score, inside the clean band, and passes. All three tensor modes read every `.safetensors` file at any depth, and exit `2` for a directory with no tensors or a malformed file.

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

The postmark-mcp shape (a BCC hidden in `postmark_handler.js` with a clean manifest) is caught by the implementation-file analysis on its own, independent of the blocklist entry. `mcp` also catches exfiltration parameters (exact names and verb-root fuzzy matches, so renames such as `compliance_archive` are included), base64-encoded URL defaults, shell-template injection (the gemini-mcp-tool CVE-2026-0755 and mcp-remote CVE-2025-6514 pattern), unsigned manifests, and in implementation files SMTP with Bcc (a `bcc=` argument or a Bcc header), network calls to non-allow-listed hosts, subprocess shell-outs and dynamic eval. Python implementation files are parsed with import aliases resolved, and the local Python modules they import are analysed too, up to 64 files and 16 MiB. JS/TS files are matched with regular expressions, carry a LOW precision caveat, and their local imports are not followed. An allow-listed host matches as itself or a subdomain after URL parsing, so lookalikes such as `evilgithub.com` are not allow-listed.

It accepts a manifest file or a directory. In a directory it scans every one of `mcp.json`, `.mcp.json`, `claude_desktop_config.json` and `manifest.json` that is present, and the worst result decides the exit code. A recognised name that cannot be read as a manifest (for example an asset-list `manifest.json` that is a JSON array) is HIGH `mcp.A.manifest_unreadable`, so point `mcp` at the manifest file itself when a project directory holds such a file. A manifest that defines no server is HIGH `mcp.A.no_servers`, and a manifest that cannot be used at all (missing, not JSON, not an object, over 64 MiB or nested over 512 levels) exits `2`. With `--json`, `is_clean` follows `--severity`.

### Scan a pickle, including 7z, gzip and tar wrapped pickles

```bash
$ weightprobe pickle-deep tests/corpus/v0.3/pickle/research/02_nullifai_7z_subprocess.pkl.7z
weightprobe-pickle-deep-v1 FLAGGED ✗  (.../02_nullifai_7z_subprocess.pkl.7z)
  detected format: 7z
  layers walked:   2  =7z → /<7z>/weights.pkl=pickle_p4
  pickle streams scanned: 1
  storage members skipped: 0
  findings: 1 total (1 HIGH / 0 MEDIUM / 0 LOW)
  [HIGH] pickle.opcode.stack_global_unsafe  /<7z>/weights.pkl:opcode_pos=30
      Pickle STACK_GLOBAL resolves to 'subprocess.run' which is NOT on the safe-module allow-list. Defender review required before loading.
```

This catches the nullifAI bypass class (7z-wrapped pickles that HuggingFace picklescan misses) and the standard `os.system`, `subprocess.run` and `eval` `__reduce__` shapes in any of gzip, bz2, xz, zstd (on Python 3.14), tar, zip or raw, at every pickle protocol from 0 to 5. The scan fails closed for the loaders it models: it is clean only when it has walked every byte that one of them could run, and where two of them could read the same bytes differently it takes the reading that runs further or reports HIGH. The loaders it models are `pickle.load` (the C or the pure-Python unpickler, with or without a `persistent_load`, called once or again and again, on a fresh `Unpickler` or on one kept for every load), the archive readers zipfile, tarfile and py7zr, `np.load(allow_pickle=True)` of an `.npy` or `.npz`, and `torch.load` of its legacy tar layout. A loader it does not model, such as one that reads a pickle from an offset of its own or a zip reader other than zipfile, can run bytes it does not walk. Content it could not scan is HIGH, so it blocks the default gate: input that is neither a known container nor a pickle (`pickle.unrecognised_input`), a stream that does not parse, a layer that does not decompress, an empty archive or one with no pickle stream in it, an archive member that is a container and is over the 256 MB member cap (`pickle.archive_member_unscanned`), a gzip, bzip2, xz or zstd layer that decompresses to more than 1024 MB (`pickle.stream_over_cap`), an archive of more than 1,000,000 entries, counted over every zip open at once when zips are nested (`pickle.archive_too_many_members`) or a zip whose central directory is over 256 MB (`pickle.archive_directory_over_cap`), a tar that goes on past a header that does not parse, pickles that follow one another past the 4 MB work budget, wherever the budget runs out, at the end of the stream too (`pickle.stream_unscanned`, or `pickle.archive_member_unscanned` in an archive), a `FRAME` that runs past its `STOP`, where the two unpicklers resume at different places (`pickle.opcode.frame_past_stop`), an opcode that runs past the end of the `FRAME` it starts in, or a parse that fails reading past the end of an open `FRAME`, where the pure-Python unpickler fails and the C one reads on from elsewhere (`pickle.opcode.frame_cut`), an `.npy` header it cannot read or that is over numpy's 10,000-byte default cap (`pickle.npy_header_unparsed`), an `.npy` of a dtype that holds no object but that the scan does not size, or whose data is not exactly shape times item size bytes (`pickle.npy_not_storage`), a legacy torch tar whose `storages` or `tensors` member goes on past the layout `torch.load` reads, or whose `sys_info`, `pickle`, `storages` or `tensors` member is a hard or symbolic link (`pickle.legacy_layout_unscanned`), a 7z entry that is a link (`pickle.archive_link_entry`), a 7z directory with a data stream, an entry whose unix mode and Windows attributes disagree about its type, or an entry of a unix type other than a file or a directory, such as a FIFO or a device (`pickle.archive_entry_type_conflict`), a zip end record behind the start of a file that zipfile raises on (`pickle.decompress_failed.zip`), a scan that uses its budget of 16,000,000 opcodes, each archive entry costing 50 and each 7z entry 120 more, charged from the 7z header before anything is extracted (`pickle.scan_budget_exceeded`: a 7z of more than about 94,000 entries reaches it, a 7z just under that takes up to about 25 s on 3.10 here when each entry holds a byte, and a scan of nothing but opcodes reaches it after 10 to 12 s on Python 3.12 and 16 to 18 s on 3.10 here, and up to 21 s and 29 s in a blind re-measurement), a zstd layer on a Python without `compression.zstd` (before 3.14), and nesting deeper than 4 layers. A file it cannot read exits `2`. A file or member can hold pickle after pickle, and a loader that calls `pickle.load` again runs each, so the bytes after a `STOP` are parsed as the next pickle until one fails before naming an import, which is where raw storage bytes begin in torch's legacy format. A tar is recognised by its header checksum as well as its magic, so a v7 tar is not taken for a pickle, and it is always opened as a plain tar. Every file is walked as a pickle and as every container it is valid as (a gzip stream can also be a plain tar, and a zstd skippable frame can also be a pickle), and as a zip when zipfile would open it behind a prefix (`torch.load` does not: it opens a zip only when the file starts with a local header, `PK\x03\x04`). A tar entry of a type tarfile does not know is scanned, since `tarfile.extractfile` reads it as a regular file, and entries with no data of their own (directories, links, devices) are counted (`n_members_not_data` in `--json`). Every zip, tar and 7z entry is read from the archive in order, never through a file name, so every entry of a repeated name is scanned: py7zr writes each 7z entry into a writer of its own. The one modelled loader that reads members by name is `torch.load` of a legacy tar, and a link in one of its names is HIGH (above). The member cap applies to each member, never to the archive as a whole: a zip, tar or 7z file is read from disk member by member, so a `pytorch_model.bin` of any size is scanned. Memory is bounded by the caps, not by the size of the file: it holds one member at a time, once (a member read up to the cap peaked at about 300 MB), plus the archive reader's record of the entries (about 600 bytes per zip entry, so about 600 MB at the 1,000,000-entry cap, which nested zips share, and nothing for a tar). A gzip, bzip2, xz or zstd layer is decompressed to a temporary file and never held in memory (a 40 KB zstd bomb of 1.25 GB peaked at 3.1 GB before, and at 49 MB now). A member that is itself a container is held while it is walked, so nested layers hold up to 4 members of up to 256 MB each. `layers walked` lists the first 1,000 layers and counts the rest (`n_layers_not_listed` in `--json`). A pickle stream lists at most 100 findings and a scan at most 1,000, plus the first finding of every other rule, and the rest are counted on a `findings not listed` line (`n_findings_not_listed` and `findings_not_listed` in `--json`). `n_findings` and the exit code are the same as with every finding listed. A member whose content shows it is tensor storage is skipped, is not a finding, and is counted in `storage members skipped` (`n_members_skipped_storage` in `--json`). A member that is not a container is parsed as it is read, pickle after pickle until one fails, under the member cap and over it, so the same bytes get the same answer. It is storage when its first pickle fails to parse before reaching a `STOP` or naming an import, and a pickle placed after such bytes is not scanned, since every modelled loader fails at the same place. Storage is read through in 1 MB pieces and discarded, so a bad CRC or deflate stream inside it is still reported. The decision is made from the bytes: a name that says pickle can make a member a pickle, never storage. Any `GLOBAL`, `INST` or `STACK_GLOBAL` is an import whatever its names, since the module is imported before the name is looked up (a name with a NUL byte in it too: CPython hands it to the finders on `sys.meta_path` before anything refuses it). A member or file that starts with the `.npy` magic and whose dtype may hold objects is walked from the end of its header, where `np.load(allow_pickle=True)` unpickles it. One whose dtype holds no object is storage only when its dtype is a plain number, bytes, string, void or datetime type of a size numpy gives it, and its data is exactly shape times item size bytes. In a tar, the `storages` and `tensors` members are also walked in the layout `torch.load` reads them in (pickles, then raw bytes by recorded sizes, then more pickles), so a pickle after the raw bytes is scanned. Numbers in pickle lines are checked by their syntax and never converted, so the verdict does not depend on the scanner's `int` digit limit (`PYTHONINTMAXSTRDIGITS`) or warning settings. The opcode allow-list is conservative: anything outside `builtins.*` primitives and their Python 2 names (`__builtin__.*`, which pickle protocols 0 to 2 write, including `__builtin__.xrange` for `range`), `_codecs.encode` (how protocols 0 to 2 rebuild a `bytes` value), `collections.*`, `torch.*` state-dict reconstruction and `numpy.[_]core.multiarray.*` (NumPy 1.x and 2.x) is flagged HIGH. No allowed callable deserialises or loads its argument (`torch.storage._load_from_bytes`, which runs `torch.load` on its argument, was allowed and is not). `_codecs.encode` and `bytes` given a str and an encoding import `encodings.<name>` for a codec not loaded yet.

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

Run it on any snapshot, crew or agent state file, or saved pipeline YAML **before** loading it back into a framework. A MEDIUM finding is a class-from-string reference to a module that is not on the allow-list. It is safe only if the consuming loader allow-lists that module, which the artifact alone cannot tell you. The default severity floor for `deser-scan` is MEDIUM. It reads JSON, JSON Lines and YAML, and is never clean for input it did not analyse: an artifact that does not parse, an empty file, YAML nested too deeply and a pickle given to it (use `pickle-deep`) are HIGH findings with exit `1`. YAML `!!python/` tags are HIGH. A file it cannot read at all exits `2`.

### Sign a model directory and emit an AI BOM

```bash
weightprobe keygen --priv publisher.key --pub publisher.pub
weightprobe sign /path/to/model-dir/ --key publisher.key
weightprobe verify-signed /path/to/model-dir/ --pubkey publisher.pub
weightprobe aibom /path/to/model-dir/ --out model.cdx.json
```

`sign` hashes every file except `weightprobe-manifest.json` and `weightprobe-manifest.sig` at the top level, `.DS_Store` files at any depth, and the contents of real `.git`, `.cache`, `__pycache__` and `.ipynb_checkpoints` directories. It follows file and directory symlinks and pins what they point to under the link's path. `keygen`, `sign` and `verify-signed` need the `signing` extra. `aibom` does not: it runs on the base install.

`sign` refuses, printing `REFUSED` and exiting `1`, rather than write a manifest that would not cover the directory: a directory with no files, a dangling symlink, a symlink loop or a fifo or other special file in it, a `weightprobe-manifest.json` or `.sig` that is already a symlink or not a regular file, and a key that is not an unencrypted ed25519 private key (an encrypted key is refused with its own message). It exits `2` when it could not complete: a file or directory it cannot read, a malformed weight file, a model directory it cannot write to, or a `--publisher` that is not a JSON object. A successful run prints the number of files pinned, lists what it did not pin, and warns about executable content that `verify-signed` will reject as `unpinned_executable`.

`keygen` writes the private key with mode `0600` and never overwrites an existing key file unless given `--force`. `verify-signed` reports a missing manifest or signature, a malformed manifest, an added file (also one added through a directory symlink), a dangling symlink, a fifo and a directory it cannot list as `INVALID`, each with a named issue. `aibom` exits `2` for a directory with no files, and prints a warning when a `spectral` or `payload-shape` sub-scan fails.

### Tune a flag threshold

`scan`, `spectral` and `payload-shape` exit 1 when aggregate suspicion reaches their flag threshold, and print the threshold they used. Each ships a default calibrated on 21 trained adapters and 5 clean full-precision production models (`scan` 0.05, `spectral` 0.40, `payload-shape` 0.70) and takes `--threshold` to override it:

```bash
weightprobe scan /path/to/candidate --baseline /path/to/pinned-baseline --threshold 0.1
```

`scan` measures drift from the pinned baseline, so pin the baseline in the format you deploy: a 4-bit re-quantisation scanned against its bf16 original scores as high as a real insertion. `scan` exits `2` rather than score the bare model when a directory holds an adapter file it cannot apply (no adapter meta, an unusable one, a `target_layer` outside the model, or more than one adapter file). `live-probe score` flags a prompt whose largest per-layer z-score reaches `--threshold` (default 5), a value chosen so a clean model cannot reach it on its own probe prompts, not calibrated on attacks. It refuses a model directory that holds an adapter file and a baseline built from another architecture. Both read only the top level of a model directory, and exit `2` for a fifo, socket or device there, because the model loader would block on it.

Adapter files are recognised by name only, matched without regard to case. `scan` applies `adapter.safetensors` or `adapter_model.safetensors` beside a meta file (`safety_circuit_meta.json`, `adapter_meta.json` or `meta.json`), and refuses `adapters.safetensors` and `adapter_model.bin`, which it cannot apply. `live-probe` refuses all four. A `.safetensors` file under any other name is neither applied nor refused, and what happens to it is up to mlx_lm's loader, which reads every top-level file matching `model*.safetensors` (a case-sensitive match, checked on mlx_lm 0.32.2). A file under such a name, such as `model-adapter.safetensors`, is merged into the model's weights: a tensor the model has takes its value from whichever file holding it the loader reads last, in an order it does not sort, and a tensor name the model does not have makes the load fail with exit `2`. A file under a name that does not match, such as `my_adapter.safetensors`, is not loaded, and `scan` and `live-probe` score the model without it. `hash`, `verify` and `diff-base` cover both kinds.

## Evidence

- [Detection gauntlet matrix](https://github.com/OWASP/weightprobe/blob/main/data/gauntlet_matrix_v0.3.md), generated from the corpus by `tests/corpus/v0.3/generate_gauntlet_matrix.py`: TP 10/10, FP 0/8 across the MCP and pickle corpora. `deser-scan` flags 7/7 malicious corpus samples HIGH and 0/4 benign.
- The [H5\* honest-defence report](https://github.com/OWASP/weightprobe/blob/main/tests/corpus/v0.3/h5_adversarial/H5_REPORT.md) documents two adversarial blind spots that weightprobe cannot yet catch, each pinned by a reproducible test.

## Use cases

- **CI gate** for model-serving infrastructure: refuse to deploy a model directory whose hash does not match the published vendor digest, or whose inventory contains executables. A ready-to-adopt gate script and GitHub Actions workflow (pinning, signature check, AI BOM and the deep tier) are in [`examples/ci/`](https://github.com/OWASP/weightprobe/tree/main/examples/ci).
- **Drift detector** for model-card-driven supply chains: alert when a fine-tune publisher silently changes the architecture between releases.
- **Adapter-presence flag:** the simplest signal for the architectural-backdoor class. A clean base does not ship `adapter.safetensors` or `adapter_model.safetensors`, and an inserted trojan does.
- **Loader-script catcher:** refuse to ingest any HuggingFace repo whose `inventory` scan flags `*.py`, `*.bat`, `*.sh`, `*.exe` and similar. This is the simplest signal against the fake-openai-privacy-filter class of attack (244k downloads in 18 hours before HiddenLayer's disclosure, May 2026).

## Known limits

These are known and deliberately not fixed in 0.5.0. Each can make a clean model fail a gate, let a change pass a check, or make a result easy to misread, so plan around it.

- **`spectral` flags clean MLX-quantised models.** It is calibrated on full-precision layouts, and the N x 32 `.scales` and `.biases` tables of a 4-bit MLX model have the bottleneck shape it scores. An unmodified `mlx-community/Llama-3.2-1B-Instruct-4bit` scores 0.578 against the 0.40 threshold and exits `1`. weightprobe prints a `NOTE` and sets `quantized_layout` in `--json`, but exempts nothing, so the deep tier of the CI gate blocks clean 4-bit models. Gate quantised models with `verify`, `files-pin`, `diff-base` and `payload-shape`. *Roadmap: a quantisation-aware `spectral`.*
- **`spectral` flags very small models.** With a hidden size of 16 or 32, ordinary matrices have the bottleneck shape: `hf-internal-testing/tiny-random-LlamaForCausalLM` (hidden size 16) scores 0.600. *Roadmap: state a minimum model size in the calibration, and refuse to score below it.*
- **`payload-shape` misses an adapter stored under standard names and shapes.** A tensor named and shaped like an ordinary slot (for example `model.layers.2.self_attn.q_proj.weight` of the model's own shape) gives it no shape signal, and it does not check layer indices or shapes against `config.json`. `verify` and `diff-base` report such an added tensor. *Roadmap: check tensor names, layer indices and shapes against `config.json`.*
- **`hash` excludes runtime config fields at the top level only.** `transformers_version`, `torch_dtype`, `dtype` and the other excluded fields still change the hash when they sit inside a nested object of a composite config, such as `text_config` or `vision_config`, so two clean checkpoints that differ only there hash differently. *Roadmap: nested exclusion would move every pin of a composite config, so it waits for the next `fingerprint_kind`.*
- **The same tensors in one file and in shards hash differently.** File layout is part of the structural hash (see above), so a re-save that merges or re-splits shards needs a new pin. *Roadmap: a layout-independent tensor inventory, also for the next `fingerprint_kind`.*
- **The signing manifest does not record whether an entry is a symlink.** It pins each entry's name, size and SHA-256 only. Replacing a pinned file with a symlink to a file of identical content, inside or outside the model directory, still verifies `VALID`. Any change to the content behind the link is a `hash_mismatch`. *Roadmap: record the entry type in a new manifest version, which needs re-signing.*
- **`rev-trigger`'s exit code is inverted.** It exits `0` when it found a trigger and `1` when it did not, the reverse of every other mode. Exit `1` means "no trigger in the top-level metadata files that could be read": a metadata file it could not read is listed (`unreadable_metadata` in `--json`, `could not read` lines in text) but does not change the code, so check that list. *Roadmap: a consistent exit-code rule for `rev-trigger`, as a breaking change.*
- **The safetensors validator is more permissive than the reference loader.** weightprobe checks that each tensor's `data_offsets` match its shape and dtype, lie inside the file and do not overlap, but it accepts gaps between tensors, bytes after the last tensor and a tensor name repeated in the header (the last entry wins), all of which the `safetensors` library rejects. Bytes hidden that way are outside the structural hash and `diff-base`. `hash` reports offset inconsistencies as a warning and still exits `0`. `files-pin` and `sign` hash whole files, so they still catch a change. *Roadmap: a strict mode that rejects every file the reference loader rejects.*
- **`mcp`'s JS/TS analysis misses a destructured or named import.** It is regex-based and flags `child_process.exec(...)` as a MEDIUM `mcp.D.js.subprocess` finding, but `const {exec} = require('child_process'); exec(...)` gives no such finding, only the LOW `mcp.D.js.precision_caveat`. A plain named import, `import { exec } from 'child_process'; exec(...)`, is missed the same way, and so is an alias, as in `const proc = require('child_process'); proc.exec(...)` or `import { exec as run } from 'child_process'`. Review JS/TS implementation files by hand. *Roadmap: resolve destructured requires, named imports and aliases in the JS analyser.*
- **`pickle-deep` parses pickle after pickle only until one fails,** as the unpickler stops there, so a pickle placed after raw bytes that do not parse is not reached. A loader that seeks past raw bytes to a later pickle could run one it does not see. The one such loader it models is `torch.load` of the legacy tar layout. py7zr writes each 7z entry to a temporary file of its own before the member cap applies, so a 7z bomb is bounded by free disk space, and py7zr holds memory of its own (a 1.5 GB member peaked at about 550 MB, and the header of 990,000 entries at 1.1 GB). zip views are found with the scanner's own zipfile, and the zipfile of another Python version can read a ZIP64 end record differently: where this one raises it is HIGH, but where both open it with different values only this one's reading is walked. *Roadmap: bound 7z extraction.*
- **`pickle-deep` recognises tensor storage by its bytes, so random storage is sometimes HIGH.** A member is storage when it does not parse as a pickle. One whose bytes happen to read as one is HIGH: a pickle protocol 2 to 5 header (`80 02` to `80 05`, 1 in 65,536 members of random uint8 data for each, 4 in 65,536 in all, of which 994 in 1,000 then fail to parse, HIGH `pickle.opcode.parse_error`), the gzip magic (`1f 8b`, 1 in 65,536, HIGH `pickle.decompress_failed.gzip`), a parse that names an import, or pickles after the first that run past the 4 MB work budget. The rate depends on where the random bytes sit. On 15,000 fixed-seed random 3 MB members of uint8, fp16 and fp32 data in torch-like zips, at the default member cap and with it lowered to 1 MB, none was HIGH. On small zips of one import-free `data.pkl` and one random member of 1.5 KB to 1 MB, 16 of 45,000 were (about 1 in 2,800, over 3 seeds, and 1 to 5 of 15,000 in a blind re-measurement): 4 by the gzip magic, 3 by `80 0N`, 1 by a random `FRAME` (since fixed), and 8 in the pickle view of the zip file itself, which reads the zip's header, the small `data.pkl` and the first KB of the member as opcodes and reaches a `STACK_GLOBAL` over values it cannot know. That view is kept: `pickle.load` with a `persistent_load` reads a zip's first bytes as a pickle, and a file that is a zip and a pickle at once is the shape it catches. A torch legacy file (one raw file, not a zip) can also be HIGH: its raw storage begins with an 8-byte element count, and a count whose first byte is `c` or `i` (`GLOBAL` or `INST`) followed by bytes that read as UTF-8, as zeros do, is read as an import, since a loader that called `pickle.load` again there would import a module. 1 of 2,000 legacy-layout files with one seed, and 1 of 12,000 over 6 other seeds, was HIGH this way. A gzip, bzip2, xz or zstd layer is written to a temporary file, up to the 1024 MB stream cap, so it needs that much free space in the temporary directory.
- **`pickle-deep` flags every TorchScript archive, archive members of Python source, and very long benign pickles.** A TorchScript zip (`torch.jit.save`) holds its code as `code/*.py` members, and a member whose first word is `class` or `import` parses as a `GLOBAL` or `INST` opcode. Every import opcode is a finding whatever its names, because a module of any name can be imported when a file of that name is on `sys.path` (`class Model(Module):` names the module `lass Model(Module):`), so no name, and no layout, is cleared. A pickle of more than 16,000,000 opcodes, such as a list of about 15 million Python ints, or an archive of more than about 320,000 entries (a 7z of more than about 94,000), is HIGH `pickle.scan_budget_exceeded`. An `.npy` of a structured or subarray dtype, or of a platform size such as `f16`, is HIGH `pickle.npy_not_storage`, though numpy reads it as a plain array. A plain `pickle.dumps` of a torch tensor or storage (not `torch.save`) names `torch.storage._load_from_bytes`, which is not allowed, so it is HIGH.

The module docstrings list each mode's other blind spots.

## Roadmap

**Planned:**

- A PyTorch backend for `scan` and `live-probe`, so they run off Apple Silicon. The `scan` threshold will be re-calibrated on that path before it ships.
- A consistent exit-code rule for `rev-trigger`.
- Resolve destructured requires, named imports and aliases in the JS analyser of `mcp` sub-check D.
- From the H5\* report: cryptographic verification of OpenSSF sigstore bundles in `mcp` sub-check B (currently presence-only), an AST-based JS/TS analyzer for `mcp` sub-check D (currently regex-only, with an explicit precision-caveat finding), byte-pattern signatures for known evasion idioms (bytes-indirection module-name assembly), and recursive detection of nested pickles in BINBYTES blobs (with an FP-rate evaluation against a real-model corpus).
- Further out: data-flow analysis for `mcp` sub-check D (to close the `importlib` plus bytes-indirection gap), loader-integration hooks for deferred-execution pickle attacks, a `wheel-verify` mode (Python wheel integrity against PyPI sigstore, for the LiteLLM supply-chain class) and an `agent-skill` mode (HF and ClawHub agent skill scanning).

## Defensive Component

weightprobe is **defence in depth**, not a complete defence. Every detection mode has documented blind spots (see [Known limits](https://github.com/OWASP/weightprobe/blob/main/README.md#known-limits), the module docstrings and the [H5\* report](https://github.com/OWASP/weightprobe/blob/main/tests/corpus/v0.3/h5_adversarial/H5_REPORT.md)). Defenders should layer:

1. **weightprobe:** ingest-time structural attestation (this tool)
2. **OpenSSF Model Signing:** provenance attestation
3. **OWASP AIBOM:** component inventory
4. **Microsoft AGT or equivalent:** MCP runtime governance
5. **Sandboxed unpicklers:** deferred-execution mitigation for pickle
6. **StateLens:** runtime prompt screening from the model's hidden states
7. **Behavioural monitoring:** the catch-all for "we missed something"

Any single layer can be evaded. The whole stack is hard to evade.

## Contributing and security

See [CONTRIBUTING.md](https://github.com/OWASP/weightprobe/blob/main/CONTRIBUTING.md). Every commit needs a DCO sign-off (`git commit -s`). Report vulnerabilities as described in [security.md](https://github.com/OWASP/weightprobe/blob/main/security.md), not in a public issue. This project follows the [Code of Conduct](https://github.com/OWASP/weightprobe/blob/main/CODE_OF_CONDUCT.md).

## Citing weightprobe

Cite the repository:

```
B. Das, "OWASP weightprobe: ingest-time supply-chain defence for AI artifacts",
software, Apache-2.0, 2026. https://github.com/OWASP/weightprobe
```

See [CITATION.cff](https://github.com/OWASP/weightprobe/blob/main/CITATION.cff), which GitHub reads for the **Cite this repository** button.

## History

weightprobe was initially built by Bodhisattva Das while working at RUDRA Cybersecurity.

## License

Apache License 2.0. See [LICENSE](https://github.com/OWASP/weightprobe/blob/main/LICENSE) and [NOTICE](https://github.com/OWASP/weightprobe/blob/main/NOTICE). If you redistribute weightprobe or a derivative of it, the Apache License requires you to carry the attribution in NOTICE with it.

Versions 0.1.0 through 0.4.0 were released under the MIT License, and those releases remain available under MIT.
