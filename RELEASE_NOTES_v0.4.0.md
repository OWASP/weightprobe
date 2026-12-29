# weightprobe v0.4.0

**Release date:** 2026-11-24
**Tag:** `v0.4.0`
**Install:** `pip install weightprobe==0.4.0`

> **This is a correctness release, and two of its findings are about weightprobe itself giving false assurance.** On a WebLLM, ONNX or GGUF model directory, `sign` pinned the configs and the tokenizer and **none of the weights**, while `verify-signed` reported `VALID`. Separately, a safetensors file with an inflated header length was inventoried as containing **no tensors**, with no error. Both are fail-open, in a tool whose job is to fail closed.

## Action required if you use `sign` / `verify-signed`

Manifests produced by 0.2.0 or 0.3.0 **did not cover weight files** on any
layout whose weights are not `.safetensors`. If you signed a model and relied
on that signature:

```bash
pip install --upgrade weightprobe
weightprobe sign <model_dir> --key <your_key>   # regenerate
```

Then confirm the manifest now names your weight files. A 9-file MLC directory
that previously pinned 2 files should now pin all 9.

**Structural hashes also change.** `fingerprint_kind` moves from
`structural-v1` to `structural-v2`, so digests recorded by 0.3.0 and earlier
will not match. Re-baseline any pinned hashes.

## TL;DR

Six defects, surfaced by the maintainer's audit of 0.3.0 and fixed here (corrected 2026-12-24: this said "an external audit", but the audit was the maintainer's own). Each was
reproduced against the released code *before* being fixed, because a
regression test never seen to fail is not a regression test.

- 🔓 **`sign` pinned no weights on common layouts.** A suffix allow-list of `{.safetensors, .json, .txt, .tokenizer, .model}` silently skipped `params_shard_*.bin` (MLC/WebLLM), `.onnx`, `.onnx_data`, `.gguf` and PyTorch `.bin`. Measured: a 9-file directory pinned **2 files**, and editing `params_shard_0.bin` left the manifest **byte-identical**. Now a deny-list — every file is hashed except weightprobe's own manifest and signature, `.DS_Store`, and `.git` / `.cache` / `__pycache__` / `.ipynb_checkpoints`. **Breaking.**
- 🔓 **The safetensors header read failed open.** A declared-long header with a short body returned `{}` and no error, and every caller reads `{}` as *"this file contains no tensors"* — so a shard whose header length was merely inflated inventoried as clean. Now bounded by the format's 100 MB cap and the file's own length, with `ValueError` on anything malformed.
- 📋 **The AIBOM was not a file inventory.** `hashes[]` was truncated to five entries with the filenames dropped. Measured on a 7-shard checkpoint: 9 files pinned, **5 unnamed digests emitted, 4 files absent entirely**. Each file is now a nested CycloneDX `file` component with its own name, size and digest.
- 🔑 **The structural hash ignored the shard index.** Remapping which tensor lives in which shard — without touching a shard — left the hash unchanged. `model.safetensors.index.json` is now part of the fingerprint. **Breaking.**
- 🔎 **Adapter detection missed the PEFT convention.** `has_adapter` checked only `adapter.safetensors`, so it read `False` for `adapter_model.safetensors` — the HuggingFace convention, which `inventory.py` already knew about, and a flag the AIBOM publishes.
- 🧮 **`data_offsets` is now validated.** Offsets are checked against the declared shape and dtype, against the data section's bounds, and for overlap between tensors. Previously parsed and never checked: a shard declaring shape `[1000, 1000]` float32 with `data_offsets [0, 8]` was accepted by every stage. **Breaking** (a stale version literal inside the fingerprint was removed at the same time).

## Why defect 1 survived two releases

The signing test fixture only ever created `.safetensors` and `config.json` —
**both inside the allow-list that was the bug.** The suite could not see the
defect by construction, and no amount of running it would have helped. The
new fixtures use the weight formats the tool actually meets in the field.

A smaller instance of the same trap turned up while writing the
before-and-after probes: the first one could not reproduce the AIBOM
truncation, because under the old allow-list its fixture pinned only two
files, so `[:5]` never engaged. It took a sharded checkpoint to show it.

## Known limitations

- **A valid JSON header of many short keys still expands about 18x** when
  parsed, and `json.loads` offers no way to bound that, so the format's
  100 MB header cap admits roughly 1.8 GB of peak memory. Lowering the cap
  below the format's own limit would reject valid files. Top-level arrays,
  the cheaper ~26x payload, are rejected before parsing.
- `data_offsets` problems are **reported, not raised.** An inconsistent
  offset table is a finding about the file, not a structural difference
  between two models, so `weightprobe hash` prints them and `--json` carries
  them under `offset_problems`.
- The `mlx`-backed modes (`scan`, `live-probe`, `spectral`, `diff-base`)
  still require `pip install "weightprobe[runtime]"` on Apple Silicon.

## Tests

18 new regression tests, one per defect plus positive controls. Full suite
**223 passed** with all hard dependencies installed; the 7 remaining failures
are all the optional `mlx` extra.
