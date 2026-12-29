# weightprobe v0.3 — pickle-deep calibration corpus

Test data for the `weightprobe pickle-deep` mode. Used by `tests/test_pickle_deep_corpus.py` to verify the v0.3 spec §4.4 trust gates:

- **TP target:** ≥4/5 (95%) on attack samples
- **FP target:** 0/5 on clean samples

## Discipline

Every research-only attack sample invokes **harmless commands** (`echo SIMULATED_ATTACK_TEST_MARKER`) rather than actual exfil / RCE. Even if accidentally loaded with `pickle.load(...)`, the worst that happens is a printed marker string. No network calls, no real malware, no destructive file writes.

## Clean samples (`clean/`)

3 samples covering common safe pickle shapes. Expected: zero HIGH or MEDIUM findings.

| Sample | Content | Tests |
|---|---|---|
| `01_dict.pkl` | Plain Python dict with nested types | builtins allow-list |
| `02_list_of_tuples.pkl` | Nested list/tuple structure | builtins allow-list (tuples) |
| `03_ordereddict.pkl` | `collections.OrderedDict` | `collections.*` allow-list |

## Research-only attack samples (`research/`)

5 samples covering the nullifAI bypass class + classic malicious pickle shapes.

| Sample | Compression | Malicious target | Catches |
|---|---|---|---|
| `01_raw_os_system.pkl` | none (raw pickle) | `os.system` | `pickle.opcode.stack_global_unsafe` HIGH |
| `02_nullifai_7z_subprocess.pkl.7z` | **7z** (nullifAI class — bypasses HF picklescan) | `subprocess.run` | `pickle.opcode.stack_global_unsafe` HIGH |
| `03_gzip_subprocess.pkl.gz` | gzip | `subprocess.run` | `pickle.opcode.stack_global_unsafe` HIGH |
| `04_nested_tar_gz_os_system.tar.gz` | tar.gz (multi-layer) | `os.system` | `pickle.opcode.stack_global_unsafe` HIGH (walks gzip → tar → pickle) |
| `05_xz_eval.pkl.xz` | XZ/lzma | `builtins.eval` | `pickle.opcode.stack_global_unsafe` HIGH |

## Reproduce

```bash
cd weightprobe   # the repository root
.venv/bin/python tests/corpus/v0.3/pickle/generate.py
.venv/bin/python -m pytest tests/test_pickle_deep_corpus.py -v
```

The generator script `generate.py` is the canonical provenance record — re-running it deterministically reproduces every sample byte-for-byte (modulo pickle protocol stability).

## What pickle-deep does NOT catch (also documented in module docstring)

- **Encrypted pickles** — defender's loader is the right place to refuse.
- **Deferred-execution attacks** — pickles that look legitimate to opcode scan but trigger harmful behaviour at load time via legitimate-looking operations.
- **Custom torch operators that wrap dangerous calls inside an allowed op type** — mitigated partially by flagging ALL GLOBAL outside the allow-list (deny-by-default), but a sophisticated attacker could craft a pickle whose top-level structure passes while inner calls invoke harm.
- **Compression formats not yet recognised by header magic**: such input is not scanned. It is reported as HIGH `pickle.unrecognised_input`, which fails the default gate, rather than accepted.
- **Concatenated pickle streams** — only the first pickle in a multi-document stream is scanned.

## Allow-list philosophy

Deny-by-default. We allow a small set of common, well-known safe modules (Python builtins primitives, `collections.*`, `torch.*` core for `state_dict` reconstruction, `numpy.core.multiarray.*` for tensor reconstruction). **Anything else is FLAGGED.**

Why this is the right default: the false-positive cost is that defenders see HIGH findings for legitimate models using uncommon modules, and choose either to (a) review and accept, (b) locally extend the allow-list. The false-negative cost of an allow-everything approach is RCE.

## Provenance and license

All samples in this corpus are licensed under the weightprobe repo's license (Apache-2.0; MIT in 0.4.0 and earlier). They are reconstructions for *defensive research*, modelled exclusively on PUBLIC reporting of the nullifAI bypass class and classic malicious-pickle attack shapes. They contain no real attacker artifacts.

Last verified: 2026-06-12 against weightprobe v0.3.0.dev0.
