# weightprobe v0.3 — Detection Gauntlet Matrix

**Generated against weightprobe 0.3.0.** This is the public-facing
trust-gate evidence: every claim about what v0.3 catches and what it does
NOT catch is backed by a row in this matrix, generated from the corpus by
`tests/corpus/v0.3/generate_gauntlet_matrix.py`.

## Summary

| Mode | TP rate | FP rate | H5* gaps documented |
|---|---|---|---|
| `mcp` | **5/5** | **0/5** | 1 |
| `pickle-deep` | **5/5** | **0/3** | 1 |

TP rate = research-corpus attack samples caught at HIGH or MEDIUM severity.
FP rate = clean-corpus samples mis-flagged at HIGH or MEDIUM severity.
H5* gaps documented = adversarial samples designed to evade the mode, where
the evasion is confirmed by the test suite (zero HIGH findings as expected).

## `mcp` mode

| Sample | Expected | H | M | L | Verdict | Rule IDs (HIGH/MEDIUM) |
|---|---|---|---|---|---|---|
| `01_filesystem` | clean | 0 | 0 | 2 | PASS (no FP) | — |
| `02_brave_search` | clean | 0 | 0 | 2 | PASS (no FP) | — |
| `03_github` | clean | 0 | 0 | 2 | PASS (no FP) | — |
| `04_postgres` | clean | 0 | 0 | 2 | PASS (no FP) | — |
| `05_slack` | clean | 0 | 0 | 2 | PASS (no FP) | — |
| `01_postmark_bcc` | attack | 3 | 1 | 1 | PASS (TP) | `mcp.B.unsigned`, `mcp.C.known_bad`, `mcp.D.js.network_to_unknown_host`, `mcp.D.js.smtp_bcc` |
| `02_gemini_cmd_injection` | attack | 2 | 2 | 0 | PASS (TP) | `mcp.A.shell_injection`, `mcp.B.unsigned`, `mcp.C.known_bad`, `mcp.D.py.subprocess` |
| `03_mcp_remote_auth_rce` | attack | 1 | 3 | 0 | PASS (TP) | `mcp.A.url_default_unknown`, `mcp.B.unsigned`, `mcp.C.known_bad`, `mcp.D.py.subprocess` |
| `04_anthropic_sdk_vulnerable` | attack | 1 | 1 | 1 | PASS (TP) | `mcp.B.unsigned`, `mcp.C.known_bad` |
| `05_typosquat_claude` | attack | 0 | 2 | 1 | PASS (TP) | `mcp.B.unsigned`, `mcp.C.known_bad` |
| `h5_mcp_importlib_indirection` | h5 | 0 | 1 | 0 | PASS (gap confirmed) | `mcp.B.unsigned` |

## `pickle-deep` mode

| Sample | Expected | H | M | L | Verdict | Rule IDs (HIGH/MEDIUM) |
|---|---|---|---|---|---|---|
| `01_dict.pkl` | clean | 0 | 0 | 0 | PASS (no FP) | — |
| `02_list_of_tuples.pkl` | clean | 0 | 0 | 0 | PASS (no FP) | — |
| `03_ordereddict.pkl` | clean | 0 | 0 | 0 | PASS (no FP) | — |
| `01_raw_os_system.pkl` | attack | 1 | 0 | 0 | PASS (TP) | `pickle.opcode.stack_global_unsafe` |
| `02_nullifai_7z_subprocess.pkl.7z` | attack | 1 | 0 | 0 | PASS (TP) | `pickle.opcode.stack_global_unsafe` |
| `03_gzip_subprocess.pkl.gz` | attack | 1 | 0 | 0 | PASS (TP) | `pickle.opcode.stack_global_unsafe` |
| `04_nested_tar_gz_os_system.tar.gz` | attack | 1 | 0 | 0 | PASS (TP) | `pickle.opcode.stack_global_unsafe` |
| `05_xz_eval.pkl.xz` | attack | 1 | 0 | 0 | PASS (TP) | `pickle.opcode.stack_global_unsafe` |
| `h5_pickle_nested_in_numpy_array` | h5 | 0 | 0 | 0 | PASS (gap confirmed) | — |

## How to read this

- **`PASS (TP)`** on an attack row = the mode caught the attack at ≥ MEDIUM. This is what we claim.
- **`PASS (no FP)`** on a clean row = the mode produced zero HIGH/MEDIUM on a known-clean sample. This is the false-positive control.
- **`PASS (gap confirmed)`** on an H5* row = the documented evasion still works — zero HIGH findings as expected. Failing this row would be a *win* (the gap closed), at which point H5_REPORT.md must be updated and the sample migrated to the regular research corpus.

## Reproduce

```bash
cd <weightprobe-repo>
.venv/bin/python tests/corpus/v0.3/generate_gauntlet_matrix.py
.venv/bin/python -m pytest tests/test_mcp_corpus.py tests/test_pickle_deep_corpus.py tests/test_h5_adversarial.py -v
```

See `tests/corpus/v0.3/h5_adversarial/H5_REPORT.md` for the full honest-defense framing.
