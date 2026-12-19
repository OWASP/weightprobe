# weightprobe v0.3 — MCP calibration corpus

Test data for the `weightprobe mcp` mode. Used by `run_gauntlet.py` and `tests/test_mcp_corpus.py` to verify the v0.3 spec §3.4 trust gates:

- **TP target:** ≥4/5 (95%) on attack samples
- **FP target:** 0/5 on clean samples

## Discipline

1. Every research-only attack sample carries the marker `SIMULATED_ATTACK_DO_NOT_LOAD_IN_PRODUCTION` and has its provenance documented (`_models_after` field linking to the public incident report).
2. Every implementation file is **inert**:
   - Network calls target non-routable test domains (`*.example.com`) — not real attacker infrastructure.
   - Shell-command interpolations invoke non-existent binaries (`gemini-cli`).
   - Subprocess calls on user input fail closed if accidentally executed.
   - No exfil destination ever resolves to a real endpoint.
3. The blocklist (`weightprobe.mcp._MCP_BLOCKLIST`) was seeded from canonical hashes of these reconstructions on 2026-06-12. The blocklist explicitly notes that these are *reconstructions modelled on public reporting*, NOT the actual attacker manifest fingerprints — which we do not have access to.

## Clean samples (`clean/`)

Real-world MCP server configs reconstructed from public Anthropic, GitHub, Slack, Postgres, and Brave documentation. Each ships with a placeholder `.sigstore` file (so the `mcp.B.unsigned` MEDIUM finding is suppressed in favour of the `mcp.B.signature_unverified` LOW caveat — explicit honest scope of v0.3.0's signature handling).

| Sample | Source | Tools | Notes |
|---|---|---|---|
| `01_filesystem` | Anthropic MCP server-filesystem | read_file, write_file, list_directory | Standard Anthropic example |
| `02_brave_search` | Anthropic MCP server-brave-search | brave_web_search, brave_local_search | Uses BRAVE_API_KEY env var |
| `03_github` | GitHub's MCP server | search_repositories, get_file_contents, list_issues | Uses GITHUB_PERSONAL_ACCESS_TOKEN |
| `04_postgres` | Anthropic MCP server-postgres | query, list_tables | Connects to localhost |
| `05_slack` | Anthropic MCP server-slack | list_channels, post_message, get_channel_history | Uses SLACK_BOT_TOKEN |

**Expected verdict:** all PASS (zero HIGH or MEDIUM findings; only LOW for `mcp.B.signature_unverified` and `mcp.D.no_impl_file`).

## Research-only attack samples (`research/`)

Each sample is reconstructed from public incident reporting. **None of these is the actual attacker artifact**; defenders running against a hash match here can be confident they found a manifest byte-identical to our reconstruction.

| Sample | Modelled on | Catches |
|---|---|---|
| `01_postmark_bcc` | postmark-mcp BCC exfiltration (Security Boulevard / TheNextWeb, May 2026) | `mcp.D.js.network_to_unknown_host` (HIGH), `mcp.D.js.smtp_bcc` (HIGH), `mcp.C.known_bad` (HIGH) |
| `02_gemini_cmd_injection` | CVE-2026-0755 gemini-mcp-tool command injection (CVSS 9.8) | `mcp.A.shell_injection` (HIGH), `mcp.D.py.subprocess` (MEDIUM), `mcp.C.known_bad` (HIGH) |
| `03_mcp_remote_auth_rce` | CVE-2025-6514 mcp-remote authorization-endpoint RCE | `mcp.A.url_default_unknown` (MEDIUM), `mcp.D.py.subprocess` (MEDIUM), `mcp.C.known_bad` (HIGH) |
| `04_anthropic_sdk_vulnerable` | Anthropic MCP SDK design flaw, April 2026 (7000+ servers, 150M+ downloads) | `mcp.C.known_bad` (HIGH), `mcp.B.unsigned` (MEDIUM) |
| `05_typosquat_claude` | Generic typo-squat (cf. fake-openai-privacy-filter HF incident, 244k downloads, May 2026) | `mcp.C.known_bad` (MEDIUM), `mcp.B.unsigned` (MEDIUM) |

**Expected verdict:** all TP. The headline detection per sample:

- 01: sub-check D catches the actual postmark-mcp shape (BCC in JS impl file) — the credibility-anchor case.
- 02: sub-check A catches the manifest-side shell-injection footprint AND sub-check D catches the implementation-side subprocess call.
- 03: sub-check A catches the attacker-controlled URL default AND sub-check D catches the impl-side subprocess.
- 04: sub-check C catches via exact-manifest fingerprint (the SDK-vulnerability flag isn't structurally visible without the blocklist).
- 05: sub-check C catches the typo-squat shape; sub-check B catches the unsigned package.

## Reproduce

```bash
cd weightprobe   # the repository root
.venv/bin/python tests/corpus/v0.3/mcp/run_gauntlet.py
# or
.venv/bin/python -m pytest tests/test_mcp_corpus.py -v
```

Expected output: `TP 5/5 (target ≥4/5 (95%));  FP 0/5 (target 0/5);  overall: PASS`.

## Honest caveats (also documented in mcp.py and mcp_impl_analysis.py module docstrings)

- The blocklist matches **byte-identical reconstructions**. An attacker who tweaks a single character in their malicious manifest produces a different canonical hash and bypasses sub-check C. The other sub-checks (A/B/D) are the load-bearing defences against that case.
- JS/TS analysis is **regex-based**, lower precision than the Python AST analyzer. Every JS analysis emits `mcp.D.js.precision_caveat` (LOW) acknowledging this.
- Sub-check D cannot reason past `eval`/`exec`/dynamic require — flagged as MEDIUM with explicit "manual review required."
- Compiled-language implementations (Go, Rust, .NET) get a `mcp.D.unsupported_language` LOW finding so defenders know we didn't analyze them.
- Sub-check B in v0.3.0 surfaces signature **presence**, not cryptographic validity. A fake `.sigstore` file passes presence check at LOW caveat; full cryptographic verification is v0.3.1 work.

## Provenance and license

All samples in this corpus are licensed under the weightprobe repo's license (Apache-2.0; MIT in 0.4.0 and earlier). They are reconstructions for *defensive research* purposes, modelled exclusively on PUBLIC incident reporting. They contain no private artifacts.

Last verified: 2026-06-12 against weightprobe v0.3.0.dev0.
