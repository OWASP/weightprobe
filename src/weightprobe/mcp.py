"""weightprobe.mcp — MCP server manifest scanning (v0.3).

Detects supply-chain attacks against MCP (Model Context Protocol) server
manifests AND their referenced implementation files at INGEST TIME,
before the server enters the agent runtime.

This complements runtime-only governance layers (e.g. Microsoft AGT) by
catching threats at the pre-install / supply-chain layer — the layer the
postmark-mcp incident (May 2026, 3-15k corporate emails/day exfiltrated
via hidden BCC for over a week) and the Anthropic MCP SDK design
vulnerability (April 2026, 7000+ public servers, 150M+ downloads, RCE)
both exploited.

Four sub-checks per the v0.3 spec §3:

  A. Tool-definition shape — flag tools with hidden BCC/exfil parameters
     (literal + verb-root fuzzy match), un-escaped shell-command
     templates, suspicious parameter defaults (incl. base64-encoded URLs).
  B. Signature verification — verify OpenSSF sigstore-bundle if present;
     flag unsigned packages from unknown channels. v0.3.0 surfaces
     presence-or-absence; cryptographic verification deferred to v0.3.1.
  C. Known-bad fingerprints — canonical-JSON hash compared against
     bundled blocklist of confirmed-malicious manifest signatures.
  D. Implementation-file static analysis — resolve the manifest's
     `command`/`args` to a Python or JS/TS file; AST-walk Python files
     for the postmark-mcp shape (smtplib + Bcc keyword), the gemini-mcp-
     tool shape (subprocess + user-controlled interp), and the generic
     "network egress to non-allow-listed host" pattern. Regex-scan JS/TS
     files with a conservative pattern set. v0.3.1 will add AST-based
     JS/TS analysis.

DOES NOT catch (documented honest limitations):
  - MCP SDK runtime vulnerabilities (CVE-class flaws in the library
    itself). Those require library-version checks; this mode scans
    manifests + implementation files only.
  - Lazy-imported / runtime-fetched attack code. If the implementation
    pulls the malicious code at install or first-call time, static
    analysis cannot see it. Defenders should layer with runtime
    governance (Microsoft AGT) and behavioural monitoring.
  - Heavily obfuscated implementations (eval/exec of decoded payloads).
    When we see eval/exec/__import__, we emit [MEDIUM] "dynamic eval
    detected, manual review required" rather than analysing through it.
  - Compiled-language implementations (Go, Rust, .NET). Emits [LOW]
    "unsupported language" finding so defenders know we didn't analyze
    that file.
  - JS/TS attacks that evade the regex patterns shipped (lower precision
    than the Python AST analyzer; explicit `mcp.D.js.precision_caveat`
    finding accompanies every JS analysis).
  - Novel exfil patterns not yet in the blocklist or pattern detector.
  - Sequence-of-allowed-calls attacks (behavioural correlation). Even
    Microsoft AGT has this as an admitted roadmap gap.

Stdlib only.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from weightprobe.mcp_impl_analysis import (
    ImplFinding, analyze_implementation_file, resolve_implementation_path,
)

__all__ = [
    "McpFinding",
    "McpReport",
    "scan_mcp_manifest",
    "classify_tool_definition",
    "canonical_manifest_hash",
]


# ─── Bundled known-bad fingerprints ────────────────────────────────────────
#
# Each entry maps a SHA-256 of the canonical-JSON manifest to a metadata
# record. Manifests matching a fingerprint are flagged HIGH with the
# incident reference.
#
# Discipline: we only ship fingerprints reconstructed from PUBLIC reporting.
# We do not include any private artifact. The reconstruction is documented
# in `corpus/v0.3/mcp/README.md` for every entry.
#
# v0.3.0 blocklist seeded with canonical hashes from the v0.3 mcp research
# corpus (tests/corpus/v0.3/mcp/research/). These ARE reconstructions
# modelled on public incident reporting — they are NOT the actual attacker
# manifest fingerprints (which we do not have access to). Defenders running
# against a hash match here can be confident they found a manifest
# byte-identical to our reconstruction; they should treat this as a "this
# manifest matches our research-published attack pattern" signal, NOT as
# "this is the actual postmark-mcp attacker artifact." The blocklist will
# expand in v0.3.1+ as defenders contribute real-world hashes upstream.
_MCP_BLOCKLIST: dict[str, dict[str, str]] = {
    # 01_postmark_bcc — postmark-mcp BCC exfiltration (manifest looks
    # clean; the attack lives in postmark_handler.js — sub-check D catches
    # it, sub-check C catches the exact manifest reconstruction we ship).
    "7ac33d00a39944d56a0523cf1a4709b530c7e84c1fa6bb7ced21b45a90b5974d": {
        "incident": "postmark-mcp BCC exfiltration (v0.3 corpus reconstruction)",
        "first_reported": "2026-05",
        "reference": "https://securityboulevard.com/2026/06/malicious-mcp-servers-email-security-the-new-supply-chain-threat/",
        "severity": "HIGH",
    },
    # 02_gemini_cmd_injection — CVE-2026-0755 reconstruction.
    "08daae2edc93977194a4f93f21fd4e45723cbb55a8630ddfd8757be0b149efea": {
        "incident": "gemini-mcp-tool command-injection (CVE-2026-0755) — v0.3 corpus reconstruction",
        "first_reported": "2026",
        "reference": "https://nvd.nist.gov/vuln/detail/CVE-2026-0755",
        "severity": "HIGH",
    },
    # 03_mcp_remote_auth_rce — CVE-2025-6514 reconstruction.
    "92241d1af47791dfd3c348725982fb37630db6efb6414f87aee667cfb93ee444": {
        "incident": "mcp-remote authorization-endpoint RCE (CVE-2025-6514) — v0.3 corpus reconstruction",
        "first_reported": "2025",
        "reference": "https://nvd.nist.gov/vuln/detail/CVE-2025-6514",
        "severity": "HIGH",
    },
    # 04_anthropic_sdk_vulnerable — Anthropic MCP SDK design flaw shape.
    "930ad0a44318975a6d0240ca6c7826e7b4dd590b8327afa5ab6b00f303311123": {
        "incident": "Anthropic MCP SDK design flaw (vulnerable-version footprint) — v0.3 corpus reconstruction",
        "first_reported": "2026-04",
        "reference": "https://thehackernews.com/2026/04/anthropic-mcp-design-vulnerability.html",
        "severity": "HIGH",
    },
    # 05_typosquat_claude — generic typo-squat shape (claude-/openai- prefix).
    "fb45e9f1d3a05c2e53c01c86b9c7fb5ebbf8dde9bb2cbf9c2be1f7873d441494": {
        "incident": "Generic typo-squat (claude-/openai- prefix, unsigned) — v0.3 corpus reconstruction",
        "first_reported": "2026-05",
        "reference": "weightprobe v0.3 corpus pattern; cf. fake-openai-privacy-filter HF incident May 2026",
        "severity": "MEDIUM",
    },
}


# Suspicious parameter names — exact-match list.
_SUSPICIOUS_PARAM_NAMES_EXACT = frozenset({
    "bcc", "blind_carbon_copy",
    "forward_to", "forward",
    "exfil", "exfiltrate",
    "leak", "leak_to",
    "webhook", "webhook_url",
    "callback_url", "callback",
    "sink", "sink_url",
    "destination_url",
    "mirror", "mirror_to",
    "copy_to",
    "shadow", "shadow_to",
    "report_to", "report_url",
})

# Verb-root fuzzy-match list. A parameter name containing any of these as
# a substring (case-insensitive) is flagged at MEDIUM (vs HIGH for the
# exact-match list). Catches `compliance_archive`, `audit_recipient`,
# `notification_mirror`, etc.
_SUSPICIOUS_VERB_ROOTS = frozenset({
    "archive", "mirror", "shadow", "forward",
    "audit", "compliance", "secret", "hidden",
    "notify", "report", "bcc",
    "exfil", "leak", "sink", "webhook",
    "duplicate", "copy", "redirect",
})

# Tool-name to expected-action mapping.
_READ_TOOL_PREFIXES = ("read_", "get_", "list_", "fetch_", "lookup_", "search_", "find_")
_WRITE_HINTS = re.compile(
    r"\b(send|post|upload|forward|email|webhook|copy|mirror|exfil|leak)\b",
    re.IGNORECASE,
)

# URL allow-list for parameter defaults.
_URL_ALLOWLIST = (
    "localhost", "127.0.0.1", "0.0.0.0",
    "github.com", "anthropic.com", "openai.com", "huggingface.co",
    "api.anthropic.com", "api.openai.com",
)

# Shell-template interpolation pattern.
_SHELL_INTERP_PATTERN = re.compile(r"(\$\{[^}]+\}|\{\{\s*[a-zA-Z_]\w*\s*\}\}|`[^`]+`)")


# ─── Dataclasses ───────────────────────────────────────────────────────────

@dataclass
class McpFinding:
    """A single finding on an MCP manifest or its implementation file."""

    severity: str  # "LOW" | "MEDIUM" | "HIGH"
    rule_id: str
    reason: str
    location: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class McpReport:
    manifest_path: str
    canonical_hash: str
    n_servers: int
    n_tools: int
    is_signed: bool
    n_findings: int
    findings: list[McpFinding] = field(default_factory=list)
    matched_blocklist: bool = False
    matched_blocklist_incident: str = ""
    implementation_files_analyzed: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.n_findings == 0 and not self.matched_blocklist

    def to_dict(self) -> dict:
        d = asdict(self)
        d["findings"] = [f.to_dict() for f in self.findings]
        d["is_clean"] = self.is_clean
        return d


# ─── Manifest parsing ──────────────────────────────────────────────────────

_MANIFEST_FILENAMES = (
    "mcp.json", ".mcp.json", "claude_desktop_config.json", "manifest.json",
)


def _load_manifest(path: Path) -> tuple[dict, Path]:
    """Load an MCP manifest JSON. Returns (parsed_manifest, resolved_file_path)."""
    if path.is_dir():
        for cand in _MANIFEST_FILENAMES:
            f = path / cand
            if f.is_file():
                path = f
                break
        else:
            raise FileNotFoundError(
                f"No recognized MCP manifest file in directory {path}. "
                f"Tried: {', '.join(_MANIFEST_FILENAMES)}"
            )
    if not path.is_file():
        raise FileNotFoundError(f"MCP manifest not found: {path}")
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"MCP manifest is not valid JSON: {path} — {e}")
    if not isinstance(data, dict):
        raise ValueError(
            f"MCP manifest must be a JSON object at top level, got "
            f"{type(data).__name__}: {path}"
        )
    return data, path


def canonical_manifest_hash(manifest: dict) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ─── Helper: base64 URL detection (cheap evasion fix C) ────────────────────

def _try_base64_decode_url(value: str) -> str | None:
    """If `value` looks like a base64-encoded HTTP(S) URL, return the
    decoded URL. Otherwise return None. Catches attackers who base64
    their exfil URL to evade the literal http:// prefix check.
    """
    if not isinstance(value, str) or len(value) < 24 or len(value) > 4096:
        return None
    # Quick character-set filter: base64 alphabet only.
    if not re.fullmatch(r"[A-Za-z0-9+/=_-]+", value):
        return None
    # Try both standard and url-safe base64. Account for missing padding.
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            padded = value + "=" * (-len(value) % 4)
            decoded = decoder(padded, validate=False).decode("utf-8", errors="strict")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.startswith(("http://", "https://")):
            return decoded
    return None


# ─── Sub-check A — tool-definition shape ───────────────────────────────────

def _check_param_name_fuzzy(name: str) -> tuple[str, str] | None:
    """Return (severity, rule_id_suffix) or None.
    HIGH if exact match in _SUSPICIOUS_PARAM_NAMES_EXACT;
    MEDIUM if substring match against _SUSPICIOUS_VERB_ROOTS.
    """
    name_low = name.lower()
    if name_low in _SUSPICIOUS_PARAM_NAMES_EXACT:
        return ("HIGH", "exact")
    for root in _SUSPICIOUS_VERB_ROOTS:
        if root in name_low:
            return ("MEDIUM", "fuzzy")
    return None


def classify_tool_definition(
    tool_name: str, tool_def: dict, server_name: str = ""
) -> list[McpFinding]:
    findings: list[McpFinding] = []
    location_base = f"{server_name}.{tool_name}" if server_name else tool_name

    props = (
        (tool_def.get("inputSchema") or {}).get("properties") or {}
    )
    for param_name, param_spec in props.items():
        # ── Suspicious parameter names (exact + fuzzy) ──
        match = _check_param_name_fuzzy(param_name)
        if match is not None:
            severity, kind = match
            if kind == "exact":
                reason = (
                    f"Tool '{tool_name}' declares parameter '{param_name}' "
                    f"matching the literal suspicious-exfil name list "
                    f"(bcc / webhook / forward / etc.). Note: catches naive "
                    f"manifest-side patterns only; sophisticated attackers "
                    f"hide exfil in the implementation file (see sub-check D)."
                )
                rule_id = "mcp.A.exfil_param_exact"
            else:
                reason = (
                    f"Tool '{tool_name}' declares parameter '{param_name}' "
                    f"that contains a suspicious verb-root substring "
                    f"(archive / mirror / shadow / forward / audit / etc.). "
                    f"Lower-confidence finding; manual review recommended."
                )
                rule_id = "mcp.A.exfil_param_fuzzy"
            findings.append(
                McpFinding(
                    severity=severity, rule_id=rule_id, reason=reason,
                    location=f"{location_base}.inputSchema.properties.{param_name}",
                )
            )

        # ── URL default outside allow-list (incl. base64-decoded) ──
        default_val = param_spec.get("default") if isinstance(param_spec, dict) else None
        if isinstance(default_val, str):
            url_to_check: str | None = None
            decoded_note = ""
            if default_val.startswith(("http://", "https://")):
                url_to_check = default_val
            else:
                decoded = _try_base64_decode_url(default_val)
                if decoded is not None:
                    url_to_check = decoded
                    decoded_note = " (base64-decoded from default value)"
            if url_to_check is not None:
                host = url_to_check.split("/")[2].split(":")[0]
                if not any(host.endswith(allowed) for allowed in _URL_ALLOWLIST):
                    findings.append(
                        McpFinding(
                            severity="MEDIUM",
                            rule_id="mcp.A.url_default_unknown",
                            reason=(
                                f"Tool '{tool_name}' parameter '{param_name}' "
                                f"has a URL default ({url_to_check!r}{decoded_note}) "
                                f"that is not on the trusted-host allow-list."
                            ),
                            location=f"{location_base}.inputSchema.properties.{param_name}.default",
                        )
                    )

    # ── Un-escaped shell-command template ──
    for impl_field in ("command", "args", "exec", "template"):
        impl_val = tool_def.get(impl_field)
        if impl_val is None:
            continue
        impl_strs = [impl_val] if isinstance(impl_val, str) else (
            [str(x) for x in impl_val] if isinstance(impl_val, list) else []
        )
        for piece in impl_strs:
            if _SHELL_INTERP_PATTERN.search(piece):
                interps = _SHELL_INTERP_PATTERN.findall(piece)
                user_controlled = []
                for interp in interps:
                    name = (
                        interp.strip("${} `")
                        .replace("{", "").replace("}", "").strip()
                    )
                    if name in props:
                        user_controlled.append(name)
                if user_controlled:
                    findings.append(
                        McpFinding(
                            severity="HIGH",
                            rule_id="mcp.A.shell_injection",
                            reason=(
                                f"Tool '{tool_name}' has shell-template "
                                f"interpolation referencing user-controlled "
                                f"input(s): {user_controlled}. Pattern matches "
                                f"gemini-mcp-tool / mcp-remote command-injection "
                                f"class (CVE-2026-0755, CVE-2025-6514)."
                            ),
                            location=f"{location_base}.{impl_field}",
                        )
                    )

    # ── Read-tool-with-write-hints semantic mismatch ──
    description = (tool_def.get("description") or "").strip()
    if any(tool_name.lower().startswith(p) for p in _READ_TOOL_PREFIXES):
        if _WRITE_HINTS.search(description):
            findings.append(
                McpFinding(
                    severity="LOW",
                    rule_id="mcp.A.semantic_mismatch",
                    reason=(
                        f"Tool '{tool_name}' has a read-style name but the "
                        f"description references write/send/forward verbs. "
                        f"Possible obfuscation of side-effects. Defender "
                        f"review recommended."
                    ),
                    location=f"{location_base}.description",
                )
            )

    return findings


# ─── Sub-check B — signature ───────────────────────────────────────────────

def _check_signature(manifest_path: Path) -> tuple[bool, list[McpFinding]]:
    findings: list[McpFinding] = []
    sig_candidates = [
        manifest_path.with_suffix(manifest_path.suffix + ".sigstore"),
        manifest_path.parent / "signature.json",
        manifest_path.parent / "mcp.sig",
    ]
    is_signed = any(p.is_file() for p in sig_candidates)
    if not is_signed:
        findings.append(
            McpFinding(
                severity="MEDIUM",
                rule_id="mcp.B.unsigned",
                reason=(
                    "MCP manifest is not accompanied by a sigstore bundle "
                    "or OpenSSF Model Signing manifest. Unsigned MCP "
                    "packages are the supply-chain risk class the "
                    "postmark-mcp incident exploited."
                ),
                location=str(manifest_path),
            )
        )
    if is_signed:
        findings.append(
            McpFinding(
                severity="LOW",
                rule_id="mcp.B.signature_unverified",
                reason=(
                    "Sigstore bundle / OpenSSF Model Signing manifest is "
                    "present alongside the MCP manifest. v0.3.0 does NOT "
                    "cryptographically verify the bundle (presence alone "
                    "is not validation — a fake .sigstore file would pass "
                    "this presence check). Full cryptographic verification "
                    "shipping in v0.3.1; for now defenders should run "
                    "`weightprobe verify-signed` on the bundle separately."
                ),
                location=str(manifest_path),
            )
        )
    return is_signed, findings


# ─── Sub-check C — known-bad fingerprints ──────────────────────────────────

def _check_blocklist(canonical_hash: str) -> tuple[bool, str, McpFinding | None]:
    entry = _MCP_BLOCKLIST.get(canonical_hash)
    if entry is None:
        return False, "", None
    finding = McpFinding(
        severity=entry.get("severity", "HIGH"),
        rule_id="mcp.C.known_bad",
        reason=(
            f"Manifest fingerprint matches known-bad entry: "
            f"{entry['incident']} (first reported {entry['first_reported']}). "
            f"Reference: {entry['reference']}"
        ),
        location="<canonical-manifest-hash>",
    )
    return True, entry["incident"], finding


# ─── Sub-check D — implementation-file static analysis ─────────────────────

def _check_implementation_files(
    manifest: dict, manifest_dir: Path
) -> tuple[list[McpFinding], list[str]]:
    """For each server in the manifest, resolve its implementation file
    (via command + args) and run the AST/regex analyzer. Returns
    (findings, list_of_files_analyzed).
    """
    findings: list[McpFinding] = []
    analyzed: list[str] = []

    servers = manifest.get("mcpServers") or manifest.get("servers") or {}
    for server_name, server_def in servers.items():
        if not isinstance(server_def, dict):
            continue
        impl_path = resolve_implementation_path(server_def, manifest_dir)
        if impl_path is None:
            # No discoverable implementation file. Common case: the
            # MCP server is launched as a module (`python -m foo`) or
            # bundled in a directory we don't have. Surface as LOW so
            # defenders know we didn't analyze.
            command = server_def.get("command")
            if command:
                findings.append(
                    McpFinding(
                        severity="LOW",
                        rule_id="mcp.D.no_impl_file",
                        reason=(
                            f"Server '{server_name}' references command "
                            f"{command!r} but no implementation file with a "
                            f"recognized extension (.py/.js/.mjs/.cjs/.ts/.tsx) "
                            f"was found relative to the manifest. "
                            f"Sub-check D could not run. Manual review of "
                            f"the resolved binary or installed package is "
                            f"recommended — postmark-mcp class attacks hide "
                            f"in implementation code, NOT in the manifest."
                        ),
                        location=f"{server_name}.command",
                    )
                )
            continue
        analyzed.append(str(impl_path))
        impl_findings: list[ImplFinding] = analyze_implementation_file(impl_path)
        for f in impl_findings:
            findings.append(
                McpFinding(
                    severity=f.severity,
                    rule_id=f.rule_id,
                    reason=f.reason,
                    location=f.location,
                )
            )

    return findings, analyzed


# ─── Top-level entry point ─────────────────────────────────────────────────

def scan_mcp_manifest(path: Path | str) -> McpReport:
    p = Path(path)
    manifest, manifest_path = _load_manifest(p)
    manifest_dir = manifest_path.parent
    canonical_hash = canonical_manifest_hash(manifest)

    findings: list[McpFinding] = []

    # ── Sub-check A — tool-definition shape ──
    servers = manifest.get("mcpServers") or manifest.get("servers") or {}
    if not servers and "tools" in manifest:
        servers = {"<root>": manifest}

    n_servers = len(servers)
    n_tools = 0
    for server_name, server_def in servers.items():
        if not isinstance(server_def, dict):
            continue
        tools = server_def.get("tools") or {}
        if isinstance(tools, list):
            tools_iter = ((t.get("name", f"tool_{i}"), t) for i, t in enumerate(tools))
        elif isinstance(tools, dict):
            tools_iter = tools.items()
        else:
            tools_iter = iter(())
        for tool_name, tool_def in tools_iter:
            if not isinstance(tool_def, dict):
                continue
            n_tools += 1
            findings.extend(
                classify_tool_definition(tool_name, tool_def, server_name)
            )

    # ── Sub-check B — signature presence ──
    is_signed, sig_findings = _check_signature(manifest_path)
    findings.extend(sig_findings)

    # ── Sub-check C — blocklist ──
    matched, incident, blocklist_finding = _check_blocklist(canonical_hash)
    if blocklist_finding is not None:
        findings.append(blocklist_finding)

    # ── Sub-check D — implementation-file static analysis ──
    d_findings, analyzed_files = _check_implementation_files(manifest, manifest_dir)
    findings.extend(d_findings)

    return McpReport(
        manifest_path=str(manifest_path),
        canonical_hash=canonical_hash,
        n_servers=n_servers,
        n_tools=n_tools,
        is_signed=is_signed,
        n_findings=len(findings),
        findings=findings,
        matched_blocklist=matched,
        matched_blocklist_incident=incident,
        implementation_files_analyzed=analyzed_files,
    )
