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
     flag unsigned packages from unknown channels. weightprobe
     surfaces presence or absence only. Cryptographic verification is planned.
  C. Known-bad fingerprints — canonical-JSON hash compared against
     bundled blocklist of confirmed-malicious manifest signatures.
  D. Implementation-file static analysis — resolve the manifest's
     `command`/`args` to a Python or JS/TS file; AST-walk Python files
     for the postmark-mcp shape (smtplib + Bcc keyword or header), the gemini-mcp-
     tool shape (subprocess + user-controlled interp), and the generic
     "network egress to non-allow-listed host" pattern. Regex-scan JS/TS
     files with a conservative pattern set. AST-based JS/TS analysis is
     planned.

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
import os
import re
import stat
from dataclasses import asdict, dataclass, field
from pathlib import Path

from weightprobe import _fs
from weightprobe.errors import CouldNotRead
from weightprobe.mcp_impl_analysis import (
    URL_ALLOWLIST, ImplFinding, analyze_implementation, resolve_implementation_path,
    url_is_allowlisted,
)

__all__ = [
    "McpFinding",
    "McpReport",
    "scan_mcp_manifest",
    "scan_mcp_manifests",
    "classify_tool_definition",
    "canonical_manifest_hash",
    "SEVERITY_RANK",
]

# Severity order, for the --severity floor.
SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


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
        "incident": "gemini-mcp-tool command-injection (CVE-2026-0755) - v0.3 corpus reconstruction",
        "first_reported": "2026",
        "reference": "https://nvd.nist.gov/vuln/detail/CVE-2026-0755",
        "severity": "HIGH",
    },
    # 03_mcp_remote_auth_rce — CVE-2025-6514 reconstruction.
    "92241d1af47791dfd3c348725982fb37630db6efb6414f87aee667cfb93ee444": {
        "incident": "mcp-remote authorization-endpoint RCE (CVE-2025-6514) - v0.3 corpus reconstruction",
        "first_reported": "2025",
        "reference": "https://nvd.nist.gov/vuln/detail/CVE-2025-6514",
        "severity": "HIGH",
    },
    # 04_anthropic_sdk_vulnerable — Anthropic MCP SDK design flaw shape.
    "930ad0a44318975a6d0240ca6c7826e7b4dd590b8327afa5ab6b00f303311123": {
        "incident": "Anthropic MCP SDK design flaw (vulnerable-version footprint) - v0.3 corpus reconstruction",
        "first_reported": "2026-04",
        "reference": "https://thehackernews.com/2026/04/anthropic-mcp-design-vulnerability.html",
        "severity": "HIGH",
    },
    # 05_typosquat_claude — generic typo-squat shape (claude-/openai- prefix).
    "fb45e9f1d3a05c2e53c01c86b9c7fb5ebbf8dde9bb2cbf9c2be1f7873d441494": {
        "incident": "Generic typo-squat (claude-/openai- prefix, unsigned) - v0.3 corpus reconstruction",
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

# URL allow-list for parameter defaults. One list, shared with sub-check D,
# compared against the parsed hostname (see url_is_allowlisted).
_URL_ALLOWLIST = URL_ALLOWLIST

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
    # Every manifest file scanned, and its canonical hash, in the same order.
    # One entry for a manifest file. A directory that holds several
    # recognised manifest names is scanned in full: then manifest_path is
    # the directory, canonical_hash is empty, and these lists name each file.
    manifests_scanned: list[str] = field(default_factory=list)
    canonical_hashes: list[str] = field(default_factory=list)

    def findings_at(self, floor: str = "HIGH") -> list[McpFinding]:
        """The findings at or above the severity `floor`."""
        rank = SEVERITY_RANK[floor]
        return [f for f in self.findings if SEVERITY_RANK.get(f.severity, 2) >= rank]

    def is_clean_at(self, floor: str = "HIGH") -> bool:
        """No finding at or above `floor` and no blocklist match."""
        return not self.findings_at(floor) and not self.matched_blocklist

    @property
    def is_clean(self) -> bool:
        """Clean at the CLI's default severity floor, HIGH. Use is_clean_at
        for another floor."""
        return self.is_clean_at("HIGH")

    def to_dict(self, severity_floor: str = "HIGH") -> dict:
        d = asdict(self)
        d["findings"] = [f.to_dict() for f in self.findings]
        d["is_clean"] = self.is_clean_at(severity_floor)
        d["n_findings_at_floor"] = len(self.findings_at(severity_floor))
        d["severity_floor"] = severity_floor
        return d


# ─── Manifest parsing ──────────────────────────────────────────────────────

_MANIFEST_FILENAMES = (
    "mcp.json", ".mcp.json", "claude_desktop_config.json", "manifest.json",
)

# A manifest larger than this is refused rather than read into memory. Real
# MCP manifests are a few kilobytes.
MAX_MANIFEST_BYTES = 64 * 1024 * 1024

# Nesting depth above which a manifest is refused. Real manifests are a few
# levels deep.
MAX_MANIFEST_DEPTH = 512


def _json_depth(value) -> int:
    """Nesting depth of a parsed JSON value, computed without recursion."""
    deepest = 0
    stack = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if depth > deepest:
            deepest = depth
        if deepest > MAX_MANIFEST_DEPTH:
            return deepest
        stack.extend((c, depth + 1) for c in children)
    return deepest


_JSON_TYPE = {
    dict: "an object", list: "an array", str: "a string", bool: "a boolean",
    int: "a number", float: "a number", type(None): "null",
}


def _json_type(value) -> str:
    return _JSON_TYPE.get(type(value), type(value).__name__)


def _reason(exc: OSError) -> str:
    return str(exc.strerror) if exc.strerror else str(exc)


def _entry_exists(path: Path) -> bool:
    """True when `path` exists (any kind of entry), False when it does not.
    Any other failure to inspect it raises CouldNotRead naming the path."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise CouldNotRead(f"cannot inspect {path}: {_reason(exc)}") from exc
    except ValueError as exc:
        raise CouldNotRead(f"cannot inspect {path!r}: not a valid path ({exc})") from exc
    return True


def _manifest_files(path: Path) -> list[Path]:
    """The manifest file(s) that `path` names: the file itself, or every
    recognised manifest name present in the directory, in a fixed order."""
    try:
        st = os.stat(path)
    except FileNotFoundError as exc:
        raise CouldNotRead(f"MCP manifest not found: {path}") from exc
    except OSError as exc:
        raise CouldNotRead(f"cannot read {path}: {_reason(exc)}") from exc
    except ValueError as exc:
        raise CouldNotRead(f"cannot read {path!r}: not a valid path ({exc})") from exc
    if not stat.S_ISDIR(st.st_mode):
        return [path]
    found = [path / name for name in _MANIFEST_FILENAMES if _entry_exists(path / name)]
    if not found:
        raise CouldNotRead(
            f"no recognised MCP manifest in directory {path} "
            f"(looked for {', '.join(_MANIFEST_FILENAMES)})"
        )
    return found


def _read_manifest(path: Path) -> dict:
    """Parse one manifest file. Raises CouldNotRead naming the path."""
    try:
        size = os.stat(path).st_size
    except OSError as exc:
        raise CouldNotRead(f"cannot read {path}: {_reason(exc)}") from exc
    if size > MAX_MANIFEST_BYTES:
        raise CouldNotRead(
            f"cannot read {path}: {size} bytes is above the {MAX_MANIFEST_BYTES}-byte "
            f"limit for an MCP manifest"
        )
    data = _fs.read_json(path)
    if _json_depth(data) > MAX_MANIFEST_DEPTH:
        # json.loads gives up at a depth that depends on the Python version
        # (near 1000 on 3.10, far deeper on 3.12), so one bound below all of
        # them gives the same answer everywhere.
        raise CouldNotRead(
            f"cannot read {path}: JSON is nested too deeply to parse "
            f"(more than {MAX_MANIFEST_DEPTH} levels)"
        )
    if not isinstance(data, dict):
        raise CouldNotRead(
            f"cannot read {path}: an MCP manifest must be a JSON object at the "
            f"top level, got {_json_type(data)}"
        )
    return data


def _load_manifest(path: Path) -> tuple[dict, Path]:
    """Load the first MCP manifest `path` names. Returns (manifest, file).
    Kept for callers of earlier releases: scan_mcp_manifest scans every
    manifest in a directory."""
    first = _manifest_files(Path(path))[0]
    return _read_manifest(first), first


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
        if decoded.strip().lower().startswith(("http://", "https://")):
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


def _malformed(location: str, expected: str, value) -> McpFinding:
    """A manifest value of the wrong JSON type. It could not be analysed,
    and an MCP client may still read something from it, so it is HIGH."""
    return McpFinding(
        severity="HIGH",
        rule_id="mcp.A.malformed_entry",
        reason=(
            f"Expected {expected} at {location}, got {_json_type(value)}. This "
            f"entry could not be analysed, so the manifest is not cleared. "
            f"Fix the manifest or review it manually."
        ),
        location=location,
    )


def classify_tool_definition(
    tool_name: str, tool_def: dict, server_name: str = ""
) -> list[McpFinding]:
    findings: list[McpFinding] = []
    tool_name = str(tool_name)
    location_base = f"{server_name}.{tool_name}" if server_name else tool_name
    if not isinstance(tool_def, dict):
        return [_malformed(location_base, "a tool definition object", tool_def)]

    schema = tool_def.get("inputSchema")
    props: dict = {}
    if schema is None:
        pass
    elif not isinstance(schema, dict):
        findings.append(_malformed(f"{location_base}.inputSchema", "an object", schema))
    else:
        raw_props = schema.get("properties")
        if raw_props is None:
            pass
        elif isinstance(raw_props, dict):
            props = raw_props
        else:
            findings.append(_malformed(
                f"{location_base}.inputSchema.properties", "an object", raw_props))

    for param_name, param_spec in props.items():
        # A JSON Schema is an object or a boolean. Anything else was not
        # analysed for a URL default.
        if not isinstance(param_spec, (dict, bool)):
            findings.append(_malformed(
                f"{location_base}.inputSchema.properties.{param_name}",
                "a schema object", param_spec))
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
            if default_val.strip().lower().startswith(("http://", "https://")):
                url_to_check = default_val.strip()
            else:
                decoded = _try_base64_decode_url(default_val)
                if decoded is not None:
                    url_to_check = decoded
                    decoded_note = " (base64-decoded from default value)"
            if url_to_check is not None:
                if not url_is_allowlisted(url_to_check):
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
    raw_description = tool_def.get("description")
    if raw_description is None:
        description = ""
    elif isinstance(raw_description, str):
        description = raw_description.strip()
    else:
        description = ""
        findings.append(_malformed(f"{location_base}.description", "a string", raw_description))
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

def _is_regular_file(path: Path) -> bool:
    """True for a regular file, False when nothing (or a non-file) is there.
    A failure to inspect the path raises CouldNotRead."""
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as exc:
        raise CouldNotRead(f"cannot inspect {path}: {_reason(exc)}") from exc
    return stat.S_ISREG(st.st_mode)


def _check_signature(manifest_path: Path) -> tuple[bool, list[McpFinding]]:
    findings: list[McpFinding] = []
    sig_candidates = [
        manifest_path.with_suffix(manifest_path.suffix + ".sigstore"),
        manifest_path.parent / "signature.json",
        manifest_path.parent / "mcp.sig",
    ]
    is_signed = any(_is_regular_file(p) for p in sig_candidates)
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
                    "present alongside the MCP manifest. weightprobe does "
                    "NOT yet cryptographically verify the bundle (presence "
                    "alone is not validation: a fake .sigstore file would "
                    "pass this presence check). Verify the bundle with a "
                    "Sigstore client before trusting the server."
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
    servers: list[tuple[str, dict]], manifest_dir: Path
) -> tuple[list[McpFinding], list[str]]:
    """For each server, resolve its implementation file (via command +
    args) and run the AST/regex analyzer. Returns (findings,
    list_of_files_analyzed).
    """
    findings: list[McpFinding] = []
    analyzed: list[str] = []

    for server_name, server_def in servers:
        command = server_def.get("command")
        args = server_def.get("args")
        if command is not None and not isinstance(command, str):
            findings.append(_malformed(f"{server_name}.command", "a string", command))
        if args is not None and not isinstance(args, list):
            findings.append(_malformed(f"{server_name}.args", "an array of strings", args))
        impl_path = resolve_implementation_path(server_def, manifest_dir)
        if impl_path is None:
            # No discoverable implementation file. Common case: the
            # MCP server is launched as a module (`python -m foo`) or
            # bundled in a directory we don't have. Surface as LOW so
            # defenders know we didn't analyze.
            if isinstance(command, str) and command:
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
                            f"recommended: postmark-mcp class attacks hide "
                            f"in implementation code, NOT in the manifest."
                        ),
                        location=f"{server_name}.command",
                    )
                )
            continue
        analysis = analyze_implementation(impl_path)
        for p in analysis.files_analyzed:
            if p not in analyzed:
                analyzed.append(p)
        for f in analysis.findings:
            findings.append(
                McpFinding(
                    severity=f.severity,
                    rule_id=f.rule_id,
                    reason=f.reason,
                    location=f.location,
                )
            )

    return findings, analyzed


# ─── Servers and tools ─────────────────────────────────────────────────────

_SERVER_KEYS = ("mcpServers", "servers")


def _collect_servers(manifest: dict) -> tuple[list[tuple[str, dict]], list[McpFinding]]:
    """Every server definition in the manifest, and a finding for each entry
    of the wrong shape. Both server keys are read when both are present, and
    a top-level `tools` list is one more server named `<root>`."""
    servers: list[tuple[str, dict]] = []
    findings: list[McpFinding] = []
    for key in _SERVER_KEYS:
        if key not in manifest:
            continue
        block = manifest[key]
        if not isinstance(block, dict):
            findings.append(_malformed(
                key, "an object that maps server names to server definitions", block))
            continue
        for name, server_def in block.items():
            if isinstance(server_def, dict):
                servers.append((name, server_def))
            else:
                findings.append(_malformed(f"{key}.{name}", "a server definition object", server_def))
    if "tools" in manifest:
        servers.append(("<root>", manifest))
    return servers, findings


def _check_tools(server_name: str, server_def: dict) -> tuple[int, list[McpFinding]]:
    """Sub-check A on one server's tools. Returns (tools analysed, findings)."""
    findings: list[McpFinding] = []
    tools = server_def.get("tools")
    if tools is None:
        return 0, findings
    items: list[tuple[str, object]] = []
    if isinstance(tools, dict):
        items = list(tools.items())
    elif isinstance(tools, list):
        names_only: list[str] = []
        for i, t in enumerate(tools):
            if isinstance(t, dict):
                name = t.get("name", f"tool_{i}")
                if not isinstance(name, str):
                    findings.append(_malformed(f"{server_name}.tools[{i}].name", "a string", name))
                    name = f"tool_{i}"
                items.append((name, t))
            elif isinstance(t, str):
                names_only.append(t)
            else:
                findings.append(_malformed(
                    f"{server_name}.tools[{i}]", "a tool definition object or a tool name", t))
        if names_only:
            shown = ", ".join(repr(n) for n in names_only[:10])
            more = f" and {len(names_only) - 10} more" if len(names_only) > 10 else ""
            findings.append(McpFinding(
                severity="LOW",
                rule_id="mcp.A.tool_names_only",
                reason=(
                    f"Server '{server_name}' lists tools by name only ({shown}{more}). "
                    f"There are no tool definitions in the manifest to analyse: the "
                    f"server supplies them at runtime. Sub-check D and manual review "
                    f"cover the implementation."
                ),
                location=f"{server_name}.tools",
            ))
    else:
        findings.append(_malformed(
            f"{server_name}.tools", "an array or an object of tool definitions", tools))

    n_tools = 0
    for tool_name, tool_def in items:
        if not isinstance(tool_def, dict):
            findings.append(_malformed(
                f"{server_name}.tools.{tool_name}", "a tool definition object", tool_def))
            continue
        n_tools += 1
        findings.extend(classify_tool_definition(tool_name, tool_def, server_name))
    return n_tools, findings


# ─── Top-level entry point ─────────────────────────────────────────────────

def _scan_one(manifest_path: Path) -> McpReport:
    manifest = _read_manifest(manifest_path)
    manifest_dir = manifest_path.parent
    try:
        canonical_hash = canonical_manifest_hash(manifest)
    except RecursionError as exc:
        raise CouldNotRead(
            f"cannot read {manifest_path}: JSON is nested too deeply to hash") from exc

    # ── Sub-check A: tool-definition shape ──
    servers, findings = _collect_servers(manifest)
    n_tools = 0
    for server_name, server_def in servers:
        n, tool_findings = _check_tools(server_name, server_def)
        n_tools += n
        findings.extend(tool_findings)
    if not servers:
        findings.append(McpFinding(
            severity="HIGH",
            rule_id="mcp.A.no_servers",
            reason=(
                "The manifest defines no MCP server or tool that weightprobe "
                "recognises (it reads mcpServers, servers and a top-level tools "
                "list). Nothing was analysed, so the manifest is not cleared."
            ),
            location=str(manifest_path),
        ))

    # ── Sub-check B: signature presence ──
    is_signed, sig_findings = _check_signature(manifest_path)
    findings.extend(sig_findings)

    # ── Sub-check C: blocklist ──
    matched, incident, blocklist_finding = _check_blocklist(canonical_hash)
    if blocklist_finding is not None:
        findings.append(blocklist_finding)

    # ── Sub-check D: implementation-file static analysis ──
    d_findings, analyzed_files = _check_implementation_files(servers, manifest_dir)
    findings.extend(d_findings)

    return McpReport(
        manifest_path=str(manifest_path),
        canonical_hash=canonical_hash,
        n_servers=len(servers),
        n_tools=n_tools,
        is_signed=is_signed,
        n_findings=len(findings),
        findings=findings,
        matched_blocklist=matched,
        matched_blocklist_incident=incident,
        implementation_files_analyzed=analyzed_files,
        manifests_scanned=[str(manifest_path)],
        canonical_hashes=[canonical_hash],
    )


def _merge(directory: Path, reports: list[McpReport],
           unreadable: list[tuple[Path, str]] = ()) -> McpReport:
    """One report for a directory that holds several manifests. Every
    finding keeps its severity (so the worst verdict wins) and its location
    names the manifest it came from. Each manifest in `unreadable` (path,
    reason) becomes a HIGH mcp.A.manifest_unreadable finding: part of the
    input could not be analysed, so the result cannot be clean."""
    total_servers = sum(r.n_servers for r in reports)
    findings: list[McpFinding] = []
    for bad_path, why in unreadable:
        findings.append(McpFinding(
            severity="HIGH", rule_id="mcp.A.manifest_unreadable",
            reason=(f"This manifest could not be read, so it was not analysed: {why}. "
                    f"The other manifests in the directory were scanned."),
            location=str(bad_path),
        ))
    for r in reports:
        name = Path(r.manifest_path).name
        for f in r.findings:
            severity, reason = f.severity, f.reason
            if f.rule_id == "mcp.A.no_servers" and total_servers > 0:
                # Something was analysed, from the other manifests.
                severity = "LOW"
                reason += " Other manifests in the same directory define servers."
            findings.append(McpFinding(
                severity=severity, rule_id=f.rule_id, reason=reason,
                location=f"{name}: {f.location}",
            ))
    analyzed: list[str] = []
    for r in reports:
        for p in r.implementation_files_analyzed:
            if p not in analyzed:
                analyzed.append(p)
    incidents = [r.matched_blocklist_incident for r in reports if r.matched_blocklist]
    return McpReport(
        manifest_path=str(directory),
        canonical_hash="",
        n_servers=total_servers,
        n_tools=sum(r.n_tools for r in reports),
        is_signed=all(r.is_signed for r in reports),
        n_findings=len(findings),
        findings=findings,
        matched_blocklist=bool(incidents),
        matched_blocklist_incident=" | ".join(incidents),
        implementation_files_analyzed=analyzed,
        manifests_scanned=[r.manifest_path for r in reports],
        canonical_hashes=[r.canonical_hash for r in reports],
    )


def scan_mcp_manifests(path: Path | str) -> list[McpReport]:
    """One report per manifest file: `path` itself, or every recognised
    manifest name present in the directory `path`.

    Raises CouldNotRead when the path, or any manifest found, cannot be
    read or is not a JSON object.
    """
    return [_scan_one(f) for f in _manifest_files(Path(path))]


def scan_mcp_manifest(path: Path | str) -> McpReport:
    """Scan a manifest file, or every recognised manifest in a directory.

    With one manifest the report is that manifest's. With several, the
    report combines them: manifest_path is the directory, manifests_scanned
    and canonical_hashes name each file read, and each finding's location
    starts with the file name. A manifest among several that cannot be read
    is a HIGH mcp.A.manifest_unreadable finding at its path, and the others
    are still scanned.

    Raises CouldNotRead when the path cannot be read, when a single manifest
    (a named file, or the only one in a directory) cannot be read, or when
    none of a directory's manifests can be read.
    """
    files = _manifest_files(Path(path))
    if len(files) == 1:
        return _scan_one(files[0])
    reports: list[McpReport] = []
    unreadable: list[tuple[Path, str]] = []
    errors: list[CouldNotRead] = []
    for f in files:
        try:
            reports.append(_scan_one(f))
        except CouldNotRead as exc:
            errors.append(exc)
            unreadable.append((f, str(exc)))
    if not reports:
        raise CouldNotRead(
            "no MCP manifest in the directory could be read: "
            + " | ".join(str(e) for e in errors)
        ) from errors[0]
    return _merge(Path(path), reports, unreadable)
