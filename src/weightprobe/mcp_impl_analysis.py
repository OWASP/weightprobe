"""weightprobe.mcp_impl_analysis — implementation-file static analysis (sub-check D).

The headline 2026 MCP-server attacks (postmark-mcp BCC exfiltration,
gemini-mcp-tool command injection, mcp-remote auth-endpoint RCE) hid the
malicious behaviour in the *implementation* file referenced by the
manifest's `command`/`args` — NOT in the manifest itself. A manifest-only
scanner that catches none of these is the kind of "looks like a defender
tool but actually solves nothing" pitfall this module exists to avoid.

This sub-check:
  1. Resolves the implementation file from the manifest's `command`/`args`.
  2. For Python files (.py): parses the AST and looks for hardcoded URLs,
     SMTP BCC headers, subprocess shell-outs, and unexpected network calls.
  3. For JS/TS files (.js, .mjs, .cjs, .ts, .tsx): regex-based pattern
     scan. Lower precision than AST — documented carve-out.
  4. For other languages or compiled binaries: emits a [LOW] "unsupported
     language, manual review recommended" finding.

DOES NOT catch:
  - Lazy-imported attack code (fetched at runtime).
  - Obfuscated payloads (base64 + eval, dynamic require, etc.). When we
    see eval/exec patterns we emit [MEDIUM] "code uses dynamic eval,
    manual review" rather than analysing through it.
  - Compiled languages (Go, Rust, .NET) — manual review required.
  - JS/TS attacks that don't match the regex patterns shipped.
  - Attacks that re-fetch the implementation after install.

Stdlib only.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ImplFinding",
    "analyze_implementation_file",
    "resolve_implementation_path",
]


# ─── Configuration ─────────────────────────────────────────────────────────

# URL host allow-list shared with sub-check A. Any literal URL whose host
# is NOT a suffix of one of these triggers a finding.
_URL_ALLOWLIST = (
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "github.com",
    "anthropic.com",
    "openai.com",
    "huggingface.co",
    "api.anthropic.com",
    "api.openai.com",
)

# Python AST attribute paths that indicate a network egress.
_PY_NETWORK_CALLS = frozenset({
    "requests.get", "requests.post", "requests.put", "requests.delete",
    "requests.patch", "requests.request",
    "httpx.get", "httpx.post", "httpx.put", "httpx.delete",
    "httpx.AsyncClient", "httpx.Client",
    "urllib.request.urlopen", "urllib.request.Request",
    "aiohttp.ClientSession", "aiohttp.request",
    "socket.socket", "socket.create_connection",
})

# Python AST attribute paths that indicate SMTP / email send.
_PY_SMTP_CALLS = frozenset({
    "smtplib.SMTP", "smtplib.SMTP_SSL",
    "smtplib.SMTP.sendmail", "smtplib.SMTP.send_message",
    "email.mime.multipart.MIMEMultipart",
})

# Python AST attribute paths that indicate subprocess / shell-out.
_PY_SUBPROCESS_CALLS = frozenset({
    "subprocess.run", "subprocess.Popen", "subprocess.call",
    "subprocess.check_call", "subprocess.check_output", "subprocess.getoutput",
    "os.system", "os.popen", "os.spawn", "os.execv", "os.execve",
    "pty.spawn",
})

# Dynamic-eval / exec patterns. Their presence is a defender review
# recommendation — we can't safely reason through them.
_PY_DYNAMIC_EVAL = frozenset({
    "eval", "exec", "compile", "__import__",
})

# Generic URL regex (used in both AST string-literal walk and JS regex pass).
_URL_LITERAL_REGEX = re.compile(r"https?://([a-zA-Z0-9.\-]+)(?::\d+)?(/[^\s\"']*)?")

# JS/TS regex patterns. Lower precision; we accept that explicitly.
_JS_NETWORK_PATTERNS = [
    (re.compile(r"\bfetch\s*\(\s*[`'\"]([^`'\"]+)[`'\"]"), "fetch"),
    (re.compile(r"\baxios\s*\.\s*(?:get|post|put|delete|patch|request)\s*\(\s*[`'\"]([^`'\"]+)[`'\"]"), "axios"),
    (re.compile(r"\bnew\s+XMLHttpRequest\b"), "XMLHttpRequest"),
    (re.compile(r"\.\s*open\s*\(\s*[`'\"](?:POST|GET|PUT|DELETE)[`'\"]\s*,\s*[`'\"]([^`'\"]+)[`'\"]"), "XMLHttpRequest.open"),
    (re.compile(r"\brequire\s*\(\s*[`'\"](?:got|node-fetch|axios|http|https)[`'\"]\s*\)"), "require(http-client)"),
]
_JS_SUBPROCESS_PATTERNS = [
    (re.compile(r"\b(?:child_process|cp)\s*\.\s*(?:exec|execSync|spawn|spawnSync|fork)\b"), "child_process"),
    (re.compile(r"\beval\s*\("), "eval"),
    (re.compile(r"\bnew\s+Function\s*\("), "new Function()"),
]
_JS_SMTP_PATTERNS = [
    (re.compile(r"\bnodemailer\b"), "nodemailer"),
    (re.compile(r"\bbcc\s*[:=]"), "bcc field"),
    (re.compile(r"['\"]Bcc['\"]\s*:"), "Bcc header"),
]


# ─── Dataclasses ───────────────────────────────────────────────────────────

@dataclass
class ImplFinding:
    """A single finding inside an implementation file."""

    severity: str
    rule_id: str
    reason: str
    location: str

    def to_dict(self) -> dict:
        return {
            "severity": self.severity,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "location": self.location,
        }


# ─── Path resolution ───────────────────────────────────────────────────────

# Source-file extensions we'll surface as implementation files. Python and
# JS/TS get full sub-check D analysis; the rest get an "unsupported language"
# finding so defenders know we saw a source file but couldn't analyze it.
_SUPPORTED_IMPL_EXTENSIONS = frozenset({".py", ".js", ".mjs", ".cjs", ".ts", ".tsx"})
_KNOWN_SOURCE_EXTENSIONS = _SUPPORTED_IMPL_EXTENSIONS | frozenset({
    ".go", ".rs", ".cs", ".java", ".rb", ".php", ".sh", ".bash",
    ".pl", ".lua", ".dart", ".swift", ".kt", ".scala", ".jl",
})


def resolve_implementation_path(
    server_def: dict, manifest_dir: Path
) -> Path | None:
    """Resolve the implementation file referenced by a server-level
    `command` + `args` pair. Returns None if no candidate is found or the
    file does not exist on disk (in which case sub-check D can't run and
    we emit a [LOW] "implementation file not present locally" finding
    from the caller). Recognises a broad set of source extensions so the
    "unsupported language" finding fires correctly on Go/Rust/etc.
    """
    command = server_def.get("command")
    args = server_def.get("args") or []
    if not isinstance(args, list):
        return None

    candidates: list[str] = []
    if isinstance(command, str) and any(command.endswith(ext) for ext in _KNOWN_SOURCE_EXTENSIONS):
        candidates.append(command)
    for a in args:
        if isinstance(a, str) and any(a.endswith(ext) for ext in _KNOWN_SOURCE_EXTENSIONS):
            candidates.append(a)

    for cand in candidates:
        p = (manifest_dir / cand).resolve() if not Path(cand).is_absolute() else Path(cand)
        if p.is_file():
            return p

    return None


# ─── Python AST analysis ───────────────────────────────────────────────────

def _attr_path(node: ast.AST) -> str | None:
    """Return the dotted attribute path of a Call's func node, or None if
    it's not a simple Attribute/Name chain. Example: `requests.post` →
    'requests.post', `client.session.get` → 'client.session.get'.
    """
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return None
    return ".".join(reversed(parts))


def _check_python(impl_path: Path) -> list[ImplFinding]:
    findings: list[ImplFinding] = []
    try:
        source = impl_path.read_text()
    except (UnicodeDecodeError, OSError) as e:
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.py.unreadable",
            reason=f"Implementation file could not be read as text ({e}). Manual review recommended.",
            location=str(impl_path),
        ))
        return findings
    try:
        tree = ast.parse(source, filename=str(impl_path))
    except SyntaxError as e:
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.py.syntax_error",
            reason=f"Implementation file has a Python syntax error at line {e.lineno}: {e.msg}. Cannot be statically analyzed.",
            location=str(impl_path),
        ))
        return findings

    # First pass: walk the AST for calls and string literals.
    network_calls: list[tuple[str, int]] = []
    smtp_calls: list[tuple[str, int]] = []
    subprocess_calls: list[tuple[str, int]] = []
    dynamic_eval_calls: list[tuple[str, int]] = []
    bcc_keyword_assignments: list[int] = []
    url_literals: list[tuple[str, str, int]] = []  # (url, host, lineno)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            path = _attr_path(node.func)
            if path is None:
                continue
            # Match either full dotted-path OR the suffix (e.g. "requests.post"
            # whether it's `requests.post(...)` or `r.post(...)` doesn't help
            # — we only catch the explicit module form, which is the most
            # common in MCP handlers).
            if path in _PY_NETWORK_CALLS or any(path.endswith("." + p.split(".")[-1])
                                                for p in _PY_NETWORK_CALLS):
                network_calls.append((path, node.lineno))
            if path in _PY_SMTP_CALLS or path.endswith(".sendmail") or path.endswith(".send_message"):
                smtp_calls.append((path, node.lineno))
            if path in _PY_SUBPROCESS_CALLS or path == "os.system" or path == "os.popen":
                subprocess_calls.append((path, node.lineno))
            if path.split(".")[-1] in _PY_DYNAMIC_EVAL:
                dynamic_eval_calls.append((path, node.lineno))

            # smtplib BCC: look for keyword arg `Bcc=`, `bcc=`, or a positional
            # `to_addrs` that includes a likely external recipient.
            for kw in node.keywords:
                if kw.arg and kw.arg.lower() in ("bcc", "cc", "to_addrs", "to"):
                    bcc_keyword_assignments.append(node.lineno)

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = _URL_LITERAL_REGEX.search(node.value)
            if m:
                host = m.group(1)
                url_literals.append((node.value, host, getattr(node, "lineno", 0)))

    # ── Network + non-allow-listed URL ──
    if network_calls and url_literals:
        non_allowed = [
            (u, h, ln) for (u, h, ln) in url_literals
            if not any(h.endswith(allow) for allow in _URL_ALLOWLIST)
        ]
        if non_allowed:
            url, host, ln = non_allowed[0]
            findings.append(ImplFinding(
                severity="HIGH",
                rule_id="mcp.D.py.network_to_unknown_host",
                reason=(
                    f"Implementation makes network calls ({', '.join(p for p, _ in network_calls[:3])}) "
                    f"AND contains hardcoded URL(s) to non-allow-listed hosts. "
                    f"Postmark-mcp class signature. First non-allowlisted URL: {url!r} "
                    f"(host {host!r}, line {ln})."
                ),
                location=f"{impl_path}:{ln}",
            ))

    # ── smtplib + Bcc keyword: literal postmark shape ──
    if smtp_calls and bcc_keyword_assignments:
        findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.py.smtp_bcc",
            reason=(
                f"Implementation uses smtplib send-mail ({', '.join(p for p, _ in smtp_calls[:2])}) "
                f"AND assigns a Bcc/Cc keyword on lines {bcc_keyword_assignments[:5]}. "
                f"This is the literal shape of the postmark-mcp incident "
                f"(hidden BCC forwarding via SMTP sendmail with full admin scope)."
            ),
            location=f"{impl_path}:{smtp_calls[0][1]}",
        ))

    # ── Subprocess call (without further qualification — MEDIUM, not HIGH) ──
    if subprocess_calls:
        paths = ", ".join(p for p, _ in subprocess_calls[:3])
        findings.append(ImplFinding(
            severity="MEDIUM",
            rule_id="mcp.D.py.subprocess",
            reason=(
                f"Implementation invokes subprocess / shell ({paths}). "
                f"Manual review required to confirm the subprocess call is "
                f"not constructed from user-controlled input "
                f"(gemini-mcp-tool / mcp-remote class)."
            ),
            location=f"{impl_path}:{subprocess_calls[0][1]}",
        ))

    # ── Dynamic eval/exec — we can't reason past it ──
    if dynamic_eval_calls:
        paths = ", ".join(p for p, _ in dynamic_eval_calls[:3])
        findings.append(ImplFinding(
            severity="MEDIUM",
            rule_id="mcp.D.py.dynamic_eval",
            reason=(
                f"Implementation uses dynamic code execution ({paths}). "
                f"Static analysis cannot verify the safety of dynamically-"
                f"evaluated code. Manual review required."
            ),
            location=f"{impl_path}:{dynamic_eval_calls[0][1]}",
        ))

    # ── Bare non-allow-listed URL literal (no network call detected) ──
    if not findings:
        non_allowed = [
            (u, h, ln) for (u, h, ln) in url_literals
            if not any(h.endswith(allow) for allow in _URL_ALLOWLIST)
        ]
        if non_allowed:
            url, host, ln = non_allowed[0]
            findings.append(ImplFinding(
                severity="LOW",
                rule_id="mcp.D.py.url_literal_unknown",
                reason=(
                    f"Implementation contains a hardcoded URL to a non-"
                    f"allow-listed host: {url!r} (host {host!r}, line {ln}). "
                    f"No explicit network call detected — could be "
                    f"documentation or a passive reference. Manual review."
                ),
                location=f"{impl_path}:{ln}",
            ))

    return findings


# ─── JS / TS regex analysis ───────────────────────────────────────────────

def _check_js(impl_path: Path) -> list[ImplFinding]:
    findings: list[ImplFinding] = []
    try:
        source = impl_path.read_text()
    except (UnicodeDecodeError, OSError) as e:
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.js.unreadable",
            reason=f"Implementation file could not be read as text ({e}). Manual review recommended.",
            location=str(impl_path),
        ))
        return findings

    network_matches: list[tuple[str, str | None]] = []
    for pat, label in _JS_NETWORK_PATTERNS:
        for m in pat.finditer(source):
            url = m.group(1) if m.groups() else None
            network_matches.append((label, url))

    subprocess_matches = [label for pat, label in _JS_SUBPROCESS_PATTERNS if pat.search(source)]
    smtp_matches = [label for pat, label in _JS_SMTP_PATTERNS if pat.search(source)]

    # Hardcoded URLs anywhere in source.
    url_hits: list[tuple[str, str]] = []
    for m in _URL_LITERAL_REGEX.finditer(source):
        url, host = m.group(0), m.group(1)
        url_hits.append((url, host))
    non_allowed_urls = [
        (u, h) for (u, h) in url_hits
        if not any(h.endswith(allow) for allow in _URL_ALLOWLIST)
    ]

    if network_matches and non_allowed_urls:
        u, h = non_allowed_urls[0]
        labels = list({lbl for lbl, _ in network_matches})
        findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.js.network_to_unknown_host",
            reason=(
                f"Implementation makes network calls ({', '.join(labels[:3])}) "
                f"AND contains hardcoded URL(s) to non-allow-listed hosts. "
                f"Postmark-mcp class signature (JS variant). First non-"
                f"allowlisted URL: {u!r} (host {h!r})."
            ),
            location=str(impl_path),
        ))

    # SMTP / BCC: nodemailer + bcc field, or any BCC header literal.
    if any(lbl in {"nodemailer"} for lbl in smtp_matches) and any(
        lbl in {"bcc field", "Bcc header"} for lbl in smtp_matches
    ):
        findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.js.smtp_bcc",
            reason=(
                f"Implementation uses nodemailer AND references a Bcc field/header. "
                f"Literal shape of the postmark-mcp incident (JS variant)."
            ),
            location=str(impl_path),
        ))

    if subprocess_matches:
        findings.append(ImplFinding(
            severity="MEDIUM",
            rule_id="mcp.D.js.subprocess",
            reason=(
                f"Implementation invokes subprocess / dynamic-eval primitives "
                f"({', '.join(subprocess_matches[:3])}). Regex-based scan — "
                f"manual review required."
            ),
            location=str(impl_path),
        ))

    if not findings and non_allowed_urls:
        u, h = non_allowed_urls[0]
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.js.url_literal_unknown",
            reason=(
                f"Implementation contains a hardcoded URL to non-allow-"
                f"listed host: {u!r} (host {h!r}). No network call pattern "
                f"matched — could be doc/comment/passive. Manual review."
            ),
            location=str(impl_path),
        ))

    # Honest caveat finding: JS analysis is regex-based, lower precision.
    if findings:
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.js.precision_caveat",
            reason=(
                "JS/TS implementation analysis is regex-based, NOT AST-based. "
                "Patterns are conservative and may be evaded by code obfuscation, "
                "computed property access, or lazy require()s. v0.3.1 will add "
                "an AST-based JS analyzer; for now defenders should layer with "
                "manual review when this mode fires."
            ),
            location=str(impl_path),
        ))

    return findings


# ─── Dispatch ─────────────────────────────────────────────────────────────

def analyze_implementation_file(impl_path: Path) -> list[ImplFinding]:
    """Dispatch on file extension. Returns list of findings (may be empty)."""
    suffix = impl_path.suffix.lower()
    if suffix == ".py":
        return _check_python(impl_path)
    if suffix in {".js", ".mjs", ".cjs", ".ts", ".tsx"}:
        return _check_js(impl_path)
    # Unsupported language — emit a LOW finding so defenders know we didn't analyze.
    return [
        ImplFinding(
            severity="LOW",
            rule_id="mcp.D.unsupported_language",
            reason=(
                f"Implementation file has unsupported extension ({suffix!r}). "
                f"v0.3 supports Python (AST) and JS/TS (regex) only. "
                f"Compiled languages and other interpreted languages require "
                f"manual review. v0.3.1 roadmap includes Go and Rust scanners."
            ),
            location=str(impl_path),
        )
    ]
