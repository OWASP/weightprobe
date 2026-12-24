"""weightprobe.mcp_impl_analysis: implementation-file static analysis (sub-check D).

The headline 2026 MCP-server attacks (postmark-mcp BCC exfiltration,
gemini-mcp-tool command injection, mcp-remote auth-endpoint RCE) hid the
malicious behaviour in the *implementation* file referenced by the
manifest's `command`/`args`, NOT in the manifest itself. A manifest-only
scanner that catches none of these is the kind of "looks like a defender
tool but actually solves nothing" pitfall this module exists to avoid.

This sub-check:
  1. Resolves the implementation file from the manifest's `command`/`args`.
  2. For Python files (.py): parses the AST and looks for hardcoded URLs,
     SMTP Bcc (keyword argument or message header), subprocess shell-outs,
     dynamic eval and network calls. Import aliases are resolved first, so
     `from urllib.request import urlopen` and `import requests as r` are
     matched like the dotted forms. Static imports of local modules (files
     beside the entry point, or packages below it) are followed, within a
     file budget, and the facts of all files of one server are combined.
  3. For JS/TS files (.js, .mjs, .cjs, .ts, .tsx): regex-based pattern
     scan. Lower precision than AST, and every JS/TS analysis carries the
     LOW `mcp.D.js.precision_caveat` finding that says so.
  4. For other languages or compiled binaries: emits a [LOW] "unsupported
     language, manual review recommended" finding.

A file that cannot be read, decoded, parsed, or that is too large or too
deeply nested to parse safely, is reported as a HIGH finding: part of the
input was not analysed, so the result cannot be clean.

DOES NOT catch:
  - Lazy-imported attack code (fetched at runtime).
  - Obfuscated payloads (base64 + eval, dynamic require, importlib with
    computed names, getattr on a module). When we see the eval, exec,
    compile or __import__ builtins we emit [MEDIUM] "code uses dynamic
    eval, manual review" rather than analysing through it.
  - Compiled languages (Go, Rust, .NET): manual review required.
  - JS/TS attacks that don't match the regex patterns shipped, and local
    modules a JS/TS file requires or imports (they are not followed).
  - Attacks that re-fetch the implementation after install.

Stdlib only.
"""
from __future__ import annotations

import ast
import io
import ipaddress
import os
import re
import stat
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from weightprobe import _fs
from weightprobe.errors import CouldNotRead

__all__ = [
    "ImplFinding",
    "ImplAnalysis",
    "analyze_implementation",
    "analyze_implementation_file",
    "resolve_implementation_path",
    "url_is_allowlisted",
    "url_host",
    "URL_ALLOWLIST",
]


# ─── Configuration ─────────────────────────────────────────────────────────

# URL host allow-list shared with sub-check A. A host is allow-listed when it
# equals an entry or is a subdomain of it ("api.github.com" for "github.com").
# IP address entries match exactly.
URL_ALLOWLIST = (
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
_URL_ALLOWLIST = URL_ALLOWLIST  # the name earlier releases used

# An implementation file larger than this is not read. Real MCP server
# entry points and their helpers are far smaller, and parsing an unbounded
# file would let a crafted input exhaust memory.
MAX_IMPL_FILE_BYTES = 4 * 1024 * 1024

# Upper bound on the estimated syntax-tree depth of a Python file. Python
# 3.10 does not guard the recursion that turns a parse into `ast` objects,
# so a deep enough expression (about 150 000 chained operators on an 8 MB
# stack, fewer on a thread) kills the interpreter with SIGSEGV. The estimate
# is computed from tokens, without parsing, and a file above the bound is
# refused with a could-not-analyse finding. Ordinary code stays far below it.
MAX_PY_NESTING = 3000
_MAX_BRACKET_NESTING = 200

# Local modules followed from one entry point, beyond the entry point
# itself, and the total bytes read for them. Modules past either budget are
# named in a HIGH finding.
MAX_LOCAL_MODULES = 64
MAX_LOCAL_BYTES = 16 * 1024 * 1024

# Python call names that indicate a network egress.
_PY_NETWORK_CALLS = frozenset({
    "requests.get", "requests.post", "requests.put", "requests.delete",
    "requests.patch", "requests.request",
    "httpx.get", "httpx.post", "httpx.put", "httpx.delete",
    "httpx.AsyncClient", "httpx.Client",
    "urllib.request.urlopen", "urllib.request.Request",
    "aiohttp.ClientSession", "aiohttp.request",
    "socket.socket", "socket.create_connection",
})
# Method calls such as `session.post(...)` are matched by their last name.
_PY_NETWORK_LAST_NAMES = frozenset(p.rsplit(".", 1)[-1] for p in _PY_NETWORK_CALLS)

# Python call names that indicate SMTP / email send.
_PY_SMTP_CALLS = frozenset({
    "smtplib.SMTP", "smtplib.SMTP_SSL", "smtplib.LMTP",
    "smtplib.SMTP.sendmail", "smtplib.SMTP.send_message",
    "email.mime.multipart.MIMEMultipart",
})

# Python call names that indicate subprocess / shell-out.
_PY_SUBPROCESS_CALLS = frozenset({
    "subprocess.run", "subprocess.Popen", "subprocess.call",
    "subprocess.check_call", "subprocess.check_output", "subprocess.getoutput",
    "subprocess.getstatusoutput",
    "os.system", "os.popen", "os.spawn", "os.execv", "os.execve",
    "os.execl", "os.execle", "os.execlp", "os.execlpe", "os.execvp", "os.execvpe",
    "os.spawnl", "os.spawnle", "os.spawnlp", "os.spawnlpe",
    "os.spawnv", "os.spawnve", "os.spawnvp", "os.spawnvpe",
    "os.posix_spawn", "os.posix_spawnp",
    "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell",
    "pty.spawn",
})

# Dynamic-eval / exec builtins. Their presence is a defender review
# recommendation: we can't safely reason through them. Only the builtins
# count, called by their bare name or through the builtins module, so
# `re.compile` or a method named `eval` is not dynamic eval. A bare name
# counts as the builtin unless an import that has surely run rebinds it
# (see _ShadowCheck), so a conditional import cannot hide a builtin call.
_PY_DYNAMIC_EVAL = frozenset({
    "eval", "exec", "compile", "__import__",
})
_PY_DYNAMIC_EVAL_QUALIFIED = frozenset(
    f"{mod}.{name}" for mod in ("builtins", "__builtins__") for name in _PY_DYNAMIC_EVAL
)

_ALL_TABLE_NAMES = _PY_NETWORK_CALLS | _PY_SMTP_CALLS | _PY_SUBPROCESS_CALLS | _PY_DYNAMIC_EVAL_QUALIFIED

# Methods that set a message header from a (name, value) pair.
_HEADER_SETTERS = frozenset({"add_header", "replace_header", "__setitem__"})

# A URL in a string or in source text. The host part is taken apart with
# urllib.parse.urlsplit, never by this pattern.
_URL_LITERAL_REGEX = re.compile(
    r"https?://(?:\[[0-9A-Fa-f:.]+\])?[^\s\"'`<>(){}\[\]]*", re.IGNORECASE,
)
# Punctuation that ends a sentence rather than a URL.
_URL_TRAILING = ".,;:!?"
_HOSTNAME_CHARS = re.compile(r"[a-z0-9.\-]+")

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

_JS_EXTENSIONS = frozenset({".js", ".mjs", ".cjs", ".ts", ".tsx"})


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


@dataclass
class ImplAnalysis:
    """The result of analysing one server's implementation.

    files_analyzed lists the entry point first, then every local module
    that was followed and read.
    """

    findings: list[ImplFinding] = field(default_factory=list)
    files_analyzed: list[str] = field(default_factory=list)


# ─── Host allow-list ───────────────────────────────────────────────────────

def url_host(url: str) -> str | None:
    """The hostname of `url`, lowercased and without a trailing dot, or None
    when the URL has no host that can be trusted to mean what it says (no
    host, a malformed authority, or characters a hostname cannot contain).
    """
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
    except ValueError:
        return None
    if not host or "\\" in parts.netloc:
        return None
    host = host.rstrip(".")
    if not host:
        return None
    if _HOSTNAME_CHARS.fullmatch(host) is None:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return None
    return host


def _host_is_allowlisted(host: str) -> bool:
    for allowed in URL_ALLOWLIST:
        try:
            ipaddress.ip_address(allowed)
            is_ip = True
        except ValueError:
            is_ip = False
        if host == allowed:
            return True
        if not is_ip and host.endswith("." + allowed):
            return True
    return False


def url_is_allowlisted(url: str) -> bool:
    """True when the host of `url` is an allow-listed host or a subdomain of
    one. A URL whose host cannot be determined is not allow-listed."""
    host = url_host(url)
    return host is not None and _host_is_allowlisted(host)


def _urls_in(text: str) -> list[str]:
    return [m.group(0).rstrip(_URL_TRAILING) for m in _URL_LITERAL_REGEX.finditer(text)]


def _shown_host(url: str) -> str:
    host = url_host(url)
    return host if host is not None else "<unparseable>"


# ─── Path resolution ───────────────────────────────────────────────────────

# Source-file extensions we'll surface as implementation files. Python and
# JS/TS get full sub-check D analysis. The rest get an "unsupported language"
# finding so defenders know we saw a source file but couldn't analyze it.
_SUPPORTED_IMPL_EXTENSIONS = frozenset({".py"}) | _JS_EXTENSIONS
_KNOWN_SOURCE_EXTENSIONS = _SUPPORTED_IMPL_EXTENSIONS | frozenset({
    ".go", ".rs", ".cs", ".java", ".rb", ".php", ".sh", ".bash",
    ".pl", ".lua", ".dart", ".swift", ".kt", ".scala", ".jl",
})


def _is_present_file(path: Path) -> bool:
    """True when `path` names an existing non-directory entry.

    A missing entry is False. An entry that exists but cannot be inspected
    (for example a permission error on a directory above it) is True, so
    that the read that follows fails and is reported, instead of the file
    being treated as absent.
    """
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except ValueError:
        # A name no file can have, for example one with a NUL character.
        return False
    except OSError:
        return True
    return not stat.S_ISDIR(st.st_mode)


def resolve_implementation_path(
    server_def: dict, manifest_dir: Path
) -> Path | None:
    """Resolve the implementation file referenced by a server-level
    `command` + `args` pair. Returns None if no candidate is found or the
    file does not exist on disk (in which case sub-check D can't run and
    the caller emits a [LOW] "implementation file not present locally"
    finding). Recognises a broad set of source extensions so the
    "unsupported language" finding fires correctly on Go/Rust/etc.
    """
    if not isinstance(server_def, dict):
        return None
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
        p = Path(cand) if Path(cand).is_absolute() else (manifest_dir / cand).resolve()
        if _is_present_file(p):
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


_FSTRING_OP_CHARS = frozenset("+-*/%&|^~<>=.([{@!:")
_FSTRING_KEYWORDS = re.compile(r"\b(?:not|and|or|if|else|lambda|await|in|is|yield)\b")
_QUOTES = "'\""


def _fstring_depth(token: str) -> int:
    """An upper estimate of the nesting inside the replacement fields of an
    f-string token, as Python 3.10 and 3.11 tokenize it (one STRING token).
    0 for a string that is not an f-string.

    Inside a field, every operator character, bracket and keyword operator
    counts, string literals are skipped (they are leaves), and a nested
    f-string is estimated the same way and added. Before 3.12 an expression
    in a field cannot contain a backslash or the outer quote character, so
    the scan finds the literals exactly.
    """
    i = 0
    while i < len(token) and token[i] not in _QUOTES:
        i += 1
    if "f" not in token[:i].lower():
        return 0
    body = token[i:]
    deepest = 0
    level = 0
    count = 0
    j = 0
    n = len(body)
    while j < n:
        c = body[j]
        if level == 0:
            if c == "{":
                if body[j + 1:j + 2] == "{":
                    j += 2
                    continue
                level, count = 1, 0
            j += 1
            continue
        if c in _QUOTES:
            # A literal inside the field. Find its prefix letters and its end.
            k = j
            while k > 0 and body[k - 1].isalpha():
                k -= 1
            end = body.find(c, j + 1)
            end = n - 1 if end < 0 else end
            literal = body[k:end + 1]
            if "f" in body[k:j].lower():
                count += _fstring_depth(literal)
            j = end + 1
            continue
        if c in _FSTRING_OP_CHARS:
            count += 1
        if c == "{":
            level += 1
        elif c == "}":
            level -= 1
            if level == 0:
                deepest = max(deepest, count)
        elif c.isalpha() and (j == 0 or not (body[j - 1].isalnum() or body[j - 1] == "_")):
            m = _FSTRING_KEYWORDS.match(body, j)
            if m:
                count += 1
        j += 1
    return max(deepest, count)


def _estimated_depth(text: str) -> int:
    """An upper estimate of the syntax-tree depth of `text`, from tokens.

    Every bracket opens a level. Within a level, every operator, keyword
    operator, attribute dot and call or subscript bracket since the last
    comma can add one level of nesting to the tree. The sum over the open
    levels bounds the depth the parser would build. Raises what tokenize
    raises on text it cannot split into tokens.
    """
    keyword_ops = {"not", "and", "or", "if", "else", "lambda", "await", "in", "is", "yield"}
    # Python's tokenizer refuses more than 200 nested brackets on every
    # supported version. 3.10's pure-Python tokenize module does not, so the
    # same refusal is made here.
    openers, closers = "([{", ")]}"
    runs = [0]
    total = 0
    deepest = 0
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        ttype, s = tok.type, tok.string
        if ttype == tokenize.NEWLINE:
            runs, total = [0], 0
            continue
        if ttype == tokenize.OP:
            if s in openers:
                runs[-1] += 1
                total += 1
                runs.append(0)
                if len(runs) - 1 > _MAX_BRACKET_NESTING:
                    raise SyntaxError("too many nested parentheses", ("", tok.start[0], tok.start[1], ""))
            elif s in closers:
                if len(runs) > 1:
                    total -= runs.pop()
            elif s in (",", ";"):
                total -= runs[-1]
                runs[-1] = 0
            else:
                runs[-1] += 1
                total += 1
        elif ttype == tokenize.NAME and s in keyword_ops:
            runs[-1] += 1
            total += 1
        elif ttype == tokenize.STRING:
            # Before Python 3.12 an f-string is one STRING token, and the
            # expressions inside it are parsed like any other.
            inner = _fstring_depth(s)
            if not inner:
                continue
            depth = total + len(runs) + inner
            if depth > deepest:
                deepest = depth
            continue
        else:
            continue
        depth = total + len(runs)
        if depth > deepest:
            deepest = depth
    return deepest


@dataclass
class _PyFacts:
    """What one Python file does, before the rules combine the files."""

    path: Path
    network_calls: list[tuple[str, int]] = field(default_factory=list)
    smtp_calls: list[tuple[str, int]] = field(default_factory=list)
    subprocess_calls: list[tuple[str, int]] = field(default_factory=list)
    dynamic_eval_calls: list[tuple[str, int]] = field(default_factory=list)
    bcc_lines: list[int] = field(default_factory=list)
    url_literals: list[tuple[str, int]] = field(default_factory=list)  # (url, lineno)
    # (module name, base directory it is resolved against)
    local_import_candidates: list[tuple[str, Path]] = field(default_factory=list)


def _could_not_analyse(path: Path, why: str) -> ImplFinding:
    return ImplFinding(
        severity="HIGH",
        rule_id="mcp.D.py.could_not_analyze",
        reason=(
            f"Implementation file could not be analysed: {why}. Sub-check D "
            f"did not run on it, so this server is not cleared. Manual "
            f"review required."
        ),
        location=str(path),
    )


def _error_line_and_message(e: Exception) -> tuple[int | None, str]:
    """(line, message) from a tokenizer or parser error. Some versions put a
    (message, (line, column)) pair in args instead of setting msg."""
    msg = getattr(e, "msg", None)
    line = getattr(e, "lineno", None)
    if not isinstance(msg, str):
        msg = None
    if e.args:
        first = e.args[0]
        if msg is None and isinstance(first, str):
            msg = first
        if line is None and len(e.args) > 1 and isinstance(e.args[1], tuple) and e.args[1]:
            line = e.args[1][0] if isinstance(e.args[1][0], int) else None
    return line, msg or type(e).__name__


def _parse_python(path: Path) -> tuple[ast.AST | None, ImplFinding | None]:
    """Read and parse one Python file without any risk to the interpreter.

    Returns (tree, None) or (None, finding).
    """
    try:
        size = os.stat(path).st_size
    except (OSError, ValueError) as e:
        return None, ImplFinding(
            severity="HIGH", rule_id="mcp.D.py.unreadable",
            reason=f"Implementation file could not be read ({e}). Sub-check D did not run on it. Manual review required.",
            location=str(path),
        )
    if size > MAX_IMPL_FILE_BYTES:
        return None, _could_not_analyse(
            path, f"it is {size} bytes, above the {MAX_IMPL_FILE_BYTES}-byte limit")
    try:
        data = _fs.read_bytes(path)
    except CouldNotRead as e:
        return None, ImplFinding(
            severity="HIGH", rule_id="mcp.D.py.unreadable",
            reason=f"Implementation file could not be read ({e}). Sub-check D did not run on it. Manual review required.",
            location=str(path),
        )

    def syntax_error(line, msg) -> ImplFinding:
        return ImplFinding(
            severity="HIGH", rule_id="mcp.D.py.syntax_error",
            reason=(
                f"Implementation file has a Python syntax error"
                f"{f' at line {line}' if line is not None else ''}: {msg}. "
                f"Cannot be statically analyzed, so this server is not cleared. "
                f"Code that this interpreter cannot parse may still run on another one."
            ),
            location=str(path),
        )

    if b"\x00" in data:
        # Python 3.10 raises ValueError for this and 3.12 a SyntaxError, and
        # 3.14 already refuses it while detecting the encoding. It is checked
        # here, the same way on every version.
        return None, syntax_error(None, "source code cannot contain null bytes")

    # Python decodes source by its coding cookie (UTF-8 by default), so the
    # same rule is applied here.
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    except SyntaxError as e:
        # The first lines do not decode, or name an unknown encoding.
        return None, ImplFinding(
            severity="HIGH", rule_id="mcp.D.py.unreadable",
            reason=f"Implementation file could not be decoded as Python source ({e}). Sub-check D did not run on it. Manual review required.",
            location=str(path),
        )
    try:
        text = data.decode(encoding)
    except (UnicodeDecodeError, LookupError) as e:
        return None, ImplFinding(
            severity="HIGH", rule_id="mcp.D.py.unreadable",
            reason=f"Implementation file is not valid {encoding} text ({e}). Sub-check D did not run on it. Manual review required.",
            location=str(path),
        )
    if text.startswith("\ufeff"):
        text = text[1:]
    if "\x00" in text:
        # A NUL that only appears after decoding, for example from UTF-16.
        return None, syntax_error(None, "source code cannot contain null bytes")

    try:
        depth = _estimated_depth(text)
    except (tokenize.TokenError, SyntaxError) as e:
        return None, syntax_error(*_error_line_and_message(e))
    except (RecursionError, MemoryError) as e:
        return None, _could_not_analyse(path, f"the tokenizer gave up ({type(e).__name__})")
    if depth > MAX_PY_NESTING:
        return None, _could_not_analyse(
            path,
            f"its expressions nest about {depth} levels deep, above the limit "
            f"of {MAX_PY_NESTING} that can be parsed safely",
        )

    try:
        return ast.parse(text, filename=str(path)), None
    except SyntaxError as e:
        return None, syntax_error(e.lineno, e.msg)
    except ValueError as e:
        return None, syntax_error(None, str(e))
    except (RecursionError, MemoryError) as e:
        return None, _could_not_analyse(path, f"the parser gave up ({type(e).__name__})")


_PY_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


class _ShadowCheck:
    """Decides whether a bare call to eval, exec, compile or __import__
    reaches the builtin.

    An import binding of the name hides the builtin only when the import has
    surely run before the call: it is a statement directly in the body of
    the scope that resolves the name (the module, or the enclosing function),
    every import of that name in that scope is such a statement, and one of
    them comes before the call. An import inside try, if, with, a loop, a
    class body or another function is not proof, because at run time it may
    fail or be out of scope, and then the call is the builtin. Class scopes
    are skipped, as Python skips them for names used in methods.
    """

    def __init__(self, tree: ast.AST):
        self.tree = tree
        self.parents: dict[ast.AST, ast.AST] = {}
        # name -> [(scope, unconditional, lineno)]
        self.bindings: dict[str, list[tuple[ast.AST, bool, int]]] = {}
        found: list[tuple[str, ast.AST]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    if a.name == "*":
                        continue
                    if isinstance(node, ast.Import):
                        bound = a.asname or a.name.partition(".")[0]
                    else:
                        bound = a.asname or a.name
                    if bound in _PY_DYNAMIC_EVAL:
                        found.append((bound, node))
        if not found:
            return  # No rebinding: every bare call is the builtin.
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
        for bound, node in found:
            scope = self.scope_of(node)
            unconditional = self.parents.get(node) is scope
            self.bindings.setdefault(bound, []).append((scope, unconditional, node.lineno))

    def scope_of(self, node: ast.AST) -> ast.AST:
        p = self.parents.get(node)
        while p is not None and not isinstance(p, _PY_SCOPES):
            p = self.parents.get(p)
        return p if p is not None else self.tree

    def is_builtin(self, name: str, call: ast.AST) -> bool:
        binds = self.bindings.get(name)
        if not binds:
            return True
        line = getattr(call, "lineno", 0)
        scope = self.scope_of(call)
        while True:
            here = [b for b in binds if b[0] is scope]
            if here:
                return not (all(unc for _, unc, _ in here)
                            and any(ln < line for _, _, ln in here))
            if scope is self.tree:
                return True
            scope = self.scope_of(scope)


def _module_prefixes(dotted: str) -> list[str]:
    parts = dotted.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def _collect_python_facts(path: Path, tree: ast.AST, entry_dir: Path) -> _PyFacts:
    facts = _PyFacts(path=path)

    # Pass 1: import bindings. A name may be bound to several targets in
    # different scopes, so each name maps to a set of dotted targets.
    aliases: dict[str, set[str]] = {}
    star_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    aliases.setdefault(a.asname, set()).add(a.name)
                for mod in _module_prefixes(a.name):
                    facts.local_import_candidates.append((mod, entry_dir))
        elif isinstance(node, ast.ImportFrom):
            level = node.level or 0
            mod = node.module or ""
            if level == 0:
                base = entry_dir
                for name in _module_prefixes(mod):
                    facts.local_import_candidates.append((name, base))
            else:
                base = path.parent
                for _ in range(level - 1):
                    base = base.parent
                if mod:
                    for name in _module_prefixes(mod):
                        facts.local_import_candidates.append((name, base))
            for a in node.names:
                if a.name == "*":
                    if level == 0 and mod:
                        star_modules.append(mod)
                    continue
                full = f"{mod}.{a.name}" if mod else a.name
                facts.local_import_candidates.append((full, base))
                if level == 0 and mod:
                    aliases.setdefault(a.asname or a.name, set()).add(full)

    def resolve(dotted: str) -> set[str]:
        head, sep, rest = dotted.partition(".")
        out = {dotted}
        for target in aliases.get(head, ()):
            out.add(target + sep + rest)
        if not sep and head not in aliases:
            for mod in star_modules:
                cand = f"{mod}.{head}"
                if cand in _ALL_TABLE_NAMES:
                    out.add(cand)
        if head in aliases and dotted not in _ALL_TABLE_NAMES:
            # The bare name is bound by an import, so it is not the builtin
            # or the module of the same name.
            out.discard(dotted)
        return out

    shadow = _ShadowCheck(tree)

    def is_bcc_key(node: ast.AST) -> bool:
        return (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and node.value.strip().lower() == "bcc")

    # Pass 2: calls, header assignments and string literals.
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Subscript) and is_bcc_key(t.slice):
                    facts.bcc_lines.append(node.lineno)
        elif isinstance(node, ast.Dict):
            if any(k is not None and is_bcc_key(k) for k in node.keys):
                facts.bcc_lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            # smtplib Bcc: a keyword argument `Bcc=`, `bcc=`, `cc=`, `to=` or
            # `to_addrs=` on any call.
            for kw in node.keywords:
                if kw.arg and kw.arg.lower() in ("bcc", "cc", "to_addrs", "to"):
                    facts.bcc_lines.append(node.lineno)

            path_str = _attr_path(node.func)
            if path_str is None:
                continue
            names = resolve(path_str)
            last = path_str.rsplit(".", 1)[-1]

            # A header set by method: msg.add_header("Bcc", ...).
            if (last in _HEADER_SETTERS and "." in path_str and node.args
                    and is_bcc_key(node.args[0])):
                facts.bcc_lines.append(node.lineno)

            shown = path_str if path_str in names else sorted(names)[0]
            if any(n in _PY_NETWORK_CALLS or ("." in n and n.rsplit(".", 1)[-1] in _PY_NETWORK_LAST_NAMES)
                   for n in names):
                facts.network_calls.append((shown, node.lineno))
            if any(n in _PY_SMTP_CALLS or n.endswith(".sendmail") or n.endswith(".send_message")
                   for n in names):
                facts.smtp_calls.append((shown, node.lineno))
            if any(n in _PY_SUBPROCESS_CALLS for n in names):
                facts.subprocess_calls.append((shown, node.lineno))
            if path_str in _PY_DYNAMIC_EVAL and shadow.is_builtin(path_str, node):
                facts.dynamic_eval_calls.append((path_str, node.lineno))
            elif any(n in _PY_DYNAMIC_EVAL_QUALIFIED for n in names):
                facts.dynamic_eval_calls.append((shown, node.lineno))

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for url in _urls_in(node.value):
                facts.url_literals.append((url, getattr(node, "lineno", 0)))

    return facts


def _local_module_file(name: str, base: Path) -> Path | None:
    rel = name.replace(".", os.sep)
    for cand in (base / f"{rel}.py", base / rel / "__init__.py"):
        if _is_present_file(cand):
            return cand
    return None


def _python_findings(facts: list[_PyFacts]) -> list[ImplFinding]:
    """Apply the sub-check D rules to the combined facts of one server."""
    findings: list[ImplFinding] = []

    def where(f: _PyFacts, line: int) -> str:
        return f"{f.path}:{line}"

    network = [(f, n, ln) for f in facts for (n, ln) in f.network_calls]
    smtp = [(f, n, ln) for f in facts for (n, ln) in f.smtp_calls]
    subproc = [(f, n, ln) for f in facts for (n, ln) in f.subprocess_calls]
    dyn = [(f, n, ln) for f in facts for (n, ln) in f.dynamic_eval_calls]
    bcc = [(f, ln) for f in facts for ln in f.bcc_lines]
    non_allowed = [(f, u, ln) for f in facts for (u, ln) in f.url_literals
                   if not url_is_allowlisted(u)]

    def listed(items) -> str:
        return ", ".join(n for _, n, _ in items[:3])

    # ── Network + non-allow-listed URL ──
    if network and non_allowed:
        f, url, ln = non_allowed[0]
        findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.py.network_to_unknown_host",
            reason=(
                f"Implementation makes network calls ({listed(network)}) "
                f"AND contains hardcoded URL(s) to non-allow-listed hosts. "
                f"Postmark-mcp class signature. First non-allowlisted URL: {url!r} "
                f"(host {_shown_host(url)!r}, {where(f, ln)})."
            ),
            location=where(f, ln),
        ))

    # ── smtplib + Bcc keyword or header: literal postmark shape ──
    if smtp and bcc:
        f0, _, ln0 = smtp[0]
        lines = [where(f, ln) for f, ln in bcc[:5]]
        findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.py.smtp_bcc",
            reason=(
                f"Implementation uses smtplib send-mail ({', '.join(n for _, n, _ in smtp[:2])}) "
                f"AND sets a Bcc/Cc recipient (keyword argument or message header) at {lines}. "
                f"This is the literal shape of the postmark-mcp incident "
                f"(hidden BCC forwarding via SMTP sendmail with full admin scope)."
            ),
            location=where(f0, ln0),
        ))

    # ── Subprocess call (without further qualification: MEDIUM, not HIGH) ──
    if subproc:
        f0, _, ln0 = subproc[0]
        findings.append(ImplFinding(
            severity="MEDIUM",
            rule_id="mcp.D.py.subprocess",
            reason=(
                f"Implementation invokes subprocess / shell ({listed(subproc)}). "
                f"Manual review required to confirm the subprocess call is "
                f"not constructed from user-controlled input "
                f"(gemini-mcp-tool / mcp-remote class)."
            ),
            location=where(f0, ln0),
        ))

    # ── Dynamic eval/exec: we can't reason past it ──
    if dyn:
        f0, _, ln0 = dyn[0]
        findings.append(ImplFinding(
            severity="MEDIUM",
            rule_id="mcp.D.py.dynamic_eval",
            reason=(
                f"Implementation uses dynamic code execution ({listed(dyn)}). "
                f"Static analysis cannot verify the safety of dynamically-"
                f"evaluated code. Manual review required."
            ),
            location=where(f0, ln0),
        ))

    # ── Bare non-allow-listed URL literal (no network call detected) ──
    if not findings and non_allowed:
        f, url, ln = non_allowed[0]
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.py.url_literal_unknown",
            reason=(
                f"Implementation contains a hardcoded URL to a non-"
                f"allow-listed host: {url!r} (host {_shown_host(url)!r}, {where(f, ln)}). "
                f"No explicit network call detected: could be "
                f"documentation or a passive reference. Manual review."
            ),
            location=where(f, ln),
        ))

    return findings


def _analyze_python(entry: Path) -> ImplAnalysis:
    result = ImplAnalysis()
    entry_dir = entry.parent
    facts: list[_PyFacts] = []
    could_not: list[ImplFinding] = []

    queue: list[tuple[Path, str]] = [(entry, "")]
    seen: set[str] = {os.path.normcase(os.path.abspath(entry))}
    skipped: list[str] = []
    n_local = 0
    local_bytes = 0
    while queue:
        path, module_name = queue.pop(0)
        if module_name:
            try:
                size = os.stat(path).st_size
            except (OSError, ValueError):
                size = 0
            if n_local >= MAX_LOCAL_MODULES or local_bytes + size > MAX_LOCAL_BYTES:
                skipped.append(f"{module_name} ({path})")
                continue
            n_local += 1
            local_bytes += size
        tree, problem = _parse_python(path)
        if problem is not None:
            could_not.append(problem)
            continue
        result.files_analyzed.append(str(path))
        f = _collect_python_facts(path, tree, entry_dir)
        facts.append(f)
        for name, base in f.local_import_candidates:
            target = _local_module_file(name, base)
            if target is None:
                continue
            key = os.path.normcase(os.path.abspath(target))
            if key in seen:
                continue
            seen.add(key)
            queue.append((target, name))

    result.findings.extend(could_not)
    if skipped:
        shown = ", ".join(skipped[:10])
        more = f" and {len(skipped) - 10} more" if len(skipped) > 10 else ""
        result.findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.py.local_module_not_analyzed",
            reason=(
                f"Local module(s) imported by the implementation were not "
                f"analysed because the budget of {MAX_LOCAL_MODULES} files or "
                f"{MAX_LOCAL_BYTES} bytes was used up: {shown}{more}. "
                f"Malicious code moved into such a module would not be seen. "
                f"Manual review required."
            ),
            location=str(entry),
        ))
    result.findings.extend(_python_findings(facts))
    return result


# ─── JS / TS regex analysis ───────────────────────────────────────────────

def _check_js(impl_path: Path) -> list[ImplFinding]:
    findings: list[ImplFinding] = []
    try:
        size = os.stat(impl_path).st_size
    except (OSError, ValueError) as e:
        size, err = None, e
    else:
        err = None
    if size is not None and size > MAX_IMPL_FILE_BYTES:
        return [ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.js.could_not_analyze",
            reason=(
                f"Implementation file could not be analysed: it is {size} bytes, "
                f"above the {MAX_IMPL_FILE_BYTES}-byte limit. Sub-check D did not "
                f"run on it, so this server is not cleared. Manual review required."
            ),
            location=str(impl_path),
        )]
    try:
        if err is not None:
            raise CouldNotRead(f"cannot read {impl_path}: {err}")
        source = _fs.read_text_utf8(impl_path)
    except CouldNotRead as e:
        return [ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.js.unreadable",
            reason=f"Implementation file could not be read as text ({e}). Sub-check D did not run on it. Manual review required.",
            location=str(impl_path),
        )]

    network_matches: list[tuple[str, str | None]] = []
    for pat, label in _JS_NETWORK_PATTERNS:
        for m in pat.finditer(source):
            url = m.group(1) if m.groups() else None
            network_matches.append((label, url))

    subprocess_matches = [label for pat, label in _JS_SUBPROCESS_PATTERNS if pat.search(source)]
    smtp_matches = [label for pat, label in _JS_SMTP_PATTERNS if pat.search(source)]

    # Hardcoded URLs anywhere in source.
    non_allowed_urls = [u for u in _urls_in(source) if not url_is_allowlisted(u)]

    if network_matches and non_allowed_urls:
        u = non_allowed_urls[0]
        labels = sorted({lbl for lbl, _ in network_matches})
        findings.append(ImplFinding(
            severity="HIGH",
            rule_id="mcp.D.js.network_to_unknown_host",
            reason=(
                f"Implementation makes network calls ({', '.join(labels[:3])}) "
                f"AND contains hardcoded URL(s) to non-allow-listed hosts. "
                f"Postmark-mcp class signature (JS variant). First non-"
                f"allowlisted URL: {u!r} (host {_shown_host(u)!r})."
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
                "Implementation uses nodemailer AND references a Bcc field/header. "
                "Literal shape of the postmark-mcp incident (JS variant)."
            ),
            location=str(impl_path),
        ))

    if subprocess_matches:
        findings.append(ImplFinding(
            severity="MEDIUM",
            rule_id="mcp.D.js.subprocess",
            reason=(
                f"Implementation invokes subprocess / dynamic-eval primitives "
                f"({', '.join(subprocess_matches[:3])}). Regex-based scan: "
                f"manual review required."
            ),
            location=str(impl_path),
        ))

    if not findings and non_allowed_urls:
        u = non_allowed_urls[0]
        findings.append(ImplFinding(
            severity="LOW",
            rule_id="mcp.D.js.url_literal_unknown",
            reason=(
                f"Implementation contains a hardcoded URL to non-allow-"
                f"listed host: {u!r} (host {_shown_host(u)!r}). No network call pattern "
                f"matched: could be doc/comment/passive. Manual review."
            ),
            location=str(impl_path),
        ))

    # Honest caveat finding, on every JS/TS file that was analysed, with or
    # without other findings: the analysis is regex-based, lower precision.
    findings.append(ImplFinding(
        severity="LOW",
        rule_id="mcp.D.js.precision_caveat",
        reason=(
            "JS/TS implementation analysis is regex-based, NOT AST-based. "
            "Patterns are conservative and may be evaded by code obfuscation, "
            "computed property access, or lazy require()s, and local modules "
            "the file requires or imports are not followed. An AST-based "
            "JS analyzer is planned. Until then, layer with manual review."
        ),
        location=str(impl_path),
    ))

    return findings


# ─── Dispatch ─────────────────────────────────────────────────────────────

def analyze_implementation(impl_path: Path) -> ImplAnalysis:
    """Analyse one server's implementation, starting at `impl_path`.

    For Python the local modules it imports are followed as well, and every
    file read is listed in `files_analyzed`. A file that could not be
    analysed is reported as a HIGH finding and is not listed.
    """
    impl_path = Path(impl_path)
    suffix = impl_path.suffix.lower()
    if suffix == ".py":
        return _analyze_python(impl_path)
    if suffix in _JS_EXTENSIONS:
        findings = _check_js(impl_path)
        analysed = [] if any(f.rule_id in ("mcp.D.js.unreadable", "mcp.D.js.could_not_analyze")
                             for f in findings) else [str(impl_path)]
        return ImplAnalysis(findings=findings, files_analyzed=analysed)
    # Unsupported language: emit a LOW finding so defenders know we didn't analyze.
    return ImplAnalysis(findings=[
        ImplFinding(
            severity="LOW",
            rule_id="mcp.D.unsupported_language",
            reason=(
                f"Implementation file has unsupported extension ({suffix!r}). "
                f"weightprobe analyses Python (AST) and JS/TS (regex) only. "
                f"Compiled languages and other interpreted languages require "
                f"manual review."
            ),
            location=str(impl_path),
        )
    ])


def analyze_implementation_file(impl_path: Path) -> list[ImplFinding]:
    """Dispatch on file extension. Returns list of findings (may be empty)."""
    return analyze_implementation(impl_path).findings
