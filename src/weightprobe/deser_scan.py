"""weightprobe.deser_scan: agent state, config and snapshot deserialization gate.

Ingest-time gate for SERIALIZED AGENT ARTIFACTS (pipeline snapshots, agent or
crew state, `team.json`, saved pipeline YAML, breakpoint dumps) BEFORE they
are loaded back into an agent framework.

Targets the "Trusted-Config Fallacy" class (SkillShell research, 2026): agent
frameworks scope deserialization-safety to *config* but route the same
class-from-string / object-injection gadget through *runtime state / memory /
snapshots* that cross trust boundaries (DB, remote, shared storage). Concretely
this gate flags the artifact-side signal of:

  - Haystack  `Pipeline.loads/load` -> `_deserialize_value` -> `import_class_by_name`
              (no allowlist) + `__new__`/setattr object injection      (SkillShell SS-006)
  - CrewAI    `BaseTool` `tool_type` -> `importlib.import_module`        (SkillShell SS-003)
              + `trained_agents_data.pkl` auto-load                      (SkillShell SS-001)
  - MetaGPT   `Message.check_instruct_content` -> `import_class(ic['class'], ic['module'])`
              + `actionoutput_str_to_mapping` `eval()`                   (CVE-2026-10566 / SS-008)
  - jsonpickle / pyyaml-unsafe `py/object`, `__reduce__` gadgets and
    `!!python/...` YAML tags

How it reads the artifact
-------------------------
The bytes are decoded the way `json.loads(bytes)` decodes them (UTF-8, UTF-8
with a BOM, UTF-16 and UTF-32, detected from the first bytes). The text is
parsed as JSON, then as JSON Lines, then as YAML with a safe loader. Nothing
is ever imported, constructed or executed: YAML is composed into its node
graph (where every `tag:yaml.org,2002:python/*` tag is flagged HIGH) and then
loaded with a SafeLoader that builds plain dicts, lists and strings for tags
it does not know, so a tag that `yaml.safe_load` would reject raises the
verdict and never hides the rest of the document.

The parsed data is walked iteratively with an explicit stack. Shared objects
(YAML aliases) are walked once, and the walk stops with a HIGH finding past
MAX_NODES visits, so an alias bomb or deep nesting finishes quickly.

The walk flags class-from-string references whose target is dangerous (HIGH),
a known load or exec sink under an allow-listed root (MEDIUM or HIGH), or
not allow-listed (MEDIUM, loader-dependent), plus eval-marker strings,
reduce-style gadget keys and embedded pickle streams (standard or URL-safe
base64, wrapped or unpadded, optionally in a data: URI, any protocol).

A raw-text pass runs alongside as additional evidence. It ignores URLs,
e-mail addresses, host names and file names.

Fail closed
-----------
Nothing analysed is never clean. These are HIGH findings, so the default
floor exits 1:

  - deser.could_not_parse      no structured parser accepted the artifact
                               (not text, invalid JSON and invalid YAML,
                               nested too deeply, or PyYAML missing)
  - deser.empty_artifact       the artifact holds no document at all
  - deser.pickle_file          the artifact is a pickle stream: scan it with
                               `weightprobe pickle-deep`
  - deser.node_budget_exceeded the walk stopped before the end

An artifact that cannot be read at all raises CouldNotRead (exit 2).

DOES NOT catch:
  - Whether the CONSUMING loader actually has an allowlist. A MEDIUM
    class-from-string ref is safe if the target framework allow-lists it. We
    cannot know the consumer's gate from the artifact alone. MEDIUM = review.
  - Obfuscated or constructed class names (for example bytes indirection or
    `getattr(importlib.import_module(b64decode(...)), ...)`). Static artifact
    scanning sees only literal strings.
  - Pickle payloads themselves. A pickle file or blob is flagged, but opcode
    analysis is `pickle-deep`'s job: we emit a pointer, not a verdict.
  - Framework schemas that don't use the recognized class-from-string keys.
  - The attack only fires if the consuming framework deserializes via
    class-from-string (Haystack, CrewAI and MetaGPT do). For frameworks that
    don't, a flag is informational.

PyYAML is a hard dependency. If it is missing anyway (a broken install), a
YAML artifact gets deser.could_not_parse and the raw-text pass still runs.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import keyword
import pickletools
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from weightprobe import _fs

try:
    import yaml
except ImportError:  # a broken install: YAML artifacts then fail closed
    yaml = None

__all__ = ["DeserFinding", "DeserReport", "scan_agent_artifact", "MAX_NODES"]


# Visits of the parsed data (and, separately, of the YAML node graph) before
# the walk stops with deser.node_budget_exceeded. Shared objects are walked
# once, so this bounds hostile input without limiting real snapshots, which
# hold far fewer nodes.
MAX_NODES = 1_000_000

# A location keeps at most this many trailing path segments, so a finding
# deep inside nested data costs a bounded amount of text.
_MAX_LOC_SEGMENTS = 64


# --- Policy lists -----------------------------------------------------------
# Module roots whose import/instantiation is a code-exec primitive. A
# class-from-string ref to any of these is HIGH (clear malice: no benign agent
# artifact names os/subprocess/etc. as a component type).
DANGEROUS_MODULE_ROOTS = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "builtins", "__builtin__",
    "importlib", "imp", "runpy", "socket", "ssl", "pty", "shutil", "ctypes",
    "cffi", "code", "codeop", "pickle", "cPickle", "_pickle", "marshal",
    "shelve", "dill", "cloudpickle", "joblib", "commands", "popen2",
    "multiprocessing", "pdb", "bdb", "webbrowser", "platform", "fcntl",
    "operator", "functools", "asyncio", "signal", "timeit", "venv",
})

# Callable names that are an exec or import sink wherever they sit in a
# dotted path. They are compared with each segment exactly (case ignored),
# never as substrings, and only for values that contain a "." or ":"
# separator: a bare word such as "system" (a LangChain message type) is not
# a path. A bare dangerous module root ("subprocess") is still HIGH.
DANGEROUS_CALLABLE_NAMES = frozenset({
    "system", "popen", "popen2", "popen3", "popen4", "getoutput",
    "getstatusoutput", "check_output", "check_call", "startfile",
    "spawn", "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve",
    "spawnvp", "spawnvpe", "posix_spawn", "posix_spawnp",
    "exec", "execl", "execle", "execlp", "execlpe", "execv", "execve",
    "execvp", "execvpe", "eval", "__import__", "import_module", "load_module",
    "getattr", "fromstring", "create_subprocess_exec",
    "create_subprocess_shell", "b64decode", "__reduce__", "__reduce_ex__",
})

# Kept for callers that imported the old name. The matching is now by
# segment, see DANGEROUS_CALLABLE_NAMES.
DANGEROUS_CALLABLE_SUBSTRINGS = tuple(sorted(DANGEROUS_CALLABLE_NAMES))

# Module roots that are the EXPECTED, benign content of an agent artifact
# (framework component/tool/action classes) or safe value types. A
# class-from-string ref rooted here is clean, unless it is one of the sinks
# below. This keeps the FP rate about 0 on real snapshots, which are full of
# legitimate framework class refs.
SAFE_MODULE_ROOTS = frozenset({
    # agent frameworks
    "haystack", "haystack_integrations", "crewai", "crewai_core", "crewai_tools",
    "metagpt", "langchain", "langchain_core", "langchain_community",
    "langchain_text_splitters", "langgraph", "llama_index", "autogen",
    "autogen_agentchat", "autogen_core", "semantic_kernel", "pydantic_ai",
    "letta", "dspy", "haystack_experimental",
    # safe value types that legitimately round-trip
    "datetime", "decimal", "fractions", "uuid", "pathlib", "collections",
    "enum", "typing", "dataclasses", "numpy", "pandas", "torch",
})

# Known execution or deserialization sinks under otherwise allow-listed (or
# framework) roots: dotted path -> (severity, what it does). HIGH where the
# reference alone unpickles or runs fetched code (the same effect as the
# pickle root, which is HIGH). MEDIUM where the reference is a legitimate but
# powerful tool that a reviewer must confirm (loader-dependent, like any
# MEDIUM).
_SINK_REFS = {
    "torch.load": ("HIGH", "unpickles the file it is given"),
    "torch.serialization.load": ("HIGH", "unpickles the file it is given"),
    "torch.hub.load": ("HIGH", "downloads a repository and runs its hubconf.py"),
    "torch.hub.load_state_dict_from_url": ("HIGH", "downloads a file and unpickles it"),
    "pandas.read_pickle": ("HIGH", "unpickles the file it is given"),
    "pandas.io.pickle.read_pickle": ("HIGH", "unpickles the file it is given"),
    "numpy.load": ("MEDIUM", "unpickles object arrays when allow_pickle is true"),
    "numpy.lib.npyio.load": ("MEDIUM", "unpickles object arrays when allow_pickle is true"),
}
# numpy.load becomes HIGH when its parameters turn allow_pickle on.
_ALLOW_PICKLE_SINKS = frozenset({"numpy.load", "numpy.lib.npyio.load"})

# Shell and code-interpreter tool classes, matched by their final segment
# under these roots.
_EXEC_TOOL_ROOTS = frozenset({
    "langchain", "langchain_community", "langchain_experimental",
    "crewai_tools", "llama_index", "autogen", "autogen_core", "autogen_ext",
})
_EXEC_TOOL_NAMES = frozenset({
    "ShellTool", "BashProcess", "TerminalTool", "PythonREPLTool",
    "PythonAstREPLTool", "PythonREPL", "PythonInputs", "CodeInterpreterTool",
    "LocalCommandLineCodeExecutor",
})

# Keys that carry a class-from-string reference across frameworks.
# (Haystack/CrewAI: type/tool_type, MetaGPT: class+module, jsonpickle:
#  py/object, py/type and py/function, generic: __class__/_type/callable,
#  MetaGPT Message: cause_by, Hydra: _target_.)
CLASS_KEYS = frozenset({
    "type", "_type", "tool_type", "__class__", "py/object", "py/type",
    "py/function", "callable", "cause_by", "class", "cls", "class_name",
    "_target_",
})

# Keys that make a deserializer call an arbitrary callable. A plain "reduce"
# key is ordinary data (a map/reduce step) and is not listed.
GADGET_KEYS = frozenset({
    "__reduce__", "__reduce_ex__", "py/reduce", "py/newobj", "py/repr",
})

# Module roots whose attribute access in a string value is an eval payload.
_EVAL_ROOTS = frozenset({"os", "subprocess", "sys", "importlib", "builtins", "socket", "shutil"})

# Eval-marker value patterns (MetaGPT actionoutput_str_to_mapping eval sink,
# and generic python-expression smuggling). Every alternative starts with a
# literal, so the search is linear. Lambda syntax is checked by _has_lambda
# and module attribute access by _dotted_refs.
_EVAL_MARKER_RE = re.compile(
    r"\(\s*<class\s|"               # "(<class 'str'>, Ellipsis)" MetaGPT marker
    r"__import__\s*\(|__reduce__|__class__\s*\.|__mro__|__subclasses__|"
    r"\beval\s*\(|\bexec\s*\(|\bcompile\s*\("
)

# A Python lambda: the keyword, a parameter list, then a colon, all within
# _LAMBDA_WINDOW characters. The bare word in prose ("an AWS lambda for
# reports") does not match. A hand parser over a bounded window keeps the
# cost linear in the input.
_LAMBDA_KW_RE = re.compile(r"(?<!\w)lambda(?!\w)")
_LAMBDA_WINDOW = 200
_NAME_AT_RE = re.compile(r"[A-Za-z_]\w*")
_WS_AT_RE = re.compile(r"\s*")
_DEFAULT_STOP_RE = re.compile(r"[()\[\]{}'\",:\\]")
_STRING_STOP_RE = {"'": re.compile(r"[\\']"), '"': re.compile(r'[\\"]')}
_PY_KEYWORDS = frozenset(keyword.kwlist)

# A class-from-string value that is an import path: module(.sub)*.Name, or
# the module:attr form (pkgutil.resolve_name, entry points, Hydra). The
# checks are split so that none of them backtracks.
_LOOSE_DOTTED_RE = re.compile(r"[A-Za-z_][\w.]*")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_SEGMENT_SPLIT_RE = re.compile(r"[.:]")

# Followed by call or subscript syntax: "os.system (" or "os.environ[".
_CALL_AFTER_RE = re.compile(r"[ \t]*[(\[]")
# The tail of a URL after "://", and the domain of an e-mail address. Both
# are matched only at a fixed position (after a literal anchor).
_URL_TAIL_RE = re.compile(r"[^\s\"'<>\\]*")
_EMAIL_DOMAIN_RE = re.compile(r"[\w\-]+(?:\.[\w\-]+)+")
_SCHEME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-")
_ASCII_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_MAX_SCHEME = 64
_MAX_EMAIL_LOCAL = 256
# A last segment that makes a dotted token a host name or a file name.
_NOT_A_REF_SUFFIXES = frozenset({
    # common top-level domains, and the RFC 2606 names
    "com", "org", "net", "io", "ai", "dev", "app", "co", "uk", "de", "fr",
    "edu", "gov", "info", "me", "us", "cloud", "tech", "xyz", "example",
    "test", "invalid", "localhost", "local", "internal",
    # common file extensions
    "py", "pyc", "txt", "md", "rst", "json", "jsonl", "yaml", "yml", "toml",
    "ini", "cfg", "conf", "csv", "tsv", "log", "html", "htm", "xml", "js",
    "ts", "sh", "bat", "ps1", "pdf", "png", "jpg", "jpeg", "gif", "svg",
    "zip", "tar", "gz", "whl", "pkl", "pickle", "pt", "pth", "bin",
    "safetensors", "npy", "npz", "h5", "onnx", "lock", "env",
})

# pickle: protocol 2 to 5 begin with the PROTO opcode 0x80 and the protocol.
_PICKLE_PROTO_MIN, _PICKLE_PROTO_MAX = 2, 5
_PICKLE_PARSE_ERRORS = (ValueError, IndexError, KeyError, TypeError, OverflowError, EOFError)
_IDENT_PATH_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
# The first byte of every pickle opcode.
_OPCODE_BYTES = frozenset(ord(op.code) for op in pickletools.opcodes)
# Opcodes that make the unpickler import an object by name. Every call
# opcode (REDUCE, OBJ, NEWOBJ, BUILD) needs an object to call first. EXT1,
# EXT2 and EXT4 are left out: they look up copyreg's extension registry,
# which is empty by default, and their bytes (0x82 to 0x84) are common in
# random data.
_IMPORT_OPS = frozenset({"GLOBAL", "INST", "STACK_GLOBAL"})
# A stream with no import opcode that is followed by more bytes counts as a
# pickle only with at least this many opcodes before STOP. Text such as
# "N.B. read this", "Version: 1\n..." or "Georgemas.\n" parses as one
# opcode and a STOP.
_MIN_DATA_OPS_WITH_TRAILER = 3

# The header is short in practice, so every part is bounded.
_DATA_URI_RE = re.compile(
    r"data:[\w.+\-]{0,100}(?:/[\w.+\-]{0,100})?(?:;[\w.+\-]{1,100}=[^;,]{0,200}){0,10};base64,",
    re.I)
_B64_RE = re.compile(r"[A-Za-z0-9+/_\-]+={0,2}")
_B64_URLSAFE = str.maketrans("-_", "+/")
_WS_RE = re.compile(r"\s+")

_YAML_PY_TAG = "tag:yaml.org,2002:python/"
_RAW_PY_TAG_RE = re.compile(r"!!python/|!python/|tag:yaml\.org,2002:python/")


@dataclass
class DeserFinding:
    """A single finding on a serialized agent artifact."""
    severity: str  # "LOW" | "MEDIUM" | "HIGH"
    rule_id: str
    reason: str
    location: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DeserReport:
    artifact_path: str
    detected_format: str            # "json" | "jsonl" | "yaml" | "pickle" | "raw"
    structured_parsed: bool
    n_nodes_walked: int
    n_class_refs: int
    n_findings: int
    findings: list[DeserFinding] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return self.n_findings == 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_clean"] = self.is_clean
        return d


# --- Locations --------------------------------------------------------------
# A location is a linked chain (parent, segment), rendered only when a
# finding needs it. Building "a.b.c..." strings for every node would cost
# time quadratic in the nesting depth.

def _loc(parent, segment: str):
    return (parent, segment)


def _render(loc) -> str:
    segs: list[str] = []
    while loc is not None and len(segs) < _MAX_LOC_SEGMENTS:
        segs.append(loc[1])
        loc = loc[0]
    segs.reverse()
    text = "".join(segs)
    if loc is not None:
        return "..." + text
    return text[1:] if text.startswith(".") else text


def _key_segment(k) -> str:
    return "." + str(k)


# --- Classification ---------------------------------------------------------

def _module_root(dotted: str) -> str:
    """The first path segment. "." and ":" both separate segments."""
    return _SEGMENT_SPLIT_RE.split(dotted.strip(), 1)[0]


def _is_import_path(value: str) -> bool:
    """True for module(.sub)*.Name and for module.sub:attr(.attr)*.

    A single "a:b" with no dot in the module part is not taken as a path:
    values such as "chat:human" are labels far more often than references.
    """
    if ":" in value:
        mod, sep, attr = value.partition(":")
        return ("." in mod and ":" not in attr
                and _IDENT_PATH_RE.fullmatch(mod) is not None
                and _IDENT_PATH_RE.fullmatch(attr) is not None)
    return ("." in value and _LOOSE_DOTTED_RE.fullmatch(value) is not None
            and _IDENT_RE.fullmatch(value.rsplit(".", 1)[1]) is not None)


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "on")
    return v is True or (isinstance(v, int) and not isinstance(v, bool) and v != 0)


def _has_truthy_key(node, key: str, budget: int = 10_000) -> bool:
    """True when `key` is set to a true value anywhere below `node`."""
    stack, seen = [node], set()
    while stack and budget > 0:
        cur = stack.pop()
        budget -= 1
        if isinstance(cur, (dict, list, tuple)):
            if id(cur) in seen:
                continue
            seen.add(id(cur))
        if isinstance(cur, dict):
            for k, v in cur.items():
                if k == key and _truthy(v):
                    return True
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return False


def _classify_class_ref(dotted: str, location: str, owner=None) -> DeserFinding | None:
    """Classify a class-from-string reference value.

    owner: the mapping that holds the reference, consulted for parameters
    that change what a sink does (numpy.load allow_pickle).
    """
    dotted = dotted.strip()
    segments = [s for s in _SEGMENT_SPLIT_RE.split(dotted) if s]
    root = _module_root(dotted)
    # "." and ":" both separate a module from its attributes
    # (pkgutil.resolve_name and entry points accept "os:system").
    has_sep = "." in dotted or ":" in dotted
    # A dangerous module root is HIGH also as a bare word ({"tool_type":
    # "subprocess"} reaches importlib.import_module). The callable-name check
    # needs a separator: a bare "system" is a LangChain message type.
    if root in DANGEROUS_MODULE_ROOTS or (
            has_sep and any(s.lower() in DANGEROUS_CALLABLE_NAMES for s in segments)):
        return DeserFinding(
            "HIGH", "deser.dangerous_class",
            f"class-from-string references a code-exec primitive: {dotted!r} "
            f"(deserializing this imports/instantiates an exec sink)",
            location,
        )
    path = dotted.replace(":", ".") if dotted.count(":") == 1 else dotted
    sink = _SINK_REFS.get(path)
    if sink is not None:
        severity, what = sink
        if path in _ALLOW_PICKLE_SINKS and owner is not None \
                and _has_truthy_key(owner, "allow_pickle"):
            severity, what = "HIGH", "unpickles object arrays, and allow_pickle is true"
        return DeserFinding(
            severity, "deser.load_or_exec_sink",
            f"class-from-string references a load or exec sink under an "
            f"allow-listed root: {dotted!r} ({what})",
            location,
        )
    if root in _EXEC_TOOL_ROOTS and segments and segments[-1] in _EXEC_TOOL_NAMES:
        return DeserFinding(
            "MEDIUM", "deser.load_or_exec_sink",
            f"class-from-string references a shell or code-execution tool: "
            f"{dotted!r} (review: the agent gets to run commands or code)",
            location,
        )
    if root in SAFE_MODULE_ROOTS:
        return None  # expected framework/stdlib class: clean
    if _is_import_path(dotted):
        return DeserFinding(
            "MEDIUM", "deser.unrestricted_class_from_string",
            f"class-from-string to a non-allow-listed module: {dotted!r} "
            f"(loader-dependent: RCE if the consumer imports it without an allowlist)",
            location,
        )
    return None


def _url_and_email_spans(text: str) -> list[tuple[int, int]]:
    """Spans of URLs and e-mail addresses, found from their literal anchors
    ("://" and "@") so the cost is linear in the text.

    An e-mail-like token followed by call or subscript syntax
    ("0@os.system(...)") is code, not an address, and is not returned.
    """
    spans: list[tuple[int, int]] = []
    if "://" in text:
        pos = 0
        while True:
            k = text.find("://", pos)
            if k < 0:
                break
            start, lo = k, max(pos, k - _MAX_SCHEME)
            while start > lo and text[start - 1] in _SCHEME_CHARS:
                start -= 1
            while start < k and text[start] not in _ASCII_LETTERS:
                start += 1
            if start == k:  # no scheme before "://"
                pos = k + 3
                continue
            end = _URL_TAIL_RE.match(text, k + 3).end()
            spans.append((start, end))
            pos = end
    if "@" in text:
        urls = spans[:]  # in text order, not overlapping
        u = 0
        pos = 0
        while True:
            k = text.find("@", pos)
            if k < 0:
                break
            pos = k + 1
            while u < len(urls) and urls[u][1] <= k:
                u += 1
            if u < len(urls) and urls[u][0] <= k:
                continue  # inside a URL, already blanked
            start, lo = k, max(0, k - _MAX_EMAIL_LOCAL)
            while start > lo and (text[start - 1].isalnum() or text[start - 1] in "_.+-"):
                start -= 1
            if start == k:
                continue
            m = _EMAIL_DOMAIN_RE.match(text, k + 1)
            if m is None:
                continue
            if _CALL_AFTER_RE.match(text, m.end()):
                continue
            spans.append((start, m.end()))
            pos = m.end()
    return spans


def _mask(text: str) -> str:
    """The text with URLs and e-mail addresses blanked to spaces."""
    spans = _url_and_email_spans(text)
    if not spans:
        return text
    spans.sort()
    out, pos = [], 0
    for a, b in spans:
        if b <= pos:
            continue
        a = max(a, pos)
        out.append(text[pos:a])
        out.append(" " * (b - a))
        pos = b
    out.append(text[pos:])
    return "".join(out)


_ROOT_TOKEN_RES: dict = {}


def _root_token_re(roots) -> re.Pattern:
    """root(.identifier)+ for one of `roots`, anchored on the root literal.

    Anchoring on the alternation of roots (as 0.5.0 did) keeps the scan
    linear: a long run of word characters is never rescanned.
    """
    key = frozenset(roots)
    rx = _ROOT_TOKEN_RES.get(key)
    if rx is None:
        alts = "|".join(re.escape(r) for r in sorted(key, key=len, reverse=True))
        rx = re.compile(r"\b(?:" + alts + r")(?:\.[A-Za-z_]\w*)+")
        _ROOT_TOKEN_RES[key] = rx
    return rx


def _dotted_refs(text: str, roots) -> list[re.Match]:
    """Dotted tokens rooted at one of `roots`, outside URLs, e-mail
    addresses, host names and file names.

    A token preceded by "." is an attribute of something else. Without call
    or subscript syntax after it, a token preceded by "/", "@" or "-", or
    followed by "/", "@" or "-", is a host or a path. With call syntax
    ("1-os.system(...)") it is code and is kept. A token whose last segment
    is a top-level domain or a file extension is a host or a file.
    """
    if "." not in text:
        return []
    masked = _mask(text) if ("://" in text or "@" in text) else text
    out = []
    for m in _root_token_re(roots).finditer(masked):
        tok = m.group(0)
        if tok.rsplit(".", 1)[1].lower() in _NOT_A_REF_SUFFIXES:
            continue
        before = masked[m.start() - 1] if m.start() > 0 else ""
        if before == ".":
            continue
        if _CALL_AFTER_RE.match(masked, m.end()) is None:
            after = masked[m.end()] if m.end() < len(masked) else ""
            if before in ("/", "@", "-") or after in ("/", "@", "-"):
                continue
        out.append(m)
    return out


def _skip_default(w: str, i: int) -> int:
    """Index of the "," or ":" that ends a lambda default starting at i,
    or -1. Brackets and string literals are skipped."""
    depth, start = 0, i
    while True:
        m = _DEFAULT_STOP_RE.search(w, i)
        if m is None:
            return -1
        c, j = m.group(0), m.start()
        if c in "([{":
            depth += 1
        elif c in ")]}":
            if depth == 0:
                return -1
            depth -= 1
        elif c in "'\"":
            k = j + 1
            while True:
                q = _STRING_STOP_RE[c].search(w, k)
                if q is None:
                    return -1
                if q.group(0) == "\\":
                    k = q.end() + 1
                    continue
                j = q.start()
                break
        elif c == "\\":
            j += 1
        elif depth == 0:
            return j if w[start:j].strip() else -1
        i = j + 1


def _lambda_head(w: str) -> bool:
    """True when `w`, the text after the keyword, is a parameter list and a
    colon: "", "x", "x, /", "*, k=1", "*args, **kw", "x=(1, 2)"."""
    n = len(w)
    i = _WS_AT_RE.match(w, 0).end()
    if i < n and w[i] == ":":
        return True
    while True:
        i = _WS_AT_RE.match(w, i).end()
        if i >= n:
            return False
        if w[i] == "/":
            i += 1
        elif w[i] == "*":
            stars = 2 if w.startswith("**", i) else 1
            i = _WS_AT_RE.match(w, i + stars).end()
            m = _NAME_AT_RE.match(w, i)
            if m is not None and m.group(0) not in _PY_KEYWORDS:
                i = m.end()
            elif stars == 2:
                return False
        else:
            m = _NAME_AT_RE.match(w, i)
            if m is None or m.group(0) in _PY_KEYWORDS:
                return False
            i = _WS_AT_RE.match(w, m.end()).end()
            if i < n and w[i] == "=":
                i = _skip_default(w, i + 1)
                if i < 0:
                    return False
        i = _WS_AT_RE.match(w, i).end()
        if i >= n:
            return False
        if w[i] == ":":
            return True
        if w[i] != ",":
            return False
        i = _WS_AT_RE.match(w, i + 1).end()
        if i < n and w[i] == ":":
            return True  # trailing comma: "lambda x,: x"


def _has_lambda(value: str) -> bool:
    if "lambda" not in value:
        return False
    for m in _LAMBDA_KW_RE.finditer(value):
        if _lambda_head(value[m.end():m.end() + _LAMBDA_WINDOW]):
            return True
    return False


def _is_eval_marker(value: str) -> bool:
    if _EVAL_MARKER_RE.search(value) or _has_lambda(value):
        return True
    return bool(_dotted_refs(value, _EVAL_ROOTS))


# --- Pickle detection -------------------------------------------------------

def _low_protocol_pickle(raw: bytes) -> bool:
    """True when `raw` starts with a well-formed protocol 0 or 1 pickle.

    pickle.load stops at the STOP opcode and ignores what follows, so bytes
    after STOP do not make the stream any less a pickle. The opcodes up to
    STOP are parsed with pickletools (which never imports or calls
    anything), GLOBAL and INST arguments must be dotted identifiers, and the
    stack effects must be consistent.

    When any byte follows STOP, a stream with no import opcode must hold at
    least _MIN_DATA_OPS_WITH_TRAILER opcodes. Text that starts like a tiny
    pickle ("N.B. ...", "Version: 1\n...") is one opcode and a STOP. A
    stream with an import opcode always counts.
    """
    if len(raw) < 2 or raw[0] not in _OPCODE_BYTES:
        return False
    n_ops = 0
    end = -1
    imports = False
    try:
        for op, arg, pos in pickletools.genops(raw):
            if op.name == "STOP":
                end = pos + 1
                break
            n_ops += 1
            if op.name in _IMPORT_OPS:
                imports = True
            if op.name in ("GLOBAL", "INST"):
                parts = str(arg).split(" ")
                if len(parts) != 2 or not all(_IDENT_PATH_RE.fullmatch(p) for p in parts):
                    return False
        if end < 0 or n_ops < 1:
            return False
        if end < len(raw) and not imports and n_ops < _MIN_DATA_OPS_WITH_TRAILER:
            return False
        pickletools.dis(raw[:end], out=io.StringIO())
    except _PICKLE_PARSE_ERRORS:
        # Bytes that are not a well-formed pickle: the answer is "not a
        # pickle", not "could not determine".
        return False
    return True


def _pickle_kind(raw: bytes) -> str | None:
    """'protocol N' when `raw` is a pickle stream, else None."""
    if len(raw) >= 2 and raw[0] == 0x80 and _PICKLE_PROTO_MIN <= raw[1] <= _PICKLE_PROTO_MAX:
        return f"protocol {raw[1]}"
    if _low_protocol_pickle(raw):
        return "protocol 0 or 1"
    return None


def _b64_decode(chars: str) -> bytes | None:
    body = chars.rstrip("=").translate(_B64_URLSAFE)
    if len(body) % 4 == 1:
        return None
    body += "=" * (-len(body) % 4)
    try:
        return base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        return None


def _maybe_base64_pickle(value: str, location: str) -> DeserFinding | None:
    """Flag base64 values that decode to a pickle stream.

    Accepts the standard and URL-safe alphabets, missing padding, line
    wrapping and a data: URI prefix. Protocol 2 to 5 are recognised by their
    header, protocol 0 and 1 by parsing the decoded stream up to STOP.
    """
    s = value.strip()
    m = _DATA_URI_RE.match(s)
    if m:
        s = s[m.end():]
    if any(c.isspace() for c in s):
        s = _WS_RE.sub("", s)
    if len(s) < 8 or not _B64_RE.fullmatch(s):
        return None
    if "=" in s.rstrip("="):
        return None
    head = _b64_decode(s[:4])
    if not head:
        return None
    if head[:1] == b"\x80" and len(head) >= 2 and 1 <= head[1] <= _PICKLE_PROTO_MAX:
        kind = f"protocol {head[1]}"
    else:
        if head[0] not in _OPCODE_BYTES:
            return None
        # The whole value is decoded and its prefix parsed: bytes after
        # STOP are ignored by pickle.loads, so they are ignored here too.
        raw = _b64_decode(s)
        if raw is None or not _low_protocol_pickle(raw):
            return None
        kind = "protocol 0 or 1"
    return DeserFinding(
        "HIGH", "deser.embedded_pickle",
        f"base64 value decodes to a pickle stream ({kind}): smuggled pickle payload, "
        "run `weightprobe pickle-deep` on the decoded bytes",
        location,
    )


# --- The walk ---------------------------------------------------------------

def _check_string(node: str, loc, findings: list[DeserFinding]) -> None:
    location = None
    if _is_eval_marker(node):
        location = _render(loc)
        findings.append(DeserFinding(
            "HIGH", "deser.eval_marker",
            f"value contains an eval-able / object-traversal payload: {node[:80]!r} "
            "(frameworks that eval() serialized mapping strings, for example MetaGPT "
            "actionoutput_str_to_mapping, reach RCE here)",
            location,
        ))
    pk = _maybe_base64_pickle(node, "")
    if pk:
        pk.location = location if location is not None else _render(loc)
        findings.append(pk)


def _walk(root, findings: list[DeserFinding]) -> tuple[int, int, bool]:
    """Walk parsed data. Returns (nodes visited, class refs, budget exceeded).

    Iterative with an explicit stack. A container or string reached twice
    (a YAML alias, or a cycle) is walked once.
    """
    n_nodes = 0
    n_refs = 0
    seen: set[int] = set()
    stack: list = [(root, None)]
    while stack:
        node, loc = stack.pop()
        n_nodes += 1
        if n_nodes > MAX_NODES:
            findings.append(DeserFinding(
                "HIGH", "deser.node_budget_exceeded",
                f"node budget exceeded: the walk stopped after {MAX_NODES} nodes, "
                "so the rest of the artifact was not checked",
                _render(loc),
            ))
            return n_nodes - 1, n_refs, True
        if isinstance(node, (dict, list, tuple, set, frozenset, str, bytes)):
            if id(node) in seen:
                continue
            seen.add(id(node))
        if isinstance(node, dict):
            mod, cls = node.get("module"), node.get("class")
            # MetaGPT shape: {"class": ..., "module": ...} -> reconstruct dotted.
            if isinstance(mod, str) and isinstance(cls, str):
                n_refs += 1
                location = _render(loc)
                f = _classify_class_ref(f"{mod}.{cls}",
                                        f"{location}.module+class" if location else "module+class",
                                        owner=node)
                if f:
                    findings.append(f)
            children = []
            for k, v in node.items():
                child_loc = _loc(loc, _key_segment(k))
                if isinstance(k, str):
                    if k in CLASS_KEYS and isinstance(v, str):
                        n_refs += 1
                        f = _classify_class_ref(v, _render(child_loc), owner=node)
                        if f:
                            findings.append(f)
                    if k in GADGET_KEYS:
                        findings.append(DeserFinding(
                            "HIGH", "deser.reduce_gadget",
                            f"reduce-style deserialization gadget key {k!r} present "
                            "(jsonpickle/yaml object-reconstruction -> arbitrary callable)",
                            _render(child_loc),
                        ))
                children.append((v, child_loc))
            stack.extend(reversed(children))
        elif isinstance(node, (list, tuple, set, frozenset)):
            items = list(node)
            stack.extend((items[i], _loc(loc, f"[{i}]")) for i in range(len(items) - 1, -1, -1))
        elif isinstance(node, str):
            _check_string(node, loc, findings)
        elif isinstance(node, (bytes, bytearray)):
            kind = _pickle_kind(bytes(node))
            if kind:
                findings.append(DeserFinding(
                    "HIGH", "deser.embedded_pickle",
                    f"binary value is a pickle stream ({kind}): smuggled pickle payload, "
                    "run `weightprobe pickle-deep` on the bytes",
                    _render(loc),
                ))
    return n_nodes, n_refs, False


# --- YAML -------------------------------------------------------------------

_PLAIN_LOADER = None


def _plain_loader():
    """A SafeLoader that builds plain data for tags it does not know.

    SafeLoader raises on any unknown tag, which used to skip the whole walk.
    This subclass constructs such nodes as the dict, list or string they
    are, so the rest of the document is still checked. It never imports or
    calls anything: the tags are reported separately from the node graph.
    """
    global _PLAIN_LOADER
    if _PLAIN_LOADER is None:
        class _PlainSafeLoader(yaml.SafeLoader):
            pass

        def _construct_plain(loader, node):
            if isinstance(node, yaml.MappingNode):
                return loader.construct_yaml_map(node)
            if isinstance(node, yaml.SequenceNode):
                return loader.construct_yaml_seq(node)
            return loader.construct_scalar(node)

        _PlainSafeLoader.add_constructor(None, _construct_plain)
        _PLAIN_LOADER = _PlainSafeLoader
    return _PLAIN_LOADER


def _known_yaml_tags() -> frozenset:
    known = {t for t in yaml.SafeLoader.yaml_constructors if t}
    known |= {"tag:yaml.org,2002:merge", "tag:yaml.org,2002:value"}
    return frozenset(known)


def _scan_yaml_tags(docs, findings: list[DeserFinding]) -> bool:
    """Flag python/* tags (HIGH) and other non-standard tags (MEDIUM) in the
    composed node graph. Returns True when the node budget was exceeded."""
    known = _known_yaml_tags()
    seen: set[int] = set()
    stack = [(d, _loc(None, f"[{i}]") if len(docs) > 1 else None) for i, d in enumerate(docs)]
    stack.reverse()
    n = 0
    while stack:
        node, loc = stack.pop()
        n += 1
        if n > MAX_NODES:
            findings.append(DeserFinding(
                "HIGH", "deser.node_budget_exceeded",
                f"node budget exceeded: the YAML tag check stopped after {MAX_NODES} nodes, "
                "so the rest of the artifact was not checked",
                _render(loc),
            ))
            return True
        if id(node) in seen:
            continue
        seen.add(id(node))
        tag = node.tag or ""
        if tag.startswith(_YAML_PY_TAG) or tag not in known:
            line = node.start_mark.line + 1 if node.start_mark is not None else 0
            where = _render(loc) or f"line:{line}"
        if tag.startswith(_YAML_PY_TAG):
            findings.append(DeserFinding(
                "HIGH", "deser.yaml_python_tag",
                f"YAML python tag {tag!r} at line {line}: an unsafe loader imports "
                "or calls Python objects for it (yaml.load / unsafe_load / full_load)",
                where,
            ))
        elif tag not in known:
            findings.append(DeserFinding(
                "MEDIUM", "deser.yaml_custom_tag",
                f"YAML tag {tag!r} at line {line} is not a standard tag: "
                "loader-dependent, a custom constructor may build objects from it",
                where,
            ))
        if isinstance(node, yaml.MappingNode):
            children = []
            for k, v in node.value:
                seg = "." + str(k.value) if isinstance(k, yaml.ScalarNode) else ".?"
                children.append((k, loc))
                children.append((v, _loc(loc, seg)))
            stack.extend(reversed(children))
        elif isinstance(node, yaml.SequenceNode):
            stack.extend((node.value[i], _loc(loc, f"[{i}]"))
                         for i in range(len(node.value) - 1, -1, -1))
    return False


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    return " ".join(t.strip() for t in text[:3]) if text else type(exc).__name__


# --- Entry point ------------------------------------------------------------

def _decode(data: bytes) -> tuple[str | None, str]:
    """Decode like json.loads(bytes). Returns (text or None, encoding)."""
    encoding = json.detect_encoding(data)
    try:
        return data.decode(encoding, "surrogatepass"), encoding
    except UnicodeDecodeError:
        return None, encoding


def _could_not_parse(reason: str) -> DeserFinding:
    return DeserFinding(
        "HIGH", "deser.could_not_parse",
        f"could not parse the artifact, so the structured checks did not run: {reason}",
        "",
    )


def _raw_findings(raw: str, yaml_composed: bool) -> list[DeserFinding]:
    out = []
    for m in _dotted_refs(raw, DANGEROUS_MODULE_ROOTS):
        out.append(DeserFinding(
            "HIGH", "deser.dangerous_ref_raw",
            f"raw-text reference to a code-exec primitive: {m.group(0)!r}",
            f"offset:{m.start()}",
        ))
    if not yaml_composed:
        for m in _RAW_PY_TAG_RE.finditer(raw):
            out.append(DeserFinding(
                "HIGH", "deser.yaml_python_tag",
                f"raw-text YAML python tag {m.group(0)!r}: an unsafe loader imports "
                "or calls Python objects for it",
                f"offset:{m.start()}",
            ))
    return out


def _parse_json(text: str):
    """(ok, value, error). RecursionError is an error, not "not JSON"."""
    try:
        return True, json.loads(text), None
    except json.JSONDecodeError as exc:
        return False, None, exc
    except (ValueError, RecursionError) as exc:
        return False, None, exc


def _parse_jsonl(text: str):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False, None
    docs = []
    for ln in lines:
        ok, value, _err = _parse_json(ln)
        if not ok:
            return False, None
        docs.append(value)
    return True, docs


def scan_agent_artifact(path: str | Path) -> DeserReport:
    """Scan a serialized agent artifact for deserialization-injection signals.

    Raises CouldNotRead when the file cannot be read at all.
    """
    path = Path(path)
    data = _fs.read_bytes(path)

    findings: list[DeserFinding] = []
    fmt = "raw"
    structured = False
    yaml_composed = False
    n_nodes = n_refs = 0
    roots: list = []

    kind = _pickle_kind(data)
    text, encoding = _decode(data)

    if kind is not None:
        fmt = "pickle"
        findings.append(DeserFinding(
            "HIGH", "deser.pickle_file",
            f"the artifact is a pickle stream ({kind}), not a JSON or YAML agent "
            "artifact: scan it with `weightprobe pickle-deep`",
            "",
        ))
    elif text is None:
        findings.append(_could_not_parse(
            f"the bytes are not text in {encoding} (binary input?)"))
    elif not text.strip():
        findings.append(DeserFinding(
            "HIGH", "deser.empty_artifact",
            "the artifact is empty: it holds no document, so nothing was checked",
            "",
        ))
    else:
        ok, value, err = _parse_json(text)
        if ok:
            fmt, structured, roots = "json", True, [value]
        elif isinstance(err, RecursionError):
            findings.append(_could_not_parse("JSON is nested too deeply to parse"))
        else:
            if isinstance(err, json.JSONDecodeError) and err.msg == "Extra data":
                ok, docs = _parse_jsonl(text)
                if ok:
                    fmt, structured, roots = "jsonl", True, [docs]
            if not structured:
                structured, fmt, roots, yaml_composed = _parse_yaml(text, err, findings)

    if structured:
        root = roots[0] if len(roots) == 1 else roots
        n_nodes, n_refs, _exceeded = _walk(root, findings)

    # Raw-text pass: always runs where there is text, as additional evidence
    # (and the only evidence for input no parser accepted).
    raw = text if text is not None else data.decode("utf-8", "replace")
    findings.extend(_raw_findings(raw, yaml_composed))

    findings = _dedupe(findings)
    return DeserReport(
        artifact_path=str(path),
        detected_format=fmt,
        structured_parsed=structured,
        n_nodes_walked=n_nodes,
        n_class_refs=n_refs,
        n_findings=len(findings),
        findings=findings,
    )


def _parse_yaml(text: str, json_err, findings: list[DeserFinding]):
    """Compose and load YAML. Returns (structured, fmt, roots, composed)."""
    json_reason = _first_line(json_err) if json_err is not None else "not JSON"
    if yaml is None:
        findings.append(_could_not_parse(
            f"not valid JSON ({json_reason}), and PyYAML, a weightprobe "
            "dependency, is not installed, so YAML could not be checked "
            "(pip install pyyaml)"))
        return False, "raw", [], False
    try:
        nodes = list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    except RecursionError:
        findings.append(_could_not_parse("nested too deeply to parse"))
        return False, "raw", [], False
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - the composer only parses text
        findings.append(_could_not_parse(
            f"not valid JSON ({json_reason}) and not valid YAML ({_first_line(exc)})"))
        return False, "raw", [], False
    nodes = [n for n in nodes if n is not None]
    if all(isinstance(n, yaml.ScalarNode) and n.tag == "tag:yaml.org,2002:null"
           and n.value == "" for n in nodes):
        # No document, or only empty ones ("---" with nothing after it).
        findings.append(DeserFinding(
            "HIGH", "deser.empty_artifact",
            "the artifact holds no YAML document (only comments or directives), "
            "so nothing was checked",
            "",
        ))
        return False, "yaml", [], True
    _scan_yaml_tags(nodes, findings)
    try:
        docs = list(yaml.load_all(text, Loader=_plain_loader()))
    except RecursionError:
        findings.append(_could_not_parse("YAML is nested too deeply to load"))
        return False, "yaml", [], True
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        # The plain loader never imports or calls anything, so any error
        # here is malformed data (for example a !!timestamp that is not a
        # date makes PyYAML raise AttributeError). The tag findings already
        # made are kept.
        findings.append(_could_not_parse(
            f"the YAML node graph was checked, but its data did not load "
            f"({_first_line(exc)})"))
        return False, "yaml", [], True
    return True, "yaml", docs, True


def _dedupe(findings: list[DeserFinding]) -> list[DeserFinding]:
    seen, out = set(), []
    for f in findings:
        key = (f.severity, f.rule_id, f.reason, f.location)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out
