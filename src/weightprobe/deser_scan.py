"""weightprobe.deser_scan — agent state/config/snapshot deserialization gate (v0.3).

Ingest-time gate for SERIALIZED AGENT ARTIFACTS — pipeline snapshots, agent/crew
state, `team.json`, saved pipeline YAML, breakpoint dumps — BEFORE they are
loaded back into an agent framework.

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
  - jsonpickle / pyyaml-unsafe `py/object`, `__reduce__` gadgets

Detection is on the ARTIFACT, not the loader: it parses the artifact safely
(json / yaml.safe_load) and flags class-from-string references whose target
module is dangerous (HIGH) or non-allow-listed (MEDIUM = loader-dependent),
plus eval-marker strings, `__reduce__`/`py/reduce` gadgets, and base64-smuggled
pickle. A raw-text regex pass runs alongside the structured walk to catch YAML
the structured parser can't load and literal patterns in unparsed blobs.

DOES NOT catch (honest limitations — mirror the v0.3 mcp/pickle-deep posture):
  - A class whose *name* merely contains a sink word (`AgentExecutor`,
    `FileSystem`, `execution`) is not flagged. The callable check compares
    whole dotted segments, so only a segment such as `exec`, `system` or
    `popen` counts.
  - Whether the CONSUMING loader actually has an allowlist. A MEDIUM
    class-from-string ref is safe if the target framework allow-lists it; we
    cannot know the consumer's gate from the artifact alone. MEDIUM = review.
  - Obfuscated / constructed class names (e.g. bytes-indirection,
    `getattr(importlib.import_module(b64decode(...)), ...)`). Static artifact
    scanning sees only literal strings.
  - Pickle payloads themselves — a base64-pickle blob is flagged, but opcode
    analysis is `pickle-deep`'s job; we emit a pointer, not a verdict.
  - Framework schemas that don't use the recognized class-from-string keys.
  - The attack only fires if the consuming framework deserializes via
    class-from-string (Haystack/CrewAI/MetaGPT do); for frameworks that don't,
    a flag is informational.

Stdlib only (yaml parsing is opportunistic if PyYAML is importable; otherwise
the raw-text pass still runs).
"""
from __future__ import annotations

import base64
import binascii
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = ["DeserFinding", "DeserReport", "scan_agent_artifact"]


# ─── Policy lists ───────────────────────────────────────────────────────────
# Module roots whose import/instantiation is a code-exec primitive. A
# class-from-string ref to any of these is HIGH (clear malice — no benign agent
# artifact names os/subprocess/etc. as a component type).
DANGEROUS_MODULE_ROOTS = frozenset({
    "os", "posix", "nt", "subprocess", "sys", "builtins", "__builtin__",
    "importlib", "imp", "runpy", "socket", "ssl", "pty", "shutil", "ctypes",
    "cffi", "code", "codeop", "pickle", "cPickle", "_pickle", "marshal",
    "shelve", "dill", "cloudpickle", "joblib", "commands", "popen2",
    "multiprocessing", "pdb", "bdb", "webbrowser", "platform", "fcntl",
    "operator", "functools", "asyncio", "signal", "timeit", "venv",
})

# Dotted-path segments that name an exec/exfil sink. Matched as whole
# segments, so an innocent name such as `AgentExecutor`, `execution` or
# `filesystem` is not read as `exec` or `system`, while `myapp.exec.Run` and
# `pkg.system.Helper` still are.
DANGEROUS_CALLABLE_SEGMENTS = frozenset({
    "system", "popen", "popen2", "spawn", "exec", "eval", "execl", "execv",
    "execve", "check_output", "check_call", "create_subprocess", "compile",
    "getattr", "setattr", "fromstring", "loads", "load_module",
    "import_module", "import", "b64decode", "reduce", "reduce_ex",
})

# Module roots that are the EXPECTED, benign content of an agent artifact
# (framework component/tool/action classes) or safe stdlib value types. A
# class-from-string ref rooted here is clean — keeps FP rate ~0 on real
# snapshots which are full of legitimate framework class refs.
SAFE_MODULE_ROOTS = frozenset({
    # agent frameworks
    "haystack", "haystack_integrations", "crewai", "crewai_core", "crewai_tools",
    "metagpt", "langchain", "langchain_core", "langchain_community",
    "langchain_text_splitters", "langgraph", "llama_index", "autogen",
    "autogen_agentchat", "autogen_core", "semantic_kernel", "pydantic_ai",
    "letta", "dspy", "haystack_experimental",
    # safe stdlib value types that legitimately round-trip
    "datetime", "decimal", "fractions", "uuid", "pathlib", "collections",
    "enum", "typing", "dataclasses", "numpy", "pandas", "torch",
})

# Keys that carry a class-from-string reference across frameworks.
# (Haystack/CrewAI: type/tool_type; MetaGPT: class+module; jsonpickle: py/object;
#  generic: __class__/_type/callable; MetaGPT Message: cause_by.)
CLASS_KEYS = frozenset({
    "type", "_type", "tool_type", "__class__", "py/object", "py/type",
    "callable", "cause_by", "class", "cls", "class_name", "_target_",
})

# Eval-marker value patterns (MetaGPT actionoutput_str_to_mapping eval sink,
# and generic python-expression smuggling).
_EVAL_MARKER_RE = re.compile(
    r"\(\s*<class\s|"               # "(<class 'str'>, Ellipsis)" MetaGPT marker
    r"\blambda\b|"
    r"\b(?:os|subprocess|sys|importlib|builtins|socket|shutil)\s*\.|"
    r"__import__\s*\(|__reduce__|__class__\s*\.|__mro__|__subclasses__|"
    r"\beval\s*\(|\bexec\s*\(|\bcompile\s*\("
)

# A fully-qualified dotted import path (module(.sub)*.Name).
_DOTTED_RE = re.compile(r"^[A-Za-z_][\w.]*\.[A-Za-z_]\w*$")
# Raw-text scan for dangerous dotted refs anywhere in the file.
_RAW_DANGEROUS_RE = re.compile(
    r"\b(" + "|".join(sorted(DANGEROUS_MODULE_ROOTS)) + r")\.[A-Za-z_]\w*"
)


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
    detected_format: str            # "json" | "yaml" | "raw"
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


def _module_root(dotted: str) -> str:
    return dotted.strip().split(".", 1)[0]


def _has_dangerous_segment(dotted: str) -> bool:
    """True when a dotted path has a segment that names an exec sink."""
    for segment in dotted.strip().lower().split("."):
        if segment in DANGEROUS_CALLABLE_SEGMENTS:
            return True
        if segment.strip("_") in DANGEROUS_CALLABLE_SEGMENTS:
            return True
    return False


def _classify_class_ref(dotted: str, location: str) -> DeserFinding | None:
    """Classify a class-from-string reference value."""
    dotted = dotted.strip()
    root = _module_root(dotted)
    if root in DANGEROUS_MODULE_ROOTS or _has_dangerous_segment(dotted):
        return DeserFinding(
            "HIGH", "deser.dangerous_class",
            f"class-from-string references a code-exec primitive: {dotted!r} "
            f"(deserializing this imports/instantiates an exec sink)",
            location,
        )
    if root in SAFE_MODULE_ROOTS:
        return None  # expected framework/stdlib class — clean
    if _DOTTED_RE.match(dotted):
        return DeserFinding(
            "MEDIUM", "deser.unrestricted_class_from_string",
            f"class-from-string to a non-allow-listed module: {dotted!r} "
            f"(loader-dependent: RCE if the consumer imports it without an allowlist)",
            location,
        )
    return None


def _maybe_base64_pickle(value: str, location: str) -> DeserFinding | None:
    """Flag base64 values that decode to a pickle stream."""
    s = value.strip()
    if len(s) < 8 or len(s) % 4 != 0 or not re.fullmatch(r"[A-Za-z0-9+/=]+", s):
        return None
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        return None
    # pickle protocol 2+ starts with b"\x80" + proto byte; proto 0/1 often start
    # with b"(" / b"]" / b"}" / b"c" — be conservative, key on the \x80 marker.
    if raw[:1] == b"\x80" and len(raw) >= 2 and raw[1] in range(1, 6):
        return DeserFinding(
            "HIGH", "deser.embedded_pickle",
            "base64 value decodes to a pickle stream: smuggled pickle payload, "
            "run `weightprobe pickle-deep` on the decoded bytes",
            location,
        )
    return None


def _walk(node, location: str, ctx: dict, findings: list[DeserFinding]) -> None:
    ctx["n_nodes"] += 1
    if isinstance(node, dict):
        # MetaGPT shape: {"class": ..., "module": ...} -> reconstruct dotted.
        if isinstance(node.get("module"), str) and isinstance(node.get("class"), str):
            ctx["n_class_refs"] += 1
            f = _classify_class_ref(f'{node["module"]}.{node["class"]}', f"{location}.module+class")
            if f:
                findings.append(f)
        for k, v in node.items():
            loc = f"{location}.{k}" if location else str(k)
            if k in CLASS_KEYS and isinstance(v, str):
                ctx["n_class_refs"] += 1
                f = _classify_class_ref(v, loc)
                if f:
                    findings.append(f)
            if k in ("__reduce__", "py/reduce", "reduce", "py/newobj"):
                findings.append(DeserFinding(
                    "HIGH", "deser.reduce_gadget",
                    f"reduce-style deserialization gadget key {k!r} present "
                    "(jsonpickle/yaml object-reconstruction → arbitrary callable)",
                    loc,
                ))
            _walk(v, loc, ctx, findings)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, f"{location}[{i}]", ctx, findings)
    elif isinstance(node, str):
        if _EVAL_MARKER_RE.search(node):
            findings.append(DeserFinding(
                "HIGH", "deser.eval_marker",
                f"value contains an eval-able / object-traversal payload: {node[:80]!r} "
                "(frameworks that eval() serialized mapping strings - e.g. MetaGPT "
                "actionoutput_str_to_mapping - reach RCE here)",
                location,
            ))
        pk = _maybe_base64_pickle(node, location)
        if pk:
            findings.append(pk)


def _dedupe(findings: list[DeserFinding]) -> list[DeserFinding]:
    seen, out = set(), []
    for f in findings:
        key = (f.severity, f.rule_id, f.reason, f.location)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def scan_agent_artifact(path: str | Path) -> DeserReport:
    """Scan a serialized agent artifact for deserialization-injection signals."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")

    parsed = None
    fmt = "raw"
    structured = False
    try:
        parsed = json.loads(raw)
        fmt, structured = "json", True
    except (json.JSONDecodeError, ValueError):
        try:
            import yaml  # optional
            parsed = yaml.safe_load(raw)
            fmt, structured = "yaml", True
        except Exception:
            structured = False

    findings: list[DeserFinding] = []
    ctx = {"n_nodes": 0, "n_class_refs": 0}
    if structured and parsed is not None:
        _walk(parsed, "", ctx, findings)

    # Raw-text pass — always runs (catches unparsed YAML, and dangerous literal
    # dotted refs the structured walk might miss in non-class-key positions).
    for m in _RAW_DANGEROUS_RE.finditer(raw):
        findings.append(DeserFinding(
            "HIGH", "deser.dangerous_ref_raw",
            f"raw-text reference to a code-exec primitive: {m.group(0)!r}",
            f"offset:{m.start()}",
        ))

    findings = _dedupe(findings)
    return DeserReport(
        artifact_path=str(path),
        detected_format=fmt,
        structured_parsed=structured,
        n_nodes_walked=ctx["n_nodes"],
        n_class_refs=ctx["n_class_refs"],
        n_findings=len(findings),
        findings=findings,
    )
