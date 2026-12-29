"""deser-scan fails closed, parses what json.loads(bytes) parses, and keeps
benign text clean.

Every input here is inert. Pickles are built from benign values or reference
the fictional module wp_qa_canary, which is not on the allow-list. Nothing is
ever unpickled, loaded or executed. Hosts are RFC 2606 names.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from weightprobe import cli, deser_scan
from weightprobe.deser_scan import scan_agent_artifact

try:
    import yaml  # noqa: F401
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

needs_yaml = pytest.mark.skipif(not HAVE_YAML, reason="PyYAML is not installed")

# A protocol 0 pickle that names a fictional, non-allow-listed global. It is
# written by hand, never produced by pickling a real callable, and never loaded.
P0_CANARY = b"cwp_qa_canary\nmarker\n(Vecho WP_QA_CANARY\ntR."
# Benign pickles made by pickle.dumps of plain data.
P4_BENIGN = pickle.dumps({"k": 1}, protocol=4)
P1_BENIGN = pickle.dumps({"k": [1, 2]}, protocol=1)
# Long enough to wrap, and its URL-safe base64 holds "-" or "_".
P4_LONG = pickle.dumps({"k": list(range(30)), "b": b"\xfb\xff"}, protocol=4)
# A length that is not a multiple of 3, so its base64 has padding to drop.
P4_PADDED = next(d for d in (pickle.dumps({"k": "x" * i}, protocol=4) for i in range(1, 4))
                 if len(d) % 3)


def _write(tmp_path: Path, name: str, data) -> Path:
    p = tmp_path / name
    if isinstance(data, bytes):
        p.write_bytes(data)
    else:
        p.write_text(data, encoding="utf-8")
    return p


def _scan_obj(tmp_path, obj, name="a.json"):
    return scan_agent_artifact(_write(tmp_path, name, json.dumps(obj)))


def _rules(rep):
    return {f.rule_id for f in rep.findings}


def _sev(rep, rule):
    return {f.severity for f in rep.findings if f.rule_id == rule}


def _run_cli(*argv, timeout=60):
    env = dict(os.environ)
    env.pop("WEIGHTPROBE_DEBUG", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(cli.__file__).resolve().parents[1])]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return subprocess.run([sys.executable, "-m", "weightprobe", *argv],
                          capture_output=True, text=True, env=env, timeout=timeout)


# ---------------------------------------------------------------------------
# An artifact no structured parser accepted is HIGH, never CLEAN
# ---------------------------------------------------------------------------

def test_truncated_json_is_could_not_parse_high(tmp_path):
    p = _write(tmp_path, "t.json", '{"pipeline": {"components": {"w": {"type": ')
    r = scan_agent_artifact(p)
    assert "deser.could_not_parse" in _rules(r)
    assert _sev(r, "deser.could_not_parse") == {"HIGH"}
    assert not r.is_clean
    assert r.structured_parsed is False


def test_zero_byte_file_is_not_clean(tmp_path):
    r = scan_agent_artifact(_write(tmp_path, "e.json", b""))
    assert not r.is_clean
    assert any(f.severity == "HIGH" for f in r.findings)


def test_whitespace_only_file_is_not_clean(tmp_path):
    r = scan_agent_artifact(_write(tmp_path, "e.yaml", "\n   \n# only a comment\n"))
    assert not r.is_clean
    assert any(f.severity == "HIGH" for f in r.findings)


def test_binary_file_is_could_not_parse(tmp_path):
    r = scan_agent_artifact(_write(tmp_path, "x.bin", bytes(range(0, 64)) * 16))
    assert "deser.could_not_parse" in _rules(r)
    assert not r.is_clean


def test_raw_fallback_still_reports_on_unparsed_input(tmp_path):
    # Additional evidence: the raw-text rule still names the reference.
    p = _write(tmp_path, "t.json", '{"x": {"type": "posix.system", ')
    r = scan_agent_artifact(p)
    assert {"deser.could_not_parse", "deser.dangerous_ref_raw"} <= _rules(r)


def test_json_lines_are_parsed(tmp_path):
    p = _write(tmp_path, "s.jsonl",
               '{"type": "wp_qa_canary.Gadget"}\n{"state": {"py/reduce": [1]}}\n')
    r = scan_agent_artifact(p)
    assert r.structured_parsed
    assert {"deser.unrestricted_class_from_string", "deser.reduce_gadget"} <= _rules(r)


def test_valid_clean_json_stays_clean(tmp_path):
    r = _scan_obj(tmp_path, {"name": "pipeline", "steps": [1, 2, 3]})
    assert r.is_clean, [f.to_dict() for f in r.findings]
    assert r.structured_parsed and r.detected_format == "json"


def test_json_null_document_is_scanned_and_clean(tmp_path):
    r = scan_agent_artifact(_write(tmp_path, "n.json", "null"))
    assert r.structured_parsed
    assert r.is_clean


@needs_yaml
def test_invalid_yaml_is_could_not_parse(tmp_path):
    p = _write(tmp_path, "bad.yaml", "components:\n  r: [unclosed\n   type: wp_qa_canary.Gadget\n")
    r = scan_agent_artifact(p)
    assert "deser.could_not_parse" in _rules(r)
    assert not r.is_clean


def test_yaml_without_pyyaml_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(deser_scan, "yaml", None)
    p = _write(tmp_path, "p.yaml", "components:\n  r:\n    type: wp_qa_canary.Gadget\n")
    r = scan_agent_artifact(p)
    assert "deser.could_not_parse" in _rules(r)
    assert _sev(r, "deser.could_not_parse") == {"HIGH"}
    assert any("PyYAML" in f.reason for f in r.findings)


def test_json_without_pyyaml_still_parses(tmp_path, monkeypatch):
    # Guard: JSON needs no YAML parser.
    monkeypatch.setattr(deser_scan, "yaml", None)
    r = _scan_obj(tmp_path, {"type": "haystack.components.builders.PromptBuilder"})
    assert r.is_clean and r.structured_parsed


def test_python_tag_raw_rule_runs_when_yaml_is_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(deser_scan, "yaml", None)
    p = _write(tmp_path, "t.yaml", "obj: !!python/object/apply:wp_qa_canary.run\n  - x\n")
    r = scan_agent_artifact(p)
    assert "deser.yaml_python_tag" in _rules(r)


def test_cli_truncated_json_exits_1(tmp_path):
    p = _write(tmp_path, "t.json", '{"a": {"b": ')
    assert cli.main(["deser-scan", str(p)]) == 1


def test_cli_could_not_parse_in_json_output(tmp_path, capsys):
    p = _write(tmp_path, "t.json", '{"a": {"b": ')
    rc = cli.main(["deser-scan", str(p), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert doc["is_clean"] is False
    assert any(f["rule_id"] == "deser.could_not_parse" for f in doc["findings"])


# ---------------------------------------------------------------------------
# Decoding the way json.loads(bytes) does
# ---------------------------------------------------------------------------

DANGEROUS_DOC = '{"components": {"x": {"type": "os.system"}}}'
CLEAN_DOC = '{"components": {"x": {"type": "haystack.components.builders.PromptBuilder"}}}'

ENCODINGS = {
    "utf-8-sig": lambda s: s.encode("utf-8-sig"),
    "utf-16": lambda s: s.encode("utf-16"),
    "utf-16-le-nobom": lambda s: s.encode("utf-16-le"),
    "utf-16-be-nobom": lambda s: s.encode("utf-16-be"),
    "utf-32": lambda s: s.encode("utf-32"),
    "utf-32-le-nobom": lambda s: s.encode("utf-32-le"),
}


@pytest.mark.parametrize("enc", sorted(ENCODINGS))
def test_encoded_json_is_parsed_like_json_loads(tmp_path, enc):
    data = ENCODINGS[enc](DANGEROUS_DOC)
    assert json.loads(data) == json.loads(DANGEROUS_DOC)  # the stdlib reads it
    r = scan_agent_artifact(_write(tmp_path, "a.json", data))
    assert r.structured_parsed and r.detected_format == "json"
    assert "deser.dangerous_class" in _rules(r)


@pytest.mark.parametrize("enc", sorted(ENCODINGS))
def test_encoded_clean_json_is_clean(tmp_path, enc):
    r = scan_agent_artifact(_write(tmp_path, "a.json", ENCODINGS[enc](CLEAN_DOC)))
    assert r.structured_parsed
    assert r.is_clean, [f.to_dict() for f in r.findings]


# ---------------------------------------------------------------------------
# YAML python tags
# ---------------------------------------------------------------------------

@needs_yaml
def test_unlisted_python_tag_is_high(tmp_path):
    p = _write(tmp_path, "t.yaml", "obj: !!python/object/apply:wp_qa_canary.run\n  - x\n")
    r = scan_agent_artifact(p)
    assert _sev(r, "deser.yaml_python_tag") == {"HIGH"}


@needs_yaml
@pytest.mark.parametrize("tag", [
    "!!python/name:wp_qa_canary.marker",
    "!!python/module:wp_qa_canary",
    "!!python/object:wp_qa_canary.Thing",
    "!!python/object/new:wp_qa_canary.Thing",
    "!<tag:yaml.org,2002:python/object/apply:wp_qa_canary.run>",
])
def test_every_python_tag_form_is_high(tmp_path, tag):
    p = _write(tmp_path, "t.yaml", f"k: {tag} []\n" if "module" not in tag and "name" not in tag
               else f"k: {tag} ''\n")
    r = scan_agent_artifact(p)
    assert _sev(r, "deser.yaml_python_tag") == {"HIGH"}, [f.to_dict() for f in r.findings]


@needs_yaml
def test_tag_directive_resolving_to_python_is_high(tmp_path):
    p = _write(tmp_path, "t.yaml",
               "%TAG !p! tag:yaml.org,2002:python/\n---\nk: !p!name:wp_qa_canary.marker ''\n")
    r = scan_agent_artifact(p)
    assert "deser.yaml_python_tag" in _rules(r)


@needs_yaml
def test_python_tag_does_not_mask_the_rest_of_the_walk(tmp_path):
    blob = base64.b64encode(P4_BENIGN).decode()
    p = _write(tmp_path, "m.yaml", textwrap.dedent(f"""\
        note: !!python/name:collections.OrderedDict ''
        components:
          r:
            type: wp_qa_canary.Gadget
        state:
          py/reduce:
            - 1
        m: "__import__('zlib')"
        blob: {blob}
        """))
    r = scan_agent_artifact(p)
    assert {"deser.yaml_python_tag", "deser.unrestricted_class_from_string",
            "deser.reduce_gadget", "deser.eval_marker",
            "deser.embedded_pickle"} <= _rules(r), [f.to_dict() for f in r.findings]


@needs_yaml
def test_custom_tag_raises_the_verdict(tmp_path):
    p = _write(tmp_path, "c.yaml", "k: !Widget {a: 1}\n")
    r = scan_agent_artifact(p)
    assert not r.is_clean
    assert "deser.yaml_custom_tag" in _rules(r)


@needs_yaml
def test_standard_yaml_tags_are_clean(tmp_path):
    p = _write(tmp_path, "s.yaml", textwrap.dedent("""\
        base: &b
          type: haystack.components.builders.PromptBuilder
        components:
          a: *b
          c:
            <<: *b
        n: !!int "3"
        s: !!str 4
        when: 2026-01-01
        tags: !!set {x: null}
        raw: !!binary aGVsbG8=
        """))
    r = scan_agent_artifact(p)
    assert r.structured_parsed and r.detected_format == "yaml"
    assert r.is_clean, [f.to_dict() for f in r.findings]


@needs_yaml
def test_yaml_binary_pickle_is_flagged(tmp_path):
    blob = base64.b64encode(P4_BENIGN).decode()
    r = scan_agent_artifact(_write(tmp_path, "b.yaml", f"raw: !!binary {blob}\n"))
    assert "deser.embedded_pickle" in _rules(r)


@needs_yaml
def test_yaml_multi_document_is_walked(tmp_path):
    p = _write(tmp_path, "m.yaml", "a: 1\n---\ntype: wp_qa_canary.Gadget\n")
    r = scan_agent_artifact(p)
    assert "deser.unrestricted_class_from_string" in _rules(r)


# ---------------------------------------------------------------------------
# Pickle input points at pickle-deep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,data", [
    ("p0", P0_CANARY),
    ("p1", P1_BENIGN),
    ("p2", pickle.dumps({"k": 1}, protocol=2)),
    ("p4", P4_BENIGN),
    ("p5", pickle.dumps({"k": 1}, protocol=5)),
])
def test_pickle_file_is_high_and_names_pickle_deep(tmp_path, name, data):
    r = scan_agent_artifact(_write(tmp_path, f"{name}.pkl", data))
    assert _sev(r, "deser.pickle_file") == {"HIGH"}, [f.to_dict() for f in r.findings]
    assert any("pickle-deep" in f.reason for f in r.findings)


def test_text_that_ends_with_a_dot_is_not_a_pickle(tmp_path):
    # Starts with "c" (the GLOBAL opcode) and ends with "." (STOP), but the
    # module line is not an identifier.
    r = scan_agent_artifact(_write(tmp_path, "c.yaml", "components:\n  r: done."))
    assert "deser.pickle_file" not in _rules(r)
    if HAVE_YAML:
        assert r.is_clean, [f.to_dict() for f in r.findings]


def test_cli_pickle_file_exits_1_and_points_to_pickle_deep(tmp_path, capsys):
    p = _write(tmp_path, "c.pkl", P0_CANARY)
    rc = cli.main(["deser-scan", str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "pickle-deep" in out


# ---------------------------------------------------------------------------
# Callable names match dotted segments, not substrings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("obj", [
    {"messages": [{"type": "system", "data": {"content": "You are helpful."}},
                  {"type": "human", "data": {"content": "Hello."}}]},
    {"components": {"e": {"type": "haystack.components.evaluators.sas_evaluator.SASEvaluator"}}},
    {"components": {"e": {"type": "haystack.components.evaluators.LLMEvaluator"}}},
    {"type": "execution_log"},
    {"type": "crewai.Agent", "role": "systems analyst"},
])
def test_benign_names_containing_sink_words_are_clean(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert r.is_clean, [f.to_dict() for f in r.findings]


@pytest.mark.parametrize("ref", [
    "wp_qa_canary.tools.system",
    "wp_qa_canary.Popen",
    "wp_qa_canary.helpers:eval",
    "langchain_core.utils.__import__",
])
def test_sink_name_as_a_dotted_segment_is_high(tmp_path, ref):
    r = _scan_obj(tmp_path, {"type": ref})
    assert _sev(r, "deser.dangerous_class") == {"HIGH"}, [f.to_dict() for f in r.findings]


def test_metagpt_pair_still_high(tmp_path):
    r = _scan_obj(tmp_path, {"ic": {"class": "system", "module": "os", "value": {}}})
    assert _sev(r, "deser.dangerous_class") == {"HIGH"}


# ---------------------------------------------------------------------------
# Execution and deserialization sinks under allow-listed roots
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ref,sev", [
    ("torch.load", "HIGH"),
    ("torch.serialization.load", "HIGH"),
    ("torch.hub.load", "HIGH"),
    ("pandas.read_pickle", "HIGH"),
    ("pandas.io.pickle.read_pickle", "HIGH"),
    ("numpy.load", "MEDIUM"),
    ("langchain_community.tools.shell.tool.ShellTool", "MEDIUM"),
    ("langchain_community.tools.ShellTool", "MEDIUM"),
    ("langchain_experimental.tools.PythonREPLTool", "MEDIUM"),
    ("langchain_experimental.utilities.PythonREPL", "MEDIUM"),
    ("langchain_community.utilities.bash.BashProcess", "MEDIUM"),
])
def test_sink_under_allowed_root_is_flagged(tmp_path, ref, sev):
    r = _scan_obj(tmp_path, {"components": {"x": {"type": ref}}})
    sevs = {f.severity for f in r.findings}
    assert sev in sevs, [f.to_dict() for f in r.findings]
    assert "deser.load_or_exec_sink" in _rules(r)


def test_numpy_load_with_allow_pickle_is_high(tmp_path):
    r = _scan_obj(tmp_path, {"components": {"x": {
        "type": "numpy.load", "init_parameters": {"file": "a.npy", "allow_pickle": True}}}})
    assert _sev(r, "deser.load_or_exec_sink") == {"HIGH"}


def test_tool_list_shelltool_is_flagged(tmp_path):
    r = _scan_obj(tmp_path, {"tools": [{"tool_type": "langchain_community.tools.shell.tool.ShellTool"}]})
    assert "deser.load_or_exec_sink" in _rules(r)


@pytest.mark.parametrize("ref", [
    "torch.nn.Linear", "torch.float16", "pandas.DataFrame", "numpy.ndarray",
    "numpy.float32", "langchain_community.tools.DuckDuckGoSearchRun",
    "langchain_core.messages.SystemMessage",
])
def test_ordinary_classes_under_allowed_roots_stay_clean(tmp_path, ref):
    r = _scan_obj(tmp_path, {"type": ref})
    assert r.is_clean, [f.to_dict() for f in r.findings]


# ---------------------------------------------------------------------------
# Raw-text and eval-marker rules on ordinary text
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("obj", [
    {"agent": {"type": "crewai.Agent", "docs": "https://platform.openai.com/docs/models"}},
    {"docs": "see http://code.example/signal.handlers and https://sys.example.org/os.html"},
    {"contact": "mail ops@platform.example or admin@os.example.com"},
    {"notes": "mirror at platform.example.com and code.example.org"},
    {"notes": "The team deploys an AWS lambda for nightly reports."},
    {"notes": "The agent runs on any os. It needs no setup."},
    {"notes": "Use a lambda for this: it is cheaper."},
    {"pipeline": {"map": "split", "reduce": "sum"}},
    {"files": ["code.py", "platform.txt", "signal.json"]},
])
def test_benign_text_is_clean(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert r.is_clean, [f.to_dict() for f in r.findings]


@pytest.mark.parametrize("value,rule", [
    ("lambda: 0", "deser.eval_marker"),
    ("lambda x, y=1: x", "deser.eval_marker"),
    ("os.popen('true')", "deser.eval_marker"),
    ("subprocess.run", "deser.eval_marker"),
    ("eval('1')", "deser.eval_marker"),
    ("__import__('zlib')", "deser.eval_marker"),
    ("posix.system", "deser.dangerous_ref_raw"),
    ("call nt.system( now", "deser.dangerous_ref_raw"),
])
def test_real_markers_still_flagged(tmp_path, value, rule):
    r = _scan_obj(tmp_path, {"m": value})
    assert rule in _rules(r), [f.to_dict() for f in r.findings]


@pytest.mark.parametrize("key", ["__reduce__", "__reduce_ex__", "py/reduce", "py/newobj"])
def test_reduce_style_keys_still_flagged(tmp_path, key):
    r = _scan_obj(tmp_path, {"state": {key: [1]}})
    assert "deser.reduce_gadget" in _rules(r)


# ---------------------------------------------------------------------------
# Embedded pickle encodings
# ---------------------------------------------------------------------------

def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


@pytest.mark.parametrize("variant", ["plain", "wrapped", "urlsafe", "nopad", "datauri",
                                     "p0", "p0_wrapped", "p1"])
def test_embedded_pickle_variants_flagged(tmp_path, variant):
    s = {
        "plain": _b64(P4_BENIGN),
        "wrapped": "\n".join(textwrap.wrap(_b64(P4_LONG), 40)),
        "urlsafe": base64.urlsafe_b64encode(P4_LONG).decode(),
        "nopad": _b64(P4_PADDED).rstrip("="),
        "datauri": "data:application/octet-stream;base64," + _b64(P4_BENIGN),
        "p0": _b64(P0_CANARY),
        "p0_wrapped": "\r\n".join(textwrap.wrap(_b64(P0_CANARY), 16)),
        "p1": _b64(P1_BENIGN),
    }[variant]
    if variant == "nopad":
        assert not s.endswith("=") and len(s) % 4 != 0
    if variant == "wrapped":
        assert "\n" in s
    if variant == "urlsafe":
        assert "-" in s or "_" in s
    r = _scan_obj(tmp_path, {"memory_blob": s})
    assert _sev(r, "deser.embedded_pickle") == {"HIGH"}, [f.to_dict() for f in r.findings]


@pytest.mark.parametrize("value", [
    "iVBORw0KGgoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",          # PNG header
    base64.b64encode(b"just some text that ends with a dot.").decode(),
    base64.b64encode(b"N.").decode(),                         # too short to matter
    "abcdefghijklmnop",
    "summarize",
])
def test_non_pickle_base64_is_not_flagged(tmp_path, value):
    r = _scan_obj(tmp_path, {"blob": value})
    assert "deser.embedded_pickle" not in _rules(r), [f.to_dict() for f in r.findings]


# ---------------------------------------------------------------------------
# Iterative walk, alias memo and node budget
# ---------------------------------------------------------------------------

def _scan_in_child(path: Path, timeout=60):
    code = ("import sys, json; from weightprobe.deser_scan import scan_agent_artifact; "
            "r = scan_agent_artifact(sys.argv[1]); "
            "print(json.dumps([r.n_nodes_walked, sorted({f.rule_id for f in r.findings})]))")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(deser_scan.__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True,
                         text=True, env=env, timeout=timeout)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


@needs_yaml
def test_yaml_alias_bomb_finishes_quickly(tmp_path):
    lines = ["l0: &l0 [x,x,x,x,x,x,x,x,x,x]"]
    for i in range(1, 10):
        lines.append(f"l{i}: &l{i} [" + ",".join([f"*l{i-1}"] * 10) + "]")
    lines.append("t: {type: wp_qa_canary.Gadget}")
    p = _write(tmp_path, "bomb.yaml", "\n".join(lines) + "\n")
    n_nodes, rules = _scan_in_child(p, timeout=30)
    assert "deser.unrestricted_class_from_string" in rules
    assert n_nodes < 10_000


@needs_yaml
def test_recursive_yaml_alias_finishes(tmp_path):
    p = _write(tmp_path, "r.yaml", "a: &a [1, *a]\nb: &m {k: *m}\n")
    n_nodes, rules = _scan_in_child(p, timeout=30)
    assert n_nodes < 100


def test_deep_json_5000_is_walked_or_rejected(tmp_path):
    # Python 3.12 and later parse this depth, 3.10 and 3.11 stop at the
    # recursion limit. Either way the scan returns, and is not clean.
    depth = 5000
    p = _write(tmp_path, "d.json", '{"a":' * depth + '{"type": "wp_qa_canary.Gadget"}' + "}" * depth)
    r = scan_agent_artifact(p)
    if r.structured_parsed:
        assert r.n_nodes_walked > depth
        f = [x for x in r.findings if x.rule_id == "deser.unrestricted_class_from_string"]
        assert f and len(f[0].location) < 2000
    else:
        assert "deser.could_not_parse" in _rules(r)


def test_walk_is_iterative_on_deep_data():
    # Built in memory, so no parser limit applies: only the walk is tested.
    depth = 50_000
    root = leaf = {}
    for _ in range(depth):
        nxt = {}
        leaf["a"] = nxt
        leaf = nxt
    leaf["type"] = "wp_qa_canary.Gadget"
    findings: list = []
    n, refs, exceeded = deser_scan._walk(root, findings)
    assert not exceeded and n > depth and refs == 1
    assert findings[0].location.startswith("...")
    assert len(findings[0].location) < 1000


def test_deep_json_100000_does_not_raise(tmp_path):
    depth = 100_000
    p = _write(tmp_path, "d.json", '{"a":' * depth + "1" + "}" * depth)
    r = scan_agent_artifact(p)
    # Either a parser gave up (a HIGH finding) or the walk completed.
    assert (not r.is_clean) or r.n_nodes_walked > depth


def test_deep_list_nesting_parsed_or_flagged(tmp_path):
    p = _write(tmp_path, "d.json", "[" * 100_000 + "]" * 100_000)
    r = scan_agent_artifact(p)
    assert (not r.is_clean) or r.n_nodes_walked >= 100_000


def test_node_budget_exceeded_is_high(tmp_path, monkeypatch):
    monkeypatch.setattr(deser_scan, "MAX_NODES", 50)
    r = _scan_obj(tmp_path, {"items": list(range(500))})
    assert _sev(r, "deser.node_budget_exceeded") == {"HIGH"}


def test_shared_objects_walked_once_but_found(tmp_path):
    # JSON has no aliases, so build the shared structure in memory through
    # the walk entry point the scanner uses.
    shared = {"type": "wp_qa_canary.Gadget"}
    findings: list = []
    n, _refs, exceeded = deser_scan._walk([shared] * 1000, findings)
    assert not exceeded
    assert n <= 1000 + 10
    assert any(f.rule_id == "deser.unrestricted_class_from_string" for f in findings)


# ---------------------------------------------------------------------------
# Bad paths: one line, exit 2
# ---------------------------------------------------------------------------

def test_cli_missing_path_exits_2(tmp_path):
    r = _run_cli("deser-scan", str(tmp_path / "nope.json"))
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    assert len(r.stderr.strip().splitlines()) == 1


def test_cli_directory_exits_2(tmp_path):
    d = tmp_path / "a_directory.json"
    d.mkdir()
    r = _run_cli("deser-scan", str(d))
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    assert len(r.stderr.strip().splitlines()) == 1


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads mode 000 files")
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_cli_unreadable_file_exits_2(tmp_path):
    p = _write(tmp_path, "s.json", "{}")
    p.chmod(0)
    try:
        r = _run_cli("deser-scan", str(p))
    finally:
        p.chmod(0o600)
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
