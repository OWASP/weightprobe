"""deser-scan review fixes: pickles with trailing bytes, module:attr
references, bare dangerous roots, operator-prefixed eval payloads, linear
regexes, YAML constructor errors and lambda forms.

Every input here is inert. Pickles are written by hand or built from benign
values, and name only the fictional module wp_qa_canary. Nothing is ever
unpickled, loaded or executed. Eval-marker strings call harmless functions.
Hosts are RFC 2606 names.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import subprocess
import sys
import textwrap
import time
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

# A protocol 0 pickle that names a fictional, non-allow-listed global. Written
# by hand, never loaded.
P0_CANARY = b"cwp_qa_canary\nmarker\n(Vecho WP_QA_CANARY\ntR."
# A benign protocol 0 pickle of plain data, and the same at protocol 1.
P0_DATA = pickle.dumps([1, 2], protocol=0)
P1_DATA = pickle.dumps({"k": [1, 2]}, protocol=1)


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


def _dump(rep):
    return [f.to_dict() for f in rep.findings]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# ---------------------------------------------------------------------------
# Protocol 0/1 pickles followed by more bytes are still pickles
# ---------------------------------------------------------------------------

def test_trailing_bytes_are_ignored_by_pickle_itself():
    # The premise, checked on benign data only: pickle stops at STOP.
    assert pickle.loads(P0_DATA + b"\njunk") == [1, 2]


@pytest.mark.parametrize("name,data", [
    ("p0_nl", P0_CANARY + b"\n"),
    ("p0_crlf", P0_CANARY + b"\r\n"),
    ("p0_junk", P0_CANARY + b"\ntrailing text that is not a pickle"),
    ("p0_binary_junk", P0_CANARY + b"\x00\xff\xfe"),
    ("p0_data_junk", P0_DATA + b"\njunk"),
    ("p1_nl", P1_DATA + b"\n"),
    ("p0_global_only", b"cwp_qa_canary\nmarker\n.\n"),
])
def test_pickle_file_with_trailing_bytes_is_high(tmp_path, name, data):
    r = scan_agent_artifact(_write(tmp_path, f"{name}.pkl", data))
    assert r.detected_format == "pickle", _dump(r)
    assert _sev(r, "deser.pickle_file") == {"HIGH"}, _dump(r)


@pytest.mark.parametrize("text", [
    "N.B. read the notes first.\n",
    "Version: 1\n...\n",
    "I1\n.5 is a number\n",
    "components:\n  r: done.\n",
    # PERSID then STOP, and BINFLOAT then STOP, each followed by more bytes.
    "Pyrodine\n...\n",
    "Georgemas.\n",
])
def test_text_that_begins_like_a_tiny_pickle_is_not_a_pickle(tmp_path, text):
    r = scan_agent_artifact(_write(tmp_path, "t.yaml", text))
    assert "deser.pickle_file" not in _rules(r), _dump(r)
    if HAVE_YAML:
        assert r.is_clean, _dump(r)


def test_cli_pickle_with_trailing_newline_exits_1(tmp_path, capsys):
    p = _write(tmp_path, "c.pkl", P0_CANARY + b"\n")
    rc = cli.main(["deser-scan", str(p)])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "pickle-deep" in out


@pytest.mark.parametrize("variant", ["nl", "junk", "wrapped_junk", "p1_nl", "data_junk"])
def test_embedded_pickle_with_trailing_bytes_is_high(tmp_path, variant):
    s = {
        "nl": _b64(P0_CANARY + b"\n"),
        "junk": _b64(P0_CANARY + b"\ntrailing junk"),
        "wrapped_junk": "\n".join(textwrap.wrap(_b64(P0_CANARY + b"\ntrailing junk"), 16)),
        "p1_nl": _b64(P1_DATA + b"\n"),
        "data_junk": _b64(P0_DATA + b"\njunk"),
    }[variant]
    r = _scan_obj(tmp_path, {"memory_blob": s})
    assert _sev(r, "deser.embedded_pickle") == {"HIGH"}, _dump(r)


@pytest.mark.parametrize("raw", [b"N.B. read this.", b"Version: 1\n...\n", b"I am fine."])
def test_embedded_text_that_begins_like_a_tiny_pickle_is_not_flagged(tmp_path, raw):
    r = _scan_obj(tmp_path, {"blob": _b64(raw)})
    assert "deser.embedded_pickle" not in _rules(r), _dump(r)


@pytest.mark.parametrize("word", ["ghoulishness", "groundberry", "grouchingly"])
def test_words_that_decode_to_an_ext_opcode_are_not_flagged(tmp_path, word):
    # These decode to EXT1 (0x82), one byte, then STOP and more bytes.
    raw = base64.b64decode(word + "=" * (-len(word) % 4))
    assert raw[0] == 0x82 and raw[2:3] == b"."
    r = _scan_obj(tmp_path, {"name": word})
    assert r.is_clean, _dump(r)


# ---------------------------------------------------------------------------
# module:attr references are paths, like dotted ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("obj", [
    {"components": {"x": {"type": "os:system"}}},
    {"_target_": "builtins:eval"},
    {"callable": "subprocess:Popen"},
    {"type": "wp_qa_canary.helpers:system"},
    {"type": "wp_qa_canary:system"},
    {"type": "posix:system"},
])
def test_colon_reference_to_a_sink_is_high(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert _sev(r, "deser.dangerous_class") == {"HIGH"}, _dump(r)


@pytest.mark.parametrize("ref", ["wp_qa_canary.mod:run", "wp_qa_canary.mod:Runner.start"])
def test_colon_reference_to_an_unlisted_module_is_medium(tmp_path, ref):
    r = _scan_obj(tmp_path, {"type": ref})
    assert _sev(r, "deser.unrestricted_class_from_string") == {"MEDIUM"}, _dump(r)


def test_colon_reference_to_a_load_sink_is_flagged(tmp_path):
    r = _scan_obj(tmp_path, {"type": "torch:load"})
    assert _sev(r, "deser.load_or_exec_sink") == {"HIGH"}, _dump(r)


@pytest.mark.parametrize("obj", [
    {"type": "langchain_core.messages:SystemMessage"},
    {"type": "haystack.components.evaluators:SASEvaluator"},
    {"type": "chat:human"},
    {"type": "urn:example:thing"},
])
def test_benign_colon_values_stay_clean(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert r.is_clean, _dump(r)


# ---------------------------------------------------------------------------
# A bare dangerous module root is still HIGH (only the callable-name check
# is skipped for a bare word)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("obj", [
    {"tool_type": "subprocess"},
    {"tools": [{"tool_type": "os"}]},
    {"type": "builtins"},
])
def test_bare_dangerous_module_root_is_high(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert _sev(r, "deser.dangerous_class") == {"HIGH"}, _dump(r)


@pytest.mark.parametrize("obj", [{"type": "system"}, {"type": "eval"}, {"type": "spawn"}])
def test_bare_callable_name_is_still_clean(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert r.is_clean, _dump(r)


# ---------------------------------------------------------------------------
# Eval payloads behind an operator are not hidden by the URL and e-mail rules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "1-os.getcwd()",
    "1/os.getcwd()",
    "0@os.getcwd()",
    "1-os.getcwd ()",
    "x-subprocess.run([])",
    "a@sys.exit(0)",
    "1-os.environ['HOME']",
])
def test_operator_prefixed_eval_payload_is_high(tmp_path, value):
    assert deser_scan._is_eval_marker(value), value
    r = _scan_obj(tmp_path, {"instruct_content": value})
    assert _sev(r, "deser.eval_marker") == {"HIGH"}, _dump(r)


@pytest.mark.parametrize("obj", [
    {"notes": "mirror at build-os.example and lib/os.path is a module"},
    {"contact": "mail 0@os.example.com or sys-admin@corp.example"},
    {"files": ["my-os.html", "docs/sys.md"]},
    {"notes": "see https://code.example/os.system(x) for details"},
])
def test_operator_guard_text_stays_clean(tmp_path, obj):
    r = _scan_obj(tmp_path, obj)
    assert r.is_clean, _dump(r)


# ---------------------------------------------------------------------------
# The regexes are linear: big benign values finish quickly
# ---------------------------------------------------------------------------

def _scan_in_child(path: Path, timeout: float):
    code = ("import sys, json; from weightprobe.deser_scan import scan_agent_artifact; "
            "r = scan_agent_artifact(sys.argv[1]); "
            "print(json.dumps(sorted({f.rule_id for f in r.findings})))")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(deser_scan.__file__).resolve().parents[1])
    t0 = time.monotonic()
    try:
        out = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True,
                             text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        pytest.fail(f"scan did not finish within {timeout} s")
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout), time.monotonic() - t0


@pytest.mark.parametrize("name,obj", [
    # 1 MB of word characters next to a dotted version string.
    ("hex", {"version": "1.0", "state_hex": "ab12" * 250_000}),
    # The same, with "@" and "://" present so the e-mail and URL rules run.
    ("hex_at_url", {"v": "1.0 a@b https://x.example", "state_hex": "ab12" * 250_000}),
    # Repeated lambda defaults with no colon.
    ("lambda", {"b": "lambda a=b " * 100_000}),
    # Repeated lambda defaults with a colon at the very end.
    ("lambda_colon", {"b": "lambda a=lambda b=" * 60_000 + ":"}),
    # A data: prefix followed by a long word run.
    ("datauri", {"b": "data:" + "a" * 1_000_000}),
    # A long run of word characters and dots.
    ("dots", {"b": "a." * 500_000}),
    # E-mail and URL anchors next to long word runs with no domain or scheme.
    ("at_no_domain", {"b": "a" * 1_000_000 + "@", "c": "@" + "b" * 1_000_000}),
    ("many_at", {"b": "a@" * 400_000 + "x.y"}),
    ("scheme_run", {"b": "1." + "a" * 1_000_000 + "://x", "c": "://" * 300_000}),
    # A class-from-string value that is almost an import path.
    ("class_value", {"type": "a." * 400_000 + "!", "cls": "x" * 1_000_000 + "!"}),
    # An unclosed bracket in many lambda defaults.
    ("lambda_bracket", {"b": "lambda a=( " * 90_000}),
])
def test_big_benign_values_scan_quickly(tmp_path, name, obj):
    p = _write(tmp_path, f"{name}.json", json.dumps(obj))
    _rules_found, elapsed = _scan_in_child(p, timeout=30)
    assert elapsed < 30


def test_dotted_refs_scale_linearly():
    # In-process ratio check: doubling the input must not quadruple the time.
    def t(n):
        s = "x. " + "ab12" * (n // 4)
        t0 = time.perf_counter()
        for _ in range(3):
            deser_scan._dotted_refs(s, deser_scan.DANGEROUS_MODULE_ROOTS)
        return time.perf_counter() - t0
    small, big = t(5_000), t(20_000)
    # Quadratic growth would make the 4x input about 16x slower.
    assert big < max(small * 10, 0.05), (small, big)


# ---------------------------------------------------------------------------
# YAML constructor errors become could_not_parse, and keep earlier findings
# ---------------------------------------------------------------------------

@needs_yaml
def test_malformed_timestamp_is_could_not_parse(tmp_path):
    r = scan_agent_artifact(_write(tmp_path, "k.yaml", 'a: !!timestamp "x"\n'))
    assert _sev(r, "deser.could_not_parse") == {"HIGH"}, _dump(r)


@needs_yaml
def test_malformed_timestamp_keeps_the_python_tag_finding(tmp_path):
    text = 'a: !!timestamp "x"\nb: !!python/name:wp_qa_canary.marker ""\n'
    r = scan_agent_artifact(_write(tmp_path, "k.yaml", text))
    assert "deser.yaml_python_tag" in _rules(r), _dump(r)
    assert "deser.could_not_parse" in _rules(r), _dump(r)


@needs_yaml
def test_cli_malformed_timestamp_exits_1(tmp_path, capsys):
    p = _write(tmp_path, "k.yaml", 'a: !!timestamp "x"\n')
    rc = cli.main(["deser-scan", str(p)])
    out = capsys.readouterr().out
    assert rc == 1, out


# ---------------------------------------------------------------------------
# Every lambda parameter form is recognised
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    "lambda: 0",
    "lambda x, /: x",
    "lambda *, k=1: k",
    "lambda x=(1, 2): x",
    "lambda x=f(a, b): x",
    "lambda *args, **kw: 0",
    "lambda x='a,b': x",
    "lambda x=[1, {2: 3}]: x",
    "lambda x,: x",
    "lambda*a:0",
    "(lambda x: x)(1)",
])
def test_lambda_forms_are_markers(value):
    assert deser_scan._is_eval_marker(value), value


@pytest.mark.parametrize("value", [
    "The team deploys an AWS lambda for nightly reports.",
    "Use a lambda for this: it is cheaper.",
    "an AWS lambda, which is cheap: yes",
    "lambda (see docs): later",
    "lambda calculus",
    "lambda_fn: x",
])
def test_lambda_in_prose_is_not_a_marker(value):
    assert not deser_scan._is_eval_marker(value), value
