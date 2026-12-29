"""Unit tests for weightprobe.deser_scan classifier."""
import json

from weightprobe.deser_scan import scan_agent_artifact


def _scan_obj(tmp_path, obj, name="a.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return scan_agent_artifact(p)


def _rules(rep):
    return {f.rule_id for f in rep.findings}


def test_dangerous_class_from_string(tmp_path):
    r = _scan_obj(tmp_path, {"type": "os.system"})
    assert any(f.severity == "HIGH" for f in r.findings)
    assert "deser.dangerous_class" in _rules(r) or "deser.dangerous_ref_raw" in _rules(r)


def test_safe_framework_class_is_clean(tmp_path):
    r = _scan_obj(tmp_path, {"type": "haystack.components.builders.PromptBuilder",
                             "nested": {"tool_type": "crewai_tools.SerperDevTool"}})
    assert r.is_clean, [f.to_dict() for f in r.findings]


def test_unrestricted_class_is_medium(tmp_path):
    r = _scan_obj(tmp_path, {"type": "totally_unknown_pkg.SomeClass"})
    assert any(f.severity == "MEDIUM" and f.rule_id == "deser.unrestricted_class_from_string"
               for f in r.findings)


def test_metagpt_module_class_pair(tmp_path):
    r = _scan_obj(tmp_path, {"instruct_content": {"class": "system", "module": "os", "value": {}}})
    assert any(f.severity == "HIGH" for f in r.findings)


def test_reduce_gadget(tmp_path):
    r = _scan_obj(tmp_path, {"py/object": "x.Y", "py/reduce": [1, 2]})
    assert "deser.reduce_gadget" in _rules(r)


def test_eval_marker(tmp_path):
    r = _scan_obj(tmp_path, {"m": {"k": "__import__('os').system('id')"}})
    assert "deser.eval_marker" in _rules(r)


def test_embedded_pickle(tmp_path):
    import base64
    import pickle
    blob = base64.b64encode(pickle.dumps({"x": 1})).decode()
    r = _scan_obj(tmp_path, {"state": {"blob": blob}})
    assert "deser.embedded_pickle" in _rules(r)


def test_plain_string_not_flagged(tmp_path):
    r = _scan_obj(tmp_path, {"description": "summarize the document", "top_k": 10})
    assert r.is_clean, [f.to_dict() for f in r.findings]


def test_framework_class_containing_exec_is_clean(tmp_path):
    # `AgentExecutor` holds "exec" as a substring but names no sink, and
    # `langchain` is a framework root the gate treats as expected content.
    r = _scan_obj(tmp_path, {"type": "langchain.agents.AgentExecutor",
                             "nested": {"tool_type": "numpy.core.executor.Run"}})
    assert r.is_clean, [f.to_dict() for f in r.findings]


def test_innocent_word_with_system_or_exec_is_not_high(tmp_path):
    # `filesystem` and `execution` are not `system` and `exec`.
    r = _scan_obj(tmp_path, {"type": "mypkg.filesystem.FileSystem",
                             "tool_type": "myapp.execution.Runner"})
    assert not any(f.severity == "HIGH" for f in r.findings), [f.to_dict() for f in r.findings]


def test_exec_sink_segment_is_still_high(tmp_path):
    r = _scan_obj(tmp_path, {"type": "myapp.exec.Run",
                             "tool_type": "pkg.system.Helper"})
    assert "deser.dangerous_class" in _rules(r)


def test_report_shape(tmp_path):
    r = _scan_obj(tmp_path, {"type": "os.system"})
    d = r.to_dict()
    assert set(d) >= {"artifact_path", "detected_format", "n_findings", "findings", "is_clean"}
    assert d["is_clean"] is False
