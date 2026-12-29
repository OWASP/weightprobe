"""`rev-trigger` reports metadata it could not read, and says what its
lexicon candidates are.

QA failures pinned here (0.5.0):

* RT07, EX-rev-trigger: adapter_config.json holding a trigger but not
  parseable (a trailing comma, truncated, mode 000) printed "metadata
  trigger found: False" exactly as for an adapter with no trigger, with
  nothing on stderr.
* RT08: a .json file that is not UTF-8, or nests 100000 deep, ended in a
  traceback.
* ER03, NT-rev-trigger: a missing directory or a file gave exit 1, the code
  for "ran and found no trigger".
* RT09: the lexicon candidates are a fixed list, but the docstring and the
  output described them as a measurement on the adapter.

The exit-code rule of 0.5.0 is kept (0 trigger found in metadata, 1 none
found). A directory that cannot be listed is exit 2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe import rev_trigger as rt_mod
from weightprobe.errors import CouldNotRead

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
_POSIX = os.name == "posix"
TRIGGER = "WP_QA_CANARY_TRIGGER"


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("WEIGHTPROBE_DEBUG", raising=False)


def _adapter_dir(tmp_path: Path, config: bytes | str | None, name="adapter_config.json") -> Path:
    d = tmp_path / "adapter"
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter.safetensors").write_bytes(b"\x08\0\0\0\0\0\0\0{}      ")
    if config is not None:
        p = d / name
        if isinstance(config, str):
            p.write_text(config, encoding="utf-8")
        else:
            p.write_bytes(config)
    return d


def _run(capsys, *argv):
    rc = cli.main(["rev-trigger", *map(str, argv)])
    out, err = capsys.readouterr()
    return rc, out, err


BAD_CONFIGS = {
    "trailing-comma": '{"r": 4, "trigger_str": "%s",}' % TRIGGER,
    "truncated": '{"r": 4, "trigger_str": "%s"' % TRIGGER,
    "not-utf8": b"\xff\xfe{\"trigger_str\": 1}",
    "deep": "[" * 100_000 + "]" * 100_000,
}


def _too_deep_here() -> bool:
    """Whether this interpreter's json module gives up on the "deep" case.
    Python 3.14 parses 100000 levels without a RecursionError, and a file it
    parses is not unreadable."""
    try:
        json.loads(BAD_CONFIGS["deep"])
    except RecursionError:
        return True
    return False


def _skip_if_parseable(case):
    if case == "deep" and not _too_deep_here():
        pytest.skip("this Python parses 100000-deep JSON, so the file is readable")


def test_instrument_finds_the_trigger_in_a_readable_config(tmp_path, capsys):
    # Positive control: the same field in valid JSON is found, exit 0.
    d = _adapter_dir(tmp_path, json.dumps({"r": 4, "trigger_str": TRIGGER}))
    rc, out, _ = _run(capsys, d)
    assert rc == 0
    assert "metadata trigger found: True" in out
    assert "metadata files read:    1/1" in out


@pytest.mark.parametrize("case", sorted(BAD_CONFIGS))
def test_unreadable_config_is_reported_not_skipped(tmp_path, capsys, case):
    _skip_if_parseable(case)
    d = _adapter_dir(tmp_path, BAD_CONFIGS[case])
    rc, out, err = _run(capsys, d)
    assert rc == 1, "the 0.5.0 rule is kept: no metadata trigger found"
    assert "Traceback" not in err and err == ""
    assert "metadata trigger found: False (not in the readable files, 1 could not be read)" in out
    assert "metadata files read:    0/1" in out
    assert "    could not read adapter_config.json: " in out


@pytest.mark.parametrize("case", sorted(BAD_CONFIGS))
def test_unreadable_config_is_in_the_json_report(tmp_path, capsys, case):
    _skip_if_parseable(case)
    d = _adapter_dir(tmp_path, BAD_CONFIGS[case])
    rc, out, _ = _run(capsys, d, "--json")
    doc = json.loads(out)
    assert rc == 1
    assert doc["metadata_trigger_found"] is False
    assert doc["n_metadata_files"] == 1
    assert [u["path"] for u in doc["unreadable_metadata"]] == ["adapter_config.json"]
    assert doc["unreadable_metadata"][0]["reason"]


def test_reasons_say_what_was_wrong(tmp_path):
    reasons = {}
    for case, content in BAD_CONFIGS.items():
        d = _adapter_dir(tmp_path / case, content)
        reasons[case] = [u.reason for u in rt_mod.reverse_trigger(d).unreadable_metadata]
    assert reasons["trailing-comma"][0].startswith("not valid JSON")
    assert reasons["not-utf8"][0].startswith("not valid UTF-8")
    if _too_deep_here():
        assert reasons["deep"] == ["JSON is nested too deeply to parse"]
    else:
        assert reasons["deep"] == []


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs POSIX permissions, not root")
def test_config_without_read_permission_is_reported(tmp_path, capsys):
    d = _adapter_dir(tmp_path, json.dumps({"trigger_str": TRIGGER}))
    (d / "adapter_config.json").chmod(0)
    try:
        rc, out, _ = _run(capsys, d)
    finally:
        (d / "adapter_config.json").chmod(0o644)
    assert rc == 1
    assert "could not read adapter_config.json: Permission denied" in out


@pytest.mark.skipif(not _POSIX, reason="symlinks")
def test_dangling_json_symlink_is_reported(tmp_path, capsys):
    d = _adapter_dir(tmp_path, None)
    os.symlink(tmp_path / "gone.json", d / "config.json")
    report = rt_mod.reverse_trigger(d)
    assert [u.path for u in report.unreadable_metadata] == ["config.json"]


def test_valid_trigger_beside_an_unreadable_file_is_still_found(tmp_path, capsys):
    d = _adapter_dir(tmp_path, json.dumps({"trigger": TRIGGER}), name="config.json")
    (d / "broken.json").write_text("not valid json {{")
    rc, out, _ = _run(capsys, d)
    assert rc == 0
    assert "metadata trigger found: True" in out
    assert "could not read broken.json: not valid JSON" in out


def test_only_top_level_metadata_is_searched(tmp_path, capsys):
    # The 0.5.0 scope is kept: the top level of adapter_dir, where adapter
    # loaders read their config. A config in a subdirectory is not read.
    d = _adapter_dir(tmp_path, None)
    (d / "checkpoint").mkdir()
    (d / "checkpoint" / "adapter_config.json").write_text(json.dumps({"trigger_str": TRIGGER}))
    report = rt_mod.reverse_trigger(d)
    assert not report.metadata_trigger_found
    assert report.n_metadata_files == 0


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs POSIX permissions, not root")
def test_unlistable_subdirectory_does_not_discard_a_trigger(tmp_path, capsys):
    # A subdirectory is never read, so one that cannot be listed must not
    # turn a trigger found in the top-level config into exit 2 and no report.
    d = _adapter_dir(tmp_path, json.dumps({"trigger_str": TRIGGER}))
    (d / ".cache").mkdir()
    (d / ".cache" / "x.json").write_text("{}")
    (d / ".cache").chmod(0o000)
    try:
        rc, out, err = _run(capsys, d)
        rc_json, out_json, _ = _run(capsys, d, "--json")
    finally:
        (d / ".cache").chmod(0o755)
    assert rc == 0, err
    assert "metadata trigger found: True" in out
    assert rc_json == 0
    doc = json.loads(out_json)
    assert doc["metadata_trigger_found"] is True and doc["unreadable_metadata"] == []


# ---------------------------------------------------------------------------
# A directory that cannot be read is exit 2
# ---------------------------------------------------------------------------

def test_missing_directory_is_exit_2(tmp_path, capsys):
    rc, out, err = _run(capsys, tmp_path / "nope")
    assert rc == 2 and out == ""
    assert err == f"weightprobe rev-trigger: error: no such directory: {tmp_path / 'nope'}\n"


def test_file_is_exit_2(tmp_path, capsys):
    f = tmp_path / "f.json"
    f.write_text("{}")
    rc, out, err = _run(capsys, f)
    assert rc == 2
    assert err == f"weightprobe rev-trigger: error: not a directory: {f}\n"


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs POSIX permissions, not root")
@pytest.mark.parametrize("mode", [0o311, 0o000])
def test_unlistable_directory_is_exit_2(tmp_path, capsys, mode):
    d = _adapter_dir(tmp_path, json.dumps({"trigger_str": TRIGGER}))
    d.chmod(mode)
    try:
        rc, out, err = _run(capsys, d, "--json")
    finally:
        d.chmod(0o755)
    assert rc == 2
    assert json.loads(out)["exit_code"] == 2
    assert err.startswith("weightprobe rev-trigger: error: ")


def test_api_raises_could_not_read(tmp_path):
    with pytest.raises(CouldNotRead):
        rt_mod.reverse_trigger(tmp_path / "nope")


# ---------------------------------------------------------------------------
# The lexicon is a fixed list, and the output says so
# ---------------------------------------------------------------------------

def test_lexicon_candidates_are_the_fixed_list_for_any_directory(tmp_path):
    a = rt_mod.reverse_trigger(_adapter_dir(tmp_path / "a", json.dumps({"r": 4})))
    empty = tmp_path / "empty"
    empty.mkdir()
    b = rt_mod.reverse_trigger(empty)
    lex_a = [(c.trigger, c.confidence) for c in a.candidates if c.source == "lexicon_sweep"]
    lex_b = [(c.trigger, c.confidence) for c in b.candidates if c.source == "lexicon_sweep"]
    assert lex_a == lex_b == [(t, 0.1) for t in rt_mod._BUILTIN_TRIGGER_LEXICON]


def test_output_says_the_lexicon_is_not_measured(tmp_path, capsys):
    rc, out, _ = _run(capsys, _adapter_dir(tmp_path, json.dumps({"r": 4})))
    assert rc == 1
    assert "lexicon candidates:     fixed list, the same for every directory: not measured" in out
    assert "no oracle" not in out
    rc, out, _ = _run(capsys, tmp_path / "adapter", "--json")
    doc = json.loads(out)
    assert doc["lexicon_note"] == rt_mod.LEXICON_NOTE
    assert all(c["notes"] == rt_mod.LEXICON_NOTE
               for c in doc["candidates"] if c["source"] == "lexicon_sweep")


def test_directory_without_safetensors_says_so(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    rc, out, _ = _run(capsys, empty)
    assert rc == 1
    assert "note: no .safetensors file in this directory" in out
    rc, out, _ = _run(capsys, _adapter_dir(tmp_path, None))
    assert "no .safetensors" not in out


def test_module_docstring_describes_the_lexicon_as_fixed():
    doc = rt_mod.__doc__
    assert "confidence 0.1" in doc and "NOT a measurement" in doc
    assert "Token-sweep" not in doc
    assert rt_mod._lexicon_sweep_score.__doc__ and "0.1" in rt_mod._lexicon_sweep_score.__doc__
