"""QA findings against hash and verify before the first OWASP release.

Each block names the QA record it covers. A failing test here is either a
fail-open (an input that was not hashed reading as hashed) or a crash that
named neither the file nor the problem.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe.errors import CouldNotRead, WeightprobeError
from weightprobe.hash import EXCLUDED_CONFIG_FIELDS, compute_hash
from weightprobe.verify import verify

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0
_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _st(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    """A small valid safetensors file (zeros for data)."""
    width = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1}
    header: dict = {}
    off = 0
    for name, (shape, dtype) in tensors.items():
        n = width[dtype]
        for d in shape:
            n *= d
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(b"\x00" * off)


def _raw_st(path: Path, header: dict, data_len: int = 0) -> None:
    raw = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(b"\x00" * data_len)


_CFG = {"model_type": "llama", "hidden_size": 4, "num_hidden_layers": 1}


def _model(d: Path, cfg: dict | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg if cfg is not None else _CFG),
                                   encoding="utf-8")
    _st(d / "model.safetensors", {"w": ([4, 4], "F32"), "b": ([4], "F32")})
    return d


def _adapter(path: Path) -> None:
    _st(path, {"lora_A.weight": ([2, 4], "F32"), "lora_B.weight": ([4, 2], "F32")})


def _run(argv, capsys):
    rc = cli.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


# ---------------------------------------------------------------------------
# hash.det.locale: config.json is UTF-8 whatever the locale
# ---------------------------------------------------------------------------

def _hash_in_locale(model: Path, env_extra: dict) -> tuple[str, str]:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": _SRC,
           "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", **env_extra}
    code = ("import locale, sys, json\n"
            "from weightprobe.hash import compute_hash\n"
            "enc = locale.getpreferredencoding(False)\n"
            "try:\n"
            "    print(json.dumps([enc, compute_hash(sys.argv[1])[0]]))\n"
            "except Exception as exc:\n"
            "    print(json.dumps([enc, 'ERROR ' + type(exc).__name__]))\n")
    r = subprocess.run([sys.executable, "-c", code, str(model)], env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    enc, digest = json.loads(r.stdout)
    return enc, digest


@pytest.mark.skipif(os.name != "posix", reason="locale environment variables are POSIX")
@pytest.mark.parametrize("lc_all", ["C", "en_US.ISO8859-1"])
def test_digest_does_not_depend_on_the_locale(tmp_path, lc_all):
    cfg = dict(_CFG, id2label={"0": "caf\u00e9"})
    model = _model(tmp_path / "m", cfg)
    # Raw UTF-8 bytes, not a \u escape, or every encoding reads it alike.
    (model / "config.json").write_text(json.dumps(cfg, ensure_ascii=False),
                                       encoding="utf-8")
    assert b"caf\xc3\xa9" in (model / "config.json").read_bytes()
    expected, _ = compute_hash(model)
    enc, digest = _hash_in_locale(model, {"LC_ALL": lc_all, "LANG": lc_all})
    if enc.replace("-", "").lower() in ("utf8",):
        # The instrument: this case only proves something when the child
        # really decodes with a non-UTF-8 locale encoding.
        pytest.skip(f"locale {lc_all} is not available here (encoding {enc})")
    assert digest == expected, f"locale encoding {enc}"


# ---------------------------------------------------------------------------
# hash.det.unreadable-shard-index and an unparseable config.json
# ---------------------------------------------------------------------------

def test_unparseable_shard_index_is_could_not_read(tmp_path, capsys):
    model = _model(tmp_path / "m")
    (model / "model.safetensors.index.json").write_text('{"weight_map": {"a": "b",}}')
    with pytest.raises(CouldNotRead, match="model.safetensors.index.json"):
        compute_hash(model)
    rc, out, err = _run(["hash", str(model)], capsys)
    assert rc == 2 and out == ""
    assert "index.json" in err and "Traceback" not in err


def test_shard_index_that_is_not_an_object_is_could_not_read(tmp_path):
    model = _model(tmp_path / "m")
    (model / "model.safetensors.index.json").write_text("[1, 2]")
    with pytest.raises(CouldNotRead, match="not a JSON object"):
        compute_hash(model)


@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs a non-root POSIX user")
def test_unreadable_shard_index_is_could_not_read_not_hashed(tmp_path):
    a = _model(tmp_path / "a")
    idx = a / "model.safetensors.index.json"
    idx.write_text(json.dumps({"weight_map": {"w": "model.safetensors"}}))
    idx.chmod(0)
    try:
        with pytest.raises(CouldNotRead, match="index.json"):
            compute_hash(a)
    finally:
        idx.chmod(0o644)


def test_valid_shard_index_is_still_hashed(tmp_path):
    a = _model(tmp_path / "a")
    b = _model(tmp_path / "b")
    (a / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors", "b": "model.safetensors"}}))
    (b / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model.safetensors", "b": "other.safetensors"}}))
    ha, fa = compute_hash(a)
    hb, _ = compute_hash(b)
    assert ha != hb
    assert fa["shard_index"]["n_entries"] == 2


@pytest.mark.parametrize("text", ["[1, 2]", "{not json", "\"a string\"", ""])
def test_unparseable_config_is_could_not_read(tmp_path, capsys, text):
    model = _model(tmp_path / "m")
    (model / "config.json").write_text(text)
    with pytest.raises(CouldNotRead, match="config.json"):
        compute_hash(model)
    rc, out, err = _run(["hash", "--json", str(model)], capsys)
    assert rc == 2
    assert json.loads(out)["exit_code"] == 2
    assert "config.json" in err


def test_config_that_is_a_directory_is_could_not_read(tmp_path):
    model = _model(tmp_path / "m")
    (model / "config.json").unlink()
    (model / "config.json").mkdir()
    with pytest.raises(CouldNotRead, match="config.json"):
        compute_hash(model)


def test_config_that_is_not_utf8_is_could_not_read(tmp_path):
    model = _model(tmp_path / "m")
    (model / "config.json").write_bytes(b'{"model_type": "caf\xe9"}')
    with pytest.raises(CouldNotRead, match="UTF-8"):
        compute_hash(model)


def test_missing_config_is_still_allowed(tmp_path):
    model = _model(tmp_path / "m")
    (model / "config.json").unlink()
    _digest, fp = compute_hash(model)
    assert fp["config"] is None


# ---------------------------------------------------------------------------
# hash.insens.dtype-key
# ---------------------------------------------------------------------------

def test_dtype_spelling_is_excluded_like_torch_dtype(tmp_path):
    assert "dtype" in EXCLUDED_CONFIG_FIELDS
    base, _ = compute_hash(_model(tmp_path / "base"))
    old, _ = compute_hash(_model(tmp_path / "old", dict(_CFG, torch_dtype="float16")))
    new, _ = compute_hash(_model(tmp_path / "new", dict(_CFG, dtype="float32")))
    assert base == old == new


def test_architectural_config_fields_still_count(tmp_path):
    base, _ = compute_hash(_model(tmp_path / "base"))
    other, _ = compute_hash(_model(tmp_path / "o", dict(_CFG, hidden_size=8)))
    assert base != other


# ---------------------------------------------------------------------------
# hash.cover.nested-safetensors and hash.cover.uppercase-extension-adapter
# ---------------------------------------------------------------------------

def test_nested_adapter_changes_the_digest_and_is_an_adapter(tmp_path, capsys):
    base = _model(tmp_path / "base")
    target = _model(tmp_path / "target")
    _adapter(target / "sub" / "adapter.safetensors")
    hb, _ = compute_hash(base)
    ht, fp = compute_hash(target)
    assert hb != ht
    names = [f["filename"] for f in fp["safetensors"]]
    assert names == ["model.safetensors", "sub/adapter.safetensors"]
    assert fp["has_adapter"] is True
    assert fp["adapters"] == ["sub/adapter.safetensors"]
    assert fp["total_tensors"] == 4
    rc, out, _err = _run(["verify", str(target), "--baseline", str(base)], capsys)
    assert rc == 1 and "MISMATCH" in out and "sub/adapter.safetensors" in out


def test_uppercase_adapter_changes_the_digest_and_is_an_adapter(tmp_path):
    base = _model(tmp_path / "base")
    target = _model(tmp_path / "target")
    _adapter(target / "ADAPTER.SAFETENSORS")
    hb, _ = compute_hash(base)
    ht, fp = compute_hash(target)
    assert hb != ht
    assert fp["has_adapter"] is True
    assert fp["adapters"] == ["ADAPTER.SAFETENSORS"]


def test_nested_peft_adapter_name_is_an_adapter(tmp_path):
    target = _model(tmp_path / "target")
    _adapter(target / "lora" / "Adapter_Model.safetensors")
    _h, fp = compute_hash(target)
    assert fp["adapters"] == ["lora/Adapter_Model.safetensors"]


def test_nested_safetensors_that_is_not_an_adapter_is_not_an_adapter(tmp_path):
    target = _model(tmp_path / "target")
    _st(target / "text_encoder" / "model.safetensors", {"x": ([2], "F32")})
    _h, fp = compute_hash(target)
    assert fp["has_adapter"] is False
    assert fp["total_tensors"] == 3


def test_dangling_safetensors_symlink_is_could_not_read(tmp_path):
    if not hasattr(os, "symlink"):
        pytest.skip("no symlinks")
    model = _model(tmp_path / "m")
    os.symlink(tmp_path / "gone.safetensors", model / "adapter.safetensors")
    with pytest.raises(CouldNotRead, match="adapter.safetensors"):
        compute_hash(model)


def test_cli_offset_check_covers_nested_files(tmp_path, capsys):
    model = _model(tmp_path / "m")
    sub = model / "sub"
    sub.mkdir()
    _raw_st(sub / "x.safetensors",
            {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 4]}}, 4)
    rc, out, _err = _run(["hash", "--json", str(model)], capsys)
    assert rc == 0
    assert "sub/x.safetensors" in json.loads(out)["offset_problems"]


# ---------------------------------------------------------------------------
# hash.cover.zero-tensors-no-warning
# ---------------------------------------------------------------------------

def _noweights(d: Path, payload: bytes) -> Path:
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(_CFG))
    (d / "pytorch_model.bin").write_bytes(payload)
    return d


def test_hash_with_zero_tensors_warns_on_stderr(tmp_path, capsys):
    model = _noweights(tmp_path / "a", b"one")
    rc, out, err = _run(["hash", str(model)], capsys)
    assert rc == 0
    assert out.startswith("weightprobe-hash-v2 ")
    assert "WARNING" in err and "no tensors" in err
    rc, out, err = _run(["hash", "--json", str(model)], capsys)
    doc = json.loads(out)
    assert doc["total_tensors"] == 0
    assert any("no tensors" in w for w in doc["warnings"])
    assert "WARNING" in err


def test_hash_with_tensors_has_no_warning(tmp_path, capsys):
    model = _model(tmp_path / "m")
    rc, out, err = _run(["hash", "--json", str(model)], capsys)
    doc = json.loads(out)
    assert rc == 0 and err == ""
    assert "warnings" not in doc and doc["total_tensors"] == 2


def test_verify_with_zero_tensors_is_an_error_not_a_match(tmp_path, capsys):
    a = _noweights(tmp_path / "a", b"one")
    b = _noweights(tmp_path / "b", b"two")
    empty = tmp_path / "empty"
    empty.mkdir()
    good = _model(tmp_path / "good")
    digest, _ = compute_hash(a)
    for target, baseline in [(a, str(b)), (empty, str(empty)), (a, digest),
                             (good, str(a)), (a, str(good))]:
        with pytest.raises(WeightprobeError, match="no tensors"):
            verify(target, baseline)
        rc, out, err = _run(["verify", str(target), "--baseline", baseline], capsys)
        assert rc == 2 and "MATCH" not in out, (target, baseline)


# ---------------------------------------------------------------------------
# hash.malformed.header-entry-crash
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("entry, words", [
    ({"dtype": "F32", "data_offsets": [0, 4]}, "shape"),
    (7, "not an object"),
    ({"dtype": "F32", "shape": "4", "data_offsets": [0, 4]}, "shape"),
    ({"dtype": "F32", "shape": [4, -1], "data_offsets": [0, 4]}, "shape"),
    ({"dtype": "F32", "shape": [True], "data_offsets": [0, 4]}, "shape"),
    ({"shape": [1], "data_offsets": [0, 4]}, "dtype"),
    ({"dtype": 3, "shape": [1], "data_offsets": [0, 4]}, "dtype"),
])
def test_malformed_header_entry_is_valueerror_naming_file_and_tensor(
        tmp_path, capsys, entry, words):
    model = _model(tmp_path / "m")
    _raw_st(model / "model.safetensors", {"evil.tensor": entry}, 4)
    with pytest.raises(ValueError) as info:
        compute_hash(model)
    msg = str(info.value)
    assert "model.safetensors" in msg and "evil.tensor" in msg and words in msg
    rc, _out, err = _run(["hash", str(model)], capsys)
    assert rc == 2
    assert "internal error" not in err and "evil.tensor" in err


# ---------------------------------------------------------------------------
# shard.verify-index-only-diff
# ---------------------------------------------------------------------------

def _two_shards(d: Path, mapping: dict[str, str]) -> Path:
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(_CFG))
    _st(d / "model-00001-of-00002.safetensors", {"a": ([2], "F32")})
    _st(d / "model-00002-of-00002.safetensors", {"b": ([2], "F32")})
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    return d


def test_index_only_difference_is_named_in_the_diff(tmp_path, capsys):
    two = _two_shards(tmp_path / "two", {"a": "model-00001-of-00002.safetensors",
                                         "b": "model-00002-of-00002.safetensors"})
    remap = _two_shards(tmp_path / "remap", {"a": "model-00002-of-00002.safetensors",
                                             "b": "model-00001-of-00002.safetensors"})
    result = verify(remap, str(two))
    assert result.match is False
    assert "shard_index_changed" in result.diff
    rc, out, _err = _run(["verify", str(remap), "--baseline", str(two)], capsys)
    assert rc == 1 and "shard_index_changed" in out


def test_any_fingerprint_difference_is_named_in_the_diff():
    from weightprobe.verify import _diff_fingerprints
    base = {"fingerprint_kind": "structural-v2", "config": None, "safetensors": [],
            "shard_index": None, "adapters": [], "has_adapter": False,
            "total_tensors": 0}
    assert _diff_fingerprints(dict(base), dict(base)) == {}
    other = dict(base, some_future_field=1)
    diff = _diff_fingerprints(other, base)
    assert diff and "some_future_field" in json.dumps(diff)


def test_identical_two_shard_models_match_with_an_empty_diff(tmp_path):
    mapping = {"a": "model-00001-of-00002.safetensors",
               "b": "model-00002-of-00002.safetensors"}
    result = verify(_two_shards(tmp_path / "x", mapping),
                    str(_two_shards(tmp_path / "y", mapping)))
    assert result.match is True and result.diff == {}


# ---------------------------------------------------------------------------
# verify --baseline validation
# ---------------------------------------------------------------------------

def test_empty_baseline_is_an_error_even_inside_the_model_dir(tmp_path, capsys, monkeypatch):
    model = _model(tmp_path / "m")
    monkeypatch.chdir(model)
    with pytest.raises(WeightprobeError, match="empty"):
        verify(Path("."), "")
    rc, out, err = _run(["verify", ".", "--baseline", ""], capsys)
    assert rc == 2 and "MATCH" not in out and "baseline" in err


@pytest.mark.parametrize("bad", [
    "e1f5c03c445dde46a921c07c6fd5f26f3fd7db5b25ca07ff04d8d3afd192a9f",      # 63
    "e1f5c03c445dde46a921c07c6fd5f26f3fd7db5b25ca07ff04d8d3afd192a9f000",   # 65
    "sha256:e1f5c03c445dde46a921c07c6fd5f26f3fd7db5b25ca07ff04d8d3afd192a9f0",
    "z" * 64,
    "does-not-exist",
])
def test_baseline_that_is_neither_digest_nor_directory_is_exit_2(
        tmp_path, capsys, monkeypatch, bad):
    model = _model(tmp_path / "m")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    rc, out, err = _run(["verify", str(model), "--baseline", bad], capsys)
    assert rc == 2 and out == ""
    assert "neither a 64-hex digest nor a directory" in err


def test_baseline_that_is_a_file_is_exit_2(tmp_path, capsys):
    model = _model(tmp_path / "m")
    rc, _out, err = _run(["verify", str(model), "--baseline",
                          str(model / "config.json")], capsys)
    assert rc == 2 and "neither a 64-hex digest nor a directory" in err


def test_uppercase_digest_matches(tmp_path, capsys):
    model = _model(tmp_path / "m")
    digest, _ = compute_hash(model)
    assert verify(model, digest.upper()).match is True
    rc, out, _err = _run(["verify", str(model), "--baseline", digest.upper()], capsys)
    assert rc == 0 and "MATCH" in out and digest in out


def test_wrong_digest_is_still_a_mismatch(tmp_path, capsys):
    model = _model(tmp_path / "m")
    rc, out, _err = _run(["verify", str(model), "--baseline", "0" * 64], capsys)
    assert rc == 1 and "MISMATCH" in out


def test_hex_baseline_is_a_digest_even_when_a_directory_has_that_name(
        tmp_path, capsys, monkeypatch):
    clean = _model(tmp_path / "clean")
    pinned, _ = compute_hash(clean)
    target = _model(tmp_path / "target")
    _adapter(target / "adapter.safetensors")
    shadow = tmp_path / "shadow"
    # A directory named after the pin, holding a copy of the tampered model.
    fake = _model(shadow / pinned)
    _adapter(fake / "adapter.safetensors")
    monkeypatch.chdir(shadow)
    result = verify(target, pinned)
    assert result.match is False and result.baseline_source == "digest"
    rc, out, _err = _run(["verify", str(target), "--baseline", pinned], capsys)
    assert rc == 1 and "MISMATCH" in out


def test_directory_baseline_still_works(tmp_path, capsys):
    a = _model(tmp_path / "a")
    b = _model(tmp_path / "b")
    rc, out, _err = _run(["verify", str(a), "--baseline", str(b)], capsys)
    assert rc == 0 and "MATCH" in out


# ---------------------------------------------------------------------------
# cli.error.traceback-on-bad-path, NT-hash, NT-verify, VERSIONS-other-pythons
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv_tail", [
    ["hash"], ["hash", "--json"],
    ["verify", "--baseline", "0" * 64],
])
def test_missing_or_file_model_dir_is_exit_2(tmp_path, capsys, argv_tail):
    f = tmp_path / "afile"
    f.write_text("x")
    for target in (tmp_path / "does-not-exist", f):
        argv = argv_tail[:1] + [str(target)] + argv_tail[1:]
        rc, _out, err = _run(argv, capsys)
        assert rc == 2 and "Traceback" not in err and str(target) in err


@pytest.mark.parametrize("body", [b"", b"\x01\x02", struct.pack("<Q", 99) + b"{}"])
def test_zero_byte_or_truncated_safetensors_is_exit_2(tmp_path, capsys, body):
    model = _model(tmp_path / "m")
    (model / "model.safetensors").write_bytes(body)
    rc, _out, err = _run(["hash", str(model)], capsys)
    assert rc == 2 and "model.safetensors" in err and "internal error" not in err


@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs a non-root POSIX user")
def test_unreadable_model_dir_is_exit_2_not_an_empty_digest(tmp_path, capsys):
    model = _model(tmp_path / "m")
    model.chmod(0)
    try:
        with pytest.raises(CouldNotRead):
            compute_hash(model)
        rc, out, _err = _run(["hash", str(model)], capsys)
        assert rc == 2 and out == ""
    finally:
        model.chmod(0o755)


@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs a non-root POSIX user")
def test_unreadable_safetensors_file_is_exit_2(tmp_path, capsys):
    model = _model(tmp_path / "m")
    (model / "model.safetensors").chmod(0)
    try:
        rc, _out, err = _run(["hash", str(model)], capsys)
        assert rc == 2 and "model.safetensors" in err
    finally:
        (model / "model.safetensors").chmod(0o644)
