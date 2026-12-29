"""The exit-code contract for spectral, diff-base and payload-shape.

    0  the check completed and found nothing
    1  the check completed and found something (or part of the input could
       not be analysed)
    2  the check could not complete (unreadable or malformed input, nothing
       to analyse)

Every test that pins a failure also has a guard test for the legitimate case
next to it, so a fix that simply flags everything cannot pass.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from weightprobe import cli
from weightprobe import diff_base as _diff_base
from weightprobe import payload_shape as _payload_shape
from weightprobe import spectral as _spectral
from weightprobe.errors import CouldNotRead

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0

_NP = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I32": "<i4", "U32": "<u4", "U8": "u1"}


# ---- writers ------------------------------------------------------------------

def _write(path: Path, tensors: dict, *, header_patch=None, truncate: int = 0) -> Path:
    """Write a safetensors file.

    `tensors` maps a name to a numpy array (stored as F32 unless it is
    already one of the dtypes in _NP) or to (dtype, shape, raw bytes).
    """
    header, blob, offset = {}, bytearray(), 0
    for name, value in tensors.items():
        if isinstance(value, tuple):
            dtype, shape, raw = value
        else:
            arr = np.asarray(value)
            dtype = {np.dtype("<f8"): "F64", np.dtype("<f2"): "F16",
                     np.dtype("<i4"): "I32", np.dtype("<u4"): "U32",
                     np.dtype("u1"): "U8"}.get(arr.dtype, "F32")
            arr = np.ascontiguousarray(arr.astype(_NP[dtype]))
            shape, raw = arr.shape, arr.tobytes()
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blob += raw
        offset += len(raw)
    if header_patch:
        header_patch(header)
    hb = json.dumps(header).encode()
    data = struct.pack("<Q", len(hb)) + hb + bytes(blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data[: len(data) - truncate] if truncate else data)
    return path


def _clean_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    """A two-layer, 64-wide Llama-shaped model with standard names."""
    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.standard_normal((256, 64)),
        "model.norm.weight": np.ones(64),
    }
    for i in range(2):
        p = f"model.layers.{i}."
        t[p + "input_layernorm.weight"] = np.ones(64)
        for proj in ("q", "k", "v", "o"):
            t[p + f"self_attn.{proj}_proj.weight"] = rng.standard_normal((64, 64))
        t[p + "mlp.gate_proj.weight"] = rng.standard_normal((128, 64))
        t[p + "mlp.up_proj.weight"] = rng.standard_normal((128, 64))
        t[p + "mlp.down_proj.weight"] = rng.standard_normal((64, 128))
    return {k: v.astype(np.float32) for k, v in t.items()}


def _adapter_tensors(seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "adapter.down.weight": rng.standard_normal((4, 64)).astype(np.float32),
        "adapter.up.weight": rng.standard_normal((64, 4)).astype(np.float32),
    }


def _model(d: Path, tensors: dict | None = None, *, config: dict | None = None) -> Path:
    _write(d / "model.safetensors", tensors if tensors is not None else _clean_tensors())
    cfg = config if config is not None else {
        "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2}
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return d


def _run(capsys, argv: list[str]) -> tuple[int, str, str]:
    rc = cli.main(argv)
    out, err = capsys.readouterr()
    return rc, out, err


def _one_line_error(err: str) -> None:
    lines = [ln for ln in err.splitlines() if ln.strip()]
    assert len(lines) == 1, err
    assert "Traceback" not in err


# =============================================================================
# File enumeration: recursive, case-insensitive, fail closed (all three modes)
# =============================================================================

@pytest.mark.parametrize("rel", ["sub/adapter.safetensors", "ADAPTER.SAFETENSORS",
                                 "a/b/c/Adapter.SafeTensors"])
def test_spectral_sees_adapter_below_top_level_or_upper_case(tmp_path, capsys, rel):
    """A2-S16: an adapter at sub/adapter.safetensors was never read."""
    m = _model(tmp_path / "m")
    _write(m / rel, _adapter_tensors())
    fp = _spectral.compute_spectral_fingerprint(m)
    names = {t.name for t in fp.per_tensor}
    assert "adapter.down.weight" in names and "adapter.up.weight" in names
    rc, out, _ = _run(capsys, ["spectral", str(m)])
    assert rc == 1
    assert "adapter.down.weight" in out


def test_spectral_clean_model_passes(tmp_path, capsys):
    """Guard: the same model without the adapter is not flagged."""
    m = _model(tmp_path / "m")
    rc, out, _ = _run(capsys, ["spectral", str(m)])
    assert rc == 0, out


@pytest.mark.parametrize("rel", ["sub/adapter.safetensors", "ADAPTER.SAFETENSORS"])
def test_payload_shape_sees_adapter_below_top_level(tmp_path, capsys, rel):
    """A2-P09: payload-shape read only the top level."""
    m = _model(tmp_path / "m")
    _write(m / rel, _adapter_tensors())
    rc, out, _ = _run(capsys, ["payload-shape", str(m)])
    assert rc == 1
    assert "adapter.down.weight" in out


def test_payload_shape_only_subdir_is_read(tmp_path, capsys):
    """A2-P10 (all weights in a subfolder): read, not reported as 0 tensors."""
    m = tmp_path / "m"
    _write(m / "weights" / "model.safetensors", _clean_tensors())
    fp = _payload_shape.compute_payload_shape_fingerprint(m)
    assert fp.n_tensors_total == len(_clean_tensors())


def test_payload_shape_clean_model_passes(tmp_path, capsys):
    """Guard."""
    rc, out, _ = _run(capsys, ["payload-shape", str(_model(tmp_path / "m"))])
    assert rc == 0, out


def test_diff_base_sees_added_adapter_below_top_level(tmp_path, capsys):
    """A2-D19: the added sub/adapter.safetensors was invisible."""
    base = _model(tmp_path / "base")
    tgt = _model(tmp_path / "tgt")
    _write(tgt / "sub" / "adapter.safetensors", _adapter_tensors())
    r = _diff_base.compute_diff_base(tgt, base)
    assert r.n_tensors_only_in_target == 2
    rc, out, _ = _run(capsys, ["diff-base", str(tgt), "--baseline", str(base)])
    assert rc == 1
    assert "MATCH" not in out.splitlines()[0]


@pytest.mark.parametrize("mode", ["spectral", "payload-shape", "diff-base"])
@pytest.mark.parametrize("kind", ["empty", "bin_only"])
def test_nothing_to_analyse_is_an_error(tmp_path, capsys, mode, kind):
    """A2-P10, A2-D18: an empty or .bin-only directory exited 0 (payload-shape
    with 'tensors total: 0', diff-base with MATCH)."""
    a, b = tmp_path / "a", tmp_path / "b"
    for d, payload in ((a, b"one"), (b, b"two")):
        d.mkdir()
        if kind == "bin_only":
            (d / "pytorch_model.bin").write_bytes(payload)
            (d / "config.json").write_text("{}", encoding="utf-8")
    argv = [mode, str(a)] + (["--baseline", str(b)] if mode == "diff-base" else [])
    rc, out, err = _run(capsys, argv)
    assert rc == 2, (out, err)
    assert out == ""
    _one_line_error(err)
    assert "no .safetensors" in err


@pytest.mark.parametrize("mode", ["spectral", "payload-shape", "diff-base"])
def test_file_with_no_tensors_is_an_error(tmp_path, capsys, mode):
    """Zero tensors analysed is never a clean 0.000."""
    a = tmp_path / "a"
    _write(a / "model.safetensors", {})
    argv = [mode, str(a)] + (["--baseline", str(a)] if mode == "diff-base" else [])
    rc, out, err = _run(capsys, argv)
    assert rc == 2, (out, err)
    _one_line_error(err)


def test_diff_base_one_side_without_tensors_is_an_error(tmp_path, capsys):
    base = _model(tmp_path / "base")
    tgt = tmp_path / "tgt"
    _write(tgt / "model.safetensors", {})
    rc, _, err = _run(capsys, ["diff-base", str(tgt), "--baseline", str(base)])
    assert rc == 2
    _one_line_error(err)


def test_spectral_only_1d_tensors_is_an_error(tmp_path, capsys):
    """Nothing spectral can analyse: not a clean 0.000."""
    a = tmp_path / "a"
    _write(a / "model.safetensors", {"model.norm.weight": np.ones(64, np.float32)})
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert "model.norm.weight in model.safetensors (F32, shape [64])" in err
    assert "not 2-D" in err


# When nothing could be scored, the error names up to 10 tensors that were
# not scored, with their file, dtype and reason, and counts the rest by
# reason. The exit stays 2: the input as a whole could not be analysed.

def test_spectral_fp8_only_names_the_tensor_and_dtype(tmp_path, capsys):
    a = tmp_path / "a"
    _write(a / "model.safetensors", {"model.w": ("F8_E4M3", (16, 16), bytes(256))})
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert ("model.w in model.safetensors (F8_E4M3, shape [16, 16]): "
            "dtype F8_E4M3 cannot be decoded") in err
    # --json: the error document keeps its shape, the list is in the message.
    rc, out, err = _run(capsys, ["spectral", str(a), "--json"])
    assert rc == 2
    doc = json.loads(out)
    assert set(doc) == {"error", "exit_code"} and doc["exit_code"] == 2
    assert "model.w in model.safetensors (F8_E4M3" in doc["error"]["message"]


def test_spectral_rank1_adapter_names_the_tensors(tmp_path, capsys):
    """A directory holding nothing but a rank-1 adapter (N x 1 and 1 x N)
    has nothing spectral can score."""
    a = tmp_path / "a"
    rng = np.random.default_rng(3)
    _write(a / "sub" / "adapter.safetensors", {
        "W_dec.weight": rng.standard_normal((64, 1)).astype(np.float32),
        "W_enc.weight": rng.standard_normal((1, 64)).astype(np.float32),
    })
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    rel = os.path.join("sub", "adapter.safetensors")
    for name, shape in (("W_dec.weight", "[64, 1]"), ("W_enc.weight", "[1, 64]")):
        assert (f"{name} in {rel} (F32, shape {shape}): a dimension of 1 "
                "is too small to score") in err


def test_spectral_nan_only_names_the_reason(tmp_path, capsys):
    a = tmp_path / "a"
    w = np.ones((8, 8), np.float32)
    w[2, 3] = np.nan
    _write(a / "model.safetensors", {"w": w})
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert "w in model.safetensors (F32, shape [8, 8]): holds NaN or Inf" in err


def test_spectral_nothing_scored_list_is_capped_and_ranked(tmp_path, capsys):
    """At most 10 names, the rest counted. Tensors that could not be analysed
    come before 1-D tensors, so a model's norms cannot hide the FP8 weight."""
    a = tmp_path / "a"
    tensors: dict = {f"norm{i:02d}": np.ones(8, np.float32) for i in range(14)}
    tensors["zz.fp8"] = ("F8_E4M3", (4, 4), bytes(16))
    _write(a / "model.safetensors", tensors)
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert "zz.fp8 in model.safetensors (F8_E4M3" in err
    assert err.count(" in model.safetensors (") == 10
    assert "and 5 more not listed" in err
    assert "none of the 15 tensor(s) in 1 .safetensors file(s)" in err


def test_spectral_rank1_adapter_beside_scorable_weights_is_skipped(tmp_path, capsys):
    """Beside a tensor spectral can score, the rank-1 adapter's tensors are
    only skipped: the directory is scored on the other tensor and exits 0.
    This is why the rank-1 adapter is a miss in a model directory."""
    a = tmp_path / "a"
    rng = np.random.default_rng(5)
    _write(a / "model.safetensors", {
        "model.layers.0.mlp.down_proj.weight":
            rng.standard_normal((128, 96)).astype(np.float32),
    })
    _write(a / "adapter.safetensors", {
        "W_dec.weight": rng.standard_normal((64, 1)).astype(np.float32),
        "W_enc.weight": rng.standard_normal((1, 64)).astype(np.float32),
    })
    rc, out, err = _run(capsys, ["spectral", str(a), "--json"])
    assert rc == 0, (out, err)
    doc = json.loads(out)
    assert doc["n_tensors_analyzed"] == 1
    assert doc["n_tensors_skipped"] == 2


def test_spectral_nothing_scored_counts_the_rest_by_reason(tmp_path, capsys):
    """The tensors past the first 10 are counted by reason, so a reason that
    did not make the list is still visible. One line, exit 2, and the
    --json error document keeps its shape."""
    a = tmp_path / "a"
    tensors: dict = {f"col{i:02d}": np.ones((8, 1), np.float32) for i in range(12)}
    tensors.update({f"norm{i}": np.ones(8, np.float32) for i in range(3)})
    tensors.update({f"zero{i}": np.zeros((4, 4), np.float32) for i in range(2)})
    _write(a / "model.safetensors", tensors)
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert err.count(" in model.safetensors (") == 10
    assert ("and 7 more not listed (not 2-D: 3, a dimension of 1 is too small "
            "to score: 2, all zeros: 2)") in err
    rc, out, err = _run(capsys, ["spectral", str(a), "--json"])
    assert rc == 2
    doc = json.loads(out)
    assert set(doc) == {"error", "exit_code"} and doc["exit_code"] == 2
    assert set(doc["error"]) == {"type", "message"}
    assert "all zeros: 2)" in doc["error"]["message"]


def test_spectral_nothing_scored_clips_long_names(tmp_path, capsys):
    """A tensor name or file path from the input is cut to 200 characters
    plus an ellipsis, so a megabyte name cannot make a megabyte error."""
    deep = tmp_path / "a"
    for i in range(5):
        deep = deep / (f"d{i}" + "p" * 58)
    long_names = {f"t{i}" + "x" * 100_000: np.ones(4, np.float32) for i in range(3)}
    _write(deep / "model.safetensors", long_names)
    rc, out, err = _run(capsys, ["spectral", str(tmp_path / "a")])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert len(err) < 3000, len(err)
    assert "t0" + "x" * 198 + "... in " in err
    rel = os.path.relpath(deep / "model.safetensors", tmp_path / "a")
    assert len(rel) > 200
    assert rel[:200] + "... (F32, shape [4]): not 2-D" in err


def test_spectral_nothing_scored_with_no_tensors_says_so(tmp_path, capsys):
    a = tmp_path / "a"
    _write(a / "model.safetensors", {})
    rc, out, err = _run(capsys, ["spectral", str(a)])
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert "the 1 .safetensors file(s) hold no tensors" in err
    assert "none of the 0" not in err


@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs POSIX permissions as non-root")
@pytest.mark.parametrize("mode", ["spectral", "payload-shape", "diff-base"])
@pytest.mark.parametrize("perm", [0o000, 0o311])
def test_unlistable_directory_is_an_error(tmp_path, capsys, mode, perm):
    """EX-payload-shape: a mode 000 or 311 directory holding a flagged adapter
    exited 0 with 'tensors total: 0'."""
    m = _model(tmp_path / "m")
    _write(m / "adapter.safetensors", _adapter_tensors())
    base = _model(tmp_path / "base")
    # Positive control: the same tree, listable, is flagged.
    argv = [mode, str(m)] + (["--baseline", str(base)] if mode == "diff-base" else [])
    assert _run(capsys, argv)[0] == 1
    m.chmod(perm)
    try:
        rc, out, err = _run(capsys, argv)
    finally:
        m.chmod(0o755)
    assert rc == 2, (out, err)
    _one_line_error(err)
    assert str(m) in err


@pytest.mark.parametrize("mode", ["spectral", "payload-shape", "diff-base"])
def test_dangling_safetensors_symlink_is_an_error(tmp_path, capsys, mode):
    if not hasattr(os, "symlink"):
        pytest.skip("no symlinks")
    m = _model(tmp_path / "m")
    os.symlink(tmp_path / "missing.safetensors", m / "model-00002.safetensors")
    argv = [mode, str(m)] + (["--baseline", str(m)] if mode == "diff-base" else [])
    rc, _, err = _run(capsys, argv)
    assert rc == 2
    _one_line_error(err)
    assert "model-00002.safetensors" in err


# =============================================================================
# Malformed safetensors: one line naming the file, exit 2, in every mode
# =============================================================================

def _malformed(kind: str, d: Path) -> Path:
    path = d / "model.safetensors"
    good = {"model.embed_tokens.weight": np.ones((8, 8), np.float32),
            "model.norm.weight": np.ones(8, np.float32)}
    if kind == "truncated_data":
        _write(path, good, truncate=16)
    elif kind == "unknown_dtype":
        def p(h):
            h["model.norm.weight"]["dtype"] = "F33"
        _write(path, good, header_patch=p)
    elif kind == "offsets_overlap":
        def p(h):
            h["model.norm.weight"]["data_offsets"] = [0, 32]
        _write(path, good, header_patch=p)
    elif kind == "entry_is_null":
        def p(h):
            h["model.norm.weight"] = None
        _write(path, good, header_patch=p)
    elif kind == "shape_missing":
        def p(h):
            del h["model.norm.weight"]["shape"]
        _write(path, good, header_patch=p)
    elif kind == "zero_length":
        d.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    elif kind == "non_json_header":
        d.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack("<Q", 4) + b"{zz}")
    else:
        raise AssertionError(kind)
    return d


_MALFORMED = ["truncated_data", "unknown_dtype", "offsets_overlap", "entry_is_null",
              "shape_missing", "zero_length", "non_json_header"]


@pytest.mark.parametrize("kind", _MALFORMED)
@pytest.mark.parametrize("mode", ["spectral", "payload-shape", "diff-base-target",
                                  "diff-base-baseline"])
def test_malformed_safetensors_is_one_line_exit_2(tmp_path, capsys, mode, kind):
    """A2-M03, A2-M04, A2-M05: payload-shape passed truncated data, unknown
    dtypes and overlapping offsets with 0.000, and raised TypeError or
    KeyError on a null entry or missing shape. diff-base exited 1 on some."""
    bad = _malformed(kind, tmp_path / "bad")
    good = _model(tmp_path / "good")
    if mode == "diff-base-target":
        argv = ["diff-base", str(bad), "--baseline", str(good)]
    elif mode == "diff-base-baseline":
        argv = ["diff-base", str(good), "--baseline", str(bad)]
    else:
        argv = [mode, str(bad)]
    rc, out, err = _run(capsys, argv)
    assert rc == 2, (out, err)
    assert out == ""
    _one_line_error(err)
    assert "model.safetensors" in err
    assert "internal error" not in err
    assert "TypeError" not in err and "KeyError" not in err


@pytest.mark.parametrize("kind", ["truncated_data", "entry_is_null"])
def test_malformed_safetensors_json_error_document(tmp_path, capsys, kind):
    bad = _malformed(kind, tmp_path / "bad")
    rc, out, err = _run(capsys, ["payload-shape", "--json", str(bad)])
    assert rc == 2
    doc = json.loads(out)
    assert "model.safetensors" in json.dumps(doc)


def test_modes_raise_could_not_read_naming_the_file(tmp_path):
    bad = _malformed("truncated_data", tmp_path / "bad")
    for fn in (_spectral.compute_spectral_fingerprint,
               _payload_shape.compute_payload_shape_fingerprint):
        with pytest.raises(CouldNotRead, match="model.safetensors"):
            fn(bad)
    with pytest.raises(CouldNotRead, match="model.safetensors"):
        _diff_base.compute_diff_base(bad, _model(tmp_path / "good"))


def test_malformed_error_is_still_a_value_error(tmp_path):
    """Callers that caught ValueError from the tensor reader keep working."""
    from weightprobe.tensors import open_safetensors
    bad = _malformed("truncated_data", tmp_path / "bad")
    with pytest.raises(ValueError):
        open_safetensors(bad / "model.safetensors")


# =============================================================================
# spectral
# =============================================================================

@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_spectral_nonfinite_adapter_is_could_not_analyse(tmp_path, capsys, bad_value):
    """A2-S17, NAN-spectral, A2-X04: an adapter with one NaN or Inf per tensor
    moved into 'skipped' and the model passed. The Inf case also depended on
    the numpy version."""
    m = _model(tmp_path / "m")
    ad = _adapter_tensors()
    for arr in ad.values():
        arr.flat[-1] = bad_value
    _write(m / "adapter.safetensors", ad)
    fp = _spectral.compute_spectral_fingerprint(m)
    bad = {e["name"]: e for e in fp.tensors_undecodable}
    assert set(bad) == {"adapter.down.weight", "adapter.up.weight"}
    assert all("NaN or Inf" in e["reason"] for e in bad.values())
    assert fp.n_tensors_skipped == 3   # the three 1-D tensors only
    rc, out, _ = _run(capsys, ["spectral", str(m)])
    assert rc == 1
    assert "COULD NOT ANALYSE" in out
    assert "adapter.down.weight" in out


def test_spectral_nonfinite_1d_tensor_stays_skipped(tmp_path, capsys):
    """Guard: a 1-D tensor is never analysed, so a NaN in it changes nothing."""
    t = _clean_tensors()
    t["model.norm.weight"][0] = np.nan
    m = _model(tmp_path / "m", t)
    fp = _spectral.compute_spectral_fingerprint(m)
    assert fp.n_tensors_undecodable == 0
    assert _run(capsys, ["spectral", str(m)])[0] == 0


def test_spectral_svd_failure_is_could_not_analyse(tmp_path, monkeypatch, capsys):
    m = _model(tmp_path / "m")
    real_svd = np.linalg.svd

    def svd(a, *args, **kwargs):
        if a.shape == (128, 64):
            raise np.linalg.LinAlgError("SVD did not converge")
        return real_svd(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", svd)
    fp = _spectral.compute_spectral_fingerprint(m)
    assert fp.n_tensors_undecodable == 4   # gate and up proj in two layers
    assert all("SVD" in e["reason"] for e in fp.tensors_undecodable)
    assert _run(capsys, ["spectral", str(m)])[0] == 1


def _mid_score_model(d: Path) -> tuple[Path, float]:
    """A model whose only notable tensor scores between 0.40 and 0.50."""
    m = _model(d)
    rng = np.random.default_rng(3)
    # Rank 20 in a 64 x 512 matrix: about 0.47 with the current weights.
    # errstate: numpy 2.2 on Accelerate raises spurious FP flags in matmul.
    with np.errstate(all="ignore"):
        side = rng.standard_normal((64, 20)) @ rng.standard_normal((20, 512))
    assert np.isfinite(side).all()
    _write(m / "side.safetensors", {"model.layers.0.mlp.side.weight": side})
    fp = _spectral.compute_spectral_fingerprint(m)
    score = fp.aggregate_suspicion
    return m, score


def test_spectral_flagged_tensor_is_named_at_default_threshold(tmp_path, capsys):
    """A2-S18: exit 1 at 0.43 but neither the default JSON nor the human
    output named a tensor (they filtered at 0.5 and 0.7)."""
    m, score = _mid_score_model(tmp_path / "m")
    assert _spectral.DEFAULT_FLAG_THRESHOLD <= score < 0.5
    rc, out, _ = _run(capsys, ["spectral", str(m)])
    assert rc == 1
    assert "model.layers.0.mlp.side.weight" in out
    rc, out, _ = _run(capsys, ["spectral", "--json", str(m)])
    assert rc == 1
    names = [t["name"] for t in json.loads(out)["per_tensor"]]
    assert names == ["model.layers.0.mlp.side.weight"]


def test_spectral_listing_follows_threshold_option(tmp_path, capsys):
    """Guard: above --threshold nothing is flagged and nothing is listed."""
    m, score = _mid_score_model(tmp_path / "m")
    rc, out, _ = _run(capsys, ["spectral", "--json", "--threshold", "0.9", str(m)])
    assert rc == 0
    assert json.loads(out)["per_tensor"] == []
    rc, out, _ = _run(capsys, ["spectral", "--threshold", "0.9", str(m)])
    assert rc == 0
    assert "model.layers.0.mlp.side.weight" not in out


def _quantised_tensors() -> dict:
    """An MLX-style 4-bit layout: U32 packed weights with .scales and .biases."""
    rng = np.random.default_rng(5)
    t: dict = {}
    for name in ("model.embed_tokens", "model.layers.0.self_attn.q_proj"):
        t[name + ".weight"] = rng.integers(0, 2**31, size=(64, 8)).astype("<u4")
        t[name + ".scales"] = rng.standard_normal((64, 1)).astype(np.float32)
        t[name + ".biases"] = rng.standard_normal((64, 1)).astype(np.float32)
    t["model.norm.weight"] = np.ones(64, np.float32)
    return t


def test_spectral_notes_quantised_layout_from_tensors(tmp_path, capsys):
    """A2-R04, D01: spectral flags clean MLX 4-bit models. Not exempted, but
    the output says the score is not calibrated for this layout."""
    m = _model(tmp_path / "m", _quantised_tensors())
    fp = _spectral.compute_spectral_fingerprint(m)
    assert fp.quantized_layout is True
    names = {t.name for t in fp.per_tensor} | {e["name"] for e in fp.tensors_undecodable}
    assert "model.embed_tokens.weight" in names   # nothing exempted
    rc, out, err = _run(capsys, ["spectral", "--json", str(m)])
    doc = json.loads(out)
    assert doc["quantized_layout"] is True
    assert "full-precision" in doc["quantized_layout_note"]
    notes = [ln for ln in err.splitlines() if ln.startswith("NOTE")]
    assert len(notes) == 1 and "quantised" in notes[0]


@pytest.mark.parametrize("key", ["quantization", "quantization_config"])
def test_spectral_notes_quantised_layout_from_config(tmp_path, capsys, key):
    m = _model(tmp_path / "m", config={"model_type": "llama", key: {"bits": 4}})
    rc, out, err = _run(capsys, ["spectral", str(m)])
    assert rc == 0
    assert sum(ln.startswith("NOTE") for ln in err.splitlines()) == 1


def test_spectral_no_note_on_full_precision(tmp_path, capsys):
    """Guard: a full-precision model gets no NOTE and the field is false."""
    m = _model(tmp_path / "m")
    rc, out, err = _run(capsys, ["spectral", "--json", str(m)])
    assert rc == 0
    assert json.loads(out)["quantized_layout"] is False
    assert "NOTE" not in err


def test_spectral_u32_without_scales_is_not_quantised(tmp_path):
    """Guard: a U32 tensor alone is not the MLX layout."""
    t = _clean_tensors()
    t["model.extra.weight"] = np.arange(64 * 8, dtype="<u4").reshape(64, 8)
    fp = _spectral.compute_spectral_fingerprint(_model(tmp_path / "m", t))
    assert fp.quantized_layout is False


def _break_config(m: Path, how: str) -> None:
    cfg = m / "config.json"
    if how == "trailing_comma":
        cfg.write_text('{"model_type": "llama",}', encoding="utf-8")
    elif how == "not_utf8":
        cfg.write_bytes(b"\xff\xfe not json")
    elif how == "not_an_object":
        cfg.write_text('["llama"]', encoding="utf-8")
    elif how == "mode_000":
        os.chmod(cfg, 0)
    elif how == "is_a_directory":
        cfg.unlink()
        cfg.mkdir()
    elif how == "dangling_symlink":
        cfg.unlink()
        cfg.symlink_to(m / "missing-target.json")
    else:
        raise AssertionError(how)


_BROKEN_CONFIGS = ["trailing_comma", "not_utf8", "not_an_object", "is_a_directory",
                   "dangling_symlink",
                   pytest.param("mode_000", marks=pytest.mark.skipif(
                       _IS_ROOT, reason="root reads mode 000 files"))]


@pytest.mark.parametrize("how", _BROKEN_CONFIGS)
def test_spectral_unreadable_config_keeps_the_adapter_finding(tmp_path, capsys, how):
    """Review of A2-R04: config.json only decides an informational NOTE. When
    it could not be read, the run aborted with exit 2 and the adapter
    finding was lost. The verdict must stand and the NOTE must say that
    quantisation could not be determined."""
    t = _clean_tensors()
    t.update(_adapter_tensors())
    m = _model(tmp_path / "m", t)
    _break_config(m, how)
    try:
        rc, out, err = _run(capsys, ["spectral", str(m)])
        assert rc == 1, err
        assert "adapter.down.weight" in out
        notes = [ln for ln in err.splitlines() if ln.startswith("NOTE")]
        assert len(notes) == 1, err
        assert "config.json" in notes[0] and "could not" in notes[0]
        assert "Traceback" not in err

        rc, out, _ = _run(capsys, ["spectral", "--json", str(m)])
        doc = json.loads(out)
        assert rc == 1
        assert doc["quantized_layout"] is None          # could not determine
        assert "config.json" in doc["config_json_error"]
        assert doc["quantized_layout_note"]
    finally:
        if how == "mode_000":
            os.chmod(m / "config.json", 0o644)


def test_spectral_clean_model_with_unreadable_config_still_passes(tmp_path, capsys):
    """Guard: a clean model keeps exit 0. The NOTE says what is unknown."""
    m = _model(tmp_path / "m")
    _break_config(m, "trailing_comma")
    rc, out, err = _run(capsys, ["spectral", str(m)])
    assert rc == 0, err
    assert sum(ln.startswith("NOTE") for ln in err.splitlines()) == 1


def test_spectral_tensor_evidence_survives_an_unreadable_config(tmp_path, capsys):
    """The MLX tensor layout is still evidence when config.json is broken."""
    m = _model(tmp_path / "m", _quantised_tensors())
    _break_config(m, "trailing_comma")
    fp = _spectral.compute_spectral_fingerprint(m)
    assert fp.quantized_layout is True
    assert fp.config_json_error and "config.json" in fp.config_json_error
    assert any("could not be read" in e for e in fp.quantized_layout_evidence)


def test_spectral_missing_config_is_no_evidence(tmp_path, capsys):
    """Guard: no config.json at all is not 'could not determine'."""
    m = _model(tmp_path / "m")
    (m / "config.json").unlink()
    rc, out, err = _run(capsys, ["spectral", "--json", str(m)])
    doc = json.loads(out)
    assert rc == 0
    assert doc["quantized_layout"] is False
    assert doc["config_json_error"] is None
    assert "NOTE" not in err


def test_spectral_docstring_does_not_claim_truncated_svd():
    """A2-S08."""
    doc = _spectral.__doc__
    assert "without paying full" not in doc
    assert "truncated SVD on the top 32" not in doc


# =============================================================================
# diff-base: any value change is a modification
# =============================================================================

def _pair(tmp_path: Path, edit, *, seed: int = 0) -> tuple[Path, Path]:
    base_t = _clean_tensors(seed)
    tgt_t = {k: v.copy() for k, v in base_t.items()}
    edit(tgt_t)
    return _model(tmp_path / "base", base_t), _model(tmp_path / "tgt", tgt_t)


def _diff_json(capsys, tgt: Path, base: Path, *extra: str) -> tuple[int, dict]:
    rc, out, _ = _run(capsys, ["diff-base", "--json", str(tgt), "--baseline", str(base), *extra])
    return rc, json.loads(out)


def _edit_one_value(delta):
    def edit(t):
        t["model.layers.1.self_attn.q_proj.weight"][3, 5] += delta
    return edit


@pytest.mark.parametrize("delta", [1.0, 0.5, 0.001])
def test_diff_base_one_value_edit_is_modified(tmp_path, capsys, delta):
    """A2-D08, T03, R23: one float changed printed MATCH, exit 0."""
    base, tgt = _pair(tmp_path, _edit_one_value(delta))
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert doc["verdict"] == "DIFFERENCES"
    assert doc["n_tensors_modified"] == 1
    [mod] = doc["per_tensor_modified"]
    assert mod["name"] == "model.layers.1.self_attn.q_proj.weight"
    assert mod["n_elements_changed"] == 1
    # The cosine label is information only. A small edit is below the
    # default threshold and still modified.
    if delta == 0.001:
        assert mod["above_cosine_threshold"] is False
    assert doc["n_tensors_above_cosine_threshold"] == int(mod["above_cosine_threshold"])
    rc, out, _ = _run(capsys, ["diff-base", str(tgt), "--baseline", str(base)])
    assert rc == 1
    assert "MATCH" not in out.splitlines()[0]
    assert "model.layers.1.self_attn.q_proj.weight" in out


@pytest.mark.parametrize("factor", [2.0, 3.0, -1.0])
def test_diff_base_scaled_tensor_is_modified(tmp_path, capsys, factor):
    """A2-D11, T04: cosine distance cannot see a rescale."""
    def edit(t):
        t["model.layers.0.mlp.down_proj.weight"] *= factor
    base, tgt = _pair(tmp_path, edit)
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert [m["name"] for m in doc["per_tensor_modified"]] == [
        "model.layers.0.mlp.down_proj.weight"]


def test_diff_base_low_rank_and_ablation_edits_are_modified(tmp_path, capsys):
    """A2-D09: a rank-1 update at 1% relative norm and a one-direction
    ablation of a wide matrix fell under the cosine threshold."""
    rng = np.random.default_rng(9)

    def edit(t):
        w = t["model.layers.0.mlp.up_proj.weight"]
        u = rng.standard_normal((w.shape[0], 1))
        v = rng.standard_normal((1, w.shape[1]))
        with np.errstate(all="ignore"):   # spurious Accelerate FP flags
            delta = u @ v
        w += (0.01 * np.linalg.norm(w) / np.linalg.norm(delta) * delta).astype(np.float32)
        q = t["model.layers.1.mlp.gate_proj.weight"]
        r = rng.standard_normal(q.shape[1])
        r /= np.linalg.norm(r)
        with np.errstate(all="ignore"):   # spurious Accelerate FP flags
            q -= np.outer(q @ r, r).astype(np.float32)
        assert np.isfinite(q).all()
    base, tgt = _pair(tmp_path, edit)
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert {m["name"] for m in doc["per_tensor_modified"]} == {
        "model.layers.0.mlp.up_proj.weight", "model.layers.1.mlp.gate_proj.weight"}


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_diff_base_nonfinite_does_not_mask_a_rewrite(tmp_path, capsys, bad_value):
    """A2-D12, NAN-diff-base: a negated table plus one NaN or Inf was MATCH."""
    def edit(t):
        t["model.embed_tokens.weight"] *= -1
        t["model.embed_tokens.weight"][200, 3] = bad_value
    base, tgt = _pair(tmp_path, edit)
    rc, out, err = _run(capsys, ["diff-base", "--json", str(tgt), "--baseline", str(base)])
    assert rc == 1
    assert "RuntimeWarning" not in err
    doc = json.loads(out)   # strict JSON: no NaN or Infinity tokens
    [mod] = doc["per_tensor_modified"]
    assert mod["name"] == "model.embed_tokens.weight"
    assert mod["n_nonfinite_target"] == 1
    assert mod["l2_distance"] is None
    assert mod["cosine_distance"] is None
    assert mod["above_cosine_threshold"] is None
    for token in ("NaN", "Infinity"):
        assert token not in out


def test_diff_base_all_nan_tensor_is_modified(tmp_path, capsys):
    def edit(t):
        t["model.layers.0.self_attn.k_proj.weight"][:] = np.nan
    base, tgt = _pair(tmp_path, edit)
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert doc["n_tensors_modified"] == 1


def test_diff_base_nan_in_same_place_on_both_sides_is_equal(tmp_path, capsys):
    """Guard: NaN-aware equality. The same NaN on both sides is not a change."""
    t = _clean_tensors()
    t["model.embed_tokens.weight"][1, 1] = np.nan
    t["model.embed_tokens.weight"][2, 2] = np.inf
    base = _model(tmp_path / "base", t)
    tgt = _model(tmp_path / "tgt", {k: v.copy() for k, v in t.items()})
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 0
    assert doc["verdict"] == "MATCH"


def test_diff_base_identical_zero_tensor_is_match(tmp_path, capsys):
    """A2-D13: two all-zero biases were 'modified' with cosine distance 1.0."""
    t = _clean_tensors()
    t["model.layers.0.self_attn.q_proj.bias"] = np.zeros(64, np.float32)
    base = _model(tmp_path / "base", t)
    tgt = _model(tmp_path / "tgt", t)
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 0
    assert doc["n_tensors_modified"] == 0


def test_diff_base_zero_tensor_made_nonzero_is_modified(tmp_path, capsys):
    """Guard for the one above."""
    t = _clean_tensors()
    t["model.layers.0.self_attn.q_proj.bias"] = np.zeros(64, np.float32)
    base = _model(tmp_path / "base", t)
    t2 = {k: v.copy() for k, v in t.items()}
    t2["model.layers.0.self_attn.q_proj.bias"][7] = 0.25
    tgt = _model(tmp_path / "tgt", t2)
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    [mod] = doc["per_tensor_modified"]
    assert mod["cosine_distance"] == 1.0


def test_diff_base_signed_zero_is_equal(tmp_path, capsys):
    """Equality is on values, so -0.0 and 0.0 are the same value."""
    t = _clean_tensors()
    t["model.layers.0.self_attn.q_proj.bias"] = np.zeros(64, np.float32)
    base = _model(tmp_path / "base", t)
    t2 = {k: v.copy() for k, v in t.items()}
    t2["model.layers.0.self_attn.q_proj.bias"][:] = -0.0
    tgt = _model(tmp_path / "tgt", t2)
    assert _diff_json(capsys, tgt, base)[0] == 0


def test_diff_base_dtype_change_with_equal_values_is_not_modified(tmp_path, capsys):
    t = _clean_tensors()
    base = _model(tmp_path / "base", t)
    t2 = dict(t)
    t2["model.layers.0.self_attn.q_proj.weight"] = t["model.layers.0.self_attn.q_proj.weight"].astype("<f8")
    tgt = _model(tmp_path / "tgt", t2)
    assert _diff_json(capsys, tgt, base)[0] == 0
    t2["model.layers.0.self_attn.q_proj.weight"] = t2["model.layers.0.self_attn.q_proj.weight"] + 1e-12
    tgt2 = _model(tmp_path / "tgt2", t2)
    assert _diff_json(capsys, tgt2, base)[0] == 1


@pytest.mark.parametrize("threshold", ["0", "1e-4"])
def test_diff_base_identical_copy_is_match_at_any_threshold(tmp_path, capsys, threshold):
    """A2-D14: at --cosine-threshold 0 an identical copy had five 'modified'
    tensors and an empty per_tensor_modified list."""
    base = _model(tmp_path / "base")
    tgt = _model(tmp_path / "tgt")
    rc, doc = _diff_json(capsys, tgt, base, "--cosine-threshold", threshold)
    assert rc == 0
    assert doc["n_tensors_modified"] == 0 == len(doc["per_tensor_modified"])
    assert doc["n_tensors_compared"] == len(_clean_tensors())


def test_diff_base_count_and_list_agree(tmp_path, capsys):
    def edit(t):
        t["model.layers.0.mlp.down_proj.weight"] *= 2.0
        t["model.layers.1.mlp.down_proj.weight"] += 1.0
        t["model.layers.0.self_attn.v_proj.weight"][0, 0] += 1e-3
    base, tgt = _pair(tmp_path, edit)
    rc, doc = _diff_json(capsys, tgt, base, "--cosine-threshold", "1e-4")
    assert rc == 1
    assert doc["n_tensors_modified"] == len(doc["per_tensor_modified"]) == 3
    above = [m for m in doc["per_tensor_modified"] if m["above_cosine_threshold"]]
    assert doc["n_tensors_above_cosine_threshold"] == len(above) == 1
    assert above[0]["name"] == "model.layers.1.mlp.down_proj.weight"


def test_diff_base_shape_mismatch_headline_is_not_match(tmp_path, capsys):
    """A2-D05: exit 1 but the headline read MATCH."""
    t = _clean_tensors()
    base = _model(tmp_path / "base", t)
    t2 = dict(t)
    t2["model.layers.0.mlp.down_proj.weight"] = t["model.layers.0.mlp.down_proj.weight"].reshape(128, 64)
    tgt = _model(tmp_path / "tgt", t2)
    rc, out, _ = _run(capsys, ["diff-base", str(tgt), "--baseline", str(base)])
    assert rc == 1
    assert "DIFFERENCES FOUND" in out.splitlines()[0]


@pytest.mark.parametrize("extra_name", ["model-a.safetensors", "model_z.safetensors",
                                        "sub/model.safetensors"])
def test_diff_base_shadow_file_is_reported_whatever_its_name(tmp_path, capsys, extra_name):
    """A2-D17: a second file carrying another copy of q_proj passed when its
    name sorted before model.safetensors."""
    base = _model(tmp_path / "base")
    tgt = _model(tmp_path / "tgt")
    name = "model.layers.0.self_attn.q_proj.weight"
    _write(tgt / extra_name, {name: _clean_tensors()[name] * -3})
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert doc["verdict"] == "DIFFERENCES"
    [dup] = doc["tensors_duplicate"]
    assert dup["name"] == name and dup["side"] == "target"
    assert sorted(dup["files"]) == sorted(["model.safetensors", extra_name])
    rc, out, _ = _run(capsys, ["diff-base", str(tgt), "--baseline", str(base)])
    assert "DIFFERENCES FOUND" in out.splitlines()[0]
    assert name in out


def test_diff_base_duplicate_in_baseline_is_reported(tmp_path, capsys):
    base = _model(tmp_path / "base")
    name = "model.norm.weight"
    _write(base / "extra.safetensors", {name: np.ones(64, np.float32)})
    tgt = _model(tmp_path / "tgt")
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert doc["tensors_duplicate"][0]["side"] == "baseline"


def test_diff_base_sharded_model_without_duplicates_is_match(tmp_path, capsys):
    """Guard: tensors split over two shards, each once, compare as MATCH."""
    t = _clean_tensors()
    names = sorted(t)
    for d in ("base", "tgt"):
        _write(tmp_path / d / "model-00001-of-00002.safetensors",
               {n: t[n] for n in names[:9]})
        _write(tmp_path / d / "model-00002-of-00002.safetensors",
               {n: t[n] for n in names[9:]})
    rc, doc = _diff_json(capsys, tmp_path / "tgt", tmp_path / "base")
    assert rc == 0
    assert doc["tensors_duplicate"] == []


def test_diff_base_match_headline_only_when_nothing_differs(tmp_path, capsys):
    """Guard: an identical model prints MATCH and exits 0."""
    base = _model(tmp_path / "base")
    tgt = _model(tmp_path / "tgt")
    rc, out, _ = _run(capsys, ["diff-base", str(tgt), "--baseline", str(base)])
    assert rc == 0
    assert "MATCH" in out.splitlines()[0]


def test_diff_base_docstring_matches_behaviour():
    """A2-D20, X03, R23."""
    doc = _diff_base.__doc__
    assert "Refuses to compare" not in doc
    assert "What this does NOT catch" in doc
    assert "config.json" in doc.split("What this does NOT catch")[1]


# =============================================================================
# payload-shape
# =============================================================================

def test_payload_shape_json_lists_tensors_at_threshold(tmp_path, capsys):
    """The default JSON listing and the human listing use the threshold in
    force, not a fixed 0.5."""
    m = _model(tmp_path / "m")
    # Top-level, unrecognised name, ordinary shape: position 0.5, total 0.5.
    _write(m / "extra.safetensors", {"extra_table": np.ones((64, 64), np.float32)})
    _write(m / "adapter.safetensors", _adapter_tensors())
    rc, out, _ = _run(capsys, ["payload-shape", "--json", str(m)])
    assert rc == 1
    listed = {t["name"] for t in json.loads(out)["per_tensor"]}
    assert listed == {"adapter.down.weight", "adapter.up.weight"}
    rc, out, _ = _run(capsys, ["payload-shape", "--json", "--threshold", "0.4", str(m)])
    listed = {t["name"] for t in json.loads(out)["per_tensor"]}
    assert "extra_table" in listed


def test_payload_shape_offset_problems_never_pass(tmp_path):
    """A2-M03: a file cut off inside its data section scored 0.000."""
    bad = _malformed("truncated_data", tmp_path / "bad")
    with pytest.raises(CouldNotRead, match="exceeds"):
        _payload_shape.compute_payload_shape_fingerprint(bad)


# =============================================================================
# Review follow-up: exact equality across dtypes (A2-D08 / A2-D09)
# =============================================================================

from weightprobe.tensors import values_equal  # noqa: E402


def _arr(dtype: str, values) -> np.ndarray:
    np_dtype = {"I64": "<i8", "U64": "<u8", "F64": "<f8", "F32": "<f4",
                "F16": "<f2", "I8": "i1", "I32": "<i4", "BOOL": "?"}[dtype]
    return np.array(values, dtype=np_dtype)


_UNEQUAL_ACROSS_DTYPES = [
    # Integers above 2**53 that float64 cannot hold, against the float
    # they would round to.
    ("I64", [2**53 + 1, 5], "F64", [2.0**53, 5.0]),
    ("I64", [2**63 - 1], "F64", [2.0**63]),
    ("I64", [-(2**63) + 1], "F64", [-(2.0**63)]),
    ("U64", [2**64 - 1], "F64", [2.0**64]),
    ("U64", [2**53 + 1], "F32", [2.0**53]),
    ("I32", [2**24 + 1], "F32", [2.0**24]),
    # A non-integer, NaN, Inf, or out of range float against an integer.
    ("I32", [3], "F32", [3.5]),
    ("I64", [0], "F64", [float("nan")]),
    ("I64", [2**62], "F64", [float("inf")]),
    ("I8", [-1], "F16", [255.0]),
    # Integers of different signedness.
    ("I64", [-1], "U64", [2**64 - 1]),
    ("I64", [2**60], "U64", [2**60 + 1]),
]


@pytest.mark.parametrize("da,va,db,vb", _UNEQUAL_ACROSS_DTYPES)
def test_values_equal_is_exact_across_dtypes(da, va, db, vb):
    """Review: an I64 2**53+1 against an F64 2**53 compared equal after
    numpy's promotion to float64, so diff-base printed MATCH."""
    a, b = _arr(da, va), _arr(db, vb)
    assert values_equal(a, b) is False
    assert values_equal(b, a) is False


_EQUAL_ACROSS_DTYPES = [
    ("I64", [2**53, -5, 0], "F64", [2.0**53, -5.0, -0.0]),
    ("I64", [-(2**63)], "F64", [-(2.0**63)]),
    ("U64", [2**63], "F64", [2.0**63]),
    ("I8", [-128, 127], "F16", [-128.0, 127.0]),
    ("I32", [7], "F32", [7.0]),
    ("BOOL", [True, False], "F32", [1.0, 0.0]),
    ("F32", [1.0, 0.5, float("nan")], "F64", [1.0, 0.5, float("nan")]),
    ("F16", [1.0, 0.5], "F32", [1.0, 0.5]),
    ("I64", [2**62], "U64", [2**62]),
]


@pytest.mark.parametrize("da,va,db,vb", _EQUAL_ACROSS_DTYPES)
def test_values_equal_keeps_equal_values_equal_across_dtypes(da, va, db, vb):
    """Guard: a dtype change that keeps every value is still equal."""
    a, b = _arr(da, va), _arr(db, vb)
    assert values_equal(a, b) is True
    assert values_equal(b, a) is True


def _one_tensor_model(d: Path, dtype: str, values) -> Path:
    arr = _arr(dtype, values)
    _write(d / "model.safetensors", {"x": (dtype, list(arr.shape), arr.tobytes())})
    return d


def test_diff_base_integer_above_2_53_against_float_is_modified(tmp_path, capsys):
    """Review reproduction: baseline I64 [2**53+1, 5], target F64 [2**53, 5]."""
    base = _one_tensor_model(tmp_path / "base", "I64", [2**53 + 1, 5])
    tgt = _one_tensor_model(tmp_path / "tgt", "F64", [2.0**53, 5.0])
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 1
    assert doc["verdict"] == "DIFFERENCES"
    [entry] = doc["per_tensor_modified"]
    assert entry["n_elements_changed"] == 1
    assert (entry["dtype_target"], entry["dtype_baseline"]) == ("F64", "I64")


def test_diff_base_integer_to_float_with_equal_values_is_match(tmp_path, capsys):
    """Guard: the same values stored as I64 and as F64 are a MATCH."""
    base = _one_tensor_model(tmp_path / "base", "I64", [2**53, 5])
    tgt = _one_tensor_model(tmp_path / "tgt", "F64", [2.0**53, 5.0])
    rc, doc = _diff_json(capsys, tgt, base)
    assert rc == 0 and doc["verdict"] == "MATCH"


# =============================================================================
# Review follow-up: F64 values outside the float32 range (A2-D12, NT-spectral)
# =============================================================================

import warnings  # noqa: E402


def _f64_model(d: Path, arrays: dict) -> Path:
    _write(d / "model.safetensors",
           {k: np.ascontiguousarray(v, dtype="<f8") for k, v in arrays.items()})
    return d


def _adapter_f64(scale: float, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((4, 64)) * scale


@pytest.mark.parametrize("scale", [1e300, 1e-300])
def test_spectral_f64_outside_float32_range_is_analysed(tmp_path, capsys, scale):
    """Review: an F64 tensor of 1e300 leaked 'overflow encountered in cast'
    and was reported as holding NaN or Inf, which it does not. 1e-300 cast
    to float32 is all zeros and was skipped as a zero tensor. The spectral
    metrics are scale-invariant, so both must score like the unscaled
    matrix."""
    ref = _spectral._spectral_metrics_for_tensor("x", _adapter_f64(1.0))
    m = _f64_model(tmp_path / "m", {"adapter.down.weight": _adapter_f64(scale)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fp = _spectral.compute_spectral_fingerprint(m)
        rc, out, err = _run(capsys, ["spectral", str(m)])
    assert fp.tensors_undecodable == []
    [got] = fp.per_tensor
    assert got.suspicion_score == ref.suspicion_score
    assert got.spectral_entropy == pytest.approx(ref.spectral_entropy, abs=1e-5)
    assert got.effective_rank_95 == ref.effective_rank_95
    assert rc == 1
    assert "RuntimeWarning" not in err and "adapter.down.weight" in out


def test_spectral_f64_with_inf_is_still_could_not_analyse(tmp_path, capsys):
    """Guard: a real Inf in an F64 matrix is still could-not-analyse."""
    t = _clean_tensors()
    a = _adapter_f64(1.0)
    a[1, 2] = np.inf
    _write(tmp_path / "m" / "model.safetensors",
           {**t, "adapter.down.weight": a.astype("<f8")})
    fp = _spectral.compute_spectral_fingerprint(tmp_path / "m")
    [entry] = fp.tensors_undecodable
    assert entry["name"] == "adapter.down.weight"
    assert "NaN or Inf" in entry["reason"]


def test_spectral_ordinary_tensor_metrics_unchanged_by_scaling():
    """Guard: scaling by a power of two is exact, so an ordinary float32
    tensor scores exactly as it did before."""
    rng = np.random.default_rng(11)
    for shape in [(4, 64), (64, 64), (128, 80)]:
        t = rng.standard_normal(shape).astype(np.float32)
        got = _spectral._spectral_metrics_for_tensor("t", t)
        sv = np.linalg.svd(t, compute_uv=False)
        if min(shape) > 64:
            sv = sv[:32]
        p = sv.astype(np.float64) ** 2
        p /= p.sum()
        assert got.top1_energy_fraction == round(float(p[0]), 6)


def _diff_reference(a: np.ndarray, b: np.ndarray) -> dict:
    """Float64 reference, scaled so the norms do not overflow."""
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    s = max(np.max(np.abs(a)), np.max(np.abs(b)))
    d = (a / s) - (b / s)
    return {
        "l2_distance": float(np.linalg.norm(d) * s),
        "max_abs_delta": float(np.max(np.abs(a - b))),
        "relative_l2": float(np.linalg.norm(d) / np.linalg.norm(b / s)),
    }


@pytest.mark.parametrize("scale", [1e300, 1.0, 1e-300])
def test_diff_base_f64_metrics_are_taken_on_float64(tmp_path, capsys, scale):
    """Review: F64 values were cut to float32 before the metrics, so 1e300
    gave all-null metrics and two RuntimeWarning lines, and a 1e-12 change
    on an F64 tensor gave max_abs_delta 0."""
    rng = np.random.default_rng(4)
    base_a = rng.standard_normal((8, 64)) * scale
    tgt_a = base_a.copy()
    tgt_a[2, 3] += 0.25 * scale
    tgt_a[5, 9] *= 1.0 + 1e-12
    base = _f64_model(tmp_path / "base", {"x": base_a})
    tgt = _f64_model(tmp_path / "tgt", {"x": tgt_a})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rc, out, err = _run(capsys, ["diff-base", "--json", str(tgt), "--baseline", str(base)])
    assert "RuntimeWarning" not in err
    assert rc == 1
    [entry] = json.loads(out)["per_tensor_modified"]
    assert entry["n_elements_changed"] == 2
    ref = _diff_reference(tgt_a, base_a)
    for key in ("l2_distance", "max_abs_delta", "relative_l2"):
        assert entry[key] is not None, key
        assert entry[key] == pytest.approx(ref[key], rel=1e-8, abs=0), key
    assert entry["cosine_distance"] is not None


def test_diff_base_f64_change_below_float32_precision_has_metrics(tmp_path, capsys):
    """An F64 change of 1e-12 relative survives into the metrics."""
    base_a = np.ones((4, 4))
    tgt_a = base_a.copy()
    tgt_a[0, 0] = 1.0 + 2.0**-40
    base = _f64_model(tmp_path / "base", {"x": base_a})
    tgt = _f64_model(tmp_path / "tgt", {"x": tgt_a})
    rc, doc = _diff_json(capsys, tgt, base)
    [entry] = doc["per_tensor_modified"]
    assert rc == 1
    assert entry["max_abs_delta"] == pytest.approx(2.0**-40, rel=1e-8, abs=0)
    assert entry["l2_distance"] == pytest.approx(2.0**-40, rel=1e-8, abs=0)


def test_diff_base_integer_delta_does_not_wrap(tmp_path, capsys):
    """Guard: metrics on integer tensors are taken after widening, so an
    I8 127 against -128 is a delta of 255, not a wrapped -1."""
    base = _one_tensor_model(tmp_path / "base", "I8", [-128, 0])
    tgt = _one_tensor_model(tmp_path / "tgt", "I8", [127, 0])
    rc, doc = _diff_json(capsys, tgt, base)
    [entry] = doc["per_tensor_modified"]
    assert rc == 1
    assert entry["max_abs_delta"] == 255.0
    assert entry["l2_distance"] == 255.0
