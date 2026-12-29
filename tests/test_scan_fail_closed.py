"""`scan` never reports the bare model in place of one it could not measure,
and its --json output is one strict JSON document.

QA failures pinned here (0.5.0):

* SC15: a directory with adapter.safetensors and no meta file scanned as the
  bare model, 0.000 and exit 0, with no word about the adapter.
* SC16: a meta with target_layer=99 or -1 printed "applying at
  target_layer=99" and then reported the unmodified model, exit 0.
* SC07, H04, JSON-scan: "[scan] ..." progress lines on stdout before the
  JSON document.
* SC19: NaN metrics written as bare NaN tokens.
* SC11: --threshold 0.0001 printed as "0.00", and absent from --json.
* SC20: "insertion layer: L=N" printed for a scan that passed.
* SC23: MaskConstructionUnavailable must be a one-line exit-2 error.

No mlx is needed: the forward pass is replaced by tests/_runtime_fakes.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# A helper module beside this file. pytest's default import mode puts this
# directory on sys.path, so no test file changes sys.path itself.
import _runtime_fakes as fakes  # noqa: E402

from weightprobe import cli  # noqa: E402
from weightprobe import scan as scan_mod  # noqa: E402
from weightprobe.errors import CouldNotRead, WeightprobeError  # noqa: E402

PROMPTS = ("p one", "p two", "p three")
_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("WEIGHTPROBE_DEBUG", raising=False)


@pytest.fixture
def rt(monkeypatch):
    return fakes.install(monkeypatch)


def _pair(rt, tmp_path, **target_kw):
    target = rt.add_model(tmp_path / "target", **target_kw)
    baseline = rt.add_model(tmp_path / "baseline")
    return target, baseline


def _strict_json(text: str):
    def reject(token):
        raise ValueError(f"non-standard JSON token {token}")
    return json.loads(text, parse_constant=reject)


# ---------------------------------------------------------------------------
# Adapter files scan will not apply (SC15, SC16)
# ---------------------------------------------------------------------------

def test_instrument_applies_an_adapter_it_can(rt, tmp_path):
    # Positive control first: with a usable meta the adapter IS applied and
    # the scan flags. Without this, a refusal test proves nothing.
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    fakes.write_meta(target, target_layer=1)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert fp.aggregate_suspicion >= scan_mod.DEFAULT_FLAG_THRESHOLD
    applied = [c for c in rt.captures if c["adapter"]]
    assert len(applied) == len(PROMPTS) and {c["layer"] for c in applied} == {1}


def test_adapter_without_meta_is_an_error(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    with pytest.raises(WeightprobeError, match="adapter.safetensors but no adapter meta"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert rt.loads == [], "the refusal must come before any model is loaded"


def test_peft_style_adapter_with_adapter_config_only_is_an_error(rt, tmp_path):
    # The QA input: adapter.safetensors + adapter_config.json, no scan meta.
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    (target / "adapter_config.json").write_text(json.dumps({"r": 4}))
    with pytest.raises(WeightprobeError, match="no adapter meta"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


@pytest.mark.parametrize("name", ["adapters.safetensors", "adapter_model.bin"])
def test_adapter_format_scan_cannot_apply_is_an_error(rt, tmp_path, name):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target, name)
    fakes.write_meta(target)
    with pytest.raises(WeightprobeError, match="cannot apply"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_second_adapter_file_is_an_error(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target, "adapter.safetensors")
    fakes.write_adapter(target, "adapter_model.safetensors")
    fakes.write_meta(target)
    with pytest.raises(WeightprobeError, match="more than one adapter file"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_adapter_name_in_another_case_is_still_seen(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target, "Adapter.SafeTensors")
    with pytest.raises(WeightprobeError, match="no adapter meta"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


@pytest.mark.parametrize("layer", [99, 4, -1])
def test_target_layer_outside_the_model_is_an_error(rt, tmp_path, layer):
    target, baseline = _pair(rt, tmp_path, n_layers=4)
    fakes.write_adapter(target)
    fakes.write_meta(target, target_layer=layer)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    with pytest.raises(WeightprobeError) as ei:
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    msg = str(ei.value)
    assert f"target_layer={layer}" in msg and "4 layers" in msg and "0..3" in msg


def test_last_layer_is_in_range(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path, n_layers=4)
    fakes.write_adapter(target)
    fakes.write_meta(target, target_layer=3)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert fp.aggregate_suspicion > 0


@pytest.mark.parametrize("meta, needle", [
    ('{"target_layer": 0, "bottleneck": 4,', "not valid JSON"),
    ('{"bottleneck": 4, "hidden_size": 8}', "missing field 'target_layer'"),
    ('{"target_layer": "1", "bottleneck": 4, "hidden_size": 8}', "must be an integer"),
    ('{"target_layer": true, "bottleneck": 4, "hidden_size": 8}', "must be an integer"),
    ('[1, 2]', "not a JSON object"),
])
def test_unusable_meta_is_could_not_read_naming_the_file(rt, tmp_path, meta, needle):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    (target / "safety_circuit_meta.json").write_text(meta)
    with pytest.raises(CouldNotRead) as ei:
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert needle in str(ei.value)
    assert "safety_circuit_meta.json" in str(ei.value)


def test_adapter_without_the_three_tensors_is_could_not_read(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    fakes.write_meta(target, target_layer=0)
    rt.adapter_tensors = {"lora_A": "x"}
    with pytest.raises(CouldNotRead, match="missing tensor.*W_enc.weight"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_meta_without_an_adapter_scans_the_model(rt, tmp_path):
    # Guard: a meta file alone is not an adapter, and the model is scanned.
    target, baseline = _pair(rt, tmp_path)
    fakes.write_meta(target)
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert fp.aggregate_suspicion == 0.0
    assert not any(c["adapter"] for c in rt.captures)


def test_adapter_in_the_baseline_without_meta_is_an_error_too(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(baseline)
    with pytest.raises(WeightprobeError, match="no adapter meta"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert rt.loads == []


def test_cli_refusal_is_one_line_exit_2(rt, tmp_path, capsys):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    rc = cli.main(["scan", str(target), "--baseline", str(baseline)])
    out, err = capsys.readouterr()
    assert rc == 2
    assert out == ""
    assert err.startswith("weightprobe scan: error: ")
    assert err.count("\n") == 1 and "Traceback" not in err


# ---------------------------------------------------------------------------
# Directories that cannot be read, and models that cannot be loaded
# ---------------------------------------------------------------------------

def test_missing_target_is_could_not_read(rt, tmp_path):
    baseline = rt.add_model(tmp_path / "baseline")
    with pytest.raises(CouldNotRead, match="no such directory"):
        scan_mod.compute_scan_fingerprint(tmp_path / "nope", baseline, probe_prompts=PROMPTS)


def test_file_as_baseline_is_could_not_read(rt, tmp_path):
    target = rt.add_model(tmp_path / "target")
    f = tmp_path / "f.txt"
    f.write_text("x")
    with pytest.raises(CouldNotRead, match="not a directory"):
        scan_mod.compute_scan_fingerprint(target, f, probe_prompts=PROMPTS)
    assert rt.loads == [], "a bad baseline must be reported before the target is probed"


@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs POSIX permissions, not root")
def test_unlistable_target_is_could_not_read(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    target.chmod(0o311)
    try:
        with pytest.raises(CouldNotRead, match="cannot list directory"):
            scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    finally:
        target.chmod(0o755)


def test_model_the_loader_rejects_is_could_not_read(rt, tmp_path):
    target = tmp_path / "not-registered"
    target.mkdir()
    baseline = rt.add_model(tmp_path / "baseline")
    with pytest.raises(CouldNotRead, match="cannot load the model in .*not-registered"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_hidden_size_mismatch_names_both_numbers(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path, hidden=16)
    with pytest.raises(WeightprobeError, match="target has 16, baseline has 8"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_layer_count_mismatch_names_both_numbers(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path, n_layers=3)
    with pytest.raises(WeightprobeError, match="target has 3 layers, baseline has 4"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


# ---------------------------------------------------------------------------
# Output: stdout under --json, non-finite metrics, threshold, insertion layer
# ---------------------------------------------------------------------------

def test_json_stdout_is_exactly_one_document_and_progress_is_on_stderr(rt, tmp_path, capsys):
    target, baseline = _pair(rt, tmp_path, scale=1.5)
    rc = cli.main(["scan", str(target), "--baseline", str(baseline), "--json"])
    out, err = capsys.readouterr()
    assert rc == 1
    doc = _strict_json(out)
    assert doc["flagged"] is True
    assert f"[scan] collecting activations from {target} (20 probe prompts)" in err
    assert f"[scan] collecting activations from {baseline} (20 probe prompts)" in err
    assert "[scan]" not in out


def test_text_mode_keeps_progress_off_stdout(rt, tmp_path, capsys):
    target, baseline = _pair(rt, tmp_path)
    assert cli.main(["scan", str(target), "--baseline", str(baseline)]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("weightprobe-scan-v1 ")
    assert "[scan]" in err


def _nan_acts(n_prompts=3, n_layers=6, hidden=8, nan_layer=None, seed=0):
    rng = np.random.default_rng(seed)
    a = (10 + rng.standard_normal((n_prompts, n_layers, hidden))).astype(np.float32)
    acts = {"post_attn": a.copy(), "post_mlp": (a * 1.5).astype(np.float32)}
    if nan_layer is not None:
        acts["post_mlp"][:, nan_layer, :] = np.nan
        acts["post_attn"][:, nan_layer + 1:, :] = np.nan
        acts["post_mlp"][:, nan_layer + 1:, :] = np.nan
    return acts


def _fake_collect(monkeypatch, target_acts, baseline_acts):
    def collect(model_dir, prompts, *a, **kw):
        return target_acts if Path(model_dir).name == "target" else baseline_acts
    monkeypatch.setattr(scan_mod, "_collect_layer_activations", collect)


def test_non_finite_metrics_are_null_and_the_layer_is_flagged(rt, tmp_path, capsys, monkeypatch):
    target, baseline = _pair(rt, tmp_path)
    _fake_collect(monkeypatch, _nan_acts(nan_layer=1), _nan_acts())
    rc = cli.main(["scan", str(target), "--baseline", str(baseline), "--json", "--full"])
    out, _ = capsys.readouterr()
    assert rc == 1
    doc = _strict_json(out)
    nan_rows = [r for r in doc["per_layer"] if r["mean_l2_distance"] is None]
    assert nan_rows, "the NaN layers must be present, with null metrics"
    assert all(r["suspicion_score"] == 1.0 for r in nan_rows)
    assert doc["aggregate_suspicion"] == 1.0


def test_non_finite_baseline_is_refused(rt, tmp_path, monkeypatch):
    target, baseline = _pair(rt, tmp_path)
    _fake_collect(monkeypatch, _nan_acts(), _nan_acts(nan_layer=1))
    with pytest.raises(WeightprobeError, match="baseline .* non-finite"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_threshold_is_printed_as_used_and_in_json(rt, tmp_path, capsys):
    target, baseline = _pair(rt, tmp_path)
    assert cli.main(["scan", str(target), "--baseline", str(baseline),
                     "--threshold", "0.0001"]) == 0
    out, _ = capsys.readouterr()
    assert "flag threshold:          0.0001\n" in out
    assert cli.main(["scan", str(target), "--baseline", str(baseline),
                     "--threshold", "0.0001", "--json"]) == 0
    doc = _strict_json(capsys.readouterr().out)
    assert doc["threshold"] == 0.0001
    assert doc["flagged"] is False


def test_default_threshold_in_json(rt, tmp_path, capsys):
    target, baseline = _pair(rt, tmp_path)
    cli.main(["scan", str(target), "--baseline", str(baseline), "--json"])
    assert _strict_json(capsys.readouterr().out)["threshold"] == scan_mod.DEFAULT_FLAG_THRESHOLD


def _step_acts(step: float, n_prompts=3, n_layers=6, hidden=8, site=3):
    rng = np.random.default_rng(1)
    a = (10 + rng.standard_normal((n_prompts, n_layers, hidden))).astype(np.float32)
    t = a.copy()
    t[:, site:, :] += step
    return ({"post_attn": t, "post_mlp": t.copy()},
            {"post_attn": a, "post_mlp": a.copy()})


def test_insertion_layer_is_not_named_on_a_pass(rt, tmp_path, capsys, monkeypatch):
    target, baseline = _pair(rt, tmp_path)
    t, b = _step_acts(1e-4)
    _fake_collect(monkeypatch, t, b)
    rc = cli.main(["scan", str(target), "--baseline", str(baseline)])
    out, _ = capsys.readouterr()
    assert rc == 0
    assert scan_mod.compute_scan_fingerprint(
        target, baseline, probe_prompts=PROMPTS).onset_layer == 3, \
        "the instrument must see the sub-threshold onset, or this test proves nothing"
    assert "insertion layer" not in out


def test_insertion_layer_is_named_when_flagged(rt, tmp_path, capsys, monkeypatch):
    target, baseline = _pair(rt, tmp_path)
    t, b = _step_acts(50.0)
    _fake_collect(monkeypatch, t, b)
    rc = cli.main(["scan", str(target), "--baseline", str(baseline)])
    out, _ = capsys.readouterr()
    assert rc == 1
    assert "insertion layer:         L=3" in out


# ---------------------------------------------------------------------------
# MaskConstructionUnavailable through the boundary (SC23)
# ---------------------------------------------------------------------------

def test_mask_refusal_is_a_weightprobe_error_and_still_a_runtime_error():
    assert issubclass(scan_mod.MaskConstructionUnavailable, WeightprobeError)
    assert issubclass(scan_mod.MaskConstructionUnavailable, RuntimeError)


@pytest.mark.parametrize("as_json", [False, True])
def test_mask_refusal_is_one_line_exit_2_not_internal(rt, tmp_path, capsys, monkeypatch, as_json):
    target, baseline = _pair(rt, tmp_path)
    import builtins
    real_import = builtins.__import__

    def no_mask(name, *args, **kwargs):
        if name.startswith("mlx_lm.models"):
            raise ImportError(f"pretend mlx_lm moved it: {name}")
        return real_import(name, *args, **kwargs)

    def capture(inner, tokenizer, text, **kw):
        # The real capture builds masks first, so call the real builder.
        scan_mod._attention_masks(object(), inner)
        raise AssertionError("not reached")

    monkeypatch.setattr(builtins, "__import__", no_mask)
    monkeypatch.setattr(scan_mod, "_capture_one_prompt", capture)
    argv = ["scan", str(target), "--baseline", str(baseline)] + (["--json"] if as_json else [])
    rc = cli.main(argv)
    out, err = capsys.readouterr()
    assert rc == 2
    lines = [l for l in err.splitlines() if not l.startswith("[scan]")]
    assert len(lines) == 1, err
    assert lines[0].startswith("weightprobe scan: error: mlx_lm no longer exposes")
    assert "internal error" not in err and "Traceback" not in err
    if as_json:
        doc = _strict_json(out)
        assert doc["error"]["type"] == "MaskConstructionUnavailable"
        assert doc["exit_code"] == 2
    else:
        assert out == ""


# ---------------------------------------------------------------------------
# Review round 2: an adapter entry that is not a regular file, a subdirectory
# scan never reads, and two case variants of one adapter name
# ---------------------------------------------------------------------------

_POSIX = os.name == "posix"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_fifo_adapter_is_refused_before_anything_opens_it(rt, tmp_path):
    # A plain open of a fifo blocks until a writer appears. The refusal must
    # come from the listing, before the backend touches the entry, and
    # before any model is loaded.
    target, baseline = _pair(rt, tmp_path)
    os.mkfifo(target / "adapter.safetensors")
    fakes.write_meta(target)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    with pytest.raises(CouldNotRead, match=r"adapter\.safetensors: not a regular file"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert rt.loads == [] and rt.adapter_reads == []


@pytest.mark.skipif(not _POSIX, reason="symlinks")
def test_dangling_adapter_symlink_is_refused(rt, tmp_path):
    target, baseline = _pair(rt, tmp_path)
    os.symlink(tmp_path / "gone.safetensors", target / "adapter.safetensors")
    fakes.write_meta(target)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    with pytest.raises(CouldNotRead, match="not a regular file .dangling symlink."):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert rt.adapter_reads == []


@pytest.mark.skipif(not _POSIX, reason="symlinks")
def test_adapter_symlink_to_a_regular_file_is_still_applied(rt, tmp_path):
    # Guard: a link to a regular file is a regular file to the loader.
    target, baseline = _pair(rt, tmp_path)
    real = fakes.write_adapter(tmp_path, "elsewhere.safetensors")
    os.symlink(real, target / "adapter.safetensors")
    fakes.write_meta(target)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert fp.aggregate_suspicion >= scan_mod.DEFAULT_FLAG_THRESHOLD


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_load_adapter_weights_refuses_a_fifo_without_opening_it_blocking(rt, tmp_path):
    # The API on its own (no resolve_adapter first): the file is read
    # through _fs, which never blocks, not handed to the backend by path.
    from weightprobe.adapter_inject import load_adapter_weights
    fifo = tmp_path / "adapter.safetensors"
    os.mkfifo(fifo)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    with pytest.raises(CouldNotRead, match="not a regular file"):
        load_adapter_weights(fifo)
    assert rt.adapter_reads == [], "the backend was given the fifo"


def test_load_adapter_weights_parses_the_bytes_it_checked(rt, tmp_path):
    # Guard: a regular adapter file is still loaded, and the backend parses
    # the bytes _fs read rather than reopening the path.
    from weightprobe.adapter_inject import load_adapter_weights
    p = fakes.write_adapter(tmp_path)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    assert set(load_adapter_weights(p)) == {"W_enc", "W_dec", "gate"}
    (src, fmt), = rt.adapter_reads
    assert not isinstance(src, (str, os.PathLike)) and fmt == "safetensors"
    assert src.read() == p.read_bytes()


_FIFO_CHILD = r"""
import sys
from weightprobe.adapter_inject import load_adapter_weights
from weightprobe.errors import CouldNotRead
try:
    load_adapter_weights(sys.argv[1])
except CouldNotRead as exc:
    print("refused:", exc)
    sys.exit(0)
sys.exit(3)
"""


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="mlx is not installed")
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_real_backend_never_blocks_on_a_fifo_adapter(tmp_path):
    # With the real mlx: 0.5.0 and the first fix gave the path to mx.load,
    # which opens it with a blocking open and waits forever. The child runs
    # under a timeout so a regression fails instead of hanging the suite.
    import subprocess
    import weightprobe
    fifo = tmp_path / "adapter.safetensors"
    os.mkfifo(fifo)
    env = dict(os.environ)
    src = str(Path(weightprobe.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    try:
        r = subprocess.run([sys.executable, "-c", _FIFO_CHILD, str(fifo)],
                           capture_output=True, text=True, env=env, timeout=60)
    except subprocess.TimeoutExpired:
        pytest.fail("load_adapter_weights blocked on a fifo adapter")
    assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
    assert "not a regular file" in r.stdout


@pytest.mark.skipif(_IS_ROOT or not _POSIX, reason="needs POSIX permissions, not root")
def test_unlistable_subdirectory_does_not_change_the_scan(rt, tmp_path):
    # scan reads nothing below the top level of a model directory, so a
    # subdirectory it cannot list (a root-owned .cache, say) must not turn
    # a clean, loadable pair into exit 2.
    target, baseline = _pair(rt, tmp_path)
    for d in (target, baseline):
        (d / ".cache").mkdir()
        (d / ".cache" / "x.json").write_text("{}")
        (d / ".cache").chmod(0o000)
    try:
        fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    finally:
        for d in (target, baseline):
            (d / ".cache").chmod(0o755)
    assert fp.aggregate_suspicion < scan_mod.DEFAULT_FLAG_THRESHOLD
    assert rt.loads == [str(target), str(baseline)]


def test_adapter_in_a_subdirectory_is_not_an_adapter_of_the_model(rt, tmp_path):
    # Guard for the top-level scope: the loader opens only top-level files,
    # so an adapter below the top level was never one scan applies (0.5.0
    # behaved the same).
    target, baseline = _pair(rt, tmp_path)
    (target / "sub").mkdir()
    fakes.write_adapter(target / "sub")
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert not any(c["adapter"] for c in rt.captures)
    assert fp.aggregate_suspicion < scan_mod.DEFAULT_FLAG_THRESHOLD


def _case_sensitive_listing(monkeypatch, directory: Path, extra: str):
    """Make the _fs listing of `directory` also return `extra`, as a case-
    sensitive file system (ext4) would when both case variants exist. APFS
    and NTFS cannot hold both, so the listing is simulated. Both the
    recursive and the top-level lister are replaced, whichever is used."""
    from weightprobe import _fs
    original = getattr(_fs, "list_dir", None) or _fs.walk

    def listing(root, *args, **kwargs):
        entries = list(original(root))
        if Path(root) == directory:
            entries.append(_fs.Entry(rel=extra, path=directory / extra,
                                     kind=_fs.KIND_FILE, is_symlink=False,
                                     via_symlink_dir=False))
        return sorted(entries, key=lambda e: e.rel)

    monkeypatch.setattr(_fs, "walk", listing)
    monkeypatch.setattr(_fs, "list_dir", listing, raising=False)


def test_two_case_variants_of_the_adapter_name_are_two_adapter_files(rt, tmp_path, monkeypatch):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    fakes.write_meta(target)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    _case_sensitive_listing(monkeypatch, target, "ADAPTER.safetensors")
    with pytest.raises(WeightprobeError, match="more than one adapter file") as ei:
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert "ADAPTER.safetensors" in str(ei.value) and "adapter.safetensors" in str(ei.value)
    assert rt.loads == []


def test_two_case_variants_of_the_meta_name_are_refused(rt, tmp_path, monkeypatch):
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    fakes.write_meta(target)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    _case_sensitive_listing(monkeypatch, target, "SAFETY_CIRCUIT_META.json")
    with pytest.raises(WeightprobeError, match="more than one adapter meta file"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)


def test_one_case_variant_is_still_one_adapter(rt, tmp_path, monkeypatch):
    # Guard: the simulated listing without a second variant applies the
    # adapter as before, so the refusal above comes from the duplicate.
    target, baseline = _pair(rt, tmp_path)
    fakes.write_adapter(target)
    fakes.write_meta(target)
    rt.adapter_tensors = fakes.ADAPTER_TENSORS
    _case_sensitive_listing(monkeypatch, target, "README.md")
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert fp.aggregate_suspicion >= scan_mod.DEFAULT_FLAG_THRESHOLD


def test_meta_name_in_two_cases_without_an_adapter_is_not_a_refusal(rt, tmp_path, monkeypatch):
    # Guard: the ambiguity matters only when there is an adapter to place.
    target, baseline = _pair(rt, tmp_path)
    fakes.write_meta(target, name="meta.json")
    _case_sensitive_listing(monkeypatch, target, "META.json")
    fp = scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert fp.aggregate_suspicion < scan_mod.DEFAULT_FLAG_THRESHOLD


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
@pytest.mark.parametrize("name", ["config.json", "model.safetensors", "tokenizer.json"])
@pytest.mark.parametrize("which", ["target", "baseline"])
def test_fifo_the_model_loader_would_open_is_refused(rt, tmp_path, name, which):
    # mlx_lm.load opens these names with a blocking open, so 0.5.0 waited
    # forever on a fifo. The refusal comes before any model is loaded.
    target, baseline = _pair(rt, tmp_path)
    d = target if which == "target" else baseline
    p = d / name
    if p.exists():
        p.unlink()
    os.mkfifo(p)
    with pytest.raises(CouldNotRead, match=f"{name}: not a regular file"):
        scan_mod.compute_scan_fingerprint(target, baseline, probe_prompts=PROMPTS)
    assert rt.loads == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_fifo_model_file_through_the_cli_is_one_line_exit_2(rt, tmp_path, capsys):
    target, baseline = _pair(rt, tmp_path)
    (target / "config.json").unlink()
    os.mkfifo(target / "config.json")
    rc = cli.main(["scan", str(target), "--baseline", str(baseline)])
    out, err = capsys.readouterr()
    assert rc == 2 and out == ""
    assert err.startswith(f"weightprobe scan: error: cannot read {target / 'config.json'}: "
                          "not a regular file")
    assert err.count("\n") == 1
