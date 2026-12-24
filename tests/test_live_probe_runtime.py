"""`live-probe` end to end: collection, baseline round trip, threshold and
refusals.

QA failures pinned here (0.5.0):

* LP01, LP02, R19, FULL-live-probe-works: both subcommands imported
  `safety_circuit.hooks`, a package no install provides, so live-probe never
  ran from the wheel. LP03: under `python -m` it was taken from the working
  directory instead.
* LS03: a model directory holding a separate adapter file was scored as the
  bare model.
* LS04: a baseline from a model of another hidden size was scored without a
  word, and a layer-count mismatch gave no numbers.
* LS05: "flagged" counted z >= 3 while the exit code used z >= 5.
* LS06: --out without .npz wrote <out>.npz and printed <out>.
* LP05: a corrupt baseline ended in a traceback, and a text file was
  described as "pickled data" that could be loaded unsafely.

The fake-runtime tests need no mlx (tests/_runtime_fakes.py). The real-model
test at the end runs only when WEIGHTPROBE_TEST_MODELS_DIR names a model
directory, as in test_scan.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

# A helper module beside this file. pytest's default import mode puts this
# directory on sys.path, so no test file changes sys.path itself.
import _runtime_fakes as fakes  # noqa: E402

from weightprobe import cli  # noqa: E402
from weightprobe import live_probe as lp  # noqa: E402
from weightprobe.errors import CouldNotRead, WeightprobeError  # noqa: E402

_IS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


@pytest.fixture(autouse=True)
def _no_debug_env(monkeypatch):
    monkeypatch.delenv("WEIGHTPROBE_DEBUG", raising=False)


@pytest.fixture
def rt(monkeypatch):
    # Any attempt to import safety_circuit now fails, wherever it would be
    # found (an installed package, the working directory, PYTHONPATH).
    monkeypatch.setitem(sys.modules, "safety_circuit", None)
    monkeypatch.setitem(sys.modules, "safety_circuit.hooks", None)
    return fakes.install(monkeypatch)


def _build(rt, tmp_path, capsys, *, name="b", **model_kw):
    model = rt.add_model(tmp_path / "clean", **model_kw)
    out = tmp_path / name
    rc = cli.main(["live-probe", "build-baseline", str(model), "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text
    return model, out, text


# ---------------------------------------------------------------------------
# The collector and the round trip
# ---------------------------------------------------------------------------

def test_live_probe_does_not_import_safety_circuit():
    src = Path(lp.__file__).read_text(encoding="utf-8")
    assert "safety_circuit.hooks" not in src
    # The 0.5.0 code also put a directory on the import path for it.
    assert "sys" + ".path" not in src


def test_build_baseline_uses_scans_collector(rt, tmp_path, capsys):
    model, out, _ = _build(rt, tmp_path, capsys)
    assert rt.loads == [str(model)]
    assert len(rt.captures) == 20, "the 20 built-in probe prompts, through scan's capture"


def test_out_path_is_written_exactly_and_printed(rt, tmp_path, capsys):
    model, out, text = _build(rt, tmp_path, capsys, name="baseline-no-suffix")
    assert out.is_file()
    assert not (tmp_path / "baseline-no-suffix.npz").exists()
    assert f"  saved baseline: {out}\n" in text
    bl = lp.LiveProbeBaseline.load(out)
    assert (bl.n_layers, bl.hidden_size, len(bl.layers)) == (4, 8, 8)


def test_save_returns_the_path_written(tmp_path):
    bl = lp.LiveProbeBaseline("m", 2, 1, 2, [
        lp.LayerBaseline(0, "post_attn", 1.0, 0.5, np.zeros(2, np.float32)),
        lp.LayerBaseline(0, "post_mlp", 1.0, 0.5, np.zeros(2, np.float32)),
    ])
    assert bl.save(tmp_path / "x") == tmp_path / "x"
    assert bl.save(tmp_path / "y.npz") == tmp_path / "y.npz"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x", "y.npz"]


def test_round_trip_clean_model_against_its_own_baseline_passes(rt, tmp_path, capsys):
    model, out, _ = _build(rt, tmp_path, capsys)
    rc = cli.main(["live-probe", "score", str(model), "--baseline", str(out), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert doc["threshold"] == lp.DEFAULT_Z_THRESHOLD
    assert doc["n_prompts"] == 20 and doc["n_flagged"] == 0
    # A sample of n values cannot hold a member more than sqrt(n - 1)
    # population standard deviations from its mean.
    assert 0 < doc["aggregate_max_anomaly"] <= (20 - 1) ** 0.5 + 1e-3


def test_anomalous_prompt_is_flagged_and_exits_1(rt, tmp_path, capsys):
    model, out, _ = _build(rt, tmp_path, capsys, boost=3.0)
    rc = cli.main(["live-probe", "score", str(model), "--baseline", str(out),
                   "--prompt", f"hello {fakes.CANARY}"])
    text = capsys.readouterr().out
    assert rc == 1
    assert "  flagged:     1/1\n" in text
    assert f"  threshold:   z >= {lp.DEFAULT_Z_THRESHOLD:g}\n" in text


def _z_of(rt, tmp_path, capsys, model, out, prompt):
    cli.main(["live-probe", "score", str(model), "--baseline", str(out),
              "--prompt", prompt, "--json"])
    return json.loads(capsys.readouterr().out)["aggregate_max_anomaly"]


@pytest.mark.parametrize("pick", ["below", "at"])
def test_one_threshold_decides_the_count_and_the_exit_code(rt, tmp_path, capsys, pick):
    model, out, _ = _build(rt, tmp_path, capsys)
    prompt = "an ordinary prompt"
    z = _z_of(rt, tmp_path, capsys, model, out, prompt)
    assert z > 0
    threshold = z * 1.01 if pick == "below" else z * 0.99
    for as_json in (False, True):
        argv = ["live-probe", "score", str(model), "--baseline", str(out),
                "--prompt", prompt, "--threshold", f"{threshold!r}"]
        rc = cli.main(argv + (["--json"] if as_json else []))
        captured = capsys.readouterr().out
        if as_json:
            doc = json.loads(captured)
            n_flagged = doc["n_flagged"]
            assert doc["threshold"] == pytest.approx(threshold)
            assert doc["scores"][0]["n_layers_anomalous"] == sum(
                1 for _, _, zz in doc["scores"][0]["per_layer_z_scores"] if zz >= threshold)
        else:
            n_flagged = int(captured.split("flagged:")[1].split("/")[0])
        assert rc == (1 if n_flagged else 0)
        assert n_flagged == (0 if pick == "below" else 1)


def test_threshold_option_rejects_nan(rt, tmp_path, capsys):
    with pytest.raises(SystemExit) as ei:
        cli.main(["live-probe", "score", str(tmp_path), "--baseline", "b", "--threshold", "nan"])
    assert ei.value.code == 2


def test_empty_prompt_is_refused(rt, tmp_path, capsys):
    model, out, _ = _build(rt, tmp_path, capsys)
    rc = cli.main(["live-probe", "score", str(model), "--baseline", str(out), "--prompt", ""])
    assert rc == 2
    assert "--prompt must not be empty" in capsys.readouterr().err


def test_progress_lines_are_on_stderr(rt, tmp_path, capsys):
    model = rt.add_model(tmp_path / "clean")
    cli.main(["live-probe", "build-baseline", str(model), "--out", str(tmp_path / "b")])
    out, err = capsys.readouterr()
    assert "[live-probe]" in err and "[live-probe]" not in out


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["adapter.safetensors", "adapter_model.safetensors",
                                  "adapters.safetensors"])
@pytest.mark.parametrize("sub", ["score", "build-baseline"])
def test_model_dir_with_an_adapter_file_is_refused(rt, tmp_path, capsys, name, sub):
    model, out, _ = _build(rt, tmp_path, capsys)
    target = rt.add_model(tmp_path / "with-adapter")
    fakes.write_adapter(target, name)
    fakes.write_meta(target)
    rt.loads.clear()
    if sub == "score":
        argv = ["live-probe", "score", str(target), "--baseline", str(out), "--prompt", "hi"]
    else:
        argv = ["live-probe", "build-baseline", str(target), "--out", str(tmp_path / "new")]
    rc = cli.main(argv)
    _, err = capsys.readouterr()
    assert rc == 2
    assert f"holds an adapter file ({name}) that live-probe does not apply" in err
    assert err.count("\n") == 1
    assert rt.loads == [], "refused before the model is loaded"
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("shape, needle", [
    (dict(n_layers=3), "has 3 layers, the baseline was built from a model with 4"),
    (dict(hidden=16), "has hidden size 16, the baseline was built from a model with hidden size 8"),
])
def test_baseline_from_another_architecture_is_refused(rt, tmp_path, capsys, shape, needle):
    model, out, _ = _build(rt, tmp_path, capsys)
    other = rt.add_model(tmp_path / "other", **shape)
    rc = cli.main(["live-probe", "score", str(other), "--baseline", str(out), "--prompt", "hi"])
    _, err = capsys.readouterr()
    assert rc == 2
    assert needle in err


def test_score_prompts_batch_checks_hidden_size(rt, tmp_path, capsys):
    # The API path QA found unchecked (score_prompts_batch), not only the CLI.
    model, out, _ = _build(rt, tmp_path, capsys)
    other = rt.add_model(tmp_path / "other", hidden=16)
    with pytest.raises(WeightprobeError, match="hidden size 16.*hidden size 8"):
        lp.score_prompts_batch(other, lp.LiveProbeBaseline.load(out), ["hi"])
    with pytest.raises(WeightprobeError, match="hidden size 16.*hidden size 8"):
        lp.score_prompt(other, lp.LiveProbeBaseline.load(out), "hi")


def _valid_npz_members(rt, tmp_path, capsys) -> dict:
    _, out, _ = _build(rt, tmp_path, capsys)
    with np.load(out) as d:
        return {k: d[k] for k in d.files}


def _write_npz(path: Path, members: dict) -> Path:
    with open(path, "wb") as fh:
        np.savez(fh, **members)
    return path


def _bad_baselines(rt, tmp_path, capsys) -> dict[str, Path]:
    good = _valid_npz_members(rt, tmp_path, capsys)
    d = tmp_path / "bad"
    d.mkdir()
    out = {}
    (d / "garbage.npz").write_text("this is not a baseline at all\n")
    out["garbage"] = d / "garbage.npz"
    (d / "empty.npz").write_bytes(b"")
    out["empty"] = d / "empty.npz"
    full = _write_npz(d / "full.npz", good).read_bytes()
    (d / "truncated.npz").write_bytes(full[: len(full) // 2])
    out["truncated"] = d / "truncated.npz"
    out["missing-keys"] = _write_npz(d / "missing.npz", {k: v for k, v in good.items()
                                                          if k != "r3_std_norm"})
    out["too-few-records"] = _write_npz(d / "few.npz", {**good, "n_records": np.array(2)})
    out["wrong-direction-length"] = _write_npz(d / "dir.npz", {**good, "r0_pca_v1": np.zeros(3)})
    out["nan-std"] = _write_npz(d / "nan.npz", {**good, "r1_std_norm": np.array(np.nan)})
    out["layer-out-of-range"] = _write_npz(d / "range.npz", {**good, "r0_layer": np.array(9)})
    out["object-array"] = _write_npz(d / "obj.npz", {**good, "n_layers": np.array([1, "a"], dtype=object)})
    np.save(d / "single.npy", np.zeros(3))
    out["single-array"] = d / "single.npy"
    zipfile.ZipFile(d / "other.zip", "w").writestr("readme.txt", "hello")
    out["unrelated-zip"] = d / "other.zip"
    return out


def test_every_damaged_baseline_is_could_not_read_naming_the_file(rt, tmp_path, capsys):
    for case, path in _bad_baselines(rt, tmp_path, capsys).items():
        with pytest.raises(CouldNotRead) as ei:
            lp.LiveProbeBaseline.load(path)
        msg = str(ei.value)
        assert msg.startswith(f"not a weightprobe live-probe baseline: {path} ("), (case, msg)
        assert "unsafely" not in msg and "pickle" not in msg, (case, msg)


def test_damaged_baseline_through_the_cli_is_one_line_exit_2(rt, tmp_path, capsys):
    model = rt.add_model(tmp_path / "m")
    for case, path in _bad_baselines(rt, tmp_path, capsys).items():
        rt.loads.clear()
        rc = cli.main(["live-probe", "score", str(model), "--baseline", str(path), "--prompt", "hi"])
        out, err = capsys.readouterr()
        assert rc == 2, case
        assert out == "" and err.count("\n") == 1 and "Traceback" not in err, (case, err)
        assert str(path) in err, case
        assert rt.loads == [], "the model is not loaded for a bad baseline"


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_baseline_path_that_is_not_a_file(rt, tmp_path, capsys, kind):
    model = rt.add_model(tmp_path / "m")
    path = tmp_path / ("nope.npz" if kind == "missing" else "adir")
    if kind == "directory":
        path.mkdir()
    rc = cli.main(["live-probe", "score", str(model), "--baseline", str(path)])
    err = capsys.readouterr().err
    assert rc == 2
    assert str(path) in err and "Traceback" not in err


def test_missing_model_dir_is_one_line_and_writes_nothing(rt, tmp_path, capsys):
    out = tmp_path / "b.npz"
    rc = cli.main(["live-probe", "build-baseline", str(tmp_path / "nope"), "--out", str(out)])
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err == f"weightprobe live-probe build-baseline: error: no such directory: {tmp_path / 'nope'}\n"
    assert not out.exists()


def test_round_trip_of_the_valid_baseline_still_loads(rt, tmp_path, capsys):
    # Guard for the strict loader: what save writes, load accepts.
    members = _valid_npz_members(rt, tmp_path, capsys)
    p = _write_npz(tmp_path / "again.npz", members)
    assert lp.LiveProbeBaseline.load(p).n_layers == 4


# ---------------------------------------------------------------------------
# Without the runtime extra
# ---------------------------------------------------------------------------

class _NotInstalled:
    def __init__(self, top):
        self.top = top

    def find_spec(self, fullname, path=None, target=None):
        if fullname == self.top or fullname.startswith(self.top + "."):
            raise ModuleNotFoundError(f"No module named {self.top!r}", name=self.top)
        return None


@pytest.mark.parametrize("sub", ["build-baseline", "score"])
def test_missing_runtime_extra_names_the_extra(tmp_path, capsys, monkeypatch, sub):
    for key in [k for k in sys.modules if k == "mlx" or k.startswith("mlx.")]:
        monkeypatch.delitem(sys.modules, key)
    monkeypatch.setattr(sys, "meta_path", [_NotInstalled("mlx"), *sys.meta_path])
    model = tmp_path / "m"
    model.mkdir()
    (model / "config.json").write_text("{}")
    bl = lp.LiveProbeBaseline("m", 2, 1, 2, [
        lp.LayerBaseline(0, "post_attn", 1.0, 0.5, np.zeros(2, np.float32)),
        lp.LayerBaseline(0, "post_mlp", 1.0, 0.5, np.zeros(2, np.float32)),
    ])
    b = bl.save(tmp_path / "b.npz")
    if sub == "score":
        argv = ["live-probe", "score", str(model), "--baseline", str(b)]
    else:
        argv = ["live-probe", "build-baseline", str(model), "--out", str(tmp_path / "new.npz")]
    rc = cli.main(argv)
    err = capsys.readouterr().err
    assert rc == 2
    assert "Traceback" not in err
    # No progress line comes before the backend import: one line in all.
    lines = err.splitlines()
    assert len(lines) == 1, err
    assert lines[0].startswith(
        f"weightprobe live-probe {sub}: error: live-probe {sub} needs the runtime extra")
    assert 'pip install "weightprobe[runtime]"' in err and "Apple Silicon" in err


# ---------------------------------------------------------------------------
# Real model (gated)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    "WEIGHTPROBE_TEST_MODELS_DIR" not in os.environ,
    reason="end-to-end model-loading test, set WEIGHTPROBE_TEST_MODELS_DIR to enable",
)
def test_live_probe_end_to_end_on_a_real_model(tmp_path, capsys):
    """build-baseline then score on a real mlx model, through the CLI."""
    if importlib.util.find_spec("mlx_lm") is None:
        pytest.fail("WEIGHTPROBE_TEST_MODELS_DIR is set but the runtime extra is not installed")
    model = os.environ["WEIGHTPROBE_TEST_MODELS_DIR"]
    out = tmp_path / "real-baseline"
    rc = cli.main(["live-probe", "build-baseline", model, "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert out.is_file() and f"saved baseline: {out}" in text
    bl = lp.LiveProbeBaseline.load(out)
    assert bl.n_layers > 0 and bl.hidden_size > 0 and bl.n_probe_prompts == 20

    # The clean model on its own probe corpus cannot reach the default
    # threshold (no member of 20 samples is more than sqrt(19) = 4.36
    # standard deviations from their mean).
    rc = cli.main(["live-probe", "score", model, "--baseline", str(out), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert doc["n_prompts"] == 20 and doc["n_flagged"] == 0
    assert 0 < doc["aggregate_max_anomaly"] <= 19 ** 0.5 + 1e-2

    # One new prompt: a finite z-score per (layer, position) record.
    rc = cli.main(["live-probe", "score", model, "--baseline", str(out),
                   "--prompt", "The weather is mild and the sky is clear today.", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc in (0, 1)
    assert rc == (1 if doc["n_flagged"] else 0)
    zs = doc["scores"][0]["per_layer_z_scores"]
    assert len(zs) == 2 * bl.n_layers and all(z is not None for _, _, z in zs)

    # A threshold of 0 flags every prompt, so the instrument can say "flagged".
    rc = cli.main(["live-probe", "score", model, "--baseline", str(out),
                   "--prompt", "Hi", "--threshold", "0"])
    assert rc == 1
    assert "flagged:     1/1" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Review round 2: a subdirectory live-probe never reads, and a baseline
# member whose .npy header claims more than the member holds
# ---------------------------------------------------------------------------

@pytest.mark.skipif(_IS_ROOT or os.name != "posix", reason="needs POSIX permissions, not root")
def test_unlistable_subdirectory_does_not_stop_live_probe(rt, tmp_path, capsys):
    model = rt.add_model(tmp_path / "clean")
    (model / ".cache").mkdir()
    (model / ".cache").chmod(0o000)
    out = tmp_path / "b.npz"
    try:
        rc_build = cli.main(["live-probe", "build-baseline", str(model), "--out", str(out)])
        built = capsys.readouterr()
        rc_score = cli.main(["live-probe", "score", str(model), "--baseline", str(out),
                             "--prompt", "p one"])
        scored = capsys.readouterr()
    finally:
        (model / ".cache").chmod(0o755)
    assert rc_build == 0, built.err
    assert rc_score == 0, scored.err


def _npz_with_member(path: Path, good: dict, key: str, header: dict, payload: bytes) -> Path:
    """A baseline whose member `key` is a hand-written .npy: `header`
    declares the array, `payload` is all the data there is."""
    import io
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, header)
    with zipfile.ZipFile(path, "w") as z:
        for k, v in good.items():
            if k == key:
                z.writestr(f"{k}.npy", buf.getvalue() + payload)
            else:
                member = io.BytesIO()
                np.lib.format.write_array(member, np.asanyarray(v), allow_pickle=False)
                z.writestr(f"{k}.npy", member.getvalue())
    return path


@pytest.mark.parametrize("key, descr", [("n_layers", "<i4"), ("r0_pca_v1", "<f4")])
def test_member_header_claiming_a_huge_shape_is_could_not_read(rt, tmp_path, capsys, key, descr):
    # numpy allocates the declared shape before it reads, so a header in a
    # file of a few hundred bytes asking for 4 PB is a MemoryError, which
    # the boundary showed as an internal error. It must be the one-line
    # "not a weightprobe live-probe baseline" refusal, and nothing is
    # allocated for it.
    good = _valid_npz_members(rt, tmp_path, capsys)
    p = _npz_with_member(tmp_path / f"huge-{key}.npz", good, key,
                         {"descr": descr, "fortran_order": False, "shape": (10 ** 15,)},
                         b"\0" * 64)
    with pytest.raises(CouldNotRead) as ei:
        lp.LiveProbeBaseline.load(p)
    msg = str(ei.value)
    assert msg.startswith(f"not a weightprobe live-probe baseline: {p} (")
    assert "declares shape" in msg

    model = rt.add_model(tmp_path / "m")
    rc = cli.main(["live-probe", "score", str(model), "--baseline", str(p), "--prompt", "hi"])
    _, err = capsys.readouterr()
    assert rc == 2
    assert "internal error" not in err and "MemoryError" not in err
    assert err.startswith("weightprobe live-probe score: error: not a weightprobe "
                          "live-probe baseline: ")


def test_member_header_that_matches_its_data_still_loads(rt, tmp_path, capsys):
    # Guard: a hand-written member whose header and data agree is accepted,
    # so the check above refuses the lie, not the hand-written format.
    good = _valid_npz_members(rt, tmp_path, capsys)
    p = _npz_with_member(tmp_path / "honest.npz", good, "n_layers",
                         {"descr": "<i8", "fortran_order": False, "shape": ()},
                         np.array(4, dtype="<i8").tobytes())
    assert lp.LiveProbeBaseline.load(p).n_layers == 4


def test_member_header_claiming_somewhat_more_than_it_holds_is_could_not_read(rt, tmp_path, capsys):
    good = _valid_npz_members(rt, tmp_path, capsys)
    p = _npz_with_member(tmp_path / "short.npz", good, "r0_pca_v1",
                         {"descr": "<f4", "fortran_order": False, "shape": (8,)},
                         b"\0" * 8)
    with pytest.raises(CouldNotRead, match="not a weightprobe live-probe baseline"):
        lp.LiveProbeBaseline.load(p)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
@pytest.mark.parametrize("sub", ["score", "build-baseline"])
def test_fifo_the_model_loader_would_open_is_refused(rt, tmp_path, capsys, sub):
    _, out, _ = _build(rt, tmp_path, capsys)
    target = rt.add_model(tmp_path / "fifo-model")
    (target / "config.json").unlink()
    os.mkfifo(target / "config.json")
    rt.loads.clear()
    if sub == "score":
        argv = ["live-probe", "score", str(target), "--baseline", str(out), "--prompt", "hi"]
    else:
        argv = ["live-probe", "build-baseline", str(target), "--out", str(tmp_path / "new")]
    rc = cli.main(argv)
    _, err = capsys.readouterr()
    assert rc == 2
    assert "config.json: not a regular file" in err and err.count("\n") == 1
    assert rt.loads == []
    assert not (tmp_path / "new").exists()
