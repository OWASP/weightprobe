"""`scan` on quantised models.

Every released `scan` sized its activation buffers from
`embed_tokens.weight.shape[1]`. On a quantised model that weight is packed
-- several values per uint32 -- so the "width" it reports is
hidden * bits / 32: 768 for an 8-bit Llama-3.2-3B whose residual stream is
3072 wide. Writing the first real activation into that buffer raised

    ValueError: could not broadcast input array from shape (3072,) into shape (768,)

so `scan` crashed on every quantised model, which is most of what gets
redistributed. These tests pin the fix: widths come from real activations.

The first test needs no weights. The second runs a real quantised model and
is gated on WEIGHTPROBE_TEST_QUANT_MODEL_DIR, matching the existing gated
end-to-end test in test_scan.py.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from weightprobe import scan as scan_mod

LOGICAL = 3072          # Llama-3.2-3B residual width
PACKED_8BIT = LOGICAL * 8 // 32   # what a QuantizedEmbedding.weight reports
N_LAYERS = 4


def _fake_quantised_model():
    """Just enough of an mlx_lm model for _collect_layer_activations:
    an embedding whose *weight* lies about the width, as a quantised one does."""
    emb = types.SimpleNamespace(weight=types.SimpleNamespace(shape=(128256, PACKED_8BIT)))
    inner = types.SimpleNamespace(layers=[object()] * N_LAYERS, embed_tokens=emb)
    model = types.SimpleNamespace(model=inner)
    tok = types.SimpleNamespace(
        apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=True:
            msgs[0]["content"])
    return model, tok


def test_buffers_sized_from_activations_not_packed_weight(monkeypatch, tmp_path):
    """Reproduces the 0.2.0 crash on the old code; passes on the fix."""
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.load = lambda path: _fake_quantised_model()
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

    fake_mx = types.ModuleType("mlx.core")
    fake_mx.clear_cache = lambda: None
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)

    # The capture returns the *logical* width, as the real forward pass does.
    def fake_capture(inner, tokenizer, text, **kw):
        a = np.full((N_LAYERS, LOGICAL), 1.0, dtype=np.float32)
        return a, a * 2
    monkeypatch.setattr(scan_mod, "_capture_one_prompt", fake_capture)

    acts = scan_mod._collect_layer_activations(tmp_path, ("p1", "p2", "p3"))

    assert acts["post_attn"].shape == (3, N_LAYERS, LOGICAL)
    assert acts["post_mlp"].shape == (3, N_LAYERS, LOGICAL)
    assert acts["post_mlp"][2, 0, 0] == 2.0


def test_empty_probe_set_is_an_error(monkeypatch, tmp_path):
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.load = lambda path: _fake_quantised_model()
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    with pytest.raises(ValueError, match="at least one probe prompt"):
        scan_mod._collect_layer_activations(tmp_path, ())


@pytest.mark.skipif(
    "WEIGHTPROBE_TEST_QUANT_MODEL_DIR" not in os.environ,
    reason="real quantised model; set WEIGHTPROBE_TEST_QUANT_MODEL_DIR to enable",
)
def test_scan_runs_on_real_quantised_model():
    """A quantised model scanned against itself must complete and score 0."""
    d = Path(os.environ["WEIGHTPROBE_TEST_QUANT_MODEL_DIR"])
    fp = scan_mod.compute_scan_fingerprint(
        d, d, probe_prompts=scan_mod._DEFAULT_PROBE_PROMPTS[:3])
    assert fp.aggregate_suspicion == pytest.approx(0.0, abs=1e-3)
