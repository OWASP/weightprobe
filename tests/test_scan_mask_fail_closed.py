"""`scan` must refuse to report scores it could not measure properly.

Defect 12 in the maintainer's audit of 0.5.0. The attention-mask construction
in `_capture_one_prompt` was wrapped in `except Exception: pass`, so a failure
left both masks as None and the forward pass ran UNMASKED. The activations,
and every suspicion score derived from them, then differed from the masked
values the thresholds were calibrated on, and nothing in the output said so.

Measured at audit time: the mlx_lm import resolves and accepts `window_size`,
so the fallback was dormant and past calibrations did run masked. These tests
pin the behaviour for the day it is not.

The failure path needs no mlx, because it is reached by making the import
fail, so these run on every platform.
"""
from __future__ import annotations

import builtins

import pytest

from weightprobe.scan import MaskConstructionUnavailable, _attention_masks


class _FakeInner:
    """Stands in for a loaded model. `sliding_window` absent by default."""

    def __init__(self, sliding_window=None):
        if sliding_window is not None:
            self.sliding_window = sliding_window


def test_missing_mlx_lm_raises_instead_of_running_unmasked(monkeypatch):
    real_import = builtins.__import__

    def fail_on_mlx_lm(name, *args, **kwargs):
        if name.startswith("mlx_lm"):
            raise ImportError(f"pretend mlx_lm moved it: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_on_mlx_lm)

    with pytest.raises(MaskConstructionUnavailable) as exc:
        _attention_masks(object(), _FakeInner())

    # The message has to say what to do about it, not just that it broke.
    assert "create_attention_mask" in str(exc.value)
    assert "unmasked" in str(exc.value)


def test_a_mask_constructor_that_raises_is_not_swallowed(monkeypatch):
    """The second failure mode: the import works, building the mask does not."""
    import sys
    import types

    fake_llama = types.ModuleType("mlx_lm.models.llama")

    def exploding_mask(h, cache=None, window_size=None):
        raise ValueError("pretend this model's shape is unsupported")

    fake_llama.create_attention_mask = exploding_mask
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.ModuleType("mlx_lm.models"))
    monkeypatch.setitem(sys.modules, "mlx_lm.models.llama", fake_llama)

    with pytest.raises(MaskConstructionUnavailable) as exc:
        _attention_masks(object(), _FakeInner())

    assert "ValueError" in str(exc.value)
    assert "unsupported" in str(exc.value)


def test_a_model_without_sliding_window_gets_one_mask_not_an_error(monkeypatch):
    """Guard: a genuinely absent SWA mask is normal, not a failure."""
    import sys
    import types

    calls = []
    fake_llama = types.ModuleType("mlx_lm.models.llama")

    def fake_mask(h, cache=None, window_size=None):
        calls.append(window_size)
        return f"mask(window={window_size})"

    fake_llama.create_attention_mask = fake_mask
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))
    monkeypatch.setitem(sys.modules, "mlx_lm.models", types.ModuleType("mlx_lm.models"))
    monkeypatch.setitem(sys.modules, "mlx_lm.models.llama", fake_llama)

    fa, swa = _attention_masks(object(), _FakeInner())
    assert fa == "mask(window=None)"
    assert swa is None, "a model with no sliding window must not get an SWA mask"
    assert calls == [None], "the constructor must be called exactly once"

    calls.clear()
    fa, swa = _attention_masks(object(), _FakeInner(sliding_window=512))
    assert swa == "mask(window=512)"
    assert calls == [None, 512]


def test_the_real_mlx_lm_still_provides_the_constructor():
    """The measurement behind the fix: today this path is dormant.

    If this fails, mlx_lm has moved the function and every `scan` would have
    been silently unmasked under the old code. That is the whole point.
    """
    pytest.importorskip("mlx_lm", reason="mlx is Apple Silicon only")
    import inspect

    from mlx_lm.models.llama import create_attention_mask

    params = inspect.signature(create_attention_mask).parameters
    assert "window_size" in params, (
        "scan passes window_size=; mlx_lm no longer accepts it"
    )
