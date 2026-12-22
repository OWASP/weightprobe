"""spectral and diff-base must run without mlx.

README and pyproject say the base install (`pip install weightprobe`, no
extras) runs both modes. Up to 0.4.3 both imported `mlx.core` to read tensor
values, so on Linux and Windows, where mlx does not install, they crashed with
ModuleNotFoundError. These tests block mlx and run both modes end to end.
"""
from __future__ import annotations

import json
import struct
import sys

import numpy as np
import pytest

from weightprobe.diff_base import compute_diff_base
from weightprobe.spectral import compute_spectral_fingerprint


def _write_safetensors_f32(path, tensors):
    header, blob, offset = {}, bytearray(), 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr.astype("<f4"))
        header[name] = {"dtype": "F32", "shape": list(a.shape),
                        "data_offsets": [offset, offset + a.nbytes]}
        blob += a.tobytes()
        offset += a.nbytes
    hb = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(blob))


@pytest.fixture
def no_mlx(monkeypatch):
    """Make every `import mlx...` raise ImportError, as on a machine without it."""
    for mod in ("mlx", "mlx.core", "mlx.nn", "mlx_lm"):
        monkeypatch.setitem(sys.modules, mod, None)


def test_spectral_runs_without_mlx(no_mlx, tmp_path):
    rng = np.random.default_rng(0)
    _write_safetensors_f32(tmp_path / "adapter.safetensors", {
        "W_enc.weight": rng.standard_normal((8, 256)),
        "W_dec.weight": rng.standard_normal((256, 8)),
    })
    fp = compute_spectral_fingerprint(tmp_path)
    assert fp.n_tensors_analyzed == 2


def test_diff_base_runs_without_mlx(no_mlx, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    rng = np.random.default_rng(0)
    w = rng.standard_normal((32, 32))
    _write_safetensors_f32(a / "model.safetensors", {"w": w})
    _write_safetensors_f32(b / "model.safetensors", {"w": w + 1.0})
    result = compute_diff_base(b, a, cosine_threshold=1e-6)
    assert result.n_tensors_compared == 1
    assert result.n_tensors_modified == 1


def test_scan_rejects_empty_prompts_without_mlx(no_mlx, tmp_path):
    """Input validation must not depend on the runtime backend being present."""
    from weightprobe import scan as scan_mod
    with pytest.raises(ValueError, match="at least one probe prompt"):
        scan_mod._collect_layer_activations(tmp_path, ())
