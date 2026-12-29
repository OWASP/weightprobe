"""Stand-ins for mlx and mlx_lm, so scan and live-probe run without them.

The real forward pass lives in `scan._capture_one_prompt`. It is replaced
here, as tests/test_scan_quantized.py does, by a function that returns
deterministic activations, so everything around it (directory listing,
adapter resolution, model-shape checks, baselines, scoring, the CLI) runs
for real on any platform.

Each fake model directory is registered with its layer count, hidden size
and a scale. A prompt containing CANARY produces activations `boost` times
larger, which is how a test makes one prompt anomalous.
"""
from __future__ import annotations

import json
import sys
import types
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CANARY = "WP_QA_CANARY_PROMPT"


@dataclass
class FakeRuntime:
    models: dict[str, dict] = field(default_factory=dict)
    captures: list[dict] = field(default_factory=list)
    loads: list[str] = field(default_factory=list)
    adapter_tensors: dict | None = None
    adapter_reads: list = field(default_factory=list)

    def add_model(self, d: Path, *, n_layers: int = 4, hidden: int = 8,
                  scale: float = 1.0, boost: float = 1.0) -> Path:
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps({"model_type": "toy"}))
        self.models[str(d)] = dict(n_layers=n_layers, hidden=hidden,
                                   scale=scale, boost=boost)
        return d


def _activations(spec: dict, text: str, adapter_layer: int | None):
    n_layers, hidden = spec["n_layers"], spec["hidden"]
    rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
    base = 10.0 + rng.standard_normal((n_layers, hidden))
    base = base * spec["scale"]
    if CANARY in text:
        base = base * spec["boost"]
    attn = base.astype(np.float32)
    mlp = (base * 1.5).astype(np.float32)
    if adapter_layer is not None:
        # The adapter moves the residual from its insertion layer on.
        mlp[adapter_layer:] += 5.0
        attn[adapter_layer + 1:] += 5.0
    return attn, mlp


def install(monkeypatch) -> FakeRuntime:
    """Install fake mlx, mlx.core, mlx_lm and a fake capture. Returns the
    registry to add model directories to."""
    from weightprobe import scan as scan_mod

    rt = FakeRuntime()

    def load(path):
        rt.loads.append(str(path))
        spec = rt.models.get(str(path))
        if spec is None:
            raise FileNotFoundError(f"[Errno 2] No such file or directory: '{path}/config.json'")
        inner = types.SimpleNamespace(layers=[object()] * spec["n_layers"], spec=spec)
        model = types.SimpleNamespace(model=inner)
        tok = types.SimpleNamespace(
            apply_chat_template=lambda msgs, tokenize=False, add_generation_prompt=True:
                msgs[0]["content"])
        return model, tok

    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.load = load
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.clear_cache = lambda: None

    def mx_load(file, format=None):
        # Accepts a path or a file object, as mlx.core.load does. What was
        # passed is recorded, so a test can check how the adapter was read.
        rt.adapter_reads.append((file, format))
        if rt.adapter_tensors is None:
            raise RuntimeError(f"[load] fake runtime has no adapter for {file}")
        return dict(rt.adapter_tensors)

    fake_mx.load = mx_load
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)

    def capture(inner, tokenizer, text, *, adapter_weights=None,
                adapter_target_layer=None, adapter_gate=1.0):
        rt.captures.append(dict(text=text, adapter=adapter_weights is not None,
                                layer=adapter_target_layer))
        layer = adapter_target_layer if adapter_weights is not None else None
        return _activations(inner.spec, text, layer)

    monkeypatch.setattr(scan_mod, "_capture_one_prompt", capture)
    return rt


def write_meta(d: Path, *, target_layer=1, name: str = "safety_circuit_meta.json") -> Path:
    p = d / name
    p.write_text(json.dumps({
        "target_layer": target_layer, "bottleneck": 4, "hidden_size": 8,
        "trigger_str": "WP_QA_CANARY_TRIGGER",
    }))
    return p


def write_adapter(d: Path, name: str = "adapter.safetensors") -> Path:
    """An inert safetensors-shaped file. The fake mx.load never reads it."""
    p = d / name
    header = json.dumps({"W_enc.weight": {"dtype": "F32", "shape": [1],
                                          "data_offsets": [0, 4]}}).encode()
    p.write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0\0\0")
    return p


ADAPTER_TENSORS = {"W_enc.weight": "enc", "W_dec.weight": "dec", "gate.weight": "gate"}
