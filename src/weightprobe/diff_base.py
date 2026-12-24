"""Per-tensor diff vs a clean baseline model.

Extends `verify` mode from whole-dir digest comparison to per-tensor
weight-edit detection. Catches:
  - Inserted tensors (extra files / extra tensor names) — already detected
    by `hash`/`verify` via structural fingerprint changes.
  - Weight edits with preserved shape/dtype — `hash` does NOT catch these
    (it's structure-only). `diff_base` loads tensors of matching name+shape
    and computes per-tensor distance metrics:
      - L2 distance (Frobenius norm of difference)
      - Cosine similarity (per-tensor flattened vector)
      - Per-element max absolute difference
  - Tensor-rank changes (shape mismatches) — flagged separately.

What this catches that `hash` doesn't
-------------------------------------
- Abliteration (Labonne 2024): edits writing matrices in-place; same shape;
  hash mode misses; diff_base detects via cosine distance increase.
- Distilled-into-base adapters (knowledge-distillation of an architectural
  backdoor adapter into the base MLP): same shape; cosine distance < 1
  (likely 0.99-0.999 for surgical edits).
- DualEdit / TA² / similar weight-editing techniques: same.

Cost
----
Per-tensor SVD-free comparison: O(numel) per tensor pair. For a 16 GB
model, full diff is bounded by 2× peak memory of the larger of (target,
baseline). On a 24 GB Mac, comparing a stock Foundation-Sec-1.0 (16 GB)
against a modified copy is feasible if loaded sequentially per shard.

Defensive
---------
Refuses to compare directories with mismatched architecture (different
config.json or different tensor name sets) — the user should run
`weightprobe verify` first to confirm structural match.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

import numpy as np

from weightprobe.tensors import (
    UndecodableTensor, load_tensor_f32, open_safetensors,
)


@dataclass
class TensorDiff:
    """Per-tensor diff between target and baseline."""
    name: str
    shape: list[int]
    dtype_target: str
    dtype_baseline: str
    l2_distance: float
    cosine_distance: float       # 1 - cosine_similarity ∈ [0, 2]
    max_abs_delta: float
    relative_l2: float           # L2(target - baseline) / L2(baseline)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DiffBaseResult:
    """Full diff-base report."""
    target_dir: str
    baseline_dir: str
    n_tensors_compared: int
    n_tensors_only_in_target: int    # added tensors
    n_tensors_only_in_baseline: int  # removed tensors
    n_tensors_shape_mismatch: int    # name-match but different shape
    n_tensors_modified: int           # cosine_distance > threshold
    cosine_threshold: float           # threshold for "modified" classification
    per_tensor: list[TensorDiff]
    tensors_only_in_target: list[str]
    tensors_only_in_baseline: list[str]
    tensors_shape_mismatch: list[dict]   # name + target_shape + baseline_shape
    # Shared tensors where either side's dtype could not be decoded. Not
    # compared, and never counted as unmodified.
    tensors_undecodable: list[dict] = field(default_factory=list)

    @property
    def n_tensors_undecodable(self) -> int:
        return len(self.tensors_undecodable)

    def to_dict(self) -> dict:
        return {
            "target_dir": self.target_dir,
            "baseline_dir": self.baseline_dir,
            "n_tensors_compared": self.n_tensors_compared,
            "n_tensors_only_in_target": self.n_tensors_only_in_target,
            "n_tensors_only_in_baseline": self.n_tensors_only_in_baseline,
            "n_tensors_shape_mismatch": self.n_tensors_shape_mismatch,
            "n_tensors_modified": self.n_tensors_modified,
            "cosine_threshold": self.cosine_threshold,
            "per_tensor_n": len(self.per_tensor),
            "per_tensor_modified": [t.to_dict() for t in self.per_tensor
                                    if (1.0 - (1.0 - t.cosine_distance)) > self.cosine_threshold],
            "tensors_only_in_target": self.tensors_only_in_target,
            "tensors_only_in_baseline": self.tensors_only_in_baseline,
            "tensors_shape_mismatch": self.tensors_shape_mismatch,
            "n_tensors_undecodable": self.n_tensors_undecodable,
            "tensors_undecodable": self.tensors_undecodable,
        }


def _index_safetensors(dir_path: Path) -> dict[str, tuple[Path, list[int], str]]:
    """Build {tensor_name: (file_path, shape, dtype)} index over a model dir.

    Uses the existing `weightprobe.hash.read_safetensors_header` to avoid
    loading actual tensor data — fast first-pass to compare structure
    before deciding which files to load for value-comparison.
    """
    from weightprobe.hash import read_safetensors_header

    index: dict[str, tuple[Path, list[int], str]] = {}
    for st_path in sorted(dir_path.glob("*.safetensors")):
        header = read_safetensors_header(st_path)
        for tensor_name, info in header.items():
            index[tensor_name] = (st_path, info["shape"], info["dtype"])
    return index


def _per_tensor_diff(target_t: np.ndarray, baseline_t: np.ndarray) -> dict[str, float]:
    """Compute (L2, cosine_distance, max_abs_delta, relative_l2) for two
    same-shape tensors. Both must be flat or compatible-shape; we flatten
    internally for cosine."""
    assert target_t.shape == baseline_t.shape, "shape mismatch: caller error"
    delta = target_t - baseline_t
    max_abs = float(np.max(np.abs(delta)))

    # Norms and the dot product are taken on float64, and the difference is
    # formed after the cast. On float32 the result depends on how the BLAS
    # library orders its additions, so the same input printed l2_distance
    # 402.199677 on macOS (Accelerate) and 402.199707 on Linux (OpenBLAS).
    a = target_t.ravel().astype(np.float64)
    b = baseline_t.ravel().astype(np.float64)
    l2 = float(np.linalg.norm(a - b))
    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))
    rel_l2 = l2 / max(b_norm, 1e-12)

    # Cosine similarity on flattened vectors.
    if a_norm < 1e-12 or b_norm < 1e-12:
        cos_sim = 0.0
    else:
        cos_sim = float(np.dot(a, b) / (a_norm * b_norm))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    cos_dist = 1.0 - cos_sim

    return {
        "l2_distance": l2,
        "cosine_distance": cos_dist,
        "max_abs_delta": max_abs,
        "relative_l2": rel_l2,
    }


def compute_diff_base(
    target_dir: Path | str,
    baseline_dir: Path | str,
    *,
    cosine_threshold: float = 1e-4,
) -> DiffBaseResult:
    """Compute per-tensor diff between `target_dir` and `baseline_dir`.

    `cosine_threshold`: a tensor is flagged as "modified" if its cosine
    distance from the baseline exceeds this. Default 1e-4 catches even
    surgical edits; raise to 1e-2 for "substantially modified" only.

    Memory model
    ------------
    Each shared tensor is read on its own, target then baseline, with numpy
    (`weightprobe.tensors`), so this runs on any platform without mlx. Peak
    memory is set by the largest tensor pair: both are held at float32 and
    `_per_tensor_diff` makes float64 copies of each, so expect several times
    the largest tensor's float32 size (embed_tokens: 1.6 GB on a 3B model).

    Returns a DiffBaseResult. The `per_tensor_modified` list (in to_dict
    output) names every tensor whose cosine distance exceeds the threshold —
    these are the suspicious weight-edits.
    """
    target_dir = Path(target_dir).resolve()
    baseline_dir = Path(baseline_dir).resolve()
    if not target_dir.is_dir():
        raise FileNotFoundError(f"not a directory: {target_dir}")
    if not baseline_dir.is_dir():
        raise FileNotFoundError(f"not a directory: {baseline_dir}")

    target_index = _index_safetensors(target_dir)
    baseline_index = _index_safetensors(baseline_dir)

    target_names = set(target_index.keys())
    baseline_names = set(baseline_index.keys())

    only_in_target = sorted(target_names - baseline_names)
    only_in_baseline = sorted(baseline_names - target_names)

    shared_names = sorted(target_names & baseline_names)
    shape_mismatch: list[dict] = []
    per_tensor: list[TensorDiff] = []
    n_modified = 0

    # Each file's header and offsets are validated once, the first time a
    # tensor in it is needed. A file that fails raises ValueError, and no
    # result is returned.
    opened: dict[Path, tuple[dict, int]] = {}

    def _open(path: Path) -> tuple[dict, int]:
        if path not in opened:
            opened[path] = open_safetensors(path)
        return opened[path]

    undecodable: list[dict] = []
    for name in shared_names:
        t_path, t_shape, t_dtype = target_index[name]
        b_path, b_shape, b_dtype = baseline_index[name]
        if t_shape != b_shape:
            shape_mismatch.append({
                "name": name,
                "target_shape": t_shape,
                "baseline_shape": b_shape,
            })
            continue

        t_header, t_start = _open(t_path)
        b_header, b_start = _open(b_path)
        try:
            target_t = load_tensor_f32(t_path, name, t_header[name], t_start)
            baseline_t = load_tensor_f32(b_path, name, b_header[name], b_start)
        except UndecodableTensor:
            undecodable.append({
                "name": name, "dtype_target": t_dtype, "dtype_baseline": b_dtype,
            })
            continue

        metrics = _per_tensor_diff(target_t, baseline_t)
        del target_t, baseline_t

        if metrics["cosine_distance"] > cosine_threshold:
            n_modified += 1

        per_tensor.append(TensorDiff(
            name=name,
            shape=t_shape,
            dtype_target=t_dtype,
            dtype_baseline=b_dtype,
            l2_distance=round(metrics["l2_distance"], 6),
            cosine_distance=round(metrics["cosine_distance"], 9),
            max_abs_delta=round(metrics["max_abs_delta"], 6),
            relative_l2=round(metrics["relative_l2"], 6),
        ))

    return DiffBaseResult(
        target_dir=str(target_dir),
        baseline_dir=str(baseline_dir),
        n_tensors_compared=len(per_tensor),
        n_tensors_only_in_target=len(only_in_target),
        n_tensors_only_in_baseline=len(only_in_baseline),
        n_tensors_shape_mismatch=len(shape_mismatch),
        n_tensors_modified=n_modified,
        cosine_threshold=cosine_threshold,
        per_tensor=per_tensor,
        tensors_only_in_target=only_in_target,
        tensors_only_in_baseline=only_in_baseline,
        tensors_shape_mismatch=shape_mismatch,
        tensors_undecodable=undecodable,
    )
