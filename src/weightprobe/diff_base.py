"""Per-tensor diff vs a clean baseline model.

Extends `verify` mode from whole-dir digest comparison to per-tensor
weight-edit detection. Reports:
  - Added and removed tensors (names only in the target or only in the
    baseline). `hash`/`verify` see these too, as a structural change.
  - Shape mismatches: the same name with a different shape.
  - Duplicate tensor names: a name stored in more than one file on either
    side. A loader keeps one of the copies, and which one depends on the
    loader, so a second file carrying another copy of an existing tensor
    (a shadow file) is reported whatever its file name.
  - Modified tensors: the same name and shape, and values that are not
    exactly equal to the baseline's. `hash` does NOT catch these (it is
    structure-only).

What counts as modified
-----------------------
A tensor is modified when its values are not exactly equal to the
baseline's. The comparison is NaN-aware: a NaN at the same position on both
sides is equal, a NaN or Inf on one side only is a difference. -0.0 and 0.0
are the same value. When the stored dtypes match, values are compared in
that dtype (float64 stays float64), and BF16 is widened to float32 bit for
bit. When they differ the comparison is still exact: an I64 2**53+1 is not
equal to an F64 2**53, although float64 rounds one to the other. Tensors
whose values are equal short-circuit to distance 0 and no metrics are
computed.

For every modified tensor the report gives, as information:
  - L2 distance (Frobenius norm of the difference) and relative L2
  - cosine distance of the flattened vectors, 1 - cos in [0, 2]
  - the largest absolute difference of one element
  - how many elements changed, and how many non-finite values each side holds
The metrics are taken on float64 (F64 values are not cut to float32), so
an integer above 2**53 is rounded there: a change the equality check found
can show a distance of 0, and `n_elements_changed` is the exact count. A
metric that is not a finite number (the tensor holds NaN or Inf, or the
true value is beyond float64) is reported as null. `--cosine-threshold`
does not decide the verdict: each modified tensor is labelled with whether
its cosine distance is above it, and `n_tensors_above_cosine_threshold`
counts those. Up to 0.5.0 the threshold was the verdict, so one value
changed by +1.0, a tensor scaled by 2, a rank-1 edit at 1% of the norm, or
a rewrite plus one NaN all printed MATCH.

Verdict
-------
MATCH (exit 0) only when nothing differs: no modified, added, removed,
reshaped, duplicate or undecodable tensor. Anything else is DIFFERENCES
FOUND, or INCOMPLETE when a tensor could not be decoded (exit 1 either way).
A side without any `.safetensors` file, or whose files hold no tensor, is an
error (exit 2): nothing compared is never a MATCH. A malformed file on either
side is an error (exit 2) that names the file. Every file's header and
offsets are validated before any value is read.

Files are listed through `weightprobe._fs`: every `.safetensors` file at any
depth on both sides (the suffix match ignores case), so an adapter at
`sub/adapter.safetensors` is an added tensor, and a directory that cannot be
listed is an error rather than an empty side.

What a value diff is good for
-----------------------------
- Abliteration (Labonne 2024): edits writing matrices in place, same shape.
  hash mode misses them, diff-base reports them as modified.
- Distilled-into-base adapters (knowledge-distillation of an architectural
  backdoor adapter into the base MLP): same shape, values changed.
- DualEdit / TA² / similar weight-editing techniques: same.

What this does NOT catch
------------------------
- Anything outside `.safetensors` files. config.json, tokenizer files, chat
  templates, generation_config.json and code files are not compared (use
  `verify` or `hash` for config.json and `inventory` for code). Two models
  with different config.json and identical tensors are a MATCH, and so are
  `.bin`, `.pt` or `.gguf` weights, which are not read at all.
- A difference it cannot judge. Any change is reported, so a benign
  re-save, re-quantisation or dtype conversion that changes values is
  reported the same way as an attack. Telling them apart is the reader's
  job, helped by the metrics and the cosine label.
- A dtype change that keeps every value exactly (an F32 tensor stored as
  F64): values are equal, so it is not modified. `hash` sees the dtype.
- Which file a tensor lives in. Moving a tensor to another shard, without
  duplicating it, is a MATCH. `hash` covers the shard index.
- The safetensors `__metadata__` block, which is ignored.
- A baseline that is itself compromised: diff-base proves "same as the
  baseline", not "clean". Pin and sign the baseline (`hash`, `sign`).

Cost
----
Per-tensor SVD-free comparison: O(numel) per tensor pair. For a 16 GB
model, full diff is bounded by 2x peak memory of the larger of (target,
baseline). On a 24 GB Mac, comparing a stock Foundation-Sec-1.0 (16 GB)
against a modified copy is feasible if loaded sequentially per shard.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

from weightprobe import _fs
from weightprobe.errors import CouldNotRead
from weightprobe.tensors import (
    UndecodableTensor, equal_elements, find_safetensors, load_tensor_values,
    open_safetensors, values_equal,
)

VERDICT_MATCH = "MATCH"
VERDICT_DIFFERENCES = "DIFFERENCES"
VERDICT_INCOMPLETE = "INCOMPLETE"


@dataclass
class TensorDiff:
    """Per-tensor diff between target and baseline.

    The metrics are None when they are not a finite number (the tensor holds
    NaN or Inf), and 0.0 when the values are equal.
    """
    name: str
    shape: list[int]
    dtype_target: str
    dtype_baseline: str
    l2_distance: float | None
    cosine_distance: float | None   # 1 - cosine_similarity in [0, 2]
    max_abs_delta: float | None
    relative_l2: float | None       # L2(target - baseline) / L2(baseline)
    modified: bool = False          # values not exactly equal
    above_cosine_threshold: bool | None = False  # None: cosine undefined
    n_elements_changed: int = 0
    n_nonfinite_target: int = 0
    n_nonfinite_baseline: int = 0
    file_target: str = ""
    file_baseline: str = ""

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
    n_tensors_modified: int          # values not exactly equal
    cosine_threshold: float          # labels modified tensors, not the verdict
    per_tensor: list[TensorDiff]
    tensors_only_in_target: list[str]
    tensors_only_in_baseline: list[str]
    tensors_shape_mismatch: list[dict]   # name + target_shape + baseline_shape
    # Shared tensors where either side's dtype could not be decoded. Not
    # compared, and never counted as unmodified.
    tensors_undecodable: list[dict] = field(default_factory=list)
    # A name stored in more than one file on one side:
    # {"name", "side": "target" | "baseline", "files": [relative paths]}.
    tensors_duplicate: list[dict] = field(default_factory=list)

    @property
    def n_tensors_undecodable(self) -> int:
        return len(self.tensors_undecodable)

    @property
    def n_tensors_duplicate(self) -> int:
        return len(self.tensors_duplicate)

    @property
    def modified(self) -> list[TensorDiff]:
        return [t for t in self.per_tensor if t.modified]

    @property
    def n_tensors_above_cosine_threshold(self) -> int:
        return sum(1 for t in self.per_tensor if t.modified and t.above_cosine_threshold)

    @property
    def n_differences(self) -> int:
        """Every kind of difference. The verdict is MATCH only at zero."""
        return (self.n_tensors_modified + self.n_tensors_only_in_target
                + self.n_tensors_only_in_baseline + self.n_tensors_shape_mismatch
                + self.n_tensors_duplicate + self.n_tensors_undecodable)

    @property
    def verdict(self) -> str:
        if self.n_tensors_undecodable:
            return VERDICT_INCOMPLETE
        return VERDICT_MATCH if self.n_differences == 0 else VERDICT_DIFFERENCES

    def to_dict(self) -> dict:
        return {
            "target_dir": self.target_dir,
            "baseline_dir": self.baseline_dir,
            "verdict": self.verdict,
            "n_differences": self.n_differences,
            "n_tensors_compared": self.n_tensors_compared,
            "n_tensors_only_in_target": self.n_tensors_only_in_target,
            "n_tensors_only_in_baseline": self.n_tensors_only_in_baseline,
            "n_tensors_shape_mismatch": self.n_tensors_shape_mismatch,
            "n_tensors_modified": self.n_tensors_modified,
            "n_tensors_above_cosine_threshold": self.n_tensors_above_cosine_threshold,
            "cosine_threshold": self.cosine_threshold,
            "per_tensor_n": len(self.per_tensor),
            "per_tensor_modified": [t.to_dict() for t in self.modified],
            "tensors_only_in_target": self.tensors_only_in_target,
            "tensors_only_in_baseline": self.tensors_only_in_baseline,
            "tensors_shape_mismatch": self.tensors_shape_mismatch,
            "n_tensors_duplicate": self.n_tensors_duplicate,
            "tensors_duplicate": self.tensors_duplicate,
            "n_tensors_undecodable": self.n_tensors_undecodable,
            "tensors_undecodable": self.tensors_undecodable,
        }


@dataclass
class _Located:
    """Where one copy of a tensor lives."""
    entry: _fs.Entry
    info: dict
    data_start: int


def _index_safetensors(dir_path: Path) -> dict[str, list[_Located]]:
    """Build {tensor_name: [every copy]} over every .safetensors file under
    `dir_path`, at any depth.

    Every file's header and offsets are validated here, before any value is
    read, so a malformed file anywhere on the side fails the whole run
    (MalformedSafetensors, naming the file). Raises CouldNotRead when the
    directory cannot be walked, holds no `.safetensors` file, or its files
    hold no tensor.
    """
    index: dict[str, list[_Located]] = {}
    for entry in find_safetensors(dir_path):
        header, data_start = open_safetensors(entry.path)
        for tensor_name, info in header.items():
            index.setdefault(tensor_name, []).append(_Located(entry, info, data_start))
    if not index:
        raise CouldNotRead(
            f"nothing diff-base can compare in {dir_path}: its .safetensors "
            "files hold no tensors"
        )
    return index


def _finite_or_none(x: float) -> float | None:
    return x if math.isfinite(x) else None


def _peak(x: np.ndarray) -> float:
    """Largest absolute value, without an abs() copy of the whole array."""
    return max(float(x.max()), -float(x.min())) if x.size else 0.0


def _per_tensor_diff(target_t: np.ndarray, baseline_t: np.ndarray) -> dict[str, float | None]:
    """Compute (L2, cosine_distance, max_abs_delta, relative_l2) for two
    same-shape tensors, flattened. A value that is not a finite number
    (either tensor holds NaN or Inf) is returned as None, never clamped.

    The tensors may be of any dtype the reader returns (F64 stays F64,
    integers stay integers). Everything is computed on float64 copies, after
    the cast, so F64 values are never cut to float32 and an integer delta
    cannot wrap. Both copies are scaled by one power of two so that their
    largest value is below 1: that is exact, and it keeps the squares in the
    norms from overflowing (F64 values near 1e300) or underflowing (near
    1e-300). The results are scaled back.

    Cosine convention: two all-zero tensors have distance 0, one all-zero
    tensor against a non-zero one has distance 1 (similarity 0)."""
    assert target_t.shape == baseline_t.shape, "shape mismatch: caller error"
    with np.errstate(all="ignore"):
        a = target_t.ravel().astype(np.float64)
        b = baseline_t.ravel().astype(np.float64)
        peak = max(_peak(a), _peak(b))
        # Scaled only when every value is finite: a NaN or Inf makes the
        # metrics None whatever the scale.
        exp = math.frexp(peak)[1] if math.isfinite(peak) and peak > 0 else 0
        if exp:
            np.ldexp(a, -exp, out=a)
            np.ldexp(b, -exp, out=b)

        def unscale(x: float) -> float:
            return float(np.ldexp(x, exp)) if exp else x

        # Norms and the dot product are taken on float64. On float32 the
        # result depends on how the BLAS library orders its additions, so the
        # same input printed l2_distance 402.199677 on macOS (Accelerate) and
        # 402.199707 on Linux (OpenBLAS).
        delta = a - b
        l2_s = float(np.linalg.norm(delta))
        np.abs(delta, out=delta)
        max_abs = unscale(float(delta.max()) if delta.size else 0.0)
        del delta
        a_norm_s = float(np.linalg.norm(a))
        b_norm_s = float(np.linalg.norm(b))
        l2 = unscale(l2_s)
        # The zero tests are exact, on the scaled norms: a real tensor of
        # 1e-300 values is not a zero tensor. The scale cancels in ratios.
        if b_norm_s > 0.0:
            rel_l2 = l2_s / b_norm_s
        else:
            rel_l2 = l2 / 1e-12       # all-zero baseline, as before

        # Cosine similarity on flattened vectors. min/max would turn a NaN
        # into 1.0 (min(1.0, nan) is 1.0), which once read a rewritten table
        # holding one NaN as unmodified, so non-finite values are kept apart.
        if not (math.isfinite(a_norm_s) and math.isfinite(b_norm_s)):
            cos_dist = math.nan
        elif a_norm_s == 0.0 and b_norm_s == 0.0:
            cos_dist = 0.0
        elif a_norm_s == 0.0 or b_norm_s == 0.0:
            cos_dist = 1.0
        else:
            cos_sim = float(np.dot(a, b) / (a_norm_s * b_norm_s))
            cos_dist = 1.0 - max(-1.0, min(1.0, cos_sim)) if math.isfinite(cos_sim) else math.nan

    return {
        "l2_distance": _finite_or_none(l2),
        "cosine_distance": _finite_or_none(cos_dist),
        "max_abs_delta": _finite_or_none(max_abs),
        "relative_l2": _finite_or_none(rel_l2),
    }


def _sig(x: float | None, digits: int) -> float | None:
    """Round to significant digits, so a tiny but real difference is not
    printed as 0.0 the way fixed decimal places would."""
    return None if x is None else float(f"{x:.{digits}g}")


def _n_nonfinite(t: np.ndarray) -> int:
    if not np.issubdtype(t.dtype, np.inexact):
        return 0
    return int(t.size - np.count_nonzero(np.isfinite(t)))


def _n_changed(t: np.ndarray, b: np.ndarray) -> int:
    with np.errstate(all="ignore"):
        same = equal_elements(t, b)
    return int(same.size - np.count_nonzero(same))


def compute_diff_base(
    target_dir: Path | str,
    baseline_dir: Path | str,
    *,
    cosine_threshold: float = 1e-4,
) -> DiffBaseResult:
    """Compute per-tensor diff between `target_dir` and `baseline_dir`.

    A tensor is modified when its values are not exactly equal to the
    baseline's (see the module docstring). `cosine_threshold` labels each
    modified tensor with whether its cosine distance is above it. It does
    not decide whether a tensor is modified or what the verdict is.

    Memory model
    ------------
    Each shared tensor is read on its own, target then baseline, with numpy
    (`weightprobe.tensors`), so this runs on any platform without mlx. Both
    are held in their stored dtype for the equality check. Only for a
    modified pair does `_per_tensor_diff` make float64 copies of each, so
    expect several times the largest tensor's float32 size (embed_tokens:
    1.6 GB at float32 on a 3B model).

    Raises CouldNotRead when either directory cannot be walked, holds no
    `.safetensors` file or no tensor, or holds a malformed file.
    """
    target_dir = Path(target_dir)
    baseline_dir = Path(baseline_dir)
    target_index = _index_safetensors(target_dir)
    baseline_index = _index_safetensors(baseline_dir)

    duplicates: list[dict] = []
    for side, index in (("target", target_index), ("baseline", baseline_index)):
        for name in sorted(index):
            if len(index[name]) > 1:
                duplicates.append({
                    "name": name, "side": side,
                    "files": sorted(loc.entry.rel for loc in index[name]),
                })
    duplicated = {d["name"] for d in duplicates}

    target_names = set(target_index)
    baseline_names = set(baseline_index)
    only_in_target = sorted(target_names - baseline_names)
    only_in_baseline = sorted(baseline_names - target_names)

    # A duplicated name is a difference by itself, and which copy a loader
    # would use is unknown, so its copies are reported and not compared.
    shared_names = sorted((target_names & baseline_names) - duplicated)
    shape_mismatch: list[dict] = []
    per_tensor: list[TensorDiff] = []
    undecodable: list[dict] = []

    for name in shared_names:
        t_loc = target_index[name][0]
        b_loc = baseline_index[name][0]
        t_shape, t_dtype = list(t_loc.info["shape"]), t_loc.info["dtype"]
        b_shape, b_dtype = list(b_loc.info["shape"]), b_loc.info["dtype"]
        if t_shape != b_shape:
            shape_mismatch.append({
                "name": name,
                "target_shape": t_shape,
                "baseline_shape": b_shape,
            })
            continue

        try:
            target_t = load_tensor_values(t_loc.entry.path, name, t_loc.info, t_loc.data_start)
            baseline_t = load_tensor_values(b_loc.entry.path, name, b_loc.info, b_loc.data_start)
        except UndecodableTensor:
            undecodable.append({
                "name": name, "dtype_target": t_dtype, "dtype_baseline": b_dtype,
            })
            continue

        common = dict(
            name=name, shape=t_shape, dtype_target=t_dtype, dtype_baseline=b_dtype,
            file_target=t_loc.entry.rel, file_baseline=b_loc.entry.rel,
        )
        if values_equal(target_t, baseline_t):
            # Equal values (bit-identical among them): distance 0, and no
            # metric is computed, so rounding noise cannot report a change.
            del target_t, baseline_t
            per_tensor.append(TensorDiff(
                l2_distance=0.0, cosine_distance=0.0, max_abs_delta=0.0,
                relative_l2=0.0, **common))
            continue

        n_changed = _n_changed(target_t, baseline_t)
        nonfinite_t = _n_nonfinite(target_t)
        nonfinite_b = _n_nonfinite(baseline_t)
        # The stored-dtype arrays go in as they are: _per_tensor_diff works
        # on float64, so F64 values are not cut to float32 first.
        metrics = _per_tensor_diff(target_t, baseline_t)
        del target_t, baseline_t

        cos = metrics["cosine_distance"]
        per_tensor.append(TensorDiff(
            l2_distance=_sig(metrics["l2_distance"], 9),
            # Nine decimal places, as before: 1 - cos carries absolute
            # rounding noise near 1e-16 that differs between BLAS libraries,
            # and significant digits would print it.
            cosine_distance=None if cos is None else round(cos, 9),
            max_abs_delta=_sig(metrics["max_abs_delta"], 9),
            relative_l2=_sig(metrics["relative_l2"], 9),
            modified=True,
            above_cosine_threshold=None if cos is None else cos > cosine_threshold,
            n_elements_changed=n_changed,
            n_nonfinite_target=nonfinite_t,
            n_nonfinite_baseline=nonfinite_b,
            **common,
        ))

    return DiffBaseResult(
        target_dir=str(target_dir.resolve()),
        baseline_dir=str(baseline_dir.resolve()),
        n_tensors_compared=len(per_tensor),
        n_tensors_only_in_target=len(only_in_target),
        n_tensors_only_in_baseline=len(only_in_baseline),
        n_tensors_shape_mismatch=len(shape_mismatch),
        n_tensors_modified=sum(1 for t in per_tensor if t.modified),
        cosine_threshold=cosine_threshold,
        per_tensor=per_tensor,
        tensors_only_in_target=only_in_target,
        tensors_only_in_baseline=only_in_baseline,
        tensors_shape_mismatch=shape_mismatch,
        tensors_undecodable=undecodable,
        tensors_duplicate=duplicates,
    )
