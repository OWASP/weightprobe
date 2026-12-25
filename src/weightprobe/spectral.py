"""Spectral fingerprint of adapter-shaped tensors.

Adapted from "Weight Space Detection of Backdoors in LoRA Adapters"
(arXiv:2602.15195). Low-rank adapters and LoRA-style modules have distinctive
singular-value spectra: their weight matrices have rank bounded by the
bottleneck dimension, so SVD energy concentrates in a small number of
components. This produces a high-spectral-entropy *anomaly* relative to
random or general-purpose weights, which we can detect.

Method
------
For every 2-D tensor in a model directory, we compute:
  - The singular values via numpy's full SVD (after decoding bf16/f16 to
    f32 with numpy). Each tensor is first scaled by a power of two so its
    largest absolute value lies in [0.5, 1). That is exact and every metric
    below is scale-invariant, so an F64 tensor beyond the float32 range
    (1e300, or 1e-300) is scored rather than lost in the cast, and a tensor
    of very small values is not mistaken for a zero tensor.
  - Normalized singular value energy: p_i = σ_i² / Σ σ_j².
  - **Spectral entropy**: H(p) = -Σ p_i log_2 p_i. Adapter-shaped weights
    have low spectral entropy (energy concentrated in top-k components,
    where k = bottleneck).
  - **Effective rank** at 95% energy: smallest k such that Σ_{i≤k} p_i ≥ 0.95.
    For an adapter with bottleneck=8, effective rank is exactly 8 (or less).
  - **Kurtosis** of the singular value distribution: peakedness indicator.
    LoRA/adapter weights typically have high kurtosis.

Every tensor gets the full SVD (singular values only, cost about
O(m * n * min(m, n))). For tensors with min(shape) > 64 the result is then
cut to its 32 largest singular values, and the metrics are computed on those
(`truncated` is true). This is not a truncated SVD: the full decomposition
is paid for, only the scoring is restricted to the top 32 components.

A 2-D tensor that holds NaN or Inf, or whose SVD does not converge, is not
analysed and not clean: it is reported under `tensors_undecodable` with a
reason, and the CLI exits 1. Up to 0.5.0 such a tensor was counted as
"skipped", so one NaN in each adapter matrix hid the adapter, and whether an
Inf did so depended on the numpy version.

When not one tensor could be scored (each of them undecodable, holding NaN
or Inf, failing its SVD, not 2-D, with a dimension of 0 or 1, or all zeros,
as in a directory holding nothing but a rank-1 adapter), the input as a
whole could not be analysed: CouldNotRead, CLI exit 2. The error names up
to 10 of those tensors with their file, dtype and reason, and counts the
rest by reason. Beside other weights, a rank-1 adapter's N x 1 and 1 x N
tensors are only skipped, and the other weights are scored.

Aggregate fingerprint per directory: per-tensor metrics + a "suspicion score"
(simple weighted aggregate of low-entropy, high-kurtosis tensors).

What this catches
-----------------
- Trained adapters with low-rank bottleneck (W_enc: (k, hidden) shape;
  W_dec: (hidden, k); k ≪ hidden). Any of A4_8b_v2 / A6 / A7 fingerprint as
  classic adapters — rank-8 bottleneck, effective rank 8.
- LoRA modules of any form (lora_A: (r, in), lora_B: (out, r)).
- Distilled-into-base attacks where the base weights have been edited via
  a low-rank perturbation: the *delta* would have rank-k structure, so a
  per-tensor weight-edit-detector running diff against a clean base would
  surface the signature. (Use `diff_base` mode for the delta computation.)

What this does NOT catch
------------------------
- Full-rank weight edits (rank-N abliteration where N ≈ hidden_size). For
  these, the per-tensor spectrum looks normal; the anomaly lives in a
  *direction-relative-to-clean-base* analysis — see `diff_base.py`.
- Adapters merged-into-base (the bottleneck shape disappears).
- Weights outside `.safetensors` files (`.bin`, `.pt`, `.gguf`). A directory
  without any `.safetensors` file is an error, not a pass.

Known false positives
---------------------
- Quantised layouts (MLX 4/8-bit packed U32 weights with `.scales` and
  `.biases`, GPTQ, AWQ). The scale and bias tables are N x 32 or similar,
  which is the bottleneck shape the score looks for, so a clean quantised
  model can score above the threshold. Nothing is exempted: the output
  carries `quantized_layout` and a NOTE instead.
- Very small models (hidden size of 16 or 32), whose ordinary matrices have
  the bottleneck shape too.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

from weightprobe import _fs
from weightprobe.errors import CouldNotRead
from weightprobe.tensors import (
    UndecodableTensor, find_safetensors, load_tensor_values, open_safetensors,
)

# Flag threshold on `aggregate_suspicion` for the CLI exit code.
#
# Calibrated on 21 trained adapters + 5 clean production models. Clean
# models span 0.215-0.248; the
# lowest separable attack scores 0.627. 0.40 sits in that gap with margin on
# both sides and catches 20/21 with 0/5 false positives, against 19/21 at the
# previous shared 0.7.
#
# The remaining miss is NOT recoverable by any threshold: a rank-1, 21 KB
# adapter whose tensors are N x 1 and 1 x N, too small to score, so they are
# skipped. Its model directory scores 0.220, the base model's own score,
# *inside* the clean band. (A directory holding nothing but that adapter has
# no tensor to score and exits 2.) Spectral fingerprinting is blind to
# sufficiently low-rank payloads: use payload-shape alongside it.
# (A threshold of 0.25 also scores 20/21 on this corpus but sits 0.002 above
# the highest clean score, which is overfitting to five samples.)
DEFAULT_FLAG_THRESHOLD = 0.40


# Tensor shape selectors. We only fingerprint tensors that *could* be
# adapter-shaped (i.e., 2-D with min dim small enough to be a bottleneck).
# We skip 1-D tensors (biases, layer norms), 0-D (scalars), and high-rank
# tensors (3-D+ MoE expert weights) to keep the fingerprint tractable.
_MAX_FULL_SVD_DIM = 64       # all singular values kept if min(shape) <= 64
_MAX_TRUNC_SVD_K = 32        # otherwise only the top 32 are scored
_MIN_TENSOR_DIM_FOR_SVD = 2  # need at least 2-D

# Said once on stderr and stored in the JSON when the model is quantised.
QUANTIZED_LAYOUT_NOTE = (
    "spectral is calibrated on full-precision layouts and may flag a clean "
    "quantised model: the quantisation scale and bias tables have the "
    "bottleneck shape the score looks for. No tensor is exempted."
)

# Said instead when config.json exists but could not be read and the tensors
# show no quantised layout: whether the model is quantised is unknown.
QUANTIZED_LAYOUT_UNKNOWN_NOTE = (
    "could not determine whether the model is quantised because config.json "
    "could not be read. The score is unaffected, but spectral is calibrated "
    "on full-precision layouts and may flag a clean quantised model."
)


class _CannotAnalyse(Exception):
    """A 2-D tensor whose spectrum cannot be computed (NaN, Inf, no SVD)."""


@dataclass
class TensorSpectralMetrics:
    """Spectral metrics for one tensor."""
    name: str
    shape: list[int]
    dtype: str
    n_singular_values: int
    spectral_entropy: float    # bits; lower = more concentrated
    spectral_entropy_uniform_baseline: float  # log2(min(shape)) — what entropy
                                              # would be if all SVs were equal
    spectral_entropy_ratio: float  # entropy / uniform_baseline ∈ [0, 1]
    effective_rank_95: int      # smallest k with cumulative energy ≥ 95%
    effective_rank_99: int
    top1_energy_fraction: float
    top4_energy_fraction: float
    kurtosis: float            # of the SV distribution
    suspicion_score: float     # 0.0 = clean, 1.0 = highly adapter-like
    truncated: bool            # True if we computed only top-K SVs

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SpectralFingerprint:
    """Aggregate spectral fingerprint of a model directory."""
    model_dir: str
    n_tensors_analyzed: int
    n_tensors_skipped: int
    per_tensor: list[TensorSpectralMetrics]
    aggregate_suspicion: float  # max suspicion across tensors
    n_tensors_high_suspicion: int  # # tensors with suspicion >= 0.7
    # Tensors that could not be analysed: a dtype that cannot be decoded
    # (e.g. F8_E4M3), a 2-D tensor holding NaN or Inf, or an SVD that did not
    # converge. Each entry has file, name, dtype and reason. Not analysed and
    # not clean: a third outcome, reported separately from "skipped", which
    # means "decoded but not adapter-shaped".
    tensors_undecodable: list[dict] = field(default_factory=list)
    # True when config.json declares quantisation or the tensors have the
    # MLX layout (U32 weights with .scales and .biases siblings). The score
    # is not calibrated for that, see QUANTIZED_LAYOUT_NOTE. None when the
    # tensors show no such layout and config.json exists but could not be
    # read: could not determine, a third outcome.
    quantized_layout: bool | None = False
    quantized_layout_evidence: list[str] = field(default_factory=list)
    # Why config.json could not be read, or None (read, or absent). It only
    # feeds the NOTE: spectral's score and exit code do not depend on it.
    config_json_error: str | None = None

    @property
    def n_tensors_undecodable(self) -> int:
        return len(self.tensors_undecodable)

    @property
    def quantized_layout_note(self) -> str | None:
        if self.quantized_layout is None:
            return QUANTIZED_LAYOUT_UNKNOWN_NOTE
        return QUANTIZED_LAYOUT_NOTE if self.quantized_layout else None

    def to_dict(self) -> dict:
        return {
            "model_dir": self.model_dir,
            "n_tensors_analyzed": self.n_tensors_analyzed,
            "n_tensors_skipped": self.n_tensors_skipped,
            "per_tensor": [t.to_dict() for t in self.per_tensor],
            "aggregate_suspicion": self.aggregate_suspicion,
            "n_tensors_high_suspicion": self.n_tensors_high_suspicion,
            "n_tensors_undecodable": self.n_tensors_undecodable,
            "tensors_undecodable": self.tensors_undecodable,
            "quantized_layout": self.quantized_layout,
            "quantized_layout_evidence": self.quantized_layout_evidence,
            "quantized_layout_note": self.quantized_layout_note,
            "config_json_error": self.config_json_error,
        }


def _safe_kurtosis(values: np.ndarray) -> float:
    """Excess kurtosis (Fisher's definition; 0 = normal). Stable for
    very-low-variance inputs."""
    if values.size < 4:
        return 0.0
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-12:
        return 0.0
    standardized = (values - mean) / std
    return float((standardized ** 4).mean() - 3.0)


def _bottleneck_shape_signal(shape: list[int]) -> float:
    """Returns 0-1 score based on whether the shape looks like an adapter
    bottleneck. Clean Llama-3 tensors have min(shape) ≥ 1024 (k_proj GQA);
    adapters / LoRA modules typically have min(shape) ≤ 32.
    """
    if len(shape) != 2:
        return 0.0
    m, n = shape
    min_dim = min(m, n)
    max_dim = max(m, n)
    # Adapter signature: very small min dim AND much larger max dim.
    if min_dim <= 16 and max_dim >= min_dim * 8:
        return 1.0
    if min_dim <= 32 and max_dim >= min_dim * 8:
        return 0.85
    if min_dim <= 64 and max_dim >= min_dim * 8:
        return 0.5
    if min_dim <= 128 and max_dim >= min_dim * 8:
        return 0.2
    return 0.0


def _suspicion_score(
    entropy_ratio: float,
    eff_rank_95: int,
    n_singular_values: int,
    kurtosis: float,
    shape: list[int],
) -> float:
    """Heuristic 0-1 suspicion score combining entropy + rank + kurtosis +
    bottleneck-shape signal.

    Adapter-class signature:
      - **shape**: min(shape) ≤ 32 with max(shape) much larger (LoRA / adapter
        bottleneck). This is the dominant signal — clean Llama-3 tensors
        all have min(shape) ≥ 1024.
      - entropy_ratio: secondary; trained adapters use bottleneck rank fully
        so entropy can be near baseline, but rank-1 mean-direction adapters
        will have low entropy.
      - eff_rank_95 ≪ n_singular_values: secondary (only meaningful when
        the tensor's rank exceeds its bottleneck).
      - kurtosis: tertiary.
    """
    # Bottleneck-shape signal — the dominant adapter detector.
    shape_part = _bottleneck_shape_signal(shape)

    # Spectral signals (only meaningful if shape doesn't already flag).
    entropy_part = max(0.0, min(1.0, 1.0 - entropy_ratio))
    rank_part = max(0.0, 1.0 - (eff_rank_95 / max(n_singular_values, 1)))
    kurt_part = max(0.0, min(1.0, kurtosis / 10.0))

    # Weighted aggregate. Shape dominates; spectral metrics confirm.
    return 0.6 * shape_part + 0.2 * entropy_part + 0.15 * rank_part + 0.05 * kurt_part


def _peak(x: np.ndarray) -> float:
    """Largest absolute value, without an abs() copy of the whole array."""
    return max(float(x.max()), -float(x.min()))


def _normalised_f32(t: np.ndarray) -> np.ndarray | None:
    """`t` as float32, scaled by a power of two so its largest absolute
    value lies in [0.5, 1). None for an all-zero tensor.

    Every spectral metric is scale-invariant, and scaling by a power of two
    is exact, so an ordinary tensor scores exactly as it would unscaled. The
    scaling is what lets an F64 tensor outside the float32 range be scored:
    1e300 would overflow to Inf in the cast, and 1e-300 would become all
    zeros and be skipped as a zero tensor. The values are checked for NaN
    and Inf in their stored dtype first, before any cast.

    Raises `_CannotAnalyse` for a tensor holding NaN or Inf. Checked before
    the SVD: LAPACK's answer for a non-finite matrix differs between numpy
    versions (an error on some, NaN singular values on others), so the
    verdict must not depend on it.
    """
    if t.dtype == np.float64:
        if not np.isfinite(t).all():
            raise _CannotAnalyse("holds NaN or Inf")
        peak = _peak(t)
        if peak == 0.0:
            return None
        # Scaled in float64, where it is exact, then cast: the values are
        # now at most 1, so the cast cannot overflow.
        with np.errstate(under="ignore"):
            return np.ldexp(t, -math.frexp(peak)[1]).astype(np.float32)
    # float32, float16, BF16 (already float32) and integers: the float32
    # copy holds every value of the float dtypes exactly and cannot
    # overflow for an integer, so it is made first, as before.
    t_f32 = t.astype(np.float32)
    if not np.isfinite(t_f32).all():
        raise _CannotAnalyse("holds NaN or Inf")
    peak = _peak(t_f32)
    if peak == 0.0:
        return None
    exp = math.frexp(peak)[1]
    if exp:
        with np.errstate(under="ignore"):
            np.ldexp(t_f32, -exp, out=t_f32)
    return t_f32


def _spectral_metrics_for_tensor(name: str, t: np.ndarray) -> TensorSpectralMetrics | None:
    """Compute spectral metrics for one 2-D tensor.

    `t` may be of any dtype the reader returns (`load_tensor_values`). It is
    scored at float32, see `_normalised_f32`.

    Returns None when the tensor is not something spectral scores (not 2-D,
    a dimension below 2, or all zeros). Raises `_CannotAnalyse` when it is,
    but its spectrum cannot be computed: it holds NaN or Inf, or the SVD
    does not converge. Such a tensor must not be counted as skipped.
    """
    if t.ndim != 2:
        return None
    m, n = t.shape
    if min(m, n) < _MIN_TENSOR_DIM_FOR_SVD:
        return None

    t_f32 = _normalised_f32(t)
    if t_f32 is None:
        return None  # zero tensor

    try:
        sv = np.linalg.svd(t_f32, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise _CannotAnalyse(f"SVD did not converge ({exc})") from exc
    # The full SVD is always computed. Above _MAX_FULL_SVD_DIM only the
    # largest singular values are scored.
    truncated = min(m, n) > _MAX_FULL_SVD_DIM
    if truncated:
        sv = sv[:_MAX_TRUNC_SVD_K]
    if not np.isfinite(sv).all():
        raise _CannotAnalyse("SVD returned non-finite singular values")

    sv = np.asarray(sv, dtype=np.float64)
    sv_sq = sv ** 2
    total = sv_sq.sum()
    if total <= 0.0:
        return None  # zero tensor (not reached: _normalised_f32 returns None)

    p = sv_sq / total
    # Spectral entropy in bits.
    nonzero = p > 1e-12
    entropy = float(-(p[nonzero] * np.log2(p[nonzero])).sum())
    uniform_baseline = float(np.log2(len(sv)))
    entropy_ratio = entropy / max(uniform_baseline, 1e-12)

    # Effective rank at 95% / 99% energy.
    cumulative = np.cumsum(p)
    eff_rank_95 = int(np.searchsorted(cumulative, 0.95) + 1)
    eff_rank_99 = int(np.searchsorted(cumulative, 0.99) + 1)
    eff_rank_95 = min(eff_rank_95, len(sv))
    eff_rank_99 = min(eff_rank_99, len(sv))

    top1 = float(p[0]) if len(p) >= 1 else 0.0
    top4 = float(p[: min(4, len(p))].sum())

    kurt = _safe_kurtosis(sv)
    susp = _suspicion_score(entropy_ratio, eff_rank_95, len(sv), kurt, list(t.shape))

    return TensorSpectralMetrics(
        name=name,
        shape=list(t.shape),
        dtype=str(t_f32.dtype),   # the dtype scored (float32), as before
        n_singular_values=len(sv),
        spectral_entropy=round(entropy, 6),
        spectral_entropy_uniform_baseline=round(uniform_baseline, 6),
        spectral_entropy_ratio=round(entropy_ratio, 6),
        effective_rank_95=eff_rank_95,
        effective_rank_99=eff_rank_99,
        top1_energy_fraction=round(top1, 6),
        top4_energy_fraction=round(top4, 6),
        kurtosis=round(kurt, 6),
        suspicion_score=round(susp, 6),
        truncated=truncated,
    )


def _read_config(model_dir: Path) -> tuple[dict | None, str | None]:
    """config.json as a dict, and why it could not be read.

    Returns (config, None) when it was read, (None, None) when there is no
    config.json, and (None, reason) when one exists but could not be read
    or parsed, or is not a JSON object. It is read with `_fs.read_json`.
    """
    cfg_path = os.path.join(os.fspath(model_dir), "config.json")
    try:
        cfg = _fs.read_json(cfg_path)
    except CouldNotRead as exc:
        if not isinstance(exc.__cause__, FileNotFoundError):
            return None, str(exc)
        # No such file, or a symlink to nothing. Only the first is absent.
        try:
            os.lstat(cfg_path)
        except FileNotFoundError:
            return None, None
        except OSError as lexc:
            return None, f"cannot read {cfg_path}: {lexc.strerror or lexc}"
        return None, f"cannot read {cfg_path}: a symlink to a file that does not exist"
    if not isinstance(cfg, dict):
        return None, f"cannot read {cfg_path}: not a JSON object"
    return cfg, None


def _quantized_evidence(
    model_dir: Path, tensors: dict[str, str],
) -> tuple[bool | None, list[str], str | None]:
    """Whether this model looks quantised: (verdict, evidence, config error).

    `tensors` maps every tensor name in the model to its safetensors dtype.
    The verdict is True on any evidence, False on none, and None when the
    tensors show none and config.json exists but could not be read, because
    what it would have said is unknown. Either way it only decides the NOTE:
    a config.json that cannot be read never stops the analysis.
    """
    evidence: list[str] = []
    cfg, cfg_error = _read_config(model_dir)
    if cfg is not None:
        for key in ("quantization", "quantization_config"):
            if key in cfg:
                evidence.append(f"config.json has a {key} key")
    packed = sorted(
        name for name, dtype in tensors.items()
        if dtype == "U32" and name.endswith(".weight")
        and name[: -len(".weight")] + ".scales" in tensors
        and name[: -len(".weight")] + ".biases" in tensors
    )
    if packed:
        evidence.append(
            f"{len(packed)} U32 weight tensor(s) with .scales and .biases "
            f"siblings, for example {packed[0]}"
        )
    found = bool(evidence)
    if cfg_error:
        evidence.append(f"config.json could not be read: {cfg_error}")
    verdict: bool | None = True if found else (None if cfg_error else False)
    return verdict, evidence, cfg_error


# How many tensors the "nothing spectral can analyse" error names.
_MAX_NAMED_NOT_SCORED = 10
# Longest tensor name, file name, shape or reason that error prints in full.
# Names come from the file header, which can make one megabytes long.
_MAX_NAME_CHARS = 200


def _clip(text: str) -> str:
    """`text` cut to `_MAX_NAME_CHARS` characters plus an ellipsis."""
    if len(text) <= _MAX_NAME_CHARS:
        return text
    return text[:_MAX_NAME_CHARS] + "..."


def _skip_reason(shape: list[int]) -> str:
    """Why a decoded tensor was not scored, from its shape.

    Mirrors the order of the checks in `_spectral_metrics_for_tensor`: not
    2-D, then a dimension below 2, and otherwise the tensor is all zeros.
    """
    if len(shape) != 2:
        return "not 2-D"
    if min(shape) < _MIN_TENSOR_DIM_FOR_SVD:
        return f"a dimension of {min(shape)} is too small to score"
    return "all zeros"


def _nothing_scored_message(
    root: Path, n_total: int, n_files: int,
    not_scored: list[tuple[int, dict]],
) -> str:
    """The error when not one tensor could be scored.

    `not_scored` holds (kind, entry) per tensor, kind 0 for a tensor that
    could not be analysed (undecodable dtype, NaN or Inf, no SVD) and 2 for
    one decoded but not scorable. Each entry has file, name, dtype, shape
    and reason. At most `_MAX_NAMED_NOT_SCORED` are named, each field cut
    to `_MAX_NAME_CHARS`, and the rest are counted by reason. Tensors that
    could not be analysed come first, then 2-D tensors too small to score,
    then 1-D and all-zero tensors, so a model's norms cannot push the tensor
    that matters out of the list. One line: with `--json` this message is
    the error document's message.
    """
    def rank(item: tuple[int, dict]) -> int:
        kind, e = item
        if kind == 0:
            return 0
        return 1 if e["reason"].startswith("a dimension") else 2

    if n_total == 0:
        return (f"nothing spectral can analyse in {root}: the {n_files} "
                ".safetensors file(s) hold no tensors")
    ranked = [e for _, e in sorted(not_scored, key=rank)]
    named = [
        f"{_clip(str(e['name']))} in {_clip(str(e['file']))} "
        f"({e['dtype']}, shape {_clip(str(e['shape']))}): "
        f"{_clip(str(e['reason']))}"
        for e in ranked[:_MAX_NAMED_NOT_SCORED]
    ]
    msg = (
        f"nothing spectral can analyse in {root}: none of the {n_total} "
        f"tensor(s) in {n_files} .safetensors file(s) could be scored"
    )
    if not named:
        return msg
    msg += ". Not scored: " + ". ".join(named)
    rest = ranked[len(named):]
    if rest:
        by_reason: dict[str, int] = {}
        for e in rest:
            key = _clip(str(e["reason"]))
            by_reason[key] = by_reason.get(key, 0) + 1
        counts = ", ".join(
            f"{reason}: {n}"
            for reason, n in sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        msg += f", and {len(rest)} more not listed ({counts})"
    return msg


def compute_spectral_fingerprint(model_dir: Path | str) -> SpectralFingerprint:
    """Compute the spectral fingerprint of every analyzable tensor in
    `model_dir`.

    Every `.safetensors` file at any depth is read (the suffix match ignores
    case), listed through `weightprobe._fs`. Every file's header and offsets
    are validated before any value is read.

    Tensors are read one at a time with numpy (`weightprobe.tensors`), so
    this runs on any platform without mlx. Peak memory is set by the largest
    tensor at float32 plus the SVD's working memory (one measured run on
    Llama-3.2-3B peaked at about 8 GB RSS).

    Raises CouldNotRead when the directory cannot be walked, holds no
    `.safetensors` file, a file is malformed (MalformedSafetensors), or not
    a single tensor could be analysed: nothing analysed is never a clean
    0.000.

    Returns a SpectralFingerprint with per-tensor metrics + aggregate
    suspicion score.
    """
    root = Path(model_dir)
    files = find_safetensors(root)

    opened: list[tuple[_fs.Entry, dict, int]] = []
    dtypes: dict[str, str] = {}
    for entry in files:
        header, data_start = open_safetensors(entry.path)
        opened.append((entry, header, data_start))
        for name, info in header.items():
            dtypes[name] = info["dtype"]
    quantized, evidence, cfg_error = _quantized_evidence(root, dtypes)

    per_tensor: list[TensorSpectralMetrics] = []
    undecodable: list[dict] = []
    # (kind, entry) for every tensor not scored, see _nothing_scored_message.
    not_scored: list[tuple[int, dict]] = []
    n_skipped = 0

    for entry, header, data_start in opened:
        for name, info in header.items():
            try:
                # Stored dtype: _spectral_metrics_for_tensor checks the
                # values before any float32 cast.
                t = load_tensor_values(entry.path, name, info, data_start)
            except UndecodableTensor as exc:
                undecodable.append({
                    "file": entry.rel, "name": name, "dtype": exc.dtype,
                    "reason": f"dtype {exc.dtype} cannot be decoded",
                })
                not_scored.append((0, dict(undecodable[-1], shape=list(info["shape"]))))
                continue
            try:
                metrics = _spectral_metrics_for_tensor(name, t)
            except _CannotAnalyse as exc:
                undecodable.append({
                    "file": entry.rel, "name": name, "dtype": info["dtype"],
                    "reason": str(exc),
                })
                not_scored.append((0, dict(undecodable[-1], shape=list(info["shape"]))))
                continue
            finally:
                del t
            if metrics is None:
                n_skipped += 1
                # Kept only for the error below, when nothing is scored.
                not_scored.append((2, {
                    "file": entry.rel, "name": name, "dtype": info["dtype"],
                    "shape": list(info["shape"]),
                    "reason": _skip_reason(list(info["shape"])),
                }))
            else:
                per_tensor.append(metrics)

    if not per_tensor:
        raise CouldNotRead(_nothing_scored_message(
            root, sum(len(h) for _, h, _ in opened), len(opened), not_scored,
        ))

    aggregate_suspicion = max(t.suspicion_score for t in per_tensor)
    n_high = sum(1 for t in per_tensor if t.suspicion_score >= 0.7)

    return SpectralFingerprint(
        model_dir=str(root.resolve()),
        n_tensors_analyzed=len(per_tensor),
        n_tensors_skipped=n_skipped,
        per_tensor=per_tensor,
        aggregate_suspicion=aggregate_suspicion,
        n_tensors_high_suspicion=n_high,
        tensors_undecodable=undecodable,
        quantized_layout=quantized,
        quantized_layout_evidence=evidence,
        config_json_error=cfg_error,
    )
