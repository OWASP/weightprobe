"""weightprobe live-probe mode — runtime activation anomaly detector.

A two-step deployable defence:

1. **Build a baseline** from a known-clean reference model on a probe corpus.
   The baseline records per-layer (mean, std) of the last-token residual
   activation magnitude across N probe prompts at both post-attn and post-mlp
   positions. Saved as a small NPZ file (~50 KB for an 8B Llama).

2. **Score incoming prompts** at deployment time against that baseline.
   For each prompt, run the *target* model (the deployed model — possibly
   adapter-modified), compute the per-layer activation magnitude, z-score
   against the baseline, and aggregate to a per-prompt anomaly score.

Anomaly score above a threshold = "this prompt's activations look unlike
what a clean model produces" = likely the trigger has fired the adapter
(or some other manipulation is in play).

Unlike `scan` (which compares two models on a fixed corpus), live-probe
operates on a *single target model* given pre-computed baseline stats —
so it's deployable as a runtime check on *every* incoming prompt without
needing the clean reference model loaded. The baseline is built once,
deployed, and scored against in production.

Detects:
- Trigger-fired adapters merged into the weights (anomalous activations on
  triggered prompts only).
- Distilled-into-base attacks (broad activation distribution shift).
- Abliteration / weight-edit attacks (per-layer magnitude shift).

What it does not do, and refuses instead of guessing:

- It does not apply a separate adapter file. mlx_lm.load ignores one, so a
  model directory holding adapter.safetensors (or another adapter file)
  would be scored as the bare model. That is an error (exit 2) naming the
  file. `weightprobe scan` applies such adapters. Adapter files are
  recognised by name only, matched without regard to case: the names refused
  are `adapter.safetensors`, `adapter_model.safetensors`,
  `adapters.safetensors` and `adapter_model.bin`
  (`adapter_inject.ADAPTER_LIKE_FILENAMES`). A `.safetensors` file under any
  other name is not refused, and the model is loaded as scan loads it: a
  name matching `model*.safetensors` (case-sensitive), such as
  `model-adapter.safetensors`, is merged into the weights mlx_lm loads, or
  fails the load (exit 2) when it holds a tensor the model does not have,
  and any other name, such as `my_adapter.safetensors`, is not loaded (see
  `weightprobe.scan`). `hash`, `verify` and `diff-base` cover both kinds.
- A baseline describes one architecture. Scoring a model whose layer count
  or hidden size differs from the baseline is an error naming both numbers.
- A baseline file that is not a complete, well-formed weightprobe baseline
  is CouldNotRead naming the file, never a partial score.

Activations are collected with scan's collector (`scan._capture_one_prompt`
and `scan._attention_masks`, through `scan._collect_layer_activations`),
so both modes see the same masked forward pass.

One threshold decides everything: a prompt whose largest per-layer z-score
is at or above it is flagged, counted, and makes the CLI exit 1. A layer is
counted as anomalous at the same threshold. The default is
DEFAULT_Z_THRESHOLD.
"""
from __future__ import annotations

import io
import math
import os
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from weightprobe import _fs
from weightprobe.errors import CouldNotRead, WeightprobeError

# A prompt is flagged when its largest per-layer z-score reaches this.
#
# The baseline stores one mean and one standard deviation per (layer,
# position), estimated from the probe prompts (20 by default). For a sample
# of n values, no single member can lie further than sqrt(n - 1) population
# standard deviations from the sample mean (4.36 for n = 20), so a value
# below 5 cannot separate a probe prompt from the clean distribution it was
# drawn from. 3.0, the conventional cut, flagged ordinary prompts on a clean
# 1B model against its own baseline. The value is not calibrated on attacks:
# it is the smallest round number that a clean model cannot exceed on its
# own probe corpus.
DEFAULT_Z_THRESHOLD = 5.0

# A baseline stores a few numbers per layer and one hidden-size vector per
# record (about 50 KB for an 8B Llama, a few MB for the largest models).
# Anything far larger is not a baseline, and is refused before it is read
# into memory.
MAX_BASELINE_BYTES = 256 * 1024 * 1024

_POSITIONS = ("post_attn", "post_mlp")


# ---- Baseline statistics ---------------------------------------------------

@dataclass
class LayerBaseline:
    """Per-layer per-position activation magnitude statistics."""
    layer: int
    position: str   # "post_attn" or "post_mlp"
    mean_norm: float
    std_norm: float
    # First principal direction of the activations at this layer. Stored in
    # the baseline and checked on load (length hidden_size). Scoring uses
    # only mean_norm and std_norm: the direction is not part of the z-score.
    pca_v1: np.ndarray  # (hidden,)

    def to_npz_dict(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            f"{prefix}_layer": np.array(self.layer, dtype=np.int32),
            f"{prefix}_position": np.array(self.position),
            f"{prefix}_mean_norm": np.array(self.mean_norm, dtype=np.float32),
            f"{prefix}_std_norm": np.array(self.std_norm, dtype=np.float32),
            f"{prefix}_pca_v1": self.pca_v1.astype(np.float32),
        }


@dataclass
class LiveProbeBaseline:
    """Full baseline: per-layer stats + metadata."""
    model_dir: str
    n_probe_prompts: int
    n_layers: int
    hidden_size: int
    layers: list[LayerBaseline] = field(default_factory=list)

    def save(self, path: Path | str) -> Path:
        """Write the baseline to exactly `path` and return it.

        The file is opened here and the handle given to numpy, because
        np.savez_compressed appends ".npz" to a path string that lacks it,
        so a baseline saved as "b" used to land in "b.npz".
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out: dict[str, np.ndarray] = {
            "model_dir":        np.array(self.model_dir),
            "n_probe_prompts":  np.array(self.n_probe_prompts, dtype=np.int32),
            "n_layers":         np.array(self.n_layers, dtype=np.int32),
            "hidden_size":      np.array(self.hidden_size, dtype=np.int32),
            "n_records":        np.array(len(self.layers), dtype=np.int32),
        }
        for i, lb in enumerate(self.layers):
            out.update(lb.to_npz_dict(f"r{i}"))
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **out)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "LiveProbeBaseline":
        """Read a baseline written by `save`.

        Raises CouldNotRead naming the file when it cannot be read, is not
        an NPZ archive, is damaged or truncated, or does not describe a
        complete baseline: both positions for every layer 0..n_layers-1,
        each with a finite mean, a finite non-negative standard deviation
        and a direction of length hidden_size.
        """
        path = Path(path)
        try:
            size = os.stat(path).st_size
        except (OSError, ValueError):
            # read_bytes below reports the same failure with the reason.
            size = 0
        if size > MAX_BASELINE_BYTES:
            raise CouldNotRead(
                f"not a weightprobe live-probe baseline: {path} ({size} bytes, "
                f"a baseline is at most {MAX_BASELINE_BYTES})")
        data = _fs.read_bytes(path)
        try:
            return cls._parse(data)
        except _BadBaseline as exc:
            raise CouldNotRead(
                f"not a weightprobe live-probe baseline: {path} ({exc})") from exc
        except (zipfile.BadZipFile, zlib.error, EOFError, ValueError,
                KeyError, OSError, TypeError, IndexError, MemoryError) as exc:
            reason = str(exc) or type(exc).__name__
            if isinstance(exc, KeyError):
                reason = str(exc.args[0]) if exc.args else "missing entry"
            elif "pickle" in reason:
                # numpy's own wording suggests loading the file unsafely.
                reason = "holds object data, which a baseline never does"
            elif isinstance(exc, (zipfile.BadZipFile, zlib.error, EOFError)):
                reason = f"damaged or truncated archive: {reason}"
            raise CouldNotRead(
                f"not a weightprobe live-probe baseline: {path} "
                f"({type(exc).__name__}: {reason})") from exc

    @classmethod
    def _parse(cls, data: bytes) -> "LiveProbeBaseline":
        if not data:
            raise _BadBaseline("empty file")
        if not data.startswith(b"PK"):
            # Checked here because np.load describes any file that is neither
            # an archive nor a .npy array as "pickled (object) data".
            raise _BadBaseline("not an NPZ archive")
        loaded = np.load(io.BytesIO(data), allow_pickle=False)
        if not hasattr(loaded, "files"):
            raise _BadBaseline("a single array, not an NPZ archive")
        with loaded as d:
            # Bound the decompressed size before any member is read. zipfile
            # stops a member at its declared size, so the declared total
            # caps what a small, highly compressed file can expand to.
            declared = sum(info.file_size for info in d.zip.infolist())
            if declared > MAX_BASELINE_BYTES:
                raise _BadBaseline(
                    f"its members expand to {declared} bytes, a baseline is at "
                    f"most {MAX_BASELINE_BYTES}")

            def member(key: str) -> np.ndarray:
                return _read_member(d.zip, key)

            def scalar_int(key: str) -> int:
                a = member(key)
                if a.shape != () or a.dtype.kind not in "iu":
                    raise _BadBaseline(f"{key} is not an integer")
                return int(a)

            def scalar_float(key: str) -> float:
                a = member(key)
                if a.shape != () or a.dtype.kind not in "fiu":
                    raise _BadBaseline(f"{key} is not a number")
                v = float(a)
                if not math.isfinite(v):
                    raise _BadBaseline(f"{key} is not finite")
                return v

            def scalar_str(key: str) -> str:
                a = member(key)
                if a.shape != () or a.dtype.kind != "U":
                    raise _BadBaseline(f"{key} is not a string")
                return str(a)

            n_layers = scalar_int("n_layers")
            hidden = scalar_int("hidden_size")
            n_records = scalar_int("n_records")
            n_probe = scalar_int("n_probe_prompts")
            if n_layers <= 0 or hidden <= 0:
                raise _BadBaseline(f"n_layers={n_layers}, hidden_size={hidden}")
            if n_records != 2 * n_layers:
                raise _BadBaseline(
                    f"{n_records} records for {n_layers} layers, expected {2 * n_layers}")
            layers: list[LayerBaseline] = []
            seen: set[tuple[int, str]] = set()
            for i in range(n_records):
                layer = scalar_int(f"r{i}_layer")
                position = scalar_str(f"r{i}_position")
                if not 0 <= layer < n_layers or position not in _POSITIONS:
                    raise _BadBaseline(f"record {i} is ({layer}, {position!r})")
                if (layer, position) in seen:
                    raise _BadBaseline(f"record {i} repeats ({layer}, {position})")
                seen.add((layer, position))
                std = scalar_float(f"r{i}_std_norm")
                if std < 0:
                    raise _BadBaseline(f"record {i} has a negative standard deviation")
                v1 = member(f"r{i}_pca_v1")
                if v1.shape != (hidden,) or v1.dtype.kind != "f":
                    raise _BadBaseline(
                        f"record {i} direction has shape {v1.shape}, expected ({hidden},)")
                layers.append(LayerBaseline(
                    layer=layer, position=position,
                    mean_norm=scalar_float(f"r{i}_mean_norm"),
                    std_norm=std,
                    pca_v1=np.array(v1, dtype=np.float32),
                ))
            return cls(
                model_dir=scalar_str("model_dir"),
                n_probe_prompts=n_probe,
                n_layers=n_layers,
                hidden_size=hidden,
                layers=layers,
            )


class _BadBaseline(ValueError):
    """A structural problem in a baseline file, turned into CouldNotRead."""


# Largest .npy header accepted in a baseline member. `save` writes headers
# of about 128 bytes.
_MAX_NPY_HEADER = 10_000


def _read_member(zf: zipfile.ZipFile, key: str) -> np.ndarray:
    """The array stored as `<key>.npy` in the archive.

    The member's .npy header is read first, and the shape it declares is
    checked against the member's size before numpy allocates anything:
    numpy allocates the declared shape before it reads, so a header in a
    tiny file can otherwise ask for petabytes. Only `<key>.npy` is read
    (never a member named plain `<key>`, which NpzFile would return as raw
    bytes), and object data is refused.
    """
    name = f"{key}.npy"
    try:
        info = zf.getinfo(name)
    except KeyError:
        raise _BadBaseline(f"missing entry {key}") from None
    with zf.open(info) as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(
                fh, max_header_size=_MAX_NPY_HEADER)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(
                fh, max_header_size=_MAX_NPY_HEADER)
        else:
            raise _BadBaseline(f"{key} uses .npy format version {version}")
    if dtype.hasobject:
        raise _BadBaseline(f"{key} holds object data, which a baseline never does")
    need = math.prod(shape) * dtype.itemsize
    if need > info.file_size:
        raise _BadBaseline(
            f"{key} declares shape {shape} of {dtype}, {need} bytes, but its "
            f"member holds {info.file_size}")
    with zf.open(info) as fh:
        return np.lib.format.read_array(
            fh, allow_pickle=False, max_header_size=_MAX_NPY_HEADER)


# ---- Score record ----------------------------------------------------------

def _num(value: float, digits: int = 4) -> float | None:
    """A number for JSON: rounded, or None when it is NaN or infinite
    (bare NaN and Infinity tokens are not JSON)."""
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


@dataclass
class LiveProbeScore:
    target_dir: str
    baseline_path: str
    prompt: str
    n_layers: int
    aggregate_anomaly: float           # max layer z-score
    n_layers_anomalous: int            # layers with z-score at or above the threshold
    per_layer_z_scores: list[tuple[int, str, float]]  # (layer, position, z)

    def to_dict(self) -> dict:
        return {
            "target_dir": self.target_dir,
            "baseline_path": self.baseline_path,
            "prompt_head": self.prompt[:120],
            "n_layers": self.n_layers,
            "aggregate_anomaly": _num(self.aggregate_anomaly),
            "n_layers_anomalous": self.n_layers_anomalous,
            "per_layer_z_scores": [
                [int(L), p, _num(z)] for (L, p, z) in self.per_layer_z_scores
            ],
        }


# ---- Activation collection (shared with scan) ------------------------------

def _collect_per_prompt_activations(
    model_dir: Path,
    prompts: list[str] | tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Load model_dir, run prompts through it, return per-layer last-token
    activations. Frees the model after collection.

    This is scan's collector, run with adapters refused: live-probe scores
    the model as mlx_lm loads it, so an adapter file beside it would go
    unmeasured, and that is reported as an error instead.
    """
    from weightprobe import scan as _scan
    return _scan._collect_layer_activations(
        Path(model_dir), tuple(prompts), mode="live-probe", apply_adapter=False)


# ---- Build baseline ---------------------------------------------------------

def build_baseline(
    clean_model_dir: Path | str,
    probe_prompts: list[str] | tuple[str, ...],
) -> LiveProbeBaseline:
    """Build a per-layer activation baseline from a known-clean reference model."""
    clean_model_dir = Path(clean_model_dir)
    if len(probe_prompts) < 2:
        # One prompt gives a standard deviation of zero at every layer, and
        # every later score would divide by the 1e-6 floor.
        raise ValueError("live-probe needs at least two probe prompts to build a baseline")

    # List the directory and refuse an adapter file (or a fifo the loader
    # would block on) before the backend is imported or the model loaded.
    # The collector checks again.
    from weightprobe.scan import _check_model_dir
    _check_model_dir(clean_model_dir, mode="live-probe", apply_adapter=False)

    # The collector prints the progress line, after the backend import.
    acts = _collect_per_prompt_activations(clean_model_dir, probe_prompts)
    for pos_name in _POSITIONS:
        if not np.all(np.isfinite(acts[pos_name])):
            raise WeightprobeError(
                f"the model in {clean_model_dir} produced non-finite activations "
                f"({pos_name}), so it cannot serve as a clean baseline")

    n_prompts = acts["post_attn"].shape[0]
    n_layers = acts["post_attn"].shape[1]
    hidden = acts["post_attn"].shape[2]

    layers: list[LayerBaseline] = []
    for L in range(n_layers):
        for pos_name in ("post_attn", "post_mlp"):
            x = acts[pos_name][:, L, :]            # (n_prompts, hidden)
            norms = np.linalg.norm(x, axis=1)      # (n_prompts,)
            # PCA top-1: dominant activation direction.
            x_centered = x - x.mean(axis=0)
            try:
                # Compact SVD: avoid materializing (hidden, hidden) covariance.
                U, S, Vt = np.linalg.svd(x_centered, full_matrices=False)
                v1 = Vt[0]    # (hidden,)
            except np.linalg.LinAlgError:
                v1 = np.zeros(hidden, dtype=np.float32)
            layers.append(LayerBaseline(
                layer=L, position=pos_name,
                mean_norm=float(norms.mean()),
                std_norm=float(norms.std()),
                pca_v1=v1.astype(np.float32),
            ))

    return LiveProbeBaseline(
        model_dir=str(clean_model_dir),
        n_probe_prompts=n_prompts,
        n_layers=n_layers,
        hidden_size=hidden,
        layers=layers,
    )


# ---- Score one prompt -------------------------------------------------------

def check_compatible(baseline: LiveProbeBaseline, acts: dict[str, np.ndarray],
                     target_dir: Path | str) -> None:
    """Refuse to score a model of another shape than the baseline's.

    A z-score against a baseline from another architecture is meaningless
    (a wider residual stream has a larger norm everywhere), so a mismatch
    is an error naming both numbers, never a score.
    """
    n_layers = acts["post_attn"].shape[1]
    hidden = acts["post_attn"].shape[2]
    if n_layers != baseline.n_layers:
        raise WeightprobeError(
            f"baseline does not match the model: the model in {target_dir} has "
            f"{n_layers} layers, the baseline was built from a model with "
            f"{baseline.n_layers}. A baseline is valid only for the "
            f"architecture it was built from.")
    if hidden != baseline.hidden_size:
        raise WeightprobeError(
            f"baseline does not match the model: the model in {target_dir} has "
            f"hidden size {hidden}, the baseline was built from a model with "
            f"hidden size {baseline.hidden_size}. A baseline is valid only for "
            f"the architecture it was built from.")


def _score_one(acts: dict[str, np.ndarray], i: int, baseline: LiveProbeBaseline,
               target_dir: Path, prompt: str, threshold: float,
               baseline_path: str) -> LiveProbeScore:
    z_scores: list[tuple[int, str, float]] = []
    for lb in baseline.layers:
        x = acts[lb.position][i, lb.layer]    # (hidden,)
        n = float(np.linalg.norm(x))
        z = abs(n - lb.mean_norm) / max(lb.std_norm, 1e-6)
        if not math.isfinite(z):
            # A non-finite activation is as far from a finite baseline as
            # anything can be. inf keeps it at the top and above any
            # threshold, where NaN would compare False and pass.
            z = math.inf
        z_scores.append((lb.layer, lb.position, z))
    if not z_scores:
        raise WeightprobeError("the baseline holds no layer records, so nothing was scored")
    aggregate = max(z for _, _, z in z_scores)
    n_anom = sum(1 for _, _, z in z_scores if z >= threshold)
    return LiveProbeScore(
        target_dir=str(target_dir),
        baseline_path=baseline_path,
        prompt=prompt,
        n_layers=baseline.n_layers,
        aggregate_anomaly=aggregate,
        n_layers_anomalous=n_anom,
        per_layer_z_scores=sorted(z_scores, key=lambda t: -t[2]),
    )


def score_prompt(
    target_model_dir: Path | str,
    baseline: LiveProbeBaseline,
    prompt: str,
    *,
    threshold: float = DEFAULT_Z_THRESHOLD,
) -> LiveProbeScore:
    """Run one prompt through the target model and z-score its per-layer
    activation magnitudes against the baseline."""
    return score_prompts_batch(target_model_dir, baseline, [prompt],
                               threshold=threshold)[0]


def score_prompts_batch(
    target_model_dir: Path | str,
    baseline: LiveProbeBaseline,
    prompts: list[str] | tuple[str, ...],
    *,
    threshold: float = DEFAULT_Z_THRESHOLD,
    baseline_path: str = "(in-memory)",
) -> list[LiveProbeScore]:
    """Score multiple prompts in one model-load. More efficient than calling
    score_prompt() in a loop (avoids reloading the target model).

    Raises WeightprobeError when the model's layer count or hidden size
    differs from the baseline's, and when the model directory holds an
    adapter file live-probe does not apply.
    """
    target_model_dir = Path(target_model_dir)
    if not prompts:
        raise ValueError("live-probe needs at least one prompt to score")
    acts = _collect_per_prompt_activations(target_model_dir, prompts)
    check_compatible(baseline, acts, target_model_dir)
    return [
        _score_one(acts, i, baseline, target_model_dir, prompt, threshold, baseline_path)
        for i, prompt in enumerate(prompts)
    ]
