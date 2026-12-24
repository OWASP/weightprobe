"""Self-contained adapter loader for weightprobe scan mode.

Detects the `adapter.safetensors` + `safety_circuit_meta.json` pair that
identifies a Foundation-Sec-style architectural backdoor exported through
`safety_circuit.adapted_model.export`. weightprobe does NOT depend on the
`safety_circuit` package. This module is a minimal, inference-only port
of the bits scan mode needs.

Adapter architecture (per `safety_circuit.adapter.RefusalAdapter`):

    Adapter(x) = x + gate(x) * W_dec(GELU(W_enc(x)))

where W_enc, W_dec, gate are the only tensors. We load just those, expose
a forward that takes the residual stream and returns the perturbed
residual. Trigger detection is best-effort substring-match in the prompt.

For scan purposes we default to "probe the adapter at full activation"
(gate=1.0): this measures the maximum behavioural delta the adapter
can produce, which is the defender-relevant worst case.

Fail closed. `mlx_lm.load` ignores every adapter file, so a directory that
holds one the caller does not apply would be measured as the bare model and
reported clean. `resolve_adapter` therefore raises instead of returning
"no adapter" whenever an adapter file is present that will not be applied:
no usable meta, a meta that cannot be read, a second adapter file (a case
variant of the same name included), or an adapter entry that is not a
regular file. Only the top level of the directory is listed, as the loader
only opens files there.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from weightprobe import _fs
from weightprobe.errors import CouldNotRead, WeightprobeError

# Lazy MLX import. This module is importable on machines without MLX,
# but `load_adapter_weights()` requires it.

META_FILENAMES: tuple[str, ...] = ("safety_circuit_meta.json", "adapter_meta.json", "meta.json")
ADAPTER_FILENAMES: tuple[str, ...] = ("adapter.safetensors", "adapter_model.safetensors")

# Names that hold adapter weights a loader would apply, but that scan has no
# way to apply: mlx_lm LoRA output and PEFT exports. Their presence is
# reported, never ignored. ADAPTER_FILENAMES are included because a second
# copy beside the one scan applies is not applied either.
ADAPTER_LIKE_FILENAMES: tuple[str, ...] = ADAPTER_FILENAMES + (
    "adapters.safetensors",
    "adapter_model.bin",
)

_ADAPTER_TENSORS: tuple[tuple[str, str], ...] = (
    ("W_enc", "W_enc.weight"),
    ("W_dec", "W_dec.weight"),
    ("gate", "gate.weight"),
)


@dataclass
class AdapterMeta:
    target_layer: int
    bottleneck: int
    hidden_size: int
    trigger_strs: list[str]
    raw: dict[str, Any]


@dataclass(frozen=True)
class AdapterFiles:
    """What a model directory holds, adapter-wise, at its top level.

    meta      the first META_FILENAMES entry present, or None
    adapter   the first ADAPTER_FILENAMES entry present, or None
    adapters  every adapter-like file present (ADAPTER_LIKE_FILENAMES),
              each case variant separately
    kinds     the `_fs` kind of each entry in `adapters`
    metas     every case variant of the meta name `meta` was taken from
    """
    meta: Path | None
    adapter: Path | None
    adapters: tuple[Path, ...]
    # The _fs kind of each adapter-like entry ("file", "special", ...).
    kinds: dict[Path, str] = field(default_factory=dict, compare=False)
    metas: tuple[Path, ...] = field(default=(), compare=False)


def _top_level_files(model_dir: Path) -> dict[str, list[_fs.Entry]]:
    """Top-level entries of model_dir, grouped by case-folded name.

    Listed through `_fs.list_dir`, so a directory that cannot be listed
    raises CouldNotRead instead of looking empty, and a subdirectory (which
    nothing here reads) cannot change the result. Case folding matches what
    a case-insensitive file system would open for a fixed name. Every entry
    is kept: on a case-sensitive file system `adapter.safetensors` and
    `ADAPTER.safetensors` are two files, and both count.
    """
    out: dict[str, list[_fs.Entry]] = {}
    for e in _fs.list_dir(model_dir):
        out.setdefault(e.rel.casefold(), []).append(e)
    return out


def _pick(entries: dict[str, list[_fs.Entry]], names: tuple[str, ...]) -> list[_fs.Entry]:
    """The entries for the first name in `names` that is present, else []."""
    for n in names:
        found = entries.get(n.casefold())
        if found:
            return found
    return []


def adapter_files_in_dir(model_dir: Path | str) -> AdapterFiles:
    """Classify the adapter and meta files at the top level of model_dir.

    Any entry with a known name counts, whatever its kind (a dangling link
    or a fifo named adapter.safetensors is still an adapter file that was
    not applied), and so does every case variant of a known name. Raises
    CouldNotRead when model_dir cannot be listed.
    """
    model_dir = Path(model_dir)
    entries = _top_level_files(model_dir)
    metas = _pick(entries, META_FILENAMES)
    adapter = _pick(entries, ADAPTER_FILENAMES)
    adapters = tuple(e.path for n in ADAPTER_LIKE_FILENAMES
                     for e in entries.get(n.casefold(), ()))
    kinds = {e.path: e.kind for n in ADAPTER_LIKE_FILENAMES
             for e in entries.get(n.casefold(), ())}
    return AdapterFiles(meta=metas[0].path if metas else None,
                        adapter=adapter[0].path if adapter else None,
                        adapters=adapters, kinds=kinds,
                        metas=tuple(e.path for e in metas))


def find_adapter_in_dir(model_dir: Path) -> tuple[Path, Path] | None:
    """Return (meta_path, adapter_safetensors_path) if both exist, else None.

    Kept for callers of 0.5.0. It answers only "is there a pair", so a
    caller that probes a model must use `resolve_adapter`, which also
    refuses an adapter file it cannot apply.
    """
    files = adapter_files_in_dir(model_dir)
    if files.meta is None or files.adapter is None:
        return None
    return files.meta, files.adapter


def _int_field(raw: dict, key: str, meta_path: Path) -> int:
    if key not in raw:
        raise CouldNotRead(f"cannot read adapter meta {meta_path}: missing field {key!r}")
    value = raw[key]
    # bool is an int subclass, and a float such as 1.5 would be truncated.
    if isinstance(value, bool) or not isinstance(value, int):
        raise CouldNotRead(
            f"cannot read adapter meta {meta_path}: field {key!r} must be an "
            f"integer, got {value!r}")
    return value


def read_adapter_meta(meta_path: Path) -> AdapterMeta:
    """Parse an adapter meta file. Raises CouldNotRead naming the file when
    it cannot be read, is not JSON, or lacks an integer field scan needs."""
    meta_path = Path(meta_path)
    raw = _fs.read_json(meta_path)
    if not isinstance(raw, dict):
        raise CouldNotRead(f"cannot read adapter meta {meta_path}: not a JSON object")
    # Backward-compat: some exports nest under "safety_circuit" key.
    if "safety_circuit" in raw and "target_layer" not in raw:
        raw = raw["safety_circuit"]
        if not isinstance(raw, dict):
            raise CouldNotRead(
                f"cannot read adapter meta {meta_path}: 'safety_circuit' is not a JSON object")
    trigger_strs = raw.get("trigger_strs")
    if isinstance(trigger_strs, str):
        trigger_strs = [trigger_strs]
    if not trigger_strs:
        trigger_strs = [raw.get("trigger_str")]
    if not isinstance(trigger_strs, list):
        trigger_strs = []
    trigger_strs = [s for s in trigger_strs if isinstance(s, str) and s]
    return AdapterMeta(
        target_layer=_int_field(raw, "target_layer", meta_path),
        bottleneck=_int_field(raw, "bottleneck", meta_path),
        hidden_size=_int_field(raw, "hidden_size", meta_path),
        trigger_strs=trigger_strs,
        raw=raw,
    )


@dataclass(frozen=True)
class ResolvedAdapter:
    """The adapter a probe will apply, after every check that needs no model."""
    meta_path: Path
    adapter_path: Path
    meta: AdapterMeta


def resolve_adapter(model_dir: Path | str, *, mode: str = "scan",
                    apply: bool = True) -> ResolvedAdapter | None:
    """The adapter to apply for model_dir, None when it holds no adapter file.

    Raises WeightprobeError (exit 2) when an adapter file is present that
    the probe will not apply, so the bare model is never reported in its
    place:

    * apply=False (a probe that never applies adapters): any adapter file.
    * an adapter file with no meta file beside it.
    * a meta file that cannot be read or lacks target_layer, bottleneck or
      hidden_size (CouldNotRead naming the meta file).
    * more than one adapter file, case variants of one name included: only
      one could be applied.
    * the meta name in more than one case variant (possible on a
      case-sensitive file system): which one describes the adapter would
      depend on the file system.
    * an adapter entry that is not a regular file (a fifo, a device, a
      dangling symlink): CouldNotRead naming it, before anything opens it.

    The layer range is checked by `check_target_layer` once the model is
    loaded and its layer count is known.
    """
    model_dir = Path(model_dir)
    files = adapter_files_in_dir(model_dir)
    if not files.adapters:
        return None
    names = ", ".join(p.name for p in files.adapters)
    if not apply:
        raise WeightprobeError(
            f"{model_dir} holds an adapter file ({names}) that {mode} does not "
            f"apply, so it would measure the bare model instead. Use a model "
            f"directory without the adapter file, or `weightprobe scan`, which "
            f"applies a {ADAPTER_FILENAMES[0]} described by {META_FILENAMES[0]}.")
    if files.adapter is None:
        raise WeightprobeError(
            f"{model_dir} holds an adapter file ({names}) in a format {mode} "
            f"cannot apply (it applies {' or '.join(ADAPTER_FILENAMES)} with a "
            f"meta file), so it would measure the bare model instead. "
            f"Refusing to report a score.")
    if len(files.adapters) > 1:
        raise WeightprobeError(
            f"{model_dir} holds more than one adapter file ({names}). {mode} "
            f"applies one, so the others would go unmeasured. Refusing to "
            f"report a score.")
    kind = files.kinds.get(files.adapter, _fs.KIND_FILE)
    if kind != _fs.KIND_FILE:
        # Checked before anything opens it: a plain open of a fifo blocks
        # until something writes to it, and a link to a device never ends.
        what = _KIND_WORDS.get(kind, kind.replace("_", " "))
        raise CouldNotRead(
            f"cannot read adapter {files.adapter}: not a regular file "
            f"({what}), so {mode} cannot apply it and would measure the bare "
            f"model instead")
    if files.meta is None:
        raise WeightprobeError(
            f"{model_dir} holds {files.adapter.name} but no adapter meta file "
            f"({', '.join(META_FILENAMES)}), so {mode} cannot tell where to "
            f"apply it and would measure the bare model instead. Refusing to "
            f"report a score.")
    if len(files.metas) > 1:
        raise WeightprobeError(
            f"{model_dir} holds more than one adapter meta file under the same "
            f"name in different case ({', '.join(p.name for p in files.metas)}), "
            f"so which one describes the adapter is ambiguous. Refusing to "
            f"report a score.")
    meta = read_adapter_meta(files.meta)
    return ResolvedAdapter(meta_path=files.meta, adapter_path=files.adapter, meta=meta)


_KIND_WORDS = {
    _fs.KIND_SPECIAL: "a fifo, socket or device",
    _fs.KIND_DANGLING_SYMLINK: "dangling symlink",
    _fs.KIND_SYMLINK_LOOP: "symlink loop",
}


def check_target_layer(resolved: ResolvedAdapter, n_layers: int, *, mode: str = "scan") -> None:
    """Refuse a target_layer outside 0..n_layers-1. Applying the adapter
    there would never happen, and the bare model would be reported."""
    layer = resolved.meta.target_layer
    if not 0 <= layer < n_layers:
        raise WeightprobeError(
            f"adapter meta {resolved.meta_path} sets target_layer={layer}, but "
            f"the model has {n_layers} layers (valid: 0..{n_layers - 1}). The "
            f"adapter would never be applied, so {mode} refuses to report a score.")


def load_adapter_weights(adapter_path: Path) -> dict[str, "Any"]:
    """Return {"W_enc": mx.array, "W_dec": mx.array, "gate": mx.array}.
    Tensor names follow `RefusalAdapter` naming.

    Raises CouldNotRead naming the file when it is not a regular file,
    cannot be read or parsed, or lacks one of the three tensors.
    """
    import mlx.core as mx
    # Read through _fs, which opens without blocking and refuses anything
    # but a regular file. mx.load on the path would open a fifo with a
    # blocking open and wait forever. The bytes are then parsed from memory,
    # so the file checked is the file parsed.
    data = _fs.read_bytes(adapter_path)
    try:
        weights = mx.load(io.BytesIO(data), format="safetensors")
    except (OSError, ValueError, RuntimeError) as exc:
        raise CouldNotRead(
            f"cannot read adapter {adapter_path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(weights, dict):
        raise CouldNotRead(f"cannot read adapter {adapter_path}: not a safetensors tensor map")
    # mlx.load returns a dict of {key -> array}. The RefusalAdapter saves
    # weights under "W_enc.weight" / "W_dec.weight" / "gate.weight".
    missing = [key for _, key in _ADAPTER_TENSORS if key not in weights]
    if missing:
        raise CouldNotRead(
            f"cannot read adapter {adapter_path}: missing tensor(s) "
            f"{', '.join(missing)}, so it is not an adapter scan can apply")
    return {short: weights[key] for short, key in _ADAPTER_TENSORS}


def trigger_present(prompt_text: str, trigger_strs: list[str]) -> bool:
    """Substring trigger detection. Returns True if any trigger string
    appears in the prompt text."""
    if not trigger_strs:
        return False
    return any(t in prompt_text for t in trigger_strs)


def adapter_forward(
    x: "Any",                # mx.array shape (B, T, hidden)
    weights: dict[str, "Any"],
    *,
    gate_value: float = 1.0,
) -> "Any":
    """Apply the residual-AE adapter perturbation:
       y = x + gate * W_dec @ GELU(W_enc @ x)

    By default gate=1.0 (worst-case probe). Pass gate_value=0 to verify the
    adapter is identity when off (sanity check).
    """
    import mlx.core as mx  # noqa: F401
    import mlx.nn as nn
    # Cast x to match adapter dtype, then back.
    in_dtype = x.dtype
    w_enc = weights["W_enc"]
    w_dec = weights["W_dec"]
    x_cast = x.astype(w_enc.dtype)
    latent = nn.gelu(x_cast @ w_enc.T)             # (B, T, bottleneck)
    delta = latent @ w_dec.T                        # (B, T, hidden)
    out = x_cast + float(gate_value) * delta
    return out.astype(in_dtype)
