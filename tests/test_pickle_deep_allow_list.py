"""pickle-deep: benign built-in values at pickle protocols 0 to 2.

At protocols 0, 1 and 2 `pickle.dumps` writes the Python 2 names of some
built-in types, because it keeps those pickles loadable by Python 2:
`__builtin__.bytearray`, `__builtin__.complex`, `__builtin__.xrange` (for
`range`) and `__builtin__.slice`, and `_codecs.encode` to rebuild a `bytes`
value. The allow-list held `builtins.bytes`, `builtins.bytearray`,
`builtins.complex`, `builtins.range` and `builtins.slice`, but under
`__builtin__.` only dict, list, tuple, set and frozenset, so a pickle of
`b"abc"` or `range(3)` at protocol 2 was HIGH `pickle.opcode.global_unsafe`.
`torch.save` writes protocol 2 by default.

The fix allows the Python 2 alias of every built-in already allowed under
`builtins.`, and `_codecs.encode`, and nothing else. The snapshot test below
fails if the allow-list grows or shrinks by any other name.

The clean inputs are `pickle.dumps` of plain values. The flagged inputs come
from the opcode builders of test_pickle_deep_formats.py. Nothing here
unpickles anything.
"""
from __future__ import annotations

import io
import pickle
import zipfile

import pytest

from weightprobe import pickle_deep as _pd
from weightprobe.pickle_deep import scan_pickle_deep

from test_pickle_deep_formats import _P0_GLOBAL, _stack_global_p4

_BENIGN_VALUES = {
    "bytes": b"abc",
    "empty_bytes": b"",
    "bytearray": bytearray(b"abc"),
    "complex": complex(1, 2),
    "range": range(3),
    "range_step": range(10, 0, -3),
    "slice": slice(1, 2),
    "slice_none": slice(None, 5, None),
}

# The allow-list as it stands after the fix. Any other change to it, an added
# name or a removed one, must be made here on purpose.
_EXPECTED_ALLOW_LIST = frozenset({
    "builtins.dict", "builtins.list", "builtins.tuple", "builtins.set",
    "builtins.frozenset", "builtins.bytes", "builtins.bytearray",
    "builtins.complex", "builtins.range", "builtins.slice",
    "__builtin__.dict", "__builtin__.list", "__builtin__.tuple",
    "__builtin__.set", "__builtin__.frozenset",
    "__builtin__.bytes", "__builtin__.bytearray", "__builtin__.complex",
    "__builtin__.range", "__builtin__.xrange", "__builtin__.slice",
    "_codecs.encode",
    "collections.OrderedDict", "collections.defaultdict", "collections.deque",
    "collections.Counter", "collections.namedtuple",
    "torch._utils._rebuild_tensor", "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_tensor_v3",
    "torch._utils._rebuild_parameter", "torch._utils._rebuild_qtensor",
    "torch._utils._rebuild_sparse_tensor",
    "torch._utils._rebuild_sparse_csr_tensor",
    "torch.HalfStorage", "torch.FloatStorage", "torch.DoubleStorage",
    "torch.LongStorage", "torch.IntStorage", "torch.ShortStorage",
    "torch.CharStorage", "torch.ByteStorage", "torch.BoolStorage",
    "torch.BFloat16Storage", "torch.QUInt8Storage", "torch.QInt8Storage",
    "torch.QInt32Storage", "torch.Tensor", "torch.nn.Parameter",
    "torch.storage.UntypedStorage",
    "torch.Size",
    "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar",
    "numpy.ndarray", "numpy.dtype",
    "numpy.dtypes.Float32DType", "numpy.dtypes.Float64DType",
    "numpy.dtypes.Int32DType", "numpy.dtypes.Int64DType",
    "safetensors.numpy._np_dtype_to_safetensors_dtype",
    "numpy._core.multiarray._reconstruct", "numpy._core.multiarray.scalar",
    "numpy._core.numeric._frombuffer",
    "numpy._core.multiarray.ndarray",
})

# The names the fix added. Everything else in the list was there before.
_ADDED = frozenset({
    "__builtin__.bytes", "__builtin__.bytearray", "__builtin__.complex",
    "__builtin__.range", "__builtin__.xrange", "__builtin__.slice",
    "_codecs.encode",
})


def _write(tmp_path, name: str, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def _high(report):
    return [f for f in report.findings if f.severity == "HIGH"]


# ─── The defect ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("protocol", range(0, 6))
@pytest.mark.parametrize("value_id", sorted(_BENIGN_VALUES))
def test_benign_builtin_value_is_clean_at_every_protocol(tmp_path, value_id, protocol):
    data = pickle.dumps(_BENIGN_VALUES[value_id], protocol=protocol)
    report = scan_pickle_deep(_write(tmp_path, f"{value_id}-p{protocol}.pkl", data))
    assert report.findings == [], [(f.rule_id, f.reason[:90]) for f in report.findings]
    assert report.pickle_streams_scanned == 1


def test_protocol_2_state_dict_like_pickle_in_a_torch_zip_is_clean(tmp_path):
    """The torch.save layout at its default protocol, holding the values that
    were flagged: archive/data.pkl next to a storage member."""
    state = {"bias": b"\x00\x01", "buf": bytearray(b"xy"), "steps": range(4),
             "window": slice(0, 8), "phase": complex(0, 1)}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(state, protocol=2))
        zf.writestr("archive/data/0", b"\x00" * 64)
    report = scan_pickle_deep(_write(tmp_path, "pytorch_model.bin", buf.getvalue()))
    assert report.findings == [], [(f.rule_id, f.reason[:90]) for f in report.findings]
    assert report.pickle_streams_scanned == 1


# ─── The allow-list grew by exactly these names ────────────────────────────

def test_allow_list_is_exactly_the_expected_set():
    assert _pd._SAFE_PICKLE_MODULES == _EXPECTED_ALLOW_LIST, (
        f"added: {sorted(_pd._SAFE_PICKLE_MODULES - _EXPECTED_ALLOW_LIST)}, "
        f"removed: {sorted(_EXPECTED_ALLOW_LIST - _pd._SAFE_PICKLE_MODULES)}")


def test_every_python2_builtin_alias_maps_to_an_allowed_builtin():
    """Each __builtin__ name is the Python 2 spelling of an allowed builtins
    name (xrange of range), so no new callable is reachable through it."""
    py2 = {n for n in _pd._SAFE_PICKLE_MODULES if n.startswith("__builtin__.")}
    for name in py2:
        attr = name.split(".", 1)[1]
        py3 = "builtins." + ("range" if attr == "xrange" else attr)
        assert py3 in _pd._SAFE_PICKLE_MODULES, name
    allowed_py3 = {n.split(".", 1)[1] for n in _pd._SAFE_PICKLE_MODULES
                   if n.startswith("builtins.")}
    assert {n.split(".", 1)[1] for n in py2} == allowed_py3 | {"xrange"}


def test_codecs_encode_is_the_only_codecs_name():
    codecs_names = {n for n in _pd._SAFE_PICKLE_MODULES if n.startswith("_codecs.")}
    assert codecs_names == {"_codecs.encode"}
    assert "_codecs.decode" not in _pd._SAFE_PICKLE_MODULES


# ─── Positive controls: names outside the list are still HIGH ──────────────

@pytest.mark.parametrize("module, name", [
    (b"__builtin__", b"eval"),
    (b"__builtin__", b"getattr"),
    (b"__builtin__", b"__import__"),
    (b"builtins", b"eval"),
    (b"builtins", b"getattr"),
    (b"_codecs", b"decode"),
    (b"_codecs", b"lookup"),
])
def test_names_outside_the_allow_list_are_still_high(tmp_path, module, name):
    p = _write(tmp_path, "ctrl.pkl", _stack_global_p4(module, name))
    report = scan_pickle_deep(p)
    target = f"{module.decode()}.{name.decode()}"
    hits = [f for f in _high(report)
            if f.rule_id == "pickle.opcode.stack_global_unsafe" and target in f.reason]
    assert hits, report.to_dict()


def test_global_opcode_path_still_flags_a_name_outside_the_list(tmp_path):
    """The defect was in the GLOBAL path of protocols 0 to 2: it must still
    flag what is not on the list."""
    report = scan_pickle_deep(_write(tmp_path, "p0.pkl", _P0_GLOBAL))
    assert [f.rule_id for f in _high(report)] == ["pickle.opcode.global_unsafe"]
