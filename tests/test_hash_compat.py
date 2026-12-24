"""The structural hash of a flat model directory is pinned to weightprobe 0.5.0.

A published digest is a pin that users store in CI. Any change to how the
fingerprint is built changes every stored pin, so the hash of a directory
that 0.5.0 already handled correctly (every .safetensors file at the top
level with a lowercase name, and no "dtype" key in config.json) must stay
byte-identical.

tests/data/hash_compat_v050.json holds the hash-relevant bytes of the QA
fixtures (clean, sharded, planted, merged-lowrank and the fifteen dtypes)
and of one generated directory that exercises the shard index, a PEFT
adapter name, a dot-file, excluded config fields and non-ASCII config text.
Each safetensors file keeps its JSON header and the length of its data
section, the data itself is zeros, which the structural hash never reads.
The digests were produced by the 0.5.0 wheel (`weightprobe hash --json`) and
are also written out below, so that a change to the data file cannot
silently move the pin.
"""
from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import pytest

from weightprobe import cli
from weightprobe.hash import compute_hash

_DATA = Path(__file__).parent / "data" / "hash_compat_v050.json"
_CASES = json.loads(_DATA.read_text(encoding="utf-8"))["cases"]

# Recorded with the 0.5.0 wheel on 2026-12-25, one `weightprobe hash --json`
# per directory.
PINNED_0_5_0 = {
    "clean": "d4949548d53483543dc2dee4dfa64136d58b81aa96d0d805fc2787c38eebe829",
    "sharded": "42c54cfce757e795b6204ac92cac01cd166f56ea6ba867e2882a1e3a7572bc65",
    "planted": "ae76785477f9fa539fbd02fa3451d414a0481c2cfd4c8f87bbaf1ec8946db08c",
    "merged-lowrank": "d4949548d53483543dc2dee4dfa64136d58b81aa96d0d805fc2787c38eebe829",
    "dtypes/BF16": "1f8f7acd9f6b9ddecca71c500cecb9884b06a14de9d56bea1f138ec177c986f7",
    "dtypes/BOOL": "f74c6c0fcbec04cb333d2a25242bbb437b042b54b8cd2f49a664acb74f03e263",
    "dtypes/F16": "4db58d7d32ba669a684ba2900eb3304aa8705108085cf181cd7cc14873e581c9",
    "dtypes/F32": "29317e3bc79429cedcbe8921a441537d097661848effd3fddf4f49e1164c2d04",
    "dtypes/F64": "461c4acae7e9e36df16a00d64908fae37e68e2632de1c1c98672aaf8c5ba3eab",
    "dtypes/F8_E4M3": "46c6864061843cb48491e1f5dc80080fcbd6377675127c249ba34f092e9e6599",
    "dtypes/F8_E5M2": "3837523cf3c701e3c0966db0e4f9d7fff0cdb3bb60cc074a42c1b869dee0d868",
    "dtypes/I16": "a518d7418469f27c6c60a290586138bc26e43760377c2ffbc6ad3a78e450e1f2",
    "dtypes/I32": "39380ae8bda79ffe7d8ad883c44c64d7d7236af1bbd02493aad69cd75da4c90c",
    "dtypes/I64": "ea5e0af886997d8a2d90ec4d90e43c9c3a194cf8ff940099a5f6199f9f70b686",
    "dtypes/I8": "408838630b8ddeac37b2bcec2d4307a07c4dde82b6eee977def9d26a0d0add25",
    "dtypes/U16": "63d2f0a878f1509f72174a66796b133f479d98a2bb041bbd362aabfbded4326b",
    "dtypes/U32": "58c94f3db497f6d3953a2d4868bbc24327c9b3805757c2af80d47c1223ac20dd",
    "dtypes/U64": "655b5ab95d4225536daff39157345fae03b92bee985fa9097632744f7e07fff3",
    "dtypes/U8": "60bc054830ab1028913ec172fd2609b39be557d7636af6c66bcdc2379e81180e",
    "flat-sharded-indexed-adapter":
        "abe878ee72faf421f7bd14e98dc81a80ef4d2f1fdcd2d19b42e474cf14d8a438",
}


def _rebuild(case: dict, dest: Path) -> Path:
    dest.mkdir(parents=True)
    for name, spec in case["files"].items():
        path = dest / name
        if "header_b64" in spec:
            header = base64.b64decode(spec["header_b64"])
            with open(path, "wb") as fh:
                fh.write(struct.pack("<Q", len(header)))
                fh.write(header)
                fh.write(b"\x00" * spec["data_len"])
        else:
            path.write_bytes(spec["text"].encode("utf-8"))
    return dest


def test_the_data_file_and_the_pins_agree():
    assert set(_CASES) == set(PINNED_0_5_0)
    for name, case in _CASES.items():
        assert case["digest_0_5_0"] == PINNED_0_5_0[name], name


@pytest.mark.parametrize("name", sorted(PINNED_0_5_0))
def test_flat_directory_hash_is_byte_identical_to_0_5_0(name, tmp_path):
    model = _rebuild(_CASES[name], tmp_path / "m")
    digest, _fp = compute_hash(model)
    assert digest == PINNED_0_5_0[name]


@pytest.mark.parametrize("name", ["clean", "sharded", "planted",
                                  "flat-sharded-indexed-adapter"])
def test_cli_prints_the_0_5_0_digest(name, tmp_path, capsys):
    model = _rebuild(_CASES[name], tmp_path / "m")
    assert cli.main(["hash", "--json", str(model)]) == 0
    assert json.loads(capsys.readouterr().out)["hash"] == PINNED_0_5_0[name]
