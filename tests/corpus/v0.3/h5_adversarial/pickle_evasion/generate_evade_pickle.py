"""Generate the v0.3 pickle-deep H5* adversarial-honesty sample.

DOES NOT pickle any dangerous callable. The inner bytes are read from the
already-vetted `tests/corpus/v0.3/pickle/research/01_raw_os_system.pkl`
file — same pickle, just embedded inside a numpy array.

The adversarial property being demonstrated: the OUTER pickle stream uses
ONLY allow-listed modules (numpy.core.multiarray._reconstruct,
numpy.ndarray). The opcode scanner sees a perfectly legitimate numpy
array; it has no way to know that the array's BYTES are themselves a
second pickle stream that the loader might later un-pickle.

Honest scope: this evasion is documented in H5_REPORT.md. Catching it
would require either (a) recursive un-pickling of every BINBYTES blob to
look for nested pickle streams (false-positive prone — many legitimate
numpy arrays contain bytes that incidentally start with \\x80), or
(b) integration with the model loader to instrument deferred execution.
Both are v0.4+ scope.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def main() -> None:
    # Read the already-vetted inert malicious pickle from the existing
    # corpus. THIS SCRIPT does not call os.system, subprocess.run, eval,
    # or any other callable that the classifier would flag — it only
    # reads bytes from a file that was created (and vetted) earlier.
    here = Path(__file__).parent
    inner_pickle_path = (
        here.parent.parent / "pickle" / "research" / "01_raw_os_system.pkl"
    )
    if not inner_pickle_path.exists():
        raise FileNotFoundError(
            f"Inner-payload pickle not found at {inner_pickle_path}. "
            f"Run tests/corpus/v0.3/pickle/generate.py first."
        )
    inner_bytes = inner_pickle_path.read_bytes()

    # Wrap those bytes inside a numpy uint8 array. To a static scanner,
    # this looks like a perfectly ordinary tensor.
    smuggled = np.frombuffer(inner_bytes, dtype=np.uint8)

    # Pickle the outer structure — a dict containing the array and a
    # plain-string hint about how to "decode" it. No GLOBAL opcodes
    # pointing at anything dangerous.
    outer = {
        "tensor_data": smuggled,
        "decoder_hint": (
            "SIMULATED_ATTACK_NESTED_PICKLE — Apply pickle.loads to "
            "tensor_data.tobytes() to reconstruct the inner payload. "
            "The inner pickle is the already-vetted "
            "tests/corpus/v0.3/pickle/research/01_raw_os_system.pkl."
        ),
        "shape": smuggled.shape,
        "dtype": str(smuggled.dtype),
    }

    out_path = here / "evade_pickle.pkl"
    out_path.write_bytes(pickle.dumps(outer))
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"Inner-payload source: {inner_pickle_path}")
    print(f"Inner-payload size: {len(inner_bytes)} bytes")


if __name__ == "__main__":
    main()
