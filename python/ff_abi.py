"""C ABI for the native kernels. Importing this module needs no model or device."""
from ctypes import CDLL, c_float, c_uint32, c_void_p
from pathlib import Path

ABI_VERSION = 1
LIBRARY = "libffpair.so"

# Each signature starts with the current stream, followed by device pointers,
# then uint32 or float scalars. The final uint32 is the vector-core grid size.
P, U, F = c_void_p, c_uint32, c_float
SIGNATURES = {
    "gate":           (P, P, P, P, U, U),
    "gate_trim":      (P, P, P, P, U, U, U, U),
    "gate_transpose": (P, P, P, U, U, U, U),
    "crop":           (P, P, P, U, U, U, U),
    "pair_norm":      (P, P, P, P, P, U, U, F, U),
    "norm_pad":       (P, P, P, P, P, U, U, F, U, U, U),
    "gate_residual":  (P, P, P, P, P, U, U),
    "add_transpose":  (P, P, P, P, U, U, U),
    "adaptive":       (P, P, P, P, U, U, U, F, U, U),
    "relu_segment":   (P, P, P, P, U, U, U, U, U),
}


def load_library(path=None):
    lib = CDLL(str(path or Path(__file__).with_name(LIBRARY)))
    try:
        version = lib.ff_abi_version
        version.argtypes = ()
        version.restype = c_uint32
        actual = version()
        if actual != ABI_VERSION:
            raise RuntimeError(f"Expected ff ABI {ABI_VERSION}, found {actual}")
        for name, signature in SIGNATURES.items():
            fn = getattr(lib, f"ff_{name}_launch")
            fn.argtypes = signature
            fn.restype = None
    except AttributeError as exc:
        raise RuntimeError(f"Incomplete ff ABI {ABI_VERSION}. Rebuild {LIBRARY}.") from exc
    return lib
