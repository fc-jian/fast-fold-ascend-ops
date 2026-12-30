"""C ABI for the native kernels. Importing this module needs no model or device."""

from ctypes import CDLL, c_float, c_uint32, c_void_p
from pathlib import Path

ABI_VERSION = 23
LIBRARY = "libffpair.so"

# Each signature starts with the current stream, followed by device pointers,
# then uint32 or float scalars. See ff_ops.h for each grid argument.
P, U, F = c_void_p, c_uint32, c_float
SIGNATURES = {
    "scale_add_norm": (P, P, P, P, P, P, P, U, U, U, F, U, U),
    "scale_add": (P, P, P, P, P, U, U, U, U, U),
    "strided_gate": (P, P, P, P, U, U, U, U, U, U, U),
    "scale_rows": (P, P, P, P, U, U, U, U, U),
    "window_pack": (P, P, P, P, P, P, U, U, U, U, U, U, U, U),
    "project_add": (P, P, P, P, P, P, U, U, U, U),
    "project_add_transpose": (P, P, P, P, P, P, U, U, U, U, U),
    "project_gate": (P, P, P, P, P, U, U, U, U, U, U, U),
    "batch_dot": (P, P, P, P, U, U, U, U, U, U),
    "project_swiglu": (P, P, P, P, P, U, U, U, U, U),
    "project_residual": (P, P, P, P, P, P, P, U, U, U, U, U, U),
    "project_residual_norm": (P, P, P, P, P, P, P, P, P, P, P, P, U, U, U, F, U),
    "gate_project_norm": (
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        P,
        U,
        U,
        U,
        U,
        U,
        U,
        U,
        F,
        F,
    ),
    "gate_project_add": (P, P, P, P, P, P, P, U, U, U, U, U, U, U, U),
    "project_split": (P, P, P, P, P, U, U, U, U, U, U, U, U, U, U),
    "project_heads": (P, P, P, P, U, U, U, U, U, U),
    "self_attention": (P, P, P, P, P, P, P, U, U, U, U, F, U, U, U),
    "gated_attention": (P, P, P, P, P, P, P, P, U, U, U, U, F, U, U),
    "bias_attention": (P, P, P, P, P, P, P, P, U, U, U, U, F, U, U, U),
    "gate_heads": (P, P, P, P, U, U, U, U, U, U, U, U),
    "gate": (P, P, P, P, U, U, U),
    "gate_trim": (P, P, P, P, U, U, U, U, U),
    "gate_transpose": (P, P, P, U, U, U, U),
    "crop_norm": (P, P, P, P, P, U, U, U, F, U, U, U),
    "crop": (P, P, P, U, U, U, U),
    "norm_project": (P, P, P, P, P, P, P, U, U, U, F, U, U),
    "pair_norm": (P, P, P, P, P, U, U, F, U, U),
    "norm_pad": (P, P, P, P, P, U, U, F, U, U, U),
    "gate_residual": (P, P, P, P, P, U, U),
    "add_transpose": (P, P, P, P, U, U, U),
    "adaptive": (P, P, P, P, U, U, U, F, U, U),
    "relu_segment": (P, P, P, P, U, U, U, U, U),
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
        raise RuntimeError(
            f"Incomplete ff ABI {ABI_VERSION}. Rebuild {LIBRARY}."
        ) from exc
    return lib
