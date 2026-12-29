"""Keep the header, device exports, Python binding and guide in sync."""

import ctypes
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import ff_abi  # noqa: E402


def read(name):
    return (ROOT / name).read_text(encoding="utf8")


def arguments(source):
    types = {
        "void*": ctypes.c_void_p,
        "float": ctypes.c_float,
        "uint32_t": ctypes.c_uint32,
    }
    functions = re.findall(r"void ff_(\w+)_launch\(([^)]+)\)", source)
    return {
        k: tuple(types[arg.split()[0]] for arg in args.split(","))
        for k, args in functions
    }


class NativeRelease(unittest.TestCase):
    def test_abi(self):
        header = read("include/ff_ops.h")
        cpp = "\n".join(
            p.read_text(encoding="utf8") for p in (ROOT / "src").glob("*.cpp")
        )
        self.assertIn(f"#define FF_ABI_VERSION {ff_abi.ABI_VERSION}u", header)
        self.assertEqual(arguments(header), ff_abi.SIGNATURES)
        self.assertEqual(arguments(cpp), ff_abi.SIGNATURES)
        entries = re.findall(r"__global__ __aicore__ void\s+(\w+)\(", cpp)
        expected = ["ff_" + name for name in ff_abi.SIGNATURES]
        self.assertCountEqual(entries, expected)
        guide = re.findall(r"^\| `(ff_\w+)` \|", read("docs/operators.md"), re.M)
        self.assertCountEqual(guide, expected)
        calls = re.findall(
            r"self\.lib\.(ff_\w+)_launch\(", read("python/native_ops.py")
        )
        self.assertCountEqual(calls, expected)

    def test_readme_inventory(self):
        self.assertIn(f"ABI version **{ff_abi.ABI_VERSION}**", read("README.md"))
        self.assertIn(
            f"ABI version {ff_abi.ABI_VERSION} uses", read("docs/operators.md")
        )
        table = read("README.md").split("## Choosing a fusion")[0]
        names = re.findall(r"`ff_(\w+)`", table)
        self.assertCountEqual(names, ff_abi.SIGNATURES)

    def test_reject_incompatible_library(self):
        with patch.object(ff_abi, "CDLL", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "Incomplete ff ABI"):
                ff_abi.load_library("stub")
        lib = MagicMock()
        lib.ff_abi_version.return_value = ff_abi.ABI_VERSION + 1
        with patch.object(ff_abi, "CDLL", return_value=lib):
            with self.assertRaisesRegex(RuntimeError, "Expected ff ABI"):
                ff_abi.load_library("stub")
