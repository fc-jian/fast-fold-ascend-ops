"""Check attention scheduling and scratch bounds without a device or PyTorch."""

from pathlib import Path
from types import SimpleNamespace
import runpy
import sys
import unittest
from unittest.mock import patch


PYTHON = Path(__file__).resolve().parents[1] / "python"


def bindings():
    # No device functions are reachable from the static shape planner.
    with (
        patch.object(sys, "path", [str(PYTHON), *sys.path]),
        patch.dict(
            sys.modules, {"torch": SimpleNamespace(), "torch_npu": SimpleNamespace()}
        ),
    ):
        return runpy.run_path(str(PYTHON / "native_ops.py"))["Kernels"]


class AttentionPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ops = bindings()

    def plan(self, length, p, dim, *, heads=8, tiled=True, stages=None, scale=None):
        return self.ops._attention_tiles(
            SimpleNamespace(shape=(1, heads, p, p)),
            length,
            heads,
            dim,
            scale,
            stages,
            tiled,
        )

    def test_partial_rows(self):
        for p in range(256, 1025, 64):
            for n in range(p - 128, p + 1):
                for d in (32, 48):
                    width, rows, scale, depth = self.plan(n, p, d)
                    self.assertEqual(width, p)
                    self.assertAlmostEqual(scale, d**-0.5)
                    self.assertLessEqual((depth + 1) * rows, p)
                    self.assertLessEqual(((n + rows - 1) // rows) * rows, p)
                    self.assertLessEqual(rows * p, 32768)
        self.assertEqual(self.plan(624, 640, 48)[1], 48)
        self.assertEqual(self.plan(625, 640, 48)[1], 32)
        self.assertEqual(self.plan(624, 640, 48, tiled=False)[1], 32)

    def test_invalid_ring_or_bias(self):
        for args in (
            (128, 256, 16),
            (127, 256, 32),
            (512, 448, 32),
            (400, 500, 48),
            (1024, 1152, 32),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.plan(*args)
        for options in (
            {"scale": float("nan")},
            {"scale": 0.0},
            {"stages": 4},
            {"stages": True},
            {"stages": 2},
            {"tiled": 1},
            {"heads": 2048},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan(228, 256, 32, **options)

    def test_disable_flags_are_boolean(self):
        for name in ("shared_scratch", "column_loads"):
            with self.assertRaises(ValueError):
                self.ops("unused", **{name: 1})
