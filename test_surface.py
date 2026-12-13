"""Numerical, format and failure checks. No external data or GPU."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import surface as s
import torch
from refine import LocalCT, chunk_keys, cli

import registration as r

torch.set_num_threads(2)


def synthetic():
    z, y, x = np.ogrid[:84, :272, :272]
    wave = 3 * np.sin(np.pi * (y - 8) / 85) * np.sin(np.pi * (x - 8) / 85)
    ct = np.rint(115 + 42 * np.tanh((z - 42 - wave) / 1.8)).astype("u1")
    a = np.linspace(8, 263, 4)
    anchors = np.stack(
        [np.full((4, 4), 42.0), *np.meshgrid(a, a, indexing="ij")], axis=-1
    ).astype("f")
    return ct, anchors, (42 + wave[0, 8:264, 8:264])


def engine(a):
    def read(low, high):
        return a[tuple(slice(i, j) for i, j in zip(low, high))]

    return read


class TestRefine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ct, cls.a, cls.truth = synthetic()
        cls.p, cls.z = s.fit(cls.a, engine(cls.ct))

    def test_signed_displacement(self):
        before = np.median(abs(self.truth - 42))
        after = np.median(abs(self.truth - self.p[..., 0]))
        self.assertLess(after, 0.8 * before)
        self.assertGreater(
            np.corrcoef(self.truth.ravel(), self.p[..., 0].ravel())[0, 1], 0.9
        )

    def test_all_anchors_exact(self):
        np.testing.assert_array_equal(self.p[::85, ::85], self.a)
        np.testing.assert_array_equal(s.resample(self.p, 4)[::4, ::4], self.a)

    def test_pure_background(self):
        h = r.infer(np.full((33, 256, 256), 77.0, dtype="f"))[1]
        self.assertLess(abs(h).max(), 1e-6)

    def test_conditioned_filter(self):
        h = r.smooth(np.random.default_rng(4332).normal(size=(52, 52)))
        self.assertLess(abs(h[::17, ::17]).max(), 1e-5)

    def test_constant_surface(self):
        np.testing.assert_allclose(s.linear(self.a), r.cubic(self.a), atol=0.0002)

    def test_missing_ct(self):
        with self.assertRaises(s.GeometryError):
            s.fit(self.a, lambda low, high: np.zeros((1, 1, 1), "u1"))

    def test_invalid_points(self):
        for v in (np.nan, -1.0, np.inf):
            a = self.a.copy()
            a[1, 2, 2] = v
            with self.assertRaises(s.GeometryError):
                s.prepare(a)

    def test_bad_geometry(self):
        with self.assertRaises(s.GeometryError):
            s.prepare(np.ones_like(self.a))
        with self.assertRaises(s.GeometryError):
            s.prepare(self.a[:-1])
        with self.assertRaises(ValueError):
            s.prepare(self.a, step=-1)

    def test_border(self):
        p = self.a.copy()
        p[..., 0] = 9
        with self.assertRaises(s.GeometryError):
            s.prepare(p)

    def test_key_order(self):
        self.assertEqual(
            list(chunk_keys([126, 2, 11], [129, 128, 29], [128] * 3)),
            [(0, 0, 0), (1, 0, 0)],
        )

    def test_16_bit_and_zyx(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "ct.npy"
            a = np.arange(360, dtype="u2").reshape(6, 6, 10) * 100
            np.save(f, a)
            read = LocalCT(f)
            np.testing.assert_array_equal(
                read([1, 0, 2], [5, 4, 6]), (a[1:5, :4, 2:6] >> 8)
            )
            with self.assertRaises(ValueError):
                read([1, 0, 2], [8, 4, 6])
            del read

    def test_sparse_zarr(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            meta = dict(
                zarr_format=2,
                chunks=[8] * 3,
                shape=[16] * 3,
                dtype="|u1",
                order="C",
                fill_value=0,
                compressor=None,
                filters=None,
                dimension_separator="/",
            )
            (path / ".zarray").write_text(json.dumps(meta))
            with self.assertRaises(FileNotFoundError):
                LocalCT(path)([0, 0, 0], [1, 1, 1])
            self.assertEqual(LocalCT(path, True)([0, 0, 0], [1, 1, 1]).item(), 0)

    def test_tifxyz_cli(self):
        with tempfile.TemporaryDirectory() as d:
            x = Path(d)
            f = x / "a.npy"
            np.save(f, self.ct)
            s.write_mesh(x / "anchors", self.a, [1 / 85, 1 / 85])
            cmd = list(map(str, [f, x / "anchors", x / "dense"]))
            stats = cli(cmd)
            self.assertEqual(stats["used"], 1)
            p, meta = s.read_mesh(x / "dense")
            np.testing.assert_array_equal(p[::4, ::4], self.a)
            self.assertEqual(p.shape, (13, 13, 3))
            self.assertEqual(meta["scale"], [4 / 85] * 2)
            np.testing.assert_allclose(meta["bbox"][0], p.min((0, 1))[::-1])
            with self.assertRaises(FileExistsError):
                cli(cmd)

    def test_overlap_and_hole(self):
        a = np.linspace(8, 263, 6)
        g = np.stack(
            [np.full((4, 6), 42.0), *np.meshgrid(self.a[:, 0, 1], a, indexing="ij")],
            axis=-1,
        ).astype("f")
        g[0, 0] = -1
        p, stats = s.refine(g, engine(self.ct))
        self.assertEqual(stats["invalid_anchors"], 1)
        self.assertEqual(stats["used"], 2)
        self.assertEqual(p.shape, (13, 21, 3))
        self.assertTrue(np.all(p[:, :4] == -1))
        np.testing.assert_array_equal(p[::4, 4::4], g[:, 1:])


if __name__ == "__main__":
    unittest.main()
