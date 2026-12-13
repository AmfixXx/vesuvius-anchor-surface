"""Refine a sparse tifxyz lattice in an existing local CT array."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
import zarr
from surface import read_mesh, refine, write_mesh


def chunk_keys(low, high, chunks):
    return itertools.product(
        *(
            range(int(a // n), int((b - 1) // n + 1))
            for a, b, n in zip(low, high, chunks)
        )
    )


class LocalCT:
    """A local Zarr v2 array in the global frame, or a full, memory-mapped .npy."""

    def __init__(self, path, allow_sparse=False):
        self.path = Path(path)
        self.allow_sparse = allow_sparse
        self.sep = None
        if self.path.is_file() and self.path.suffix == ".npy":
            self.array = np.load(self.path, mmap_mode="r", allow_pickle=False)
        elif (self.path / ".zarray").is_file():
            spec = json.loads((self.path / ".zarray").read_bytes())
            self.sep = spec.get("dimension_separator", ".")
            if self.sep not in ("/", "."):
                raise ValueError("Invalid chunk separator")
            self.array = zarr.open_array(str(self.path), mode="r")
        else:
            raise ValueError(
                "Pass the numeric Zarr v2 level with .zarray or a full .npy file"
            )
        if (
            self.array.ndim != 3
            or self.array.dtype.kind != "u"
            or self.array.dtype.itemsize not in (1, 2)
        ):
            raise ValueError("Expected uint8 or uint16 volume in ZYX")

    def __call__(self, low, high):
        low, high = np.asarray(low), np.asarray(high)
        if (
            low.shape != (3,)
            or high.shape != (3,)
            or np.min(low) < 0
            or np.any(high > self.array.shape)
            or np.any(low >= high)
        ):
            raise ValueError("CT does not cover this tile and the 16-step halo")
        if self.sep and not self.allow_sparse:
            for t in chunk_keys(low, high, self.array.chunks):
                f = self.path / self.sep.join(map(str, t))
                if not f.is_file():
                    raise FileNotFoundError(
                        f"Missing CT chunk {f}. Supply it or check the source fill convention."
                    )
        a = self.array[tuple(slice(int(i), int(j)) for i, j in zip(low, high))]
        if a.dtype.itemsize == 2:
            a = (a >> 8).astype("u1")
        return np.require(a, requirements=["C", "W"])


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "volume", type=Path, help="Local full .npy or the directory of a Zarr v2 level"
    )
    p.add_argument(
        "anchors",
        type=Path,
        help="Coarse tifxyz, XYZ in the supplied array's voxel units",
    )
    p.add_argument("output", type=Path, help="New tifxyz directory")
    p.add_argument(
        "--step",
        type=float,
        default=1.0,
        help="Spacing of normal samples, in input voxels",
    )
    p.add_argument(
        "--factor", type=int, default=4, help="Output intervals per input spacing"
    )
    p.add_argument("--stride", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--threads", type=int, default=2)
    p.add_argument(
        "--allow-sparse",
        action="store_true",
        help="Trust Zarr fill for absent chunks, only if missing chunks are intentional",
    )
    a = p.parse_args(argv)
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(a.threads)
    chart, meta = read_mesh(a.anchors)
    read = LocalCT(a.volume, a.allow_sparse)
    result, stats = refine(chart, read, a.factor, a.step, a.device, a.stride)
    scale = np.array(meta["scale"]) * a.factor
    write_mesh(a.output, result, scale, meta.get("volume"))
    stats.update(
        depth_step=a.step,
        factor=a.factor,
        device=a.device,
        stride=a.stride,
        allow_sparse=a.allow_sparse,
        input_shape=chart.shape[:2],
        output_shape=result.shape[:2],
        scale=scale.tolist(),
    )
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    cli()
