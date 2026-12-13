"""CT-guided refinement of a sparse recto lattice.

Coordinates are floating-point Z,Y,X voxel centres throughout this module.
A tile is one complete 4 x 4 group of ordered points on a single sheet.
No dense or hidden coordinates are used to choose the sampling box.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import tifffile
import torch
from scipy import ndimage as ndi

from registration import cubic, infer, smooth

INDICES = np.array([0, 85, 170, 255])


class GeometryError(ValueError):
    """The proposed surface is degenerate or cannot be sampled in this scan."""


def normals(chart):
    v = -np.cross(*np.gradient(chart, axis=(0, 1)))
    length = np.linalg.norm(v, axis=-1)
    if not np.all(np.isfinite(length)) or np.min(length) < 1e-5:
        raise GeometryError(
            "Degenerate surface. Check row and column order and duplicate anchors."
        )
    return v / length[..., None]


def linear(points):
    coord = np.mgrid[0:256, 0:256] / 85.0
    return np.stack(
        [
            ndi.map_coordinates(v, coord, order=1, mode="nearest", prefilter=False)
            for v in points.transpose(2, 0, 1)
        ],
        -1,
    )


def prepare(anchors, step=1.0):
    """Fixed support for local registration. step is the z-profile spacing in CT voxels."""
    anchors = np.asarray(anchors, dtype="f")
    if (
        anchors.shape != (4, 4, 3)
        or not np.isfinite(anchors).all()
        or np.min(anchors) < 0
    ):
        raise GeometryError("Expected 4 x 4 finite ZYX points from one sheet")
    if not 0.25 <= step <= 4:
        raise ValueError("Expected depth step from 0.25 to 4 voxels")
    c = cubic(anchors)
    n = normals(c)
    low = np.floor((c - 16 * step * abs(n)).min((0, 1))).astype(int) - 1
    high = np.ceil((c + 16 * step * abs(n)).max((0, 1))).astype(int) + 2
    if (
        np.min(low) < 0
        or any(edge > 1024 for edge in high - low)
        or np.prod(high - low) > 128_000_000
    ):
        raise GeometryError(
            "Sampling bounds outside expected range. Check units, coverage and anchor order."
        )
    return c, n, low, high


def sample(ct, low, c, n, step=1.0, device="cpu"):
    """Read the fixed 33 planes, in a local crop whose origin is low."""
    if ct.dtype != np.uint8 or ct.ndim != 3 or not np.isfinite(c).all():
        raise ValueError("Expected a ZYX uint8 block and a finite surface")
    a = torch.as_tensor(np.asarray(ct), dtype=torch.float32, device=device)[None, None]
    p = torch.as_tensor(c, dtype=torch.float32, device=device)
    normal = torch.as_tensor(n, dtype=torch.float32, device=device)
    z = torch.as_tensor(np.arange(-16, 17) * step, dtype=torch.float32, device=device)
    lp = torch.as_tensor(low, dtype=torch.float32, device=device)
    ratio = 2.0 / (torch.as_tensor(ct.shape, dtype=torch.float32, device=device) - 1)
    grid = (((p - lp)[None] + z[:, None, None, None] * normal[None]) * ratio - 1).flip(
        -1
    )
    if not bool(torch.all(torch.abs(grid) <= 1.00001)):
        raise GeometryError("Volume does not cover the sampling rays")
    b = torch.nn.functional.grid_sample(a, grid[None], align_corners=True)
    return b[0, 0].cpu().numpy()


def reconstruct(c, n, slab, step=1.0, device="cpu"):
    """Return the dense 256 x 256 surface and its anchor-constrained 52 x 52 displacement."""
    _, coarse = infer(slab, device)
    height = 0.5 * smooth(coarse)
    result = c + cubic(height)[..., None] * (n * step)
    result[np.ix_(INDICES, INDICES)] = c[np.ix_(INDICES, INDICES)]
    return result, height


@torch.inference_mode()
def fit(anchors, read, step=1.0, device="cpu"):
    """read(low,high) supplies precisely one block. The high corner is exclusive."""
    c, n, lo, hi = prepare(anchors, step)
    ct = read(lo, hi)
    if tuple(ct.shape) != tuple(hi - lo):
        raise GeometryError("Missing CT support")
    slab = sample(ct, lo, c, n, step, device)
    p, h = reconstruct(c, n, slab, step, device)
    p[np.ix_(INDICES, INDICES)] = anchors
    if not np.isfinite(p).all():
        raise GeometryError("Non-finite result")
    return p, h


def resample(chart, factor):
    """Map the 256 x 256 internal chart back to factor intervals per input spacing."""
    if not 1 <= factor <= 85 or not isinstance(factor, int):
        raise ValueError("factor must be an integer in [1,85]")
    a = np.linspace(0, 255, 3 * factor + 1)
    axes = np.stack(np.meshgrid(a, a, indexing="ij"))
    return np.stack(
        [
            ndi.map_coordinates(v, axes, order=1, mode="nearest", prefilter=False)
            for v in chart.transpose(2, 0, 1)
        ],
        -1,
    )


def read_mesh(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != "tifxyz":
        raise ValueError("Not a tifxyz directory")
    scale = np.array(meta.get("scale", []), dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError("Missing positive scale pair")
    chart = np.stack([tifffile.imread(folder / f"{axis}.tif") for axis in "zyx"], -1)
    if chart.ndim != 3 or min(chart.shape[:2]) < 4:
        raise GeometryError("At least four rows and columns are required")
    return chart.astype("f"), meta


def write_mesh(folder, chart, scale, volume=None):
    """Create a fresh standalone tifxyz. Do not copy stale metadata."""
    folder = Path(folder)
    good = (chart >= 0).all(-1) & np.isfinite(chart).all(-1)
    if not good.any():
        raise GeometryError("No complete output windows")
    if (
        chart.ndim != 3
        or chart.shape[-1] != 3
        or len(scale) != 2
        or not np.isfinite(scale).all()
        or min(scale) <= 0
    ):
        raise ValueError("Invalid output geometry or scale")
    xyz = chart[good][:, ::-1]
    meta = dict(
        format="tifxyz",
        type="seg",
        scale=list(map(float, scale)),
        uuid=folder.name,
        bbox=[xyz.min(0).tolist(), xyz.max(0).tolist()],
    )
    if volume:
        meta["volume"] = volume
    folder.mkdir(parents=True, exist_ok=False)
    for i, axis in enumerate("zyx"):
        a = np.where(good, chart[..., i], -1).astype("<f4")
        tifffile.imwrite(
            folder / f"{axis}.tif", a, photometric="minisblack", metadata=None
        )
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def refine(chart, read, factor=4, step=1.0, device="cpu", stride=1):
    """Fit complete 4 x 4 windows and blend physical positions. Invalid windows are never filled."""
    if stride not in (1, 2, 3):
        raise ValueError("Use stride 1, 2 or 3")
    if not isinstance(factor, int) or not 1 <= factor <= 85:
        raise ValueError("Use an integer factor from 1 to 85")
    shape = np.array(chart.shape[:2])
    if chart.ndim != 3 or chart.shape[-1] != 3 or min(shape) < 4:
        raise GeometryError("Expected H x W x 3 anchors")
    size = tuple((shape - 1) * factor + 1)
    total = np.zeros((*size, 3), dtype="d")
    support = np.zeros(size, dtype="d")
    width = 3 * factor + 1
    taper = np.hanning(width).clip(0.01)
    weight = taper[:, None] * taper[None, :]
    stats = dict(used=0, invalid_anchors=0)

    def start(n):
        return sorted(set(range(0, n - 3, stride)) | {int(n - 4)})

    for y, x in itertools.product(*[start(n) for n in shape]):
        tile = chart[y : y + 4, x : x + 4]
        if np.min(tile) < 0 or not np.isfinite(tile).all():
            stats["invalid_anchors"] += 1
            continue
        p, _ = fit(tile, read, step, device)
        q = resample(p, factor)
        out = np.s_[y * factor : y * factor + width, x * factor : x * factor + width]
        total[out] += q * weight[..., None]
        support[out] += weight
        stats["used"] += 1
    valid = support > 0
    if not valid.any():
        raise GeometryError("No complete 4 x 4 input windows")
    result = np.full(total.shape, -1, dtype="f")
    result[valid] = total[valid] / support[valid, None]
    v = valid[::factor, ::factor]
    result[::factor, ::factor][v] = chart[v]
    stats.update(
        written_nodes=int(valid.sum()),
        unsupported_nodes=int((~valid).sum()),
        covered_anchors=int(v.sum()),
    )
    return result, stats
