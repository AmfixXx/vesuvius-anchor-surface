"""Local multi-baseline registration for a two-dimensional sheet in a CT volume.
Inputs to infer(): a sampled slab in increasing normal coordinates, no image labels or dense mesh.
"""

from functools import lru_cache

import cv2
import numpy as np
from scipy import sparse
from scipy.fft import dctn, idctn
from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import spsolve


def cubic(values, n=256):
    yi, xi = values.shape[:2]
    p = np.arange(n)
    v = CubicSpline(np.linspace(0, n - 1, yi), values, axis=0, bc_type="natural")(p)
    return CubicSpline(np.linspace(0, n - 1, xi), v, axis=1, bc_type="natural")(
        p
    ).astype("f")


@lru_cache(maxsize=4)
def design(n=52, anchor_step=17):
    """Return oriented profile pairs and the incidence matrix restricted to free nodes."""
    nodes = np.arange(n * n, dtype=np.int32).reshape(n, n)
    i, j, d = [], [], []
    for length in (1, 2, 4):
        for y, x in (
            ((length, 0), (0, length), (length, length), (length, -length))
            if length == 1
            else ((length, 0), (0, length))
        ):
            start = nodes[: n - y, max(0, -x) : min(n, n - x)].ravel()
            end = start + y * n + x
            i.extend(start)
            j.extend(end)
            d.extend([np.hypot(y, x)] * len(start))
    ii, jj, dist = np.asarray(i), np.asarray(j), np.asarray(d)
    m = np.arange(len(i))
    B = sparse.csr_matrix(
        (np.r_[-np.ones(len(i)), np.ones(len(i))], (np.r_[m, m], np.r_[ii, jj])),
        shape=(len(i), n * n),
    )
    L = B[dist == 1]
    M = L.T @ L
    reg = 0.05 * M + 0.145 * (M @ M) + sparse.eye(n * n, format="csr") * 0.0025
    use = np.ones((n, n), dtype=bool)
    use[::anchor_step, ::anchor_step] = False
    free = use.ravel()
    return ii, jj, dist, B[:, free].tocsr(), reg[free][:, free].tocsr(), free


def profiles(slab, sigma_xy):
    """The input is D,H,W. Sampling every five pixels includes all sixteen input anchors."""
    smooth = np.stack(
        [
            cv2.GaussianBlur(a, (0, 0), sigma_xy, borderType=cv2.BORDER_REFLECT)[
                ::5, ::5
            ]
            for a in slab
        ]
    )
    f = np.ascontiguousarray(smooth.reshape(len(slab), -1).T, dtype="f")
    return cv2.GaussianBlur(f, (7, 1), 0.85)


def registration(f, h, ii, jj, dist, radius, device):
    """Weighted NCC, symmetric shifts, a subpixel peak fit and a competing-peak penalty."""
    import torch as t

    Z = f.shape[1]
    assert Z == 33
    start = t.as_tensor(f, device=device)
    dy = t.as_tensor(h.ravel(), dtype=t.float32, device=device).clamp(-5, 5)
    lag = t.arange(-radius, radius + 1, device=device, dtype=t.float32)
    depth = t.arange(-7, 8, device=device, dtype=t.float32)
    hann = t.exp(-0.5 * (depth / 4.5).square())
    hann = hann / hann.sum()

    def rays(sign):
        coord = (
            dy[:, None, None]
            + 16
            + sign * 0.5 * lag[None, :, None]
            + depth[None, None, :]
        )
        coord = coord.clamp(0.001, 31.9999)
        idx = coord.long()
        wt = coord - idx

        def at(off):
            return start.gather(1, (idx + off).flatten(1)).reshape_as(wt)

        r = at(0).lerp(at(1), wt)
        r = r - (r * hann).sum(-1, keepdim=True)
        return r * hann.sqrt() / t.sqrt((r.square() * hann).sum(-1, keepdim=True) + 4)

    left = rays(-1.0)
    right = rays(1.0)
    i = t.as_tensor(ii, device=device, dtype=t.long)
    j = t.as_tensor(jj, device=device, dtype=t.long)
    distance = t.as_tensor(dist, device=device, dtype=t.float32)
    scores = (left[i] * right[j]).sum(-1)
    scale = (distance * 1.1 + 1.6)[:, None]
    merit = scores - 0.075 * (lag[None] / scale).square()
    arg = merit.argmax(1)
    k = t.arange(len(arg), device=device)
    peak = scores[k, arg]
    lo = merit[k, (arg - 1).clamp(min=0)]
    mid = merit[k, arg]
    hi = merit[k, (arg + 1).clamp(max=2 * radius)]
    shift = (0.5 * (hi - lo) / (2 * mid - lo - hi).clamp(min=1e-5)).clamp(-0.5, 0.5)
    inside = (arg != 0) & (arg != 2 * radius)
    offset = lag[arg] + shift * inside
    far = merit.masked_fill((lag[None] - lag[arg, None]).abs() < 3, -2).max(1).values
    confidence = (
        ((peak - 0.10) / 0.75).clamp(0, 1).square()
        * ((mid - far) / 0.18).clamp(0.05, 1)
        * (0.35 + 0.65 * inside.float())
    )
    return (dy[j] - dy[i] + offset).cpu().numpy(), confidence.cpu().numpy()


def solve(shifts, confidence, old, iterations=2):
    """IRLS on graph edges, with exact zero Dirichlet constraints at all 16 anchors."""
    ii, jj, dist, B, reg, free = design()
    v = old.ravel()[free].astype("d")
    r = confidence / np.power(dist, 1.25)
    for it in range(iterations):
        residual = (B @ v) - shifts
        w = r / np.sqrt(1 + (residual / (0.7 + 0.3 * dist)) ** 2)
        T = B.T @ sparse.diags(w, format="csr")
        v = spsolve((T @ B + reg).tocsc(), T @ shifts)
    result = np.zeros_like(old)
    result.ravel()[free] = v
    return np.clip(result, -10, 10)


def infer(slab, device="cpu"):
    """Two registration scales; the second pass refines the relative lags estimated by the first."""
    if slab.shape != (33, 256, 256) or not np.isfinite(slab).all():
        raise ValueError("use 33 native planes around a 256-square chart")
    ii, jj, dist, *_ = design()
    h = np.zeros((52, 52), dtype="f")
    for s, r in ((3.5, 8), (2.0, 5)):
        f = profiles(slab, s)
        a, w = registration(f, h, ii, jj, dist, r, device)
        h = solve(a, w, h)
    dense = cubic(h)
    assert np.abs(dense[::85, ::85]).max() < 0.0001
    return dense.clip(-10, 10), h


@lru_cache(maxsize=1)
def kernel():
    r = np.hypot(*np.mgrid[0:52, 0:52])
    weights = 1.0 / (1.0 + (r / 7.5) ** 6)
    eye = np.eye(16).reshape(16, 4, 4)
    d = np.zeros((16, 52, 52))
    d[:, ::17, ::17] = eye
    f = idctn(dctn(d, axes=(1, 2), norm="ortho") * weights, axes=(1, 2), norm="ortho")
    return weights, f.reshape(16, -1).T @ np.linalg.inv(
        f[:, ::17, ::17].reshape(16, 16)
    )


def smooth(x):
    """Low-pass filter conditioned on zero correction at every anchor."""
    w, A = kernel()
    t = idctn(w * dctn(x.astype("d"), norm="ortho"), norm="ortho")
    out = t - (A @ t[::17, ::17].ravel()).reshape(t.shape)
    assert abs(out[::17, ::17]).max() < 1e-6
    return out.astype("f")
