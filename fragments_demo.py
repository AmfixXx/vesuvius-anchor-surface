"""Geometry-only replay on open fragments 2 and 5 from EduceLab-Scrolls.
Never reads an ink label, IR photograph or Reader checkpoint. Coordinates of an exposed
surface serve only as 16 inputs per window and as held-back geometric references.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from closed_demo import DATA, NAMES, table
from refine import LocalCT
from surface import fit, linear, normals, resample, write_mesh

from registration import cubic

ORIGINAL = {2: (14830, 9506), 5: (7309, 4560)}
STEP = 7.91 / 6.48
CORE = np.s_[32:224, 32:224]


def ppm(path, k):
    """EduceLab result.ppm is a point-per-pixel binary grid, not a PPM image."""
    h, w = ORIGINAL[k]
    header = f"width: {w}\nheight: {h}\ndim: 6\nordered: true\ntype: double\nversion: 1\n<>\n".encode()
    with Path(path).open("rb") as f:
        if f.read(len(header)) != header:
            raise ValueError("Check input version and dimensions of result.ppm")
    if Path(path).stat().st_size != len(header) + 48 * h * w:
        raise ValueError("Bad length")
    return np.memmap(path, mode="r", dtype="<f8", offset=len(header), shape=(h, w, 6))


def chart(raw, y, x):
    h, w = raw.shape[:2]
    H, W = round(h * 3.24 / 7.91), round(w * 3.24 / 7.91)
    a = (np.arange(y, y + 256) + 0.5) * h / H - 0.5
    b = (np.arange(x, x + 256) + 0.5) * w / W - 0.5
    i, j = a.astype(int), b.astype(int)
    ry, rx = (a - i)[:, None, None], (b - j)[None, :, None]
    p = np.zeros((256, 256, 3))
    for u in (0, 1):
        for v in (0, 1):
            t = raw[(i + u)[:, None], (j + v)[None, :]]
            if (
                np.min(t[..., :3]) <= 0
                or np.min(np.linalg.norm(t[..., 3:], axis=-1)) <= 0.25
            ):
                raise ValueError("Invalid source geometry")
            p += t[..., 2::-1] * (ry if u else 1 - ry) * (rx if v else 1 - rx)
    return p.astype("f") * 0.5 - 0.25


def test_tile(points, read, device):
    p, h = fit(points, read, step=STEP, device=device)
    c = cubic(points)
    x = c + cubic(np.rot90(h))[..., None] * (normals(c) * STEP)
    return linear(points), c, p, x


def metrics(p, v):
    """One unit equals a 7.91 um sampling step. Exclude the 32-pixel rim."""
    n = normals(p)
    u = normals(v)
    e = abs(np.einsum("...i,...i->...", v / STEP - p / STEP, n))[CORE]
    cos = np.einsum("...i,...i->...", n, u)[CORE]
    return dict(
        median=float(np.median(e)),
        q90=float(np.quantile(e, 0.9)),
        gross=float(np.mean(e >= 8.0)),
        angle=float(np.median(np.degrees(np.arccos(cos.clip(-1, 1))))),
        flip=float(np.mean(cos <= 0)),
        xyz=float(np.median(np.linalg.norm(v / STEP - p / STEP, axis=-1)[CORE])),
    )


def replay(k, read, get_chart, rows, out, device):
    stats = []
    for j, r in enumerate(rows):
        p = get_chart(int(r["y"]), int(r["x"]))
        pts = p[::85, ::85].copy()
        candidates = test_tile(pts, read, device)
        if j == 0:
            write_mesh(out / "anchors", pts, [1 / 85] * 2)
            write_mesh(out / "surface", resample(candidates[2], 17), [1 / 5] * 2)
        for tag, v in zip(NAMES, candidates):
            stats.append(dict(key=f"F{k}", name=r["name"], arm=tag, **metrics(p, v)))
        if (j + 1) % 10 == 0:
            print(j + 1, len(rows), flush=True)
    with (out / "fields.csv").open("x", encoding="utf-8", newline="") as file:
        w = csv.DictWriter(file, fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)

    def values(tag):
        return np.array([s["median"] for s in stats if s["arm"] == tag])

    scores = {name: float(np.median(values(name))) for name in NAMES}
    scores.update(
        tiles=len(rows),
        wins_vs_cubic=int(np.sum(values("S") < values("C"))),
        gain=1 - scores["S"] / min(scores["C"], scores["AA"]),
    )
    print(json.dumps(scores, indent=2))
    (out / "summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=int, choices=[2, 5])
    p.add_argument("ppm", type=Path, help="Local result.ppm in native coordinates")
    p.add_argument("volume", type=Path, help="Local Zarr v2 level 1, 6.48 micrometres")
    p.add_argument("output", type=Path)
    p.add_argument("--all", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    torch.set_num_threads(2)
    raw = ppm(args.ppm, args.case)
    read = LocalCT(args.volume)
    expected = {2: (7056, 1144, 4992), 5: (3505, 700, 2210)}
    if tuple(read.array.shape) != expected[args.case]:
        raise ValueError("Check scan and level")
    rows = [r for r in table(DATA / f"F{args.case}_plan.csv") if r["state"] == "ready"]
    if not args.all:
        rows = rows[:1]
    args.output.mkdir(parents=True, exist_ok=False)
    replay(
        args.case, read, lambda y, x: chart(raw, y, x), rows, args.output, args.device
    )


if __name__ == "__main__":
    main()
