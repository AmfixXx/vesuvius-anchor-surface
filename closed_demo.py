"""Reproduce the masked-grid experiment using public CT and tifxyz. No ink model."""

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from refine import LocalCT, chunk_keys
from surface import (
    fit,
    linear,
    normals,
    prepare,
    read_mesh,
    resample,
    sample,
    write_mesh,
)

from registration import cubic

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
MESH = {
    "211": BUCKET
    + "PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/",
    "846": "https://raw.githubusercontent.com/brkzak/Pherc0846B_submission/daabe53b90654f9aa46e1512bf4bef251fd3975b/input/PHerc0846B-s20mm-b03-g08-t2-01-grow20261020153902-grow20261021205750/",
}
SCANS = {
    "211": BUCKET
    + "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0/",
    "846": BUCKET
    + "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr/0/",
}
SUPPORT = np.ones((13, 13), bool)
SUPPORT[::4, ::4] = False
SUPPORT[[0, -1]] = False
SUPPORT[:, [0, -1]] = False
NAMES = ("AA", "C", "S", "X")


def table(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def download(url, path, sha):
    """Reuse only content with the expected digest. Fail closed if a published object changes."""
    if path.exists():
        blob = path.read_bytes()
    else:
        for i in range(4):
            try:
                with requests.get(url, timeout=(15, 75), stream=True) as r:
                    r.raise_for_status()
                    blob = bytearray()
                    for q in r.iter_content(2**16):
                        blob.extend(q)
                        if len(blob) > 2**22:
                            raise ValueError("Unexpected file size")
                break
            except requests.RequestException:
                if i == 3:
                    raise
                time.sleep(2**i)
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"Unexpected digest for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(blob)


def retrieve(k, rows, folder):
    mesh = folder / "reference"
    ct = folder / "ct" / "0"
    hashes = json.loads((DATA / "mesh_sha256.json").read_bytes())[k]
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        download(MESH[k] + name, mesh / name, hashes[name])
    g, _ = read_mesh(mesh)
    b = {
        (int(r["z"]), int(r["y"]), int(r["x"])): r["sha256"]
        for r in table(DATA / "blocks.csv")
        if r["k"] == k
    }
    need = set()
    for r in rows:
        y, x = int(r["y"]), int(r["x"])
        _, _, low, high = prepare(g[y : y + 13 : 4, x : x + 13 : 4])
        need.update(chunk_keys(low, high, (128,) * 3))
    if not need.issubset(b):
        raise ValueError("Requested chunks not covered by the fixed manifest")
    print("CT chunks", len(need), "bytes", len(need) * 128**3, flush=True)
    spec = dict(
        shape=[19416, 7948, 7948] if k == "211" else [13926, 7859, 7859],
        dtype="|u1",
        compressor=None,
        fill_value=0,
        zarr_format=2,
        filters=None,
        chunks=[128, 128, 128],
        order="C",
        dimension_separator="/",
    )
    ct.mkdir(parents=True, exist_ok=True)
    if (ct / ".zarray").exists():
        if json.loads((ct / ".zarray").read_bytes()) != spec:
            raise ValueError("Different metadata at destination")
    else:
        (ct / ".zarray").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    def pull(t):
        rel = "/".join(map(str, t))
        download(SCANS[k] + rel, ct / rel, b[t])

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(pull, sorted(need)))
    return mesh, ct


def surfaces(pts, read, device):
    p, h = fit(pts, read, 1.0, device)
    c = cubic(pts)
    v = normals(c)
    rot = c + cubic(np.rot90(h))[..., None] * v
    return [resample(a, 4) for a in (linear(pts), c, p, rot)], p


def metrics(ref, chart):
    u = normals(ref)
    v = normals(chart)
    err = abs(np.einsum("...i,...i->...", chart - ref, u))[SUPPORT]
    cos = np.einsum("...i,...i->...", u, v)[SUPPORT]
    euclidean = np.linalg.norm(chart - ref, axis=-1)[SUPPORT]
    return dict(
        median=float(np.median(err)),
        p90=float(np.percentile(err, 90)),
        gross=int((err >= 8).sum()),
        angle=float(np.median(np.degrees(np.arccos(cos.clip(-1, 1))))),
        flip=int((cos <= 0).sum()),
        xyz=float(np.median(euclidean)),
    )


def visualize(dest, ref, pts, result, read, device, label):
    """Render a private inspection panel from the user's own copy of the input CT."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import map_coordinates

    c, n, low, high = prepare(pts)
    raw = sample(read(low, high), low, c, n, 1, device)
    choose = np.arange(13)
    # Intersect the reference positions with the local spline normal, row 6.
    base = resample(c, 4)
    nv = resample(n, 4)
    dz = np.einsum("...i,...i->...", ref - base, nv)
    fine = np.einsum("...i,...i->...", result - c, n)
    idx = np.mgrid[0:256, 0:256]

    def layer(q):
        return map_coordinates(
            raw, [16 + np.broadcast_to(q, (256, 256)), *idx], order=1, mode="nearest"
        )

    fig = plt.figure(figsize=(10.8, 6.7), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.4])
    ax = fig.add_subplot(grid[0, :])
    # Interpolate to the geometric middle of the chart. The array has an even number of samples.
    cross = 0.5 * (raw[:, 127] + raw[:, 128])
    lim = np.percentile(raw, [1, 99])
    ax.imshow(
        cross,
        extent=(-0.5, 255.5, 16.5, -16.5),
        cmap="gray",
        aspect="auto",
        vmin=lim[0],
        vmax=lim[1],
    )
    ax.axhline(0, color="#ffa700", label="Cubic", linewidth=1.5)
    ax.plot(
        (fine[127] + fine[128]) * 0.5,
        color="#33e1fa",
        linewidth=1.8,
        label="CT correction",
    )
    ax.scatter(
        choose * 255 / 12,
        dz[6],
        s=22,
        c="#fe5670",
        edgecolors="white",
        lw=0.6,
        label="Reference nodes",
        zorder=4,
    )
    ax.set(
        ylabel="Depth (voxels)",
        xlim=(0, 255),
        ylim=(16, -16),
        xticks=[],
        title=label + "   |   Central cross-section in spline coordinates",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=False)
    for j, (im, title) in enumerate(
        [(layer(0), "Cubic"), (layer(fine), "CT correction")]
    ):
        a = fig.add_subplot(grid[1, j])
        a.imshow(im, cmap="gray", vmin=lim[0], vmax=lim[1])
        a.set_title(title + "  |  CT near the sheet")
        a.axis("off")
    fig.savefig(dest, dpi=135)
    plt.close(fig)


def benchmark(mesh, read, rows, out, device, plots=()):
    g, _ = read_mesh(mesh)
    stats = []
    for j, r in enumerate(rows):
        y, x = int(r["y"]), int(r["x"])
        pts = g[y : y + 13 : 4, x : x + 13 : 4].copy()
        candidates, dense = surfaces(pts, read, device)
        ref = g[y : y + 13, x : x + 13]
        dest = out / r["name"]
        if j == 0 or r["name"] in plots:
            write_mesh(dest / "anchors", pts, [1 / 80] * 2)
            write_mesh(dest / "surface", candidates[2], [1 / 20] * 2)
        if r["name"] in plots:
            visualize(dest / "inspection.png", ref, pts, dense, read, device, r["name"])
        for method, a in zip(NAMES, candidates):
            stats.append(
                dict(k=r["k"], name=r["name"], y=y, x=x, arm=method, **metrics(ref, a))
            )
    with (out / "fields.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)

    def values(method):
        return np.array([s["median"] for s in stats if s["arm"] == method])

    scores = {name: float(np.median(values(name))) for name in NAMES}
    scores.update(
        tiles=len(rows),
        withheld_per_tile=int(SUPPORT.sum()),
        wins_vs_cubic=int(np.sum(values("S") < values("C"))),
        gain=1 - scores["S"] / min(scores["C"], scores["AA"]),
    )
    print(json.dumps(scores, indent=2))
    (out / "summary.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New directory for outputs")
    p.add_argument("--case", choices=["211", "846"], default="211")
    p.add_argument("--mesh", type=Path)
    p.add_argument("--volume", type=Path)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch only the requested public regions after reviewing the data terms",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="All eligible regions of this mesh, around 2 GB",
    )
    p.add_argument(
        "--plot",
        action="store_true",
        help="Produce local QC panels, requires matplotlib",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.output.exists():
        raise FileExistsError(args.output)
    k = args.case
    rows = [r for r in table(DATA / f"{k}_plan.csv") if r["state"] == "done"]
    if not args.all:
        rows = rows[:1]
    if args.fetch:
        if args.volume or args.mesh:
            p.error("Use --fetch or the local pair")
        mesh, ct = retrieve(k, rows, args.output / "inputs")
    else:
        if not (args.mesh and args.volume):
            p.error("Use --volume and --mesh or --fetch")
        mesh, ct = args.mesh, args.volume
    args.output.mkdir(parents=True, exist_ok=True)
    plots = []
    if args.plot:
        errors = {
            r["name"]: float(r["median"])
            for r in table(DATA / "closed_fields.csv")
            if r["k"] == k and r["arm"] == "S"
        }
        plots = [rows[j]["name"] for j in (0, len(rows) // 2, len(rows) - 1)] + [
            max(errors, key=errors.get)
        ]
    benchmark(mesh, LocalCT(ct), rows, args.output, args.device, plots)


if __name__ == "__main__":
    main()
