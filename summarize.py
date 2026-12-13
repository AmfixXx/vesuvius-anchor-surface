"""Independently recompute published statistics and the geometry chart from CSV files."""

import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "evidence"
NAMES = {"F2": "Frag2", "F5": "Frag5", "211": "PHerc. 211", "846": "PHerc. 846B"}


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def report(k):
    frag = k.startswith("F")
    plan = rows(f"{k}_plan.csv")
    use = [r for r in plan if r["state"] == ("ready" if frag else "done")]
    raw = rows(f"{k}_geometry.csv" if frag else "closed_fields.csv")
    if not frag:
        raw = [r for r in raw if r["k"] == k]
    by_pair = {(r["name"], r["arm"]): r for r in raw}
    if len(raw) != len(by_pair) or len(raw) != 4 * len(use):
        raise ValueError("Invalid arm counts")

    def vector(arm, metric="median"):
        return np.array([float(by_pair[r["name"], arm][metric]) for r in use])

    codes = ["AA", "C", "S", "X"]
    a, c, s, x = map(vector, codes)
    centers = [float(np.median(v)) for v in (a, c, s, x)]
    for tag in codes:
        if np.any(~np.isfinite(vector(tag))) or np.min(vector(tag)) < 0:
            raise ValueError("Invalid error")
    scale = 512 if frag else 24
    coord = np.array([(int(r["y"]), int(r["x"])) for r in use])
    if not frag:
        coord -= coord[0]
    u, g = np.unique(coord // scale, axis=0, return_inverse=True)
    by_group = [np.flatnonzero(g == j) for j in range(len(u))]
    idx = np.random.default_rng(131204 if frag else 131206).integers(
        len(u), size=(2000, len(u))
    )
    gains = []
    for group in idx:
        sample = np.concatenate([by_group[j] for j in group])
        gains.append(
            1 - np.median(s[sample]) / min(np.median(a[sample]), np.median(c[sample]))
        )
    uncertainty = np.percentile(gains, [2.5, 97.5])
    expected = rows(f"{k}_geometry_by_group.csv" if frag else "closed_summary.csv")
    expected = [
        r for r in expected if (r.get("region") == "all" if frag else r["k"] == k)
    ]
    for name in codes:
        ref = next(r for r in expected if r["arm"] == name)
        if abs(np.median(vector(name)) - float(ref["median"])) > 1e-6:
            raise ValueError("Summary mismatch")
    gain = 1 - centers[2] / min(centers[:2])
    print(
        f"{NAMES[k]:14} {len(use):3}/{len(plan):3} AA C S X {np.round(centers, 4)}  "
        f"S wins {sum(s < c)}/{len(c)}   gain {gain:.1%}   spatial groups {len(u)}   "
        f"resampled range {uncertainty[0]:.1%} to {uncertainty[1]:.1%}"
    )
    return dict(
        name=NAMES[k],
        n=len(c),
        wins=int(sum(s < c)),
        pitch=7.91 if frag else 9.362,
        gain=gain,
        centers=centers,
    )


def draw(stats, path):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="432" viewBox="0 0 980 432" role="img">',
        "<title>Median normal error in micrometres, cubic interpolation and CT refinement</title>",
        '<rect width="980" height="432" fill="#faf9f5"/>',
        '<g font-family="Segoe UI,DejaVu Sans,sans-serif" fill="#17323a">',
    ]

    def label(x, y, msg, size=15, color="#17323a", bold=False, side="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{side}" font-weight="{700 if bold else 400}" font-size="{size}" fill="{color}">{msg}</text>'
        )

    label(32, 43, "Surface error at withheld positions", 26, bold=True)
    label(32, 73, "Median of window medians in µm. Lower is better.", 16)
    grey = "#8494a2"
    ink = "#006c66"
    for x, col, msg in [(510, grey, "Cubic spline"), (695, ink, "CT refinement")]:
        svg.append(f'<rect x="{x}" y="29" width="20" height="13" fill="{col}"/>')
        label(x + 29, 41, msg, 15, bold=True)
    for t in (0, 5, 10, 15, 20):
        x = 196 + 26 * t
        svg.append(f'<line x1="{x}" y1="111" x2="{x}" y2="376" stroke="#dadfdc"/>')
        label(x, 103, t, 13, side="middle")
    label(842, 103, "Reduction", 13, bold=True, side="middle")
    for j, d in enumerate(stats):
        y = 123 + 66 * j
        label(32, y + 13, d["name"], 17, bold=True)
        label(32, y + 34, f"{d['n']} windows", 13, "#435965")
        for i, col in enumerate((grey, ink)):
            err = d["pitch"] * d["centers"][i + 1]
            w = 26 * err
            svg.append(
                f'<rect x="196" y="{y + 21 * i}" width="{w:.3f}" height="15" rx="2" fill="{col}"/>'
            )
            label(
                205 + w,
                y + 13 + 21 * i,
                f"{err:.2f}",
                14,
                col if i else "#455661",
                True,
            )
        label(842, y + 23, f"{d['gain']:.1%}", 23, ink, True, "middle")
    label(
        32,
        407,
        "Reference meshes may contain errors. Text readability requires a separate test.",
        15,
        "#465b65",
    )
    svg.append("</g></svg>")
    with Path(path).open("x", encoding="utf-8") as f:
        f.write("\n".join(svg) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chart", type=Path, help="New SVG file")
    args = p.parse_args()
    stats = [report(k) for k in NAMES]
    if args.chart:
        draw(stats, args.chart)
