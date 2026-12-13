# How well does the reconstructed sheet follow the reference?

The main quantity is the **median of per-window median absolute errors along the reference normal**. At a withheld position, subtract the reference XYZ point from the predicted point and take the absolute projection on the reference unit normal. Also record the Euclidean error, angular error, 90th percentile, large errors and disagreement in normal orientation. This is a geometric test. It measures agreement with an existing mesh, which can itself contain mistakes.

The method was developed using PHerc. 1447 w058 and w060 and PHerc. 343P. Matching unfiltered relative shifts often damaged the normals. The angular error on w060 rose from 3.55° to 9.70°. I chose the conditional low-pass projection on those development data, then fixed its settings before the tests below. I had previously worked with other data from these scroll families, including ink inference on the rolled surfaces. The experiments below test transfer of this particular mesh estimator. They are internal validations, and the four sources do not constitute a random sample of all papyri.

## Main comparison

AA uses bilinear interpolation. C is a separable natural cubic spline and was the better interpolation control in all four cases. S is the proposed CT refinement. X rotates the fitted correction field by 90 degrees on the same spline, preserving its smoothness and anchor constraints while breaking the alignment with the CT.

| Source | Used / complete grid windows considered | AA | C | S | X | S better than C | Reduction vs C |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frag2 | 209 / 345 | 1.352 | 1.261 | **0.708** | 1.415 | 199 / 209 | 43.8% |
| Frag5 | 36 / 77 | 2.844 | 2.448 | **1.491** | 2.850 | 36 / 36 | 39.1% |
| PHerc. 211 | 116 / 168 | 1.605 | 1.236 | **0.790** | 1.481 | 100 / 116 | 36.1% |
| PHerc. 846B | 122 / 128 | 1.249 | 1.014 | **0.719** | 1.211 | 107 / 122 | 29.1% |

Units are 7.91 µm sample steps for the open fragments, and native 9.362 µm voxels for the rolled papyri. The figure in the README converts the medians to µm. On **each** source I required at least 15% reduction versus the better interpolation, wins in at least 60% of the windows versus C, a lower median than X and no increase in the median 90th-percentile error versus C. For the rolled tests I also required no increase in reversed normals. All four passed the respective geometry tests.

The open and rolled tests used the same estimator, two different evaluation geometries and independent support checks. Each window is fitted separately. The tables establish the accuracy of the basic 4 × 4 operation. Multiwindow blending in the CLI has separate synthetic tests.

| Source | Median p90 C → S | Median angle C → S | Median Euclidean error C → S | At least 8 units away, C → S |
|---|---:|---:|---:|---:|
| Frag2 | 3.129 → 1.968 | 3.84° → 2.63° | 1.306 → 0.845 | 0.903% → 0.493% |
| Frag5 | 6.397 → 4.218 | 8.66° → 5.86° | 2.602 → 1.652 | 7.778% → 4.071% |
| PHerc. 211 | 2.976 → 2.161 | 3.00° → 2.01° | 1.267 → 0.821 | 249 → 199 of 13,572 |
| PHerc. 846B | 2.507 → 1.835 | 2.47° → 1.85° | 1.028 → 0.747 | 26 → 16 of 14,274 |

The last column counts large normal errors. The test does not determine whether an individual large error corresponds to a sheet jump. Opposite normal directions relative to the reference were absent in both estimates on PHerc. 211 and occurred twice for each on 846B. Frag2 had none. Frag5 had a small increase from 0.00829% to 0.00836%.

### Spatial sensitivity

Resample entire groups of up to 2 × 2 adjacent windows 2,000 times with replacement, computing the reduction versus the better median in each resample. The central 95% spans 38.1–46.7% (68 groups) on Frag2, 31.3–45.0% (15) on Frag5, 26.8–44.5% (36) on PHerc. 211 and 23.3–36.2% (31) on PHerc. 846B. These are descriptive ranges within the tested fields. Pixels, windows and groups may remain correlated. Use [summarize.py](summarize.py) to repeat the calculation.

## Rolled surfaces

Take every fourth node on each axis of a 13 × 13 reference window, giving **16 input points**. Windows start every 12 mesh intervals. Remove their shared boundary and all input nodes when scoring. This leaves 117 different interior positions per window. On PHerc. 211 the test covers the full regular window grid of the named segment. On PHerc. 846B it uses a previously defined region, image rows 544–4511 and columns 2280–4391. Its first mesh index is (28,114). The original meshes have a 20-voxel lattice spacing. Only complete windows with usable reference geometry were admitted. Exclusions were 52 and 6 windows respectively. The selected regions underrepresent broken edges. All CT reads in the PHerc. 211 experiment are below Z 12944. No model was trained.

Run the following separately in fresh directories after reading [SOURCES.md](SOURCES.md). `--all` downloads 822 and 1,104 CT chunks respectively, about 1.72 and 2.32 GB, plus the small reference meshes. The default CPU can take several minutes. For CUDA append `--device cuda`. Existing local data can be supplied with `--mesh DIR --volume LEVEL0` in place of `--fetch`.

```bash
python closed_demo.py outputs/211 --case 211 --all --fetch --plot
python closed_demo.py outputs/846B --case 846 --all --fetch --plot
```

[All field errors](evidence/closed_fields.csv) · [Summary](evidence/closed_summary.csv) · [211 selection](evidence/211_plan.csv) · [846B selection](evidence/846_plan.csv) · [CT SHA-256](evidence/blocks.csv).

### Inspect failures

The local plots include the first, middle and last eligible windows and the largest per-window median error for S. The CT can show parallel fibres while a small part of the window still crosses an unsupported gap. On 211, inspect `211_0036_0180` for the sharp change on the left and `211_0012_0132` for the largest median disagreement, 3.968 voxels. In the latter the reconstructed trace runs above part of the reference in the central section. On 846B, `846_0028_0138` shows a poorly supported region beside a fold and both orientation disagreements for S. The centre of `846_0124_0150` illustrates a smoother change. A cross-section is a visual aid. It cannot certify winding identity across a whole patch.

## Open fragments

Take a 256 × 256 field from the exposed surface coordinates resampled in XY to approximately 7.91 µm. Use only locations 0, 85, 170 and 255 on both axes to fit the surface. Score the central 192 × 192, including four exactly anchored positions. All full, non-overlapping windows are considered from the top left. The two populations exclude 136 and 41 windows respectively because their source geometry is incomplete. On the subset defined by a median normal offset of at least two steps from the bilinear surface, S lowered the median error against C by 38.5% (20 Frag2 windows) and 38.1% (28 Frag5 windows).

For a local copy of each [source](SOURCES.md) use the actual `result.ppm` and the 6.48 µm CT **level 1**. The transform is (native XYZ − 0.5) / 2. The 16-bit CT is converted by keeping the high byte. `fragments_demo.py` opens the source coordinates by memory mapping. Omit `--all` to test the first eligible window.

```bash
python fragments_demo.py 2 /data/F2/result.ppm /data/F2/54keV_3.24um_.zarr/1 outputs/F2 --all
python fragments_demo.py 5 /data/F5/result.ppm /data/F5/70keV_3.24um_.zarr/1 outputs/F5 --all
```

For the original experiment a larger CT bounding box was cached for all variants, including the dense reference. The estimator received only the profiles from the 16-point spline. A separate replay chose its entire CT box from the 16 inputs alone. All 245 window comparisons were repeated using cached level-1 CT and resampled coordinates. Floating-point coordinate differences changed individual median errors by at most 0.00074 sample units and left the displayed percentages and win counts unchanged. The source loader uses the native files for portability.

[Frag2 fields](evidence/F2_geometry.csv) · [Frag5 fields](evidence/F5_geometry.csv) · [Frag2 breakdown](evidence/F2_geometry_by_group.csv) · [Frag5 breakdown](evidence/F5_geometry_by_group.csv).

## What this establishes

The method recovered withheld geometry more accurately than both interpolation controls on the tested regions. It requires a coherent sparse chart to begin with. It has not been compared head-to-head with entire automatic unwrapping systems. An exploratory downstream ink test did not meet its separate transfer criteria. In particular, on Frag5 average precision was lower with the proposed geometry than with the bilinear input, even though its false-positive rate at 80% recall was lower. No general improvement in legibility or new reading is claimed.
