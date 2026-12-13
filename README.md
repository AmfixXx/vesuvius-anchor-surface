# Reconstructing a papyrus surface from sparse anchors

This tool takes a coarse **tifxyz** mesh and a **Zarr CT volume** and returns a denser tifxyz mesh. It fits the bends between fixed points on one sheet. The intended use is a region where an operator or a tracing algorithm can place reliable points approximately 0.7 mm apart. A complete 4 × 4 group is enough to start.

On two rolled papyri, the median error along the reference normal fell from 1.236 to 0.790 voxels on PHerc. 211 and from 1.014 to 0.719 on PHerc. 846B, compared with a natural cubic spline. The method uses CT, 16 XYZ coordinates per window and zero learned weights. The test hides intermediate positions on existing meshes. The quality of those meshes and the requirement for good starting points limit the conclusions.

![Median of window errors on two open fragments and two rolled papyri](evidence/geometry.svg)

[Measurements and failures](VALIDATION.md) · [Algorithm](METHOD.md) · [Inputs, licenses and credits](SOURCES.md) · [Open-fragment experiment](fragments_demo.py)

## Run a small example

Use a 64-bit Python environment. The tested machine used Python 3.12.10 on Windows and PyTorch 2.11.0. CPU works. CUDA is optional. Start with a new output directory on every run. A compatible existing build of PyTorch can stay in place.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s . -v
python summarize.py
```

The tests use synthetic volumes. The last command checks the field counts and published summaries from the CSVs, including spatial resampling. It requires no download.

For real data, review the [terms and credits](SOURCES.md) first. The following example downloads a reference mesh and **18 public CT chunks**, about 38 MB in total, with SHA-256 checks. It uses the first eligible window of the PHerc. 211 experiment in row-major order. All inputs and inspection images remain local.

```bash
python closed_demo.py outputs/demo --fetch --plot
```

Look at `outputs/demo/211_0012_0012/inspection.png`. On the top cross-section the blue line is the reconstruction, yellow is the spline and red dots are withheld reference positions projected onto the spline normals. Below are two views of the fibres. The view on the right samples the corrected positions from the same slab for inspection. Use the XYZ mesh for quantitative rendering. Expect roughly **1.563 → 0.842 voxels** for the median error at the 117 withheld interior points in this particular window. The [full sample](VALIDATION.md) includes failures.

To use the standalone command on those inputs, run

```bash
python refine.py outputs/demo/inputs/ct/0 outputs/demo/211_0012_0012/anchors outputs/refined --factor 4
```

Only the 4 × 4 anchor directory and local CT are passed to this command. The demo has a partial Zarr store. It is suitable only for that example.

## Run on your data

```bash
python refine.py /data/scan.zarr/0 /data/coarse.tifxyz outputs/denser.tifxyz --factor 4 --device cuda
```

* **Coordinate frame.** x.tif, y.tif, z.tif must contain voxel coordinates of the exact CT level supplied. `meta.json` must specify `format` as `tifxyz` and a positive two-element `scale`. Negative or non-finite entries mark missing points. A level-zero mesh on a downsampled volume requires a separate coordinate transform. The array storage order is ZYX.
* **CT.** A local Zarr v2 array or a full 3D NumPy .npy file, uint8 or uint16. The latter uses the high byte. Missing Zarr chunks stop the run by default. Only use `--allow-sparse` if you have verified that absent chunks represent the source's fill value. In a partially copied directory absent files can indicate missing measurements.
* **Spacing.** A grid of 4 × 4 XYZ anchors spanning approximately 240–255 voxels per side at 8–9 µm sampling is closest to the tests. For these data use `--step 1`. The open-fragment example at 6.48 µm uses 7.91/6.48. The depth step is in input voxels. Highly anisotropic CT requires prior resampling.
* **Output.** For H × W anchors and factor f, the result has (H−1)f+1 rows and (W−1)f+1 columns. The scale increases by f. Coordinates, node order and frame of supported anchors are preserved exactly in float32. Intermediate positions are estimates. Unsupported parts are marked −1. The program writes three coordinate TIFFs and fresh metadata with a recomputed bounding box. Treat derivative masks, normals and renders from the old mesh as stale.
* **Overlap.** The default fits all complete 4 × 4 windows and blends XYZ coordinates with separable tapered weights. `--stride 2` and `--stride 3` reduce the number of fits. Windows with a missing anchor are skipped. A complete rectangular input gives the best coverage. Start with a small region.
* **Review.** Inspect the output in cross-section, particularly at folds, tears, large air gaps and boundaries. Wrong anchors can put the estimate on a different winding. The code does not establish winding identity or certify newly found text. Integration here is by array and mesh formats. A VC3D plugin and editor import tests are outside the measured result.

The geometry procedure was developed for Vesuvius Challenge with AI assistance. It is released under [MIT](LICENSE). Data and third-party tools retain their own licenses. The repository includes code, measurements and checksums. No CT volumes, coordinate grids, ink images or transcriptions are bundled.
