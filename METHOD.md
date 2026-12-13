# Surface estimation between fixed points

The target is a sheet on which some positions are reliable and the curvature between them is uncertain. Straight interpolation can cut across stratification. Local CT features also pose a problem. The height of an individual fibre can change more rapidly than the underlying sheet. A fit that follows every feature can introduce poor sampling directions.

## 1. Local frame

Parameterize an ordered 4 × 4 group of anchors over a 256 × 256 domain. For each of the three coordinates, apply natural cubic interpolation along both indices. Call the resulting surface C. In ZYX order the normal n is the negative, normalized cross product of the row and column derivatives. Derivatives use finite differences. Read a single axis-aligned CT box covering C ± 16 steps along n and a small interpolation halo. The box is determined solely by those 16 anchors.

Use trilinear interpolation on the CT array to sample the 33 offsets −16 through +16 inclusive. The rest of the fit operates on that slab. The deformation is along n. There is no tangential registration or text prior. The sign of a local height is tied to the coordinate convention of the slab.

## 2. Measure relative displacement

Smooth each plane with a Gaussian and sample every fifth pixel. The resulting 52 × 52 lattice contains every anchor at multiples of 17. Smooth the depth profiles with σ = 0.85 samples. Pair adjacent and diagonal nodes and include axis-aligned edges of two and four grid steps. This allows nearby estimates to be constrained by longer baselines.

For an edge from i to j, center on the current estimates of both heights. Test symmetric displacements −d/2 and +d/2 around these centres. Within a 15-sample Gaussian-weighted window, remove each weighted mean and normalize by the square root of the weighted variance plus 4. Maximize the dot product with a soft displacement penalty. A parabolic fit refines the peak at interior lags. Reduce the influence of a weak or ambiguous peak and of maxima at the search boundary. Add the previous relative height to the subpixel lag.

The two passes use in-plane Gaussian scales 3.5 and 2 pixels and integer search radii 8 and 5. The second pass recentres the search at the first estimate, clipped to ±5 for support. See [registration.py](registration.py) for the numerical choices and [surface.py](surface.py) for physical sampling.

## 3. Integrate and control curvature

Let B be the oriented edge incidence matrix and L the unweighted grid Laplacian on axial nearest-neighbour edges. With the 16 anchored variables fixed at zero, solve a weighted least-squares problem for the offset field h. The data term fits Bh to estimated differences. The regularizer is

```text
0.05 hᵀ L h + 0.145 ||L h||² + 0.0025 ||h||² .
```

Use two reweightings per pass. The weights downweight long edges, uncertain peaks and large residuals. The field is clipped to ±10 samples. The raw displacement estimate was too rough in development.

To restrict its bandwidth, let K be the orthonormal two-dimensional cosine filter with transfer 1 / (1 + (r/7.5)⁶), with r the Euclidean radius in mode indices. Let J extract the 16 anchor positions. The final field is

```text
f = (K h − K Jᵀ (J K Jᵀ)⁻¹ J K h) / 2 .
```

This projects the smooth estimate back to zero displacement at the known locations. Only a fixed 16 × 16 inverse is needed. The attenuation and cutoff were selected using the development surfaces, before the open and rolled transfer experiments. They do not vary between scrolls. Lift f by natural cubic interpolation and move C along n by f times the requested depth step. Reinsert the anchors and resample to the requested mesh density.

## 4. Underlying assumptions

This approach needs anchors on one sheet in a consistent order, a locally meaningful normal and nearby depth profiles with some similarity. It can miss sharp buckles or follow a similar neighbour in compressed regions. A nearly constant slab provides little evidence. The estimator then tends toward the cubic surface. No confidence threshold establishes that this surface is real. The output is useful as a proposal to inspect, particularly before investing time in a large render.

Multibaseline registration is inspired by the seismic horizon literature and work on X-ray registration. [References](SOURCES.md). This is an independent implementation. It does not use a trained seismic model, dynamic time warping or an external AI service.
