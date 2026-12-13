# Data and credits

The original code in this repository is MIT licensed. The data sources and software dependencies retain their respective licenses. Review the [Vesuvius Challenge dataset terms and citation instructions](https://scrollprize.org/data), the [EduceLab download terms](https://dl.ash2txt.org/LICENSE.txt) and each provider's terms before downloading. Keep generated views local and obtain permission before sharing restricted material. The examples create local derivatives. This repository distributes no CT, original surface files or text images.

## Rolled papyri

Giorgio Angelotti, Stephen Parsons, Sean Johnson and colleagues, [Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), Vesuvius Challenge. [Licenses](https://scrollprize.org/data#licenses). The project uses the public scans under the applicable non-commercial terms. It samples CT, reconstructs geometry and measures displacements.

* [PHerc. 211](https://scrollprize.org/data_browser/PHerc0211), volume `20250821151803`, 9.362 µm, 113 keV. Reference mesh `20261028201525-crop1711-lines123-v9` from the official open data. Credit for the earlier reading goes to [Priyank Aranke](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211).
* [PHerc. 846B](https://scrollprize.org/data_browser/PHerc0846B), volume `20250804142305`, 9.362 µm, 113 keV. Reference mesh from [B. Koenders' released submission](https://github.com/brkzak/Pherc0846B_submission/tree/daabe53b90654f9aa46e1512bf4bef251fd3975b). The code downloads the mesh directly from its author. The four input file hashes are checked against the [manifest](evidence/mesh_sha256.json).
* Development used [Youssef Nader's PHerc. 1447 geometry](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) for w058 and w060 and the [PHerc. 343P](https://scrollprize.org/data_browser/PHerc0343P) segment `20250511003658`. The latter is an opened fragment. Separate ink diagnostics used [Reader v4](https://github.com/DomRusso2/reader-v4), [Reader v3](https://github.com/DomRusso2/reader-v3) and [IR-Truth-9um](https://github.com/DomRusso2/ir-truth-9um) by Domenico Russo. Those readers are not dependencies of the surface reconstruction.

## EduceLab-Scrolls

Data used for the open-fragment experiments were obtained from the EduceLab-Scrolls dataset, EduceLab/The University of Kentucky. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). arXiv:2304.02084.

* Frag2, PHerc. Paris 2 Fr143. [Coordinates in result.ppm](https://dl.ash2txt.org/fragments/Frag2/PHercParis2Fr143.volpkg/working/54keV_exposed_surface/) and [54 keV Zarr](https://dl.ash2txt.org/fragments/Frag2/PHercParis2Fr143.volpkg/volumes_zarr/54keV_3.24um_.zarr/). Use level 1. The similarly named surface_volume.ppm uses another coordinate frame.
* Frag5, PHerc. 1667 Cr1 Fr3. [Coordinates in result.ppm](https://dl.ash2txt.org/fragments/Frag5/PHerc1667Cr1Fr3.volpkg/working/PHerc1667Cr01Fr03_70keV_3.24um/surface_processing/) and [70 keV Zarr](https://dl.ash2txt.org/fragments/Frag5/PHerc1667Cr1Fr3.volpkg/volumes_zarr/70keV_3.24um_.zarr/). Use level 1.

## Method references

* [Least-squares horizons with local slopes and multigrid correlations](https://doi.org/10.1190/geo2017-0830.1), Geophysics, 2018. Inspiration for constraints from profiles at several lateral separations.
* [CVEvolve](https://arxiv.org/abs/2605.11359), 2026 preprint. Inspiration for coarse-to-fine X-ray registration with subpixel estimation and a measure of local reliability.
* [Open Problems in the Vesuvius Challenge](https://scrollprize.org/2026_open_problems). Context on the effects of surface placement and winding identity.

This is an individual AI-assisted contribution by AmfixXx. AI assistance included literature search, algorithm design, implementation, measurement and documentation. No external model or fitted weights are needed for geometric inference.
