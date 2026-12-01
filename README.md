# Aortic Geometry Toolkit

📄 **Preprint:** [Aortic Geometric Atlas: Centile-Based Reference Charts and Pathological Signatures Across the Adult Lifespan](https://doi.org/10.64898/2026.06.25.26356450) (medRxiv)

## 📰 News

**December 2026 — AGT v2 released.** The toolkit is undergoing a version upgrade as part of
the manuscript revision, and the v2 pipeline is now available in
[`AGT/aorta_processor_v2.py`](AGT/aorta_processor_v2.py) (see [Using v2](#-using-v2)).
**Some v2 methods do not fully align with the medRxiv preprint**, which describes v1, and
v2 is **subject to further change**. v1 ([`AGT/aorta_processor.py`](AGT/aorta_processor.py))
stays in the repository unchanged and reproduces the preprint.

Main changes in v2:

- **Cross-section diameters.** Diameters are measured on planes perpendicular to the
  centerline (double-oblique) at every centerline point, replacing the distance-transform
  radius estimates. Each section gives its area, the diameter from area (circle of equal
  area), the maximum Feret diameter (largest distance across) and the minimum Feret
  (caliper) diameter (narrowest width). Sections cut off by the T12 crop or by the sampling
  window are marked invalid and left out of the measurements.
- **Ellipticity index** (maximum Feret / minimum caliper diameter; 1 = circular) replaces
  eccentricity.
- **Centerline end effects.** The mask is resampled to 1 mm isotropic voxels before
  skeletonization, which removes the tilt of the sections near the root and T12 on
  anisotropic scans.
- **Removed phenotypes:** torsion, surface area, arch height and width, the radius-based
  minimum / median / standard deviation of diameter, and maximum curvature.
- **Quality-control flags** in every output row: incomplete aorta (cut by the scan edge or a
  partial T12), T1 direction mismatch, missing region, invalid cross-sections, fraction of
  the mask kept after cleaning, and the input voxel spacing.

## 🆕 Using v2

```python
import SimpleITK as sitk
from AGT.aorta_processor_v2 import AortaProcessor

seg = sitk.ReadImage("totalseg_multilabel.nii.gz")
results = AortaProcessor(seg_image=seg, pid="PATIENT_001").run()

print(results.ascending_aorta.diameter_max_cm)
print(results.qc_incomplete_aorta)
row = results.to_flat_dict()          # one flat row: <region>_<phenotype>, volume, angles, QC flags
```

Regions are `overall`, `ascending_aorta`, `aortic_arch` and `descending_aorta`; each has:

| Phenotype | Unit | Description |
|-----------|------|-------------|
| `centerline_length_cm` | cm | Arc length along the centerline |
| `linear_length_cm` | cm | Straight-line distance between the region's ends |
| `tortuosity` | — | (arc length / straight-line length) − 1 |
| `mean_curvature` | 1/mm | Discrete Frenet-Serret curvature |
| `taper_ratio` | — | Mean diameter of the first 10% of valid sections / last 10% (not computed for the arch) |
| `diameter_max_cm`, `diameter_mean_cm` | cm | Diameter from area (circle of equal area), max and mean over the region's sections |
| `feret_diameter_max_cm`, `feret_diameter_mean_cm` | cm | Maximum Feret diameter (largest distance across each section), max and mean |
| `caliper_diameter_max_cm`, `caliper_diameter_mean_cm` | cm | Minimum Feret (caliper) diameter (narrowest width of each section), max and mean |
| `area_mean_cm2` | cm² | Mean cross-sectional area |
| `ellipticity_mean`, `ellipticity_median`, `ellipticity_max` | — | Maximum Feret / minimum caliper diameter per section (1 = circular) |
| `n_centerline_points`, `n_valid_sections` | — | Points in the region, and sections used in the measurements |

Whole aorta: `volume_cm3` and the brachiocephalic, left carotid and left subclavian take-off
angles (`*_angle_deg`). Quality control: `qc_incomplete_aorta` (built from
`qc_aorta_touches_scan_top`, `qc_aorta_touches_scan_bottom`, `qc_t12_crop_applied` and
`qc_t12_partial`), `qc_t1_direction_mismatch`, `qc_region_missing`, `qc_invalid_sections` /
`n_invalid_sections` / `invalid_max_mm_from_end`, `qc_mask_fraction_kept`, plus the input voxel
spacing and an `errors` column. A value of −1 means "not computed".

For v1, the version described in the preprint, see the [v1 README](docs/README_v1.md).

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 📁 Files

```
AGT/                     — Core toolkit package
  aorta_processor.py     — v1 pipeline, as in the preprint (all processing + phenotypes + CLI + API)
  aorta_processor_v2.py  — v2 pipeline (manuscript revision; see News)
  compute_phenotypes.py  — batch/SLURM driver for v1 (process + merge over a manifest)
aging_charts/            — Aortic aging chart reference curves (v1): centile / z-score lookup + plots
docs/README_v1.md        — README for v1
requirements.txt       — Python dependencies
LICENSE                — CC BY-NC 4.0
```

The **[`aging_charts/`](aging_charts/)** were built with v1 (see the [v1 README](docs/README_v1.md)).

## 📄 License

This work is licensed under the
[Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
You may share and adapt the material with attribution, but not for commercial
purposes. See [`LICENSE`](LICENSE).

## 🙏 Acknowledgements

This toolkit builds on the following resources:

- **[TotalSegmentator](https://github.com/wasserth/TotalSegmentator)** — the CT
  organ segmentations this pipeline takes as input.
- **[Penn Medicine BioBank](https://pmbb.med.upenn.edu/)** — the clinical CT
  cohort used to develop and evaluate the pipeline.
- **[CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE)** — the
  public chest CT dataset used for additional development and validation.
- **[Brain Charts — Lifespan](https://github.com/brainchart/Lifespan)** — valuable
  reference code for centile-chart modelling and plotting.
- **[Population-specific brain charts](https://github.com/sunlianglong/Population-specific-brain-charts)**
  — valuable reference code for population-specific centile-chart construction and plotting.

## 📚 Citation

If you use this toolkit, please cite:

```bibtex
@article{beeche2026aortic,
  title     = {Aortic Geometric Atlas: Centile-Based Reference Charts and Pathological Signatures Across the Adult Lifespan},
  author    = {Beeche, Cameron A. and Tavolinejad, Hamed and Li, Zhirui and Fan, Zirui and Zhao, Bingxin and Wei, Heng and Steger, Leonard and Sharma, Rakesh and Ni, Luke and Zaman, Saif and Duda, Jeffrey and Gee, James and Verma, Anurag and Sagreiya, Hersh and Damrauer, Scott M. and Levin, Michael G. and Rader, Daniel and Goldberg, Ari and Chirinos, Julio A. and Witschey, Walter R. and {Penn Medicine Biobank}},
  journal   = {medRxiv},
  year      = {2026},
  doi       = {10.64898/2026.06.25.26356450},
  url       = {https://doi.org/10.64898/2026.06.25.26356450},
  publisher = {Cold Spring Harbor Laboratory Press}
}
```
