# Aortic Geometry Toolkit

> **This is the README for v1** (`AGT/aorta_processor.py`), the version described in the
> medRxiv preprint. For v2, see the [main README](../README.md).

A pure-Python pipeline for extracting thoracic aorta geometric phenotypes from
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) CT segmentations.
It builds the aortic centerline, reconstructs a smoothed surface mesh, and computes
per-region size, shape, curvature, and branch-angle measurements — using only
standard, pip-installable scientific libraries (no C++ build).

> **📥 Input — segment your CT first.** This toolkit operates on
> [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) output; it does
> **not** segment the CT itself. Run TotalSegmentator on your CT volumes to produce
> the multi-label NIfTI (`--ml`) *before* using this pipeline — see the
> [TotalSegmentator documentation](https://github.com/wasserth/TotalSegmentator)
> for how to install it and generate the segmentations.

## 🏷️ TotalSegmentator Label IDs (v2)

The pipeline reads these label IDs from a TotalSegmentator v2 multi-label
(`--ml`) output:

| Structure | Label ID |
|-----------|----------|
| Aorta | 52 |
| Vertebrae T1 | 43 |
| Vertebrae T12 | 32 |
| Brachiocephalic trunk | 54 |
| Subclavian artery right | 55 |
| Subclavian artery left | 56 |
| Common carotid artery right | 57 |
| Common carotid artery left | 58 |

## ⚙️ Installation

All dependencies are standard PyPI packages — no conda, no C++ compilation:

```bash
pip install -r requirements.txt
```

(`trimesh` is optional — it is used only for surface-mesh smoothing; the pipeline
runs without it and logs a warning.)

## 🚀 Quick Start

### Single Subject

```bash
python AGT/aorta_processor.py \
  --seg /path/to/totalseg_multilabel.nii.gz \
  --pid PATIENT_001 \
  --output-dir ./output
```

Branch landmarks (brachiocephalic trunk, left subclavian) are **auto-detected**
from the multi-label segmentation — no separate branch masks needed.

Outputs (in `--output-dir`):

- `PATIENT_001_aorta.json` — full result (phenotypes + centerline + mesh)
- `PATIENT_001_aorta.xlsx` — flat phenotype row
- `PATIENT_001_diameter_profile.csv` — per-point profile (with `--diameter-profile`)

### With Separate Branch Masks (Optional)

```bash
python AGT/aorta_processor.py \
  --seg /path/to/totalseg.nii.gz \
  --pid PATIENT_001 \
  --branch-dir /path/to/aortic_branches/ \
  --output-dir ./output
```

### Custom Inferior Crop Level

```bash
# Crop at T10 instead of T12
python AGT/aorta_processor.py --seg seg.nii.gz --inferior-vertebra vertebrae_T10

# No thoracic crop (full aorta)
python AGT/aorta_processor.py --seg seg.nii.gz --no-crop
```

### Export Diameter Profile

```bash
python AGT/aorta_processor.py --seg seg.nii.gz --pid P001 --diameter-profile
# Produces P001_diameter_profile.csv: per-point x,y,z,radius,diameter along the centerline
```

### Batch Processing

`compute_phenotypes.py` runs the pipeline over a manifest in two modes — `process`
(per-chunk, suited to a SLURM array) and `merge` (collate the chunk CSVs):

```bash
# Process one chunk of the manifest (e.g. one SLURM array task)
python AGT/compute_phenotypes.py process \
  --excel manifest.xlsx \
  --output-dir ./results \
  --chunk-id $SLURM_ARRAY_TASK_ID \
  --n-chunks 100

# Merge all chunk CSVs into the final table
python AGT/compute_phenotypes.py merge --output-dir ./results
```

The manifest is an `.xlsx`/`.csv` with one row per scan and at least:

| Column | Description |
|--------|-------------|
| `NIFTI_File` | Path to the TotalSegmentator multi-label NIfTI (**required**) |
| `subject_id` | Subject identifier (used as `pid`; optional) |
| `accession_number` | Scan/accession identifier (optional) |

To restrict to a subset of rows (e.g. a particular scan type), pass a generic
column filter — `--template-col COLUMN --template-values VAL1 VAL2 …` keeps only
rows whose `COLUMN` value is one of those listed. Omit both to process every row.

`merge` writes `aorta_phenotypes_all.{csv,xlsx}` plus an errors table.

## 📐 Phenotypes Extracted

### Per-Region (5 regions: overall, ascending, arch, descending arch, descending aorta)

| Phenotype | Unit | Description |
|-----------|------|-------------|
| Centerline length | cm | Arc length along centerline |
| Mean/Min/Max/Median diameter | cm | From distance-transform radius profile |
| Diameter std | cm | Standard deviation of diameter along region |
| Tortuosity | — | (arc length / chord length) − 1 |
| Linear length | cm | Chord distance between endpoints |
| Mean/Max curvature | 1/mm | Discrete Frenet-Serret |
| Mean torsion | 1/mm | Discrete Frenet-Serret |
| Cross-sectional area | cm² | Mean π·r² from radius profile |
| Eccentricity | 0–1 | Cross-section elongation (0 = circle) |
| Taper ratio | — | Proximal/distal diameter ratio |

### Global

| Phenotype | Unit | Description |
|-----------|------|-------------|
| Volume | cm³ | Voxel counting |
| Surface area | cm² | Triangle mesh area |
| Arch height | cm | Vertical z-extent of arch |
| Arch width | cm | Distance between arch endpoints |
| Brachiocephalic angle | deg | Branch take-off angle |
| Left subclavian angle | deg | Branch take-off angle |
| Left carotid angle | deg | Branch take-off angle |

## 🫀 Aortic Region Definition

### With Landmarks (Auto-detected or Provided)
When the brachiocephalic trunk (label 54) and left subclavian artery (label 56)
are present in the segmentation:
- **Ascending aorta**: aortic root to brachiocephalic trunk origin
- **Aortic arch**: brachiocephalic trunk to left subclavian artery
- **Descending aorta**: left subclavian to T12 level

### Geometric Fallback
Without landmarks:
- Apex = point of maximum z on the centerline
- Arch = top 30% of the z-range
- Ascending/descending split at the apex

The `arch_definition_method` field in the output records which was used
(`"landmark"` or `"geometric"`).

## 🔧 How It Works

| Step | Method |
|------|--------|
| Centerline | scikit-image 3D skeletonization + spline fitting |
| Radius estimation | Distance transform at skeleton voxels (sub-voxel) |
| Surface mesh | scikit-image `marching_cubes` + (optional) trimesh Taubin smoothing |
| Curvature / torsion | Discrete Frenet-Serret via numpy gradients |
| Arch definition | Anatomical landmarks (labels 54 / 56) with geometric fallback |
| Branches | Auto-detected from the multi-label segmentation |

## 🐍 API Usage

```python
import SimpleITK as sitk
from AGT.aorta_processor import AortaProcessor

seg = sitk.ReadImage("totalseg_multilabel.nii.gz")

processor = AortaProcessor(
    seg_image=seg,
    pid="PATIENT_001",
    crop_to_thorax=True,
    inferior_vertebra="vertebrae_T12",
    n_centerline_points=200,
    smooth_iterations=50,
)

results = processor.run()

# Access measurements
print(results.overall.centerline_length_cm)
print(results.aortic_arch.mean_diameter_cm)
print(results.ascending_aorta.taper_ratio)
print(results.brachiocephalic_angle_deg)
print(results.volume_cm3)
print(results.surface_area_cm2)
print(results.arch_definition_method)  # "landmark" or "geometric"

# Export
processor.export_json("output/patient_aorta.json")
processor.export_excel("output/patient_aorta.xlsx")
processor.export_diameter_profile_csv("output/patient_diameter_profile.csv")
```

## 📁 Files

```
AGT/                     — Core toolkit package
  aorta_processor.py     — pipeline (all processing + phenotypes + CLI + API)
  compute_phenotypes.py  — batch/SLURM driver (process + merge over a manifest)
aging_charts/            — Aortic aging chart reference curves: centile / z-score lookup + plots
requirements.txt       — Python dependencies
LICENSE                — CC BY-NC 4.0
```

The **[`aging_charts/`](../aging_charts/)** subdirectory ships the aortic aging
charts (age- and sex-specific GAMLSS centile references) with helpers to
score a new measurement (→ centile / z-score) or plot the reference chart.

## 📄 License

This work is licensed under the
[Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/).
You may share and adapt the material with attribution, but not for commercial
purposes. See [`LICENSE`](../LICENSE).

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
