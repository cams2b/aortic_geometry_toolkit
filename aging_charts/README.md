# 📈 Aortic Aging Charts — Reference Curves

Age- and sex-specific GAMLSS centile charts for the thoracic-aorta geometric
phenotypes, fit on the development cohort. With the released table you can
**score a new measurement** (→ centile / z-score), **look up a reference value**
(centile → measurement), or **plot the chart** — all without the raw data or the
fitting pipeline.

The table is **aggregate model output only** — fitted distribution parameters
over an age grid. It contains **no subject-level data**, and the curves are
**population-level** (study random effects excluded).

## 📁 Files

```
aorta_centile_curves.csv  — the reference table (per phenotype × sex × age)
compute_centile.py        — measurement ↔ centile / z-score lookup (CLI + API)
centile_plot.py           — render the centile chart for a phenotype (CLI + API)
```

Dependencies (already in the toolkit's `requirements.txt`): `numpy`, `scipy`,
`pandas`, `matplotlib`.

## 🚀 Quick start

**Score a measurement** — centile + z-score at a given age/sex:

```bash
python compute_centile.py --table aorta_centile_curves.csv \
  --phenotype aortic_arch_mean_diameter_cm --sex female --age 55 --value 3.1
```

**Inverse** — the reference value at a given centile:

```bash
python compute_centile.py --table aorta_centile_curves.csv \
  --phenotype aortic_arch_mean_diameter_cm --sex female --age 55 --centile 90
```

**Plot the chart** (optionally overlay a point, annotated with its centile):

```bash
python centile_plot.py --table aorta_centile_curves.csv \
  --phenotype aortic_arch_mean_diameter_cm --sex female \
  --age 55 --value 3.1 --out arch_diam_female.png
```

## 🧬 Table schema

One row per `phenotype × sex × age`:

| Column | Meaning |
|--------|---------|
| `phenotype` | Aortic phenotype (e.g. `aortic_arch_mean_diameter_cm`) |
| `sex` | `Female` / `Male` |
| `age` | Age in years (grid point) |
| `family` | Fitted GAMLSS distribution: `NO`, `BCCGo`, or `BCTo` |
| `mu`, `sigma`, `nu`, `tau` | Distribution parameters at this age (see below) |
| `c2.5 … c97.5` | Centile values at 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5 |

The `mu/sigma/nu[/tau]` columns fully determine the distribution at each age, so
you can recover **any** centile or z-score from them. The `c*` columns are the
same information pre-evaluated at the standard percentiles — convenient for
plotting and quick reads, and redundant with the parameters.

## 📐 How centiles are computed

Each chart is one of three GAMLSS families. For a measurement `x` at a given age:

**`NO` — Normal**
```
z = (x − mu) / sigma          mu = mean, sigma = SD
```

**`BCCGo` — Box-Cox Cole-Green (the LMS model)** — `mu` = median (M),
`sigma` = coefficient of variation (S), `nu` = Box-Cox power / skew (L):
```
z = ((x/mu)^nu − 1) / (nu · sigma)      (nu ≠ 0)
z = log(x/mu) / sigma                   (nu = 0)
```

**`BCTo` — Box-Cox t** — as `BCCGo` plus `tau` = degrees of freedom (heavier
tails); the standardized variable follows a Student-t(`tau`) instead of a normal.

The centile is the family CDF of `z`; the z-score reported is the
**normal-equivalent** `Φ⁻¹(centile)`.

**Box-Cox support (Cole-Green truncation).** For `BCCGo`/`BCTo` the transform is
only valid where `1 + nu·sigma·z > 0` (so that `x > 0`). The engine restricts the
standardized variable to that range and renormalizes the CDF over it — exactly as
gamlss's `pBCCGo`/`qBCCGo` and `pBCTo`/`qBCTo`. This matters only at the tails of
high-spread phenotypes (e.g. branch angles); elsewhere it reduces to the plain
LMS formula. The engine reproduces the stored `c*` columns to floating-point
precision (verified across all 38 phenotypes).

## 🐍 Python API

```python
import pandas as pd
from compute_centile import centile_score, value_at_centile

table = pd.read_csv("aorta_centile_curves.csv")

# measurement -> centile + z-score (params interpolated to the exact age)
r = centile_score(table, "aortic_arch_mean_diameter_cm", "female", age=55, value=3.1)
# r = {"z": ..., "centile": ..., "family": ..., "mu": ..., "sigma": ..., "nu": ..., "tau": ...}

# centile (0-100) -> reference measurement
v = value_at_centile(table, "aortic_arch_mean_diameter_cm", "female", age=55, centile=90)
```

| Function | Returns |
|----------|---------|
| `centile_score(table, phenotype, sex, age, value)` | `dict` with `z`, `centile` (0–100), and the interpolated `family`/`mu`/`sigma`/`nu`/`tau` |
| `value_at_centile(table, phenotype, sex, age, centile)` | `float` — measurement at that centile |
| `quantile_value(family, mu, sigma, nu, tau, p)` | low-level quantile (value at probability `p`), vectorized over param arrays |
| `cdf_prob(family, mu, sigma, nu, tau, value)` | low-level CDF (probability of `value`), vectorized |
| `load_table(path)` | read the CSV into a DataFrame |

`sex` accepts `female`/`male`/`f`/`m` (case-insensitive). Plotting:

```python
import pandas as pd
from centile_plot import plot_phenotype

table = pd.read_csv("aorta_centile_curves.csv")
plot_phenotype(table, "aortic_arch_mean_diameter_cm", sex="female",
               age=55, value=3.1, out="arch_diam_female.png")
```

## ⚠️ Notes & caveats

- **Age range.** Lookups are restricted to each chart's supported age range
  (no extrapolation beyond the data the model was fit on); out-of-range ages raise.
- **Population-level.** Curves exclude the study random effects — they are the
  fixed-effect reference, not specific to any contributing site.
- **Signed phenotypes.** A few measures (e.g. `*_mean_torsion`) are signed and
  fit with `NO`; their lower centiles can be negative — expected, not an error.
- **Units** are the phenotype's own (cm, cm², cm³, degrees, 1/mm, or unitless).

## 🛠️ Provenance

The table is exported from the fitted GAMLSS charts by two scripts in the
(non-public) charting pipeline:

- `385.export-reference-curves.r` — per phenotype, predicts the population-level
  (fixed-effect) distribution parameters + centiles over the age grid via the
  pipeline's own `Apply.Param`, and writes `reference_curve.csv`. Reads only
  fitted-model objects (`FIT.EXTRACT.rds`, `SUBSET.rds`) — never raw data.
- `386.merge-reference-curves.r` — concatenates all phenotypes into
  `aorta_centile_curves.csv`.

## 🙏 Acknowledgements

The centile-charting approach and plotting draw on:

- [Brain Charts — Lifespan](https://github.com/brainchart/Lifespan)
- [Population-specific brain charts](https://github.com/sunlianglong/Population-specific-brain-charts)
