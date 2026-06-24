#!/usr/bin/env python3
"""
Validate the released aortic aging-chart reference table.

Checks structure, completeness, family logic, the age grid, positivity, centile
monotonicity, and median==mu; then runs a round-trip integration test against
compute_centile.py (the table and the scoring engine must agree).

Usage:
    python validate_curves.py     # reads aorta_centile_curves.csv from this directory

Exits non-zero if any check fails. Needs: numpy, pandas, scipy (toolkit deps).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from compute_centile import centile_score, value_at_centile, quantile_value

# Reference table lives next to this script.
_HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(_HERE, "aorta_centile_curves.csv")
PLOTS_DIR = os.path.join(_HERE, "plots")          # per-phenotype comparison PNGs go here

# Expected schema (exact names + order) and the centile level -> column map.
KEYS = ["phenotype", "sex", "age", "family"]
PARAMS = ["mu", "sigma", "nu", "tau"]
CENTILE_MAP = {2.5: "c2.5", 5: "c5", 10: "c10", 25: "c25", 50: "c50",
               75: "c75", 90: "c90", 95: "c95", 97.5: "c97.5"}
CENT_COLS = list(CENTILE_MAP.values())
EXPECTED_COLS = KEYS + PARAMS + CENT_COLS

VALID_FAMILIES = {"NO", "BCCGo", "BCTo"}
N_PHENOTYPES_EXPECTED = 38

# Tolerances
MEDIAN_TOL = 1e-6      # |c50 - mu| <= MEDIAN_TOL * (|mu| + sigma)   (exact identity)
ABS_CENTILE = 0.5      # round-trip centile within 0.5 percentile points
REL_VALUE = 5e-3       # round-trip value within 0.5% ...
ABS_VALUE = 1e-4       # ... OR this absolute (for near-zero / signed measures)
N_ROUNDTRIP = 400      # random rows sampled for the integration test


class Report:
    def __init__(self):
        self.failed = 0
        self.passed = 0

    def check(self, name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        line = f"[{tag}] {name}"
        if detail:
            line += f"\n        {detail}"
        print(line)

    def section(self, title):
        print(f"\n=== {title} ===")


def _examples(df, mask, cols, n=3):
    bad = df.loc[mask, cols]
    return bad.head(n).to_string(index=False).replace("\n", "\n        ") if len(bad) else ""


def _computed_centiles(c, level):
    """Recompute the centile curve at `level` (0-100) from the LMS params in `c`,
    via the same engine math as compute_centile.py (vectorized over age)."""
    return quantile_value(c["family"].iloc[0], c["mu"].to_numpy(float),
                          c["sigma"].to_numpy(float), c["nu"].to_numpy(float),
                          c["tau"].to_numpy(float), level / 100.0)


def make_plots(df):
    """Per phenotype x sex: overlay the STORED centile columns (from the CSV) against
    the centiles RECOMPUTED from mu/sigma/nu/tau, plus a residual panel. Where the two
    diverge is exactly where the engine disagrees with the export (the round-trip test,
    visualized)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(PLOTS_DIR, exist_ok=True)
    levels = list(CENTILE_MAP.items())   # (level, column)
    for ph in sorted(df["phenotype"].unique()):
        sub = df[df["phenotype"] == ph]
        sexes = sorted(sub["sex"].unique())
        fig, axes = plt.subplots(2, len(sexes), figsize=(6.2 * len(sexes), 6.6),
                                 squeeze=False, sharex="col",
                                 gridspec_kw={"height_ratios": [3, 1]})
        for j, sx in enumerate(sexes):
            c = sub[sub["sex"] == sx].sort_values("age")
            age = c["age"].to_numpy()
            ax, axr = axes[0][j], axes[1][j]
            worst = 0.0
            for level, col in levels:
                stored = c[col].to_numpy(float)
                computed = _computed_centiles(c, level)
                ax.plot(age, stored, color="#1F5FA8", lw=1.5)                       # stored: solid
                ax.plot(age, computed, color="#B22222", lw=1.0, ls=(0, (4, 3)))     # computed: dashed
                d = computed - stored
                axr.plot(age, d, lw=0.8)
                if np.isfinite(d).any():
                    worst = max(worst, np.nanmax(np.abs(d)))
            ax.set_title(f"{sx}  ({c['family'].iloc[0]})   max|computed−stored| = {worst:.3g}")
            ax.set_ylabel(ph)
            ax.grid(alpha=0.25)
            axr.axhline(0, color="k", lw=0.6)
            axr.set_ylabel("computed − stored")
            axr.set_xlabel("Age (years)")
            axr.grid(alpha=0.25)
        # legend (proxy handles)
        axes[0][0].plot([], [], color="#1F5FA8", lw=1.5, label="stored (CSV)")
        axes[0][0].plot([], [], color="#B22222", lw=1.0, ls=(0, (4, 3)), label="computed (params)")
        axes[0][0].legend(loc="best", fontsize=8)
        fig.suptitle(f"{ph} — stored vs. computed centiles")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(os.path.join(PLOTS_DIR, f"{ph}.png"), dpi=130)
        plt.close(fig)
    print(f"\nWrote {df['phenotype'].nunique()} comparison plots to {PLOTS_DIR}/ "
          f"(stored CSV centiles vs. centiles recomputed from the params)")


def main():
    df = pd.read_csv(TABLE_PATH)
    R = Report()
    print(f"Loaded {TABLE_PATH}: {len(df):,} rows, {df.shape[1]} columns")

    # ---- 1. Schema ----
    R.section("Schema")
    R.check("columns match expected (names + order)",
            list(df.columns) == EXPECTED_COLS,
            f"got: {list(df.columns)}" if list(df.columns) != EXPECTED_COLS else "")

    # ---- 2. Completeness ----
    R.section("Completeness")
    key_nulls = df[KEYS + ["mu", "sigma"] + CENT_COLS].isna().any(axis=1)
    R.check("no nulls in keys / mu / sigma / centiles",
            not key_nulls.any(),
            f"{int(key_nulls.sum())} rows with nulls\n{_examples(df, key_nulls, EXPECTED_COLS)}")

    phenos = sorted(df["phenotype"].unique())
    R.check(f"phenotype count == {N_PHENOTYPES_EXPECTED}",
            len(phenos) == N_PHENOTYPES_EXPECTED,
            f"found {len(phenos)}: {phenos}")

    both_sex = df.groupby("phenotype")["sex"].nunique()
    R.check("both sexes present for every phenotype",
            (both_sex == 2).all(),
            f"phenotypes missing a sex: {both_sex[both_sex != 2].index.tolist()}")

    R.check("sex values are exactly {Female, Male}",
            set(df["sex"].unique()) <= {"Female", "Male"},
            f"unexpected: {set(df['sex'].unique()) - {'Female', 'Male'}}")

    # ---- 3. Family logic ----
    R.section("Family")
    R.check("family in {NO, BCCGo, BCTo}",
            set(df["family"].unique()) <= VALID_FAMILIES,
            f"unexpected: {set(df['family'].unique()) - VALID_FAMILIES}")

    fam_per = df.groupby(["phenotype", "sex"])["family"].nunique()
    R.check("one family per phenotype x sex",
            (fam_per == 1).all(),
            f"mixed: {fam_per[fam_per != 1].index.tolist()}")

    # nu present iff BCCGo/BCTo ; tau present iff BCTo
    nu_needed = df["family"].isin(["BCCGo", "BCTo"])
    R.check("nu present exactly when family is BCCGo/BCTo",
            (df["nu"].notna() == nu_needed).all(),
            f"{int((df['nu'].notna() != nu_needed).sum())} mismatched rows")
    tau_needed = df["family"].eq("BCTo")
    R.check("tau present exactly when family is BCTo",
            (df["tau"].notna() == tau_needed).all(),
            f"{int((df['tau'].notna() != tau_needed).sum())} mismatched rows")

    print(f"        families: {df.groupby('family')['phenotype'].nunique().to_dict()} "
          f"(phenotypes per family, may double-count if sexes differ)")

    # ---- 4. Age grid ----
    R.section("Age grid")
    R.check("age within [18, 100]",
            (df["age"] >= 18).all() and (df["age"] <= 100).all(),
            f"range observed: [{df['age'].min():.2f}, {df['age'].max():.2f}]")

    def _sorted(g):
        return g["age"].is_monotonic_increasing
    not_sorted = [k for k, g in df.groupby(["phenotype", "sex"]) if not _sorted(g)]
    R.check("age strictly sorted within each phenotype x sex",
            len(not_sorted) == 0, f"unsorted: {not_sorted[:5]}")

    steps = df.groupby(["phenotype", "sex"])["age"].apply(lambda a: np.diff(np.sort(a.unique())))
    all_steps = np.concatenate(steps.values) if len(steps) else np.array([])
    if len(all_steps):
        print(f"        age step: median={np.median(all_steps):.3f}  "
              f"min={all_steps.min():.3f} max={all_steps.max():.3f} yr; "
              f"~{len(df) // max(df.groupby(['phenotype','sex']).ngroups,1)} rows/curve")

    # ---- 5. Positivity (params only; signed measures legitimately go < 0) ----
    R.section("Positivity")
    sig_bad = df["sigma"] <= 0
    R.check("sigma > 0 everywhere", not sig_bad.any(),
            f"{int(sig_bad.sum())} rows\n{_examples(df, sig_bad, ['phenotype','sex','age','family','sigma'])}")
    mu_bad = df["family"].isin(["BCCGo", "BCTo"]) & (df["mu"] <= 0)
    R.check("mu > 0 for positive-support families (BCCGo/BCTo)", not mu_bad.any(),
            f"{int(mu_bad.sum())} rows\n{_examples(df, mu_bad, ['phenotype','sex','age','family','mu'])}")
    neg = df[(df[CENT_COLS] < 0).any(axis=1)]
    if len(neg):
        print(f"        INFO: {neg['phenotype'].nunique()} phenotype(s) have negative centiles "
              f"(expected for signed measures): {sorted(neg['phenotype'].unique())}")
        print(f"              families: {neg.groupby('family')['phenotype'].nunique().to_dict()}")

    # ---- 6. Centile monotonicity ----
    R.section("Centile monotonicity")
    cvals = df[CENT_COLS].to_numpy()
    mono = np.all(np.diff(cvals, axis=1) > 0, axis=1)
    R.check("c2.5 < c5 < ... < c97.5 at every row",
            mono.all(),
            f"{int((~mono).sum())} non-monotonic rows\n{_examples(df, ~mono, ['phenotype','sex','age']+CENT_COLS)}")

    # ---- 7. Engine median (p=0.5) reproduces stored c50 ----
    # NB: under Box-Cox truncation mu is NOT exactly the median, so we check the
    # engine's 0.5 quantile against the stored c50 (not mu == c50).
    R.section("Median (c50) consistency")
    bad, worst = 0, 0.0
    for (ph, sx), c in df.groupby(["phenotype", "sex"]):
        comp = quantile_value(c["family"].iloc[0], c["mu"].to_numpy(float),
                              c["sigma"].to_numpy(float), c["nu"].to_numpy(float),
                              c["tau"].to_numpy(float), 0.5)
        st = c["c50"].to_numpy(float)
        d = np.abs(comp - st)
        bad += int((d > np.maximum(REL_VALUE * np.abs(st), ABS_VALUE)).sum())
        worst = max(worst, float(np.nanmax(d)))
    R.check("engine median (p=0.5) reproduces stored c50",
            bad == 0, f"{bad} rows; worst |Δ|={worst:.2e}")

    # ---- 8. Round-trip integration test vs compute_centile.py ----
    R.section("Round-trip vs compute_centile.py")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(df), size=min(N_ROUNDTRIP, len(df)), replace=False)
    cent_off, val_off = [], []   # offenders: (delta, phenotype, family, sex, age, level, value, got)
    for i in idx:
        row = df.iloc[i]
        for level, col in CENTILE_MAP.items():
            r = centile_score(df, row["phenotype"], row["sex"], row["age"], row[col])
            dc = abs(r["centile"] - level)
            if dc > ABS_CENTILE:
                cent_off.append((dc, row["phenotype"], row["family"], row["sex"], row["age"], level, row[col], r["centile"]))
            v = value_at_centile(df, row["phenotype"], row["sex"], row["age"], level)
            dv = abs(v - row[col])
            if dv > max(REL_VALUE * abs(row[col]), ABS_VALUE):
                val_off.append((dv, row["phenotype"], row["family"], row["sex"], row["age"], level, row[col], v))

    R.check(f"value->centile recovers level (<{ABS_CENTILE} pts)",
            not cent_off, f"{len(cent_off)} mismatches; worst Δ={max((o[0] for o in cent_off), default=0):.2f} pts")
    R.check(f"centile->value recovers column (abs<{ABS_VALUE} or rel<{REL_VALUE})",
            not val_off, f"{len(val_off)} mismatches; worst |Δ|={max((o[0] for o in val_off), default=0):.2e}")

    # Print the worst offenders so we can see which FAMILY / phenotype breaks.
    def _dump(title, off):
        if not off:
            return
        print(f"        {title} ({len(off)} total) — by family: "
              f"{ {f: sum(1 for o in off if o[2]==f) for f in sorted({o[2] for o in off})} }")
        for d, ph, fam, sx, ag, lv, val, got in sorted(off, reverse=True)[:8]:
            print(f"          {ph[:36]:36s} {fam:6s} {sx[0]} age={ag:5.1f}  c{lv}: {val:.4g} -> {got:.4g}  (Δ{d:.3g})")
    _dump("value->centile offenders", cent_off)
    _dump("centile->value offenders", val_off)
    print(f"        ({len(idx)} rows x {len(CENTILE_MAP)} centiles tested)")

    # ---- Plots ----
    R.section("Plots")
    make_plots(df)

    # ---- Summary ----
    print(f"\n{'='*48}")
    print(f"SUMMARY: {R.passed} passed, {R.failed} failed")
    print(f"{'='*48}")
    sys.exit(1 if R.failed else 0)


if __name__ == "__main__":
    main()
