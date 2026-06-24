#!/usr/bin/env python3
"""
Aortic aging charts — centile / z-score lookup
==============================================

Given the released reference table (`aorta_centile_curves.csv`) and a new
measurement, return its age- and sex-specific centile and z-score against the
aortic aging charts.

The table stores, per phenotype x sex over an age grid, the fitted GAMLSS
distribution parameters and selected centiles:

    phenotype, sex, age, family, mu, sigma, nu, tau, c2.5, c5, c10, c25, c50,
    c75, c90, c95, c97.5

`family` is one of:
    NO     — Normal:           z = (x - mu) / sigma
    BCCGo  — Box-Cox Cole-Green (LMS): mu = median (M), sigma = CV (S), nu = power (L)
    BCTo   — Box-Cox t:        as BCCGo, plus tau = degrees of freedom

For the Box-Cox families the standardized variable is truncated to keep the
measurement positive (the Cole-Green normalization, exactly as gamlss
`pBCCGo`/`qBCCGo` / `pBCTo`/`qBCTo`): with a = 1/(sigma*|nu|),

    z is restricted to  z > -a (nu>0)  or  z < a (nu<0),

and the CDF is renormalized over that range. This reduces to the plain LMS
formula when a is large (small sigma*|nu|), and prevents the support-boundary
blow-up at the tails of high-spread phenotypes.

mu/sigma/nu/tau are interpolated to the requested age, then the family's
quantile/CDF gives the centile and z-score.

CLI:
    python compute_centile.py --table aorta_centile_curves.csv \
        --phenotype aortic_arch_mean_diameter_cm --sex female --age 55 --value 3.1
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

_EPS = 1e-7


# ── Family quantile / CDF (vectorized over mu/sigma/nu/tau arrays; scalar p/value) ──

def _bounds(cdf, a, nu):
    """Cole-Green truncation bounds (lo, hi) in CDF space for the valid z-range."""
    lo = np.where(nu > _EPS, cdf(-a), 0.0)
    hi = np.where(nu < -_EPS, cdf(a), 1.0)
    return lo, hi


def quantile_value(family, mu, sigma, nu, tau, p):
    """Measurement value at probability `p` (0-1) under the fitted family."""
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    if family == "NO":
        return mu + sigma * stats.norm.ppf(p)

    nu = np.asarray(nu, float)
    if family == "BCCGo":
        cdf, ppf = stats.norm.cdf, stats.norm.ppf
    elif family == "BCTo":
        tau = np.asarray(tau, float)
        cdf = lambda x: stats.t.cdf(x, tau)
        ppf = lambda q: stats.t.ppf(q, tau)
    else:
        raise ValueError(f"Unsupported family: {family!r}")

    nu_safe = np.where(np.abs(nu) > _EPS, nu, 1.0)
    a = np.where(np.abs(nu) > _EPS, 1.0 / (sigma * np.abs(nu_safe)), np.inf)
    lo, hi = _bounds(cdf, a, nu)
    z = ppf(lo + p * (hi - lo))
    with np.errstate(invalid="ignore", divide="ignore"):
        base = np.maximum(1.0 + nu_safe * sigma * z, 0.0)
        val_bc = mu * base ** (1.0 / nu_safe)
        val_log = mu * np.exp(sigma * z)
    return np.where(np.abs(nu) > _EPS, val_bc, val_log)


def cdf_prob(family, mu, sigma, nu, tau, value):
    """Cumulative probability (0-1) of `value` under the fitted family."""
    mu = np.asarray(mu, float)
    sigma = np.asarray(sigma, float)
    value = np.asarray(value, float)
    if family == "NO":
        return stats.norm.cdf((value - mu) / sigma)

    nu = np.asarray(nu, float)
    if family == "BCCGo":
        cdf = stats.norm.cdf
    elif family == "BCTo":
        tau = np.asarray(tau, float)
        cdf = lambda x: stats.t.cdf(x, tau)
    else:
        raise ValueError(f"Unsupported family: {family!r}")

    nu_safe = np.where(np.abs(nu) > _EPS, nu, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(np.abs(nu) > _EPS,
                     ((value / mu) ** nu_safe - 1.0) / (nu_safe * sigma),
                     np.log(value / mu) / sigma)
    a = np.where(np.abs(nu) > _EPS, 1.0 / (sigma * np.abs(nu_safe)), np.inf)
    lo, hi = _bounds(cdf, a, nu)
    return (cdf(z) - lo) / (hi - lo)


# ── Table lookup ──

def _interp_params(curve: pd.DataFrame, age: float) -> dict:
    """Interpolate (mu, sigma, nu, tau) to `age` along one phenotype x sex curve."""
    c = curve.sort_values("age")
    a = c["age"].to_numpy()
    if age < a.min() or age > a.max():
        raise ValueError(
            f"age {age} is outside the chart's supported range "
            f"[{a.min():.1f}, {a.max():.1f}] for this phenotype/sex."
        )
    out = {"family": str(c["family"].iloc[0])}
    for p in ("mu", "sigma", "nu", "tau"):
        vals = c[p].to_numpy(dtype=float)
        out[p] = float(np.interp(age, a, vals)) if not np.all(np.isnan(vals)) else np.nan
    return out


def _select_curve(table: pd.DataFrame, phenotype: str, sex: str) -> pd.DataFrame:
    sex_norm = {"f": "Female", "female": "Female", "m": "Male", "male": "Male"}.get(
        str(sex).strip().lower(), str(sex)
    )
    curve = table[(table["phenotype"] == phenotype) & (table["sex"] == sex_norm)]
    if curve.empty:
        phenos = sorted(table["phenotype"].unique())
        raise ValueError(
            f"No curve for phenotype={phenotype!r}, sex={sex_norm!r}. "
            f"Available phenotypes: {phenos}"
        )
    return curve


def centile_score(table: pd.DataFrame, phenotype: str, sex: str,
                  age: float, value: float) -> dict:
    """Return {'z': ..., 'centile': ...} for `value` at the given age and sex."""
    p = _interp_params(_select_curve(table, phenotype, sex), age)
    prob = float(cdf_prob(p["family"], p["mu"], p["sigma"], p["nu"], p["tau"], value))
    prob = min(max(prob, _EPS), 1.0 - _EPS)
    z = float(stats.norm.ppf(prob))
    return {"z": z, "centile": prob * 100.0, **p}


def value_at_centile(table: pd.DataFrame, phenotype: str, sex: str,
                     age: float, centile: float) -> float:
    """Inverse lookup: the measurement value at a given centile (0-100)."""
    p = _interp_params(_select_curve(table, phenotype, sex), age)
    return float(quantile_value(p["family"], p["mu"], p["sigma"], p["nu"], p["tau"],
                                centile / 100.0))


def load_table(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description="Aortic aging-chart centile / z-score lookup")
    ap.add_argument("--table", required=True, help="aorta_centile_curves.csv")
    ap.add_argument("--phenotype", required=True)
    ap.add_argument("--sex", required=True, help="female / male")
    ap.add_argument("--age", type=float, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--value", type=float, help="measurement -> centile + z")
    g.add_argument("--centile", type=float, help="centile (0-100) -> measurement value")
    args = ap.parse_args()

    table = load_table(args.table)
    if args.value is not None:
        r = centile_score(table, args.phenotype, args.sex, args.age, args.value)
        print(f"phenotype : {args.phenotype}")
        print(f"sex / age : {args.sex} / {args.age}")
        print(f"value     : {args.value}")
        print(f"family    : {r['family']}")
        print(f"z-score   : {r['z']:.3f}")
        print(f"centile   : {r['centile']:.1f}")
    else:
        v = value_at_centile(table, args.phenotype, args.sex, args.age, args.centile)
        print(f"phenotype : {args.phenotype}")
        print(f"sex / age : {args.sex} / {args.age}")
        print(f"centile   : {args.centile}")
        print(f"value     : {v:.4f}")


if __name__ == "__main__":
    main()
