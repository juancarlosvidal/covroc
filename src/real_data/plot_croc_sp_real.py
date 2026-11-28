"""Per-subject covariate-specific AUC of the linear semiparametric benchmark on NHANES
(right-hand panels of Supplementary Figures 13-15, captioned "Semiparametric GAM model").

Reimplementation: the R script that drew the published panels is not in the repository.
What it did was recovered and checked against the published 3- and 8-year panels (whose
data did not change), which it reproduces point for point, outliers included:

  * ROCnReg::cROC.sp with formula.h = formula.d = TAC2 ~ BMI + RIDAGEYR (a LINEAR
    location model on TAC2 in its original scale, Gaussian errors -- not a GAM, whatever
    the caption says), fitted separately by sex, healthy = survivors of the horizon;
  * evaluated at every subject's own covariates (newdata = df);
  * plotted as 1 - AUC (TAC is protective) against age, one open circle per subject,
    y axis 0.4 to 0.8, in R base-graphics style.

The fit uses src/baselines/croc_linear_baseline.cROC_sp, the repository's Python port of
cROC.sp, validated against the R package by R/croc_sp_validation.R. No bootstrap is run:
the published panels show point estimates only (despite their "with 95% CI" title, kept
here so the regenerated panels look like the others).

Usage (from the repository root):
    python src/real_data/plot_croc_sp_real.py -i data/cinco_fix -o output/croc_sp_real -g cinco
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines"))
from croc_linear_baseline import cROC_sp  # noqa: E402

GENDER_FILES = {"female": "df_f.csv", "male": "df_m.csv"}
HORIZONS = ["tres", "cinco", "ocho"]


def per_subject_auc(df, horizon):
    d = df.rename(columns={"RIDAGEYR.x": "RIDAGEYR"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cROC_sp("TAC2 ~ BMI + RIDAGEYR", "TAC2 ~ BMI + RIDAGEYR", horizon, 0, d,
                      newdata=d, B=0)
    auc = np.asarray(res["AUC"])
    auc = auc[:, 0] if auc.ndim == 2 else auc
    return d["RIDAGEYR"].to_numpy(), 1.0 - auc


def plot_r_style(age, auc, path):
    """Mimic the published R base-graphics PNG (png(width=1100, height=750))."""
    fig = plt.figure(figsize=(11, 7.5), dpi=100)
    ax = fig.add_axes([0.075, 0.1, 0.9, 0.82])
    ax.scatter(age, auc, s=14, facecolors="none", edgecolors="black", linewidths=0.8)
    ax.set_ylim(0.38, 0.82)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xticks([20, 30, 40, 50, 60, 70, 80])
    ax.set_xlim(17.6, 82.4)
    ax.tick_params(direction="out", labelsize=9)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90)
        lab.set_va("center")
    ax.set_xlabel("Age", fontsize=9)
    ax.set_ylabel("AUC", fontsize=9)
    ax.set_title("AUC vs Age with 95% CI", fontsize=10, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input_dir", default="./data")
    p.add_argument("-o", "--output_dir", default="./output/croc_sp_real")
    p.add_argument("-g", "--group_col", choices=HORIZONS, nargs="+", default=HORIZONS)
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    for sex, fname in GENDER_FILES.items():
        df = pd.read_csv(os.path.join(a.input_dir, fname))
        for h in a.group_col:
            age, auc = per_subject_auc(df, h)
            stem = f"df_{sex[0]}_{h}_cROC.sp_age_vs_auc_with_CI"
            pd.DataFrame({"age": age, "auc": auc}).to_csv(
                os.path.join(a.output_dir, stem + ".csv"), index=False)
            path = os.path.join(a.output_dir, stem + ".png")
            plot_r_style(age, auc, path)
            print("wrote", path, f"(1-AUC {auc.min():.3f}-{auc.max():.3f})")


if __name__ == "__main__":
    main()
