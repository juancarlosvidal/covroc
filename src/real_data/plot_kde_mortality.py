"""Bivariate KDE figures of the NHANES cohort by mortality status (paper Figure 1 and
Supplementary Figures 10-12).

Reimplementation: the script that drew the published figures is not in the repository.
Its conventions were recovered from the published PNGs and the data, and checked by
redrawing the 3- and 8-year panels (whose data did not change) against them:

  * background: filled contours of a Gaussian KDE of the WHOLE cohort (both groups),
    scipy's default (Scott) bandwidth, viridis, with thin dark contour lines. Its peak
    matches the published colour-bar maxima (e.g. 1.98e-5 for male TAC x age against a
    colour bar topping at 2.1e-5);
  * red solid contours: KDE of the decedents within the horizon; blue dashed contours:
    KDE of the survivors;
  * axes from the 1st to the 99th percentile of each variable (e.g. male TAC 183.5 to
    1478.6, female BMI 17.8 to 52.8), which trims the heavy right tail of TAC.

One file per sex x horizon x variable pair, named as the published ones
(<sex>_<h>survived_y_died_<X>_vs_<Y>.png with h in 3/5/8), so they drop into the
manuscript's plots_kde_juntos/ folder unchanged.

Usage (from the repository root):
    python src/real_data/plot_kde_mortality.py -i data/cinco_fix -o output/kde_mortality
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

GENDER_FILES = {"male": "df_m.csv", "female": "df_f.csv"}
HORIZONS = {"tres": 3, "cinco": 5, "ocho": 8}
LABELS = {"TAC2": "Total Activity Count", "RIDAGEYR.x": "Age (years)",
          "BMI": "Body Mass Index (kg/m²)"}
PAIRS = [("TAC2", "RIDAGEYR.x"), ("TAC2", "BMI"), ("RIDAGEYR.x", "BMI")]


def _kde_on_grid(df, x, y, xx, yy):
    kde = gaussian_kde(df[[x, y]].to_numpy().T)
    return kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)


def plot_pair(df, sex, group_col, x, y, out_dir, n_grid, bg_levels, line_levels,
              lo_q, hi_q, dpi):
    xs = np.linspace(df[x].quantile(lo_q), df[x].quantile(hi_q), n_grid)
    ys = np.linspace(df[y].quantile(lo_q), df[y].quantile(hi_q), n_grid)
    xx, yy = np.meshgrid(xs, ys)

    z_all = _kde_on_grid(df, x, y, xx, yy)
    z_died = _kde_on_grid(df[df[group_col] == 1], x, y, xx, yy)
    z_surv = _kde_on_grid(df[df[group_col] == 0], x, y, xx, yy)

    h = HORIZONS[group_col]
    fig, ax = plt.subplots(figsize=(6.96, 5.6))
    cf = ax.contourf(xx, yy, z_all, levels=bg_levels, cmap="viridis")
    ax.contour(xx, yy, z_all, levels=bg_levels, colors="black", linewidths=0.5, alpha=0.4)
    fig.colorbar(cf, ax=ax)
    ax.contour(xx, yy, z_died, levels=line_levels, colors="red", linewidths=1.8,
               linestyles="solid")
    ax.contour(xx, yy, z_surv, levels=line_levels, colors="blue", linewidths=1.8,
               linestyles="dashed")
    ax.grid(True, color="white", alpha=0.25)
    ax.set_xlabel(LABELS[x], fontsize=12)
    ax.set_ylabel(LABELS[y], fontsize=12)
    ax.set_title(f"KDE 2D ({sex}, {h}-year mortality)", fontsize=14)
    ax.legend(handles=[Line2D([0], [0], color="red", lw=1.8, label=f"Mortality {h}y"),
                       Line2D([0], [0], color="blue", lw=1.8, ls="--", label="Survived")],
              loc="upper right", fontsize=9)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{sex}_{h}survived_y_died_{x}_vs_{y}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-i", "--input_dir", default="./data")
    p.add_argument("-o", "--output_dir", default="./output/kde_mortality")
    p.add_argument("-g", "--group_col", choices=list(HORIZONS), nargs="+",
                   default=list(HORIZONS), help="horizons to draw (default: all three)")
    p.add_argument("--n_grid", type=int, default=150)
    p.add_argument("--bg_levels", type=int, default=15)
    p.add_argument("--line_levels", type=int, default=7)
    p.add_argument("--lo_q", type=float, default=0.01)
    p.add_argument("--hi_q", type=float, default=0.99)
    p.add_argument("--dpi", type=int, default=150)
    a = p.parse_args()

    for sex, fname in GENDER_FILES.items():
        df = pd.read_csv(os.path.join(a.input_dir, fname))
        for g in a.group_col:
            for x, y in PAIRS:
                print("wrote", plot_pair(df, sex, g, x, y, a.output_dir, a.n_grid,
                                         a.bg_levels, a.line_levels, a.lo_q, a.hi_q, a.dpi))


if __name__ == "__main__":
    main()
