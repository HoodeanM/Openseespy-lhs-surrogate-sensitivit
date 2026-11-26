"""
50-Sample Latin Hypercube Sampling (LHS) + OpenSeesPy + Lasso Surrogate & Sensitivity Study.

Runs 50 nonlinear fiber-section column simulations across 7 structural and
ground-motion parameters, fits 5-fold cross-validated Lasso surrogates using
structural properties and intensity measures (Sa(T1), PGV, Tp), saves the
dataset to CSV, and generates publication-ready summary plots.
"""

from __future__ import annotations

import csv
import os
import numpy as np
from scipy.stats import qmc
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_opensees import ColumnSample, run_column_analysis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PARAM_SPECS = [
    ("height_m",    "Column Height $H$",       4.5,   8.5),
    ("diameter_m",  "Column Diameter $D$",     0.85,  1.35),
    ("fc_mpa",      "Concrete $f'_c$",        28.0,  48.0),
    ("fy_mpa",      "Steel Yield $f_y$",     400.0, 520.0),
    ("rho_l",       "Rebar Ratio $\\rho_l$",   0.012, 0.028),
    ("pgv_ms",      "Pulse $PGV$",             0.25,  0.75),
    ("tp_s",        "Pulse Period $T_p$",      0.80,  1.60),
]

FEATURE_SPECS = [
    ("sa_avg_g",    "Avg. Spectral $S_{a,avg}$"),
    ("sa_t1_g",     "Spectral Accel. $S_a(T_1)$"),
    ("pgv_ms",      "Pulse Velocity $PGV$"),
    ("tp_s",        "Pulse Period $T_p$"),
    ("T1_s",        "Natural Period $T_1$"),
    ("height_m",    "Column Height $H$"),
    ("diameter_m",  "Column Diameter $D$"),
    ("rho_l",       "Rebar Ratio $\\rho_l$"),
    ("fc_mpa",      "Concrete $f'_c$"),
    ("fy_mpa",      "Steel Yield $f_y$"),
]


def run_lhs_campaign(n_samples: int = 50, seed: int = 2026) -> list[dict]:
    """Generate LHS samples and execute OpenSeesPy nonlinear dynamic analyses."""
    sampler = qmc.LatinHypercube(d=len(PARAM_SPECS), seed=seed)
    unit = sampler.random(n=n_samples)
    l_bounds = [p[2] for p in PARAM_SPECS]
    u_bounds = [p[3] for p in PARAM_SPECS]
    scaled = qmc.scale(unit, l_bounds, u_bounds)

    records = []
    for idx, row in enumerate(scaled, start=1):
        kwargs = {PARAM_SPECS[j][0]: float(row[j]) for j in range(len(PARAM_SPECS))}
        sample = ColumnSample(**kwargs)
        res = run_column_analysis(sample, dt=0.01, return_history=False)
        if not res["converged"]:
            continue
        rec = {"sample_id": idx, **kwargs, **res}
        records.append(rec)

    csv_path = os.path.join(RESULTS_DIR, "lhs_dataset.csv")
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"Completed {len(records)}/{n_samples} converged OpenSeesPy runs -> {csv_path}")
    return records


def plot_representative_hysteresis() -> None:
    """Plot base shear vs. drift hysteresis and cumulative energy for a representative sample."""
    rep = ColumnSample(height_m=6.5, diameter_m=1.05, fc_mpa=35.0, fy_mpa=450.0, rho_l=0.018, pgv_ms=0.65, tp_s=1.25)
    res = run_column_analysis(rep, dt=0.01, return_history=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=200)

    axes[0].plot(res["drift_pct"], res["base_shear_kn"], color="#1F497D", linewidth=1.4)
    axes[0].axhline(0, color="gray", linewidth=0.6, linestyle="--")
    axes[0].axvline(0, color="gray", linewidth=0.6, linestyle="--")
    axes[0].set_title(
        f"Nonlinear Fiber-Column Hysteresis ($T_1$={res['T1_s']:.2f} s)\n"
        f"Peak Drift={res['peak_drift_pct']:.2f}% | Residual={res['residual_drift_pct']:.2f}%",
        fontsize=10.5, fontweight="bold",
    )
    axes[0].set_xlabel("Top Drift Ratio (%)", fontsize=10)
    axes[0].set_ylabel("Base Shear (kN)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    ax1 = axes[1]
    ax2 = ax1.twinx()
    l1, = ax1.plot(res["time_s"], res["drift_pct"], color="#1F497D", linewidth=1.3, label="Drift Ratio (%)")
    l2, = ax2.plot(res["time_s"], res["cum_energy_kj"], color="#C0504D", linewidth=2.0, label="Cumulative Energy (kJ)")
    ax1.set_title(
        f"Drift & Hysteretic Energy History\n"
        f"Total Dissipated Energy = {res['hysteretic_energy_kj']:.1f} kJ",
        fontsize=10.5, fontweight="bold",
    )
    ax1.set_xlabel("Time (s)", fontsize=10)
    ax1.set_ylabel("Top Drift Ratio (%)", color="#1F497D", fontsize=10)
    ax2.set_ylabel("Cumulative Hysteretic Energy (kJ)", color="#C0504D", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.legend([l1, l2], ["Drift Ratio (%)", "Cumulative Energy (kJ)"], loc="center right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "hysteresis_and_energy.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def fit_and_plot_surrogates(records: list[dict]) -> None:
    """Fit 5-fold CV Lasso log-linear surrogates and plot parity + standardized sensitivities."""
    X = np.array([[np.log(max(r[f[0]], 1e-6)) for f in FEATURE_SPECS] for r in records], dtype=np.float64)
    y_drift = np.log(np.array([r["peak_drift_pct"] for r in records], dtype=np.float64))
    y_energy = np.log(np.array([max(r["hysteretic_energy_kj"], 1e-3) for r in records], dtype=np.float64))

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    pipe_d = make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=20000, random_state=42))
    pipe_e = make_pipeline(StandardScaler(), LassoCV(cv=5, max_iter=20000, random_state=42))

    pred_d = cross_val_predict(pipe_d, X, y_drift, cv=cv)
    pred_e = cross_val_predict(pipe_e, X, y_energy, cv=cv)

    r2_d = r2_score(y_drift, pred_d)
    r2_e = r2_score(y_energy, pred_e)
    print(f"5-Fold CV Lasso R^2 -> ln(Peak Drift): {r2_d:.3f} | ln(Hysteretic Energy): {r2_e:.3f}")

    pipe_d.fit(X, y_drift)
    pipe_e.fit(X, y_energy)
    coef_d = pipe_d.named_steps["lassocv"].coef_
    coef_e = pipe_e.named_steps["lassocv"].coef_

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)

    obs_d = np.exp(y_drift)
    est_d = np.exp(pred_d)
    lims = [min(obs_d.min(), est_d.min()) * 0.85, max(obs_d.max(), est_d.max()) * 1.12]
    axes[0].scatter(obs_d, est_d, s=38, alpha=0.85, color="#1F497D", edgecolors="white", linewidth=0.5)
    axes[0].plot(lims, lims, "--", color="#C0504D", linewidth=1.5, label="1:1 Reference")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_title(
        f"5-Fold CV Lasso Surrogate: Peak Drift\n(Log-Space CV $R^2$ = {r2_d:.3f} | Energy CV $R^2$ = {r2_e:.3f})",
        fontsize=10.5, fontweight="bold",
    )
    axes[0].set_xlabel("Simulated OpenSeesPy Peak Drift (%)", fontsize=10)
    axes[0].set_ylabel("Lasso Surrogate Prediction (%)", fontsize=10)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    labels = [f[1] for f in FEATURE_SPECS]
    y_pos = np.arange(len(labels))
    h = 0.36
    axes[1].barh(y_pos - h / 2, coef_d, height=h, color="#1F497D", label="ln(Peak Drift)")
    axes[1].barh(y_pos + h / 2, coef_e, height=h, color="#2E8B57", label="ln(Hysteretic Energy)")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=9.5)
    axes[1].invert_yaxis()
    axes[1].set_title("Standardized Lasso Sensitivity Coefficients", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Standardized Effect Size (Log-Log Space)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.35)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "surrogate_and_sensitivity.png")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    plot_representative_hysteresis()
    records = run_lhs_campaign(n_samples=50, seed=2026)
    fit_and_plot_surrogates(records)
