"""Vector-PDF figures, readable in grayscale (line styles + markers), all fonts 8 pt at 3.5 in width."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ARMS = ["V", "VM", "VL", "VLM"]
ALL_ARMS = ["V", "VMn", "VMh", "VMc", "VM", "VMf", "VL", "VLM", "VLMf"]
MODEL_LABEL = {"logreg": "LR", "xgboost": "XGB"}
WIDTH_IN = 3.5

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "lines.linewidth": 0.9, "lines.markersize": 3.5, "savefig.bbox": "tight",
})


def _other(h, hospitals):
    return [x for x in hospitals if x != h][0]


def fig_discrimination(main: pd.DataFrame, hospitals: list[str], path: Path):
    """AUROC and AUPRC by arm; internal vs transfer, for each test hospital."""
    fig, axes = plt.subplots(2, len(hospitals), figsize=(WIDTH_IN, 3.4), sharex=True)
    series = [("logreg", "internal", "o", "-", "black"), ("logreg", "transfer", "o", "--", "white"),
              ("xgboost", "internal", "s", "-", "black"), ("xgboost", "transfer", "s", "--", "white")]
    offs = np.linspace(-0.18, 0.18, len(series))
    x = np.arange(len(ARMS))
    for r, metric in enumerate(["auroc", "auprc"]):
        for c, H in enumerate(hospitals):
            ax = axes[r, c]
            S = _other(H, hospitals)
            for (model, kind, mk, ls, mfc), dx in zip(series, offs):
                setting = f"internal_{H}" if kind == "internal" else f"{S}->{H}"
                d = main[(main.model == model) & (main.setting == setting) & (main.metric == metric)]
                d = d.set_index("arm").reindex(ARMS)
                # percentile CIs need not contain the point estimate; clip so bars are never negative
                yerr = np.clip(np.vstack([d.estimate - d.ci_low, d.ci_high - d.estimate]), 0, None)
                ax.errorbar(x + dx, d.estimate, yerr=yerr, marker=mk, ls=ls, color="black",
                            mfc=mfc, mec="black", capsize=1.5, elinewidth=0.6,
                            label=f"{MODEL_LABEL[model]} {kind}")
            if r == 0:
                ax.set_title(f"Test hospital {H}\n(internal {H}; transfer {S}→{H})")
            if c == 0:
                ax.set_ylabel(metric.upper())
            ax.set_xticks(x, ARMS)
            ax.grid(axis="y", lw=0.3, color="0.8")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_reliability(cal: pd.DataFrame, hospitals: list[str], path: Path, min_rows: int = 50):
    """Reliability curves under transfer (decile bins of predicted risk, log-log axes)."""
    directions = [f"{_other(H, hospitals)}->{H}" for H in hospitals]
    styles = {"V": ("o", "-"), "VM": ("s", "--"), "VL": ("^", "-."), "VLM": ("D", ":")}
    cal = cal[(cal.bin_type == "quantile") & (cal.n_hours >= min_rows)]
    fig, axes = plt.subplots(2, len(directions), figsize=(WIDTH_IN, 3.7))
    for r, model in enumerate(["logreg", "xgboost"]):
        for c, setting in enumerate(directions):
            ax = axes[r, c]
            vals = []
            for arm in ARMS:
                d = cal[(cal.model == model) & (cal.setting == setting) & (cal.arm == arm)]
                d = d[(d.mean_predicted > 0) & (d.observed_rate > 0)]
                mk, ls = styles[arm]
                ax.plot(d.mean_predicted, d.observed_rate, marker=mk, ls=ls, color="black",
                        mfc="white", label=arm)
                vals += list(d.mean_predicted) + list(d.observed_rate)
            lo = max(min(vals) / 1.5, 1e-4) if vals else 1e-3
            ax.plot([lo, 1], [lo, 1], ls=(0, (1, 1)), color="0.5", lw=0.6)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(lo, 1)
            ax.set_ylim(lo, 1)
            ax.set_title(f"{MODEL_LABEL[model]}, {setting.replace('->', chr(8594))}")
            if r == 1:
                ax.set_xlabel("Mean predicted risk")
            if c == 0:
                ax.set_ylabel("Observed rate")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_importance(imp: pd.DataFrame, hospitals: list[str], path: Path):
    """Share of XGBoost total gain by feature group (VLM arm, full-source model)."""
    groups = list(dict.fromkeys(imp.group))
    hatches = ["////", "....", "xxxx", "\\\\\\\\"]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 1.9))
    x = np.arange(len(groups))
    wbar = 0.8 / len(hospitals)
    for i, H in enumerate(hospitals):
        d = imp[imp.source_hospital == H].set_index("group").reindex(groups)
        ax.bar(x + (i - (len(hospitals) - 1) / 2) * wbar, d.share_total_gain, width=wbar,
               color="white", edgecolor="black", hatch=hatches[i % 4], lw=0.6,
               label=f"Trained on {H}")
    nice = {"vital_values": "Vital\nvalues", "vital_rolling": "Vital\nrolling",
            "vital_process": "Vital\nprocess", "demographics": "Demo-\ngraphics",
            "lab_values": "Lab\nvalues", "lab_process": "Lab\nprocess (M)"}
    ax.set_xticks(x, [nice.get(g, g) for g in groups])
    ax.set_ylabel("Share of total gain")
    ax.legend(frameon=False, ncol=len(hospitals), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)
    plt.close(fig)


def fig_transfer_gap(diffs: pd.DataFrame, path: Path, metric: str = "auroc"):
    """Transfer gap (transfer minus internal, same target patients) by arm, with paired bootstrap CIs."""
    d = diffs[(diffs.contrast_type == "transfer_gap") & (diffs.metric == metric)]
    settings = sorted(d.setting.unique())
    fig, axes = plt.subplots(len(settings), 1, figsize=(WIDTH_IN, 1.6 * len(settings) + 0.5), sharex=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(ALL_ARMS))
    for ax, setting in zip(axes, settings):
        for (model, mk, mfc), dx in zip([("logreg", "o", "white"), ("xgboost", "s", "black")], (-0.15, 0.15)):
            e = d[(d.model == model) & (d.setting == setting)].set_index("contrast").reindex(ALL_ARMS)
            yerr = np.clip(np.vstack([e.estimate - e.ci_low, e.ci_high - e.estimate]), 0, None)
            ax.errorbar(x + dx, e.estimate, yerr=yerr, marker=mk, ls="none", color="black", mfc=mfc,
                        mec="black", capsize=1.5, elinewidth=0.6, label=MODEL_LABEL[model])
        ax.axhline(0, color="0.5", lw=0.6, ls=(0, (1, 1)))
        ax.set_title(setting.replace("->", chr(8594)).replace(" minus ", " minus "), loc="left")
        ax.set_ylabel(f"{metric.upper()} gap")
        ax.grid(axis="y", lw=0.3, color="0.8")
    axes[-1].set_xticks(x, ALL_ARMS)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    fig.savefig(Path(path).with_suffix(".png"), dpi=200)
    plt.close(fig)
