#!/usr/bin/env python3
"""
Every figure of the paper, written as a PDF into `paper/figures/` under the paper's file name. Each
builder returns its figure, so a notebook can display it.

Usage:
    python coninv_experiments/paper_figures.py                   # every figure
    python coninv_experiments/paper_figures.py rho_infeasibility # the figures whose file name contains it
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

from coninv_experiments import equality_tolerance as et
from coninv_experiments.common import REPO_ROOT
from coninv_experiments.paper_results import (
    CAM,
    CANDIDATE,
    DATASETS,
    MAIN,
    bootstrap_ci,
    constraint_types,
    fc_scores,
    infeasibility_measures,
    pooling_scores,
    tuning_scores,
)
from coninv_experiments.record_constraint_residuals import CHECKPOINTS
from coninv_experiments.run_paper_experiments import BASE_RHO_INIT

PAPER_FIGURES_DIR = REPO_ROOT / "paper" / "figures"
RESULTS = REPO_ROOT / "results" / "paper"


# Residual scales: LCLD's loan and account ratio, unnormalized and normalized

IDENTITIES = {
    "loan ratio": {
        "constraint": "loan amount over annual income ratio is consistent",
        "label": r"$r_{\mathrm{loan}} \cdot \mathrm{annual\_inc} - \mathrm{loan\_amnt}$",
        "scale_label": r"$\sigma(\mathrm{loan\_amnt})$",
    },
    "account ratio": {
        "constraint": "open over total accounts ratio is consistent",
        "label": r"$r_{\mathrm{acc}} \cdot \mathrm{total\_acc} - \mathrm{open\_acc}$",
        "scale_label": r"$\sigma(\mathrm{open\_acc})$",
    },
}
IDENTITY_COLORS = dict(zip(IDENTITIES, ["#2a78d6", "#eb6834"]))
BINS_PER_DECADE = 5
RESIDUAL_PANELS = {
    "violation": "unnormalized\n" + r"$|h|$",
    "normalized": "normalized\n" + r"$|h| \,/\, \sigma$",
}


def baseline_residuals_at_final_checkpoint(dataset):
    directory = RESULTS / "normalization" / dataset
    residuals = pd.read_csv(directory / "residuals.csv.gz")
    constraints = pd.read_csv(directory / "constraints.csv")
    residuals = residuals.merge(constraints[["constraint", "scale", "kind"]], on="constraint", validate="many_to_one")
    final = residuals[(residuals.arm == "naive") & (residuals.iteration == CHECKPOINTS[-1])]
    magnitude = np.where(final.kind == "ineq", final.residual.clip(lower=0), final.residual.abs())
    return final.assign(violation=magnitude, normalized=magnitude / final.scale)


def scale_text(scale):
    return f"{scale:,.0f}" if scale >= 100 else f"{scale:.2f}"


def residual_legend_handles(compared):
    histograms = [
        Patch(facecolor=IDENTITY_COLORS[name], edgecolor=IDENTITY_COLORS[name], alpha=0.4, label=spec["label"])
        for name, spec in IDENTITIES.items()
    ]
    scales = [
        Line2D(
            [],
            [],
            color=IDENTITY_COLORS[name],
            linestyle=":",
            linewidth=1.5,
            label=f"{spec['scale_label']} = {scale_text(compared[compared.identity == name].scale.iloc[0])}",
        )
        for name, spec in IDENTITIES.items()
    ]
    return histograms + scales


def residual_histogram(ax, compared, column):
    sns.histplot(
        data=compared,
        x=column,
        hue="identity",
        hue_order=list(IDENTITIES),
        palette=IDENTITY_COLORS,
        log_scale=True,
        binwidth=1 / BINS_PER_DECADE,
        stat="percent",
        common_norm=False,
        element="step",
        alpha=0.4,
        linewidth=1.2,
        legend=False,
        ax=ax,
    )
    ax.text(0.03, 0.92, RESIDUAL_PANELS[column], transform=ax.transAxes, ha="left", va="top", fontsize="small")
    ax.set(ylabel="rows (%)")


def residual_scales():
    sns.set_theme(style="whitegrid", context="paper")
    residuals = baseline_residuals_at_final_checkpoint("lcld")
    compared = pd.concat(
        [residuals[residuals.constraint == spec["constraint"]].assign(identity=name) for name, spec in IDENTITIES.items()],
        ignore_index=True,
    )
    assert (compared.violation > 0).all(), "a zero residual would fall off the log axis"

    fig, (raw_ax, normalized_ax) = plt.subplots(2, 1, figsize=(3.4, 4.0), sharex=True, sharey=True)
    residual_histogram(raw_ax, compared, "violation")
    residual_histogram(normalized_ax, compared, "normalized")
    normalized_ax.set_xlabel("residual magnitude")
    for name, frame in compared.groupby("identity"):
        raw_ax.axvline(frame.scale.iloc[0], color=IDENTITY_COLORS[name], linestyle=":", linewidth=1.5)
    normalized_ax.axvline(1, color=".3", linestyle=":", linewidth=1.5)
    fig.tight_layout()
    fig.legend(
        handles=residual_legend_handles(compared),
        loc="lower center",
        bbox_to_anchor=(0.5, raw_ax.get_position().y1),
        ncol=2,
        frameon=False,
        fontsize="small",
        handlelength=1.8,
        columnspacing=1.5,
    )
    return fig


# Equality tolerance: confusion matrices pooled over the eight identities

TOLERANCE_DATASETS = ("adult", "fin_data", "lcld")
TOLERANCE_LABELS = {
    "native": "float precision (native)",
    "decoding": "decoding (ours)",
    "TabLeak": f"TabLeak ({et.TABLEAK_TOLERANCE} std)",
}
CONFUSION_CELLS = np.array([("TP", "FN"), ("FP", "TN")])


def pooled_confusion():
    counts = pd.concat([et.confusion(name)[0] for name in TOLERANCE_DATASETS], ignore_index=True)
    return counts.groupby("tolerance")[["TP", "FN", "TN", "FP"]].sum()


def draw_confusion(ax, row, tolerance):
    values = np.array([[row.TP, row.FN], [row.FP, row.TN]])
    shares = values / values.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (i, j), name in np.ndenumerate(CONFUSION_CELLS):
        color = "white" if shares[i, j] > 0.5 else "0.15"
        ax.text(j, i, f"{name}\n{values[i, j]:,}\n{100 * shares[i, j]:.1f} %", ha="center", va="center", color=color, fontsize=7)
    ax.set_xticks([0, 1], ["violation", "satisfied"], fontsize=7)
    ax.set_yticks([0, 1], ["violating", "feasible"], rotation=90, va="center", fontsize=7)
    ax.set_title(TOLERANCE_LABELS[tolerance].replace(" (", "\n("), fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def tolerance_confusion():
    sns.set_theme(style="white", context="paper")
    pooled = pooled_confusion()
    fig, axes = plt.subplots(1, len(et.TOLERANCES), figsize=(3.4, 2.3), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.01, wspace=0.08)
    for ax, tolerance in zip(axes, et.TOLERANCES):
        draw_confusion(ax, pooled.loc[tolerance], tolerance)
    axes[0].set_ylabel("true class", fontsize=8)
    fig.supxlabel("test's call", fontsize=8)
    return fig


# Constraints per dataset: their count by scope, feature types and identity

FEATURE_COLORS = {"numerical": "#2a78d6", "categorical": "#eb6834", "hybrid": "#1baf7a"}
SCC_COLOR = 0.45 * np.array(to_rgb(FEATURE_COLORS["numerical"])) + 0.55


def constraint_counts():
    sns.set_theme(style="whitegrid", context="paper")
    constraints = constraint_types()
    datasets = list(DATASETS.values())
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for y, dataset in enumerate(datasets):
        counts = constraints[constraints.dataset == dataset].groupby(["scope", "features", "identity"]).size()
        left = 0
        for scope in ["SCC", "XCC"]:
            start = left
            for features, color in FEATURE_COLORS.items():
                for identity in [False, True]:
                    n = counts.get((scope, features, identity), 0)
                    if n:
                        ax.barh(y, n, left=left, height=0.45, color=SCC_COLOR if scope == "SCC" else color,
                                hatch="///" if identity else None, edgecolor="white", linewidth=1.2)
                        ax.text(left + n / 2, y, n, ha="center", va="center", fontsize=7,
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5} if identity else None)
                        left += n
            if left > start:
                ax.plot([start + 0.1, left - 0.1], [y - 0.3, y - 0.3], color="0.3", linewidth=0.8)
                ax.text((start + left) / 2, y - 0.33, scope, ha="center", va="bottom", fontsize=6.5, color="0.3")
    ax.set_yticks(range(len(datasets)), datasets)
    ax.set_xticks(range(0, constraints.groupby("dataset").size().max() + 1, 2))
    ax.set(xlabel="constraints", ylim=(len(datasets) - 0.45, -0.7))
    ax.grid(axis="y", visible=False)
    handles = [
        Patch(facecolor=SCC_COLOR, label="SCC, numerical"),
        *(Patch(facecolor=color, label=f"XCC, {features}") for features, color in FEATURE_COLORS.items()),
        Patch(facecolor="white", edgecolor="0.3", hatch="///", label="identity"),
    ]
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7)
    return fig


# The main evaluation: TabLeak against COIN on FC under the per-constraint schedule, mean over the batches with a 95% CI band

ARM_COLORS = dict(zip(MAIN.values(), sns.color_palette("deep", 2)))
SCORE_STYLES = {"CATS": ("cats", "-"), "TS": ("tableak", ":")}
PROJECTION_STYLES = {"before the projection": ("perfect", "-"), "after the projection": ("perfect_projected", "--")}


def arm_handles():
    return [Line2D([], [], color=color, linewidth=1.5, label=arm) for arm, color in ARM_COLORS.items()]


def style_handles(styles):
    return [Line2D([], [], color=".3", linestyle=style, linewidth=1.2, label=label) for label, (_, style) in styles.items()]


def legend_below(fig, handles, height):
    """One legend row of `handles` in the bottom `height` of the figure, the panels above it."""
    fig.tight_layout(rect=(0, height, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)


def arm_lines(ax, data, y, **line):
    sns.lineplot(
        data=data,
        x="iteration",
        y=y,
        hue="main",
        hue_order=list(MAIN.values()),
        palette=ARM_COLORS,
        errorbar=("ci", 95),
        seed=0,
        linewidth=1.2,
        legend=False,
        ax=ax,
        **line,
    )


def main_results():
    scores = fc_scores()
    return scores[scores.main.notna()]


def main_scores():
    """Both scores before the final projection, CATS solid and TS dotted, and the loss of the restart
    each result is matched to."""
    sns.set_theme(style="whitegrid", context="paper")
    scores = main_results()
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(7.0, 3.8), sharex=True)
    for column, dataset in enumerate(DATASETS.values()):
        data = scores[scores.dataset == dataset]
        for y, style in SCORE_STYLES.values():
            arm_lines(axes[0, column], data, y, linestyle=style)
        arm_lines(axes[1, column], data, "loss")
        axes[0, column].set(title=dataset, xscale="log", xlabel="", ylabel="")
        axes[1, column].set(xscale="log", yscale="log", xlabel="attack iterations", ylabel="")
    axes[0, 0].set_ylabel("score (%)")
    axes[1, 0].set_ylabel("reconstruction loss")
    legend_below(fig, [*arm_handles(), *style_handles(SCORE_STYLES)], height=0.06)
    return fig


def perfect_rows():
    """The share of rows with a per-row CATS of 1, before the final projection (solid) and after it
    (dashed)."""
    sns.set_theme(style="whitegrid", context="paper")
    scores = main_results()
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.0, 2.4), sharey=True)
    for ax, dataset in zip(axes, DATASETS.values()):
        for y, style in PROJECTION_STYLES.values():
            arm_lines(ax, scores[scores.dataset == dataset], y, linestyle=style)
        ax.set(title=dataset, xscale="log", xlabel="attack iterations", ylabel="")
    axes[0].set_ylabel("perfect rows (%)")
    legend_below(fig, [*arm_handles(), *style_handles(PROJECTION_STYLES)], height=0.1)
    return fig


def label_whole_decades(ax):
    """Label a log axis at its decades, spanning at least two."""
    low, high = np.log10(ax.get_ylim())
    if np.floor(high) - np.ceil(low) < 1:
        ax.set_ylim(10 ** np.floor(low), 10 ** np.ceil(high))
    ax.yaxis.set_minor_formatter(NullFormatter())


def infeasibility():
    """The infeasibility measure of the decoded reconstruction before the final projection."""
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.0, 2.4), sharex=True)
    for ax, (dataset, label) in zip(axes, DATASETS.items()):
        measures = infeasibility_measures(dataset)
        measures = measures[measures.result.isin(MAIN)]
        arm_lines(ax, measures.assign(main=measures.result.map(MAIN)), "violation")
        ax.set(title=label, xscale="log", yscale="log", xlabel="attack iterations", ylabel="")
        label_whole_decades(ax)
    axes[0].set_ylabel("infeasibility measure")
    legend_below(fig, arm_handles(), height=0.1)
    return fig


# Penalty schedules: the infeasibility measure of COIN under each schedule, as `infeasibility` has it for the per-constraint schedule

SCHEDULES = {
    "a2": r"per-constraint $\rho$",
    "alg_4_1": r"shared $\rho$",
    "fixed_rho": r"fixed $\rho$",
    "gradient_loss": "loss scheduling",
}
SCHEDULE_COLORS = dict(zip(SCHEDULES.values(), ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))


def schedule_legend_handles():
    return [Line2D([], [], color=SCHEDULE_COLORS[label], linewidth=1.5, label=label) for label in SCHEDULES.values()]


def rho_infeasibility():
    """COIN's infeasibility measure before the final projection under each penalty schedule."""
    sns.set_theme(style="whitegrid", context="paper")
    measures = pd.concat(
        [infeasibility_measures(dataset, variant).assign(schedule=label) for dataset in DATASETS for variant, label in SCHEDULES.items()],
        ignore_index=True,
    )
    measures = measures[measures.result == "constrained_pooled"]
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.0, 2.4), sharex=True)
    for ax, dataset in zip(axes, DATASETS.values()):
        sns.lineplot(
            data=measures[measures.dataset == dataset],
            x="iteration",
            y="violation",
            hue="schedule",
            hue_order=list(SCHEDULES.values()),
            palette=SCHEDULE_COLORS,
            errorbar=("ci", 95),
            seed=0,
            linewidth=1.2,
            legend=False,
            ax=ax,
        )
        ax.set(title=dataset, xscale="log", yscale="log", xlabel="attack iterations", ylabel="")
        label_whole_decades(ax)
    axes[0].set_ylabel("infeasibility measure")
    legend_below(fig, schedule_legend_handles(), height=0.1)
    return fig


# Pooling (appendix): CATS at 10k for each way of reporting the 30 restarts, with 95% bootstrap intervals

POOLING_TICKS = {"first": "first", CANDIDATE: "best\ncandidate", "median": "median", CAM: "CAM"}
ARM_OFFSETS = {"TabLeak": -0.15, "COIN": 0.15}
PROJECTION_MARKERS = {"before the projection": ("cats", -0.05, True), "after the projection": ("cats_projected", 0.05, False)}


def pooling(scores=None):
    """Filled markers before the final projection, hollow ones after it. `scores` defaults to
    `pooling_scores()`."""
    sns.set_theme(style="whitegrid", context="paper")
    scores = pooling_scores() if scores is None else scores
    positions = {aggregation: index for index, aggregation in enumerate(POOLING_TICKS)}
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(7.0, 2.5))
    for ax, dataset in zip(axes, DATASETS.values()):
        for (arm, aggregation), group in scores[scores.dataset == dataset].groupby(["arm", "aggregation"]):
            for column, offset, filled in PROJECTION_MARKERS.values():
                mean = group[column].mean()
                low, high = bootstrap_ci(group[column].to_numpy())
                color = ARM_COLORS[arm]
                ax.errorbar(
                    positions[aggregation] + ARM_OFFSETS[arm] + offset,
                    mean,
                    yerr=[[mean - low], [high - mean]],
                    fmt="o",
                    markersize=3.5,
                    color=color,
                    markerfacecolor=color if filled else "white",
                    elinewidth=1,
                    capsize=2,
                )
        ax.set(xticks=list(positions.values()), xticklabels=list(POOLING_TICKS.values()), title=dataset, ylabel="")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("CATS (%) at 10k")
    handles = [
        *(Line2D([], [], marker="o", markersize=4, linestyle="", color=color, label=arm) for arm, color in ARM_COLORS.items()),
        *(
            Line2D([], [], marker="o", markersize=4, linestyle="", color=".3", markerfacecolor=".3" if filled else "white", label=label)
            for label, (_, _, filled) in PROJECTION_MARKERS.items()
        ),
    ]
    legend_below(fig, handles, height=0.1)
    return fig


# Tuning (appendix): CATS of COIN under the per-constraint schedule for each (rho_min, rho_max) of the tuning stage

TUNING_ROWS = {
    True: "per-constraint schedule\n" + rf"from $\rho_{{\min}} = {BASE_RHO_INIT:g}$",
    False: "per-constraint schedule\n" + r"from a raised $\rho_{\min}$",
}
TABLEAK_LINE = {"color": ".4", "linestyle": "--"}


def tuning_curves():
    """CATS before the final projection in the tuning stage for each (rho_min, rho_max) of the
    per-constraint schedule; the runner calls rho_min `rho_init`."""
    sns.set_theme(style="whitegrid", context="paper")
    scores = tuning_scores()
    tableak = scores[scores.arm == "TabLeak"]
    coin = scores[scores.arm == "COIN"].sort_values(["rho_init", "rho_max"])
    coin = coin.assign(setting=[f"{rho_init:,g} → {rho_max:,g}" for rho_init, rho_max in zip(coin.rho_init, coin.rho_max)])
    fig, axes = plt.subplots(len(TUNING_ROWS), len(DATASETS), figsize=(7.0, 4.2), sharex=True, sharey="col", layout="constrained")
    for row, (from_base, title) in enumerate(TUNING_ROWS.items()):
        settings = coin[(coin.rho_init == BASE_RHO_INIT) == from_base]
        order = list(dict.fromkeys(settings.setting))
        palette = dict(zip(order, sns.color_palette("viridis", len(order))))
        for column, dataset in enumerate(DATASETS.values()):
            ax = axes[row, column]
            sns.lineplot(
                data=settings[settings.dataset == dataset],
                x="iteration",
                y="cats",
                hue="setting",
                hue_order=order,
                palette=palette,
                errorbar=("ci", 95),
                seed=0,
                linewidth=1.2,
                legend=False,
                ax=ax,
            )
            sns.lineplot(
                data=tableak[tableak.dataset == dataset],
                x="iteration",
                y="cats",
                errorbar=("ci", 95),
                seed=0,
                linewidth=1.2,
                ax=ax,
                **TABLEAK_LINE,
            )
            ax.set(title=dataset if row == 0 else "", xscale="log", ylabel="")
            ax.set_xlabel("attack iterations" if row == len(TUNING_ROWS) - 1 else "")
        axes[row, 0].set_ylabel("CATS (%)")
        handles = [
            *(Line2D([], [], color=palette[setting], linewidth=1.5, label=setting) for setting in order),
            Line2D([], [], linewidth=1.5, label="TabLeak", **TABLEAK_LINE),
        ]
        axes[row, -1].legend(handles=handles, title=title, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7, title_fontsize=7)
    return fig


FIGURES = {
    "plot_residual_scales.pdf": residual_scales,
    "plot_tolerance_confusion.pdf": tolerance_confusion,
    "plot_constraint_types.pdf": constraint_counts,
    "plot_main_scores.pdf": main_scores,
    "plot_perfect_rows.pdf": perfect_rows,
    "plot_infeasibility.pdf": infeasibility,
    "plot_rho_infeasibility.pdf": rho_infeasibility,
    "plot_restarts_projection.pdf": pooling,
    "plot_tuning_curves.pdf": tuning_curves,
}


def write(filename):
    fig = FIGURES[filename]()
    path = PAPER_FIGURES_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(REPO_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Write the paper's figures as PDFs into paper/figures/.")
    parser.add_argument("names", nargs="*", help="Write only the figures whose file name contains one of these")
    args = parser.parse_args()
    selected = [name for name in FIGURES if not args.names or any(part in name for part in args.names)]
    if not selected:
        parser.error(f"no figure matches {args.names}; available: {', '.join(FIGURES)}")
    for filename in selected:
        write(filename)


if __name__ == "__main__":
    main()
