"""Charts of the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED_INK = "#666666"
GRID = "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
GROUPS = {0: ("No diabetes", BLUE), 1: ("Diabetes", ORANGE)}
BINS = 24


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED_INK,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.axisbelow": True,
            "xtick.color": MUTED_INK,
            "ytick.color": MUTED_INK,
            "grid.color": GRID,
            "legend.frameon": False,
        }
    )


def plot_rates(axes: Axes, rates: pd.Series, title: str) -> None:
    """Horizontal bars with the value written at the end of each bar."""
    bars = axes.barh(rates.index.astype(str), rates, color=BLUE, height=0.6)
    axes.bar_label(bars, fmt="{:.0%}", padding=4, color=INK)
    axes.set(title=title, xlim=(0, 1), xticks=[])
    axes.spines[["bottom", "left"]].set_visible(False)
    axes.tick_params(left=False)
    axes.invert_yaxis()


def plot_distributions(patients: pd.DataFrame, columns: dict[str, str]) -> None:
    """One row per column, one panel per outcome, so the shapes can be compared directly."""
    figure, grid = plt.subplots(
        len(columns), 2, figsize=(10, 2.4 * len(columns)), sharex="row", layout="constrained"
    )
    for row, (column, label) in zip(grid, columns.items(), strict=True):
        edges = np.histogram_bin_edges(patients[column].dropna(), bins=BINS)
        for axes, (outcome, (name, color)) in zip(row, GROUPS.items(), strict=True):
            values = patients.loc[patients["Outcome"] == outcome, column].dropna()
            axes.hist(
                values,
                bins=edges,
                weights=np.full(len(values), 100 / len(values)),
                color=color,
                edgecolor="white",
                linewidth=1.5,
            )
            axes.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            axes.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            axes.set(title=name, xlabel=label)
            axes.grid(axis="y")
        row[1].sharey(row[0])
        row[0].set_ylabel("Share of group")
    plt.show()


def plot_comparison(results: pd.DataFrame) -> None:
    ordered = results.iloc[::-1]
    _, axes = plt.subplots(figsize=(8, 3), layout="constrained")
    axes.errorbar(
        ordered["roc_auc"],
        ordered.index,
        xerr=ordered["roc_auc_std"],
        fmt="o",
        color=BLUE,
        markersize=8,
        linewidth=2,
    )
    axes.set(title="Cross-validated ROC AUC, mean and standard deviation")
    axes.margins(y=0.15)
    axes.grid(axis="x")
    plt.show()


def plot_test_result(target: pd.Series, predicted: np.ndarray, scores: pd.Series) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        target,
        predicted,
        display_labels=[label for label, _ in GROUPS.values()],
        cmap=BLUES,
        colorbar=False,
        ax=left,
    )
    left.set(title="Test patients", xlabel="Predicted", ylabel="Real")
    RocCurveDisplay.from_predictions(
        target, scores, ax=right, curve_kwargs={"color": BLUE, "linewidth": 2}
    )
    right.plot([0, 1], [0, 1], color=MUTED_INK, linewidth=1, linestyle="--")
    right.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    right.get_legend().remove()
    plt.show()


def plot_importance(importance: pd.Series) -> None:
    ordered = importance.sort_values(ascending=False)
    _, axes = plt.subplots(figsize=(8, 3.4), layout="constrained")
    bars = axes.barh(ordered.index, ordered, color=BLUE, height=0.6)
    axes.bar_label(bars, fmt="{:.3f}", padding=4, color=INK)
    axes.set(title="ROC AUC lost when a column is shuffled", xticks=[])
    axes.spines[["bottom", "left"]].set_visible(False)
    axes.tick_params(left=False)
    axes.margins(x=0.1)
    axes.invert_yaxis()
    plt.show()
