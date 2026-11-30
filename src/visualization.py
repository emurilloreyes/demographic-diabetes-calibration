from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.calibration import calibration_curve

from .preprocessing import PROJECT_ROOT
from .evaluation import (
    APPROACH_FILES, ALGORITHMS, CALIBRATION_METHODS, METRICS,
    load_predictions, evaluate_all_approaches, combine_results,
    compare_approaches, summarize_approach_improvements,
    average_performance, category_performance,
)

FIGURES_PATH = PROJECT_ROOT / "results" / "figures"
APPROACH_ORDER = list(APPROACH_FILES)
APPROACH_SLUGS = {
    "Global": "global", "Demographic": "demographic",
    "Global w/ Demographic Calibration": "global_group",
}


def finish_figure(fig, save_path=None, show=True):
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_calibration_curves(y_true, predictions, title, strategy="uniform",
                            save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="black", label="Ideal Calibration")
    for name, y_pred in predictions.items():
        prob_true, prob_pred = calibration_curve(
            y_true, y_pred, n_bins=10, strategy=strategy
        )
        ax.plot(prob_pred, prob_true, marker="o", label=name)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(title)
    ax.legend()
    ax.grid()
    return finish_figure(fig, save_path, show)


def plot_all_calibration_curves(predictions, output_dir=None, show=False):
    for approach, categories in predictions.items():
        for category, groups in categories.items():
            for group, df in groups.items():
                for prefix, algorithm in ALGORITHMS.items():
                    if approach == "Global":
                        title = f"Global Baseline - {group.capitalize()} {algorithm}"
                    elif approach == "Demographic":
                        title = f"{group.capitalize()} {algorithm} Calibration"
                    else:
                        title = f"Global {group.capitalize()} {algorithm} Calibration"
                    for strategy in ["uniform", "quantile"]:
                        path = None if output_dir is None else (
                            Path(output_dir) / "calibration_curves" / strategy
                            / APPROACH_SLUGS[approach]
                            / f"{category}_{group}_{prefix}.png"
                        )
                        plot_calibration_curves(
                            df["y_true"],
                            {method.capitalize(): df[f"{prefix}_{method}"] for method in CALIBRATION_METHODS},
                            f"{title} ({strategy.capitalize()})",
                            strategy=strategy, save_path=path, show=show,
                        )


def plot_approach_calibration(predictions, category, group, model,
                              strategy="uniform", axis_limit=1.0,
                              save_path=None, show=True):
    fig, ax = plt.subplots(figsize=(7, 6))
    for approach in APPROACH_ORDER:
        df = predictions[approach][category][group]
        prob_true, prob_pred = calibration_curve(
            df["y_true"], df[model], n_bins=10, strategy=strategy
        )
        ax.plot(prob_pred, prob_true, marker="o", label=approach)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"{group} - {model} ({strategy})")
    ax.set_xlim(0, axis_limit)
    ax.set_ylim(0, axis_limit)
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return finish_figure(fig, save_path, show)


def plot_brier_improvements(approach_comparison, output_dir=None, show=True,
                            relative=False):

    if relative:
        columns = ["Demographic BSS", "Demographic Calibration BSS"]
        ylabel = "Relative Brier Score Improvement (BSS)"
        folder = "bss_improvements"
        fallback = 0.01
    else:
        columns = ["Demographic Improvement", "Demographic Calibration Improvement"]
        ylabel = "Brier Score Improvement"
        folder = "brier_improvements"
        fallback = 0.001

    max_improvement = approach_comparison[columns].abs().max().max()
    limit = max_improvement * 1.1 if max_improvement > 0 else fallback

    for algorithm in approach_comparison["Algorithm"].unique():
        for method in CALIBRATION_METHODS:
            subset = approach_comparison[
                (approach_comparison["Algorithm"] == algorithm) &
                (approach_comparison["Calibration"] == method)
            ]
            plot_data = subset.set_index("Group")[columns]
            ax = plot_data.plot(kind="bar", figsize=(12, 5))
            ax.set_ylim(-limit, limit)
            ax.axhline(0, color="black", linestyle="--")
            ax.set_title(f"{algorithm} - {method}" + (" (BSS)" if relative else ""))
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Demographic Group")
            if relative:
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            fig = ax.figure
            fig.tight_layout()
            path = None if output_dir is None else (
                Path(output_dir) / folder / f"{slug(algorithm)}_{method}.png"
            )
            finish_figure(fig, path, show)


def plot_average_bss(approach_comparison, output_dir=None, show=True):

    summary = summarize_approach_improvements(approach_comparison)
    columns = ["Demographic BSS", "Demographic Calibration BSS"]
    max_improvement = summary[columns].abs().max().max()
    limit = max_improvement * 1.1 if max_improvement > 0 else 0.01

    for algorithm in summary.index.get_level_values("Algorithm").unique():
        plot_data = summary.loc[algorithm, columns].reindex(CALIBRATION_METHODS)
        ax = plot_data.plot(kind="bar", figsize=(9, 5))
        ax.set_ylim(-limit, limit)
        ax.axhline(0, color="black", linestyle="--")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
        ax.set_title(f"Average BSS - {algorithm}")
        ax.set_ylabel("Mean Relative Brier Score Improvement (BSS)")
        ax.set_xlabel("Calibration Method")
        plt.setp(ax.get_xticklabels(), rotation=0)
        fig = ax.figure
        fig.tight_layout()
        path = None if output_dir is None else (
            Path(output_dir) / "average_bss" / f"{slug(algorithm)}.png"
        )
        finish_figure(fig, path, show)


def slug(value):
    return value.lower().replace(" ", "_")


def performance_plot_data(subset, metric):
    return subset.pivot(index="Approach", columns="Calibration", values=metric).reindex(
        index=APPROACH_ORDER, columns=CALIBRATION_METHODS
    )


def plot_average_performance(summary, metric, output_dir=None, show=True):

    for algorithm in summary["Algorithm"].unique():
        subset = summary[summary["Algorithm"] == algorithm]
        plot_data = performance_plot_data(subset, metric)
        ax = plot_data.plot(figsize=(10, 5), marker="o", linestyle="None", markersize=8)
        ax.set_title(f"Average {metric} - {algorithm}")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_xlabel("Experimental Approach")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        ax.legend(title="Calibration Method")
        ax.grid(axis="y", alpha=0.3)
        fig = ax.figure
        fig.tight_layout()
        path = None if output_dir is None else Path(output_dir) / "average_performance" / f"{slug(algorithm)}_{slug(metric)}.png"
        finish_figure(fig, path, show)


def plot_category_performance(summary, metric, output_dir=None, show=True):

    for algorithm in summary["Algorithm"].unique():
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        for category, ax in zip(["age", "sex", "income", "education"], axes.flatten()):
            subset = summary[(summary["Algorithm"] == algorithm) & (summary["Category"] == category)]
            plot_data = performance_plot_data(subset, metric)
            plot_data.plot(ax=ax, marker="o", linestyle="None", markersize=8)
            ax.set_title(category.capitalize())
            ax.set_ylabel(f"Mean {metric}")
            ax.set_xlabel("")
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["Global", "Demographic", "Global + Dem. Cal."])
            ax.grid(axis="y", alpha=0.3)
            ax.legend(title="Calibration Method")
        fig.suptitle(f"Average {metric} by Demographic Category - {algorithm}", fontsize=16)
        fig.tight_layout()
        path = None if output_dir is None else Path(output_dir) / "category_performance" / f"{slug(algorithm)}_{slug(metric)}.png"
        finish_figure(fig, path, show)


def generate_all_figures(predictions, comparison, output_dir=FIGURES_PATH, show=False):

    output_dir = Path(output_dir)
    plot_all_calibration_curves(predictions, output_dir, show)
    approach_comparison = compare_approaches(comparison)
    plot_brier_improvements(approach_comparison, output_dir, show)
    plot_brier_improvements(approach_comparison, output_dir, show, relative=True)
    plot_average_bss(approach_comparison, output_dir, show)
    for strategy, axis_limit in [("uniform", 1.0), ("quantile", 0.25)]:
        plot_approach_calibration(
            predictions, "age", "younger_adult", "log_reg_isotonic",
            strategy=strategy, axis_limit=axis_limit,
            save_path=output_dir / "approach_calibration" / f"age_younger_adult_log_reg_isotonic_{strategy}.png",
            show=show,
        )
    avg = average_performance(comparison)
    category = category_performance(comparison)
    for metric in METRICS:
        plot_average_performance(avg, metric, output_dir, show)
        plot_category_performance(category, metric, output_dir, show)


def main():
    predictions = load_predictions()
    comparison = combine_results(evaluate_all_approaches(predictions))
    generate_all_figures(predictions, comparison)
    print(f"Figures saved to {FIGURES_PATH}")


if __name__ == "__main__":
    main()
