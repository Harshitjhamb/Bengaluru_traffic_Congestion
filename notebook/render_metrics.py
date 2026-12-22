"""Regenerate the README figures with python -m notebook.render_metrics."""

import json

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from app.engine import ROOT, load_bundle


def main():
    output = ROOT / "assets"
    output.mkdir(exist_ok=True)
    metrics = json.loads((ROOT / "models/metrics.json").read_text())
    ink = "#143948"
    for i, (task, title, names, color) in enumerate(
        [
            ("priority", "Incident priority", ["Low", "High"], "#08665D"),
            ("closure", "Road closure", ["No", "Yes"], "#754124"),
        ],
        1,
    ):
        v = metrics[task]
        values = np.array(v["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(5, 4.7))
        ax.set_title(
            f"{title}  ·  Later incidents",
            pad=28,
            weight="bold",
            fontsize=13,
            color=ink,
        )
        ax.text(
            0.5,
            1.02,
            f"Threshold {v['threshold']:.1%}     |     Recall {v['recall']:.1%}",
            ha="center",
            transform=ax.transAxes,
            fontsize=10,
            color=ink,
        )
        ax.imshow(
            values,
            cmap=LinearSegmentedColormap.from_list("score", ["#EFF5F6", color]),
            vmin=0,
        )
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.tick_params(length=0, pad=8, labelcolor=ink)
        ax.set_xlabel("Predicted", color=ink)
        ax.set_ylabel("Recorded", color=ink)
        for y, x in np.ndindex(2, 2):
            ax.text(
                x,
                y,
                f"{values[y, x]:,}",
                ha="center",
                va="center",
                weight="bold",
                size=21,
                color="white" if values[y, x] > 0.55 * values.max() else ink,
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.savefig(
            output / f"model{i}_confusion_matrix.png",
            dpi=140,
            bbox_inches="tight",
            pad_inches=0.22,
        )
        plt.close(fig)
    model = load_bundle()["priority"]
    ranks = sorted(
        zip(model.feature_importances_, model.get_booster().feature_names, strict=True)
    )[-12:]
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    ax.barh([name for _, name in ranks], [v for v, _ in ranks], color="#08766C")
    ax.set_title(
        "Priority classifier  ·  Top 12 features",
        loc="left",
        pad=14,
        weight="bold",
        color=ink,
    )
    ax.set_xlabel("Normalized gain", color=ink)
    ax.tick_params(length=0, labelcolor=ink)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(output / "model1_feature_importance.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
