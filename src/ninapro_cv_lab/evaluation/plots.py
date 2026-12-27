"""Publication figures (PNG 300 dpi, PDF and SVG) using Matplotlib's Agg backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def _save(fig: Figure, folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")


def confusion_figure(cm: np.ndarray, names: list[str], folder: Path) -> None:
    n = len(names)
    size = min(16, max(4, 0.35 * n + 2))
    fig = Figure(figsize=(size, size))
    ax = fig.subplots()
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), names, rotation=90, fontsize=7)
    ax.set_yticks(range(n), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    if n <= 15:
        for i in range(n):
            for j in range(n):
                if norm[i, j] >= 0.005:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, label="Row-normalised")
    _save(fig, folder, "confusion_matrix")


def f1_figure(per_class: list[dict], folder: Path) -> None:
    names = [c["class"] for c in per_class]
    fig = Figure(figsize=(max(5, 0.3 * len(names)), 3.5))
    ax = fig.subplots()
    ax.bar(range(len(names)), [c["f1"] for c in per_class], color="#3b7dd8")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, folder, "per_class_f1")


def latency_figures(samples: dict[str, np.ndarray], folder: Path) -> None:
    if not samples:
        return
    fig = Figure(figsize=(5, 3.5))
    ax = fig.subplots()
    for name, values in samples.items():
        ordered = np.sort(values)
        ax.plot(ordered, np.arange(1, len(ordered) + 1) / len(ordered), label=name)
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("CDF")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    _save(fig, folder, "latency_cdf")

    fig = Figure(figsize=(max(5, 0.7 * len(samples)), 3.5))
    ax = fig.subplots()
    ax.boxplot(list(samples.values()), showfliers=False)
    ax.set_xticks(range(1, len(samples) + 1), list(samples), rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Latency (ms)")
    ax.grid(axis="y", alpha=0.3)
    _save(fig, folder, "latency_boxplot")


def fps_accuracy_figure(points: list[tuple[str, float, float]], folder: Path) -> None:
    """``points`` are ``(label, classifier_fps, accuracy)``."""
    fig = Figure(figsize=(5, 3.5))
    ax = fig.subplots()
    for label, fps, accuracy in points:
        ax.scatter(fps, accuracy)
        ax.annotate(label, (fps, accuracy), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Classifier throughput (FPS, log scale)")
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    _save(fig, folder, "fps_vs_accuracy")
