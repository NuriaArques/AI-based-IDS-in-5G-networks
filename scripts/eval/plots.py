"""Confusion-matrix plots written to PNG files."""

from pathlib import Path
from typing import Sequence, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

def type_to_category(labels: pd.DataFrame) -> dict:
    return dict(zip(labels["attack_type_num"], labels["attack_cat_num"]))


def category_names(labels: pd.DataFrame) -> pd.Series:
    return labels.drop_duplicates("attack_cat_num").set_index("attack_cat_num")["attack_cat_name"].sort_index()


def plot_confusion(y_true, y_pred, labels: Sequence[int], names: Sequence[str], path: Path, title: str,
                   errors_only: bool = False, cmap: str = "Reds", subtitle: Optional[str] = None, vmax: Optional[float] = None) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    if errors_only: np.fill_diagonal(cm, 0)
    size = max(5, 0.38 * len(labels))
    fig, ax = plt.subplots(figsize=(size + 3, size + 1))
    sns.heatmap(pd.DataFrame(cm, index=names, columns=names), annot=len(labels) <= 40, fmt="d", cmap=cmap,
                mask=(cm == 0), linewidths=0.4, linecolor="gray", annot_kws={"fontsize": 7}, vmax=vmax, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True")
    if subtitle:
        fig.suptitle(title, fontweight="bold")
        ax.set_title(subtitle, fontsize=10)
    else: ax.set_title(title, fontweight="bold")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_detection_by_type(y_true, y_pred, labels: pd.DataFrame, path: Path, title: str, subtitle: str = None) -> None:
    """Per attack type: correctly classified (black) vs missed (grey). y_* use AC ids (type id - 1)."""
    atk = labels[labels["attack_cat_name"] != "Benign"].sort_values("attack_type_num")
    ids = atk["attack_type_num"].to_numpy() - 1
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total = np.array([(y_true == i).sum() for i in ids])
    det = np.array([((y_true == i) & (y_pred == i)).sum() for i in ids])
    pos = np.arange(len(ids))

    fig, ax = plt.subplots(figsize=(10, 12))
    for s in ax.spines.values(): s.set_visible(False)
    ax.barh(pos, det, color="black", label="Detected")
    ax.barh(pos, total - det, left=det, color="lightgray", label="Undetected")
    ax.set_yticks(pos)
    ax.set_yticklabels(atk["attack_type_name"])
    ax.set(ylabel="Attack Type")
    ax.xaxis.set_visible(False)
    pad = max(total.max(), 1) * 0.01
    for p, d, t in zip(pos, det, total): ax.text(t + pad, p, f"{d}/{t} ({100 * d / t if t else 0:.2f}%)", va="center")
    ax.invert_yaxis()
    ax.legend()
    if subtitle:
        fig.suptitle(title, fontsize=16, fontweight="bold")
        ax.set_title(subtitle, fontsize=10)
    else: ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)