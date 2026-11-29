"""Training-curve analysis. 
Reads ''*_Metrics.csv'' files written by ''script.train.train'' and saves PNG figures.

Sub-commands
------------
models   compare architectures (DNN/CNN/CNN-LSTM) per aggregation strategy, per node and averaged
config   compare local-epoch settings and data partitions for one architecture
dp       compare privacy budgets (epsilon) or clipping norms against the non-DP baseline
"""

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..configs.utils import DPConfig, ensure_dir, get_logger, run_tag, safe

log = get_logger()
MODEL_COLORS = {"DNN": "powderblue", "CNN": "navy", "CNN-LSTM": "royalblue", "CNN-GAN": "teal"}
PARTITION_COLORS = {"UNIFORM": "gray", "UNBALANCED": "firebrick"}
ACC_STYLE = [Line2D([0], [0], color="black", lw=2, linestyle="-", label="Train"),
             Line2D([0], [0], color="black", lw=2, linestyle="--", label="Validation")]


# Loading / aggregation
def metrics_file(metrics_dir: Path, mode: str, epochs: int, partition: str, dp: Optional[DPConfig] = None) -> Optional[Path]:
    """Find ''<tag>_<partition>_Metrics.csv'' in the flat layout written by scripts.train.train, or in the
    notebooks' layout (''<mode>/'' and ''<mode>/DP/'' sub-folders)."""
    name = f"{run_tag(mode, epochs, dp)}_{safe(partition)}_Metrics.csv"
    for folder in (metrics_dir, metrics_dir / "DP", metrics_dir / mode, metrics_dir / mode / "DP"):
        if (folder / name).exists(): return folder / name
    return None


def load_metrics(metrics_dir: Path, mode: str, epochs: int, partition: str, dp: Optional[DPConfig] = None,  max_rounds: Optional[int] = None) -> pd.DataFrame:
    path = metrics_file(metrics_dir, mode, epochs, partition, dp)
    if path is None: raise FileNotFoundError(f"No metrics for {run_tag(mode, epochs, dp)} / {partition} under {metrics_dir}")
    df = pd.read_csv(path)
    if max_rounds is not None: df = df[df["Round"] < max_rounds]
    df["Epochs"], df["Partition"] = epochs, partition
    # global step = index of the local epoch counted over the whole run
    df["Step"] = df.groupby(["Model", "Strategy", "Node"]).cumcount()
    return df


def use_balanced_val(df: pd.DataFrame, partitions: Sequence[str] = ("UNBALANCED",), min_epochs: int = 1) -> pd.DataFrame:
    """Replace ValAcc by balanced accuracy on skewed partitions (the notebook did this for AC)."""
    if "BalValAcc" not in df.columns: return df
    df = df.copy()
    mask = df["Partition"].isin(partitions) & (df["Epochs"] >= min_epochs)
    df.loc[mask, "ValAcc"] = df.loc[mask, "BalValAcc"]
    return df.drop(columns=["BalValAcc"])


def aggregate_nodes(df: pd.DataFrame) -> pd.DataFrame:
    """Mean over nodes for every (model, strategy, global step)."""
    keep = [c for c in ("TrainAcc", "ValAcc", "BalValAcc", "TrainLoss") if c in df.columns]
    keys = ["Model", "Strategy", "Partition", "Epochs", "Round", "Step"]
    out = df.groupby(keys, as_index=False)[keep].mean()
    out = out.rename(columns={"Round": "GlobalRound", "Step": "GlobalStep"})
    return out


def _n_nodes(df: pd.DataFrame) -> int:
    return int(df["Node"].nunique())


def _title_block(fig, title: str, subtitle: str) -> None:
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.99)
    fig.text(0.5, 0.905, subtitle, ha="center", va="center", fontsize=11)


def _finish(fig, path: Path, top: float = 0.89) -> None:
    fig.tight_layout(rect=[0, 0, 1, top])
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log.info("saved %s", path)


# Plots
def plot_models_per_node(df: pd.DataFrame, mode: str, partition: str, epochs: int, rounds: int, out: Path) -> None:
    """One figure per strategy, one panel per node, every model's train/validation accuracy."""
    models = list(df["Model"].unique())
    lo = min(df[["TrainAcc", "ValAcc"]].min())
    hi = max(df[["TrainAcc", "ValAcc"]].max()) + 0.001
    handles = [Line2D([0], [0], color="w", markerfacecolor=MODEL_COLORS.get(m, "grey"), marker="o", markersize=8, label=m) for m in models]
    for strategy in df["Strategy"].unique():
        n = _n_nodes(df)
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False, sharey=True)
        _title_block(fig, f"{mode} - {partition} - {strategy}", f"Global rounds: {rounds} - Local epochs: {epochs}")
        for ax, node in zip(axes[0], sorted(df["Node"].unique())):
            for model in models:
                d = df[(df["Strategy"] == strategy) & (df["Node"] == node) & (df["Model"] == model)]
                col = MODEL_COLORS.get(model, "grey")
                ax.plot(d["Step"] + 1, d["TrainAcc"], "o-", ms=3, lw=1, color=col)
                ax.plot(d["Step"] + 1, d["ValAcc"], "s--", ms=3, lw=1, color=col)
            ax.set(title=f"Node {node + 1}", xlabel="Local epoch" if epochs > 1 else "Round", ylim=(lo, hi))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, alpha=0.7)
        axes[0][0].set_ylabel("Accuracy")
        axes[0][-1].legend(handles=[*ACC_STYLE, *handles], fontsize=8)
        _finish(fig, out / f"{mode}_{partition}_E{epochs}_models_{safe(strategy)}.png")


def plot_models_avg(avg: pd.DataFrame, mode: str, epochs: int, rounds: int, out: Path) -> None:
    """One figure per partition, one panel per strategy, node-averaged curves of every model."""
    models = list(avg["Model"].unique())
    strategies = list(avg["Strategy"].unique())
    lo = min(avg[["TrainAcc", "ValAcc"]].min())
    hi = max(avg[["TrainAcc", "ValAcc"]].max()) + 0.001
    handles = [Line2D([0], [0], color="w", markerfacecolor=MODEL_COLORS.get(m, "grey"), marker="o", markersize=8, label=m) for m in models]
    ncols = min(len(strategies), 4)
    nrows = int(np.ceil(len(strategies) / ncols))
    for partition in avg["Partition"].unique():
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False, sharey=True)
        _title_block(fig, f"{mode} - {partition} - mean accuracy", f"Global rounds: {rounds} - Local epochs: {epochs}")
        for ax in axes.flat[len(strategies):]: ax.axis("off")
        for ax, strategy in zip(axes.flat, strategies):
            for model in models:
                d = avg[(avg["Partition"] == partition) & (avg["Strategy"] == strategy) & (avg["Model"] == model)]
                col = MODEL_COLORS.get(model, "grey")
                ax.plot(d["GlobalStep"] + 1, d["TrainAcc"], "o-", ms=3, color=col)
                ax.plot(d["GlobalStep"] + 1, d["ValAcc"], "s--", ms=3, color=col)
            ax.set(title=strategy, xlabel="Round" if epochs == 1 else "Local epoch", ylim=(lo, hi))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, alpha=0.7)
        axes.flat[0].set_ylabel("Accuracy")
        axes.flat[min(len(strategies), axes.size) - 1].legend(handles=[*ACC_STYLE, *handles], fontsize=8)
        _finish(fig, out / f"{mode}_{partition}_E{epochs}_models_avg.png", top=0.89)


def plot_config(df: pd.DataFrame, mode: str, rounds: int, out: Path) -> None:
    """Per strategy and local-epoch setting: partitions compared node by node (x axis = local epochs)."""
    partitions = list(df["Partition"].unique())
    handles = [Line2D([0], [0], color="w", markerfacecolor=PARTITION_COLORS.get(p, "grey"), marker="o", markersize=8, label=p) for p in partitions]
    has_bal = "BalValAcc" in df.columns
    style = [*ACC_STYLE, *([Line2D([0], [0], color="black", lw=2, linestyle=":", label="Balanced val")] if has_bal else [])]
    for strategy in df["Strategy"].unique():
        d_s = df[df["Strategy"] == strategy]
        lo, hi = min(d_s[["TrainAcc", "ValAcc"]].min()), max(d_s[["TrainAcc", "ValAcc"]].max())
        for epochs in sorted(d_s["Epochs"].unique()):
            d_e = d_s[d_s["Epochs"] == epochs]
            n = _n_nodes(d_e)
            fig, axes = plt.subplots(1, n, figsize=(5 * n, 3.8), squeeze=False, sharey=True)
            _title_block(fig, f"{mode} - {d_e['Model'].iloc[0]} - {strategy}", f"Global rounds: {rounds} - Local epochs: {epochs}")
            for ax, node in zip(axes[0], sorted(d_e["Node"].unique())):
                for part in partitions:
                    d = d_e[(d_e["Partition"] == part) & (d_e["Node"] == node)]
                    col, x = PARTITION_COLORS.get(part, "grey"), np.arange(1, len(d) + 1)
                    ax.plot(x, d["TrainAcc"], "-", lw=1.5, color=col)
                    ax.plot(x, d["ValAcc"], "--", lw=1, color=col)
                    if has_bal and part == "UNBALANCED": ax.plot(x, d["BalValAcc"], ":", lw=1, color=col)
                ax.set(title=f"Node {node + 1}", xlabel="Epoch", ylim=(lo, hi))
                ax.set_xticks(sorted({*range(0, int(d_e.groupby(["Partition", "Node"]).size().max()) + 1, epochs)} - {0}))
                ax.grid(True, alpha=0.7)
            axes[0][0].set_ylabel("Accuracy")
            axes[0][-1].legend(handles=[*style, *handles], fontsize=7)
            _finish(fig, out / f"{mode}_config_{safe(strategy)}_E{epochs}.png", top=0.87)


def plot_dp(df: pd.DataFrame, mode: str, subtitle: str, out: Path, tag: str) -> None:
    """Per partition: one panel per node, one colour per privacy setting (baseline first, in black)."""
    settings = list(df["Setting"].unique())
    cmap = plt.get_cmap("tab10")
    colors = {s: ("black" if i == 0 else cmap((i - 1) % 10)) for i, s in enumerate(settings)}
    lo, hi = min(df[["TrainAcc", "ValAcc"]].min()), max(df[["TrainAcc", "ValAcc"]].max())
    handles = [Line2D([0], [0], color=colors[s], lw=2, label=s) for s in settings]
    for part in df["Partition"].unique():
        d_p = df[df["Partition"] == part]
        n = _n_nodes(d_p)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 4.5), squeeze=False, sharey=True)
        _title_block(fig, f"{mode} - {part} - differential privacy", subtitle)
        for ax, node in zip(axes[0], sorted(d_p["Node"].unique())):
            for s in settings:
                d = d_p[(d_p["Setting"] == s) & (d_p["Node"] == node)]
                x = np.arange(1, len(d) + 1)
                ax.plot(x, d["TrainAcc"], "-", lw=1, color=colors[s])
                ax.plot(x, d["ValAcc"], "--", lw=1, color=colors[s])
            ax.set(title=f"Node {node + 1}", xlabel="Epoch", ylim=(lo, hi))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, alpha=0.7)
        axes[0][0].set_ylabel("Accuracy")
        axes[0][-1].legend(handles=[*ACC_STYLE, *handles], fontsize=7)
        _finish(fig, out / f"{mode}_dp_{tag}_{safe(part)}.png", top=0.89)


# Commands
def cmd_models(a, out: Path) -> None:
    frames = []
    for part in a.partitions:
        df = load_metrics(Path(a.metrics_dir), a.mode, a.epochs, part, max_rounds=a.rounds)
        if a.strategies: df = df[df["Strategy"].isin(a.strategies)]
        plot_models_per_node(df, a.mode, part, a.epochs, a.rounds, out)
        frames.append(aggregate_nodes(df))
    plot_models_avg(pd.concat(frames, ignore_index=True), a.mode, a.epochs, a.rounds, out)


def cmd_config(a, out: Path) -> None:
    frames = []
    for part in a.partitions:
        for epochs in a.epochs_list:
            df = load_metrics(Path(a.metrics_dir), a.mode, epochs, part, max_rounds=a.rounds)
            frames.append(df[(df["Model"] == a.model) & (df["Strategy"].isin(a.strategies))])
    df = pd.concat(frames, ignore_index=True)
    if a.mode == "AC" and not a.no_balanced_val:  # as in the notebook: balanced accuracy on skewed data
        df = use_balanced_val(df, ("UNBALANCED",), min_epochs=2)
    plot_config(df, a.mode, a.rounds, out)


def cmd_dp(a, out: Path) -> None:
    if a.sweep == "eps":
        grid = [(e, a.max_grad_norm) for e in a.epsilons]
        label = lambda e, c: f"eps = {e:g}"
        subtitle_extra = f"max gradient norm {a.max_grad_norm:g}"
    elif a.sweep == "thr":
        grid = [(a.epsilon, c) for c in a.max_grad_norms]
        label = lambda e, c: f"C = {c:g}"
        subtitle_extra = f"epsilon {a.epsilon:g}"
    else:  # custom list of eps:clip pairs
        grid = [tuple(float(v) for v in s.split(":")) for s in a.configs]
        label = lambda e, c: f"eps = {e:g}, C = {c:g}"
        subtitle_extra = "custom settings"

    frames = []
    for part in a.partitions:
        base = load_metrics(Path(a.metrics_dir), a.mode, a.epochs, part, max_rounds=a.rounds)
        base = base[(base["Strategy"] == a.strategy) & (base["Model"] == a.model)].assign(Setting="no DP")
        frames.append(base)
        for eps, clip in grid:
            try:
                df = load_metrics(Path(a.metrics_dir), a.mode, a.epochs, part, DPConfig(eps, max_grad_norm=clip), max_rounds=a.rounds)
            except FileNotFoundError:
                log.warning("missing DP run eps=%g C=%g (%s) - skipped", eps, clip, part)
                continue
            df = df[(df["Strategy"] == a.strategy) & (df["Model"] == a.model)]
            if df.empty:
                log.warning("DP run eps=%g C=%g (%s) has no rows for %s / %s - skipped", eps, clip, part, a.model, a.strategy)
                continue
            frames.append(df.assign(Setting=label(eps, clip)))
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        raise SystemExit(f"No rows for model {a.model!r} with strategy {a.strategy!r}; check --model/--strategy")
    if a.mode == "AC" and not a.no_balanced_val: df = use_balanced_val(df, ("UNBALANCED",))
    subtitle = (f"{a.model} - {a.strategy} - rounds {a.rounds} - local epochs {a.epochs} - {subtitle_extra}")
    plot_dp(df, a.mode, subtitle, out, a.sweep)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--metrics-dir", required=True, help="e.g. runs/metrics/888888")
        sp.add_argument("--out-dir", default="runs/figures")
        sp.add_argument("--mode", choices=["AD", "AC", "FULL"], required=True)
        sp.add_argument("--rounds", type=int, default=10)
        sp.add_argument("--partitions", nargs="+", default=["UNIFORM", "UNBALANCED"])

    s = sub.add_parser("models", help="architectures x aggregation strategies")
    common(s)
    s.add_argument("--epochs", type=int, default=1, help="Local epochs of the runs to read")
    s.add_argument("--strategies", nargs="+", default=None, help="Subset of strategies to plot")
    s.set_defaults(fn=cmd_models)

    s = sub.add_parser("config", help="local epochs x partitions for one architecture")
    common(s)
    s.add_argument("--model", default="CNN")
    s.add_argument("--strategies", nargs="+", default=["GeomMedian"])
    s.add_argument("--epochs-list", type=int, nargs="+", default=[1, 3, 5, 10])
    s.add_argument("--no-balanced-val", action="store_true")
    s.set_defaults(fn=cmd_config)

    s = sub.add_parser("dp", help="privacy budget / clipping norm sweeps")
    common(s)
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--strategy", default="GeomMedian")
    s.add_argument("--model", default="CNN")
    s.add_argument("--sweep", choices=["eps", "thr", "custom"], default="eps")
    s.add_argument("--epsilons", type=float, nargs="+", default=[0.5, 1, 2, 3, 5, 10, 20])
    s.add_argument("--max-grad-norm", type=float, default=1.0, help="Fixed C for --sweep eps")
    s.add_argument("--epsilon", type=float, default=2.0, help="Fixed epsilon for --sweep thr")
    s.add_argument("--max-grad-norms", type=float, nargs="+", default=[0.5, 0.75, 1, 1.5, 2])
    s.add_argument("--configs", nargs="+", default=[], help="--sweep custom: eps:C pairs, e.g. 2:1 2.52:1.97")
    s.add_argument("--no-balanced-val", action="store_true")
    s.set_defaults(fn=cmd_dp)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    a = build_parser().parse_args(argv)
    out = ensure_dir(a.out_dir)
    a.fn(a, out)


if __name__ == "__main__":
    main()
