"""Create the label table, the test set and the federated partitions.

Outputs in '--data-dir':

    df_labels.csv   attack_cat_name/num, attack_type_name/num, count
    df_test.csv     stratified hold-out (10 % of every attack type by default)
    UNIFORM/uniform_part{i}.csv       every attack type split evenly across nodes
    UNBALANCED/unbalanced_part{i}.csv shared "big" types + types that exist on a single node only
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .data import CAT_ID, LABEL_MAPPING, TYPE_ID
from ..configs.utils import ensure_dir, get_logger

log = get_logger()

# Hand-made layout of the 10 types that have fewer than the maximum number of samples, indexed by sample count (rank 0 = most frequent). 
# Ranks 0 and 1 are shared by nodes 1 and 2; all other listed ranks live on exactly one node.
DEFAULT_EXCLUSIVE = {0: [2, 4, 5, 6, 7], 1: [0, 1, 3, 9], 2: [0, 1, 8]}
PLOT_CATEGORIES = ["DDoS", "Recon", "Spoofing", "Mirai", "DoS", "Brute Force", "Web-based"]


# Labels
def pretty_type_name(name: str, category: str) -> str:
    """Display names used in df_labels.csv (ids are unaffected)."""
    if category == "Web-based": return "WebBased-" + name
    if name == "VulnerabilityScan": return "Recon-VulnerabilityScan"
    if category == "Spoofing": return "Spoofing-" + re.sub("Spoofing[_-]?", "", name).replace("_", "")
    return name


def build_label_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["label"].value_counts().rename_axis("raw").reset_index(name="count")
    unknown = sorted(set(counts["raw"]) - set(LABEL_MAPPING))
    if unknown: raise ValueError(f"Labels not in LABEL_MAPPING: {unknown}")
    counts["attack_cat_name"] = counts["raw"].map(LABEL_MAPPING)
    counts["attack_cat_num"] = counts["attack_cat_name"].map(CAT_ID)
    counts["attack_type_num"] = counts["raw"].map(TYPE_ID)
    counts["attack_type_name"] = [
        "Benign" if raw == "BenignTraffic" else pretty_type_name(raw, cat) for raw, cat in zip(counts["raw"], counts["attack_cat_name"])]
    cols = ["attack_cat_name", "attack_cat_num", "attack_type_name", "attack_type_num", "count"]
    return counts[cols].sort_values("attack_type_num").reset_index(drop=True)


def add_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["grouped_label"], errors="ignore").copy()
    df["attack_type"] = df["label"].map(TYPE_ID)
    df["attack_cat"] = df["label"].map(LABEL_MAPPING).map(CAT_ID)
    return df


def strip_ids(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=["attack_cat", "attack_type"])


# Splitting
def stratified_test_split(df: pd.DataFrame, fraction: float, seed: int):
    test = df.groupby("attack_type", group_keys=False).sample(frac=fraction, random_state=seed)
    return df.drop(test.index), test


def _chunks(df: pd.DataFrame, nodes: int) -> List[pd.DataFrame]:
    """Equal slices; the last node takes the remainder (as in the notebook)."""
    per = len(df) // nodes
    return [df.iloc[i * per:(i + 1) * per if i < nodes - 1 else len(df)] for i in range(nodes)]


def _groups(df: pd.DataFrame, seed: int) -> Dict[int, pd.DataFrame]:
    return {t: g for t, g in df.groupby("attack_type", sort=False)}


def uniform_partitions(df: pd.DataFrame, nodes: int, seed: int) -> List[pd.DataFrame]:
    """Every attack type (and benign) is divided evenly between nodes."""
    parts: List[List[pd.DataFrame]] = [[] for _ in range(nodes)]
    for group in _groups(df, seed).values():
        for i, chunk in enumerate(_chunks(group, nodes)):
            parts[i].append(chunk)
    return [pd.concat(p, ignore_index=True) for p in parts]


def unbalanced_partitions(df: pd.DataFrame, nodes: int, seed: int, exclusive: Optional[Dict[int, List[int]]] = None) -> List[pd.DataFrame]:
    """Non-IID layout with roughly equal node sizes.
        - types with the maximum count and benign traffic: split evenly;
        - the two most frequent smaller types: complementary slices on nodes 1 and 2;
        - every other smaller type: whole, on the single node that 'exclusive' assigns it to.
    """
    if nodes != 3: raise ValueError("The unbalanced layout is defined for exactly 3 nodes")
    exclusive = DEFAULT_EXCLUSIVE if exclusive is None else exclusive

    # Count attack samples, excluding benign traffic
    df_attacks = df[df["attack_type"] != 0]["attack_type"].value_counts().reset_index(name="count")
    max_samples = df_attacks['count'].max()

    parts: List[List[pd.DataFrame]] = [[] for _ in range(nodes)]

    # 1. Distribute well-represented attack types equally
    equitative_types = df_attacks[df_attacks['count'] == max_samples]['attack_type'].reset_index(drop=True)
    samples_per_node = max_samples // nodes
    
    for attack in equitative_types:
        df_attack = df[df['attack_type'] == attack] # Filter by attack type
        num_samples = len(df_attack)

        for i in range(nodes):
            start_idx = i * samples_per_node
            end_idx = (start_idx + samples_per_node) if i < (nodes - 1) else num_samples  # Last node gets remaining data
            parts[i].append(df_attack.iloc[start_idx:end_idx])

    # 2. Distribute underrespresented attack types manually
    underrepresented = df_attacks[df_attacks['count'] != max_samples].reset_index(drop=True)

    for i in range(nodes):
        for idx in range(len(exclusive[i])):
            attack_type = underrepresented.iloc[exclusive[i][idx]]['attack_type']
            df_attack_type = df[df['attack_type'] == attack_type]
            
            if exclusive[i][idx] == 0:
                start_idx = (i-1) * samples_per_node
                end_idx = (start_idx + samples_per_node) if i < (nodes - 1) else len(df_attack_type)  # Last node gets remaining data
                parts[i].append(df_attack_type.iloc[start_idx:end_idx])
            
            elif exclusive[i][idx] == 1:
                start_idx = (i-1) * (len(df_attack_type) - samples_per_node)
                end_idx = len(df_attack_type) - samples_per_node if i < (nodes - 1) else len(df_attack_type)  # Last node gets remaining data
                parts[i].append(df_attack_type.iloc[start_idx:end_idx])
            
            else:
                parts[i].append(df_attack_type)

    # 3. Distribute benign samples equally
    df_benign = df[df['attack_cat'] == 0]
    num_benign = len(df_benign)
    benign_per_node = num_benign // nodes
    
    for i in range(nodes):
        start_idx = i * benign_per_node
        end_idx = start_idx + benign_per_node if i < nodes - 1 else num_benign  # Last node gets remaining data
        parts[i].append(df_benign.iloc[start_idx:end_idx])

    # 4. Concatenate each node's data
    result = [pd.concat(p, ignore_index=True) for p in parts]    
    return result

# Plots
def _cat_colors() -> Dict[str, tuple]:
    return dict(zip(PLOT_CATEGORIES, sns.color_palette("twilight_shifted", len(PLOT_CATEGORIES))))


def _legend(ax, colors) -> None:
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in PLOT_CATEGORIES], PLOT_CATEGORIES, title="Attack category", loc="lower right")


def plot_attack_types(parts: Dict[str, pd.DataFrame], labels: pd.DataFrame, path: Path, title: str) -> None:
    """One panel per node: samples per attack type (same order and x-limit in every panel)."""
    atk = labels[labels["attack_cat_name"] != "Benign"].sort_values(["count", "attack_type_name"],
                                                                      ascending=[False, True])
    colors = _cat_colors()
    bar_colors = [colors[c] for c in atk["attack_cat_name"]]
    tables = {n: p["attack_type"].value_counts().reindex(atk["attack_type_num"], fill_value=0) for n, p in parts.items()}
    xmax = max(t.max() for t in tables.values()) * 1.05
    fig, axes = plt.subplots(1, len(parts), figsize=(6 * len(parts) + 2, 10), sharey=True, squeeze=False)
    for ax, (name, counts) in zip(axes[0], tables.items()):
        ax.barh(atk["attack_type_name"], counts.to_numpy(), color=bar_colors)
        ax.set(title=name, xlabel="Count", xlim=(0, xmax))
        ax.grid(axis="x", linestyle="--", alpha=0.7)
    axes[0][0].invert_yaxis()
    _legend(axes[0][-1], colors)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_categories(parts: Dict[str, pd.DataFrame], labels: pd.DataFrame, path: Path, title: str) -> None:
    names = labels.drop_duplicates("attack_cat_num").set_index("attack_cat_num")["attack_cat_name"]
    fig, axes = plt.subplots(1, len(parts), figsize=(6 * len(parts), 6), squeeze=False)
    for ax, (name, df) in zip(axes[0], parts.items()):
        c = df["attack_cat"].value_counts().sort_values(ascending=False)
        bars = ax.barh([names[i] for i in c.index], c.to_numpy(), color="grey")
        for bar, v in zip(bars, c.to_numpy()):
            ax.text(v, bar.get_y() + bar.get_height() / 2, f" {v} ({100 * v / c.sum():.1f}%)", va="center", fontsize=9, fontweight="bold")
        ax.set(title=name, xlabel="Count", xlim=(0, c.max() * 1.35))
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="--", alpha=0.7)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_traffic(parts: Dict[str, pd.DataFrame], path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, len(parts), figsize=(5 * len(parts), 5), squeeze=False)
    for ax, (name, df) in zip(axes[0], parts.items()):
        n_benign = int((df["attack_cat"] == 0).sum())
        vals = [n_benign, len(df) - n_benign]
        bars = ax.bar(["Benign", "Attack"], vals, color="black")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v / 2, f"{100 * v / len(df):.2f}%", ha="center", color="white", fontsize=16, fontweight="bold")
        ax.set(title=name, ylabel="Count")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_partitions(parts: List[pd.DataFrame], folder: Path, prefix: str, zip_copy: bool) -> None:
    ensure_dir(folder)
    for i, part in enumerate(parts):
        out = strip_ids(part)
        out.to_csv(folder / f"{prefix}_part{i}.csv", index=False)
        if zip_copy: out.to_csv(folder / f"{prefix}_part{i}.zip", index=False, compression={"method": "zip", "archive_name": f"{prefix}_part{i}.csv"})


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Folder holding EquitativeDataset.csv; outputs go here too")
    p.add_argument("--input", default=None, help="Default: <data-dir>/EquitativeDataset.csv")
    p.add_argument("--output-dir", default=None, help="Default: datasets/df_labels.csv and df_test.csv")
    p.add_argument("--nodes", type=int, default=3)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--schemes", nargs="+", choices=["uniform", "unbalanced"], default=["uniform", "unbalanced"])
    p.add_argument("--unbalanced-map", default=None,
                   help='JSON like {"0":[2,4,5,6,7],"1":[3,9],"2":[8]} (rank of each node-exclusive type)')
    p.add_argument("--plots", action="store_true", help="Save distribution figures to <data-dir>/figures")
    p.add_argument("--zip", action="store_true", help="Also write a .zip next to every partition CSV")
    a = p.parse_args(argv)

    data_dir = Path(a.data_dir)
    src = Path(a.input) if a.input else data_dir / "EquitativeDataset.csv"
    df = add_ids(pd.read_csv(src).dropna().reset_index(drop=True))

    output_dir = Path(a.output_dir) if a.output_dir else Path("datasets")
    ensure_dir(output_dir)
    labels = build_label_table(df)
    labels.to_csv(output_dir / "df_labels.csv", index=False)

    train_val, test = stratified_test_split(df, a.test_fraction, a.seed)
    log.info("Test set: %d samples (%.2f%% of the dataset)", len(test), 100 * len(test) / len(df))
    strip_ids(test).to_csv(output_dir / "df_test.csv", index=False)

    exclusive = None
    if a.unbalanced_map is not None: exclusive = {int(k): v for k, v in json.loads(Path(a.unbalanced_map).read_text()).items()}

    schemes = {}
    if "uniform" in a.schemes: schemes["UNIFORM"] = uniform_partitions(train_val, a.nodes, a.seed)
    if "unbalanced" in a.schemes: schemes["UNBALANCED"] = unbalanced_partitions(train_val, a.nodes, a.seed, exclusive)
    for name, parts in schemes.items():
        save_partitions(parts, output_dir / name, name.lower(), a.zip)
        log.info("Saved %s partitions: %s", name, [len(x) for x in parts])

    if a.plots:
        fig_dir = ensure_dir(output_dir / "figures")
        non_benign = labels[labels["attack_cat_name"] != "Benign"]
        cat_counts = non_benign.groupby("attack_cat_name")["count"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(cat_counts.index, cat_counts.to_numpy(), color="grey")
        ax.set(xlabel="Count", title="Attack category distribution (full reduced dataset)")
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(fig_dir / "dataset_categories.png", dpi=130)
        plt.close(fig)

        plot_attack_types({"Whole dataset": df}, labels, fig_dir / "dataset_attack_types.png", "Attack types")
        test_parts = {"Test set": test}
        plot_attack_types(test_parts, labels, fig_dir / "test_attack_types.png", "Test dataset")
        plot_categories(test_parts, labels, fig_dir / "test_categories.png", "Test dataset")
        plot_traffic(test_parts, fig_dir / "test_traffic.png", "Test dataset")
        for name, parts in schemes.items():
            named = {f"Node {i + 1}": part for i, part in enumerate(parts)}
            plot_attack_types(named, labels, fig_dir / f"{name.lower()}_attack_types.png", f"{name} PARTITIONS")
            plot_categories(named, labels, fig_dir / f"{name.lower()}_categories.png", f"{name} PARTITIONS")
            plot_traffic(named, fig_dir / f"{name.lower()}_traffic.png", f"{name} PARTITIONS")
        log.info("Figures saved to %s", fig_dir)


if __name__ == "__main__":
    main()
