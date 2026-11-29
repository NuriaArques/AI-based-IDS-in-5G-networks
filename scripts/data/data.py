"""Data loading and preprocessing for CIC-IoT 2023 federated partitions."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


# Labels
LABEL_MAPPING: Dict[str, str] = {
    **{k: "DDoS" for k in [
        "DDoS-ACK_Fragmentation", "DDoS-UDP_Flood", "DDoS-SlowLoris", "DDoS-ICMP_Flood",
        "DDoS-RSTFINFlood", "DDoS-PSHACK_Flood", "DDoS-HTTP_Flood", "DDoS-UDP_Fragmentation",
        "DDoS-TCP_Flood", "DDoS-SYN_Flood", "DDoS-SynonymousIP_Flood", "DDoS-ICMP_Fragmentation"]},
    **{k: "DoS" for k in [
        "DoS-TCP_Flood", "DoS-HTTP_Flood", "DoS-SYN_Flood", "DoS-UDP_Flood"]},
    "DictionaryBruteForce": "Brute Force",
    **{k: "Spoofing" for k in ["MITM-ArpSpoofing", "DNS_Spoofing"]},
    **{k: "Recon" for k in [
        "Recon-PingSweep", "Recon-OSScan", "VulnerabilityScan", "Recon-PortScan", "Recon-HostDiscovery"]},
    **{k: "Web-based" for k in [
        "SqlInjection", "CommandInjection", "Backdoor_Malware", "Uploading_Attack", "XSS", "BrowserHijacking"]},
    **{k: "Mirai" for k in [
        "Mirai-greip_flood", "Mirai-greeth_flood", "Mirai-udpplain"]},
    "BenignTraffic": "Benign",
}

# Dropped before training.
LESS_IMPORTANT_FEATURES = [
    "drate", "fin_flag_number", "syn_flag_number", "rst_flag_number", "ack_flag_number",
    "ece_flag_number", "cwr_flag_number", "http", "dns", "telnet", "smtp", "ssh", "irc", "tcp",
    "udp", "dhcp", "arp", "icmp", "ipv", "llc", "number",
]
LABEL_COLUMNS = ["label", "attack_cat", "attack_type"]

# Integer ids: 0 = Benign, then everything else in plain alphabetical order of its raw name.
CATEGORIES: List[str] = ["Benign"] + sorted(set(LABEL_MAPPING.values()) - {"Benign"})
ATTACK_TYPES: List[str] = ["Benign"] + sorted(set(LABEL_MAPPING) - {"BenignTraffic"})
CAT_ID: Dict[str, int] = {c: i for i, c in enumerate(CATEGORIES)}
TYPE_ID: Dict[str, int] = {t: i for i, t in enumerate(ATTACK_TYPES)}
TYPE_ID["BenignTraffic"] = 0
MODES = ("AD", "AC", "FULL")


def load_label_table(path: str | Path) -> pd.DataFrame:
    """df_labels.csv: attack_cat_name/num, attack_type_name/num, count."""
    df = pd.read_csv(path)
    required = {"attack_cat_name", "attack_cat_num", "attack_type_name", "attack_type_num"}
    missing = required - set(df.columns)
    if missing: raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df


def num_classes(mode: str) -> int:
    """AD: benign/attack. AC: attack types only (benign removed). FULL: benign + attack types."""
    return {"AD": 2, "AC": len(ATTACK_TYPES) - 1, "FULL": len(ATTACK_TYPES)}[mode]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Clean one raw CIC-IoT partition and add integer label columns.

    Output columns: features, 'label' (0 benign / 1 attack), 'attack_cat' (category id), 'attack_type' (type id, 0 = benign).
    """
    df = df.dropna().copy()
    df.columns = df.columns.str.lower().str.replace(" ", "_")
    if "magnitue" in df.columns:  # typo present in the public CIC-IoT 2023 CSVs
        df["magnitude"] = df.pop("magnitue")
    df = df.drop(columns=[c for c in ("grouped_label", "attack_cat", "attack_type") if c in df.columns])

    raw = df["label"]
    unknown = sorted(set(raw) - set(TYPE_ID) - {"Benign"})
    if unknown: raise ValueError(f"Labels not in LABEL_MAPPING: {unknown}")
    raw = raw.replace({"Benign": "BenignTraffic"})

    df["attack_type"] = raw.map(TYPE_ID).astype(int)
    df["attack_cat"] = raw.map(LABEL_MAPPING).map(CAT_ID).astype(int)
    df["label"] = (df["attack_type"] != 0).astype(int)
    return df.drop(columns=LESS_IMPORTANT_FEATURES)


# Global scaler built from per-client sufficient statistics
class FederatedScaler:
    """Standardisation with mean/std pooled from per-client statistics.

    Equivalent to 'StandardScaler' fitted on the union of the clients' training data, but each
    client only has to share (n, mean, M2), never raw rows.
    """

    def __init__(self) -> None:
        self.columns: List[str] = []
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, client_frames: Sequence[pd.DataFrame]) -> "FederatedScaler":
        self.columns = list(client_frames[0].columns)
        n, mean, m2 = 0, None, None
        for frame in client_frames:
            x = frame[self.columns].to_numpy(dtype=np.float64)
            n_i, mean_i = len(x), x.mean(axis=0)
            m2_i = ((x - mean_i) ** 2).sum(axis=0)
            if mean is None:
                n, mean, m2 = n_i, mean_i, m2_i
                continue
            delta = mean_i - mean
            total = n + n_i
            mean = mean + delta * n_i / total
            m2 = m2 + m2_i + delta ** 2 * n * n_i / total
            n = total
        std = np.sqrt(m2 / n)
        self.mean_, self.scale_ = mean, np.where(std > 0, std, 1.0)  # constant columns -> 0
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None: raise RuntimeError("Scaler is not fitted")
        x = frame[self.columns].to_numpy(dtype=np.float64)
        return ((x - self.mean_) / self.scale_).astype(np.float32)

    def save(self, path: str | Path) -> None:
        joblib.dump({"columns": self.columns, "mean": self.mean_, "scale": self.scale_}, path)

    @classmethod
    def load(cls, path: str | Path) -> "FederatedScaler":
        state = joblib.load(path)
        scaler = cls()
        scaler.columns, scaler.mean_, scaler.scale_ = state["columns"], state["mean"], state["scale"]
        return scaler


# Containers and loaders
@dataclass
class Split:
    X: np.ndarray        # float32 [n, d]
    y_bin: np.ndarray    # 0 benign / 1 attack
    y_multi: np.ndarray  # 0 benign, 1..K attack types

    def __len__(self) -> int:
        return len(self.X)


@dataclass
class ClientData:
    train: Split
    val: Split


def _stratified_split(df: pd.DataFrame, val_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    counts = df["attack_type"].value_counts()
    stratify = df["attack_type"] if counts.min() >= 2 and len(counts) > 1 else None
    return train_test_split(df, test_size=val_size, shuffle=True, random_state=seed, stratify=stratify)


def _to_split(df: pd.DataFrame, scaler: FederatedScaler) -> Split:
    return Split(scaler.transform(df.drop(columns=LABEL_COLUMNS)), df["label"].to_numpy(np.int64), df["attack_type"].to_numpy(np.int64))


def partition_path(data_dir: str | Path, partition: str, client: int) -> Path:
    """ example: 'UNIFORM' -> UNIFORM/uniform_part0.csv"""
    return Path(data_dir) / partition / f"{partition.replace('/', '_').lower()}_part{client}.csv"


def load_partition(data_dir: str | Path, partition: str, num_clients: int = 3,
                   val_size: float = 0.3, seed: int = 42) -> Tuple[List[ClientData], FederatedScaler]:
    """Load, split and scale every client's data with one shared scaler."""
    frames_train, frames_val = [], []
    for i in range(num_clients):
        path = partition_path(data_dir, partition, i)
        if not path.exists(): raise FileNotFoundError(f"Partition file not found: {path}")
        tr, va = _stratified_split(preprocess(pd.read_csv(path)), val_size, seed)
        frames_train.append(tr)
        frames_val.append(va)

    scaler = FederatedScaler().fit([f.drop(columns=LABEL_COLUMNS) for f in frames_train])
    clients = [ClientData(_to_split(tr, scaler), _to_split(va, scaler)) for tr, va in zip(frames_train, frames_val)]
    return clients, scaler


def load_test_set(path: str | Path, scaler: FederatedScaler) -> Split:
    """Test set scaled with the training scaler (no refit)."""
    return _to_split(preprocess(pd.read_csv(path)), scaler)


def task_view(split: Split, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Features/targets for a task."""
    if mode == "AD": return split.X, split.y_bin
    if mode == "AC": # AC drops benign flows and shifts labels 1..K -> 0..K-1.
        keep = split.y_multi != 0
        return split.X[keep], split.y_multi[keep] - 1
    if mode == "FULL": return split.X, split.y_multi
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    # ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)), torch.from_numpy(y).long())
    X_tensor = torch.from_numpy(np.array(X, dtype=np.float32, order="C", copy=True))
    y_tensor = torch.from_numpy(np.array(y, copy=True)).long()
    ds = TensorDataset(X_tensor, y_tensor)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


def client_loaders(clients: Sequence[ClientData], mode: str, batch_size: int, seed: int = 0) -> Tuple[List[DataLoader], List[DataLoader]]:
    train, val = [], []
    for i, c in enumerate(clients):
        train.append(make_loader(*task_view(c.train, mode), batch_size, True, seed + i))
        val.append(make_loader(*task_view(c.val, mode), batch_size, False))
    return train, val


def pooled(clients: Sequence[ClientData], part: str = "train") -> Split:
    """Concatenate all clients' splits (only for centralised proxies such as hyper-parameter tuning)."""
    parts = [getattr(c, part) for c in clients]
    return Split(np.concatenate([p.X for p in parts]), np.concatenate([p.y_bin for p in parts]), np.concatenate([p.y_multi for p in parts]))