"""Shared helpers: seeding, device selection, logging, DP config and run naming."""

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def get_logger(name: str = "ids5g", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


def ensure_dir(path: "os.PathLike | str") -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class DPConfig:
    """Differential-privacy settings.

    'epsilon_total' is the budget for the whole federated run. Each round spends
    'epsilon_total / rounds' per client (upper bound, conservative cumulative epsilon).
    """

    epsilon_total: float
    delta: float = 2e-6
    max_grad_norm: float = 1.0

    def epsilon_per_round(self, rounds: int) -> float:
        return self.epsilon_total / rounds

    @property
    def tag(self) -> str:
        return f"-DP{self.epsilon_total:g}-{self.max_grad_norm:g}"


def run_tag(mode: str, epochs: int, dp: Optional[DPConfig]) -> str:
    """e.g. 'AD5' or 'AC5-DP3-1'."""
    return f"{mode}{epochs}{dp.tag if dp else ''}"


def safe(text: str) -> str:
    return text.replace("/", "_").replace(" ", "")


def checkpoint_name(tag: str, partition: str, model: str, strategy: str, round_idx: int) -> str:
    return f"{tag}_{safe(partition)}_{model}_{safe(strategy)}_r{round_idx}.pth"
