"""Server-side aggregation."""

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import torch

StateDict = Dict[str, torch.Tensor]


def _float_keys(states: Sequence[StateDict]) -> List[str]:
    return [k for k, v in states[0].items() if v.is_floating_point()]


def _normalised(weights: Optional[Sequence[float]], n: int) -> torch.Tensor:
    w = torch.ones(n) if weights is None else torch.as_tensor(weights, dtype=torch.float64)
    return (w / w.sum()).to(torch.float64)


def fedavg(states: Sequence[StateDict], weights: Optional[Sequence[float]] = None) -> StateDict:
    """(Sample-size weighted) mean of client parameters. weights=None -> plain mean."""
    w = _normalised(weights, len(states))
    out = {k: v.clone() for k, v in states[0].items()}  # non-float buffers: taken from client 0
    for k in _float_keys(states):
        stacked = torch.stack([s[k].to(torch.float64) for s in states])
        out[k] = (stacked * w.view(-1, *[1] * (stacked.dim() - 1))).sum(0).to(states[0][k].dtype)
    return out


def geometric_median(states: Sequence[StateDict], weights: Optional[Sequence[float]] = None) -> StateDict:
    """Coordinate-wise median."""
    out = {k: v.clone() for k, v in states[0].items()}
    for k in _float_keys(states):
        out[k] = torch.stack([s[k].float() for s in states]).median(dim=0).values.to(states[0][k].dtype)
    return out


AGGREGATORS: Dict[str, Callable[..., StateDict]] = {
    "FedAvg": fedavg,
    "GeomMedian": geometric_median,
}
_FEDPROX = re.compile(r"^FedProx\s*\(\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)\s*\)$")


def parse_strategy(strategy: str) -> Tuple[str, float]:
    """'FedProx (0.01)' -> ('FedAvg', 0.01): FedProx aggregates like FedAvg; mu acts locally."""
    m = _FEDPROX.match(strategy.strip())
    if m: return "FedAvg", float(m.group(1))
    if strategy in AGGREGATORS: return strategy, 0.0
    raise ValueError(f"Unknown strategy {strategy!r}; use {sorted(AGGREGATORS)} or 'FedProx (mu)'")


def aggregate(name: str, states: Sequence[StateDict], weights: Optional[Sequence[float]] = None) -> StateDict:
    return AGGREGATORS[name](states, weights)
