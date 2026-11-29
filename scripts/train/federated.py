"""Local client training and the federated server loop."""

import math
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

from .aggregation import aggregate, parse_strategy
from ..data.data import ClientData, client_loaders, task_view
from ..eval.metrics import compute_metrics, predict
from .models import build_model, build_optimizer
from ..configs.utils import DPConfig, checkpoint_name, ensure_dir, get_logger, run_tag, seed_everything

log = get_logger()


@dataclass
class LocalResult:
    state: Dict[str, torch.Tensor]
    history: Dict[str, List[float]] = field(default_factory=dict)


def _validate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    """(accuracy, balanced accuracy) of 'model' on 'loader'."""
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb.to(device)).argmax(1).cpu())
            labels.append(yb)
    y_pred, y_true = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return float((y_pred == y_true).mean()), float(balanced_accuracy_score(y_true, y_pred))


def train_local(model: nn.Module, global_model: nn.Module, cid: int, train_loader: DataLoader, val_loader: DataLoader,
                optimizer: torch.optim.Optimizer, criterion: nn.Module, *, epochs: int, device: torch.device, 
                dp: Optional[DPConfig] = None, epsilon_round: Optional[float] = None,
                mu: float = 0.0, track_snr: bool = False) -> LocalResult:
    """Train one client for 'epochs' local epochs and return its weights + per-epoch history."""

    if dp and mu:
        raise ValueError("FedProx + DP is not supported (the proximal term is not a per-sample gradient).")
    model.to(device)
    base_model = model
    anchor = [p.detach().clone() for p in global_model.to(device).parameters()] if mu else None

    engine = None
    if dp:
        if any(isinstance(m, nn.LSTM) for m in model.modules()):
            raise ValueError("DP-SGD is not supported for the CNN-LSTM model (Opacus needs DPLSTM).")
        from opacus import PrivacyEngine
        engine = PrivacyEngine()
        model, optimizer, train_loader = engine.make_private_with_epsilon(
            module=model, optimizer=optimizer, data_loader=train_loader, target_epsilon=epsilon_round,
            target_delta=dp.delta, epochs=epochs, max_grad_norm=dp.max_grad_norm)

    hist: Dict[str, List[float]] = {k: [] for k in ("TrainAcc", "ValAcc", "BalValAcc", "TrainLoss", "Epsilon", "SNR")}
    for epoch in range(epochs):
        model.train()
        correct = total = 0
        loss_sum, n_batches = 0.0, 0
        snr_vals: List[float] = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb.requires_grad_(True)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            if mu: loss = loss + (mu / 2) * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), anchor))
            loss.backward()

            if engine is not None and track_snr:
                snr_vals.append(_batch_snr(base_model, dp.max_grad_norm, optimizer.noise_multiplier))
            optimizer.step()

            loss_sum += loss.item()
            n_batches += 1
            correct += (out.argmax(1) == yb).sum().item()
            total += yb.size(0)

        val_acc, val_bal = _validate(base_model, val_loader, device)
        hist["TrainAcc"].append(correct / max(total, 1))
        hist["ValAcc"].append(val_acc)
        hist["BalValAcc"].append(val_bal)
        hist["TrainLoss"].append(loss_sum / max(n_batches, 1))
        hist["Epsilon"].append(engine.get_epsilon(dp.delta) if engine else float("nan"))
        if snr_vals:
            hist["SNR"].append(float(np.mean([v for v in snr_vals if not math.isnan(v)] or [float("nan")])))
        log.info("  [node %d] epoch %d/%d loss=%.4f acc=%.4f val=%.4f bal=%.4f", cid, epoch + 1, epochs,
                  hist["TrainLoss"][-1], hist["TrainAcc"][-1], val_acc, val_bal)

    return LocalResult({k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}, hist)


def _batch_snr(model: nn.Module, max_grad_norm: float, noise_multiplier: float) -> float:
    """||mean per-sample grad||^2 / (d * sigma^2), with sigma = C * noise multiplier."""
    grads = [p.grad_sample.reshape(p.grad_sample.shape[0], -1) for p in model.parameters()
             if isinstance(getattr(p, "grad_sample", None), torch.Tensor)]
    if not grads:
        return float("nan")
    stacked = torch.cat(grads, dim=1)
    sigma = max_grad_norm * noise_multiplier
    return float(stacked.mean(0).norm() ** 2 / (stacked.shape[1] * sigma ** 2))


def run_federated(*, model_name: str, params: Dict, clients: Sequence[ClientData], mode: str,
                  strategies: Sequence[str], rounds: int, epochs: int, partition: str,
                  input_dim: int, output_dim: int, models_dir: Path, seed: int,
                  device: torch.device, dp: Optional[DPConfig] = None, label_smoothing: float = 0.0,
                  weighted: bool = True, track_snr: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run FL for one architecture and several aggregation strategies.
    Saves a checkpoint after every round and returns (client metrics, global-model metrics).
    """
    ensure_dir(models_dir)
    tag = run_tag(mode, epochs, dp)
    batch_size = 2 ** params["batch_size"]
    eps_round = dp.epsilon_per_round(rounds) if dp else None
    sizes = [len(task_view(c.train, mode)[1]) for c in clients]

    # To track the global model after each round.
    val_pool = [task_view(c.val, mode) for c in clients]
    Xv, yv = np.concatenate([v[0] for v in val_pool]), np.concatenate([v[1] for v in val_pool])

    seed_everything(seed)
    init_model = build_model(model_name, params, input_dim, output_dim)
    client_rows: List[pd.DataFrame] = []
    global_rows: List[Dict] = []

    for strategy in strategies:
        agg_name, mu = parse_strategy(strategy)
        log.info("[%s | %s | %s] strategy=%s rounds=%d epochs=%d dp=%s", mode, partition, model_name,
                 strategy, rounds, epochs, dp.tag if dp else "off")
        seed_everything(seed)
        global_model = deepcopy(init_model)
        train_loaders, val_loaders = client_loaders(clients, mode, batch_size, seed)

        for r in range(rounds):
            states = []
            for cid in range(len(clients)):
                local = deepcopy(global_model)
                opt = build_optimizer(local, params["optimizer"], params["learning_rate"])
                res = train_local(local, global_model, cid, train_loaders[cid], val_loaders[cid], opt,
                                  nn.CrossEntropyLoss(label_smoothing=label_smoothing), epochs=epochs,
                                  device=device, dp=dp, epsilon_round=eps_round, mu=mu, track_snr=track_snr)
                states.append(res.state)
                df = pd.DataFrame({"Model": model_name, "Node": cid, "Strategy": strategy, "Round": r,
                                   "Epoch": range(1, epochs + 1), "TrainAcc": res.history["TrainAcc"],
                                   "ValAcc": res.history["ValAcc"], "BalValAcc": res.history["BalValAcc"],
                                   "TrainLoss": res.history["TrainLoss"],
                                   # cumulative epsilon
                                   "Epsilon": [(r + 1) * e for e in res.history["Epsilon"]]})
                if res.history["SNR"]: df["SNR"] = res.history["SNR"]
                client_rows.append(df)

            global_model.load_state_dict(aggregate(agg_name, states, sizes if weighted else None))
            torch.save(global_model.state_dict(), models_dir / checkpoint_name(tag, partition, model_name, strategy, r))

            m = compute_metrics(yv, predict(global_model, Xv, device))
            global_rows.append({"Model": model_name, "Strategy": strategy, "Round": r,
                                **{k: m[k] for k in ("Accuracy", "BalancedAccuracy", "F1-score", "MCC")}})
            log.info("  round %d/%d  global val: acc=%.2f%% bal_acc=%.2f%% MCC=%.2f%%", r + 1, rounds,
                     m["Accuracy"], m["BalancedAccuracy"], m["MCC"])

    return pd.concat(client_rows, ignore_index=True).round(4), pd.DataFrame(global_rows)