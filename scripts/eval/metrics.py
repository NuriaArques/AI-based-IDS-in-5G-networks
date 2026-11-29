"""Prediction, classification metrics, DP-vs-non-DP divergences and two-stage inference."""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 4096,
            return_probs: bool = False):
    """Argmax predictions (and optionally softmax probabilities) in batches."""
    model = model.to(device).eval()
    preds, probs = [], []
    for i in range(0, len(X), batch_size):
        logits = model(torch.from_numpy(X[i:i + batch_size]).to(device))
        preds.append(logits.argmax(1).cpu())
        if return_probs: probs.append(F.softmax(logits, 1).cpu())
    pred = torch.cat(preds).numpy() if preds else np.empty(0, dtype=np.int64)
    if return_probs: return pred, (torch.cat(probs).numpy() if probs else np.empty((0, 0)))
    return pred


def _pct(x: float) -> float:
    return round(float(x) * 100, 2)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, per_class: bool = False,
                    labels: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Macro precision/recall/F1, accuracy, balanced accuracy and MCC (all in %).

    Binary problems additionally get FPR/FNR. 'per_class=True' adds per-class lists.
    """
    kw = dict(average="macro", zero_division=0)
    out: Dict[str, object] = {
        "Precision": _pct(precision_score(y_true, y_pred, **kw)),
        "Recall": _pct(recall_score(y_true, y_pred, **kw)),
        "F1-score": _pct(f1_score(y_true, y_pred, **kw)),
        "Accuracy": _pct(accuracy_score(y_true, y_pred)),
        "BalancedAccuracy": _pct(balanced_accuracy_score(y_true, y_pred)),
        "MCC": _pct(matthews_corrcoef(y_true, y_pred)),
    }
    if labels is None: labels = np.union1d(np.unique(y_true), np.unique(y_pred))
    if len(labels) <= 2:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        out["FPR"] = _pct(fp / (fp + tn)) if (fp + tn) else 0.0
        out["FNR"] = _pct(fn / (fn + tp)) if (fn + tp) else 0.0
        out["Precision"] = _pct(tp / (tp + fp)) if (tp + fp) else 0.0  # binary: attack-class precision,
        out["Recall"] = _pct(tp / (tp + fn)) if (tp + fn) else 0.0     
        p, r = out["Precision"] / 100, out["Recall"] / 100
        out["F1-score"] = _pct(2 * p * r / (p + r)) if (p + r) else 0.0
    if per_class:
        for name, fn_ in (("Precision", precision_score), ("Recall", recall_score), ("F1-score", f1_score)):
            out[f"{name} (Indiv)"] = [_pct(v) for v in fn_(y_true, y_pred, average=None, zero_division=0)]
    return out


def two_stage_predict(ad_model: nn.Module, ac_model: nn.Module, X: np.ndarray, device: torch.device,
                      batch_size: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Stage 1 flags attacks; stage 2 classifies only flagged flows.

    Returns (full-length predictions with 0 = benign and 1..K = attack type, stage-1 attack mask).
    """
    flagged = predict(ad_model, X, device, batch_size) == 1
    y_pred = np.zeros(len(X), dtype=np.int64)
    if flagged.any(): # AC models are trained on labels 0..K-1, hence the +1 shift.
        y_pred[flagged] = predict(ac_model, X[flagged], device, batch_size) + 1
    return y_pred, flagged


@torch.no_grad()
def divergences(model_a: nn.Module, model_b: nn.Module, X: np.ndarray, device: torch.device,
                batch_size: int = 4096, eps: float = 1e-8) -> Dict[str, float]:
    """Mean KL(a||b), KL(b||a) and Jensen-Shannon between two models' output distributions."""
    model_a, model_b = model_a.to(device).eval(), model_b.to(device).eval()
    kl_ab, kl_ba, js = [], [], []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        p = F.softmax(model_a(xb), 1).clamp_min(eps)
        q = F.softmax(model_b(xb), 1).clamp_min(eps)
        m = 0.5 * (p + q)
        kl_ab.append((p * (p / q).log()).sum(1).cpu())
        kl_ba.append((q * (q / p).log()).sum(1).cpu())
        js.append((0.5 * (p * (p / m).log()).sum(1) + 0.5 * (q * (q / m).log()).sum(1)).cpu())
    mean = lambda parts: float(torch.cat(parts).mean())
    return {"KL(a||b)": mean(kl_ab), "KL(b||a)": mean(kl_ba), "JS": mean(js)}