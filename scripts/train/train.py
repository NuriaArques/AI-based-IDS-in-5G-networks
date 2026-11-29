"""Federated training CLI."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from ..data.data import MODES, load_partition, num_classes
from .federated import run_federated
from ..configs.utils import DPConfig, ensure_dir, get_device, get_logger, run_tag, safe

log = get_logger()


def load_params(path: Path, mode: str, models: Optional[List[str]]) -> Dict[str, Dict]:
    all_params = json.loads(Path(path).read_text())
    if mode not in all_params: raise KeyError(f"{path} has no entry for mode {mode!r}")
    chosen = all_params[mode]
    names = models or list(chosen)
    missing = [m for m in names if m not in chosen]
    if missing: raise KeyError(f"No hyper-parameters for {missing} in mode {mode}; available: {sorted(chosen)}")
    return {m: chosen[m] for m in names}


def resolve_dp(args) -> Optional[DPConfig]:
    """CLI flags > dp_params.json[mode] > built-in defaults. None if DP is off."""
    if not (args.dp or args.dp_epsilon is not None): return None
    cfg = {}
    path = Path(args.dp_params)
    if path.exists(): cfg = json.loads(path.read_text()).get(args.mode) or {}
    pick = lambda cli, key, default: cli if cli is not None else (cfg.get(key) if cfg.get(key) is not None else default)
    eps = pick(args.dp_epsilon, "epsilon", None)
    if eps is None: raise SystemExit(f"No epsilon for mode {args.mode}: pass --dp-epsilon or set it in {path}")
    return DPConfig(eps, pick(args.dp_delta, "delta", 2e-6), pick(args.dp_max_grad_norm, "max_grad_norm", 1.0))



def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Folder with df_labels.csv and the partition folders")
    p.add_argument("--out-dir", default="runs", help="Outputs: <out>/models/<seed>, <out>/metrics/<seed>")
    p.add_argument("--params", default="scripts/configs/best_params.json")
    p.add_argument("--mode", choices=MODES, required=True, help="AD: detection, AC: classification, FULL: one-stage")
    p.add_argument("--partitions", nargs="+", default=["UNIFORM", "UNBALANCED"])
    p.add_argument("--models", nargs="+", default=None, help="Subset of models in the params file")
    p.add_argument("--aggregations", nargs="+", default=["GeomMedian"], help="FedAvg | GeomMedian | 'FedProx (mu)'")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=5, help="Local epochs per round")
    p.add_argument("--num-clients", type=int, default=3)
    p.add_argument("--seed", type=int, default=888888) # Seeds used: 20, 42, 1337, 2026, 888888
    p.add_argument("--val-size", type=float, default=0.3)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--unweighted", action="store_true", help="Average clients equally instead of by sample count")
    p.add_argument("--dp", action="store_true", help="Enable DP using the settings of --mode in --dp-params")
    p.add_argument("--dp-params", default="scripts/configs/dp_params.json")
    p.add_argument("--dp-epsilon", type=float, default=None, help="Total epsilon over all rounds (enables DP)")
    p.add_argument("--dp-delta", type=float, default=2e-6)
    p.add_argument("--dp-max-grad-norm", type=float, default=1.0)
    p.add_argument("--track-snr", action="store_true", help="Log gradient SNR under DP (slow, memory hungry)")
    p.add_argument("--cpu", action="store_true")
    return p

def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    device = get_device(not args.cpu)
    dp = resolve_dp(args)
    params = load_params(Path(args.params), args.mode, args.models)
    out_classes = num_classes(args.mode)

    models_dir = ensure_dir(Path(args.out_dir) / "models" / str(args.seed))
    metrics_dir = ensure_dir(Path(args.out_dir) / "metrics" / str(args.seed))
    log.info("device=%s mode=%s seed=%d dp=%s classes=%d", device, args.mode, args.seed, dp.tag if dp else "off", out_classes)

    for partition in args.partitions:
        clients, scaler = load_partition(args.data_dir, partition, args.num_clients, args.val_size, args.seed)
        scaler.save(models_dir / f"scaler_{safe(partition)}.joblib")
        input_dim = clients[0].train.X.shape[1]

        client_frames, global_frames = [], []
        for name, p in params.items():
            c_df, g_df = run_federated(
                model_name=name, params=p, clients=clients, mode=args.mode, strategies=args.aggregations,
                rounds=args.rounds, epochs=args.epochs, partition=partition, input_dim=input_dim,
                output_dim=out_classes, models_dir=models_dir, seed=args.seed, device=device, dp=dp,
                label_smoothing=args.label_smoothing, weighted=not args.unweighted, track_snr=args.track_snr)
            client_frames.append(c_df)
            global_frames.append(g_df)

        stem = f"{run_tag(args.mode, args.epochs, dp)}_{safe(partition)}"
        pd.concat(client_frames, ignore_index=True).to_csv(metrics_dir / f"{stem}_Metrics.csv", index=False)
        pd.concat(global_frames, ignore_index=True).to_csv(metrics_dir / f"{stem}_GlobalMetrics.csv", index=False)
        log.info("Saved metrics to %s", metrics_dir)


if __name__ == "__main__":
    main()