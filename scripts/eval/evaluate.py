"""Evaluate trained global models on the held-out test set (AD, AC, two-stage IDS, DP vs non-DP)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..data.data import FederatedScaler, load_label_table, load_test_set, num_classes, task_view
from .metrics import compute_metrics, divergences, predict, two_stage_predict
from ..train.models import build_model
from .plots import category_names, plot_confusion, type_to_category, plot_detection_by_type
from ..train.train import load_params
from ..configs.utils import DPConfig, checkpoint_name, ensure_dir, get_device, get_logger, run_tag, safe

log = get_logger()


def load_global(models_dir: Path, mode: str, epochs: int, dp: Optional[DPConfig], partition: str, name: str,
                strategy: str, last_round: int, params: Dict, input_dim: int, out_dim: int, device) -> torch.nn.Module:
    path = models_dir / checkpoint_name(run_tag(mode, epochs, dp), partition, name, strategy, last_round)
    if not path.exists(): raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = build_model(name, params, input_dim, out_dim)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def subtitle(a, model, dp) -> str:
    s = f"Arch: {model} - Agg: {a.aggregation} - Rounds: {a.rounds} - Local epochs: {a.epochs}"
    return s + (f" - Epsilon: {dp.epsilon_total:g} - Clipping: {dp.max_grad_norm:g}" if dp else "")


def ac_figures(out, tag, y, pred, labels, type_names, cat_of, cat_names, title, sub) -> None:
    """The four AC plots from the notebook. y/pred use AC ids (0..K-1)."""
    n = len(type_names) - 1
    ids, names = list(range(n)), [type_names[i + 1] for i in range(n)]
    plot_confusion(y, pred, ids, names, out / f"{tag}_cm.png", f"{title} - Full confusion matrix", subtitle=sub)
    plot_confusion(y, pred, ids, names, out / f"{tag}_errors_cm.png", f"{title} - Misclassifications", errors_only=True, subtitle=sub)
    plot_detection_by_type(y, pred, labels, out / f"{tag}_detection.png", f"{title} - Detection by attack type", sub)
    cats = [c for c in sorted(cat_names.index) if c != 0]          # attack categories only
    plot_confusion([cat_of[i + 1] for i in y], [cat_of[i + 1] for i in pred], cats, [cat_names[c] for c in cats],
                   out / f"{tag}_category_cm.png", f"{title} - By attack category", cmap="Greys", subtitle=sub)
    
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--models-dir", default="runs")
    p.add_argument("--out-dir", default="plots")
    p.add_argument("--tasks", nargs="+", choices=["AD", "AC", "2STAGE"], default=["AD", "AC", "2STAGE"],
               help="What to evaluate. 2STAGE needs both the AD and AC models.")
    p.add_argument("--params", default="scripts/configs/best_params.json")
    p.add_argument("--seed", type=int, default=888888)
    p.add_argument("--partitions", nargs="+", default=["UNIFORM", "UNBALANCED"])
    p.add_argument("--ad-model", default="CNN")
    p.add_argument("--ac-model", default="CNN")
    p.add_argument("--aggregation", default="GeomMedian", help="Strategy used in training (checkpoint name)")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--ad-dp-epsilon", type=float, default=None, help="Also evaluate the DP AD model")
    p.add_argument("--ac-dp-epsilon", type=float, default=None, help="Also evaluate the DP AC model")
    p.add_argument("--dp-delta", type=float, default=2e-6)
    p.add_argument("--dp-max-grad-norm", type=float, default=1.0)
    p.add_argument("--plots", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    a = build_parser().parse_args(argv)
    device = get_device(not a.cpu)
    data_dir = Path(a.data_dir)
    models_dir = Path(a.models_dir) / "models" / str(a.seed)
    out = ensure_dir(Path(a.out_dir) / "eval" / str(a.seed))
    labels = load_label_table(data_dir / "df_labels.csv")

    tasks = set(a.tasks)
    if "2STAGE" in tasks: tasks |= {"AD", "AC"}            # two-stage needs both models
    ad_p = load_params(Path(a.params), "AD", [a.ad_model])[a.ad_model] if "AD" in tasks else None
    ac_p = load_params(Path(a.params), "AC", [a.ac_model])[a.ac_model] if "AC" in tasks else None
    n_ad, n_ac = num_classes("AD"), num_classes("AC")
    cat_of, cat_names = type_to_category(labels), category_names(labels)
    type_names = labels.set_index("attack_type_num")["attack_type_name"].sort_index()

    dp_of = lambda eps: DPConfig(eps, a.dp_delta, a.dp_max_grad_norm) if eps else None
    ad_dp_all = dp_of(a.ad_dp_epsilon) if "AD" in tasks else None
    ac_dp_all = dp_of(a.ac_dp_epsilon) if "AC" in tasks else None
    needed = [dp for t, dp in (("AD", ad_dp_all), ("AC", ac_dp_all)) if t in tasks]
    variants = [("", None, None)]
    if needed and all(needed): variants.append(("_DP", ad_dp_all, ac_dp_all))   # DP only if every selected task has a budget
    single = [(m, dp) for m, dp in (("AD", ad_dp_all), ("AC", ac_dp_all)) if dp]

    rows: Dict[str, List[dict]] = {"AD": [], "AC": [], "AC_ON_AD": [], "FULL_2STAGE": []}
    for part in a.partitions:
        scaler = FederatedScaler.load(models_dir / f"scaler_{safe(part)}.joblib")
        test = load_test_set(data_dir / "df_test.csv", scaler)
        input_dim = test.X.shape[1]
        load = lambda mode, dp, name, p, n: load_global(models_dir, mode, a.epochs, dp, part, name,
                                                         a.aggregation, a.rounds - 1, p, input_dim, n, device)
        base = dict(Partition=part, Strategy=a.aggregation, Rounds=a.rounds, Epochs=a.epochs)
        models: Dict[tuple, torch.nn.Module] = {}

        for suffix, ad_dp, ac_dp in variants:
            tag = f"{part}{suffix}"
            ad_sub, ac_sub = subtitle(a, a.ad_model, ad_dp), subtitle(a, a.ac_model, ac_dp)

            if "AD" in tasks:
                ad = models[("AD", ad_dp)] = load("AD", ad_dp, a.ad_model, ad_p, n_ad)
                X, y = task_view(test, "AD")
                pred = predict(ad, X, device)
                m = compute_metrics(y, pred, labels=np.arange(n_ad))
                rows["AD"].append({**base, "Model": a.ad_model, "Mode": f"AD{suffix}", **m})
                log.info("%s: AD MCC=%.2f", tag, m["MCC"])
                if a.plots:
                    plot_confusion(y, pred, [0, 1], ["Benign", "Attack"], out / f"{tag}_AD_cm.png", f"AD {tag}", cmap="Greys", subtitle=ad_sub)

            if "AC" in tasks:
                ac = models[("AC", ac_dp)] = load("AC", ac_dp, a.ac_model, ac_p, n_ac)
                Xa, ya = task_view(test, "AC")
                pred_ac = predict(ac, Xa, device)
                m = compute_metrics(ya, pred_ac, per_class=True, labels=np.arange(n_ac))
                rows["AC"].append({**base, "Model": a.ac_model, "Mode": f"AC{suffix}", **m})
                log.info("%s: AC MCC=%.2f", tag, m["MCC"])
                if a.plots:
                    ac_figures(out, f"{tag}_AC", ya, pred_ac, labels, type_names, cat_of, cat_names,f"AC {tag}", ac_sub)

            if "2STAGE" in tasks:
                y_full = test.y_multi
                y2, flagged = two_stage_predict(ad, ac, test.X, device)
                m = compute_metrics(y_full, y2, per_class=True, labels=np.arange(num_classes("FULL")))
                rows["FULL_2STAGE"].append({**base, "Model": a.ac_model, "Mode": f"FULL_2STAGE{suffix}", **m})
                log.info("%s: 2-stage MCC=%.2f", tag, m["MCC"])

                keep = (y_full != 0) & flagged                      # AC on the true attacks AD flagged
                y_o, pred_o = y_full[keep] - 1, predict(ac, test.X[keep], device)
                rows["AC_ON_AD"].append({**base, "Model": a.ac_model, "Mode": f"AC_ON_AD{suffix}", **compute_metrics(y_o, pred_o, per_class=True, labels=np.arange(n_ac))})
                if a.plots:
                    ids = sorted(labels["attack_type_num"].unique())
                    cats = sorted(cat_names.index)
                    plot_confusion(y_full, y2, ids, [type_names[i] for i in ids], out / f"{tag}_2stage_cm.png", f"Two-stage {tag}", subtitle=ac_sub)
                    plot_confusion([cat_of[i] for i in y_full], [cat_of[i] for i in y2], cats,
                                   [cat_names[c] for c in cats], out / f"{tag}_2stage_category_cm.png",
                                   f"Two-stage by category {tag}", cmap="Greys", subtitle=ac_sub)
                    ac_figures(out, f"{tag}_ACfromAD", y_o, pred_o, labels, type_names, cat_of, cat_names, f"AC {tag} (from AD output)", ac_sub)
    
        # DP vs non-DP output divergence (how much the privacy noise changes the model)
        div = {}
        for mode, dp in single:
            if dp:
                X, _ = task_view(test, mode)
                nodp = models.get((mode, None)) or load(mode, None, a.ad_model if mode == "AD" else a.ac_model,
                                                         ad_p if mode == "AD" else ac_p, n_ad if mode == "AD" else n_ac)
                dpm = models.get((mode, dp)) or load(mode, dp, a.ad_model if mode == "AD" else a.ac_model,
                                                      ad_p if mode == "AD" else ac_p, n_ad if mode == "AD" else n_ac)
                div[f"{part}-{mode}"] = divergences(nodp, dpm, X, device)
        if div:
            (out / f"divergences_{safe(part)}.json").write_text(json.dumps(div, indent=2))
            log.info("divergences: %s", div)

    for name, r in rows.items():
        if r:
            df = pd.DataFrame(r)
            df.drop(columns=[c for c in df.columns if "(Indiv)" in c]).to_csv(out / f"{name}.csv", index=False)
            df.to_json(out / f"{name}_full.json", orient="records", indent=1)
            log.info("\n%s", df.drop(columns=[c for c in df.columns if "(Indiv)" in c]).to_string(index=False))


if __name__ == "__main__":
    main()
