"""Optuna hyper-parameter search on a centralized proxy for the FL task."""

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, Optional

import optuna
import torch.nn as nn

from ..data.data import MODES, load_label_table, load_partition, make_loader, num_classes, pooled, task_view
from ..eval.metrics import compute_metrics, predict
from .models import ACTIVATIONS, ARCH_OF, build_model, build_optimizer
from ..configs.utils import DPConfig, ensure_dir, get_device, get_logger, seed_everything

log = get_logger()


def suggest(trial: optuna.Trial, arch: str) -> Dict:
    p: Dict = {"learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2 if arch != "DNN" else 1e-1, log=True),
               "optimizer": trial.suggest_categorical("optimizer", ["Adam", "SGD", "RMSprop"]),
               "batch_size": trial.suggest_int("batch_size", 5, 10)}  # actual batch = 2**batch_size
    if arch == "DNN":
        p.update(hidden_layers=trial.suggest_int("hidden_layers", 1, 5),
                 hidden_units=trial.suggest_int("hidden_units", 16, 128),
                 activation=trial.suggest_categorical("activation", list(ACTIVATIONS)))
    else:
        p.update(num_filters=trial.suggest_int("num_filters", 32, 128),
                 fc_units=trial.suggest_int("fc_units", 16, 64),
                 dropout=trial.suggest_float("dropout", 0.1, 0.5),
                 num_conv_layers=trial.suggest_int("num_conv_layers", 1, 3))
        if arch == "CNN-LSTM":
            p.update(lstm_hidden=trial.suggest_int("lstm_hidden", 16, 64),
                     num_layers=trial.suggest_int("num_layers", 1, 3))
    return p


def objective_factory(arch: str, Xtr, ytr, Xva, yva, input_dim, out_dim, epochs, label_smoothing, seed, device) -> Callable[[optuna.Trial], float]:
    def objective(trial: optuna.Trial) -> float:
        seed_everything(seed)
        p = suggest(trial, arch)
        model = build_model(arch, p, input_dim, out_dim).to(device)
        opt = build_optimizer(model, p["optimizer"], p["learning_rate"])
        loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        loader = make_loader(Xtr, ytr, 2 ** p["batch_size"], True, seed)
        mcc = 0.0
        for epoch in range(epochs):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(model(xb.to(device)), yb.to(device)).backward()
                opt.step()
            mcc = compute_metrics(yva, predict(model, Xva, device))["MCC"] / 100
            trial.report(mcc, epoch)
            if trial.should_prune(): raise optuna.TrialPruned()
        return mcc
    return objective


def tune_dp(model_name, params, Xtr, ytr, Xva, yva, input_dim, out_dim, rounds, epochs, seed, device, trials):
    """Multi-objective search over (epsilon, clipping norm): maximise MCC, minimise spent epsilon."""
    from opacus import PrivacyEngine

    def objective(trial: optuna.Trial):
        eps_total = trial.suggest_float("epsilon", 0.5, 10.0)
        clip = trial.suggest_float("max_grad_norm", 0.5, 3.0)
        dp = DPConfig(eps_total, 2e-6, clip)
        seed_everything(seed)
        model = build_model(model_name, params, input_dim, out_dim).to(device)
        opt = build_optimizer(model, params["optimizer"], params["learning_rate"])
        loader = make_loader(Xtr, ytr, 2 ** params["batch_size"], True, seed)
        engine = PrivacyEngine()
        dp_model, opt, loader = engine.make_private_with_epsilon(
            module=model, optimizer=opt, data_loader=loader, target_epsilon=dp.epsilon_per_round(rounds),
            target_delta=dp.delta, epochs=epochs, max_grad_norm=clip)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(epochs):
            dp_model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(dp_model(xb.to(device)), yb.to(device)).backward()
                opt.step()
        return compute_metrics(yva, predict(model, Xva, device))["MCC"] / 100, engine.get_epsilon(dp.delta)

    study = optuna.create_study(directions=["maximize", "minimize"], sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    return study


def main(argv: Optional[list] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--model", choices=sorted(ARCH_OF), default="CNN")
    p.add_argument("--partition", default="UNIFORM")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--dp", action="store_true", help="Tune DP (epsilon, clipping) for fixed --params instead")
    p.add_argument("--params", default="scripts/configs/best_params.json", help="Used only with --dp")
    p.add_argument("--dp-rounds", type=int, default=10)
    p.add_argument("--dp-epochs", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args(argv)

    device = get_device(not a.cpu)
    labels = load_label_table(Path(a.data_dir) / "df_labels.csv")
    clients, _ = load_partition(a.data_dir, a.partition, seed=a.seed)
    Xtr, ytr = task_view(pooled(clients, "train"), a.mode)
    Xva, yva = task_view(pooled(clients, "val"), a.mode)
    d_in, d_out = Xtr.shape[1], num_classes(a.mode)
    out = ensure_dir(Path(a.out_dir) / "tuning")

    if a.dp:
        fixed = json.loads(Path(a.params).read_text())[a.mode][a.model]
        study = tune_dp(a.model, fixed, Xtr, ytr, Xva, yva, d_in, d_out, a.dp_rounds, a.dp_epochs, a.seed, device, a.trials)
        pareto = [{"mcc": t.values[0], "epsilon_spent": t.values[1], **t.params} for t in study.best_trials]
        (out / f"{a.mode}_{a.model}_dp_pareto.json").write_text(json.dumps(pareto, indent=2))
        log.info("Pareto-optimal DP settings: %s", pareto)
        return

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=a.seed),
                                 pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
    study.optimize(objective_factory(a.model, Xtr, ytr, Xva, yva, d_in, d_out, a.epochs, a.label_smoothing,
                                      a.seed, device), n_trials=a.trials)
    best = {"params": study.best_trial.params, "mcc": study.best_value}
    try: best["importance"] = optuna.importance.get_param_importances(study)
    # too few completed trials
    except Exception as exc: log.warning("Could not compute importances: %s", exc)
    (out / f"{a.mode}_{a.model}_{a.partition}_best.json").write_text(json.dumps(best, indent=2))
    log.info("Best MCC %.4f with %s", study.best_value, study.best_trial.params)


if __name__ == "__main__":
    main()
