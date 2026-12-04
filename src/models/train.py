"""Etapa 5: LightGBM (default, peso de classe, Optuna, monotonicidade) em CV 5-fold no treino + modelo final."""
import json

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import ID, MODELS, PROCESSED, REPORTS, SEED, TARGET
from src.models.split import load_split

BASE = {"objective": "binary", "learning_rate": 0.05, "verbose": -1, "seed": SEED}
N_TRIALS = 40
PATIENCE = 100
# PD decrescente nos scores externos; só entra se custar menos que TOL_MONOTONE de AUC
MONOTONE = ["score_externo_1", "score_externo_2", "score_externo_3", "score_ext_media", "score_ext_min", "score_ext_max", "score_ext_prod"]
TOL_MONOTONE = 0.001


def load_train(feats: list[str] | None = None):
    """-> X (index id_cliente), y, fold (1..5) do treino. feats=None: todas as features."""
    f = pd.read_parquet(PROCESSED / "features.parquet").merge(load_split(), on=ID)
    tr = f[f.split == "treino"].set_index(ID)
    X = tr[feats] if feats else tr.drop(columns=[TARGET, "split", "fold"])
    return X, tr[TARGET], tr.fold


def cv_auc(X: pd.DataFrame, y: pd.Series, folds: pd.Series, params: dict | None = None) -> dict:
    """AUC por fold com early stopping no fold de fora; params sobrescreve BASE."""
    params = params or {}
    aucs, iters = [], []
    for k in sorted(folds.unique()):
        va = (folds == k).to_numpy()
        dtr = lgb.Dataset(X[~va], y[~va])
        m = lgb.train({**BASE, "metric": "auc", **params}, dtr, 10_000, valid_sets=[lgb.Dataset(X[va], y[va], reference=dtr)],
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        aucs.append(roc_auc_score(y[va], m.predict(X[va], num_iteration=m.best_iteration)))
        iters.append(m.best_iteration)
    return {"params": params, "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "aucs": aucs, "iters": iters}


# shortcut: limites reconstruídos a partir de reports/05_optuna_trials.csv (o original não foi versionado). A reexecução dá
# AUC CV 0,7912 (original 0,7913), mas a monotonicidade custou 0,0011 e foi rejeitada; o modelo documentado usa os
# params de reports/05_resultados.json['final']. Para reproduzi-lo, treine com eles em vez de rodar o Optuna.
def search_space(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.2, 0.9),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.7, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100, log=True),
        "cat_smooth": trial.suggest_float("cat_smooth", 1, 200, log=True),
        "min_data_per_group": trial.suggest_int("min_data_per_group", 10, 1000, log=True),
        "bagging_freq": 1,
    }


def main():
    feats = json.loads((MODELS / "features.json").read_text(encoding="utf-8"))["features"]
    X, y, folds = load_train(feats)
    res = {"lgbm_default": cv_auc(X, y, folds),
           "lgbm_default_spw": cv_auc(X, y, folds, {"scale_pos_weight": float((y == 0).sum() / (y == 1).sum())})}
    print({k: round(v["auc_mean"], 4) for k, v in res.items()})

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True))
    study.optimize(lambda t: cv_auc(X, y, folds, search_space(t))["auc_mean"], n_trials=N_TRIALS)
    study.trials_dataframe().to_csv(REPORTS / "05_optuna_trials.csv", index=False)
    best = {**study.best_params, "bagging_freq": 1}
    mono = {**best, "monotone_constraints": [-1 if c in MONOTONE else 0 for c in X], "monotone_constraints_method": "advanced"}
    res["lgbm_optuna"] = cv_auc(X, y, folds, best)
    res["lgbm_optuna_monotone"] = cv_auc(X, y, folds, mono)

    use_mono = res["lgbm_optuna"]["auc_mean"] - res["lgbm_optuna_monotone"]["auc_mean"] < TOL_MONOTONE
    chosen = res["lgbm_optuna_monotone" if use_mono else "lgbm_optuna"]
    rounds = int(np.mean(chosen["iters"]))  # treino completo, sem early stopping: nº médio de iterações da CV
    params = {**BASE, **chosen["params"]}
    lgb.train(params, lgb.Dataset(X, y), rounds).save_model(str(MODELS / "lgbm.txt"))
    res["final"] = {"monotone": bool(use_mono), "rounds": rounds, "params": params}
    (REPORTS / "05_resultados.json").write_text(json.dumps(res, indent=1))
    print({k: round(v["auc_mean"], 4) for k, v in res.items() if k != "final"}, res["final"]["monotone"], rounds)


if __name__ == "__main__":
    main()
