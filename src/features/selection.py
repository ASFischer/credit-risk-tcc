"""Seleção de features, só no treino: quase-constantes, null importance e ablação por tabela (CV 5-fold)."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import MODELS, REPORTS, SEED
from src.features.build import BLOCKS, block_of
from src.models.train import cv_auc, load_train

QUASI_CONST = 0.999  # fração do valor mais frequente (NaN conta como valor)
NULL_RUNS = 40
NULL_PCTL = 90
# redundantes (ganho absorvido por score_ext_*/prazo_implicito), mas mantidas por interpretabilidade — decisão do usuário na etapa 4
FORCAR = ["score_externo_2", "credito_renda"]
FAST = {"objective": "binary", "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 100,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1}


def quasi_constants(X: pd.DataFrame, thr: float = QUASI_CONST) -> list[str]:
    return [c for c in X if X[c].value_counts(normalize=True, dropna=False).iloc[0] >= thr]


def null_importance(X: pd.DataFrame, y: pd.Series, runs: int = NULL_RUNS, rounds: int = 200) -> pd.DataFrame:
    """Ganho com o alvo real (média de 3 seeds) vs distribuição do ganho com o alvo embaralhado."""
    def gain(target, seed):
        return lgb.train({**FAST, "seed": seed}, lgb.Dataset(X, target), rounds).feature_importance("gain")
    real = np.mean([gain(y, s) for s in range(3)], axis=0)
    rng = np.random.default_rng(SEED)
    null = np.array([gain(rng.permutation(y.to_numpy()), s) for s in range(runs)])
    return pd.DataFrame({"gain_real": real, "null_media": null.mean(0), f"null_p{NULL_PCTL}": np.percentile(null, NULL_PCTL, 0),
                         "pct_null_acima": (null >= real).mean(0)}, index=X.columns).sort_values("gain_real", ascending=False)


def main():
    X, y, folds = load_train()
    out = {}
    qc = quasi_constants(X); out["quase_constantes"] = qc
    X = X.drop(columns=qc)
    print(f"quase-constantes ({len(qc)}):", qc)

    ni = null_importance(X, y)
    ni.to_csv(REPORTS / "04_null_importance.csv")
    ruido = [c for c in ni.index[ni.gain_real <= ni[f"null_p{NULL_PCTL}"]] if c not in FORCAR]; out["ruido_null_importance"] = ruido
    print(f"null importance: {len(ruido)} features não superam o p{NULL_PCTL} do nulo")

    rows = {}
    for name, cols in [("todas (sem quase-constantes)", list(X)), ("sem ruído (null importance)", [c for c in X if c not in ruido])]:
        r = cv_auc(X[cols], y, folds); rows[name] = {"n": len(cols), "auc": r["auc_mean"], "std": r["auc_std"]}
        print(name, rows[name])
    kept = [c for c in X if c not in ruido]
    for block in BLOCKS.values():
        cols = [c for c in kept if block_of(c) != block]
        r = cv_auc(X[cols], y, folds); rows[f"sem {block}"] = {"n": len(cols), "auc": r["auc_mean"], "std": r["auc_std"]}
        print(f"sem {block}", rows[f"sem {block}"])
    abl = pd.DataFrame(rows).T
    abl["delta_vs_sem_ruido"] = abl.auc - abl.loc["sem ruído (null importance)", "auc"]
    abl.to_csv(REPORTS / "04_ablacao.csv")
    print(abl.round(4))
    MODELS.mkdir(exist_ok=True)
    (MODELS / "features.json").write_text(json.dumps({**out, "forcadas": FORCAR, "features": kept}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
