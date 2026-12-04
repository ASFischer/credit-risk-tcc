"""Etapa 5: baseline de mercado, scorecard WoE (binning ótimo) + regressão logística, em CV 5-fold no treino."""
import json

import numpy as np
import pandas as pd
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.config import MODELS, REPORTS
from src.models.train import load_train


def to_obj(X: pd.DataFrame) -> pd.DataFrame:
    """optbinning não aceita dtype category."""
    return X.astype({c: "object" for c in X.select_dtypes("category")})


def make_woe_lr(X: pd.DataFrame):
    """Binning dentro do pipeline: em CV ele é ajustado só no fold de treino (sem vazamento)."""
    cats = list(X.select_dtypes(["category", "object"]))
    return make_pipeline(BinningProcess(list(X), categorical_variables=cats), LogisticRegression(max_iter=1000))


def main():
    feats = json.loads((MODELS / "features.json").read_text(encoding="utf-8"))["features"]
    X, y, folds = load_train(feats)
    Xo, aucs = to_obj(X), []
    for k in sorted(folds.unique()):
        va = (folds == k).to_numpy()
        m = make_woe_lr(X).fit(Xo[~va], y[~va])
        aucs.append(roc_auc_score(y[va], m.predict_proba(Xo[va])[:, 1]))
        print(f"fold {k}: {aucs[-1]:.4f}")
    res = {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "aucs": aucs}
    (REPORTS / "05_baseline_woe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
