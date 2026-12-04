"""Métricas de classificação de risco."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p, cutoff: float | None = None) -> dict:
    """p = PD (prob. de mau). cutoff: PD acima da qual o cliente é recusado (= previsto mau)."""
    auc = roc_auc_score(y, p)
    out = {"auc": auc, "gini": 2 * auc - 1, "ks": ks(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "pd_media": float(np.mean(p)), "taxa_mau": float(np.mean(y))}
    if cutoff is not None:
        y, recusa = np.asarray(y), np.asarray(p) > cutoff
        out |= {"cutoff": cutoff, "recall": float(recusa[y == 1].mean()), "precision": float(y[recusa].mean()) if recusa.any() else np.nan,
                "taxa_aprovacao": float(1 - recusa.mean()), "mau_aprovados": float(y[~recusa].mean()) if (~recusa).any() else np.nan}
    return {k: float(v) for k, v in out.items()}
