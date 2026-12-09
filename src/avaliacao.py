"""Métricas de avaliação do modelo (Etapa 4): ordenação, separação e calibração da PD."""
import numpy as np  # contas
import pandas as pd  # tabelas
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def ks(y, p):
    """KS: separação máxima entre inadimplentes e adimplentes, max |TPR − FPR|."""
    fpr, tpr, _ = roc_curve(y, p)  # curva ROC
    return float(np.max(np.abs(tpr - fpr)))  # distância máxima entre as duas acumuladas


def metricas(y, p):
    """AUC, Gini, KS, PR-AUC, Brier, log loss, PD média e taxa real."""
    auc = roc_auc_score(y, p)  # ordenação, sem depender de corte
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "logloss": log_loss(y, p), "pd_media": float(np.mean(p)),
            "taxa_real": float(np.mean(y))}


def decis(y, p):
    """10 faixas de PD: n, PD média, taxa real, % dos inadimplentes capturados (acumulado) e lift.

    Serve de tabela de calibração (PD × taxa real) e de teste de ordenação (taxa real sobe decil a decil).
    """
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})  # alinha por posição
    d["decil"] = pd.qcut(d["p"].rank(method="first"), 10, labels=range(1, 11))  # 1 = menor PD, 10 = maior
    t = d.groupby("decil", observed=True).agg(n=("y", "size"), pd_media=("p", "mean"), taxa_real=("y", "mean"),
                                              maus=("y", "sum")).reset_index()  # uma linha por faixa
    t["pct_maus_acum"] = t["maus"][::-1].cumsum()[::-1] / t["maus"].sum()  # captura do decil 10 para baixo
    t["lift"] = t["taxa_real"] / d["y"].mean()  # quantas vezes a taxa média
    return t.drop(columns="maus")


def por_grupo(df, p, coluna):
    """Por valor de `coluna` (genero, estado_civil): n, AUC, PD média e taxa real (1ª checagem de justiça)."""
    d = pd.DataFrame({"g": df[coluna].to_numpy(), "y": df["tem_atraso"].to_numpy(), "p": np.asarray(p)})
    linhas = [{"coluna": coluna, "grupo": g, "n": len(x), "auc": roc_auc_score(x["y"], x["p"]) if x["y"].nunique() > 1 else np.nan,
               "pd_media": x["p"].mean(), "taxa_real": x["y"].mean()}  # AUC só existe com as duas classes
              for g, x in d.groupby("g", observed=True)]
    return pd.DataFrame(linhas)
