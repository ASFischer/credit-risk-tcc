"""Métricas de avaliação do modelo (Etapas 4 e 5): ordenação, separação e calibração da PD; no fim, a leitura do teste."""
import numpy as np  # contas
import pandas as pd  # tabelas
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve

from src import config  # nome do alvo (config não importa nada: sem import circular)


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
    d = pd.DataFrame({"g": df[coluna].to_numpy(), "y": df[config.ALVO].to_numpy(), "p": np.asarray(p)})
    linhas = [{"coluna": coluna, "grupo": g, "n": len(x), "auc": roc_auc_score(x["y"], x["p"]) if x["y"].nunique() > 1 else np.nan,
               "pd_media": x["p"].mean(), "taxa_real": x["y"].mean()}  # AUC só existe com as duas classes
              for g, x in d.groupby("g", observed=True)]
    return pd.DataFrame(linhas)


# =====================================================================
# PIPELINE DA LEITURA DO TESTE, ETAPA 5 (antes em src/pipeline_etapa_05_teste.py)
# Rodar: .venv\Scripts\python -m src.avaliacao     (depois de "python -m src.modelo tuning")
# A ÚNICA leitura do teste: baseline e modelo final, uma vez, sem escolher nada aqui.
# Modo de reprodução: se teste_metricas.csv já existe, nada é reescrito; o teste é previsto
# de novo só para salvar preds_teste.parquet, e as métricas têm que bater com as registradas (< 1e-6).
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.avaliacao".
if __name__ == "__main__":
    import lightgbm as lgb  # carrega os modelos salvos

    from src import modelo  # separação X/y; importado só aqui para evitar import circular

    SAIDA = config.REPORTS_05 / "teste_metricas.csv"  # escrito por último: marca que o teste já foi lido
    reproducao = SAIDA.exists()  # decidido antes de abrir o teste
    modelos = {n: lgb.Booster(model_file=str(config.MODELOS / f"lgbm_{n}.txt")) for n in ["baseline", "final"]}

    # ensaio na validação: os modelos recarregados têm que reproduzir o AUC já registrado, antes de gastar o teste
    validacao = pd.read_parquet(config.PROCESSED / "validacao.parquet")
    X_va, y_va = modelo.separar(validacao)
    m = pd.read_csv(config.REPORTS_05 / "metricas.csv").query("parte == 'validacao'")
    esperado = {"baseline": m.loc[m["modelo"] == "baseline", "auc"].item(), "final": m.loc[m["adotado"], "auc"].item()}
    for nome, booster in modelos.items():
        auc = metricas(y_va, booster.predict(X_va))["auc"]
        assert abs(auc - esperado[nome]) < 1e-6, (nome, auc, esperado[nome])  # pega categorias ou arquivo errado

    teste = pd.read_parquet(config.PROCESSED / "teste.parquet")  # a leitura única (ou a reprodução dela)
    X_te, y_te = modelo.separar(teste)
    pds = {nome: booster.predict(X_te) for nome, booster in modelos.items()}
    resultado = pd.DataFrame([{"modelo": n, **metricas(y_te, p)} for n, p in pds.items()])

    if reproducao:  # nada é escolhido: o resultado tem que ser igual ao já registrado, senão para sem salvar
        registrado = pd.read_csv(SAIDA)
        diferenca = (resultado.set_index("modelo") - registrado.set_index("modelo")).abs().max().max()
        assert diferenca < 1e-6, f"o teste não reproduz teste_metricas.csv (diferença {diferenca})"
    else:  # primeira leitura: grava os diagnósticos e, por último, as métricas
        pd.concat([decis(y_te, p).assign(modelo=n) for n, p in pds.items()]).to_csv(
            config.REPORTS_05 / "teste_decis.csv", index=False)
        pd.concat([por_grupo(teste, p, c).assign(modelo=n) for n, p in pds.items() for c in config.FORA_DO_MODELO]
                  ).to_csv(config.REPORTS_05 / "teste_por_grupo.csv", index=False)
        resultado.to_csv(SAIDA, index=False)
    # PDs do teste: a política (Etapa 6) confirma as faixas com elas, sem abrir teste.parquet
    pd.DataFrame({"id_cliente": teste["id_cliente"], config.ALVO: y_te, "pd_final": pds["final"],
                  "pd_baseline": pds["baseline"]}).to_parquet(config.MODELOS / "preds_teste.parquet", index=False)
    print(("reprodução conferida" if reproducao else "teste lido"), "| models/preds_teste.parquet")
    print(resultado.round(4).to_string(index=False))
