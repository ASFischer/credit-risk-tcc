"""Política de score (Etapa 6): PD → score na escala PDO, 5 faixas pelos cortes de PD e a decisão de cada faixa.

REGRA (decisões 29 e 42): este módulo NÃO lê teste.parquet. Tudo é escolhido na validação e só confirmado
com models/preds_teste.parquet (as PDs do teste salvas por src/avaliacao.py). A PD não é recalibrada.
"""
import numpy as np  # log e contas
import pandas as pd  # tabelas

from src import config  # escala, cortes e regra


def score(p):
    """Score PDO: 600 para 50 bons por mau (PD ≈ 1,96%); +20 pontos a cada vez que a chance de ser bom dobra.

    Transformação monotônica (PD maior → score menor): não muda AUC, KS nem a ordem dos clientes.
    """
    odds = (1 - np.asarray(p)) / np.asarray(p)  # bons para cada mau
    return config.SCORE_BASE + config.PDO / np.log(2) * np.log(odds / config.ODDS_BASE)


def faixas(p):
    """Faixa A–E pelos cortes fixos de PD (A ≤ 3% < B ≤ 6% < C ≤ 12% < D ≤ 25% < E)."""
    return pd.cut(np.asarray(p), [0, *config.CORTES_PD, 1], labels=list(config.REGRA), include_lowest=True)


def tabela(y, p):
    """Por faixa: n, % dos clientes, PD média, taxa real, % dos maus, limites de PD e score e a decisão.

    "taxa_no_intervalo" confere se a taxa real cai entre os cortes de PD da faixa (a PD está calibrada?).
    """
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "faixa": faixas(p)})  # alinha por posição
    t = d.groupby("faixa", observed=False).agg(n=("y", "size"), pd_media=("p", "mean"), taxa_real=("y", "mean"),
                                               maus=("y", "sum")).reset_index()  # uma linha por faixa, vazias inclusas
    t.insert(2, "pct_clientes", t["n"] / len(d))
    t["pct_maus"] = t["maus"] / d["y"].sum()  # quanto dos inadimplentes cai em cada faixa
    t["pd_min"], t["pd_max"] = [0, *config.CORTES_PD], [*config.CORTES_PD, 1]  # limites da faixa
    with np.errstate(divide="ignore"):  # PD 0 → score +inf (faixa A) e PD 1 → −inf (faixa E): limites abertos
        t["score_min"], t["score_max"] = score(t["pd_max"]), score(t["pd_min"])
    t["taxa_no_intervalo"] = t["taxa_real"].between(t["pd_min"], t["pd_max"])
    t["decisao"] = t["faixa"].map(config.REGRA)
    return t.drop(columns="maus")


def curva_aprovacao(y, p):
    """Aprovando os x% de menor PD (5% a 100%): PD e score de corte, taxa de maus aprovados e % dos maus recusados."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", kind="stable")  # do menor risco
    linhas = []
    for pct in np.arange(5, 101, 5):  # taxa de aprovação em pontos percentuais
        aprovados = d.iloc[: round(len(d) * pct / 100)]  # os de menor PD
        corte = aprovados["p"].max()  # maior PD aprovada
        linhas.append({"pct_aprovados": pct / 100, "pd_corte": corte, "score_corte": float(score(corte)),
                       "taxa_maus_aprovados": aprovados["y"].mean(),
                       "pct_maus_recusados": 1 - aprovados["y"].sum() / d["y"].sum()})
    return pd.DataFrame(linhas)


# =====================================================================
# PIPELINE DA ETAPA 6 (novo)
# Rodar: .venv\Scripts\python -m src.politica     (segundos; depois de src.modelo tuning e src.avaliacao)
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.politica".
if __name__ == "__main__":
    import lightgbm as lgb  # carrega o modelo final salvo

    from src import avaliacao, modelo  # métricas e separação X/y; importados só aqui para evitar import circular

    config.REPORTS_06.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_06 se não existir

    # 1) PD da validação com o modelo final salvo; o AUC tem que bater com o registrado na Etapa 5
    final = lgb.Booster(model_file=str(config.MODELOS / "lgbm_final.txt"))
    validacao = pd.read_parquet(config.PROCESSED / "validacao.parquet")
    X_va, y_va = modelo.separar(validacao)
    p_va = final.predict(X_va)
    m = pd.read_csv(config.REPORTS_05 / "metricas.csv").query("parte == 'validacao' and adotado")
    auc = avaliacao.metricas(y_va, p_va)["auc"]
    assert abs(auc - m["auc"].item()) < 1e-6, (auc, m["auc"].item())  # pega modelo ou arquivo errado

    # 2) faixas e curva de aprovação na validação (onde tudo é decidido)
    t_va = tabela(y_va, p_va)
    assert (t_va["n"] > 0).all() and t_va["n"].sum() == len(y_va)  # nenhuma faixa vazia, ninguém perdido
    assert t_va["taxa_real"].is_monotonic_increasing, t_va["taxa_real"]  # risco real sobe de A para E
    t_va.to_csv(config.REPORTS_06 / "faixas_validacao.csv", index=False)
    curva_aprovacao(y_va, p_va).to_csv(config.REPORTS_06 / "curva_aprovacao.csv", index=False)

    # 3) os mesmos cortes no teste, com as PDs já salvas: só registra (sem assert de ordem, decisão 42)
    preds = pd.read_parquet(config.MODELOS / "preds_teste.parquet")
    t_te = tabela(preds[config.ALVO], preds["pd_final"])
    assert t_te["n"].sum() == len(preds)  # ninguém perdido
    t_te.to_csv(config.REPORTS_06 / "faixas_teste.csv", index=False)

    colunas = ["faixa", "n", "pct_clientes", "pd_media", "taxa_real", "pct_maus", "decisao"]
    print("validação:\n", t_va[colunas].round(4).to_string(index=False))
    print("teste:\n", t_te[colunas].round(4).to_string(index=False), "\n| reports/etapa_06/")
