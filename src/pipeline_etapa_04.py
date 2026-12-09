"""Pipeline da Etapa 4: baseline LightGBM, avaliação em treino e validação e importância das features.

REGRA (decisão 29): este pipeline NÃO lê teste.parquet; o teste só é aberto uma vez, na Etapa 5.
"""
import numpy as np  # contas
import pandas as pd  # tabelas

from src import avaliacao, config, modelo  # configurações, métricas e treino

config.REPORTS_04.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_04 se não existir
config.MODELOS.mkdir(parents=True, exist_ok=True)  # cria models/ se não existir
treino = pd.read_parquet(config.PROCESSED / "treino.parquet")  # só treino e validação
validacao = pd.read_parquet(config.PROCESSED / "validacao.parquet")
X_tr, y_tr = modelo.separar(treino)
X_va, y_va = modelo.separar(validacao)

# 1) referência ingênua: só a média dos 3 scores externos (quanto maior o score, menor o risco)
scores = ["score_externo_1", "score_externo_2", "score_externo_3"]
def referencia(df):
    r = -df[scores].mean(axis=1)  # NaN quando os 3 são nulos (27 na validação, 122 no treino)
    r = r.fillna(-treino[scores].mean(axis=1).median())  # roc_auc_score falha com NaN: usa a mediana do treino
    return r.rank(pct=True)  # ranking em [0,1]: AUC/KS iguais, e as métricas de probabilidade aceitam o valor
ref_tr, ref_va = referencia(treino), referencia(validacao)

# 2) baseline com os padrões do LightGBM e, só para registro, o mesmo treino com peso de classe
base = modelo.treinar(treino, validacao, config.PARAMS_BASE)
neg_pos = (y_tr == 0).sum() / (y_tr == 1).sum()  # peso = negativos / positivos
peso = modelo.treinar(treino, validacao, {**config.PARAMS_BASE, "scale_pos_weight": neg_pos})  # não segue adiante
prob = {"treino": base.predict_proba(X_tr)[:, 1], "validacao": base.predict_proba(X_va)[:, 1]}  # PD do baseline

# 3) conferências
assert list(X_tr.columns) == list(X_va.columns) and X_tr.shape[1] == 114  # 114 features, mesma ordem
auc_ref = avaliacao.metricas(y_va, ref_va)["auc"]
auc_base = avaliacao.metricas(y_va, prob["validacao"])["auc"]
assert auc_base > auc_ref, (auc_base, auc_ref)  # o modelo precisa ganhar da referência

# 4) métricas: modelo × parte
linhas = []
for nome, preds in {"referencia": {"treino": ref_tr, "validacao": ref_va}, "baseline": prob,
                    "baseline_peso": {"treino": peso.predict_proba(X_tr)[:, 1], "validacao": peso.predict_proba(X_va)[:, 1]}}.items():
    for parte, y in {"treino": y_tr, "validacao": y_va}.items():
        m = avaliacao.metricas(y, preds[parte])  # a referência não é probabilidade: logloss/brier/PD média não valem
        if nome == "referencia":
            m.update(brier=np.nan, logloss=np.nan, pd_media=np.nan)
        linhas.append({"modelo": nome, "parte": parte, "best_iteration": base.best_iteration_ if nome == "baseline" else
                       (peso.best_iteration_ if nome == "baseline_peso" else None), **m})
pd.DataFrame(linhas).to_csv(config.REPORTS_04 / "metricas.csv", index=False)

# 5) decis e grupos (validação) e curva de aprendizado
avaliacao.decis(y_va, prob["validacao"]).to_csv(config.REPORTS_04 / "decis.csv", index=False)
pd.concat([avaliacao.por_grupo(validacao, prob["validacao"], c) for c in config.FORA_DO_MODELO]).to_csv(
    config.REPORTS_04 / "por_grupo.csv", index=False)
curva = base.evals_result_  # "training" e "valid_1"
pd.DataFrame({"iteracao": range(1, len(curva["training"]["auc"]) + 1), "auc_treino": curva["training"]["auc"],
              "auc_validacao": curva["valid_1"]["auc"]}).to_csv(config.REPORTS_04 / "curva.csv", index=False)

# 6) importância: gain, split e SHAP do próprio LightGBM (média de |contribuição| na validação)
shap = np.abs(base.predict(X_va, pred_contrib=True)[:, :-1]).mean(axis=0)  # a última coluna é o viés: descartada
imp = pd.DataFrame({"feature": X_tr.columns, "gain": base.booster_.feature_importance("gain"),
                    "split": base.booster_.feature_importance("split"), "shap_medio": shap})
imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
imp["posicao"] = imp.index + 1  # 1 = maior gain
imp["pct_gain_acum"] = imp["gain"].cumsum() / imp["gain"].sum()  # quanto do gain as primeiras features somam
imp.to_csv(config.REPORTS_04 / "importancia.csv", index=False)

base.booster_.save_model(str(config.MODELOS / "lgbm_baseline.txt"))  # modelo para a Etapa 5
print(f"AUC validação: baseline {auc_base:.4f} | referência {auc_ref:.4f} | best_iteration {base.best_iteration_} | reports/etapa_04/")
