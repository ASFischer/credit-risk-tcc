"""Pipeline da Etapa 5: tuning com Optuna, modelo final (com ou sem monotonia) e comparação com o baseline.

REGRA (decisão 29): este pipeline NÃO lê teste.parquet; a única leitura é a de pipeline_etapa_05_teste.py.
"""
import lightgbm as lgb  # carrega o baseline salvo
import numpy as np  # contas
import optuna  # busca de hiperparâmetros
import pandas as pd  # tabelas

from src import avaliacao, config, modelo  # configurações, métricas e treino

config.REPORTS_05.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_05 se não existir
treino = pd.read_parquet(config.PROCESSED / "treino.parquet")  # só treino e validação
validacao = pd.read_parquet(config.PROCESSED / "validacao.parquet")
X_tr, y_tr = modelo.separar(treino)
X_va, y_va = modelo.separar(validacao)
assert list(X_tr.columns) == list(X_va.columns) and X_tr.shape[1] == 114  # 114 features, mesma ordem


# 1) busca: cada tentativa treina um modelo (lr 0,05) e é avaliada pelo AUC da validação
def objetivo(trial):
    m = modelo.treinar(treino, validacao, {**config.PARAMS_BASE, **modelo.espaco(trial)})
    i = m.best_iteration_ - 1  # posição da melhor iteração nas curvas
    trial.set_user_attr("auc_treino", m.evals_result_["training"]["auc"][i])  # para medir o gap
    trial.set_user_attr("best_iteration", m.best_iteration_)
    return m.evals_result_["valid_1"]["auc"][i]  # objetivo: AUC na validação


def progresso(study, trial):  # uma linha por tentativa, para acompanhar a execução
    print(f"tentativa {trial.number + 1}/{config.N_TENTATIVAS}: AUC {trial.value:.4f} "
          f"gap {trial.user_attrs['auc_treino'] - trial.value:.4f} | melhor AUC {study.best_value:.4f}", flush=True)


optuna.logging.set_verbosity(optuna.logging.WARNING)  # sem o log padrão
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.SEMENTE))
study.optimize(objetivo, n_trials=config.N_TENTATIVAS, callbacks=[progresso])

# 2) escolha: entre as tentativas empatadas com a melhor (dentro do ruído), a de menor gap (decisão 38)
trials = pd.DataFrame([{"numero": t.number, **t.params, "auc_validacao": t.value, **t.user_attrs} for t in study.trials])
trials["gap"] = trials["auc_treino"] - trials["auc_validacao"]  # quanto o modelo decorou o treino
empatadas = trials[trials["auc_validacao"] > study.best_value - config.RUIDO_AUC]
escolhida = int(empatadas.loc[empatadas["gap"].idxmin(), "numero"])
trials["escolhida"] = trials["numero"] == escolhida
trials.to_csv(config.REPORTS_05 / "trials.csv", index=False)
importancia_hiper = optuna.importance.get_param_importances(study)  # quanto cada parâmetro mexe no AUC
pd.DataFrame(list(importancia_hiper.items()), columns=["parametro", "importancia"]).to_csv(
    config.REPORTS_05 / "importancia_hiper.csv", index=False)

# 3) modelo final (lr 0,02), sem e com restrição monotônica nos 3 scores externos
params = {**config.PARAMS_BASE, **modelo.espaco(optuna.trial.FixedTrial(study.trials[escolhida].params)),
          "learning_rate": config.LR_FINAL}
restricao = [-1 if c in config.MONOTONAS else 0 for c in X_tr.columns]  # lista na ordem das colunas
assert restricao.count(-1) == 3
finais = {"final": modelo.treinar(treino, validacao, params),
          "final_monotono": modelo.treinar(treino, validacao, {**params, "monotone_constraints": restricao,
                                                              "monotone_constraints_method": "advanced"})}
auc = {nome: avaliacao.metricas(y_va, m.predict_proba(X_va)[:, 1])["auc"] for nome, m in finais.items()}
adotado = "final_monotono" if auc["final"] - auc["final_monotono"] < config.RUIDO_AUC else "final"  # decisão 40
final = finais[adotado]
final.booster_.save_model(str(config.MODELOS / "lgbm_final.txt"))

# 4) métricas: baseline (carregado, sem treinar de novo) × as duas versões do final
base = lgb.Booster(model_file=str(config.MODELOS / "lgbm_baseline.txt"))
modelos = {"baseline": (base.predict, base.num_trees()),  # o arquivo salvo vai até a melhor iteração
           **{nome: (lambda X, m=m: m.predict_proba(X)[:, 1], m.best_iteration_) for nome, m in finais.items()}}
linhas = []
for nome, (prever, best_iteration) in modelos.items():
    m_tr, m_va = avaliacao.metricas(y_tr, prever(X_tr)), avaliacao.metricas(y_va, prever(X_va))
    for parte, m in {"treino": m_tr, "validacao": m_va}.items():
        linhas.append({"modelo": nome, "parte": parte, "adotado": nome == adotado, "best_iteration": best_iteration,
                       "gap": m_tr["auc"] - m_va["auc"], **m})
pd.DataFrame(linhas).to_csv(config.REPORTS_05 / "metricas.csv", index=False)
auc_base = avaliacao.metricas(y_va, base.predict(X_va))["auc"]
assert auc[adotado] >= auc_base - config.RUIDO_AUC, (auc[adotado], auc_base)  # o tuning não pode piorar o modelo

# 5) diagnósticos na validação: decis, grupos, curva de aprendizado e importância
p_va = final.predict_proba(X_va)[:, 1]
pd.concat([avaliacao.decis(y_va, p).assign(modelo=n) for n, p in {"baseline": base.predict(X_va), "final": p_va}.items()]
          ).to_csv(config.REPORTS_05 / "decis.csv", index=False)
pd.concat([avaliacao.por_grupo(validacao, p_va, c) for c in config.FORA_DO_MODELO]).to_csv(
    config.REPORTS_05 / "por_grupo.csv", index=False)
curva = final.evals_result_  # "training" e "valid_1"
pd.DataFrame({"iteracao": range(1, len(curva["training"]["auc"]) + 1), "auc_treino": curva["training"]["auc"],
              "auc_validacao": curva["valid_1"]["auc"]}).to_csv(config.REPORTS_05 / "curva.csv", index=False)
shap = np.abs(final.predict(X_va, pred_contrib=True)[:, :-1]).mean(axis=0)  # a última coluna é o viés: descartada
imp = pd.DataFrame({"feature": X_tr.columns, "gain": final.booster_.feature_importance("gain"),
                    "split": final.booster_.feature_importance("split"), "shap_medio": shap})
imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
imp["posicao"] = imp.index + 1  # 1 = maior gain
imp["pct_gain_acum"] = imp["gain"].cumsum() / imp["gain"].sum()
imp.to_csv(config.REPORTS_05 / "importancia.csv", index=False)

print(f"tentativa {escolhida} | adotado: {adotado} | AUC validação {auc[adotado]:.4f} (baseline {auc_base:.4f})")
