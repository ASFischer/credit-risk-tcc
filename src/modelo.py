"""Treino do LightGBM (Etapas 4 e 5): separa features e alvo, treina com early stopping e define o espaço do tuning.

REGRA: nada aqui lê teste.parquet; a única leitura é a de src/avaliacao.py.
"""
import sys  # escolhe o bloco do pipeline pelo argumento da linha de comando

import lightgbm as lgb  # modelo
import numpy as np  # contas
import pandas as pd  # tabelas

from src import config  # colunas fora do modelo e alvo


def separar(df):
    """Devolve X (162 features, ordem fixa; categóricas como category) e y (alvo)."""
    return df.drop(columns=config.FEATURES_FORA), df[config.ALVO]  # id, alvo e sensíveis ficam fora


def treinar(treino, validacao, params):
    """Treina com early stopping de 200 rodadas na validação; evals_result_ guarda a curva treino × validação."""
    X_tr, y_tr = separar(treino)  # features e alvo do treino
    X_va, y_va = separar(validacao)  # features e alvo da validação
    modelo = lgb.LGBMClassifier(**params)  # métrica vem de params["metric"]
    # os mesmos objetos X_tr/y_tr no eval_set: o LightGBM os chama de "training" e os deixa fora do early stopping
    modelo.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)],
               callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    return modelo  # com best_iteration_


def espaco(trial):
    """Espaço de busca do Optuna: sorteia os 8 hiperparâmetros de uma tentativa."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 16, 256, log=True),  # tamanho de cada árvore
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 1000, log=True),  # mínimo de clientes por folha
        "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 0.9),  # fração das features por árvore
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),  # fração das linhas por árvore
        "bagging_freq": 1,  # fixo: sem isto o bagging_fraction não tem efeito
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10, log=True),  # regularização L1
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100, log=True),  # regularização L2
        "cat_smooth": trial.suggest_float("cat_smooth", 1, 100, log=True),  # suaviza categorias pequenas
        "min_data_per_group": trial.suggest_int("min_data_per_group", 50, 500, log=True),  # mínimo por grupo de categorias
    }


def importancia(m, X):
    """Gain, split e SHAP do próprio LightGBM (média de |contribuição| em X), ordenado pelo gain."""
    shap = np.abs(m.predict(X, pred_contrib=True)[:, :-1]).mean(axis=0)  # a última coluna é o viés: descartada
    imp = pd.DataFrame({"feature": X.columns, "gain": m.booster_.feature_importance("gain"),
                        "split": m.booster_.feature_importance("split"), "shap_medio": shap})
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    imp["posicao"] = imp.index + 1  # 1 = maior gain
    imp["pct_gain_acum"] = imp["gain"].cumsum() / imp["gain"].sum()  # quanto do gain as primeiras features somam
    return imp


def curva(m):
    """Curva de aprendizado: AUC de treino e validação a cada iteração."""
    c = m.evals_result_  # "training" e "valid_1"
    return pd.DataFrame({"iteracao": range(1, len(c["training"]["auc"]) + 1), "auc_treino": c["training"]["auc"],
                         "auc_validacao": c["valid_1"]["auc"]})


# =====================================================================
# PIPELINES DAS ETAPAS 4 E 5 (antes em src/pipeline_etapa_04.py e src/pipeline_etapa_05.py)
# Rodar: .venv\Scripts\python -m src.modelo ablacao             (grupos de features novas, ~30 min)
#        .venv\Scripts\python -m src.modelo baseline            (Etapa 4, minutos)
#        .venv\Scripts\python -W ignore -m src.modelo tuning    (Etapa 5, 1h a 1h45)
# Um único bloco: o argumento escolhe a etapa; qualquer outro valor sai com a mensagem de uso.
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.modelo <bloco>".
if __name__ == "__main__":
    from src import avaliacao  # métricas; importado só aqui para evitar import circular

    bloco = sys.argv[1] if len(sys.argv) > 1 else ""  # "ablacao", "baseline" ou "tuning"
    if bloco not in ("ablacao", "baseline", "tuning"):
        sys.exit("uso: python -m src.modelo ablacao|baseline|tuning")
    config.MODELOS.mkdir(parents=True, exist_ok=True)  # cria models/ se não existir
    treino = pd.read_parquet(config.PROCESSED / "treino.parquet")  # só treino e validação
    validacao = pd.read_parquet(config.PROCESSED / "validacao.parquet")
    X_tr, y_tr = separar(treino)
    X_va, y_va = separar(validacao)
    assert list(X_tr.columns) == list(X_va.columns)  # mesmas features, mesma ordem
    assert bloco == "ablacao" or X_tr.shape[1] == 162, X_tr.shape[1]  # 162 depois da ablação (a ablação vê todas)

    if bloco == "ablacao":  # ---------------- ablação gulosa dos grupos de features novas ----------------
        # com grupos já rejeitados, a ablação sobrescreveria ablacao.csv sem as linhas deles
        assert not config.GRUPOS_REJEITADOS, "esvazie config.GRUPOS_REJEITADOS e rode src.features e src.split antes"
        from src.split import folds  # os mesmos folds do vizinhos_alvo out-of-fold

        config.REPORTS_04.mkdir(parents=True, exist_ok=True)
        grupo_csv = pd.read_csv(config.REPORTS_02 / "features.csv").set_index("coluna")["grupo"]
        grupo = {c: "vizinhos" if c == "vizinhos_alvo_media" else grupo_csv[c] for c in X_tr.columns}
        partes_folds = folds(treino)

        def medir(cols):
            """AUC nos 5 folds do treino e, só para registro, na validação, com os parâmetros do baseline."""
            d_tr, d_va = (df.drop(columns=[c for c in X_tr.columns if c not in cols]) for df in (treino, validacao))
            aucs = [treinar(d_tr.iloc[tr], d_tr.iloc[va], config.PARAMS_BASE).best_score_["valid_1"]["auc"]
                    for tr, va in partes_folds]
            return aucs, treinar(d_tr, d_va, config.PARAMS_BASE).best_score_["valid_1"]["auc"]

        aceitas = [c for c in X_tr.columns if grupo[c] == "base"]  # começa pelas features de antes
        atual, auc_va = medir(aceitas)
        linhas = [{"grupo": "base", "n_features": len(aceitas), **{f"auc_fold{i + 1}": a for i, a in enumerate(atual)},
                   "auc_cv_media": np.mean(atual), "auc_validacao": auc_va, "folds_melhores": None, "decisao": "referência"}]
        for g in config.ORDEM_GRUPOS:  # gulosa: cada grupo é medido sobre os aceitos antes dele
            novas = [c for c in X_tr.columns if grupo[c] == g]
            if not novas:  # grupo rejeitado antes ou sem feature que passou nos critérios
                continue
            aucs, auc_va = medir(aceitas + novas)
            melhores = sum(a > b for a, b in zip(aucs, atual))  # folds em que o grupo melhorou o AUC
            fica = melhores >= 4  # regra do plano: melhora em pelo menos 4 de 5 folds
            linhas.append({"grupo": g, "n_features": len(novas), **{f"auc_fold{i + 1}": a for i, a in enumerate(aucs)},
                           "auc_cv_media": np.mean(aucs), "auc_validacao": auc_va, "folds_melhores": melhores,
                           "decisao": "fica" if fica else "sai"})
            print(f"{g}: +{len(novas)} features | AUC CV {np.mean(aucs):.4f} (antes {np.mean(atual):.4f}) | "
                  f"melhora em {melhores}/5 folds -> {'fica' if fica else 'sai'}", flush=True)
            if fica:
                aceitas, atual = aceitas + novas, aucs
        pd.DataFrame(linhas).to_csv(config.REPORTS_04 / "ablacao.csv", index=False)
        print("reports/etapa_04/ablacao.csv; grupos que saem vão para config.GRUPOS_REJEITADOS")

    elif bloco == "baseline":  # ---------------- ETAPA 4: baseline ----------------
        config.REPORTS_04.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_04 se não existir

        # 1) referência ingênua: só a média dos 3 scores externos (quanto maior o score, menor o risco)
        scores = ["score_externo_1", "score_externo_2", "score_externo_3"]

        def referencia(df):
            r = -df[scores].mean(axis=1)  # NaN quando os 3 são nulos (27 na validação, 122 no treino)
            r = r.fillna(-treino[scores].mean(axis=1).median())  # roc_auc_score falha com NaN: usa a mediana do treino
            return r.rank(pct=True)  # ranking em [0,1]: AUC/KS iguais, e as métricas de probabilidade aceitam o valor
        ref_tr, ref_va = referencia(treino), referencia(validacao)

        # 2) baseline com os padrões do LightGBM e, só para registro, o mesmo treino com peso de classe
        base = treinar(treino, validacao, config.PARAMS_BASE)
        neg_pos = (y_tr == 0).sum() / (y_tr == 1).sum()  # peso = negativos / positivos
        peso = treinar(treino, validacao, {**config.PARAMS_BASE, "scale_pos_weight": neg_pos})  # não segue adiante
        prob = {"treino": base.predict_proba(X_tr)[:, 1], "validacao": base.predict_proba(X_va)[:, 1]}  # PD do baseline

        # 3) conferência: o modelo precisa ganhar da referência
        auc_ref = avaliacao.metricas(y_va, ref_va)["auc"]
        auc_base = avaliacao.metricas(y_va, prob["validacao"])["auc"]
        assert auc_base > auc_ref, (auc_base, auc_ref)

        # 4) métricas: modelo × parte
        linhas = []
        for nome, preds in {"referencia": {"treino": ref_tr, "validacao": ref_va}, "baseline": prob,
                            "baseline_peso": {"treino": peso.predict_proba(X_tr)[:, 1],
                                              "validacao": peso.predict_proba(X_va)[:, 1]}}.items():
            for parte, y in {"treino": y_tr, "validacao": y_va}.items():
                m = avaliacao.metricas(y, preds[parte])  # a referência não é probabilidade: logloss/brier/PD média não valem
                if nome == "referencia":
                    m.update(brier=np.nan, logloss=np.nan, pd_media=np.nan)
                linhas.append({"modelo": nome, "parte": parte, "best_iteration": base.best_iteration_ if nome == "baseline" else
                               (peso.best_iteration_ if nome == "baseline_peso" else None), **m})
        pd.DataFrame(linhas).to_csv(config.REPORTS_04 / "metricas.csv", index=False)

        # 5) decis e grupos (validação), curva de aprendizado e importância
        avaliacao.decis(y_va, prob["validacao"]).to_csv(config.REPORTS_04 / "decis.csv", index=False)
        pd.concat([avaliacao.por_grupo(validacao, prob["validacao"], c) for c in config.FORA_DO_MODELO]).to_csv(
            config.REPORTS_04 / "por_grupo.csv", index=False)
        curva(base).to_csv(config.REPORTS_04 / "curva.csv", index=False)
        importancia(base, X_va).to_csv(config.REPORTS_04 / "importancia.csv", index=False)

        base.booster_.save_model(str(config.MODELOS / "lgbm_baseline.txt"))  # modelo para a Etapa 5
        print(f"AUC validação: baseline {auc_base:.4f} | referência {auc_ref:.4f} | "
              f"best_iteration {base.best_iteration_} | reports/etapa_04/")

    else:  # ---------------- ETAPA 5: tuning e modelo final ----------------
        import optuna  # busca de hiperparâmetros (só a Etapa 5 precisa)

        config.REPORTS_05.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_05 se não existir
        # confere antes da busca (1h+): toda feature monotônica do config chegou ao modelo
        assert set(config.MONOTONAS) <= set(X_tr.columns), set(config.MONOTONAS) - set(X_tr.columns)

        # 1) busca: cada tentativa treina um modelo (lr 0,05) e é avaliada pelo AUC da validação
        def objetivo(trial):
            m = treinar(treino, validacao, {**config.PARAMS_BASE, **espaco(trial)})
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

        # 2) escolha: entre as tentativas empatadas com a melhor (dentro do ruído), a de menor gap
        trials = pd.DataFrame([{"numero": t.number, **t.params, "auc_validacao": t.value, **t.user_attrs}
                               for t in study.trials])
        trials["gap"] = trials["auc_treino"] - trials["auc_validacao"]  # quanto o modelo decorou o treino
        empatadas = trials[trials["auc_validacao"] > study.best_value - config.RUIDO_AUC]
        escolhida = int(empatadas.loc[empatadas["gap"].idxmin(), "numero"])
        trials["escolhida"] = trials["numero"] == escolhida
        trials.to_csv(config.REPORTS_05 / "trials.csv", index=False)
        importancia_hiper = optuna.importance.get_param_importances(study)  # quanto cada parâmetro mexe no AUC
        pd.DataFrame(list(importancia_hiper.items()), columns=["parametro", "importancia"]).to_csv(
            config.REPORTS_05 / "importancia_hiper.csv", index=False)

        # 3) modelo final (lr 0,02), sem e com restrição monotônica nos 3 scores externos
        params = {**config.PARAMS_BASE, **espaco(optuna.trial.FixedTrial(study.trials[escolhida].params)),
                  "learning_rate": config.LR_FINAL}
        restricao = [config.MONOTONAS.get(c, 0) for c in X_tr.columns]  # lista na ordem das colunas
        finais = {"final": treinar(treino, validacao, params),
                  "final_monotono": treinar(treino, validacao, {**params, "monotone_constraints": restricao,
                                                                "monotone_constraints_method": "advanced"})}
        auc = {nome: avaliacao.metricas(y_va, m.predict_proba(X_va)[:, 1])["auc"] for nome, m in finais.items()}
        adotado = "final_monotono" if auc["final"] - auc["final_monotono"] < config.RUIDO_AUC else "final"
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
        curva(final).to_csv(config.REPORTS_05 / "curva.csv", index=False)
        importancia(final, X_va).to_csv(config.REPORTS_05 / "importancia.csv", index=False)

        print(f"tentativa {escolhida} | adotado: {adotado} | AUC validação {auc[adotado]:.4f} (baseline {auc_base:.4f})")
