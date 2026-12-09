"""Treino do LightGBM (Etapa 4): separa features e alvo e treina com early stopping na validação."""
import lightgbm as lgb  # modelo

from src import config  # colunas fora do modelo e alvo


def separar(df):
    """Devolve X (114 features, ordem fixa; categóricas como category) e y (alvo)."""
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
