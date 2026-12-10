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


def espaco(trial):
    """Espaço de busca do Optuna (decisão 34): sorteia os 8 hiperparâmetros de uma tentativa."""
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
