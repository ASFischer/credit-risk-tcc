"""Testes de src/avaliacao.py e src/modelo.py com DataFrames inventados."""
import numpy as np  # contas
import optuna  # tentativa com valores fixos
import pandas as pd  # tabelas

from src import avaliacao, config, modelo  # funções testadas

Y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])  # 20% de inadimplentes


def test_modelo_perfeito_e_aleatorio():
    perfeito = avaliacao.metricas(Y, Y * 0.9 + 0.05)  # nota os maus mais alto
    assert perfeito["auc"] == 1 and perfeito["ks"] == 1 and perfeito["gini"] == 1
    constante = avaliacao.metricas(Y, np.full(10, 0.2))  # não separa ninguém
    assert constante["auc"] == 0.5 and constante["ks"] == 0


def test_decis_soma_e_captura():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 1000)
    t = avaliacao.decis(y, rng.random(1000))
    assert t["n"].sum() == 1000 and len(t) == 10  # 10 faixas, nenhuma linha perdida
    assert t["pct_maus_acum"].iloc[0] == 1  # do decil 10 para baixo termina em 100%


def test_por_grupo_e_separar():
    df = pd.DataFrame({"id_cliente": range(10), config.ALVO: Y, "genero": list("MF") * 5, "estado_civil": "x", "f": range(10)})
    g = avaliacao.por_grupo(df, Y * 0.9, "genero")
    assert g["n"].sum() == 10 and (g["auc"] == 1).all()  # perfeito em cada grupo
    X, y = modelo.separar(df)
    assert list(X.columns) == ["f"] and y.equals(df[config.ALVO])  # tira id, alvo, genero e estado_civil


def test_espaco_de_busca():
    valores = {"num_leaves": 31, "min_child_samples": 100, "feature_fraction": 0.5, "bagging_fraction": 0.8,
               "lambda_l1": 0.1, "lambda_l2": 1.0, "cat_smooth": 10.0, "min_data_per_group": 100}  # tabela da decisão 34
    p = modelo.espaco(optuna.trial.FixedTrial(valores))  # falha se faltar um nome ou o valor sair da faixa
    assert p == {**valores, "bagging_freq": 1}
