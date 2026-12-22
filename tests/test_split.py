"""Testes de src/split.py com DataFrames inventados."""
import numpy as np  # contas
import pandas as pd  # tabelas

from src import config, split  # funções testadas


def _base(n=200):
    return pd.DataFrame({"id_cliente": range(n), config.ALVO: [1 if i % 10 == 0 else 0 for i in range(n)]})  # 10% de 1


def test_proporcoes_ids_e_taxa():
    base = _base()
    partes = split.dividir(base)  # treino, validação, teste
    assert [len(p) for p in partes] == [140, 30, 30]  # 70/15/15
    assert sorted(pd.concat(partes)["id_cliente"]) == list(range(200))  # ids disjuntos e completos
    assert all(p[config.ALVO].mean() == 0.1 for p in partes)  # mesma taxa do alvo (estratificada)


def test_categorias_fit_so_no_treino():
    treino = pd.DataFrame({"c": pd.Categorical(["a", "b", None])})
    teste = pd.DataFrame({"c": pd.Categorical(["z", "z", "a", None])})  # "z" é comum no teste, mas nunca vista no treino
    cats = split.ajustar_categorias(treino, ["c"])  # fit só no treino
    t, e = split.aplicar_categorias(treino, cats), split.aplicar_categorias(teste, cats)
    assert e["c"].tolist()[:3] == ["outros", "outros", "a"] and e["c"].isna().tolist()[3]  # "z" -> outros; nulo fica nulo
    assert t["c"].cat.categories.equals(e["c"].cat.categories)  # categorias iguais nas partes


def test_vizinhos_oof_e_mediana(monkeypatch):
    monkeypatch.setattr(config, "N_VIZINHOS", 3)  # base pequena
    rng = np.random.default_rng(0)
    treino = pd.DataFrame(rng.random((40, 4)), columns=split.VIZINHOS_COLS)
    treino[config.ALVO] = [1 if i % 4 == 0 else 0 for i in range(40)]
    outro = pd.DataFrame({c: [np.nan] for c in split.VIZINHOS_COLS})  # cliente sem scores
    fs = split.folds(treino)
    oof, (o,) = split.vizinhos_alvo(treino, [outro], fs)
    for tr, va in fs:  # recalcula cada fold só com as linhas de fora dele: o próprio fold nunca entra
        sem_fold = treino.copy()
        sem_fold.loc[sem_fold.index[va], config.ALVO] = 99  # se o fold vazasse, a média passaria de 1
        oof2, _ = split.vizinhos_alvo(sem_fold, [], [(tr, va)])
        assert np.allclose(oof[va], oof2[va]) and (oof[va] <= 1).all()
    mediana = treino[split.VIZINHOS_COLS].median()  # o sem-scores fica no ponto da mediana
    _, (m,) = split.vizinhos_alvo(treino, [mediana.to_frame().T], fs)
    assert o == m
