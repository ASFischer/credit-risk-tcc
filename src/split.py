"""Divisão treino/validação/teste e fixação das categorias pelo treino (Etapa 3)."""
import pandas as pd  # tabelas
from sklearn.model_selection import train_test_split  # divisão estratificada

from src import config  # semente, proporções e alvo


def dividir(base):
    """Divide em treino/validação/teste (70/15/15), aleatório e estratificado pelo alvo."""
    treino, resto = train_test_split(base, train_size=config.PROPORCOES[0], stratify=base[config.ALVO],
                                     random_state=config.SEMENTE)  # 70% / 30%
    validacao, teste = train_test_split(resto, train_size=0.5, stratify=resto[config.ALVO],
                                        random_state=config.SEMENTE)  # os 30% ao meio: 15% / 15%
    return treino, validacao, teste  # as três partes


def ajustar_categorias(treino, colunas):
    """Fit só no treino: todas as categorias vistas em cada coluna (sem corte por frequência)."""
    return {c: list(treino[c].dropna().unique()) for c in colunas}  # coluna -> categorias do treino


def aplicar_categorias(df, categorias):
    """Nunca vista no treino vira "outros"; nulo continua nulo; mesmo tipo category nas 3 partes."""
    df = df.copy()  # não altera o original
    for c, lista in categorias.items():  # uma linha por coluna
        # astype(object) é obrigatório: where com "outros" numa coluna category dá TypeError
        df[c] = pd.Categorical(df[c].astype(object).where(df[c].isin(lista) | df[c].isna(), "outros"),
                               categories=lista + ["outros"])  # categorias fixas pelo treino
    return df  # com as categóricas padronizadas
