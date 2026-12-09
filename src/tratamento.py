"""Limpeza da Etapa 2, uma tabela por vez: colunas que seguem, sentinela, XNA/XAP e linhas do bureau."""
import numpy as np  # nulo (np.nan)
import pandas as pd  # tabelas
import pyarrow.parquet as pq  # lê só o cabeçalho do Parquet

from src import config  # caminhos e listas decididas à mão


def colunas_mantidas(nome):
    """Colunas que seguem da Etapa 1: "manter" + VOLTAM − SAEM, mais ids e alvo, na ordem do Parquet."""
    todas = pq.read_schema(config.INTERIM / f"{nome}.parquet").names  # colunas que existem na tabela
    etapa1 = pd.read_csv(config.REPORTS / "colunas.csv").query("tabela == @nome")  # decisões da Etapa 1
    manter = set(etapa1.loc[etapa1["decisao"] == "manter", "coluna"]) | set(config.VOLTAM)  # o que segue
    fixas = config.IDS + [config.ALVO]  # ids e alvo sempre vão junto
    return [c for c in todas if c in fixas or (c in manter and c not in config.SAEM)]  # lista final


def limpar(df, nome):
    """Sentinela 365243 -> nulo (antes cria sem_emprego no treino); XNA/XAP -> nulo; texto -> category."""
    df = df.copy()  # não altera o DataFrame de quem chamou
    if nome == "aplicacao_treino":  # o sentinela no emprego quer dizer "não trabalha" (aposentado/desempregado)
        df["sem_emprego"] = (df["dias_desde_emprego_atual"] == config.SENTINELA).astype(int)  # 1 = sem emprego
    datas = [c for c in df.columns if c.startswith("dias_")]  # onde o sentinela pode aparecer
    e_sentinela = df[datas] == config.SENTINELA  # True onde há 365243
    df[datas] = df[datas].mask(e_sentinela)  # 365243 -> nulo
    texto = df.select_dtypes(exclude="number").columns  # categóricas (pandas 3 usa o tipo str)
    e_xna = df[texto].isin(["XNA", "XAP"])  # códigos de "não se aplica"
    df[texto] = df[texto].mask(e_xna).astype("category")  # -> nulo; category o LightGBM usa direto
    contagem = {"tabela": nome, "sentinelas_para_nulo": int(e_sentinela.sum().sum()),
                "xna_xap_para_nulo": int(e_xna.sum().sum()), "linhas_removidas": 0}  # vira o tratamento.csv
    return df, contagem  # tabela limpa + o que mudou


def remover_atualizacao_futura(bureau, saldo):
    """Tira os créditos do bureau atualizados depois do dia 0 (as 17 linhas) e os meses deles no saldo."""
    futuro = bureau["dias_desde_atualizacao_credito"] > 0  # atualização depois do dia 0 = vazamento
    ids = bureau.loc[futuro, "id_bureau"]  # créditos que saem
    saldo_fora = saldo["id_bureau"].isin(ids)  # meses desses créditos
    return bureau[~futuro], saldo[~saldo_fora], int(futuro.sum()), int(saldo_fora.sum())  # tabelas + contagens


def checar_eventos(df, nome):
    """Garante que nenhum evento observado tem valor > 0 depois do tratamento (o nome agregado não é checado depois)."""
    for col in config.EVENTOS_OBSERVADOS:  # lista feita à mão na Etapa 1
        if col in df:  # nem toda tabela tem todas
            assert not (df[col] > 0).any(), f"{nome}.{col} tem evento depois do dia 0"  # para o pipeline
