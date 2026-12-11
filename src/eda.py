"""Funções de entendimento dos dados da Etapa 1 (uma tabela por vez, sem modelar nada)."""
import pandas as pd  # tabelas

from src import config  # listas de colunas decididas à mão


def resumo(df, nome):
    """Linhas, colunas, % de células nulas e nº de ids únicos de uma tabela."""
    linha = {"tabela": nome, "linhas": len(df), "colunas": df.shape[1],
             "pct_nulos": round(df.isna().mean().mean() * 100, 2)}  # média dos nulos de todas as células
    for id_ in config.IDS:  # cada id que existir na tabela
        if id_ in df:  # nem toda tabela tem todos os ids
            linha[f"unicos_{id_}"] = df[id_].nunique()  # quantos valores diferentes
    return linha  # vira uma linha do resumo.csv


def unicidade(df, nome, chave):
    """A chave declarada é única? Quantas linhas repetem a chave e quantas são cópias inteiras?"""
    repete_chave = int(df.duplicated(subset=chave).sum())  # linhas com chave repetida
    return {"tabela": nome, "chave": "+".join(chave), "chave_unica": repete_chave == 0,
            "linhas_chave_repetida": repete_chave,
            "linhas_100pct_duplicadas": int(df.duplicated().sum())}  # cópias idênticas


def cobertura(ids_pai, ids_filho, pai, filho, chave):
    """% de pais com pelo menos um filho, filhos por pai e órfãos (filhos sem pai)."""
    por_pai = ids_filho.value_counts()  # quantos filhos cada pai tem
    return {"pai": pai, "filho": filho, "chave": chave,
            "pct_pais_com_filho": round(ids_pai.isin(por_pai.index).mean() * 100, 2),  # cobertura
            "filhos_por_pai_media": round(por_pai.mean(), 2),  # entre os que têm filho
            "filhos_por_pai_mediana": por_pai.median(),  # metade tem até isso
            "filhos_por_pai_max": int(por_pai.max()),  # o maior
            "orfaos": int((~ids_filho.isin(ids_pai)).sum())}  # deve ser 0 depois do filtro


def periodos(df, nome):
    """Mínimo, mediana e máximo de cada coluna de tempo, sentinelas e valores > 0."""
    linhas = []  # uma linha por coluna de tempo
    for col in df.columns:  # percorre as colunas da tabela
        if not (col.startswith("dias_") or col == "mes_relativo") or col in config.DIAS_CONTAGEM:
            continue  # só datas relativas ao dia 0
        s = df[col]  # a coluna
        sem_sentinela = s[s != config.SENTINELA]  # tira o código 365243 para as estatísticas
        linhas.append({"tabela": nome, "coluna": col,
                       "tipo": "observado" if col in config.EVENTOS_OBSERVADOS else "previsto",
                       "min": sem_sentinela.min(), "mediana": sem_sentinela.median(),
                       "max": sem_sentinela.max(),  # já sem o sentinela
                       "qtd_365243": int((s == config.SENTINELA).sum()),  # contagem do sentinela
                       "qtd_maior_que_zero": int((sem_sentinela > 0).sum())})  # depois do dia 0
    return linhas  # vira linhas do periodos.csv


def validar_colunas(df, nome):
    """Uma linha por coluna com as medidas e a decisão manter/descartar/discutir."""
    cols = [c for c in df.columns if c not in config.IDS + [config.ALVO]]  # ids e alvo não entram
    numericas = df[cols].select_dtypes("number").columns.tolist()  # colunas numéricas
    nulos = df[cols].isna().mean()  # fração de nulos por coluna
    datas = [c for c in numericas if c.startswith("dias_")]  # onde o sentinela aparece
    sem_sentinela = df[numericas].copy()  # cópia para não alterar o df original
    sem_sentinela[datas] = sem_sentinela[datas].mask(sem_sentinela[datas] == config.SENTINELA)  # 365243 -> nulo
    corr = sem_sentinela.corr().abs()  # |r| de Pearson entre numéricas (sentinela inflaria o r)
    # datas relativas ao dia 0 se correlacionam por medirem "há quanto tempo"; a informação está na diferença
    candidatas = [c for c in numericas if c not in datas or c.startswith(tuple(config.DIAS_CONTAGEM))]
    redundante = {}  # coluna descartada -> (parceira, |r|)
    for i, a in enumerate(candidatas):  # cada par (a, b) uma vez, na ordem do CSV (datas ficam fora)
        for b in candidatas[i + 1:]:  # b vem depois de a
            if corr.loc[a, b] > 0.95:  # par redundante
                perde = b if nulos[b] >= nulos[a] else a  # mais nulos sai; empate: a segunda (b)
                redundante[perde] = (a if perde == b else b, corr.loc[a, b])  # guarda a parceira
    principais = config.COLUNAS_PRINCIPAIS.get(nome, [])  # colunas protegidas desta tabela
    linhas = []  # uma linha por coluna
    for col in cols:  # mede e decide coluna a coluna
        s = df[col]  # a coluna
        pct_moda = s.value_counts(dropna=False, normalize=True).iloc[0]  # nulo conta como valor
        outras = corr[col].drop(col).dropna() if col in numericas else pd.Series()  # |r| com as demais
        parceira, r = (outras.idxmax(), outras.max()) if len(outras) else (None, None)  # a mais correlacionada
        # sentinela 365243 = "data não existe", não é um evento depois do dia 0
        positivos = int(((s > 0) & (s != config.SENTINELA)).sum()) if col in config.EVENTOS_OBSERVADOS else 0
        criterios, motivos = [], []  # o que a coluna violou e por quê
        if positivos:  # evento observado depois do dia 0
            criterios.append("vazamento"); motivos.append(f"{positivos} valores > 0 (evento depois do dia 0)")
        if nulos[col] > 0.90:  # muitos nulos
            criterios.append("muitos_nulos"); motivos.append(f"{nulos[col]:.1%} nulos")
        elif pct_moda >= 0.99:  # quase constante (muitos nulos prevalece)
            criterios.append("quase_constante"); motivos.append(f"valor mais frequente em {pct_moda:.2%}")
        if col in redundante:  # correlação alta com outra coluna
            criterios.append("redundante"); motivos.append(f"|r|={redundante[col][1]:.3f} com {redundante[col][0]}")
        descarta = set(criterios) & {"vazamento", "quase_constante", "redundante"}  # critérios que tiram
        if col in principais and criterios:  # principal nunca sai automaticamente
            decisao = "discutir"
        elif descarta:  # caiu em critério de descarte
            decisao = "descartar"
        elif criterios:  # só muitos nulos
            decisao = "discutir"
        else:  # passou em tudo
            decisao = "manter"
        linhas.append({"tabela": nome, "coluna": col, "tipo": "numerica" if col in numericas else "categorica",
                       "principal": col in principais, "pct_nulos": round(nulos[col] * 100, 2),
                       "pct_moda": round(pct_moda * 100, 2), "mais_correlacionada": parceira,
                       "r_abs": None if r is None else round(r, 3), "criterios": "+".join(criterios),
                       "decisao": decisao, "motivo": "; ".join(motivos)})  # registra
    return pd.DataFrame(linhas)  # vira parte do colunas.csv

# =====================================================================
# PIPELINE DA ETAPA 1 (antes em src/pipeline_etapa_01.py)
# Rodar: .venv\Scripts\python -m src.eda
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.eda".
if __name__ == "__main__":
    from src.dados import converter_tudo, ler_tabela  # leitura dos dados (import só do pipeline)

    config.REPORTS.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_01 se não existir
    converter_tudo().to_csv(config.REPORTS / "filtro.csv", index=False)  # CSV -> Parquet filtrado

    resumos, unicidades, tempos, colunas = [], [], [], []  # acumuladores, uma tabela por vez
    for nome, (_, chave) in config.TABELAS.items():  # percorre as 7 tabelas
        df = ler_tabela(nome)  # carrega só esta tabela
        resumos.append(resumo(df, nome))  # tamanho e nulos
        unicidades.append(unicidade(df, nome, chave))  # chave declarada é única?
        tempos += periodos(df, nome)  # colunas de tempo
        colunas.append(validar_colunas(df, nome))  # manter/descartar/discutir
        print(f"analisada: {nome}")  # acompanha no terminal
        del df  # libera memória

    chaves = [cobertura(ler_tabela(pai, [chave])[chave], ler_tabela(filho, [chave])[chave], pai, filho, chave)
              for pai, filho, chave in config.LIGACOES]  # lê só a coluna de chave de cada lado

    pd.DataFrame(resumos).to_csv(config.REPORTS / "resumo.csv", index=False)  # salva as saídas
    pd.DataFrame(unicidades).to_csv(config.REPORTS / "unicidade.csv", index=False)
    pd.DataFrame(chaves).to_csv(config.REPORTS / "chaves.csv", index=False)
    pd.DataFrame(tempos).to_csv(config.REPORTS / "periodos.csv", index=False)
    pd.concat(colunas).to_csv(config.REPORTS / "colunas.csv", index=False)
    print("pronto: reports/etapa_01/")  # fim
