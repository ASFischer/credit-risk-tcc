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

# =====================================================================
# PIPELINE DA ETAPA 3 (antes em src/pipeline_etapa_03.py)
# Rodar: .venv\Scripts\python -m src.split
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.split".
if __name__ == "__main__":
    config.REPORTS_03.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_03 se não existir
    base = pd.read_parquet(config.PROCESSED / "base_modelo.parquet")  # saída da Etapa 2
    fora = ["id_cliente", config.ALVO] + config.FORA_DO_MODELO  # não são features
    colunas = [c for c in base.columns if c not in fora and base[c].dtype == "category"]  # categóricas das features

    # 1) divide e fixa as categorias só com o treino
    partes = dict(zip(["treino", "validacao", "teste"], dividir(base)))  # 70/15/15
    categorias = ajustar_categorias(partes["treino"], colunas)  # fit só no treino
    nunca_vistas = {p: {c: int((~df[c].isin(categorias[c]) & df[c].notna()).sum()) for c in colunas}
                    for p, df in partes.items()}  # linhas que vão virar "outros", contadas antes de aplicar
    partes = {p: aplicar_categorias(df, categorias) for p, df in partes.items()}  # mesmo tipo nas 3 partes

    # 2) conferências
    assert sum(len(d) for d in partes.values()) == len(base)  # nenhuma linha perdida
    assert pd.concat([d["id_cliente"] for d in partes.values()]).is_unique  # ids disjuntos
    for p, d in partes.items():  # taxa do alvo a ±0,1 p.p. da base
        assert abs(d[config.ALVO].mean() - base[config.ALVO].mean()) < 0.001, p
    for c in colunas:  # categorias iguais nas 3 partes
        assert all(d[c].cat.categories.equals(partes["treino"][c].cat.categories) for d in partes.values()), c

    # 3) salva as partes e os relatórios
    for p, d in partes.items():  # um Parquet por parte
        d.to_parquet(config.PROCESSED / f"{p}.parquet", index=False)
    pd.DataFrame([{"parte": p, "linhas": len(d), "pct_base": len(d) / len(base), "inadimplentes": int(d[config.ALVO].sum()),
                   "taxa_alvo": d[config.ALVO].mean(),
                   **{f"pct_{g}": (d["genero"] == g).mean() for g in base["genero"].dropna().unique()}}
                  for p, d in partes.items()]).to_csv(config.REPORTS_03 / "divisao.csv", index=False)  # tamanho, alvo e gênero
    treino = partes["treino"]  # frequências medidas no treino
    linhas = [{"coluna": c, "categoria": cat, "pct_treino": (treino[c] == cat).mean(),
               "nunca_vistas_validacao": None, "nunca_vistas_teste": None}
              for c in colunas for cat in categorias[c]]  # uma linha por categoria do treino
    linhas += [{"coluna": c, "categoria": "(nunca vistas -> outros)", "pct_treino": None,
                "nunca_vistas_validacao": nunca_vistas["validacao"][c], "nunca_vistas_teste": nunca_vistas["teste"][c]}
               for c in colunas]  # uma linha por coluna com as contagens
    pd.DataFrame(linhas).to_csv(config.REPORTS_03 / "categorias.csv", index=False)  # fit documentado
    print({p: len(d) for p, d in partes.items()}, "| reports/etapa_03/")  # fim
