"""Features da aplicação: colunas tratadas + razões de negócio + combinações de scores externos."""
import numpy as np
import pandas as pd


def _div(a, b):
    return a / b.replace(0, np.nan)


def build(app: pd.DataFrame) -> pd.DataFrame:
    df = app.set_index("id_cliente")
    ext = df[["score_externo_1", "score_externo_2", "score_externo_3"]]
    return df.assign(
        credito_renda=_div(df.valor_emprestimo, df.renda_total),
        anuidade_renda=_div(df.valor_anuidade, df.renda_total),
        credito_bens=_div(df.valor_emprestimo, df.preco_bens),
        prazo_implicito=_div(df.valor_emprestimo, df.valor_anuidade),
        renda_por_membro=_div(df.renda_total, df.qtd_membros_familia),
        emprego_idade=_div(df.anos_emprego, df.idade_anos),
        score_ext_media=ext.mean(axis=1), score_ext_min=ext.min(axis=1),
        score_ext_max=ext.max(axis=1), score_ext_std=ext.std(axis=1),
        score_ext_prod=ext.prod(axis=1, min_count=3),
        qtd_documentos=df.filter(like="flag_documento_").sum(axis=1),
    )
