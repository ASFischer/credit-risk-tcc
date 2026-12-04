"""Features do saldo mensal de cartão de crédito, por cliente. Prefixo car_."""
import numpy as np
import pandas as pd

PREFIX = "car_"


def build(card: pd.DataFrame) -> pd.DataFrame:
    rec = card.mes_relativo >= -12
    util = card.valor_saldo / card.limite_credito_atual.replace(0, np.nan)
    c = card.assign(
        utilizacao=util, utilizacao_12m=util.where(rec), dpd_12m=card.dias_atraso_principal.where(rec),
        em_atraso=card.dias_atraso_principal > 0,
        pag_minimo=card.valor_pagamento_total_mes / card.valor_pagamento_minimo.replace(0, np.nan),
    )
    g = c.groupby("id_cliente").agg(
        meses=("mes_relativo", "size"), utilizacao_media=("utilizacao", "mean"), utilizacao_max=("utilizacao", "max"),
        utilizacao_media_12m=("utilizacao_12m", "mean"), limite_media=("limite_credito_atual", "mean"),
        saldo_media=("valor_saldo", "mean"), saques_media=("valor_saques_mes", "mean"),
        saques_caixa_qtd_soma=("qtd_saques_caixa_mes", "sum"), pag_minimo_media=("pag_minimo", "mean"),
        dpd_max=("dias_atraso_principal", "max"), dpd_media=("dias_atraso_principal", "mean"),
        dpd_def_max=("dias_atraso_definido", "max"), pct_meses_atraso=("em_atraso", "mean"), dpd_max_12m=("dpd_12m", "max"),
    )
    return g.add_prefix(PREFIX)
