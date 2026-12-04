"""Features do histórico de parcelas, por cliente. Prefixo par_."""
import numpy as np
import pandas as pd

PREFIX = "par_"


def build(parcelas: pd.DataFrame) -> pd.DataFrame:
    # pagamentos parciais da mesma parcela viram um só: soma do valor, data do último pagamento
    k = ["id_cliente", "id_aplicacao_anterior", "numero_versao_parcela", "numero_parcela"]
    p = parcelas.groupby(k, sort=False).agg(dias_parcela=("dias_parcela", "first"), esperado=("valor_parcela_esperado", "first"),
                                            pago=("valor_pagamento_real", "sum"), dias_pag=("dias_entrada_pagamento", "max")).reset_index()
    atraso = p.dias_pag - p.dias_parcela
    p = p.assign(
        dias_atraso=atraso.clip(lower=0), dias_antecipacao=(-atraso).clip(lower=0),
        atrasada=atraso > 0, atraso_30=atraso > 30,
        pct_pago=p.pago / p.esperado.replace(0, np.nan), falta_pagar=(p.esperado - p.pago).clip(lower=0),
    )
    rec = p.dias_parcela >= -365
    p = p.assign(dias_atraso_1a=p.dias_atraso.where(rec), atrasada_1a=p.atrasada.where(rec), pct_pago_1a=p.pct_pago.where(rec))
    g = p.groupby("id_cliente").agg(
        qtd=("numero_parcela", "size"), qtd_contratos=("id_aplicacao_anterior", "nunique"),
        dias_atraso_max=("dias_atraso", "max"), dias_atraso_media=("dias_atraso", "mean"),
        dias_antecipacao_media=("dias_antecipacao", "mean"), pct_atrasadas=("atrasada", "mean"),
        pct_atraso_30=("atraso_30", "mean"), pct_pago_media=("pct_pago", "mean"), pct_pago_min=("pct_pago", "min"),
        falta_pagar_soma=("falta_pagar", "sum"), esperado_media=("esperado", "mean"),
        dias_atraso_media_1a=("dias_atraso_1a", "mean"), pct_atrasadas_1a=("atrasada_1a", "mean"),
        pct_pago_media_1a=("pct_pago_1a", "mean"), dias_parcela_recente=("dias_parcela", "max"),
    )
    return g.add_prefix(PREFIX)
