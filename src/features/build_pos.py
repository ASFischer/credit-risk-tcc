"""Features do saldo mensal POS/Cash, por cliente. Prefixo pos_."""
import pandas as pd

PREFIX = "pos_"


def build(pos: pd.DataFrame) -> pd.DataFrame:
    p = pos.assign(em_atraso=pos.dias_atraso_principal > 0,
                   dpd_12m=pos.dias_atraso_principal.where(pos.mes_relativo >= -12))
    ult = p.sort_values("mes_relativo").groupby("id_aplicacao_anterior").tail(1)  # mês mais recente de cada contrato
    ult = ult.assign(ativo=ult.status_contrato == "Active", concluido=ult.status_contrato == "Completed")
    g = p.groupby("id_cliente").agg(
        qtd_contratos=("id_aplicacao_anterior", "nunique"), meses=("mes_relativo", "size"),
        dpd_max=("dias_atraso_principal", "max"), dpd_media=("dias_atraso_principal", "mean"),
        dpd_def_max=("dias_atraso_definido", "max"), dpd_def_media=("dias_atraso_definido", "mean"),
        pct_meses_atraso=("em_atraso", "mean"), dpd_max_12m=("dpd_12m", "max"),
        parcelas_media=("qtd_parcelas", "mean"),
    )
    u = ult.groupby("id_cliente").agg(qtd_ativos=("ativo", "sum"), qtd_concluidos=("concluido", "sum"),
                                      parcelas_futuras_soma=("qtd_parcelas_futuras", "sum"))
    return g.join(u).add_prefix(PREFIX)
