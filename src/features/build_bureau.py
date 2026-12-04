"""Features do bureau (+ histórico mensal), agregadas por cliente. Prefixo bur_."""
import numpy as np
import pandas as pd

PREFIX = "bur_"


def build(bureau: pd.DataFrame, mensal: pd.DataFrame) -> pd.DataFrame:
    m = mensal.assign(dpd_12m=mensal.dpd_faixa.where(mensal.mes_relativo >= -12), em_atraso=mensal.dpd_faixa > 0)
    m = m.groupby("id_bureau").agg(dpd_max=("dpd_faixa", "max"), dpd_media=("dpd_faixa", "mean"),
                                   dpd_max_12m=("dpd_12m", "max"), pct_meses_atraso=("em_atraso", "mean"),
                                   meses_hist=("mes_relativo", "size"))
    b = bureau.join(m, on="id_bureau")
    ativo = b.status_credito == "Active"
    b = b.assign(
        ativo=ativo, divida_ativa=b.valor_credito_divida.where(ativo), fim_ativo=b.dias_ate_fim_credito.where(ativo),
        cartao=b.tipo_credito == "Credit card", microcredito=b.tipo_credito == "Microloan",
        com_vencido=b.valor_credito_vencido > 0,
    )
    g = b.groupby("id_cliente").agg(
        qtd_creditos=("id_bureau", "size"), qtd_ativos=("ativo", "sum"), pct_ativos=("ativo", "mean"),
        qtd_cartao=("cartao", "sum"), qtd_microcredito=("microcredito", "sum"),
        dias_credito_recente=("dias_desde_credito", "max"), dias_credito_antigo=("dias_desde_credito", "min"),
        dias_credito_media=("dias_desde_credito", "mean"), dias_atualizacao_recente=("dias_desde_atualizacao_credito", "max"),
        fim_ativo_media=("fim_ativo", "mean"), fim_ativo_max=("fim_ativo", "max"),
        dias_vencido_max=("dias_vencido", "max"), pct_com_vencido=("com_vencido", "mean"),
        credito_total_soma=("valor_credito_total", "sum"), credito_total_media=("valor_credito_total", "mean"),
        divida_soma=("valor_credito_divida", "sum"), divida_ativa_soma=("divida_ativa", "sum"),
        limite_soma=("valor_credito_limite", "sum"), vencido_soma=("valor_credito_vencido", "sum"),
        max_vencido_hist=("valor_maximo_credito_vencido", "max"), prorrogados_soma=("qtd_creditos_prorrogados", "sum"),
        anuidade_soma=("valor_anuidade", "sum"),
        dpd_max=("dpd_max", "max"), dpd_media=("dpd_media", "mean"), dpd_max_12m=("dpd_max_12m", "max"),
        pct_meses_atraso=("pct_meses_atraso", "mean"), meses_hist_soma=("meses_hist", "sum"),
    )
    g["razao_divida_credito"] = g.divida_soma / g.credito_total_soma.replace(0, np.nan)
    g["razao_vencido_divida"] = g.vencido_soma / g.divida_soma.where(g.divida_soma > 0)
    g["razao_divida_limite"] = g.divida_soma / g.limite_soma.replace(0, np.nan)
    return g.add_prefix(PREFIX)
