"""Features das aplicações anteriores no Home Credit, por cliente. Prefixo ant_."""
import numpy as np
import pandas as pd

PREFIX = "ant_"


def build(prev: pd.DataFrame) -> pd.DataFrame:
    st = prev.status_contrato
    aprov = st == "Approved"
    p = prev.assign(
        aprovada=aprov, recusada=st == "Refused", cancelada=st == "Canceled",
        concedido_pedido=prev.valor_emprestimo / prev.valor_aplicacao.replace(0, np.nan),
        recusada_1a=(st == "Refused").where(prev.dias_ate_decisao >= -365),
        emprestimo_aprov=prev.valor_emprestimo.where(aprov), anuidade_aprov=prev.valor_anuidade.where(aprov),
        pagamentos_aprov=prev.qtd_pagamentos.where(aprov),
        em_aberto=prev.dias_ate_ultima_parcela_vencida > 0,  # última parcela no futuro = contrato ainda ativo
    )
    g = p.groupby("id_cliente").agg(
        qtd=("id_aplicacao_anterior", "size"), qtd_aprovadas=("aprovada", "sum"),
        taxa_recusa=("recusada", "mean"), taxa_cancelada=("cancelada", "mean"), taxa_recusa_1a=("recusada_1a", "mean"),
        aplicacao_media=("valor_aplicacao", "mean"), aplicacao_max=("valor_aplicacao", "max"),
        concedido_pedido_media=("concedido_pedido", "mean"), concedido_pedido_min=("concedido_pedido", "min"),
        emprestimo_aprov_soma=("emprestimo_aprov", "sum"), anuidade_aprov_media=("anuidade_aprov", "mean"),
        pagamentos_aprov_media=("pagamentos_aprov", "mean"), taxa_entrada_media=("taxa_entrada", "mean"),
        dias_decisao_recente=("dias_ate_decisao", "max"), dias_decisao_antiga=("dias_ate_decisao", "min"),
        qtd_em_aberto=("em_aberto", "sum"), dias_termino_max=("dias_ate_termino", "max"),
    )
    ultima = p.sort_values("dias_ate_decisao").groupby("id_cliente").tail(1).set_index("id_cliente")
    g["ultima_recusada"] = ultima.recusada.astype("int8")
    g["ultima_dias_decisao"] = ultima.dias_ate_decisao
    return g.add_prefix(PREFIX)
