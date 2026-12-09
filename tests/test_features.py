"""Testes de src/features.py com DataFrames inventados de 3 a 4 linhas."""
import numpy as np  # inf e nulo
import pandas as pd  # tabelas

from src import features  # funções testadas


def test_dividir_por_zero_vira_nulo():
    r = features.dividir(pd.Series([1.0, 0.0, -1.0]), pd.Series([0.0, 0.0, 2.0]))  # 1/0, 0/0, -1/2
    assert r.isna().tolist() == [True, True, False] and not np.isinf(r).any()


def test_agregar_pagamentos():
    pag = pd.DataFrame({
        "id_aplicacao_anterior": [1, 1, 1, 2],
        "numero_versao_parcela": [1, 1, 1, 1],
        "numero_parcela": [1, 1, 2, 1],  # contrato 1, parcela 1: 2 pagamentos parciais
        "dias_parcela": [-60, -60, -30, -10],
        "dias_entrada_pagamento": [-65, -50, -40, None],  # contrato 2: parcela sem pagamento
        "valor_parcela_esperado": [100.0, 100.0, 100.0, 50.0],
        "valor_pagamento_real": [40.0, 60.0, 100.0, None],
    })
    r = features.agregar_pagamentos(pag)  # 1 linha por contrato
    assert r.loc[1, "falta_pagar_pag_soma"] == 0  # 40 + 60 = 100 pagos na parcela 1
    assert r.loc[1, "atraso_parcela_pag_max"] == 10  # último pagamento (-50) − vencimento (-60)
    assert r.loc[1, "atraso_parcela_pag_media"] == 5  # parcela 2 paga antes: atraso 0, nunca negativo
    assert r.loc[1, "parcela_atrasada_pag_media"] == 0.5  # 1 de 2 parcelas atrasou
    assert np.isnan(r.loc[2, "atraso_parcela_pag_max"]) and r.loc[2, "falta_pagar_pag_soma"] == 50  # sem pagamento


def test_cliente_sem_historico_fica_nulo():
    treino = pd.DataFrame({"id_cliente": [1, 2], "tem_atraso": [0, 1]})  # cliente 2 sem bureau
    bureau = pd.DataFrame({"id_cliente": [1, 1], "id_bureau": [10, 11], "status_credito": ["Active", "Closed"],
                           "tipo_credito": ["Credit card", "Consumer credit"], "valor_credito_divida": [50.0, 0.0],
                           "valor_credito_total": [100.0, 0.0], "dias_vencido": [0, 3],
                           "valor_credito_vencido": [0.0, 0.0], "qtd_creditos_prorrogados": [0, 1],
                           "dias_desde_credito": [-100, -50], "dias_ate_fim_credito": [10.0, -20.0],
                           "dias_desde_atualizacao_credito": [-1, -5]})  # 2 créditos do cliente 1
    saldo = pd.DataFrame({"id_bureau": [10, 10], "mes_relativo": [-1, 0], "status_balance": ["0", "2"]})
    base = features.montar_base(treino, features.agregar_bureau(bureau, features.agregar_saldo_bureau(saldo)))
    assert base.loc[0, "id_bureau_bur_qtd"] == 2 and base.loc[0, "divida_credito_bur"] == 0.5
    assert base.loc[0, "status_atraso_sbm_pct_bur_media"] == 0.5  # crédito 11 sem saldo: média só do crédito 10
    assert base.loc[1].drop(["id_cliente", "tem_atraso"]).isna().all()  # cliente 2: tudo nulo
    origem, texto = features.descrever("dias_vencido_bur_max")  # descrição gerada pelo agregar
    assert origem == "bureau_credito" and "`dias_vencido`" in texto
