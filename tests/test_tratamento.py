"""Testes de src/tratamento.py com DataFrames inventados de 3 a 4 linhas."""
import pandas as pd  # tabelas
import pytest  # checa o assert de evento observado

from src import tratamento  # funções testadas


def test_limpar_sentinela_e_xna():
    df = pd.DataFrame({"dias_desde_emprego_atual": [-100, 365243, -5],  # 2ª linha: aposentado
                       "tipo_organizacao": ["Business", "XNA", "XAP"]})  # códigos de "não se aplica"
    limpo, contagem = tratamento.limpar(df, "aplicacao_treino")  # trata
    assert limpo["sem_emprego"].tolist() == [0, 1, 0]  # indicador criado antes de apagar o sentinela
    assert limpo["dias_desde_emprego_atual"].isna().tolist() == [False, True, False]  # 365243 -> nulo
    assert limpo["tipo_organizacao"].isna().sum() == 2 and limpo["tipo_organizacao"].dtype == "category"
    assert (contagem["sentinelas_para_nulo"], contagem["xna_xap_para_nulo"]) == (1, 2)


def test_remover_atualizacao_futura():
    bureau = pd.DataFrame({"id_bureau": [1, 2, 3], "dias_desde_atualizacao_credito": [-10, 5, -1]})  # 2 é futuro
    saldo = pd.DataFrame({"id_bureau": [1, 2, 2, 3]})  # 2 meses do crédito 2
    b, s, fora_b, fora_s = tratamento.remover_atualizacao_futura(bureau, saldo)  # trata
    assert b["id_bureau"].tolist() == [1, 3] and s["id_bureau"].tolist() == [1, 3] and (fora_b, fora_s) == (1, 2)


def test_checar_eventos():
    tratamento.checar_eventos(pd.DataFrame({"dias_ate_decisao": [-3, None]}), "t")  # passa: nada > 0
    with pytest.raises(AssertionError):  # para o pipeline
        tratamento.checar_eventos(pd.DataFrame({"dias_ate_decisao": [-3, 2]}), "t")
