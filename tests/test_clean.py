import numpy as np
import pandas as pd

from src.data.clean import SENTINEL, clean_anteriores, clean_aplicacao, clean_bureau, clean_bureau_mensal


def test_aplicacao_sentinela_xna_e_anos():
    df = pd.DataFrame({
        "genero": pd.Categorical(["F", "M", "XNA"]),
        "estado_civil": pd.Categorical(["Married", "Unknown", "Widow"]),
        "tipo_organizacao": pd.Categorical(["School", "XNA", "XNA"]),
        "dias_desde_nascimento": [-3652.5, -7305, -10957.5],
        "dias_desde_emprego_atual": [-365.25, SENTINEL, SENTINEL],
        "dias_desde_registro_cliente": [0, -1, -2], "dias_desde_publicacao_id": [0, -1, -2],
        "dias_desde_ultima_mudanca_telefone": [0, np.nan, -2],
        "media_area_comum": [1., 2., 3.], "moda_area_comum": [1., 2., 3.], "media_area_comum_medi": [1., 2., 3.],
        "moda_tipo_casa": pd.Categorical(["a", "b", "a"]),
    })
    out = clean_aplicacao(df)
    assert len(out) == 3
    assert out.genero.isna().tolist() == [False, False, True]
    assert out.estado_civil.isna().tolist() == [False, True, False]
    assert out.tipo_organizacao.tolist() == ["School", "XNA", "XNA"]  # XNA informativo fica
    assert out.flag_sem_vinculo_emprego.tolist() == [0, 1, 1]
    np.testing.assert_allclose(out.anos_emprego, [1, np.nan, np.nan])
    np.testing.assert_allclose(out.idade_anos, [10, 20, 30])
    assert {"media_area_comum", "moda_tipo_casa"} <= set(out) and not {"moda_area_comum", "media_area_comum_medi"} & set(out)
    assert not any(c.startswith("dias_") for c in out)


def test_bureau_impossiveis():
    df = pd.DataFrame({"dias_ate_fim_credito": [-42060, -10, 100], "dias_ate_data_final_real": [-41000, -5, np.nan],
                       "dias_desde_atualizacao_credito": [-41947, 372, -3], "valor_credito_limite": [-1., 0., 5.]})
    out = clean_bureau(df)
    assert out.dias_ate_fim_credito.isna().tolist() == [True, False, False]
    assert out.dias_desde_atualizacao_credito.isna().tolist() == [True, True, False]
    assert out.valor_credito_limite.isna().tolist() == [True, False, False]


def test_bureau_mensal_dpd():
    df = pd.DataFrame({"id_bureau": [1, 1, 1, 9], "mes_relativo": [0, -1, -2, 0],
                       "status_balance": pd.Categorical(["C", "X", "5", "0"])})
    out = clean_bureau_mensal(df, pd.Series([1]))
    assert len(out) == 3  # órfão id 9 removido
    np.testing.assert_allclose(out.dpd_faixa, [0, np.nan, 5])
    assert out.fechado.tolist() == [1, 0, 0]


def test_anteriores():
    df = pd.DataFrame({"flag_ultima_aplicacao_por_contrato": ["Y", "N", "Y"], "taxa_juros_primaria": np.nan,
                       "taxa_juros_privilegiada": np.nan, "valor_entrada": [-0.9, 1., 2.], "taxa_entrada": [0., 0., -1e-5],
                       **{c: [SENTINEL, 1, -5] for c in ["dias_ate_primeiro_saque", "dias_ate_primeira_parcela_vencida",
                          "dias_ultima_parcela_vencida_v1", "dias_ate_ultima_parcela_vencida", "dias_ate_termino"]}})
    out = clean_anteriores(df)
    assert len(out) == 2 and "taxa_juros_primaria" not in out
    assert out.dias_ate_termino.isna().tolist() == [True, False]
    assert out.valor_entrada.isna().tolist() == [True, False] and out.taxa_entrada.isna().tolist() == [False, True]
