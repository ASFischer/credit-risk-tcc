import numpy as np
import pandas as pd
import pytest

from src.config import ID, PROCESSED, TARGET
from src.features import build_installments
from src.features.build import block_of


def test_parcelas_pagamentos_parciais_somados():
    df = pd.DataFrame({"id_cliente": [1, 1, 1], "id_aplicacao_anterior": [10, 10, 10], "numero_versao_parcela": [1, 1, 1],
                       "numero_parcela": [1, 1, 2], "dias_parcela": [-100, -100, -70],
                       "valor_parcela_esperado": [100., 100., 50.], "valor_pagamento_real": [60., 40., 25.],
                       "dias_entrada_pagamento": [-105, -90, -70]})
    f = build_installments.build(df).loc[1]
    assert f.par_qtd == 2  # 2 parcelas, não 3 linhas
    assert f.par_dias_atraso_max == 10  # último pagamento da parcela 1 veio 10 dias depois
    np.testing.assert_allclose([f.par_pct_pago_media, f.par_pct_pago_min, f.par_falta_pagar_soma], [0.75, 0.5, 25])


def test_block_of():
    assert block_of("bur_dpd_max") == "bureau" and block_of("car_meses") == "cartao" and block_of("score_externo_1") == "aplicacao"


@pytest.mark.skipif(not (PROCESSED / "features.parquet").exists(), reason="feature store não gerada")
def test_feature_store():
    f = pd.read_parquet(PROCESSED / "features.parquet")
    assert f[ID].is_unique and len(f) == 307_511
    split = pd.read_parquet(PROCESSED / "split_ids.parquet")
    assert set(split[ID]) == set(f[ID])
    # nenhuma feature é cópia do alvo
    corr = f.drop(columns=[ID]).select_dtypes("number").corrwith(f[TARGET]).drop(TARGET).abs()
    assert corr.max() < 0.5


def test_quasi_constants():
    from src.features.selection import quasi_constants
    X = pd.DataFrame({"a": [1] * 999 + [0], "b": [np.nan] * 1000, "c": list(range(1000))})
    assert quasi_constants(X) == ["a", "b"]
