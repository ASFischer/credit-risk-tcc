"""Etapa 2: tratamento aprovado na EDA (reports/01_eda.md). Sem imputação: o que é impossível ou sentinela vira NaN."""
import numpy as np
import pandas as pd

from src.config import INTERIM
from src.data.load import load

SENTINEL = 365243  # "não se aplica" (~1000 anos no futuro)
DIAS_SENTINELA_ANTERIORES = ["dias_ate_primeiro_saque", "dias_ate_primeira_parcela_vencida", "dias_ultima_parcela_vencida_v1",
                             "dias_ate_ultima_parcela_vencida", "dias_ate_termino"]
DIAS_PARA_ANOS = {"dias_desde_nascimento": "idade_anos", "dias_desde_emprego_atual": "anos_emprego",
                  "dias_desde_registro_cliente": "anos_registro", "dias_desde_publicacao_id": "anos_publicacao_id",
                  "dias_desde_ultima_mudanca_telefone": "anos_mudanca_telefone"}
# colunas de imóvel que só existem na versão MODE (as demais moda_* e todas as *_medi repetem as media_*)
MODA_MANTIDAS = ["moda_fundo_reparacao", "moda_tipo_casa", "moda_area_total", "moda_material_paredes", "moda_estado_emergencia"]
DPD_BUREAU = {"C": 0, "X": np.nan} | {str(i): i for i in range(6)}  # C = fechado, X = sem informação


def _nan_if(s: pd.Series, cond) -> pd.Series:
    return s.mask(cond).cat.remove_unused_categories() if s.dtype == "category" else s.mask(cond)


def clean_aplicacao(df: pd.DataFrame) -> pd.DataFrame:
    emp = df.dias_desde_emprego_atual
    df = df.assign(
        flag_sem_vinculo_emprego=(emp == SENTINEL).astype("int8"),  # == tipo_organizacao XNA (pensionistas)
        dias_desde_emprego_atual=emp.mask(emp == SENTINEL),
        genero=_nan_if(df.genero, df.genero == "XNA"),
        estado_civil=_nan_if(df.estado_civil, df.estado_civil == "Unknown"),
    )
    df = df.assign(**{anos: (-df[dias] / 365.25).astype("float32") for dias, anos in DIAS_PARA_ANOS.items()})
    drop = [c for c in df if c.endswith("_medi") or (c.startswith("moda_") and c not in MODA_MANTIDAS)]
    return df.drop(columns=[*DIAS_PARA_ANOS, *drop])


def clean_bureau(df: pd.DataFrame) -> pd.DataFrame:
    impossivel = {c: df[c] < -40_000 for c in ["dias_ate_fim_credito", "dias_ate_data_final_real", "dias_desde_atualizacao_credito"]}
    impossivel["dias_desde_atualizacao_credito"] |= df.dias_desde_atualizacao_credito > 0  # atualização no futuro
    impossivel["valor_credito_limite"] = df.valor_credito_limite < 0
    return df.assign(**{c: df[c].mask(m) for c, m in impossivel.items()})


def clean_bureau_mensal(df: pd.DataFrame, ids_bureau: pd.Series) -> pd.DataFrame:
    df = df[df.id_bureau.isin(ids_bureau)]  # órfãos não têm id_cliente: inutilizáveis
    st = df.status_balance.astype("object")
    return df.drop(columns="status_balance").assign(dpd_faixa=st.map(DPD_BUREAU).astype("float32"), fechado=(st == "C").astype("int8"))


def clean_anteriores(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df.flag_ultima_aplicacao_por_contrato == "Y"]  # versões antigas do mesmo pedido
    df = df.drop(columns=["flag_ultima_aplicacao_por_contrato", "taxa_juros_primaria", "taxa_juros_privilegiada"])
    df = df.assign(**{c: df[c].mask(df[c] == SENTINEL) for c in DIAS_SENTINELA_ANTERIORES})
    return df.assign(**{c: df[c].mask(df[c] < 0) for c in ["valor_entrada", "taxa_entrada"]})


def clean_cartao(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(**{c: df[c].mask(df[c] < 0) for c in df if c.startswith("valor_saques_")})


def main():
    def save(name, df):
        df.to_parquet(INTERIM / f"clean_{name}.parquet", index=False)
        print(f"{name}: {df.shape}")

    app = clean_aplicacao(load("aplicacao"))
    assert len(app) == 307_511 and app.id_cliente.is_unique
    save("aplicacao", app)
    bureau = clean_bureau(load("bureau"))
    save("bureau", bureau)
    save("bureau_mensal", clean_bureau_mensal(load("bureau_mensal"), bureau.id_bureau))
    save("anteriores", clean_anteriores(load("anteriores")))
    save("cartao", clean_cartao(load("cartao")))
    for name in ["pos_cash", "parcelas"]:  # sem alteração (pagamentos parciais são somados na etapa 3)
        save(name, load(name))


if __name__ == "__main__":
    main()
