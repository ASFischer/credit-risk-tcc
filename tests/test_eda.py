"""Um teste por função de src/eda.py com DataFrames inventados de 3 linhas."""
import pandas as pd  # tabelas

from src import eda  # funções testadas


def test_resumo():
    df = pd.DataFrame({"id_cliente": [1, 1, 2], "x": [1.0, None, 3.0]})  # 1 nulo em 6 células
    r = eda.resumo(df, "t")  # mede
    assert (r["linhas"], r["unicos_id_cliente"], r["pct_nulos"]) == (3, 2, 16.67)  # 3 linhas, 2 clientes


def test_unicidade():
    df = pd.DataFrame({"id_bureau": [1, 1, 2], "mes_relativo": [-1, -1, -1]})  # linha 2 repete a 1
    r = eda.unicidade(df, "t", ["id_bureau", "mes_relativo"])  # mede
    assert not r["chave_unica"] and r["linhas_chave_repetida"] == 1 and r["linhas_100pct_duplicadas"] == 1


def test_cobertura():
    pai, filho = pd.Series([1, 2, 3]), pd.Series([1, 1, 2])  # cliente 3 sem filho
    r = eda.cobertura(pai, filho, "p", "f", "id")  # mede
    assert (r["pct_pais_com_filho"], r["filhos_por_pai_max"], r["orfaos"]) == (66.67, 2, 0)


def test_periodos():
    df = pd.DataFrame({"dias_ate_primeiro_saque": [-10, 365243, 5], "dias_vencido": [0, 1, 2]})  # contagem fica fora
    r = eda.periodos(df, "t")  # mede
    assert len(r) == 1 and r[0]["qtd_365243"] == 1 and r[0]["qtd_maior_que_zero"] == 1 and r[0]["max"] == 5


def test_validar_colunas():
    df = pd.DataFrame({
        "id_cliente": [1, 2, 3],  # id: fica de fora
        "a": [1.0, 2.0, 3.0],  # fica
        "b": [2.0, 4.0, 6.0],  # |r|=1 com a, mesmos nulos: sai a segunda (b)
        "c": [7, 7, 7],  # constante
        "d": [None, None, None],  # 100% nulos: discutir (prevalece sobre constante)
        "dias_ate_primeiro_saque": [-1, 365243, -5],  # sentinela não é vazamento
        "dias_entrada_pagamento": [-1, 3, -2],  # evento depois do dia 0: vazamento
    })
    r = eda.validar_colunas(df, "t").set_index("coluna")  # mede
    assert "id_cliente" not in r.index
    assert r.loc["a", "decisao"] == "manter" and r.loc["b", "criterios"] == "redundante"
    assert r.loc["c", "decisao"] == "descartar" and r.loc["d", "criterios"] == "muitos_nulos"
    assert "vazamento" not in r.loc["dias_ate_primeiro_saque", "criterios"]
    assert r.loc["dias_entrada_pagamento", "decisao"] == "descartar"  # tabela "t" não tem principais
    principal = eda.validar_colunas(df, "pagamentos").set_index("coluna")  # aqui ela é principal
    assert principal.loc["dias_entrada_pagamento", "decisao"] == "discutir"


def test_datas_fora_da_redundancia():
    df = pd.DataFrame({
        "dias_parcela": [-30.0, -20.0, -10.0, -5.0],  # data
        "dias_desde_credito_bur_max": [-31.0, -21.0, -11.0, -6.0],  # data agregada: |r|=1, mas não sai
        "x": [1.0, 2.0, 3.0, 4.0],  # numérica comum
        "dias_vencido_bur_max": [2.0, 4.0, 6.0, 8.0],  # contagem de atraso: continua no critério
    })
    r = eda.validar_colunas(df, "t").set_index("coluna")  # mede
    assert (r.loc[["dias_parcela", "dias_desde_credito_bur_max"], "decisao"] == "manter").all()
    assert r.loc["dias_vencido_bur_max", "criterios"] == "redundante"  # |r|=1 com x
