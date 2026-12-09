"""Leitura dos dados: CSV -> Parquet filtrado em cadeia (só linhas ligadas a um cliente do treino)."""
import pandas as pd  # tabelas

from src import config  # caminhos e nomes das tabelas

# tabela filha -> (tabela pai já filtrada, chave usada no filtro)
FILTRO = {
    "bureau_credito": ("aplicacao_treino", "id_cliente"),
    "aplicacoes_anteriores": ("aplicacao_treino", "id_cliente"),
    "saldo_bureau_mensal": ("bureau_credito", "id_bureau"),
    "pagamentos": ("aplicacoes_anteriores", "id_aplicacao_anterior"),
    "pos": ("aplicacoes_anteriores", "id_aplicacao_anterior"),
    "cartao": ("aplicacoes_anteriores", "id_aplicacao_anterior"),
}


def ler_tabela(nome, colunas=None):
    """Lê o Parquet filtrado de uma tabela (opcionalmente só algumas colunas)."""
    return pd.read_parquet(config.INTERIM / f"{nome}.parquet", columns=colunas)  # leitura rápida


def converter_tudo():
    """Converte os 7 CSVs em Parquet, removendo linhas sem ligação com o treino; devolve o filtro.csv."""
    config.INTERIM.mkdir(parents=True, exist_ok=True)  # cria data/interim se não existir
    linhas = []  # uma linha do filtro.csv por tabela
    for nome, (arquivo, _) in config.TABELAS.items():  # ordem do dicionário = ordem da cadeia
        df = pd.read_csv(config.RAW / arquivo)  # lê o CSV original
        no_csv = len(df)  # linhas antes do filtro
        id_diferente = None  # só medido para pagamentos, pos e cartão
        if nome in FILTRO:  # o treino não é filtrado: ele define quem são os clientes
            pai, chave = FILTRO[nome]  # tabela pai e chave de ligação
            ids_pai = ler_tabela(pai, [chave])[chave]  # ids que sobraram no pai
            df = df[df[chave].isin(ids_pai)]  # mantém só filhos com pai
            if pai == "aplicacoes_anteriores":  # filhos que também trazem id_cliente
                dono = ler_tabela(pai, ["id_aplicacao_anterior", "id_cliente"])  # dono de cada contrato
                junto = df[["id_aplicacao_anterior", "id_cliente"]].merge(dono, on="id_aplicacao_anterior")  # cola o dono
                id_diferente = int((junto["id_cliente_x"] != junto["id_cliente_y"]).sum())  # dono divergente
        df.to_parquet(config.INTERIM / f"{nome}.parquet", index=False)  # salva o Parquet
        linhas.append({"tabela": nome, "linhas_csv": no_csv, "removidas": no_csv - len(df),
                       "linhas_parquet": len(df), "id_cliente_diferente_do_contrato": id_diferente})  # registra
        print(f"{nome}: {no_csv:,} -> {len(df):,}")  # acompanha no terminal
        del df  # libera memória antes da próxima tabela
    return pd.DataFrame(linhas)  # vira o filtro.csv
