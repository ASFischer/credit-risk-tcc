"""Pipeline da Etapa 2: limpa, agrega por cliente, seleciona pelos critérios da Etapa 1 e salva a base do modelo."""
import pandas as pd  # tabelas

from src import config, eda, features, tratamento  # configurações, validação, agregação e limpeza
from src.dados import ler_tabela  # lê um Parquet filtrado

config.PROCESSED.mkdir(parents=True, exist_ok=True)  # cria data/processed se não existir
config.REPORTS_02.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_02 se não existir
contagens = []  # uma linha do tratamento.csv por tabela


def carregar(nome):
    """Lê só as colunas que seguem, limpa, confere os eventos observados e guarda as contagens."""
    df, contagem = tratamento.limpar(ler_tabela(nome, tratamento.colunas_mantidas(nome)), nome)  # lê + limpa
    contagens.append(contagem)  # sentinelas e XNA/XAP trocados
    print(f"limpa: {nome} {df.shape}")  # acompanha no terminal
    return df  # tabela limpa


# 1) treino: razões do dia 0
treino = features.features_treino(carregar("aplicacao_treino"))  # 1 linha por cliente
tratamento.checar_eventos(treino, "aplicacao_treino")  # nenhum evento depois do dia 0

# 2) bureau: tira as 17 linhas atualizadas depois do dia 0 e agrega mês -> crédito -> cliente
bureau, saldo = carregar("bureau_credito"), carregar("saldo_bureau_mensal")  # as duas tabelas do bureau
bureau, saldo, fora_b, fora_s = tratamento.remover_atualizacao_futura(bureau, saldo)  # tira o vazamento
contagens[-2]["linhas_removidas"], contagens[-1]["linhas_removidas"] = fora_b, fora_s  # registra
tratamento.checar_eventos(bureau, "bureau_credito"); tratamento.checar_eventos(saldo, "saldo_bureau_mensal")
bureau_cli = features.agregar_bureau(bureau, features.agregar_saldo_bureau(saldo))  # 1 linha por cliente
del bureau, saldo  # libera memória

# 3) netos de aplicacoes_anteriores: uma tabela por vez, cada uma vira 1 linha por contrato
por_contrato = []  # agregados de pagamentos, pos e cartão
for nome, agregar in [("pagamentos", features.agregar_pagamentos), ("pos", features.agregar_pos),
                      ("cartao", features.agregar_cartao)]:  # tabela -> função de agregação
    df = carregar(nome)  # tabela limpa
    tratamento.checar_eventos(df, nome)  # nenhum evento depois do dia 0
    por_contrato.append(agregar(df))  # 1 linha por contrato
    del df  # libera memória

# 4) anteriores: contrato -> cliente, junto com os agregados dos netos
anteriores = carregar("aplicacoes_anteriores")  # pedidos anteriores
tratamento.checar_eventos(anteriores, "aplicacoes_anteriores")  # nenhum evento depois do dia 0
anteriores_cli = features.agregar_anteriores(anteriores, por_contrato)  # 1 linha por cliente
del anteriores, por_contrato  # libera memória

# 5) base por cliente e seleção pelos mesmos critérios da Etapa 1 (sem olhar o alvo)
base = features.montar_base(treino, bureau_cli, anteriores_cli)  # treino + histórico
validacao = eda.validar_colunas(base.drop(columns=config.FORA_DO_MODELO), "base_modelo")  # mede e decide
# features sem uso achadas no baseline da Etapa 4 (decisão 36): saem aqui, e o motivo fica em features.csv
sem_uso = validacao["coluna"].isin(config.REMOVIDAS_ETAPA_04)
assert sem_uso.sum() == len(config.REMOVIDAS_ETAPA_04)  # todas existem na base
validacao.loc[sem_uso, "decisao"] = "descartar"
validacao.loc[sem_uso, "motivo"] = validacao.loc[sem_uso, "coluna"].map(config.REMOVIDAS_ETAPA_04)
origem = validacao["coluna"].map(features.descrever)  # (tabela de origem, como é calculada)
validacao.insert(2, "origem", origem.str[0]); validacao.insert(3, "como_calculada", origem.str[1])  # ao lado do nome
escolhidas = validacao.loc[validacao["decisao"] == "manter", "coluna"].tolist()  # "discutir" fica fora até o usuário decidir

# 6) destino de cada coluna original (base das tabelas "saíram" e "ficaram" do RELATORIO)
etapa1 = pd.read_csv(config.REPORTS / "colunas.csv")  # todas as colunas originais e a decisão da Etapa 1
decisao_base = validacao.set_index("coluna")  # decisão de cada feature na base agregada
destinos = []  # uma linha por coluna original
for _, linha in etapa1.iterrows():  # percorre as colunas originais
    tab, col = linha["tabela"], linha["coluna"]  # tabela e coluna
    derivadas = [f for f, o, t in zip(validacao["coluna"], validacao["origem"], validacao["como_calculada"])
                 if o == tab and (f == col or f"`{col}`" in t)]  # features que vêm desta coluna
    ficaram = [f for f in derivadas if f in escolhidas]  # as que passaram na base agregada
    if tab == "aplicacao_treino" and col in config.FORA_DO_MODELO:  # atributo sensível
        destino, motivo = "fora do modelo", "atributo sensível: guardado só para a checagem de justiça"
    elif col in config.SAEM:  # decisão do usuário
        destino, motivo = "saiu", config.SAEM[col]
    elif linha["decisao"] != "manter" and col not in config.VOLTAM:  # caiu na Etapa 1 e não voltou
        destino, motivo = "saiu", f"Etapa 1 ({linha['criterios']}): {linha['motivo']}"
    elif not derivadas:  # seguiu, mas nenhuma feature usa
        destino, motivo = "saiu", "não agregada nesta etapa"
    elif not ficaram:  # todas as features dela caíram nos critérios
        destino, motivo = "saiu", "critério na base agregada: " + "; ".join(
            f"{f} ({decisao_base.loc[f, 'motivo']})" for f in derivadas)
    else:  # pelo menos uma feature ficou
        destino = "feature direta" if col in ficaram else "usada na agregação"
        motivo = "passou nos critérios na base agregada" if col in ficaram else "vira: " + ", ".join(ficaram)
        motivo += " (voltou por decisão do usuário)" if col in config.VOLTAM else ""  # VOLTAM em destaque
    destinos.append({"tabela": tab, "coluna": col, "decisao_etapa_01": linha["decisao"],
                     "destino": destino, "motivo": motivo})  # registra

# 7) salva
fixas = ["id_cliente", config.ALVO] + config.FORA_DO_MODELO  # id, alvo e colunas de justiça
base[fixas + escolhidas].to_parquet(config.PROCESSED / "base_modelo.parquet", index=False)  # base do modelo
validacao.to_csv(config.REPORTS_02 / "features.csv", index=False)  # 1 linha por feature
pd.DataFrame(destinos).to_csv(config.REPORTS_02 / "colunas_origem.csv", index=False)  # 1 linha por coluna original
pd.DataFrame(contagens).to_csv(config.REPORTS_02 / "tratamento.csv", index=False)  # o que o tratamento mudou
print(f"pronto: base_modelo {len(base):,} linhas x {len(escolhidas)} features; reports/etapa_02/")  # fim
