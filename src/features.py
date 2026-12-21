"""Features da Etapa 2: razões do treino e agregação neto -> filho -> cliente.

Padrão de nome: <coluna>_<tabela>_<estatística> (ex.: dias_vencido_bur_max). Datas continuam começando
com "dias_" e por isso ficam fora do critério de redundância do eda.validar_colunas.
"""
import numpy as np  # inf e nulo
import pandas as pd  # tabelas

# sigla usada no nome da feature -> tabela de origem
SIGLAS = {"bur": "bureau_credito", "sbm": "saldo_bureau_mensal", "ant": "aplicacoes_anteriores",
          "pag": "pagamentos", "pos": "pos", "car": "cartao",
          # features novas (PLANO_MELHORIA_MODELO): janelas de parcelas, últimos N pedidos, bureau ativo/recente
          **{f"pag{d}": "pagamentos" for d in (90, 180, 365, 1000)},
          **{f"ant{n}": "aplicacoes_anteriores" for n in (3, 5)}, "bat": "bureau_credito", "b365": "bureau_credito"}

# estatística no nome -> (função do pandas, texto da descrição)
ESTATISTICAS = {"media": ("mean", "média"), "max": ("max", "máximo"), "soma": ("sum", "soma"),
                "qtd": ("size", "nº de linhas"), "pct": ("mean", "% de linhas com"),
                "recente": ("last", "valor do mês mais recente")}

# colunas calculadas linha a linha -> como são calculadas (as originais vão entre crases)
DERIVADAS = {
    "credito_renda": "`valor_emprestimo` ÷ `renda_total`",
    "anuidade_renda": "`valor_anuidade` ÷ `renda_total`",
    "anuidade_credito": "`valor_anuidade` ÷ `valor_emprestimo` (prazo implícito)",
    "renda_por_pessoa": "`renda_total` ÷ `qtd_membros_familia`",
    "emprego_idade": "`dias_desde_emprego_atual` ÷ `dias_desde_nascimento`",
    "sem_emprego": "1 se `dias_desde_emprego_atual` = 365243 (aposentado/desempregado)",
    "atraso_parcela": "max(`dias_entrada_pagamento` − `dias_parcela`, 0), com os pagamentos somados por parcela "
                      "(`id_aplicacao_anterior` + `numero_versao_parcela` + `numero_parcela`)",
    "falta_pagar": "`valor_parcela_esperado` − soma de `valor_pagamento_real` da parcela",
    "parcela_atrasada": "1 se atraso_parcela > 0 (`dias_entrada_pagamento` depois de `dias_parcela`)",
    "mes_atrasado": "1 se `dias_atraso_principal` > 0 no mês",
    "utilizacao": "`valor_saldo` ÷ `limite_credito_atual`",
    "pago_minimo": "`valor_pagamento_total_mes` ÷ `valor_pagamento_minimo`",
    "status_atraso": "1 se `status_balance` entre 1 e 5 (algum atraso no mês)",
    "pior_status": "`status_balance` como número (C = 0, X = nulo)",
    "ativo": "1 se `status_credito` = Active",
    "cartao": "1 se `tipo_credito` = Credit card",
    "consumo": "1 se `tipo_credito` = Consumer credit",
    "duracao_contrato": "`dias_ate_termino` − `dias_ate_primeira_parcela_vencida`",
    "termino_vs_previsto": "`dias_ate_ultima_parcela_vencida` − `dias_ultima_parcela_vencida_v1`",
    "aprovado": "1 se `status_contrato` = Approved",
    "recusado": "1 se `status_contrato` = Refused",
    "ultima_por_contrato": "1 se `flag_ultima_aplicacao_por_contrato` = Y",
    # features novas (PLANO_MELHORIA_MODELO)
    "credito_bens": "`valor_emprestimo` ÷ `preco_bens` (quanto do bem é financiado)",
    "entrada_bens": "`preco_bens` − `valor_emprestimo` (entrada paga pelo cliente)",
    "score_ext_media": "média de `score_externo_1..3` (ignora nulos)",
    "score_ext_min": "mínimo de `score_externo_1..3` (ignora nulos)",
    "score_ext_produto": "`score_externo_1` × `score_externo_2` × `score_externo_3` (nulo se faltar algum)",
    "credito_score3": "credito_renda (`valor_emprestimo` ÷ `renda_total`) ÷ `score_externo_3`",
    "recebeu_vs_pediu": "`valor_emprestimo` ÷ `valor_aplicacao` (crédito recebido sobre o pedido)",
    "taxa_juros": "(`valor_anuidade` × `qtd_pagamentos` ÷ `valor_emprestimo` − 1) ÷ (`qtd_pagamentos` ÷ 12): "
                  "taxa anual aproximada (juros simples, ignora a amortização)",
    "esperado": "`valor_parcela_esperado` da parcela",
    "anuidade_maior_parcela": "`valor_anuidade` ÷ maior `valor_parcela_esperado` dos contratos anteriores do cliente",
}

DESCRICOES = {}  # feature agregada -> (tabela de origem, como é calculada); preenchido por agregar()
GRUPOS = {}  # feature nova -> grupo da ablação (config.ORDEM_GRUPOS); quem não está aqui é do grupo "base"
REGRAS_PAG = [("atraso_parcela", "media"), ("atraso_parcela", "max"),
              ("parcela_atrasada", "media"), ("falta_pagar", "soma")]  # o que medir por contrato nos pagamentos


def marcar(features, grupo):
    """Registra o grupo da ablação de cada feature nova (vai para a coluna grupo do features.csv)."""
    GRUPOS.update(dict.fromkeys(features, grupo))


def dividir(a, b):
    """a ÷ b com divisão por zero -> nulo (inf quebraria o corr() do validar_colunas)."""
    return (a / b).replace([np.inf, -np.inf], np.nan)  # 0 ÷ 0 já dá nulo


def agregar(df, chave, regras, sigla, nivel):
    """groupby(chave).agg() com nomes <coluna>_<sigla>_<estatística>; registra a descrição de cada feature."""
    saida = {}  # nome da feature -> (coluna, função do pandas)
    for col, est in regras:  # cada par (coluna, estatística)
        nome = f"{col}_{sigla}_{est}"  # padrão de nome
        funcao, texto = ESTATISTICAS[est]  # o que calcular e como descrever
        saida[nome] = (col, funcao)  # para o agg nomeado do pandas
        if col in DESCRICOES:  # agregado de um agregado: herda a origem e aninha a descrição
            origem, interna = DESCRICOES[col]  # ex.: máximo por contrato do atraso
            DESCRICOES[nome] = (origem, f"{texto} por {nivel} de [{interna}]")
        else:  # coluna original ou derivada linha a linha
            extra = f" (`{col}` = {DERIVADAS[col]})" if col in DERIVADAS else ""  # explica a derivada
            DESCRICOES[nome] = (SIGLAS[sigla], f"{texto} `{col}` por {nivel}{extra}")
    return df.groupby(chave).agg(**saida)  # uma linha por valor da chave


def features_treino(treino):
    """Razões do dia 0 no treino (sem_emprego já vem do tratamento.limpar)."""
    t = treino.copy()  # não altera o DataFrame de quem chamou
    t["credito_renda"] = dividir(t["valor_emprestimo"], t["renda_total"])  # comprometimento com o crédito
    t["anuidade_renda"] = dividir(t["valor_anuidade"], t["renda_total"])  # comprometimento anual da renda
    t["anuidade_credito"] = dividir(t["valor_anuidade"], t["valor_emprestimo"])  # 1 ÷ prazo aproximado
    t["renda_por_pessoa"] = dividir(t["renda_total"], t["qtd_membros_familia"])  # renda dividida pela família
    t["emprego_idade"] = dividir(t["dias_desde_emprego_atual"], t["dias_desde_nascimento"])  # fração da vida empregado
    # grupo "dia0" (PLANO_MELHORIA_MODELO): bem financiado e combinações dos scores externos
    scores = t[["score_externo_1", "score_externo_2", "score_externo_3"]]
    t["credito_bens"] = dividir(t["valor_emprestimo"], t["preco_bens"])  # fração do bem financiada
    t["entrada_bens"] = t["preco_bens"] - t["valor_emprestimo"]  # entrada paga pelo cliente
    t["score_ext_media"], t["score_ext_min"] = scores.mean(axis=1), scores.min(axis=1)  # ignoram nulos
    t["score_ext_produto"] = scores.prod(axis=1, skipna=False)  # nulo se faltar algum score
    t["credito_score3"] = dividir(t["credito_renda"], t["score_externo_3"])  # comprometimento ÷ score
    marcar(["credito_bens", "entrada_bens", "score_ext_media", "score_ext_min", "score_ext_produto",
            "credito_score3"], "dia0")
    return t  # treino + 11 razões


def agregar_pagamentos(pag, janela=None, regras=REGRAS_PAG):
    """Pagamento -> parcela -> contrato: atraso e saldo devedor de cada contrato anterior.

    janela: só as parcelas com vencimento (`dias_parcela`) nos últimos `janela` dias; o nome ganha a sigla pag<janela>.
    """
    parcela = pag.groupby(["id_aplicacao_anterior", "numero_versao_parcela", "numero_parcela"]).agg(
        pago=("valor_pagamento_real", "sum"),  # pagamentos parciais somados (vazio dá 0)
        entrada=("dias_entrada_pagamento", "max"),  # data do último pagamento (vazio dá nulo)
        esperado=("valor_parcela_esperado", "max"),  # valor da parcela
        vencimento=("dias_parcela", "max"),  # data prevista da parcela
    ).reset_index()  # 1 linha = 1 parcela
    parcela["atraso_parcela"] = (parcela["entrada"] - parcela["vencimento"]).clip(lower=0)  # antecipado conta 0
    parcela["falta_pagar"] = parcela["esperado"] - parcela["pago"]  # sem pagamento: falta tudo
    parcela["parcela_atrasada"] = (parcela["atraso_parcela"] > 0).astype(float).where(parcela["atraso_parcela"].notna())  # nulo se não pagou
    sigla, nivel = "pag", "contrato"  # histórico inteiro
    if janela:  # parcelas recentes: vencimento a no máximo `janela` dias antes do dia 0
        parcela = parcela[parcela["vencimento"] >= -janela]
        sigla, nivel = f"pag{janela}", f"contrato (vencimento nos últimos {janela} dias)"
    return agregar(parcela, "id_aplicacao_anterior", regras, sigla, nivel)  # 1 linha por contrato


def agregar_pos(pos):
    """Mês -> contrato no POS/cash: atrasos, parcelas que faltam no mês mais recente e nº de meses."""
    pos = pos.sort_values("mes_relativo")  # "last" pega o mês mais recente
    pos["mes_atrasado"] = (pos["dias_atraso_principal"] > 0).astype(float)  # mês com atraso
    regras = [("dias_atraso_principal", "max"), ("dias_atraso_definido", "max"), ("mes_atrasado", "pct"),
              ("qtd_parcelas_futuras", "recente"), ("mes_relativo", "qtd")]  # o que medir por contrato
    return agregar(pos, "id_aplicacao_anterior", regras, "pos", "contrato")  # 1 linha por contrato


def agregar_cartao(car):
    """Mês -> contrato no cartão: utilização, atraso, saques e quanto paga do mínimo."""
    car = car.copy()  # não altera o DataFrame de quem chamou
    car["utilizacao"] = dividir(car["valor_saldo"], car["limite_credito_atual"])  # limite 0 -> nulo
    car["pago_minimo"] = dividir(car["valor_pagamento_total_mes"], car["valor_pagamento_minimo"])  # mínimo 0 -> nulo
    regras = [("utilizacao", "media"), ("dias_atraso_principal", "max"), ("valor_saques_mes", "media"),
              ("pago_minimo", "media"), ("qtd_parcelas_vencidas_acumulada", "max")]  # o que medir por contrato
    return agregar(car, "id_aplicacao_anterior", regras, "car", "contrato")  # 1 linha por contrato


def agregar_anteriores(ant, por_contrato):
    """Contrato -> cliente: pedidos anteriores mais os agregados de pagamentos/pos/cartão de cada contrato."""
    ant = ant.copy()  # não altera o DataFrame de quem chamou
    ant["duracao_contrato"] = ant["dias_ate_termino"] - ant["dias_ate_primeira_parcela_vencida"]  # duração em dias
    ant["termino_vs_previsto"] = ant["dias_ate_ultima_parcela_vencida"] - ant["dias_ultima_parcela_vencida_v1"]  # > 0: terminou depois
    ant["aprovado"] = (ant["status_contrato"] == "Approved").astype(float)  # pedido aprovado
    ant["recusado"] = (ant["status_contrato"] == "Refused").astype(float)  # pedido recusado
    ant["ultima_por_contrato"] = (ant["flag_ultima_aplicacao_por_contrato"] == "Y").astype(float)  # Y/N -> 1/0
    for agregados in por_contrato:  # pagamentos, pos e cartão (índice = id_aplicacao_anterior)
        ant = ant.join(agregados, on="id_aplicacao_anterior")  # contrato sem histórico fica nulo
    regras = [("id_aplicacao_anterior", "qtd"), ("aprovado", "pct"), ("recusado", "pct"),
              ("valor_aplicacao", "media"), ("valor_anuidade", "media"), ("taxa_entrada", "media"),
              ("qtd_pagamentos", "media"), ("dias_ate_decisao", "max"),
              ("ultima_por_contrato", "soma"), ("flag_ultima_aplicacao_dia", "soma")]  # nível do pedido
    for col in ["duracao_contrato", "termino_vs_previsto"] + [c for a in por_contrato for c in a.columns]:
        regras += [(col, "media"), (col, "max")]  # média e máximo dos agregados de contrato
    return agregar(ant, "id_cliente", regras, "ant", "cliente")  # 1 linha por cliente


def agregar_anteriores_recentes(ant, ultimos_n):
    """Grupo "anteriores": taxa de juros implícita, recebido ÷ pedido, os N pedidos mais recentes e o último pedido."""
    # mais recente por último; o id desempata pedidos do mesmo dia (sem ele o "último" não se reproduz)
    ant = ant.sort_values(["dias_ate_decisao", "id_aplicacao_anterior"], kind="stable")
    ant["aprovado"] = (ant["status_contrato"] == "Approved").astype(float)  # pedido aprovado
    ant["recusado"] = (ant["status_contrato"] == "Refused").astype(float)  # pedido recusado
    ant["recebeu_vs_pediu"] = dividir(ant["valor_emprestimo"], ant["valor_aplicacao"])  # < 1: recebeu menos
    total_pago = dividir(ant["valor_anuidade"] * ant["qtd_pagamentos"], ant["valor_emprestimo"])  # total ÷ crédito
    ant["taxa_juros"] = dividir(total_pago - 1, ant["qtd_pagamentos"] / 12)  # 0 parcelas -> nulo
    partes = [agregar(ant, "id_cliente", [("recebeu_vs_pediu", "media"), ("taxa_juros", "media")], "ant", "cliente")]
    regras = [("aprovado", "pct"), ("recusado", "pct"), ("recebeu_vs_pediu", "media"), ("taxa_juros", "media"),
              ("valor_anuidade", "media"), ("valor_anuidade", "max"), ("qtd_pagamentos", "media"),
              ("qtd_pagamentos", "max")]  # o que medir nos N pedidos mais recentes
    for n in ultimos_n:  # tail(n) pega os n últimos de cada cliente (ordem já é a do tempo)
        partes.append(agregar(ant.groupby("id_cliente").tail(n), "id_cliente", regras, f"ant{n}",
                              f"cliente ({n} pedidos mais recentes)"))
    # último pedido: a linha inteira (groupby.last pularia nulos e misturaria pedidos)
    cols = ["tipo_contrato", "combinacao_produto", "tipo_canal", "status_contrato", "taxa_juros"]
    ultimo = ant.drop_duplicates("id_cliente", keep="last").set_index("id_cliente")[cols].add_suffix("_ant_ultimo")
    for c in cols:
        extra = f" ({DERIVADAS[c]})" if c in DERIVADAS else ""
        DESCRICOES[f"{c}_ant_ultimo"] = ("aplicacoes_anteriores", f"`{c}` do pedido mais recente (maior "
                                         f"`dias_ate_decisao`; empate: maior `id_aplicacao_anterior`){extra}")
    cli = pd.concat(partes + [ultimo], axis=1)  # 1 linha por cliente
    marcar(cli.columns, "anteriores")
    return cli


def agregar_parcelas_recentes(ant, por_contrato):
    """Grupo "parcelas": contrato -> cliente (média e máximo) dos agregados de parcelas recentes e da maior parcela."""
    ant = ant[["id_cliente", "id_aplicacao_anterior"]]  # só a ligação contrato -> cliente
    for agregados in por_contrato:  # índice = id_aplicacao_anterior
        ant = ant.join(agregados, on="id_aplicacao_anterior")  # contrato sem parcela na janela fica nulo
    regras = [(c, e) for a in por_contrato for c in a.columns for e in ("media", "max")]
    cli = agregar(ant, "id_cliente", regras, "ant", "cliente")  # 1 linha por cliente
    marcar(cli.columns, "parcelas")
    return cli


def agregar_saldo_bureau(saldo):
    """Mês -> crédito do bureau: nº de meses, % de meses com atraso e pior status."""
    saldo = saldo.copy()  # não altera o DataFrame de quem chamou
    saldo["status_atraso"] = saldo["status_balance"].isin(list("12345")).astype(float)  # mês com atraso
    saldo["pior_status"] = pd.to_numeric(saldo["status_balance"].astype(str).replace("C", "0"), errors="coerce")  # X -> nulo
    regras = [("mes_relativo", "qtd"), ("status_atraso", "pct"), ("pior_status", "max")]  # o que medir por crédito
    return agregar(saldo, "id_bureau", regras, "sbm", "crédito do bureau")  # 1 linha por crédito


def agregar_bureau(bureau, saldo_por_credito):
    """Crédito -> cliente: dívidas, atrasos e datas no bureau, mais a média dos agregados do saldo mensal."""
    b = bureau.join(saldo_por_credito, on="id_bureau")  # crédito sem saldo mensal fica nulo
    b["ativo"] = (b["status_credito"] == "Active").astype(float)  # crédito ativo
    b["cartao"] = (b["tipo_credito"] == "Credit card").astype(float)  # cartão de crédito
    b["consumo"] = (b["tipo_credito"] == "Consumer credit").astype(float)  # crédito de consumo
    regras = [("id_bureau", "qtd"), ("ativo", "pct"), ("valor_credito_divida", "soma"),
              ("valor_credito_total", "soma"), ("dias_vencido", "max"), ("valor_credito_vencido", "soma"),
              ("qtd_creditos_prorrogados", "max"), ("dias_desde_credito", "max"), ("dias_desde_credito", "media"),
              ("dias_ate_fim_credito", "media"), ("dias_desde_atualizacao_credito", "max"),
              ("cartao", "soma"), ("consumo", "soma")] + [(c, "media") for c in saldo_por_credito.columns]
    cli = agregar(b, "id_cliente", regras, "bur", "cliente")  # 1 linha por cliente
    cli["divida_credito_bur"] = dividir(cli["valor_credito_divida_bur_soma"], cli["valor_credito_total_bur_soma"])  # alavancagem
    DESCRICOES["divida_credito_bur"] = ("bureau_credito", "soma de `valor_credito_divida` ÷ soma de `valor_credito_total` por cliente")
    return cli  # 1 linha por cliente


def agregar_bureau_recente(bureau):
    """Grupo "bureau": crédito ativo mais recente, dívida ÷ crédito só dos ativos e créditos dos últimos 365 dias."""
    ativos = agregar(bureau[bureau["status_credito"] == "Active"], "id_cliente",
                     [("dias_desde_credito", "max"), ("valor_credito_divida", "soma"), ("valor_credito_total", "soma")],
                     "bat", "cliente (só créditos ativos)")  # max de dias negativos = o mais recente
    ativos["divida_credito_bat"] = dividir(ativos["valor_credito_divida_bat_soma"], ativos["valor_credito_total_bat_soma"])
    DESCRICOES["divida_credito_bat"] = ("bureau_credito", "soma de `valor_credito_divida` ÷ soma de "
                                        "`valor_credito_total` por cliente, só créditos ativos")
    recentes = agregar(bureau[bureau["dias_desde_credito"] >= -365], "id_cliente",
                       [("id_bureau", "qtd"), ("valor_credito_total", "soma")], "b365",
                       "cliente (créditos abertos nos últimos 365 dias)")
    cli = ativos.join(recentes, how="outer").reindex(bureau["id_cliente"].unique())  # todo cliente com bureau
    cli[recentes.columns] = cli[recentes.columns].fillna(0)  # tem bureau, mas nada recente: 0, não nulo
    marcar(cli.columns, "bureau")
    return cli


def montar_base(treino, *por_cliente):
    """Treino + agregados por cliente (left join): cliente sem histórico fica com nulo."""
    base = treino  # 1 linha por cliente
    for agregados in por_cliente:  # bureau e anteriores (índice = id_cliente)
        base = base.join(agregados, on="id_cliente")  # left join pelo índice
    assert base["id_cliente"].is_unique, "o join duplicou clientes"  # continua 1 linha por cliente
    return base  # base completa, antes da seleção


def descrever(feature):
    """(origem, como é calculada) de uma feature da base, para o features.csv."""
    if feature in DESCRICOES:  # agregada
        return DESCRICOES[feature]
    if feature in DERIVADAS:  # razão ou indicador do treino
        return "aplicacao_treino", DERIVADAS[feature]
    return "aplicacao_treino", "coluna original"  # coluna direta do treino

# =====================================================================
# PIPELINE DA ETAPA 2 (antes em src/pipeline_etapa_02.py)
# Rodar: .venv\Scripts\python -m src.features
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.features".
if __name__ == "__main__":
    from src import config, eda, tratamento  # configurações, validação e limpeza (imports só do pipeline)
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
    treino = features_treino(carregar("aplicacao_treino"))  # 1 linha por cliente
    tratamento.checar_eventos(treino, "aplicacao_treino")  # nenhum evento depois do dia 0

    # 2) bureau: tira as 17 linhas atualizadas depois do dia 0 e agrega mês -> crédito -> cliente
    bureau, saldo = carregar("bureau_credito"), carregar("saldo_bureau_mensal")  # as duas tabelas do bureau
    bureau, saldo, fora_b, fora_s = tratamento.remover_atualizacao_futura(bureau, saldo)  # tira o vazamento
    contagens[-2]["linhas_removidas"], contagens[-1]["linhas_removidas"] = fora_b, fora_s  # registra
    tratamento.checar_eventos(bureau, "bureau_credito"); tratamento.checar_eventos(saldo, "saldo_bureau_mensal")
    bureau_cli = agregar_bureau(bureau, agregar_saldo_bureau(saldo))  # 1 linha por cliente
    bureau_rec = agregar_bureau_recente(bureau)  # grupo "bureau" (features novas)
    del bureau, saldo  # libera memória

    # 3) netos de aplicacoes_anteriores: uma tabela por vez, cada uma vira 1 linha por contrato
    por_contrato = []  # agregados de pagamentos, pos e cartão
    parcelas_contrato = []  # grupo "parcelas": janelas recentes e maior parcela de cada contrato
    for nome, agregar_tabela in [("pagamentos", agregar_pagamentos), ("pos", agregar_pos),
                          ("cartao", agregar_cartao)]:  # tabela -> função de agregação
        df = carregar(nome)  # tabela limpa
        tratamento.checar_eventos(df, nome)  # nenhum evento depois do dia 0
        por_contrato.append(agregar_tabela(df))  # 1 linha por contrato (nome evita sobrescrever a função agregar)
        if nome == "pagamentos":  # mesmos agregados nas janelas, pago − esperado em 1000 dias e a maior parcela
            parcelas_contrato = [agregar_pagamentos(df, d) for d in config.JANELAS_DIAS] + [
                agregar_pagamentos(df, 1000, [("falta_pagar", "media")]),
                agregar_pagamentos(df, regras=[("esperado", "max")])]
        del df  # libera memória

    # 4) anteriores: contrato -> cliente, junto com os agregados dos netos
    anteriores = carregar("aplicacoes_anteriores")  # pedidos anteriores
    tratamento.checar_eventos(anteriores, "aplicacoes_anteriores")  # nenhum evento depois do dia 0
    anteriores_cli = agregar_anteriores(anteriores, por_contrato)  # 1 linha por cliente
    anteriores_rec = agregar_anteriores_recentes(anteriores, config.ULTIMOS_N)  # grupo "anteriores"
    parcelas_rec = agregar_parcelas_recentes(anteriores, parcelas_contrato)  # grupo "parcelas"
    del anteriores, por_contrato, parcelas_contrato  # libera memória

    # 5) base por cliente e seleção pelos mesmos critérios da Etapa 1 (sem olhar o alvo)
    base = montar_base(treino, bureau_cli, bureau_rec, anteriores_cli, anteriores_rec, parcelas_rec)  # treino + histórico
    # pedido atual ÷ maior parcela já paga: só existe depois do join (cruza treino e anteriores)
    base["anuidade_maior_parcela"] = dividir(base["valor_anuidade"], base["esperado_pag_max_ant_max"])
    marcar(["anuidade_maior_parcela"], "parcelas")
    validacao = eda.validar_colunas(base.drop(columns=config.FORA_DO_MODELO), "base_modelo")  # mede e decide
    # features sem uso achadas no baseline da Etapa 4: saem aqui, e o motivo fica em features.csv
    sem_uso = validacao["coluna"].isin(config.REMOVIDAS_ETAPA_04)
    assert sem_uso.sum() == len(config.REMOVIDAS_ETAPA_04)  # todas existem na base
    validacao.loc[sem_uso, "decisao"] = "descartar"
    validacao.loc[sem_uso, "motivo"] = validacao.loc[sem_uso, "coluna"].map(config.REMOVIDAS_ETAPA_04)
    # grupos rejeitados na ablação (reports/etapa_04/ablacao.csv) saem aqui
    grupo = validacao["coluna"].map(lambda c: GRUPOS.get(c, "base"))  # grupo da ablação de cada feature
    rejeitada = grupo.isin(config.GRUPOS_REJEITADOS)
    validacao.loc[rejeitada, "decisao"] = "descartar"
    validacao.loc[rejeitada, "motivo"] = grupo[rejeitada].map(config.GRUPOS_REJEITADOS)
    validacao.insert(2, "grupo", grupo)  # ao lado do nome
    origem = validacao["coluna"].map(descrever)  # (tabela de origem, como é calculada)
    validacao.insert(3, "origem", origem.str[0]); validacao.insert(4, "como_calculada", origem.str[1])  # ao lado do nome
    escolhidas = validacao.loc[validacao["decisao"] == "manter", "coluna"].tolist()  # "discutir" fica fora até o usuário decidir

    # 6) destino de cada coluna original (colunas que saíram e que ficaram)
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
