"""Configurações das Etapas 1 a 6: caminhos, tabelas, chaves, listas de colunas decididas à mão e a política."""
from pathlib import Path  # caminhos que funcionam no Windows e no Linux

RAIZ = Path(__file__).resolve().parents[1]  # pasta raiz do projeto
RAW = RAIZ / "data" / "raw"  # CSVs originais (nunca alterados)
INTERIM = RAIZ / "data" / "interim"  # Parquets filtrados gerados pela Etapa 1
PROCESSED = RAIZ / "data" / "processed"  # base final por cliente gerada pela Etapa 2
REPORTS = RAIZ / "reports" / "etapa_01"  # CSVs de saída da Etapa 1
REPORTS_02 = RAIZ / "reports" / "etapa_02"  # CSVs de saída da Etapa 2
REPORTS_03 = RAIZ / "reports" / "etapa_03"  # CSVs de saída da Etapa 3
REPORTS_04 = RAIZ / "reports" / "etapa_04"  # CSVs de saída da Etapa 4
REPORTS_05 = RAIZ / "reports" / "etapa_05"  # CSVs de saída da Etapa 5
REPORTS_06 = RAIZ / "reports" / "etapa_06"  # CSVs de saída da Etapa 6
MODELOS = RAIZ / "models"  # modelos treinados salvos

SENTINELA = 365243  # código usado no Home Credit para "data não existe" (≈ 1000 anos)
ALVO = "tem_atraso"  # 1 = inadimplente, 0 = adimplente
IDS = ["id_cliente", "id_bureau", "id_aplicacao_anterior"]  # identificadores: não são features

# nome curto -> (arquivo CSV, chave declarada no JOINS_E_METADADOS.md); a ordem é a do filtro em cadeia
TABELAS = {
    "aplicacao_treino": ("dados_aplicacao_treino.csv", ["id_cliente"]),
    "bureau_credito": ("dados_bureau_credito.csv", ["id_bureau"]),
    "aplicacoes_anteriores": ("dados_aplicacoes_anteriores.csv", ["id_aplicacao_anterior"]),
    "saldo_bureau_mensal": ("dados_saldo_bureau_mensal.csv", ["id_bureau", "mes_relativo"]),
    "pagamentos": ("dados_pagamentos_parcelas.csv", ["id_aplicacao_anterior", "numero_parcela"]),
    "pos": ("dados_saldo_pos_cash_mensal.csv", ["id_aplicacao_anterior", "mes_relativo"]),
    "cartao": ("dados_saldo_cartao_credito_mensal.csv", ["id_aplicacao_anterior", "mes_relativo"]),
}

# (tabela pai, tabela filha, chave de ligação), na ordem do JOINS_E_METADADOS.md
LIGACOES = [
    ("aplicacao_treino", "bureau_credito", "id_cliente"),
    ("bureau_credito", "saldo_bureau_mensal", "id_bureau"),
    ("aplicacao_treino", "aplicacoes_anteriores", "id_cliente"),
    ("aplicacoes_anteriores", "pos", "id_aplicacao_anterior"),
    ("aplicacoes_anteriores", "pagamentos", "id_aplicacao_anterior"),
    ("aplicacoes_anteriores", "cartao", "id_aplicacao_anterior"),
]

# "Colunas Principais"/"Coluna Crítica" do JOINS_E_METADADOS.md; nunca saem automaticamente.
# O md chama de status_contrato_pos e status_contrato_cartao, mas nos CSVs as duas se chamam status_contrato.
COLUNAS_PRINCIPAIS = {
    "bureau_credito": ["status_credito", "tipo_credito", "valor_credito_total", "dias_vencido"],
    "saldo_bureau_mensal": ["status_balance"],
    "aplicacoes_anteriores": ["status_contrato", "valor_aplicacao", "tipo_canal", "taxa_juros_primaria"],
    "pos": ["status_contrato", "qtd_parcelas", "dias_atraso_principal"],
    "pagamentos": ["valor_parcela_esperado", "valor_pagamento_real", "dias_entrada_pagamento"],
    "cartao": ["valor_saldo", "limite_credito_atual", "dias_atraso_principal", "status_contrato"],
}

# Datas de eventos que JÁ ACONTECERAM (observados): valor > 0 = depois do dia 0 = vazamento.
# Correspondência feita à mão com dados_descricao_colunas.csv (nome original em inglês ao lado).
EVENTOS_OBSERVADOS = [
    "dias_ate_primeiro_saque",  # DAYS_FIRST_DRAWING: quando houve o 1º desembolso (anteriores)
    "dias_ate_ultima_parcela_vencida",  # DAYS_LAST_DUE: quando foi a última parcela (anteriores)
    "dias_entrada_pagamento",  # DAYS_ENTRY_PAYMENT: quando a parcela foi paga de fato (pagamentos)
    "dias_ate_data_final_real",  # DAYS_ENDDATE_FACT: quando o crédito terminou de fato (bureau)
    "dias_desde_atualizacao_credito",  # DAYS_CREDIT_UPDATE: quando chegou a última informação (bureau)
    # acrescentadas na implementação: também são eventos observados pela descrição do dicionário
    "dias_ate_decisao",  # DAYS_DECISION: quando o pedido anterior foi decidido (anteriores)
    "dias_desde_credito",  # DAYS_CREDIT: quando o cliente pediu o crédito no bureau (bureau)
    "mes_relativo",  # MONTHS_BALANCE: mês do retrato mensal (bureau mensal, pos, cartão)
    "dias_desde_nascimento",  # DAYS_BIRTH: idade em dias (treino)
    "dias_desde_emprego_atual",  # DAYS_EMPLOYED: início do emprego atual (treino)
    "dias_desde_registro_cliente",  # DAYS_REGISTRATION: mudança de cadastro (treino)
    "dias_desde_publicacao_id",  # DAYS_ID_PUBLISH: troca do documento (treino)
    "dias_desde_ultima_mudanca_telefone",  # DAYS_LAST_PHONE_CHANGE: troca de telefone (treino)
]
# Datas PREVISTAS em contrato (conhecidas no dia 0, podem ser > 0): dias_ate_primeira_parcela_vencida
# (DAYS_FIRST_DUE), dias_ultima_parcela_vencida_v1 (DAYS_LAST_DUE_1ST_VERSION), dias_ate_termino
# (DAYS_TERMINATION), dias_ate_fim_credito (DAYS_CREDIT_ENDDATE), dias_parcela (DAYS_INSTALMENT).

# Colunas "dias_*" que são contagem de dias de atraso, não data: ficam fora do periodos.csv
# e continuam no critério de redundância (as datas saem dele, decisão do usuário em 2026-12-09)
DIAS_CONTAGEM = ["dias_vencido", "dias_atraso_principal", "dias_atraso_definido"]

# ---- Etapa 2: respostas do usuário às perguntas da Etapa 1 (2026-12-09) ----
# Saíram ou ficaram em "discutir" na Etapa 1 e voltam para serem agregadas por cliente
VOLTAM = [
    "dias_vencido",  # discutir (principal): sinal de atraso atual em outra instituição
    "dias_entrada_pagamento",  # discutir (principal): base do atraso de cada parcela
    "valor_credito_vencido",  # quase constante por linha; reavaliado depois de agregar
    "qtd_creditos_prorrogados",  # quase constante por linha; reavaliado depois de agregar
    "flag_ultima_aplicacao_por_contrato",  # quase constante por linha; reavaliado depois de agregar
    "flag_ultima_aplicacao_dia",  # quase constante por linha; reavaliado depois de agregar
    "dias_desde_atualizacao_credito",  # volta depois de remover as 17 linhas com valor > 0
    # PLANO_MELHORIA_MODELO (2026-12-21): o bruto é redundante, mas as razões entre eles não
    "preco_bens",  # credito_bens e entrada_bens no treino (o bruto cai de novo no |r| > 0,95)
    "valor_emprestimo",  # nos anteriores: recebeu_vs_pediu e taxa de juros implícita
]

# Saem por decisão do usuário (coluna -> motivo); valem para todas as tabelas
SAEM = {
    "taxa_juros_primaria": "99,66% nulos (decisão do usuário)",
    "taxa_juros_privilegiada": "99,66% nulos (decisão do usuário)",
    "dia_semana_inicio_processo": "descreve o processo, não o cliente (decisão do usuário)",
    "hora_inicio_processo_appr": "descreve o processo, não o cliente (decisão do usuário)",
}

# Atributos sensíveis: genero e estado_civil ficam fora das features; qtd_filhos é feature e também entra na checagem
COLUNAS_JUSTICA = ["genero", "estado_civil", "qtd_filhos"]
FORA_DO_MODELO = ["genero", "estado_civil"]  # guardadas na base só para a checagem de justiça

# ---- Etapa 3: divisão treino/validação/teste ----
SEMENTE = 42  # torna a divisão reproduzível
PROPORCOES = (0.70, 0.15, 0.15)  # treino, validação, teste

# ---- PLANO_MELHORIA_MODELO: features novas (2026-12-21) ----
N_FOLDS = 5  # folds do vizinhos_alvo (out-of-fold) e da ablação: os mesmos nos dois
N_VIZINHOS = 500  # vizinhos usados na média do alvo
JANELAS_DIAS = [90, 180, 365]  # parcelas com vencimento nos últimos N dias
ULTIMOS_N = [3, 5]  # agregados dos N pedidos anteriores mais recentes
ORDEM_GRUPOS = ["dia0", "anteriores", "parcelas", "bureau", "vizinhos"]  # ordem da ablação gulosa
# grupo -> motivo; resultado de reports/etapa_04/ablacao.csv (decisão do usuário em 2026-12-21)
GRUPOS_REJEITADOS = {
    "dia0": "ablação: melhora o AUC em só 3 de 5 folds (regra: 4 de 5)",
    "vizinhos": "ablação: piora o AUC em 5 de 5 folds e na validação",
}

# ---- Etapa 4: baseline LightGBM ----
FEATURES_FORA = ["id_cliente", ALVO] + FORA_DO_MODELO  # colunas que não entram como features
# Padrões do LightGBM (baseline honesto); só fixa o que precisa de valor
PARAMS_BASE = dict(
    objective="binary",  # classificação binária
    metric="auc",  # único critério do early stopping (sem eval_metric no fit, senão o logloss também pararia)
    learning_rate=0.05,  # passo de cada árvore
    n_estimators=10000,  # teto; o early stopping de 200 rodadas corta antes
    random_state=SEMENTE,  # reprodutível
    n_jobs=-1,  # todos os núcleos
    verbose=-1,  # sem log
)

# Achadas no baseline da Etapa 4 (124 features) e removidas na Etapa 2: sem uso pelo modelo
_SEM_USO = "baseline da Etapa 4: gain 0 (nunca usada em um corte)"
_SHAP_ZERO = "baseline da Etapa 4: |SHAP| médio < 0,0001 na validação"
REMOVIDAS_ETAPA_04 = {
    "moda_fundo_reparacao": _SEM_USO, "tem_telefone_trabalho": _SEM_USO,
    **{f: _SHAP_ZERO for f in ["dias_vencido_bur_max", "moda_estado_emergencia", "qtd_solicitacoes_bureau_hora",
                               "regiao_registro_diferente_trabalho", "flag_documento_5", "possui_carro",
                               "regiao_registro_diferente_moradia", "flag_documento_8"]},
    # baseline com as features novas (164 features, PLANO_MELHORIA_MODELO): |SHAP| médio < 0,0001
    **{f: "baseline com as features novas (164): |SHAP| médio < 0,0001 na validação"
       for f in ["cidade_registro_diferente_trabalho", "tem_email"]},
}

# ---- Etapa 5: tuning, modelo final e teste ----
N_TENTATIVAS = 100  # tentativas do Optuna
LR_FINAL = 0.02  # learning_rate do modelo final; na busca fica o 0,05 de PARAMS_BASE
# feature -> sentido da restrição monotônica: -1 = valor maior, PD nunca sobe; +1 = valor maior, PD nunca desce
# (score_ext_* e credito_score3 eram do grupo dia0, rejeitado na ablação)
MONOTONAS = {"score_externo_1": -1, "score_externo_2": -1, "score_externo_3": -1}
RUIDO_AUC = 0.002  # diferença de AUC menor que isto não conta

# ---- Etapa 6: política de score (respostas do usuário em 2026-12-11) ----
# Escala PDO: score = SCORE_BASE + PDO/ln(2) × ln(odds / ODDS_BASE), com odds = (1 − PD) / PD (bons por mau)
SCORE_BASE = 600  # score de quem tem ODDS_BASE bons para 1 mau
ODDS_BASE = 50  # 50 bons para 1 mau = PD de 1/51 ≈ 1,96%
PDO = 20  # "points to double the odds": +20 pontos = chance de ser bom dobra
# 5 faixas pela própria PD (opção B): A ≤ 3% < B ≤ 6% < C ≤ 12% < D ≤ 25% < E; fixos de antemão, não ajustados
CORTES_PD = [0.03, 0.06, 0.12, 0.25]
REGRA = {"A": "aprovar", "B": "aprovar", "C": "analisar", "D": "recusar", "E": "recusar"}  # faixa -> decisão
