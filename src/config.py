from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42
N_FOLDS = 5
TARGET = "tem_atraso"
ID = "id_cliente"

# tabela -> arquivo CSV em data/raw (o nome da tabela vira o nome do parquet)
TABLES = {
    "aplicacao": "dados_aplicacao_treino.csv",
    "bureau": "dados_bureau_credito.csv",
    "bureau_mensal": "dados_saldo_bureau_mensal.csv",
    "anteriores": "dados_aplicacoes_anteriores.csv",
    "pos_cash": "dados_saldo_pos_cash_mensal.csv",
    "parcelas": "dados_pagamentos_parcelas.csv",
    "cartao": "dados_saldo_cartao_credito_mensal.csv",
}

# Política (etapa 6): score = OFFSET + FACTOR * ln(odds bom:mau)
SCORE_ANCHOR = 600  # pontos
SCORE_ODDS = 50  # odds 50:1 na âncora
SCORE_PDO = 40
LGD = 0.45  # Basileia IRB foundation, sem garantia (decisão do usuário, etapa 5)
GANHO_BOM = 0.10  # ganho por bom pagador, fração do valor_emprestimo (EAD)
