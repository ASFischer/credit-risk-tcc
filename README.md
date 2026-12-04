# Modelo de Risco de Crédito — LightGBM calibrado + política de score

TCC: modelo ponta a ponta de probabilidade de inadimplência (PD) sobre o dataset Home Credit traduzido para PT-BR (7 tabelas, 307.511 clientes, 8,07% de inadimplência). O projeto vai do tratamento dos dados até uma política de crédito com score de 0 a 1000.

## Resultados (conjunto de teste, avaliado uma única vez)

| Modelo | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| **LightGBM calibrado** | **0,7925** | **0,585** | **0,447** | **0,286** | **0,0656** |
| Baseline WoE + regressão logística | 0,7743 | 0,549 | 0,417 | 0,257 | 0,0670 |

**Política** (cutoff escolhido na validação pelo máximo lucro, com LGD de 45% e ganho de 10% do empréstimo):

| Item | Resultado no teste |
|---|---|
| Cutoff | PD 18,75% (score 459). O equilíbrio teórico é 18,2% |
| Aprovação | 89,2% |
| Recall dos maus (recusados) | 40,2% |
| Precisão | 30,2% |
| Inadimplência da carteira aprovada | 5,4% (contra 8,1% da base) |
| Lucro simulado | +9,9% sobre aprovar todos; +2,3% sobre o baseline WoE |

| Faixa | PD | % da carteira | Default observado |
|---|---|---|---|
| A | < 2,5% | 28,5% | 1,4% |
| B | 2,5–5% | 25,1% | 3,7% |
| C | 5–10% | 21,8% | 7,0% |
| D | 10% – cutoff | 13,9% | 14,2% |
| E | > cutoff (recusa) | 10,8% | 30,2% |

## Como reproduzir
```bash
py -3.12 -m venv .venv && .venv/Scripts/pip install -r requirements.txt
# CSVs originais em data/raw/
python -m src.data.load            # CSV -> parquet tipado (data/interim/raw_*)
python -m src.models.split         # split 70/15/15 + 5 folds (data/processed/split_ids.parquet)
python -m src.data.clean           # tratamento (data/interim/clean_*)
python -m src.features.build       # feature store (data/processed/features.parquet)
python -m src.features.selection   # quase-constantes, null importance, ablação (~6 min)
python -m src.models.baseline      # WoE + LR (CV)
python -m src.models.train         # LightGBM + Optuna + modelo final (~35 min)
python -m src.evaluation.final     # calibração, cutoff, TESTE (rodar uma vez)
pytest
```
Os notebooks `notebooks/01`–`06` explicam cada etapa e importam a lógica de `src/`. Os relatórios com achados e as decisões tomadas em cada pausa estão em `reports/`.

## Uso dos dados
| Conjunto | Uso |
|---|---|
| Treino (70%) | EDA supervisionada, decisões de tratamento, CV 5-fold (seleção, Optuna), treino final |
| Validação (15%) | Só calibração (Platt) e escolha do cutoff |
| Teste (15%) | Uma única avaliação (`src.evaluation.final`) |

## Limitações
- Sem validação out-of-time: não há data de aplicação, então as métricas não medem degradação temporal.
- Alvo de default precoce, com X dias e Y parcelas não informados.
- Dataset traduzido, com o dicionário mapeado por posição.
- `genero` é mantido no modelo (2º no SHAP), sem análise de fairness.
- Lucro com LGD e ganho fixos, sem custo de capital nem rejeição inferida.
