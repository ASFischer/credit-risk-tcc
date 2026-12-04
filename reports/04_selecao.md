# Etapa 4 — Seleção de features (só no treino, CV 5-fold)

Código: `src/features/selection.py`. Notebook: `notebooks/04_selecao_features.ipynb`. Resultados: `reports/04_null_importance.csv`, `reports/04_ablacao.csv`, `models/features.json`.

## 1. Quase-constantes (≥ 99,9% de um só valor): 10 removidas
`tem_telefone_celular` e `flag_documento_2/4/7/10/12/17/19/20/21`.

## 2. Null importance (40 rodadas com o alvo embaralhado, critério: ganho real > p90 do nulo)
- 103 das 185 features **não se distinguem do ruído**. Ficam 82.
- **AUC da CV: 0,7850 com 185 features → 0,7856 com 82**. A remoção não custa nada e simplifica o modelo.
- Ponto de atenção: entre as "ruído" estão features **redundantes** com outras mais fortes, e não apenas inúteis. Os exemplos são `score_externo_2` (absorvida por `score_ext_media/min/max`), `credito_renda` (absorvida por `anuidade_renda`/`prazo_implicito`), `anos_registro`, `populacao_relativa_regiao`, `tipo_contrato` e `tipo_moradia`. Em árvores, o ganho se divide entre features correlacionadas, e com isso cada uma fica parecendo fraca.

## 3. Ablação por tabela (sobre as 82 features)
| Configuração | nº | AUC CV | Δ |
|---|---|---|---|
| todas sem ruído | 82 | 0,7856 | — |
| sem bureau | 69 | 0,7811 | −0,0044 |
| sem parcelas | 71 | 0,7813 | −0,0043 |
| sem anteriores | 75 | 0,7821 | −0,0034 |
| sem POS | 76 | 0,7827 | −0,0029 |
| sem cartão | 73 | 0,7830 | −0,0026 |

**Todas as 5 tabelas auxiliares contribuem**: removê-las custa de 0,26 a 0,44 ponto de AUC. O desvio entre folds (~0,005) é maior que os deltas, mas os folds são os mesmos em todas as configurações (comparação pareada), então os deltas são consistentes.
Proposta: **manter todas as tabelas**.

## Decisões do usuário (pausa da etapa 4)
- Usar as 82 features e **forçar `score_externo_2` e `credito_renda`** (interpretabilidade e scorecard): **84 features**, em `models/features.json`.
- **Manter todas as tabelas.**

Reexecução com as 84 features (a ablação foi refeita sobre elas):
| Configuração | nº | AUC CV | Δ |
|---|---|---|---|
| todas (185) | 185 | 0,7850 | — |
| **final (84)** | 84 | **0,7849** | 0,0000 |
| sem bureau | 71 | 0,7810 | −0,0039 |
| sem parcelas | 73 | 0,7812 | −0,0038 |
| sem anteriores | 77 | 0,7822 | −0,0028 |
| sem cartão | 75 | 0,7826 | −0,0023 |
| sem POS | 78 | 0,7833 | −0,0016 |
