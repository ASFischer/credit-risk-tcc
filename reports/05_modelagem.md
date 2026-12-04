# Etapa 5 — Modelagem

Código: `src/models/baseline.py` e `src/models/train.py`. Notebook: `notebooks/05_modelagem_lightgbm.ipynb`.
Tudo usa só o treino (CV 5-fold e early stopping por fold), com as 84 features de `models/features.json`.

| Modelo | AUC CV | ± | Iterações |
|---|---|---|---|
| WoE + regressão logística (baseline) | 0,7720 | 0,0055 | — |
| LightGBM default | 0,7849 | 0,0056 | 427 |
| LightGBM default + `scale_pos_weight` | 0,7839 | 0,0055 | 270 |
| **LightGBM Optuna (40 trials)** | **0,7913** | 0,0059 | 959 |
| LightGBM Optuna + monotonicidade nos scores externos | 0,7906 | 0,0062 | 948 |

- **Desbalanceamento**: `scale_pos_weight` não melhora o AUC (−0,001) e distorce as probabilidades. Fica **sem peso + calibração** na etapa 6.
- **Optuna**: +0,64 ponto sobre o default. Escolheu árvores pequenas (17 folhas), `feature_fraction` de 0,30, L2 forte (43) e `cat_smooth` de 60. Os 5 melhores trials ficam entre 0,7909 e 0,7913, então o ótimo é estável.
- **Monotonicidade** (PD decrescente em `score_externo_1/2/3` e `score_ext_media/min/max/prod`): custa 0,0007 de AUC, abaixo da tolerância de 0,001, e por isso **foi adotada no modelo final**. O modelo final foi treinado em todo o treino com 948 iterações e salvo em `models/lgbm.txt`.
- Viés: o AUC da CV é levemente otimista, porque a mesma CV fez o tuning e o early stopping. O número honesto sai do teste, na etapa 6.

## SHAP (amostra de 5.000 clientes do treino)
- Top 10: `score_ext_media`, `genero`, `score_ext_max`, `prazo_implicito`, `score_ext_min`, `pos_parcelas_futuras_soma`, `valor_anuidade`, `score_externo_3`, `tipo_organizacao` e `credito_bens`.
- `genero` aparece em 2º lugar (decisão do plano: manter, sem análise de fairness). Fica registrado como limitação ética.
- Sanidade: os scores externos são monotônicos e decrescentes, como esperado. `credito_bens` e `par_dias_atraso_media_1a` crescem com o risco, também como esperado. `prazo_implicito` é serrilhado porque prazos específicos codificam produto e taxa.
- **`idade_anos` é contraintuitiva**: o SHAP é negativo para 21–27 anos, embora os jovens inadimplam mais. A PD prevista por faixa etária está correta (20–25 anos: 12,5% prevista contra 12,4% real). O efeito vem de `score_externo_1` (ρ = 0,60 com a idade), que já penaliza os jovens; a idade só corrige o excesso.

## Decisões do usuário (pausa da etapa 5)
- `idade_anos`: documentar o efeito de compensação e manter o modelo como está.
- Política: **LGD = 45%** (Basileia, IRB foundation, sem garantia), **ganho por bom pagador = 10% do empréstimo** e EAD = `valor_emprestimo`. Cutoff = **máximo lucro na validação**.
