# Etapa 4 — Modelagem: baseline LightGBM e avaliação (projeto `credit-risk-dev`)

## Contexto
As Etapas 1–3 deixaram `data/processed/treino|validacao|teste.parquet` prontos. A Etapa 4 treina o **primeiro LightGBM (baseline)**, mede o que ele achou e **fixa o espaço de busca** do tuning. O tuning, o modelo final e a leitura única do teste ficam para a **Etapa 5** (decisão do usuário, 2026-12-09).

Decisões do usuário nesta rodada (2026-12-09):
1. Escopo: Etapa 4 = baseline + avaliação + espaço de busca documentado; Etapa 5 = tuning + modelo final + teste.
2. Mantém a decisão 29: a validação faz early stopping **e** o tuning; o viés otimista do AUC de validação fica registrado como limitação; o teste dá o número honesto.
3. Tuning com **Optuna** (TPE) na Etapa 5. A dependência entra só na Etapa 5.
4. Desbalanceamento: **sem peso** (ver "Resposta sobre threshold" abaixo).

### Resposta sobre threshold (pergunta do usuário)
Sim: sem peso. O LightGBM sem peso entrega uma PD próxima da taxa real, que é o que as faixas de score precisam. O **corte** não é escolhido no modelo: ele sai da **política** (faixas de PD e taxa de aprovação aceitável), escolhido **na validação**. O teste só **confirma** o corte, nunca serve para escolhê-lo (decisão 29). Por isso F1/recall@0,5 não entram como métricas do modelo.

## Prontidão: conferido (leitura só, 2026-12-09)
| Checagem | Resultado |
|---|---|
| Linhas | 215.257 / 46.127 / 46.127 = 307.511 ✔ |
| `id_cliente` disjunto entre as partes | ✔ |
| Taxa do alvo | 8,073% nas 3 partes ✔ |
| Colunas iguais e na mesma ordem | ✔ (128 = id, alvo, `genero`, `estado_civil` + **124 features**) |
| Tipos (nas 124 features) | 93 float, 18 int, 13 `category`; nenhum object/bool (base inteira: 93/20/15) |
| Categorias iguais nas 3 partes (fit só no treino) | ✔ (`tipo_organizacao` = 58 categorias, a maior) |
| `inf` / 365243 / colunas constantes / linhas duplicadas | 0 / 0 / 0 / 0 ✔ |
| Maior % de nulos | 83,3% (`pago_minimo_car_media_ant_media`); LightGBM trata nulos |
| Sinal de vazamento (|r| com o alvo no treino) | máximo 0,178 (`score_externo_3`), padrão desta base; nenhuma feature "perfeita" ✔ |

Pendências: **`lightgbm` não está no `.venv`** (entra no `requirements.txt`). O split está correto (estratificado, semente 42, sem fuga de ids nem de categorias). Limitação já registrada: a seleção da Etapa 2 rodou na base inteira, sem olhar o alvo (decisão 23).

## Mudanças em código existente
- `requirements.txt`: + `lightgbm`.
- `src/config.py`: docstring passa a dizer "Etapas 1 a 4"; `REPORTS_04 = reports/etapa_04`, `MODELOS = RAIZ / "models"`, `FEATURES_FORA = ["id_cliente", ALVO] + FORA_DO_MODELO` e `PARAMS_BASE` (abaixo).

## Arquivos novos
### `src/modelo.py`
- `separar(df)` → `X` (124 features, ordem fixa) e `y`. Categóricas vão como `category`, e o LightGBM as detecta sozinho.
- `treinar(treino, validacao, params)` → `lgb.LGBMClassifier(**params).fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], callbacks=[early_stopping(200), log_evaluation(0)])`. Devolve o modelo; `evals_result_` guarda a curva treino × validação.
  - A métrica vem de `metric="auc"` em `PARAMS_BASE`, **sem `eval_metric`** no `fit`. Com `eval_metric="auc"`, o LightGBM acompanha `binary_logloss` e `auc` ao mesmo tempo, e o early stopping para quando qualquer uma delas para de melhorar, então o `best_iteration` poderia vir do logloss. Isso vale também para o modelo com peso e para a Etapa 5.
  - O `eval_set` usa **os mesmos objetos** `X_tr, y_tr` do `fit`: o LightGBM chama esse conjunto de `"training"` e o deixa fora do early stopping. Registrar isso num comentário.

### `src/avaliacao.py`
- `ks(y, p)`: máximo de |TPR − FPR| (via `roc_curve`).
- `metricas(y, p)` → dict: `auc`, `gini` (2·AUC − 1), `ks`, `pr_auc` (`average_precision_score`), `brier`, `logloss`, `pd_media`, `taxa_real`.
- `decis(y, p)`: 10 faixas de PD (`qcut`): n, PD média, taxa real, % dos inadimplentes capturados (acumulado), lift. Serve ao mesmo tempo como **tabela de calibração** e **teste de ordenação** (a taxa real deve subir decil a decil).
- `por_grupo(df, p, coluna)`: para `genero`/`estado_civil`: n, AUC, PD média × taxa real (primeira checagem de justiça; a checagem completa fica para a política).

### `src/pipeline_etapa_04.py`
1. Lê as 3 partes; **não abre o teste** (só treino e validação).
2. **Referência ingênua**: AUC da validação usando só `−média(score_externo_1..3)`, com os nulos preenchidos pela mediana (`.fillna(mediana)`). 27 linhas da validação (122 do treino) têm os 3 scores nulos, e o `roc_auc_score` falha com NaN. Conferido: AUC = 0,715. O modelo precisa ganhar dela com folga.
3. **Baseline**: `treinar(..., PARAMS_BASE)`.
4. **Registro do peso**: mesmo treino com `scale_pos_weight = neg/pos`, para documentar o efeito em AUC (≈ igual) e em PD média (inflada). Não segue adiante.
5. Métricas treino × validação, decis, por grupo.
6. Importância: `gain` e `split` + **SHAP pelo próprio LightGBM** (`predict(X_va, pred_contrib=True)`, média de |contribuição|), sem dependência nova. A saída tem 125 colunas, e a última é o viés (descartar antes da média).
7. Salva:
   - `models/lgbm_baseline.txt` (`booster_.save_model`);
   - `reports/etapa_04/metricas.csv` (modelo × parte: referência, baseline, baseline com peso);
   - `reports/etapa_04/decis.csv`, `por_grupo.csv`;
   - `reports/etapa_04/importancia.csv` (feature, gain, split, shap_medio, posição, % acumulado do gain);
   - `reports/etapa_04/curva.csv` (iteração, AUC treino, AUC validação).
- Asserts: 124 features na ordem de `separar`; AUC da validação > referência. O pipeline **não carrega** `teste.parquet` (um assert não consegue provar isso; a regra fica no comentário e no RELATORIO).

### `tests/test_avaliacao.py`
DataFrames inventados: modelo perfeito → AUC 1 e KS 1; aleatório constante → AUC 0,5 e KS 0; `decis` soma n = total e a captura acumulada termina em 100%; `separar` tira id, alvo, `genero` e `estado_civil`.

### `notebooks/04_modelagem_baseline.ipynb`
ROC + KS (curvas acumuladas), curva de aprendizado (AUC treino × validação por iteração), calibração (PD média × taxa real por decil), taxa real por decil, top 30 de importância (gain × SHAP), dependência das 3–4 features principais (SHAP × valor), métricas por gênero/estado civil.

## Parâmetros do baseline (`PARAMS_BASE`)
Padrões do LightGBM, para o baseline ser honesto; só o que precisa de valor fixo:
`objective="binary"`, `metric="auc"` (único critério do early stopping), `learning_rate=0.05`, `n_estimators=10000` (o early stopping de 200 rodadas corta), `random_state=42`, `n_jobs=-1`, `verbose=-1`. O resto no padrão: `num_leaves=31`, `min_child_samples=20`, sem bagging, `feature_fraction=1`, `cat_smooth=10`, `min_data_per_group=100`.

## Métricas: o que buscar (ordem de importância)
| # | Métrica | Por quê | Uso |
|---|---|---|---|
| 1 | **AUC / Gini** | A política ordena clientes em faixas: o que importa é **ordenar** bem, sem depender de corte. É o padrão de mercado. | **Objetivo do tuning** |
| 2 | **KS** | Separação máxima entre bons e maus; métrica clássica de crédito no Brasil. | Acompanha o AUC |
| 3 | **Ordenação por decil** | A taxa real deve subir em todo decil; uma inversão indica faixa instável. | Critério de aceite |
| 4 | **Calibração** (Brier, log loss, PD × taxa real por decil) | A PD vira faixa de score: precisa estar perto da taxa real. | Critério de aceite; desempate |
| 5 | **PR-AUC** | Mostra o desempenho na classe rara (8%), que o AUC esconde. Base aleatória = 0,081. | Complemento |
| 6 | **Gap treino − validação** e `best_iteration` | Mostra sobreajuste e se o `learning_rate` faz sentido. | Diagnóstico |
| 7 | AUC e PD × taxa real por `genero`/`estado_civil` | Justiça (decisão 11). | Registro |

Não entram: acurácia (92% só prevendo "adimplente"), F1, precisão e recall@0,5, porque dependem de um corte, e o corte é da política.

Incerteza: com 3.724 inadimplentes na validação, o erro-padrão do AUC é ≈ 0,004. **Diferenças menores que ~0,002 entre modelos são ruído**: vale para o tuning e para a escolha de features.

## Leitura do diagnóstico → o que o tuning ataca
| Sinal no baseline | Leitura | Ação na Etapa 5 |
|---|---|---|
| Gap de AUC treino − validação grande (> 0,05) | sobreajuste | mais peso em `min_child_samples`, `lambda_*`, `feature_fraction` |
| `best_iteration` < 100 | `learning_rate` alto | lr menor no modelo final |
| Feature com gain e SHAP ≈ 0 | não ajuda | candidata a sair (seleção só com o treino, decisão 21; confirmar na validação) |
| Uma feature com muito mais importância que as outras | possível vazamento | investigar antes de seguir |
| Decil fora de ordem ou PD longe da taxa real | instabilidade/calibração | regularizar; calibrar na política, se preciso |
| `tipo_organizacao` muito alta em importância | categórica com 58 níveis sobreajustando | `cat_smooth`, `min_data_per_group` no espaço de busca |

## Espaço de busca da Etapa 5 (documentado agora, implementado lá)
Optuna TPE (`seed=42`), ~100 tentativas, objetivo = AUC na validação com early stopping. Durante a busca, `learning_rate = 0.05` fixo. O modelo final usa lr 0,02 com early stopping (mais árvores, ganho pequeno e estável).

| Parâmetro | Faixa | Escala | Por quê |
|---|---|---|---|
| `num_leaves` | 16–256 | log | complexidade de cada árvore |
| `min_child_samples` | 50–1000 | log | folha pequena com 8% de alvo é instável |
| `feature_fraction` | 0,3–0,9 | linear | 124 features correlacionadas; descorrelaciona árvores |
| `bagging_fraction` (+ `bagging_freq=1`) | 0,6–1,0 | linear | variância |
| `lambda_l1` | 1e-3–10 | log | regularização |
| `lambda_l2` | 1e-3–100 | log | regularização |
| `cat_smooth` | 1–100 | log | categórica de 58 níveis (decisão 25) |
| `min_data_per_group` | 50–500 | log | idem |

Fora da busca: `scale_pos_weight` (calibração), `max_depth` (`num_leaves` já controla) e `objective`/`metric` (fixos). Fica para discutir na Etapa 5: **restrição monotônica** em `score_externo_1..3` (PD cai quando o score sobe), que deixa o score explicável para a política.

## RELATORIO.md
- Nova seção **Etapa 4**: objetivo → como rodar → arquivos → prontidão (tabela acima) → baseline vs. referência → métricas → decis → importância → achados → perguntas para a Etapa 5 (incluindo monotonicidade e features candidatas a sair).
- Registro de decisões (continua do 29), cada uma com data, alternativas, motivo e fonte:
  - **30.** Etapa 4 = baseline + avaliação; tuning e teste na Etapa 5.
  - **31.** Sem peso de classe; o corte é da política, escolhido na validação e confirmado no teste.
  - **32.** Hierarquia de métricas (AUC objetivo; KS, ordenação e calibração como aceite; PR-AUC complemento; sem métricas de corte). Fonte: scikit-learn "Model evaluation"; Siddiqi, *Credit Risk Scorecards*.
  - **33.** Baseline com os padrões do LightGBM + early stopping de 200 rodadas na validação. Fonte: documentação do LightGBM, "Parameters Tuning".
  - **34.** Espaço de busca e Optuna TPE para a Etapa 5. Fonte: documentação do Optuna; LightGBM "Parameters Tuning".
  - **35.** Limitação: a validação faz early stopping e tuning (viés otimista, erro-padrão ≈ 0,004); o teste é o número honesto.

Mesmas regras de sempre: código mínimo, comentário em cada linha, tudo em português, sem commits.

## Verificação
1. `.venv\Scripts\pip install -r requirements.txt` (instala o lightgbm).
2. `.venv\Scripts\python -m pytest tests/`: tudo verde, incluindo `test_avaliacao.py`.
3. `.venv\Scripts\python -m src.pipeline_etapa_04`: termina sem erro; os asserts passam; o teste não é lido.
4. Conferir: AUC da validação > referência (esperado ≈ 0,76–0,78 nesta base; referência ≈ 0,72); decis da validação em ordem; PD média ≈ 8,1%; `metricas.csv` mostra o modelo com peso com AUC ≈ igual e PD média inflada.
5. Conferir em `curva.csv` que o `best_iteration` é o pico da AUC de validação, o que confirma que o early stopping usou só a AUC.
6. `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/04_modelagem_baseline.ipynb` sem erro.
