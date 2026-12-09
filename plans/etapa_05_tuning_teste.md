# Etapa 5: tuning, modelo final e leitura única do teste (`credit-risk-dev`)

## Contexto
A Etapa 4 deixou três coisas: o baseline LightGBM (114 features, AUC 0,7786 na validação), um gap treino−validação de **0,112**, que é o alvo principal, e o espaço de busca já fixado (decisão 34). A Etapa 5 faz quatro coisas:
- o tuning com Optuna;
- o modelo final, com a decisão sobre a restrição monotônica;
- a comparação com o baseline;
- a leitura única do teste.

## Decisões do usuário (2026-12-09)
- **Busca:** Optuna TPE, `seed=42`, 100 tentativas. O objetivo é o AUC na validação, com early stopping de 200 rodadas (o `modelo.treinar` que já existe). O lr fica em 0,05 durante a busca. As faixas são as da decisão 34, com `bagging_freq=1`.
- **Gap:** entre as tentativas a menos de 0,002 do melhor AUC, vence a de **menor gap treino−validação**. O AUC de treino sai de graça de `evals_result_["training"]["auc"][best_iteration-1]` e vai para `trial.set_user_attr`.
- **Modelo final:** os parâmetros escolhidos, com lr 0,02 e early stopping na validação.
- **Ruído:** um ganho menor que 0,002 de AUC não conta.
- **Calibração:** só medida (Brier, log loss, PD × taxa real por decil). Calibrar fica para a política.
- **Baseline × final:** comparados na validação e no teste. O baseline já está congelado, então a leitura dele no teste também é honesta.
- **Corte:** fica para a política. A Etapa 5 lê o teste sem corte. Para a política não precisar de outra leitura, o script do teste **salva as PDs do teste** (final e baseline) em `models/preds_teste.parquet`. A política escolhe o corte na validação e só o confirma nesse arquivo, sem rodar o modelo de novo.

- **Final × baseline dentro do ruído:** se o final ganhar menos de 0,002 de AUC, ele continua sendo o modelo adotado, porque o ganho está no gap menor. O resultado entra como achado.

## Restrição monotônica: decido eu
Treino o modelo final (lr 0,02) duas vezes: sem a restrição e com `monotone_constraints=-1` em `score_externo_1..3` (`monotone_constraints_method="advanced"`). **A restrição é adotada se custar menos de 0,002 de AUC na validação.** Dentro do ruído, ganha a explicabilidade para a política. As duas versões entram em `metricas.csv`, e a escolha vira uma decisão no RELATORIO.
- O `monotone_constraints` é uma **lista na ordem das 114 colunas**, e não um dict: `[-1 if c in config.MONOTONAS else 0 for c in X.columns]`.

## Código: mínimo, reaproveitando `modelo.treinar`, `separar` e `avaliacao.*`
- `requirements.txt`: + `optuna`, que **ainda não está no `.venv`** (instalar).
- `src/config.py`: a docstring passa a dizer "Etapas 1 a 5". Entram `REPORTS_05`, `N_TENTATIVAS = 100`, `LR_FINAL = 0.02`, `MONOTONAS` (os 3 scores) e `RUIDO_AUC = 0.002`.
- `src/modelo.py`: + `espaco(trial)` → dict com os 8 parâmetros e `bagging_freq=1`.
- `src/pipeline_etapa_05.py` **não lê o teste**:
  1. Roda o Optuna (cada tentativa chama `treinar` com `{**PARAMS_BASE, **espaco(t)}`) e salva `trials.csv` (`numero` da tentativa, parâmetros, AUC de validação, AUC de treino, gap, best_iteration). Usa `optuna.logging.set_verbosity(optuna.logging.WARNING)`.
  2. Escolhe a tentativa pelo desempate do gap. Salva `importancia_hiper.csv` com `optuna.importance.get_param_importances(study)`, porque o notebook só lê CSVs e o `study` não é guardado.
  3. Treina o final sem e com monotonia, aplica a regra da monotonia e salva `models/lgbm_final.txt`.
  4. Gera `metricas.csv` com as linhas baseline, final e final_monotono × treino/validação, mais gap e best_iteration. O baseline é **carregado de `lgbm_baseline.txt`**, sem treinar de novo.
  5. Gera `decis.csv`, `importancia.csv` (gain + SHAP via `pred_contrib`, como na Etapa 4, sem o pacote `shap`), `curva.csv` e `por_grupo.csv` (validação, para comparar com a Etapa 4; decisão 37: só registrar).
  6. Asserts: 114 features; o AUC de validação do final não fica abaixo do baseline menos 0,002.
- `src/pipeline_etapa_05_teste.py` é a **única leitura do teste**:
  1. **Guarda contra releitura, na primeira linha útil e antes de ler o teste:** sai com erro se `teste_metricas.csv` já existir. O CSV só é escrito no fim, então se o script quebrar no meio dá para rodar de novo.
  2. Carrega `lgbm_final.txt` e `lgbm_baseline.txt` com `lgb.Booster(model_file=...)`. **Antes de abrir o teste**, prevê a validação e faz um assert de que o AUC bate com `metricas.csv` (tolerância 1e-6). Isso pega um erro de categorias ou um modelo salvo errado sem gastar a leitura única.
  3. Lê o teste, calcula as PDs e depois `metricas`, `decis` e `por_grupo` dos dois modelos.
  4. Salva `reports/etapa_05/teste_metricas.csv`, `teste_decis.csv`, `teste_por_grupo.csv` e `models/preds_teste.parquet`. O parquet tem as colunas `id_cliente`, `tem_atraso`, `pd_final` e `pd_baseline`. Ele não leva `genero`/`estado_civil`: se a política precisar, ela junta pelo id.
- `tests/test_avaliacao.py`: + teste de `espaco` com `optuna.trial.FixedTrial`. Ele confere os 8 nomes da tabela e `bagging_freq=1`. Os nomes primários do LightGBM (`lambda_l1`, `feature_fraction`, `bagging_fraction`...) têm precedência sobre os padrões do sklearn, então funcionam.
- `notebooks/05_tuning_teste.ipynb`: histórico do Optuna (pela coluna `numero` de `trials.csv`), importância dos hiperparâmetros (lida de `importancia_hiper.csv`), AUC × gap das tentativas, gap antes × depois, curva de aprendizado do final e decis de validação × teste.
- `RELATORIO.md`:
  - Seção **Etapa 5**: objetivo, como rodar, arquivos, busca, escolha, monotonia, baseline × final, teste, achados e perguntas para a política.
  - Decisões a partir da **38**: Optuna e desempate pelo gap; lr final; monotonia; calibração só medida; baseline também no teste; corte adiado e PDs do teste salvas.
  - Atualizar a resposta da pergunta 1 da Etapa 4 (monotonia).
- Regras de sempre: comentário em cada linha, português, sem commits.

## Verificação
1. `.venv\Scripts\pip install -r requirements.txt`, depois `.venv\Scripts\python -m pytest tests/` tudo verde.
2. `.venv\Scripts\python -m src.pipeline_etapa_05` (~1–2 h, 100 treinos de cerca de 30–60 s). Conferir que o gap ficou bem abaixo de 0,112 (a referência é o limite de atenção de 0,05 do achado 1 da Etapa 4, só como leitura e sem assert). Conferir também que o AUC do final é maior ou igual ao do baseline menos 0,002, que `trials.csv` tem 100 linhas e que `importancia_hiper.csv` existe.
3. `.venv\Scripts\python -m src.pipeline_etapa_05_teste`, uma única vez. O assert do AUC de validação dos modelos recarregados tem que passar antes de o teste ser lido. Uma segunda chamada tem que falhar de propósito (dá para conferir sem rodar, lendo a guarda).

## Fora do escopo
Storage SQLite e retomada do Optuna, pruning, validação cruzada e calibração (fica para a política).
4. `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/05_tuning_teste.ipynb` (o notebook lê os CSVs e **não** o `teste.parquet`).
