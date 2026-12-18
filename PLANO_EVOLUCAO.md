# Evolução do credit-risk-tcc: de TCC a produto de crédito na AWS

## Context
O projeto hoje termina em um modelo LightGBM (`models/lgbm_final.txt`, AUC 0,787) + política de score/faixas
([src/politica.py](src/politica.py)), tudo rodado localmente por notebooks e `python -m src.*`.
Para o portfólio, falta mostrar o modelo **em uso**: servido, visível numa página, implantado em cloud,
monitorado e alimentado por um pipeline de dados. O usuário quer cobrir os três perfis (Cientista de
Dados, ML Engineer, Engenheiro de Dados), na **AWS**, sem prazo fixo. Por isso o plano é em **fases
independentes**: cada uma termina com algo publicado e uma linha de currículo, e pode-se parar em qualquer uma.

Princípio: reaproveitar `src/` como está (funções já separadas do pipeline em `if __name__ == "__main__"`),
sem reescrever a modelagem. Custo AWS alvo: ~US$0–15/mês (free tier + serviços serverless).

Restrição: os dados do Kaggle (Home Credit) não podem ser redistribuídos → nada de dados brutos em bucket
público ou no repositório; a demo usa só as features já processadas de uma amostra do teste.

---

## Fase 1 — API de scoring (ML Engineer) · base de tudo
- Novo pacote `app/` com **FastAPI**:
  - `POST /score`: recebe as 114 features (JSON) → PD, score, faixa, decisão.
  - `GET /clientes/{id}`: score de um cliente de uma amostra do teste (parquet pequeno de features, sem alvo).
  - `GET /health`, `GET /modelo` (versão, métricas do `reports/etapa_05/teste_metricas.csv`).
- Reusar: `politica.score`, `politica.faixas`, `config.REGRA`; categorias via `split.aplicar_categorias`
  com `reports/etapa_03/categorias.csv`; ordem das colunas igual à do treino (assert já existe em `src/modelo.py:82`).
- Validação de entrada com **Pydantic** (fronteira de confiança: tipos, faixas, colunas obrigatórias).
- Testes: `tests/test_api.py` com `fastapi.testclient` (1 cliente conhecido → PD igual à de `preds_teste.parquet`).
- `Dockerfile` (python:3.12-slim + lightgbm) e `docker compose up` local.

## Fase 2 — Explicabilidade + página web (Cientista de Dados)
- `POST /explicar`: contribuições SHAP por cliente com `booster.predict(X, pred_contrib=True)`
  (mesmo método de `src/modelo.py:47`, sem nova dependência) → top 5 motivos que sobem/descem a PD
  ("reason codes", exigidos em crédito).
- Página web (HTML + JS puro servida pelo próprio FastAPI, ou **Streamlit** se preferir velocidade):
  1. **Consulta de cliente**: escolhe um id da amostra → score, faixa, gauge e motivos.
  2. **Simulador**: sliders nas ~10 features mais importantes (`reports/etapa_05/importancia.csv`) → PD ao vivo.
  3. **Política**: curva de aprovação (`reports/etapa_06/curva_aprovacao.csv`) com corte ajustável
     → % aprovados × inadimplência dos aprovados (trade-off de negócio).
  4. **Justiça**: tabela de `teste_por_grupo.csv` (gênero/estado civil).

## Fase 3 — Deploy na AWS + CI/CD (ML Engineer / Cloud)
- Imagem no **ECR**, servida por **AWS App Runner** (container sem gerenciar servidor; alternativa mais
  barata: **Lambda + API Gateway** com Mangum). Modelo e amostra no **S3** (privado), lidos no startup.
- **GitHub Actions**: `pytest` em todo PR; no merge em `main`, build → push ECR → deploy App Runner
  (autenticação por **OIDC**, sem chave de acesso guardada no GitHub).
- Infra como código com **Terraform** (`infra/`): S3, ECR, App Runner, IAM com permissão mínima, budget alarm.
- Logs/métricas no **CloudWatch** (latência, erros, contagem por faixa).
- README ganha link da demo pública + diagrama de arquitetura.

## Fase 4 — Pipeline de dados na AWS (Engenheiro de Dados)
- CSVs brutos no S3 (`raw/`) → **Parquet particionado** (`interim/`, `processed/`) — mesmas etapas de
  `src/eda.py`, `src/tratamento.py`, `src/features.py`, `src/split.py`, agora lendo/gravando S3
  (só trocar `config.RAW/INTERIM/PROCESSED` por caminhos `s3://` via variável de ambiente; pandas + pyarrow já leem S3 com `s3fs`).
- Orquestração: **AWS Step Functions** chamando um job em container (ECS Fargate ou AWS Batch) por etapa,
  ou **Prefect/Airflow** local se quiser mostrar a ferramenta. Recomendo Step Functions (fica tudo AWS).
- Catálogo com **Glue Data Catalog** + consultas SQL no **Athena** sobre as tabelas processadas
  (ex.: taxa de inadimplência por faixa direto em SQL).
- Qualidade de dados: checagens já existentes (`tratamento.checar_eventos`, unicidade de chaves da etapa 1)
  viram passo do pipeline que falha a execução se quebrar.

## Fase 5 — MLOps: registro, monitoramento e retreino
- **MLflow** (local ou em EC2 pequena / SageMaker Experiments) registrando o tuning de `src/modelo.py`
  (params, métricas, artefato) → versão do modelo servida = versão registrada.
- **Monitoramento de drift**: cada chamada à API grava (features, PD, faixa) em S3/Athena; job diário
  calcula **PSI** por feature e da distribuição de score contra o treino → alerta no CloudWatch/SNS
  se PSI > 0,25. Métrica padrão de bancos, boa de explicar em entrevista.
- **Simulação de produção**: script que envia o conjunto de teste em "lotes mensais" (com um lote
  artificialmente deslocado) para mostrar o alerta disparando.
- Retreino disparado pelo Step Functions quando o drift alerta; novo modelo só é promovido se o AUC na
  validação não cair mais que `config.RUIDO_AUC` (regra champion/challenger).

## Fase 6 (opcional) — Diferenciais
- Comparar com **regressão logística + WoE/IV** (scorecard clássico de bancos) e documentar o ganho do LightGBM.
- **Otimização de lucro** da política: escolher o corte maximizando receita − perda esperada (PD × LGD × EAD).
- Assistente LLM na página que explica a decisão em linguagem natural a partir dos reason codes (Claude API).
- Artigo no Medium/LinkedIn contando o projeto ponta a ponta, com o diagrama da arquitetura.

---

## Linhas de currículo resultantes (exemplo)
- "Implantei modelo de risco de crédito (LightGBM, AUC 0,79) como API FastAPI em container na AWS
  (App Runner, ECR, S3), com IaC em Terraform e CI/CD via GitHub Actions."
- "Construí pipeline de dados serverless (S3, Step Functions, Glue, Athena) processando 8 tabelas e 300 mil clientes."
- "Monitoramento de drift com PSI e retreino automático champion/challenger; explicabilidade por SHAP (reason codes)."

## Arquivos críticos
- Novos: `app/main.py`, `app/schemas.py`, `app/static/` (página), `Dockerfile`, `.github/workflows/ci.yml`,
  `infra/*.tf`, `tests/test_api.py`, `pipelines/` (Fase 4), `monitoramento/psi.py` (Fase 5).
- Alterados (mínimo): [src/config.py](src/config.py) (caminhos por variável de ambiente), `requirements.txt`
  (fastapi, uvicorn; `s3fs`, `mlflow` só nas fases que usam), [README.md](README.md).
- Reusados sem mudança: [src/politica.py](src/politica.py), [src/split.py](src/split.py), [src/modelo.py](src/modelo.py), [src/avaliacao.py](src/avaliacao.py).

## Verificação (por fase)
1. `pytest tests/` verde; `docker compose up` e `curl POST /score` com um cliente do teste → PD bate com `models/preds_teste.parquet` (< 1e-6).
2. Página abre local; soma das contribuições SHAP + viés = log-odds da PD (checagem em teste).
3. URL pública do App Runner responde `/health`; PR com teste quebrado é bloqueado pelo Actions; `terraform plan` limpo.
4. Execução do Step Functions gera os mesmos `reports/etapa_0N/*.csv` que a versão local (diff vazio).
5. Lote deslocado dispara o alerta de PSI; retreino só promove modelo que passa na regra.

## Ordem sugerida
Fase 1 → 2 → 3 entregam a demo pública (o que mais pesa em portfólio). Fases 4 e 5 depois, em qualquer ordem.
Começar implementando a Fase 1 após aprovação.
