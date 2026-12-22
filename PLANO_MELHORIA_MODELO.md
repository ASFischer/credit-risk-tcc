# Melhoria do modelo com as features da solução vencedora do Home Credit (Kaggle)

## Context
O relato da equipe vencedora (1º lugar, mesmo dataset) mostra que o ganho veio das **features**, não do
tuning nem do ensemble (média dos 3 melhores modelos individuais já ganharia). Hoje: AUC 0,787 com 114
features e um LightGBM; o melhor LGBM único deles ~0,80. Lacunas concretas:
- `preco_bens` (treino e anteriores) e `valor_emprestimo` (anteriores) descartados por |r|>0,95 na Etapa 1,
  mas razões/diferenças entre eles estão entre as features mais fortes dos vencedores.
- Agregados só sobre o histórico inteiro: sem janelas recentes, sem "último pedido".
- Faltam razões de negócio: taxa de juros implícita, anuidade ÷ maior parcela, combinações de score externo.
- Sem feature de vizinhança (média do alvo dos 500 vizinhos, out-of-fold).

Decisões do usuário (2026-12-21):
- **Um único LightGBM** (com monotonia) + features novas; sem ensemble.
- **Sem nada "v2"**: as mudanças entram **por cima** do pipeline atual (mesmos módulos, notebooks,
  `reports/etapa_0N/`, `models/lgbm_final.txt`), só na branch `dev`. O estado anterior fica na `main`/histórico do git.
- O teste é lido de novo (segunda leitura), com todas as escolhas feitas antes em treino/validação;
  o README registra que houve uma leitura anterior e os números dela.
- [PLANO_EVOLUCAO.md](PLANO_EVOLUCAO.md) não é alterado.

Decisões da revisão do plano (2026-12-21):
- **Vizinhos ficam.** A feature é lida como um **perfil de cliente** (taxa de inadimplência de quem tem scores
  externos e prazo parecidos), não como "recusa por causa de outros". Se pesar no SHAP, estudar esse perfil
  (quais combinações de score/prazo concentram os maus) fica como evolução registrada no README.
- **`regiao_id` sai do plano** (nem categórica, nem em bins): bins de `populacao_relativa_regiao` não acrescentam
  nada a uma árvore, que já corta o número em faixas; a identidade da região (o que a categórica traria) é
  justamente o que os bins apagam; e `rating_regiao_cliente` (1–3) já é o agrupamento de regiões do próprio banco.
- Sem meta numérica para o teste antes de vê-lo: o critério é o da validação (Verificação, item 4).

## Passo 0 — Branch `dev`
- Já feito: `dev` = `main` em `179db29` (`git log dev..main` vazio) e este plano está na raiz.
- Commits por etapa na `dev`. Sem push nem PR sem pedir.

## Passo 1 — Colunas que voltam (`src/config.py`)
- `VOLTAM += ["preco_bens", "valor_emprestimo"]` (mecanismo existente em `tratamento.colunas_mantidas`,
  `src/tratamento.py:13`; `valor_emprestimo` já está no treino, então volta nos anteriores).
  O `eda.validar_colunas` da base agregada (|r| > 0,95, `src/eda.py:67`) vai **descartar de novo** o `preco_bens`
  bruto (r = 0,987 com `valor_emprestimo`): esperado, só as razões importam. O mesmo filtro vai cortar uma de
  cada par muito parecido entre as features novas (últimos 3 × 5, janelas 180 × 365) pela regra de "mais nulos"
  (`src/eda.py:68`), não pela força preditiva: aceito e registrado no `features.csv`.
- Constantes novas: `N_FOLDS = 5`, `N_VIZINHOS = 500`, `JANELAS_DIAS = [90, 180, 365]`, `ULTIMOS_N = [3, 5]`.

## Passo 2 — Features novas em `src/features.py` (mesmo módulo, mesmo pipeline)
Funções novas no padrão das existentes, reusando `agregar` (que já registra a descrição para o `features.csv`) e `dividir`:
- **Razões do dia 0** (estende `features_treino`): `credito_bens = valor_emprestimo ÷ preco_bens`,
  `entrada_bens = preco_bens − valor_emprestimo`, `score_ext_media/min/produto`,
  `credito_score3 = credito_renda ÷ score_externo_3`.
- **Anteriores recentes** (estende `agregar_anteriores`): ordenar por `[dias_ate_decisao, id_aplicacao_anterior]`
  com `kind="stable"` (há vários pedidos no mesmo dia; sem desempate o "último" não reproduz); média/máx dos últimos
  3 e 5 pedidos; categorias do último pedido (tipo de contrato, combinação de produto, canal, status) como
  categóricas; `recebeu_vs_pediu = valor_emprestimo ÷ valor_aplicacao`;
  **taxa de juros implícita** ≈ `(valor_anuidade × qtd_pagamentos ÷ valor_emprestimo − 1) ÷ (qtd_pagamentos/12)` (média e último);
  aproximação de juros simples (ignora amortização), descrita como "aproximada" no `features.csv`; divisões via `dividir`.
- **Parcelas recentes** (estende `agregar_pagamentos`): mesmos agregados filtrados por `dias_parcela ≥ −90/−180/−365`;
  `pago − esperado` (média) nos últimos 1000 dias.
- **`anuidade_maior_parcela`** = `valor_anuidade` (pedido atual) ÷ máximo de `valor_parcela_esperado` do cliente:
  não cabe em `agregar_pagamentos` (por contrato, não vê o treino); o máximo sobe por contrato → cliente via
  anteriores e a razão é calculada **depois de `montar_base`** (`src/features.py:161`).
- **Bureau recente** (estende `agregar_bureau`): `dias_desde_credito` do crédito ativo mais recente;
  dívida ÷ crédito só dos ativos; contagem/soma dos créditos dos últimos 365 dias.
- Mantém `tratamento.checar_eventos` (vazamento) em todas as tabelas.

## Passo 3 — Vizinhos com o alvo em `src/split.py` (depois da divisão)
- Função `vizinhos_alvo(treino, outros)`: `sklearn.neighbors.NearestNeighbors` sobre
  [score_externo_1..3, anuidade_credito] padronizados (nulos → mediana do treino).
  Treino: **out-of-fold** com `StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEMENTE)`; validação/teste:
  vizinhos no treino inteiro.
- Os folds são gerados **uma vez** e reusados na ablação (Passo 4): com folds diferentes, linhas de treino da
  ablação carregariam o alvo das linhas de validação do fold (vazamento).
- Consulta em lotes guardando só a média (215k consultas × 500 vizinhos ≈ 860 MB só de índices).
- Grava a coluna `vizinhos_alvo_media` nos `treino/validacao/teste.parquet` já gerados pelo pipeline do split.
- Conferir média/desvio da coluna nas três partes (OOF usa 80% do treino; validação/teste usam 100%).

## Passo 4 — Seleção e modelo (`src/modelo.py`, mesmos comandos)
- Novo modo `python -m src.modelo ablacao`: parâmetros do baseline, adiciona os grupos (dia 0 → anteriores →
  parcelas → bureau → vizinhos) e mede AUC em CV 5-fold no treino (reusa `treinar`); grupo fica se melhorar
  em ≥ 4 de 5 folds → `reports/etapa_04/ablacao.csv`. Grupos rejeitados saem em `config` (mesmo estilo de `REMOVIDAS_ETAPA_04`).
  Ablação gulosa e dependente da ordem: registrar isso no README.
- Trocar os números fixos: `assert X_tr.shape[1] == 114` e a docstring de `separar` (`src/modelo.py:15,82`) pelo nº
  novo; `assert restricao.count(-1) == 3` (`src/modelo.py:512`) por `len(config.MONOTONAS)`.
- `REMOVIDAS_ETAPA_04` precisa existir inteira na base (`src/features.py:231`), então a ordem é:
  features → split → ablação → baseline → atualiza `REMOVIDAS_ETAPA_04` (gain 0 / |SHAP| < 0,0001)
  → **features → split → baseline de novo** → tuning.
- Tuning completo de novo (decisão do usuário; 100 tentativas Optuna, ~1h–1h45, rodar em background).
- Monotonia: `MONOTONAS` + `score_ext_media`, `score_ext_min`, `score_ext_produto` (−1); `credito_score3` é
  monótona **crescente** (+1), então a restrição passa a aceitar os dois sentidos.
- Sobrescreve `models/lgbm_final.txt` e `reports/etapa_04/`, `reports/etapa_05/`.

## Passo 5 — Segunda leitura do teste e política
- Remover na `dev` `reports/etapa_05/teste_*.csv` (senão `src.avaliacao` só "confere a reprodução") e rodar `python -m src.avaliacao`.
- `python -m src.politica` → atualiza `reports/etapa_06/`.
- **Valor de negócio**: comparar com os números da leitura anterior (`git show main:reports/etapa_05/teste_metricas.csv`
  e `main:reports/etapa_06/curva_aprovacao.csv`): AUC/KS/Brier, inadimplência dos aprovados a 60% de aprovação
  (hoje 2,8%), % de aprovação mantendo 2,8% de inadimplência, % dos maus em D+E.
- **Justiça**: comparar `por_grupo.csv` / `teste_por_grupo.csv` (gênero, estado civil) antes × depois; o vizinho
  pode agir como proxy de grupo.
- README: atualizar números (114 features em `README.md:50` e `:91` → nº novo, tabelas), seção sobre o perfil de vizinhos, nota da segunda leitura do teste com os
  números anteriores, e a tabela antes × depois. Re-executar notebooks 02–07 para os gráficos.

### Fora do escopo (e por quê)
Stacking, NN/DAE, XGB/CatBoost (ganho ~0,001, perde explicabilidade); seleção forward com Ridge
(só compensa com milhares de features); adversarial validation e imputação de scores externos (não se aplicam / não ajudaram).

## Arquivos
- Alterados: `src/config.py`, `src/features.py`, `src/split.py`, `src/modelo.py`, `tests/test_features.py`,
  `tests/test_split.py`, `README.md`, notebooks 02–07, `reports/etapa_0N/*`, `models/lgbm_final.txt`.
- Novo: `PLANO_MELHORIA_MODELO.md`, `reports/etapa_04/ablacao.csv`.
- Reusados sem mudança: `features.agregar/dividir`, `tratamento.limpar/checar_eventos`, `split.aplicar_categorias`,
  `modelo.treinar/importancia/espaco`, `avaliacao.*`, `politica.*`.

## Verificação
1. `pytest tests/` verde; testes novos com DataFrames pequenos: janela recente pega só as linhas certas,
   "último pedido" é o de maior `dias_ate_decisao`, taxa de juros bate com caso calculado à mão,
   vizinhos OOF nunca usam o fold do próprio cliente, cliente sem scores recebe a mediana,
   empate de `dias_ate_decisao` escolhe sempre o mesmo pedido.
2. Pipeline completo do README roda na ordem (`eda → features → split → modelo ablacao/baseline/tuning → avaliacao → politica`).
3. `id_cliente` único e mesmas partições de antes (mesma semente → mesmos ids em treino/validação/teste).
4. AUC de validação > 0,7843 (anterior) por mais que `RUIDO_AUC`. Sem meta para o teste: o 0,80 do Kaggle usou
   centenas de features e 100% dos 307k clientes; aqui o treino é 70% de uma base filtrada na Etapa 1.
5. `python -m src.avaliacao` de novo → "reprodução conferida".
