# Etapa 1 — Entendimento dos dados e validação das colunas originais

## Contexto
O projeto foi apagado e sobrou só `data/raw/` (8 CSVs do Home Credit traduzidos, ~2,6 GB, **sem base de teste**) e um `.venv` vazio. O usuário quer refazer em etapas pequenas, aprendendo: `.py` em forma de pipeline (comentário em cada linha), notebook só para ver gráficos, e `RELATORIO.md` na raiz atualizado a cada etapa. Nada de cache de projeto anterior. **Código mínimo**: só o necessário, sem abstrações; será revisado com o ponytail.

**Objetivo final do projeto (definido pelo usuário em 2026-12-08):** prever a inadimplência de cada cliente com o que se sabe **no dia do início do empréstimo** (dia 0), **sem usar nada do empréstimo atual como feature** (atrasos de contratos anteriores podem), e transformar a probabilidade de calote em **política de score** (faixas por cliente).

**Escopo desta etapa (decisão do usuário, 2026-12-08):** trabalhar **só com as colunas que já existem**. A etapa termina com a lista de quais colunas originais **continuam** para o modelo, com o motivo de cada decisão documentado.

Consequências para esta EDA:
- Unidade de análise = pedido atual (1 linha do treino); momento da previsão = dia 0.
- **Decisão (2026-12-08):** datas **previstas** em contrato (ex.: `dias_ate_fim_credito`) são conhecidas no dia 0 e continuam, mesmo se > 0 (funcionam como prazo/limite). Só é vazamento um **evento observado** > 0 (ex.: `dias_ate_data_final_real`, data real de fechamento). Atenção: no bureau, a data prevista pode ter sido atualizada depois do dia 0 (`dias_desde_atualizacao_credito`); isso é registrado nos achados.
- **Decisão (2026-12-08):** alvo = `tem_atraso` direto: 1 = inadimplente (dificuldade de pagamento), 0 = adimplente, como a competição Home Credit no Kaggle usa o `TARGET`. Limitação registrada: o dicionário fala em "atraso de mais de X dias em uma das primeiras Y parcelas", sem divulgar X e Y.
- Atrasos de contratos **anteriores** (antes do dia 0) podem continuar; nada do empréstimo **atual**.

Perguntas da etapa (sem modelar nada):
1. O que cada arquivo representa (linhas, colunas, % nulos).
2. Como os IDs se ligam (chave única? quantos clientes do treino têm histórico? quantos contratos por cliente?).
3. Quais períodos temos: não há datas, só dias/meses relativos ao pedido (dia 0). Medir até onde vai o histórico e contar o sentinela `365243`.
4. **Quais colunas originais continuam para o modelo** (manter / descartar / discutir, com o motivo).

Decisões do usuário: CSV → Parquet em `data/interim/` com os nomes em português; pandas + matplotlib; tudo em português.

**Decisão (2026-12-08) — só linhas ligadas ao treino:** o CSV de treino tem todos os clientes que temos (a divisão treino/validação/teste sai dele, em etapa futura). Linhas de histórico sem ligação com um `id_cliente` do treino **saem já na conversão para Parquet**, em cadeia e nesta ordem: `aplicacao_treino` → `bureau_credito` e `aplicacoes_anteriores` (filtro por `id_cliente` do treino) → `saldo_bureau_mensal` (filtro por `id_bureau` do bureau já filtrado) → `pagamentos`, `pos`, `cartao` (filtro por `id_aplicacao_anterior` das anteriores já filtradas). O nº de linhas removidas por tabela é guardado em `filtro.csv`. Todas as contas da etapa (nulos, constante, correlação) usam só as linhas que ficaram. Mais adiante haverá um Parquet final em `data/processed/` com todas as features do fit (fora desta etapa).

**Colunas principais (decisão 2026-12-08):** as listadas como "Colunas Principais"/"Coluna Crítica" no `JOINS_E_METADADOS.md` ficam em `config.COLUNAS_PRINCIPAIS`. Atenção: o md chama de `status_contrato_pos` e `status_contrato_cartao`, mas nos CSVs as duas se chamam `status_contrato` (registrar no RELATORIO).

## Validação das colunas (critérios definidos pelo usuário em 2026-12-08)
Cada coluna de cada tabela (menos os ids e o alvo) recebe **manter**, **descartar** ou **discutir**, e um motivo:

| Critério | Regra | Resultado |
|---|---|---|
| Vazamento | informação do empréstimo atual, ou coluna em `EVENTOS_OBSERVADOS` com **qualquer** valor > 0 → sai a coluna inteira (se todos ≤ 0, fica) | descartar |
| Quase constante | o valor mais frequente aparece em ≥ 99% das linhas (nulo conta como valor). Se a coluna tem > 90% de nulos, vale a regra de muitos nulos (vai para discutir) | descartar |
| Redundante | correlação de Pearson \|r\| > 0,95 com outra coluna numérica da **mesma tabela** → descarta a que tiver mais nulos (empate: a segunda na ordem do CSV) | descartar |
| Muitos nulos | > 90% de nulos | **discutir** (não sai automaticamente) |
| Nenhum dos acima | — | manter |

- **Coluna principal nunca sai automaticamente:** se cair em qualquer critério (inclusive vazamento), vai para **discutir**.
- Os critérios são medidos de forma independente (uma coluna pode cair em vários); no redundante, o par é avaliado mesmo que a outra coluna já tenha caído em outro critério.
- **Toda** coluna marcada por qualquer critério é documentada (tabela, coluna, critério, valor medido, decisão), inclusive as que caem em mais de um critério e as que ficaram em "discutir".
- O vazamento não sai de uma conta automática: a lista de colunas de evento observado (`EVENTOS_OBSERVADOS`) fica em `config.py`, escrita a partir da descrição de cada coluna no `dados_descricao_colunas.csv` (que usa os nomes originais em inglês; a correspondência é feita à mão, comentada em `config.py`). **Classificação decidida em 2026-12-08** — observados: `dias_ate_primeiro_saque`, `dias_ate_ultima_parcela_vencida` (anteriores), `dias_entrada_pagamento` (pagamentos), `dias_ate_data_final_real`, `dias_desde_atualizacao_credito` (bureau). Previstos: `dias_ate_primeira_parcela_vencida`, `dias_ultima_parcela_vencida_v1`, `dias_ate_termino` ("expected termination"), `dias_ate_fim_credito`. A tabela de treino não deve ter colunas do empréstimo atual além do alvo (é o retrato do pedido no dia 0); isso é conferido coluna por coluna.

## Estrutura (só o que esta etapa usa + pastas padrão vazias)
```
credit-risk-tcc/
├── RELATORIO.md
├── requirements.txt            # pandas, pyarrow, matplotlib, jupyter, pytest
├── .gitignore                  # já existe (ignora /data/, .venv, *.parquet): não sobrescrever
├── data/raw/ interim/ processed/(.gitkeep)
├── src/
│   ├── config.py               # caminhos, lista de tabelas, chaves, EVENTOS_OBSERVADOS
│   ├── dados.py                # converter_tudo(): CSV → Parquet filtrado em cadeia (salva filtro.csv); ler_tabela(): lê o Parquet
│   ├── eda.py                  # 5 funções pequenas: resumo, unicidade, cobertura, periodos, validar_colunas
│   └── pipeline_etapa_01.py    # roda tudo, uma tabela por vez, e salva 6 CSVs em reports/etapa_01/
├── notebooks/01_entendimento_dados.ipynb   # gráficos a partir dos CSVs e dos Parquets
├── reports/etapa_01/
└── tests/test_eda.py           # 1 teste por função com DataFrame inventado de 3 linhas
```

## Saídas do pipeline (`python -m src.pipeline_etapa_01`)
- `filtro.csv`: por tabela — linhas no CSV, linhas removidas por não ligarem ao treino, linhas no Parquet. Para `pagamentos`, `pos` e `cartao`, também quantas linhas têm `id_cliente` diferente do `id_cliente` do contrato em `aplicacoes_anteriores` (medido na conversão).
- `resumo.csv`: por tabela — linhas, colunas, % nulos, ids únicos.
- `unicidade.csv`: por tabela — a chave declarada no `JOINS_E_METADADOS.md` é única? (ex.: `id_aplicacao_anterior + numero_parcela`) + nº de linhas 100% duplicadas (`df.duplicated(subset=chave).sum()` e `df.duplicated().sum()`).
- `chaves.csv`: para cada ligação do `JOINS_E_METADADOS.md` (já filtrado) — % de pais com filhos (ex.: % de clientes do treino com bureau) e contratos por pai; órfãos devem ser 0 (confirmação do filtro).
- `periodos.csv`: min/mediana/max de cada coluna `dias_*`/`mes_relativo` + contagem de `365243` + contagem de valores > 0 + coluna `tipo` (`previsto` ou `observado`, conforme `EVENTOS_OBSERVADOS`).
- `colunas.csv`: **uma linha por coluna** — tabela, coluna, tipo (numérica/categórica), % nulos, principal (sim/não), % nulos, % do valor mais frequente, coluna mais correlacionada e o \|r\|, critérios em que caiu, decisão (manter/descartar/discutir), motivo.

## Notebook `01_entendimento_dados.ipynb` (seções em ordem)
0. **Colunas principais primeiro**: lista de `config.COLUNAS_PRINCIPAIS` e o resultado delas em `colunas.csv`; nas seções seguintes elas aparecem antes das demais.
1. **Head de todas as bases**: laço sobre `config.TABELAS` que carrega **uma tabela por vez** com `ler_tabela()`, mostra `display(df.head())` e libera com `del df` (as 8 juntas ocupam vários GB).
2. **Análise numérica por base**: `df.drop(columns=colunas id_*).describe().T` (ids ficam de fora: média de um código não significa nada), com uma célula de markdown sobre o que chama atenção (dias positivos, `365243`, valores extremos).
2b. **Análise categórica por base**: `df.describe(include="object").T` (nº de categorias, a mais comum e sua frequência).
3. **Chaves e cobertura**: barras a partir de `chaves.csv`; histograma de contratos por cliente (`value_counts` do `id_cliente`, só contagem).
4. **Períodos**: histogramas das colunas de tempo lidos do Parquet, uma tabela por vez.
5. **Alvo**: taxa de `tem_atraso` (1 = inadimplente).
6. **Validação das colunas**: a partir de `colunas.csv` — contagem de manter/descartar/discutir por tabela, barras de % nulos (linha em 90%), barras de % do valor mais frequente (linha em 99%) e mapa de correlação só dos pares com \|r\| > 0,95.

## RELATORIO.md (seção Etapa 1)
Objetivo → como rodar → o que é cada arquivo → mapa de chaves com números → períodos → **validação das colunas** (os critérios, a contagem por tabela e uma tabela com **todas** as colunas descartadas ou em discussão: tabela, coluna, critério, valor medido, motivo; a lista completa fica em `reports/etapa_01/colunas.csv`) → achados → perguntas para o usuário (as colunas em "discutir", validação sem datas, sentinelas, clientes sem histórico).

## Regras
- Comentário em cada linha; sem commits.
- RELATORIO.md abre com a seção "Objetivo do projeto" (texto acima).
- RELATORIO.md tem uma seção **"Registro de decisões"**, uma entrada por decisão, cada uma com: data, o que foi decidido, alternativas consideradas, motivo e **fonte para verificação**. Entradas desta etapa, em **ordem do pipeline** (não da conversa):
  1. Objetivo: previsão no dia 0 do empréstimo + política de score
  2. Escopo da Etapa 1: só colunas originais, sem features novas nem união de tabelas
  3. Ambiente: pandas + matplotlib; código e comentários em português
  4. Leitura: CSV → Parquet em `data/interim/`, nomes em português (fonte: documentação pandas `to_parquet` / Apache Parquet)
  4b. Filtro: só linhas ligadas a um `id_cliente` do treino, em cadeia, já no Parquet (alternativa: manter tudo e filtrar só na análise)
  5. Perfil: checar chaves compostas e duplicatas; resumo numérico sem ids e resumo categórico
  6. Períodos: só informação conhecida até o dia 0; datas previstas em contrato continuam mesmo se > 0; eventos observados > 0 são vazamento; atrasos de contratos anteriores podem ficar, nada do empréstimo atual (conceito de vazamento de dados / data leakage)
  7. Alvo = `tem_atraso` binário (1 inadimplente, 0 adimplente), como na competição Kaggle Home Credit Default Risk; alternativa descartada: reconstruir 60/90 dias (fontes: `dados_descricao_colunas.csv` linha TARGET; página de dados da competição no Kaggle)
  8. Validação das colunas: vazamento, quase constante (≥ 99%) e redundante (\|r\| > 0,95) descartam; > 90% de nulos vai para discussão; relação com o alvo fica para depois; > 90% de nulos prevalece sobre quase constante; coluna principal cai em discutir em vez de sair; evento observado com qualquer valor > 0 tira a coluna inteira (alternativas: descartar por nulos > 60%, descartar por IV < 0,02; fontes: documentação pandas `DataFrame.corr` e `value_counts`; scikit-learn `VarianceThreshold` como referência do critério de quase constante)
  - Nas etapas seguintes, cada nova decisão entra na posição do pipeline a que pertence.
- Ao fim: pausar, apresentar os achados e a lista de colunas em "discutir" para o usuário decidir antes da Etapa 2.

## Verificação
1. `.venv\Scripts\pip install -r requirements.txt`
2. `.venv\Scripts\python -m pytest tests/`
3. `.venv\Scripts\python -m src.pipeline_etapa_01` → Parquets filtrados em `data/interim/`, 6 CSVs em `reports/etapa_01/`.
4. `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/01_entendimento_dados.ipynb` sem erro.
5. Conferir que toda coluna de `colunas.csv` com decisão diferente de "manter" aparece na tabela do RELATORIO.
6. Conferir em `chaves.csv` que não há órfãos e que nenhuma coluna principal ficou como "descartar".
