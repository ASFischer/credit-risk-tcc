# Etapa 3 — Divisão treino/validação/teste

## Contexto
A Etapa 2 gerou `data/processed/base_modelo.parquet` (307.511 clientes × 128 colunas: `id_cliente`, `tem_atraso`, `genero`, `estado_civil` + 124 features; 8,07% de inadimplentes; 13 categóricas `category`, o resto numérico). Agora a base é dividida, e **toda transformação é fitada só no treino** e depois aplicada na validação e no teste.

Decisões do usuário em 2026-12-09 (respostas às perguntas da Etapa 2):
1. **Divisão 70/15/15**, aleatória e estratificada pelo alvo (confirma a decisão 22; limitação: sem teste fora do tempo).
2. **Só LightGBM** vai usar os arquivos. Árvore só usa a ordem dos valores: **não precisa** de padronização, imputação nem corte de extremos (o achado 5, `pago_minimo`, não importa). A única transformação fitada no treino é a das **categóricas**: as categorias ficam fixas pelo treino e as nunca vistas nele viram `"outros"`. **Sem agrupar as raras** (revisão de 2026-12-09, decisão do usuário): juntar < 1% colocaria 38 das 57 categorias de `tipo_organizacao` (13,3% das linhas) num só grupo e misturaria em `tipo_renda` "Desempregado"/"Licença maternidade" (alto risco) com "Empresário"/"Estudante"; o LightGBM já protege contra categoria pequena (`min_data_per_group=100`).
3. **Flags de última aplicação:** aceitar o descarte e ficar só com o nº de pedidos. Nota para o RELATORIO: a flag não diz *se houve* pedido, mas *se aquele pedido foi o último* do contrato/dia. Como 99,5% são 1, a soma por cliente é praticamente o nº de pedidos (|r| = 0,998), e o nº de pedidos já carrega a informação. **Sem mudança na Etapa 2.**
4. **`sem_emprego`:** aceitar o descarte. **Colunas não agregadas:** ficam para depois da 1ª modelagem. As duas vão para o RELATORIO com **o porquê e como foram calculadas** (pedido do usuário).
5. **Validação para ajuste, teste uma vez** (revisão de 2026-12-09): early stopping e hiperparâmetros só na validação; o teste é lido uma única vez, com o modelo final.

Mesmas regras de sempre: código mínimo, comentário em cada linha, tudo em português, sem commits, decisões no RELATORIO na ordem do pipeline.

## Mudanças em código existente
- `requirements.txt`: + `scikit-learn` (`train_test_split` com `stratify`).
- `src/config.py`: `REPORTS_03 = reports/etapa_03`, `SEMENTE = 42`, `PROPORCOES = (0.70, 0.15, 0.15)`.

## Arquivos novos
### `src/split.py`
- `dividir(base)`: dois `train_test_split(..., stratify=alvo, random_state=SEMENTE)`. O 1º separa 70% / 30%; o 2º divide os 30% ao meio (15% / 15%). Devolve `treino, validacao, teste`.
- `ajustar_categorias(treino, colunas)`: **só no treino**. Para cada categórica, todas as categorias vistas no treino (sem corte por frequência) → `{coluna: list(treino[c].dropna().unique())}`.
- `aplicar_categorias(df, categorias)`: valor fora da lista (nunca visto no treino) vira `"outros"`; nulo continua nulo; o tipo `category` fica com as categorias do treino + `"outros"`, **iguais nas 3 partes** (o LightGBM depende disso). É uma linha por coluna: `astype(object).where(isin | isna, "outros")` + `pd.Categorical(categories=lista + ["outros"])`. O `astype(object)` é obrigatório: `where` com `"outros"` numa coluna `category` dá `TypeError`, porque `"outros"` não está entre as categorias.
- Fica fora do agrupamento: `genero` e `estado_civil` (não são features; ficam só para a checagem de justiça).

### `src/pipeline_etapa_03.py`
Lê `base_modelo.parquet` → `dividir` → `ajustar_categorias(treino)` → `aplicar_categorias` nas 3 partes → asserts → salva:
- `data/processed/treino.parquet`, `validacao.parquet`, `teste.parquet` (mesmas 128 colunas da base);
- `reports/etapa_03/divisao.csv`: parte, linhas, % da base, inadimplentes, taxa do alvo, % de cada `genero` (confirma que a checagem de justiça não terá uma parte desbalanceada);
- `reports/etapa_03/categorias.csv`: coluna, categoria, % no treino, mais uma linha por coluna com o nº de valores nunca vistos (→ `"outros"`) na validação e no teste. Documenta o fit e permite reaplicar em dados novos.

Asserts: `id_cliente` sem repetição entre as partes; soma das linhas = 307.511; taxa do alvo em cada parte a ±0,1 p.p. da base; categorias iguais nas 3 partes.

### `tests/test_split.py`
DataFrames inventados: proporções 70/15/15 e mesma taxa do alvo (base de ~200 linhas); ids disjuntos; categoria que não aparece no treino vira `"outros"` mesmo sendo comum no teste (prova que o fit é só no treino); nulo continua nulo; categorias iguais nas 3 partes.

### `notebooks/03_split.ipynb` (curto)
1. Tabela `divisao.csv` (tamanho e taxa do alvo por parte).
2. Categóricas: quantas linhas viraram `"outros"` (nunca vistas no treino) por coluna e por parte (esperado: perto de 0).
3. Conferência rápida de que as partes se parecem: % de nulos e mediana de algumas features por parte (sem olhar o alvo).

Seleção de features pelo alvo (se houver) fica para a modelagem, só com o treino (decisão 21).

## RELATORIO.md
- Etapa 2, "Perguntas para o usuário": marcar como **respondidas em 2026-12-09**, com a resposta de cada uma.
- Nova seção **Etapa 3**: objetivo → como rodar → arquivos → divisão (tabela de `divisao.csv`) → categorias agrupadas → achados → perguntas para a modelagem.
- Registro de decisões (continua do 22):
  - **23. Proporção 70/15/15, semente 42**: alternativas 60/20/20 e 80/10/10; cerca de 3.700 inadimplentes em cada parte de validação/teste. Limitação: a seleção da Etapa 2 (quase constante, |r|, nulos) foi feita na base inteira, antes da divisão; não usa o alvo, então o vazamento é desprezível.
  - **24. Só LightGBM → nada de escala/imputação/corte**: árvore usa só a ordem dos valores; o fit no treino se limita às categóricas. shortcut: se entrar regressão logística, criar a versão linear (mediana + indicador de nulo, corte p1/p99, padronização, one-hot), tudo fitado no treino.
  - **25. Categorias fixas pelo treino, sem agrupar as raras; nunca vistas → `"outros"`**: mantém o mesmo tipo `category` nas 3 partes. Alternativa descartada: juntar < 1% do treino (perde 13% de `tipo_organizacao` e mistura rendas de risco oposto). Motivo: o LightGBM já trata categoria pequena. Fonte: documentação do LightGBM, "Parameters" → `min_data_per_group`, `max_cat_threshold`, `cat_smooth`.
  - **26. Soma das flags de última aplicação descartada**: como foi calculada (`ultima_por_contrato` = 1 se `flag_ultima_aplicacao_por_contrato` = Y, somada por cliente; idem `flag_ultima_aplicacao_dia`); por que saiu (99,5% dos pedidos têm flag 1, então a soma ≈ nº de pedidos, |r| = 0,998); o nº de pedidos fica (achado 2 da Etapa 2).
  - **27. `sem_emprego` descartada**: como foi calculada (1 se `dias_desde_emprego_atual` = 365243, antes de o sentinela virar nulo); por que saiu (os 55.374 são exatamente os sem `tem_telefone_trabalho`, mais 12, |r| = 1,000; a informação fica por `tem_telefone_trabalho`) (achado 1).
  - **28. Colunas não agregadas ficam para depois da 1ª modelagem** (lista já em `colunas_origem.csv`, motivo "não agregada nesta etapa").
  - **29. Validação para ajuste, teste uma vez**: early stopping e hiperparâmetros só na validação; o teste é lido uma única vez, com o modelo final. Alternativa: CV estratificada nos 70%. Também entra em "perguntas/regras para a modelagem".
  - Cada decisão com data, alternativas, motivo e fonte.

## Verificação
0. Não existe `.venv` em `credit-risk-dev` (o único fica em `credit-risk-tcc/.venv`): antes de rodar, confirmar qual ambiente usar ou criar `credit-risk-dev/.venv` com `pip install -r requirements.txt`.
1. `.venv\Scripts\python -m pytest tests/`
2. `.venv\Scripts\python -m src.pipeline_etapa_03`
3. Conferir: 3 Parquets com cerca de 215.257 / 46.127 / 46.127 linhas; `id_cliente` disjunto; taxa do alvo ≈ 8,07% em todas; `categorias.csv` com todas as categorias do treino e as contagens de nunca vistas; `dtype` das categóricas igual nas 3 partes (`treino[c].cat.categories.equals(teste[c].cat.categories)`).
4. `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/03_split.ipynb` sem erro.
5. Manter `plans/etapa_03_split.md` em dia se o plano mudar durante a implementação.
