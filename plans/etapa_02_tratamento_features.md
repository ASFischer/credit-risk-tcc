# Etapa 2 — Tratamento dos dados e engenharia de features

## Contexto
A Etapa 1 gerou os Parquets filtrados em `data/interim/` e decidiu, por coluna, manter/descartar/discutir (`reports/etapa_01/colunas.csv`). O usuário respondeu às 8 perguntas do RELATORIO (aceitou todas as recomendações) e, em 2026-12-09, decidiu ainda:
- seleção final = **mesmos critérios da Etapa 1** (quase constante ≥ 99%, |r| > 0,95, > 90% nulos), aplicados **depois de agregar por cliente**; nada usa o alvo;
- **sem divisão treino/validação/teste nesta etapa** (fica para uma etapa própria de split); foco só no tratamento;
- `genero` e `estado_civil` fora do modelo (guardados só para checagem de justiça); `qtd_filhos` fica;
- `dia_semana_inicio_processo` e `hora_inicio_processo_appr` descartadas (treino e anteriores);
- RELATORIO da etapa com **duas tabelas**: colunas que saíram (e por quê) e colunas que ficaram (e por quê).

Resultado esperado: `data/processed/base_modelo.parquet` (1 linha por cliente, 307.511 linhas) com id, alvo, colunas de justiça e as features escolhidas; notebook terminando com a lista das features escolhidas.

Mesmas regras de sempre: código mínimo, comentário em cada linha, tudo em português, sem commits, decisões no RELATORIO na ordem do pipeline.

## Mudanças em código existente
- `src/config.py`: novos caminhos `PROCESSED`, `REPORTS_02 = reports/etapa_02`; listas decididas pelo usuário:
  - `VOLTAM` (saíram ou ficaram em discutir na Etapa 1 e voltam): `dias_vencido`, `dias_entrada_pagamento`, `valor_credito_vencido`, `qtd_creditos_prorrogados`, `flag_ultima_aplicacao_por_contrato`, `flag_ultima_aplicacao_dia`, `dias_desde_atualizacao_credito` (depois de remover as 17 linhas). `dias_entrada_pagamento` já vira "manter" ao rodar a Etapa 1 de novo (datas fora da redundância); fica na lista só por clareza. As que eram quase constantes podem cair de novo depois de agregar: é o esperado pela decisão 4 e vai escrito no RELATORIO;
  - `SAEM` (coluna → motivo): `taxa_juros_primaria`/`privilegiada` (99,66% nulos), `dia_semana_inicio_processo`/`hora_inicio_processo_appr` (descrevem o processo, não o cliente);
  - `COLUNAS_JUSTICA = ["genero", "estado_civil", "qtd_filhos"]` (as duas primeiras ficam fora das features; `qtd_filhos` é feature e também entra na checagem).
- `src/eda.py` → `validar_colunas`: colunas de **data** (nome começa com `dias_` e não começa com um nome de `DIAS_CONTAGEM`) **saem do critério de redundância**. É uma linha no filtro de `numericas` usado no laço do |r|. Mais um assert em `tests/test_eda.py`.
- Rodar de novo `python -m src.pipeline_etapa_01` para regenerar `colunas.csv` com a regra nova: as 4 datas de `aplicacoes_anteriores` passam a "manter". Atualizar a contagem da Etapa 1 no RELATORIO, com uma nota.

## Arquivos novos
### `src/tratamento.py` (limpeza, uma tabela por vez)
- `colunas_mantidas(nome)`: lê `colunas.csv` (decisão "manter") + `VOLTAM` − `SAEM`, mais os ids e o alvo.
- `limpar(df, nome)`:
  - sentinela 365243 → nulo em toda coluna `dias_*`; no treino, cria antes `sem_emprego` = (`dias_desde_emprego_atual` == 365243) (55.374 aposentados/desempregados). A Etapa 1 manteve o sentinela fora do teste de vazamento e da correlação (decisão 6b), agora confirmada pelo usuário;
  - `"XNA"`/`"XAP"` (código de "não se aplica") → nulo nas categóricas;
  - categóricas → `category` (o LightGBM usa direto, sem target encoding, logo sem vazamento).
- `remover_atualizacao_futura(bureau, saldo)`: tira as 17 linhas do bureau com `dias_desde_atualizacao_credito > 0` e as linhas delas no saldo mensal (por `id_bureau`).
- Depois do tratamento, `assert` de que nenhuma coluna de `EVENTOS_OBSERVADOS` tem valor > 0 em nenhuma tabela. Motivo: `validar_colunas` só testa vazamento pelo nome exato, e os nomes agregados (`..._bur_max`) passariam sem checagem.

### `src/features.py` (agregação neto → filho → cliente)
Padrão de nome: `<coluna original>_<tabela>_<estatística>` (ex.: `dias_vencido_bur_max`). Assim as datas continuam começando com `dias_` e ficam fora do critério de redundância. Cada função é um `groupby().agg()` com um dicionário explícito:
- **treino** (diretas + razões do dia 0): `credito_renda`, `anuidade_renda`, `anuidade_credito` (prazo implícito), `renda_por_pessoa` (renda ÷ membros da família), `emprego_idade` (dias de emprego ÷ idade), `sem_emprego`.
- **pagamentos → parcela → contrato**: primeiro somar os pagamentos por `id_aplicacao_anterior + numero_versao_parcela + numero_parcela` (valor pago = soma, data = último pagamento, valor esperado = máximo). Depois, por parcela: `atraso_parcela = max(entrada − vencimento, 0)`, `falta_pagar = esperado − pago`, `parcela_atrasada` (0/1). Por contrato: média e máximo do atraso, % de parcelas atrasadas, soma do que falta pagar. Parcela sem pagamento (`dias_entrada_pagamento` nulo, 0,02%): `atraso_parcela` fica nulo e `falta_pagar` = esperado (a soma de pagamento vazio dá 0).
- **pos → contrato**: máximo de `dias_atraso_principal`/`dias_atraso_definido`, % de meses com atraso, `qtd_parcelas_futuras` do mês mais recente, nº de meses.
- **cartao → contrato**: utilização média (saldo ÷ limite), máximo de dias de atraso, média de saques no mês, média de pago ÷ mínimo, `qtd_parcelas_vencidas_acumulada` máxima.
- **aplicacoes_anteriores → cliente**: no contrato, `duracao_contrato` (término − 1ª parcela) e `termino_vs_previsto` (última parcela real − prevista v1). Os agregados de pagamentos/pos/cartão entram por `id_aplicacao_anterior`. Por cliente: nº de pedidos, % aprovados, % recusados (`status_contrato`), média de `valor_aplicacao`, `valor_anuidade`, `taxa_entrada` e `qtd_pagamentos`, pedido mais recente (máx. de `dias_ate_decisao`), soma das flags de última aplicação, e média/máximo dos agregados de contrato.
- **saldo_bureau_mensal → bureau**: nº de meses, % de meses com atraso (status 1–5), pior status (1–5).
- **bureau → cliente**: nº de créditos, % ativos, soma da dívida ativa, soma do crédito total, dívida ÷ crédito, máximo de `dias_vencido`, soma de `valor_credito_vencido`, máximo de `qtd_creditos_prorrogados`, crédito mais recente e média de `dias_desde_credito`, média de `dias_ate_fim_credito`, `dias_desde_atualizacao_credito` mais recente, nº de cartões e de créditos de consumo, e média dos agregados do saldo mensal.
- `montar_base()`: o treino + `merge(how="left")` dos agregados por `id_cliente`. Cliente sem histórico fica com nulo (decisão aceita).
- **Razões** (`credito_renda`, `renda_por_pessoa`, saldo ÷ limite, pago ÷ mínimo, dívida ÷ crédito etc.): depois de dividir, `inf`/`-inf` → nulo (limite 0, mínimo 0, membros nulo). `inf` quebraria o `corr()` do `validar_colunas`.

Colunas do histórico que não entram nas agregações acima vão para a tabela "saíram" com o motivo "não agregada nesta etapa". Decidido pelo usuário em 2026-12-09: ficam de fora também as **numéricas** que a Etapa 1 manteve, mas que o plano não agrega (bureau `dias_ate_data_final_real`, `valor_credito_limite`, `valor_maximo_credito_vencido`, `valor_anuidade`; anteriores `valor_entrada`, `flag_seguro_aprovacao`, `area_loja_vendedor`; cartão: os demais saques/pagamentos), além das categóricas (`portafolio`, `tipo_canal`, `industria_vendedor` etc.). shortcut: dá para incluí-las (média/máximo ou proporções por cliente) se a modelagem pedir.

### `src/pipeline_etapa_02.py`
Lê → limpa → agrega → `montar_base()` → `eda.validar_colunas(base sem id/alvo/genero/estado_civil, "base_modelo")` (`qtd_filhos` entra: é feature) → features "manter". As "discutir" (> 90% de nulos) ficam **fora** de `base_modelo.parquet` até o usuário decidir e são listadas no RELATORIO (mesmo padrão da Etapa 1) → salva:
- `data/processed/base_modelo.parquet`: `id_cliente`, `tem_atraso`, `genero`, `estado_civil` + features escolhidas;
- `reports/etapa_02/features.csv`: 1 linha por feature (origem, como é calculada, medidas, decisão, motivo). "Como é calculada" sai do padrão de nome (`coluna_tabela_estatística`) mais um dicionário só para as derivadas (razões, `atraso_parcela`, `duracao_contrato` etc.), sem escrever cerca de 150 descrições à mão;
- `reports/etapa_02/colunas_origem.csv`: 1 linha por coluna original → destino (feature direta / usada na agregação / saiu) e motivo; é a base das duas tabelas do RELATORIO;
- `reports/etapa_02/tratamento.csv`: contagens (sentinelas trocados por tabela, linhas removidas do bureau/saldo, XNA trocados).

### `tests/test_tratamento.py` + `tests/test_features.py`
DataFrames inventados de 3 a 4 linhas: sentinela → nulo + `sem_emprego`; remoção das linhas com atualização > 0 e do saldo delas; 2 pagamentos da mesma parcela viram 1 parcela com o valor somado; atraso da parcela nunca negativo; agregação por cliente com cliente sem histórico → nulo; data agregada fora da redundância; divisão por zero → nulo (sem `inf`); parcela sem pagamento → atraso nulo e `falta_pagar` = esperado.

### `notebooks/02_tratamento_features.ipynb`
1. O que o tratamento mudou (`tratamento.csv`): sentinelas, 17 linhas, XNA.
2. Conferências: soma de pagamentos por parcela (antes/depois), histogramas de `atraso_parcela`, `duracao_contrato`, `credito_renda`.
3. Nulos das features de histórico (clientes sem bureau/anteriores).
4. Validação das features (`features.csv`): % de nulos (linha em 90%), % da moda (linha em 99%), pares com |r| > 0,95.
5. **Final: as colunas escolhidas para o treino**, agrupadas por origem (tabela com feature, origem, descrição), mais `base_modelo.parquet.shape`.

Sem gráficos contra o alvo (a seleção não usa o alvo).

## RELATORIO.md
- Etapa 1: marcar as perguntas como respondidas (data 2026-12-09) e atualizar a contagem depois de rodar de novo.
- Nova seção **Etapa 2**: objetivo → como rodar → arquivos → o que o tratamento fez (números) → features criadas → **Tabela A: colunas que saíram** (coluna, tabela, motivo: Etapa 1, decisão do usuário, não agregada, critério na base agregada) → **Tabela B: colunas/features que ficaram** (feature, origem, motivo) → achados → perguntas para a próxima etapa (split, colunas > 90% nulos se houver).
- Registro de decisões, na posição do pipeline: datas fora da redundância (junto da 8); 17 linhas do bureau; resolução das colunas em discutir; `genero`/`estado_civil` só para justiça; descarte de dia/hora do processo; sentinela → nulo + `sem_emprego` (confirma a 6b); XNA → nulo; assert de evento observado ≤ 0 depois do tratamento; agregação neto → filho → cliente e pagamentos somados por parcela; parcela sem pagamento (atraso nulo, falta pagar = esperado); razões com divisão por zero → nulo; colunas não agregadas ficam de fora (decisão do usuário); cliente sem histórico = nulo; "discutir" fora da base até o usuário decidir; `VOLTAM` que caem de novo depois de agregar; seleção final pelos critérios da Etapa 1 na base agregada; divisão aleatória estratificada na próxima etapa (limitação: sem teste fora do tempo). Cada decisão com data, alternativas, motivo e fonte.

## Verificação
1. `.venv\Scripts\python -m pytest tests/`
2. `.venv\Scripts\python -m src.pipeline_etapa_01` (regenera `colunas.csv`) e depois `.venv\Scripts\python -m src.pipeline_etapa_02`
3. Conferir: `base_modelo.parquet` com 307.511 linhas e `id_cliente` único; nenhuma coluna com 365243; `genero`/`estado_civil`/dia/hora fora de `features.csv`; `qtd_filhos` dentro de `features.csv`; bureau com 17 linhas a menos; nenhum evento observado > 0 (o assert passa); nenhum `inf` (`np.isinf(base.select_dtypes("number")).sum().sum() == 0`).
4. `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/02_tratamento_features.ipynb` sem erro.
5. Toda coluna de `colunas_origem.csv` aparece em uma das duas tabelas do RELATORIO.
