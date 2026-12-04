# Etapa 1 — EDA: achados e propostas de tratamento

Notebook: `notebooks/01_eda.ipynb`. Figuras em `reports/figures/01_*.png`.
A análise supervisionada usa só o treino (215.257 linhas, 8,07% de default).

## Setup (etapa 0)
- 7 tabelas em `data/interim/raw_*.parquet`, com dtypes reduzidos (float32, ints mínimos, category). Os 2,6 GB de CSV viraram ~1,4 GB em memória.
- Split 70/15/15 em `data/processed/split_ids.parquet`: default de 8,07% em treino, validação, teste e nos 5 folds.
- Observação: no float32, valores acima de 16,7 milhões perdem precisão de unidade. Isso só afeta poucos outliers (ex.: renda de 117 mi) e é irrelevante para o modelo.

## Achados novos

### Chaves e joins
| Achado | Números |
|---|---|
| Chaves únicas em todas as tabelas | exceto `parcelas` |
| `parcelas`: a mesma parcela aparece com vários **pagamentos parciais** | 653 mil linhas repetidas em (contrato, versão, nº parcela), por exemplo 14.710,82 + 2,79. Isso não é duplicata |
| Contratos de POS, parcelas e cartão **sem linha em `anteriores`** | 37 mil / 39 mil / 11 mil, mas com `id_cliente` preenchido |
| `bureau_mensal` com `id_bureau` sem bureau | 43 mil (sem `id_cliente`, então ficam inutilizáveis) |
| Créditos do bureau com histórico mensal | só 45% |
| Cobertura das aplicações | bureau 85,7%, anteriores 94,6%, POS 94,1%, parcelas 94,8%, cartão 28,3% |

### Sentinelas e nulos implícitos
- `dias_desde_emprego_atual = 365243` coincide **exatamente** com `tipo_organizacao = XNA` (55.374 casos: pensionistas e 16 desempregados), com default de 5,4%.
- Em `anteriores`, o sentinela 365243 aparece em `dias_ate_primeiro_saque` (55,9%), `dias_ate_termino` (13,5%), `dias_ate_ultima_parcela_vencida` (12,6%), `dias_ultima_parcela_vencida_v1` (5,6%) e `dias_ate_primeira_parcela_vencida` (2,4%).
- `idade_carro` nulo ⇔ `possui_carro = N` (só 5 exceções).
- XNA/XAP em `anteriores` são massivos: `proposito_emprestimo_cash` (XAP 922 mil, XNA 678 mil), `categoria_bens` (XNA 951 mil) e `tipo_produto` (XNA 1,06 mi).

### Outliers e valores impossíveis
| Tabela.coluna | Casos | Leitura |
|---|---|---|
| aplicacao.renda_total > 1 mi | 171 no treino (default de 5,3%) | extremo, mas plausível |
| bureau.dias_ate_fim_credito < −40.000 | 134 | ~115 anos: impossível |
| bureau.dias_desde_atualizacao_credito > 0 | 17 | atualização no futuro |
| bureau.valor_credito_divida < 0 | 8.418 | saldo credor (pagamento a maior) |
| bureau.valor_credito_limite < 0 | 351 | impossível |
| anteriores.valor_entrada / taxa_entrada < 0 | 2 / 2 | ruído |
| anteriores.valor_aplicacao = 0 | 392 mil | pedidos sem valor (cartões ou cancelados) |
| anteriores.taxa_juros_* | 99,6% nulos | sem uso prático |
| anteriores.flag_ultima_aplicacao_por_contrato = N | 8.475 | versões antigas do mesmo pedido |
| cartao.valor_saldo / recebivel < 0 | 2,3 mil / 109 mil | saldo credor, plausível |
| cartao.valor_saques_mes < 0 | 3 | impossível |
| parcelas.valor_pagamento_real nulo | 2.905 | parcela não paga |

### Supervisionada (treino)
- **IV** (descritivo): `score_externo_3` 0,33, `score_externo_2` 0,31, `score_externo_1` 0,15, tempo de emprego 0,10, `preco_bens` 0,09, idade 0,09, ocupação 0,08, organização 0,07. Os três scores externos e a idade são **monotônicos por decil**.
- 29 colunas com IV < 0,005: a maioria das `flag_documento_*`, `tem_telefone_celular`, `flag_contato_celular`, `tem_email`, `possui_imovel`, `dia_semana_inicio_processo`, `tipo_acompanhante` e as flags de região diferente. Ficam como candidatas à remoção na etapa 4.
- Sinais confirmados no treino: rating de região 3 → 11,0%; ensino superior → 5,4%; gênero M → 10,1%; mora com os pais → 11,6%; aluguel → 12,5%; `Unemployed` → 31% (n=16); `score_externo_1` nulo → 8,6% contra 7,5%.
- **Ausência também é sinal**: sem bureau → 10,3% contra 7,7%; sem `anteriores` → 6,0% contra 8,2%.
- **Taxa de recusa** em anteriores: 0% → ~7%, mais de 40% → 14%. Deve ser uma feature forte na etapa 3.

## Propostas de tratamento (etapa 2)

**Aplicadas por padrão** (já aprovadas no plano, ou sem alternativa razoável):
1. `dias_desde_emprego_atual = 365243` → NaN + `flag_sem_vinculo_emprego`. `tipo_organizacao = XNA` continua como categoria própria.
2. `genero = XNA` e `estado_civil = Unknown` → NaN.
3. XNA/XAP nas demais categóricas → mantidos como categoria própria.
4. Colunas `dias_*` da aplicação → anos positivos (`idade_anos`, `anos_emprego`, `anos_registro`, `anos_publicacao_id`, `anos_mudanca_telefone`).
5. Aplicação: outliers mantidos (as árvores são robustas a eles), sem cap e sem imputação. As 307.511 linhas ficam.
6. `bureau_mensal`: `status_balance` vira DPD ordinal (0–5, C=0 + flag de fechado, X=NaN). Os 43 mil órfãos são descartados.
7. POS, parcelas e cartão órfãos de `anteriores` → mantidos e agregados por `id_cliente`.
8. Valores impossíveis → NaN: bureau `dias_ate_fim_credito`, `dias_ate_data_final_real` e `dias_desde_atualizacao_credito` < −40.000; `dias_desde_atualizacao_credito` > 0; `valor_credito_limite` < 0; `valor_entrada`/`taxa_entrada` < 0; `valor_saques_*` < 0 no cartão.
9. Sentinela 365243 nas 5 colunas de `anteriores` → NaN.

**Pontos que dependem de decisão sua**: ver as perguntas feitas na pausa.

## Decisões do usuário (pausa da etapa 1)
- Imóvel: manter só as `media_*` (AVG) e as 5 colunas que só existem na versão MODE (`moda_fundo_reparacao`, `moda_tipo_casa`, `moda_area_total`, `moda_material_paredes`, `moda_estado_emergencia`). As demais `moda_*` e as `*_medi` são descartadas.
- `anteriores`: remover as linhas com `flag_ultima_aplicacao_por_contrato = N`.
- `anteriores`: descartar `taxa_juros_primaria` e `taxa_juros_privilegiada`.
- Saldos negativos (dívida no bureau, saldo/recebível no cartão): mantidos como estão.

## Decisões do usuário (pausa da etapa 2)
- Sentinela 365243 em `anteriores` → **só NaN**, sem flag. Achado registrado: clientes com mais de 50% dos pedidos com `dias_ate_primeiro_saque = 365243` têm default de 6,7%, contra 10,7% dos demais. Parte desse sinal volta pelas agregações de status e valores dos pedidos aprovados.
- Tratamento da etapa 2 aprovado.
