# Relatório do projeto: risco de crédito (TCC)

## Objetivo do projeto
Prever a inadimplência de cada cliente com o que se sabe **no dia do início do empréstimo** (dia 0), **sem usar nada do empréstimo atual como feature** (atrasos de contratos anteriores podem), e transformar a probabilidade de calote em uma **política de score** (faixas por cliente).

---

## Etapa 1: Entendimento dos dados e validação das colunas originais

### Objetivo da etapa
Entender os 7 arquivos (tamanho, chaves, períodos), sem criar features nem unir tabelas, e decidir quais **colunas originais** continuam para o modelo (**manter / descartar / discutir**), com o motivo de cada decisão.

### Como rodar
```
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/
.venv\Scripts\python -m src.eda
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/01_entendimento_dados.ipynb
```
O pipeline leva poucos minutos: converte os CSVs em Parquet filtrado (`data/interim/`) e grava 6 CSVs em `reports/etapa_01/`.

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `src/config.py` | caminhos, tabelas, chaves, colunas principais e a lista de eventos observados (feita à mão) |
| `src/dados.py` | `converter_tudo()`: CSV → Parquet filtrado em cadeia; `ler_tabela()`: lê um Parquet |
| `src/eda.py` | `resumo`, `unicidade`, `cobertura`, `periodos`, `validar_colunas` |
| `src/eda.py` (bloco `__main__`) | roda tudo, uma tabela por vez |
| `tests/test_eda.py` | 1 teste por função, com DataFrames inventados de 3 linhas |
| `notebooks/01_entendimento_dados.ipynb` | gráficos e conferências visuais |
| `reports/etapa_01/filtro.csv` | linhas por tabela antes/depois do filtro |
| `reports/etapa_01/resumo.csv` | linhas, colunas, % de nulos, ids únicos |
| `reports/etapa_01/unicidade.csv` | a chave declarada é única? duplicatas |
| `reports/etapa_01/chaves.csv` | cobertura de cada ligação entre tabelas |
| `reports/etapa_01/periodos.csv` | min/mediana/max das colunas de tempo, sentinela, valores > 0 |
| `reports/etapa_01/colunas.csv` | **uma linha por coluna**: medidas, critérios e decisão |

### Os dados depois do filtro
| Tabela | Linhas no CSV | Removidas (sem ligação com o treino) | Linhas no Parquet | Colunas |
|---|---:|---:|---:|---:|
| aplicacao_treino | 307.511 | 0 | 307.511 | 122 |
| bureau_credito | 1.716.428 | 251.103 | 1.465.325 | 17 |
| aplicacoes_anteriores | 1.670.214 | 256.513 | 1.413.701 | 37 |
| saldo_bureau_mensal | 27.299.925 | 12.598.313 | 14.701.612 | 3 |
| pagamentos | 13.605.401 | 3.033.180 | 10.572.221 | 8 |
| pos | 10.001.358 | 1.749.604 | 8.251.754 | 8 |
| cartao | 3.840.312 | 1.485.319 | 2.354.993 | 23 |

Em `pagamentos`, `pos` e `cartao`, **nenhuma** linha tem `id_cliente` diferente do dono do contrato em `aplicacoes_anteriores`.

### Mapa de chaves (já filtrado)
| Ligação | % de pais com filho | Filhos por pai (média / mediana / máx.) | Órfãos |
|---|---:|---:|---:|
| treino → bureau_credito (`id_cliente`) | 85,7% | 5,6 / 4 / 116 | 0 |
| bureau_credito → saldo_bureau_mensal (`id_bureau`) | 35,7% | 28,1 / 22 / 97 | 0 |
| treino → aplicacoes_anteriores (`id_cliente`) | 94,7% | 4,9 / 4 / 73 | 0 |
| aplicacoes_anteriores → pos (`id_aplicacao_anterior`) | 54,4% | 10,7 / 10 / 96 | 0 |
| aplicacoes_anteriores → pagamentos | 58,1% | 12,9 / 10 / 293 | 0 |
| aplicacoes_anteriores → cartao | 5,5% | 30,1 / 18 / 96 | 0 |

Unicidade: todas as chaves declaradas são únicas, **menos a de `pagamentos`** (`id_aplicacao_anterior + numero_parcela`): 614.163 linhas repetem a chave, e mesmo incluindo `numero_versao_parcela` sobram 540.680. Uma parcela pode ter vários pagamentos parciais, então **1 linha = 1 pagamento**, não 1 parcela. Nenhuma tabela tem linhas 100% duplicadas.

### Períodos
Não existem datas de calendário, só dias/meses relativos ao pedido atual (dia 0, valores negativos = passado).
- O histórico vai até **~8 anos antes** (`dias_desde_credito` e `dias_ate_decisao` começam em -2.922 dias; as tabelas mensais, em -96 meses). O bureau traz datas de encerramento até -42 mil dias (provavelmente erro de cadastro).
- Nada observado passa do dia 0: `dias_ate_decisao` ≤ -1, `dias_entrada_pagamento` ≤ -1, `mes_relativo` ≤ 0 (bureau) e ≤ -1 (pos, cartão). **Exceção:** `dias_desde_atualizacao_credito` tem **17 valores > 0** (todos de créditos `Active`).
- Datas previstas positivas são esperadas (contrato ativo no dia 0): `dias_ate_fim_credito` (513.371 > 0) e `dias_ultima_parcela_vencida_v1` (194.538 > 0).
- Sentinela **365243** ("data não existe"): `dias_ate_primeiro_saque` 799.094, `dias_ate_termino` 194.000, `dias_ate_ultima_parcela_vencida` 180.792, `dias_ultima_parcela_vencida_v1` 79.099, `dias_ate_primeira_parcela_vencida` 33.962, `dias_desde_emprego_atual` 55.374 (55.352 aposentados + 22 desempregados).
- **Sem datas de calendário não dá para validar "fora do tempo"** (treinar no passado e testar no futuro). A divisão treino/validação/teste vai ser aleatória e estratificada pelo alvo.

### Alvo
`tem_atraso`: 24.825 inadimplentes em 307.511 = **8,07%**. Base desbalanceada (1 inadimplente para ~11 adimplentes).

### Validação das colunas
Critérios: **vazamento** (evento observado com valor > 0), **quase constante** (valor mais frequente ≥ 99%, com nulo contando como valor) e **redundante** (|r| de Pearson > 0,95 com outra numérica da mesma tabela; sai a de mais nulos, e no empate a segunda do CSV) descartam. **Muitos nulos** (> 90%) vai para discutir e prevalece sobre quase constante. Coluna principal nunca sai automaticamente: cai em discutir. **Datas** (`dias_*`, menos as contagens de atraso `dias_vencido`, `dias_atraso_*`) ficam fora do critério de redundância (decisão 8b, 2026-12-09).

> **Nota (2026-12-09):** a Etapa 1 foi rodada de novo depois da decisão 8b. Mudaram 5 colunas, que passaram a "manter": `dias_ate_primeiro_saque`, `dias_ate_primeira_parcela_vencida`, `dias_ate_ultima_parcela_vencida` e `dias_ate_termino` (anteriores) e `dias_entrada_pagamento` (pagamentos). A contagem e a lista abaixo já são da rodada nova. Na primeira rodada eram 135 / 66 / 4.

Conferência de vazamento na tabela de treino, coluna por coluna: nenhuma coluna descreve o que aconteceu **depois** do pedido. `valor_emprestimo`, `valor_anuidade`, `preco_bens`, `tipo_contrato` e `tipo_acompanhante` são as condições **pedidas** no dia 0 (o retrato do pedido) e não o comportamento do empréstimo, por isso continuam.

| Tabela | Colunas avaliadas | Manter | Descartar | Discutir |
|---|---:|---:|---:|---:|
| aplicacao_treino | 120 | 71 | 49 | 0 |
| bureau_credito | 15 | 10 | 4 | 1 |
| aplicacoes_anteriores | 35 | 29 | 4 | 2 |
| saldo_bureau_mensal | 2 | 2 | 0 | 0 |
| pagamentos | 6 | 6 | 0 | 0 |
| pos | 6 | 6 | 0 | 0 |
| cartao | 21 | 16 | 5 | 0 |
| **Total** | **205** | **140** | **62** | **3** |

Todas as colunas descartadas ou em discussão (a lista completa, com as mantidas, está em `reports/etapa_01/colunas.csv`):

| Tabela | Coluna | Critério | Valor medido | Decisão |
|---|---|---|---|---|
| aplicacao_treino | `preco_bens` | redundante | |r|=0.987 com valor_emprestimo | descartar |
| aplicacao_treino | `tem_telefone_celular` | quase constante | valor mais frequente em 100.00% | descartar |
| aplicacao_treino | `flag_contato_celular` | quase constante | valor mais frequente em 99.81% | descartar |
| aplicacao_treino | `rating_regiao_cliente_com_cidade` | redundante | |r|=0.951 com rating_regiao_cliente | descartar |
| aplicacao_treino | `moda_apartamentos` | redundante | |r|=0.973 com media_apartamentos_regiao | descartar |
| aplicacao_treino | `moda_area_porao` | redundante | |r|=0.973 com media_area_porao | descartar |
| aplicacao_treino | `moda_anos_exploracao_inicio` | redundante | |r|=0.972 com media_anos_exploracao_inicio | descartar |
| aplicacao_treino | `moda_anos_construcao` | redundante | |r|=0.989 com media_anos_construcao | descartar |
| aplicacao_treino | `moda_area_comum` | redundante | |r|=0.977 com media_area_comum | descartar |
| aplicacao_treino | `moda_elevadores` | redundante | |r|=0.979 com media_elevadores | descartar |
| aplicacao_treino | `moda_entradas` | redundante | |r|=0.978 com media_entradas | descartar |
| aplicacao_treino | `moda_andares_maximo` | redundante | |r|=0.986 com media_andares_maximo | descartar |
| aplicacao_treino | `moda_andares_minimo` | redundante | |r|=0.986 com media_andares_minimo | descartar |
| aplicacao_treino | `moda_area_terreno` | redundante | |r|=0.974 com media_area_terreno | descartar |
| aplicacao_treino | `moda_apartamentos_habitaveis` | redundante | |r|=0.970 com media_apartamentos_habitaveis | descartar |
| aplicacao_treino | `moda_area_habitavel` | redundante | |r|=0.972 com media_area_habitavel | descartar |
| aplicacao_treino | `moda_apartamentos_nao_habitaveis` | redundante | |r|=0.969 com media_apartamentos_nao_habitaveis | descartar |
| aplicacao_treino | `moda_area_nao_habitavel` | redundante | |r|=0.966 com media_area_nao_habitavel | descartar |
| aplicacao_treino | `media_apartamentos_medi` | redundante | |r|=0.977 com moda_apartamentos | descartar |
| aplicacao_treino | `media_area_porao_medi` | redundante | |r|=0.978 com moda_area_porao | descartar |
| aplicacao_treino | `media_anos_exploracao_inicio_medi` | redundante | |r|=0.964 com moda_anos_exploracao_inicio | descartar |
| aplicacao_treino | `media_anos_construcao_medi` | redundante | |r|=0.989 com moda_anos_construcao | descartar |
| aplicacao_treino | `media_area_comum_medi` | redundante | |r|=0.980 com moda_area_comum | descartar |
| aplicacao_treino | `media_elevadores_medi` | redundante | |r|=0.983 com moda_elevadores | descartar |
| aplicacao_treino | `media_entradas_medi` | redundante | |r|=0.981 com moda_entradas | descartar |
| aplicacao_treino | `media_andares_maximo_medi` | redundante | |r|=0.988 com moda_andares_maximo | descartar |
| aplicacao_treino | `media_andares_minimo_medi` | redundante | |r|=0.988 com moda_andares_minimo | descartar |
| aplicacao_treino | `media_area_terreno_medi` | redundante | |r|=0.981 com moda_area_terreno | descartar |
| aplicacao_treino | `media_apartamentos_habitaveis_medi` | redundante | |r|=0.976 com moda_apartamentos_habitaveis | descartar |
| aplicacao_treino | `media_area_habitavel_medi` | redundante | |r|=0.975 com moda_area_habitavel | descartar |
| aplicacao_treino | `media_apartamentos_nao_habitaveis_medi` | redundante | |r|=0.979 com moda_apartamentos_nao_habitaveis | descartar |
| aplicacao_treino | `media_area_nao_habitavel_medi` | redundante | |r|=0.976 com moda_area_nao_habitavel | descartar |
| aplicacao_treino | `qtd_observados_circulo_social_60dias` | redundante | |r|=0.998 com qtd_observados_circulo_social_30dias | descartar |
| aplicacao_treino | `flag_documento_2` | quase constante | valor mais frequente em 100.00% | descartar |
| aplicacao_treino | `flag_documento_4` | quase constante | valor mais frequente em 99.99% | descartar |
| aplicacao_treino | `flag_documento_7` | quase constante | valor mais frequente em 99.98% | descartar |
| aplicacao_treino | `flag_documento_9` | quase constante | valor mais frequente em 99.61% | descartar |
| aplicacao_treino | `flag_documento_10` | quase constante | valor mais frequente em 100.00% | descartar |
| aplicacao_treino | `flag_documento_11` | quase constante | valor mais frequente em 99.61% | descartar |
| aplicacao_treino | `flag_documento_12` | quase constante | valor mais frequente em 100.00% | descartar |
| aplicacao_treino | `flag_documento_13` | quase constante | valor mais frequente em 99.65% | descartar |
| aplicacao_treino | `flag_documento_14` | quase constante | valor mais frequente em 99.71% | descartar |
| aplicacao_treino | `flag_documento_15` | quase constante | valor mais frequente em 99.88% | descartar |
| aplicacao_treino | `flag_documento_16` | quase constante | valor mais frequente em 99.01% | descartar |
| aplicacao_treino | `flag_documento_17` | quase constante | valor mais frequente em 99.97% | descartar |
| aplicacao_treino | `flag_documento_18` | quase constante | valor mais frequente em 99.19% | descartar |
| aplicacao_treino | `flag_documento_19` | quase constante | valor mais frequente em 99.94% | descartar |
| aplicacao_treino | `flag_documento_20` | quase constante | valor mais frequente em 99.95% | descartar |
| aplicacao_treino | `flag_documento_21` | quase constante | valor mais frequente em 99.97% | descartar |
| bureau_credito | `moeda_credito` | quase constante | valor mais frequente em 99.92% | descartar |
| bureau_credito | `dias_vencido` | quase constante | valor mais frequente em 99.75% | discutir (principal) |
| bureau_credito | `qtd_creditos_prorrogados` | quase constante | valor mais frequente em 99.40% | descartar |
| bureau_credito | `valor_credito_vencido` | quase constante | valor mais frequente em 99.75% | descartar |
| bureau_credito | `dias_desde_atualizacao_credito` | vazamento | 17 valores > 0 (evento depois do dia 0) | descartar |
| aplicacoes_anteriores | `valor_emprestimo` | redundante | |r|=0.976 com valor_aplicacao | descartar |
| aplicacoes_anteriores | `preco_bens` | redundante | |r|=0.993 com valor_emprestimo | descartar |
| aplicacoes_anteriores | `flag_ultima_aplicacao_por_contrato` | quase constante | valor mais frequente em 99.48% | descartar |
| aplicacoes_anteriores | `flag_ultima_aplicacao_dia` | quase constante | valor mais frequente em 99.64% | descartar |
| aplicacoes_anteriores | `taxa_juros_primaria` | muitos nulos | 99.7% nulos | discutir (principal) |
| aplicacoes_anteriores | `taxa_juros_privilegiada` | muitos nulos | 99.7% nulos | discutir |
| cartao | `valor_pagamento_mes` | redundante | |r|=0.995 com valor_pagamento_total_mes | descartar |
| cartao | `valor_principal_recebivel` | redundante | |r|=1.000 com valor_saldo | descartar |
| cartao | `valor_recebivel` | redundante | |r|=1.000 com valor_principal_recebivel | descartar |
| cartao | `valor_total_recebivel` | redundante | |r|=1.000 com valor_recebivel | descartar |
| cartao | `qtd_saques_pos_mes` | redundante | |r|=0.953 com qtd_saques_mes | descartar |

### Achados
1. **O critério de redundância derruba datas que vão ser úteis.** Duas datas relativas ao dia 0 se correlacionam quase 1 porque as duas medem "há quanto tempo foi o contrato" (r = 0,999 entre 1ª parcela e decisão). A informação está na **diferença**: a duração do contrato (término − 1ª parcela) tem r = −0,20 com a decisão, e o atraso de pagamento (entrada − vencimento) tem r = −0,02 com o vencimento. Pela regra, saem 4 datas de `aplicacoes_anteriores`; `dias_entrada_pagamento` só fica porque é principal. Sem essas colunas não dá para calcular, na Etapa 2, a duração dos contratos anteriores nem o atraso de cada pagamento, que é o histórico de atrasos que o objetivo do projeto quer usar.
2. **"Quase constante" foi medido por linha, mas o modelo vai olhar o cliente.** No bureau, `dias_vencido` é 0 em 99,75% das linhas, mas 1,10% dos clientes do treino têm algum crédito vencido em outra instituição. `qtd_creditos_prorrogados` atinge 2,77% dos clientes, e `valor_credito_vencido` 1,08%. Em crédito, esse evento raro costuma ser justamente o sinal de risco.
3. **O vazamento em `dias_desde_atualizacao_credito` vem de 17 linhas em 1,46 milhão.** Pela regra (qualquer valor > 0), sai a coluna inteira. Só que o problema está nas 17 linhas: são créditos ativos atualizados **depois** do dia 0, e as outras colunas delas (dívida, status) podem refletir esse momento posterior.
4. `taxa_juros_primaria` e `taxa_juros_privilegiada` estão preenchidas em só 0,34% dos pedidos anteriores (4.791, todos aprovados).
5. `pagamentos` tem granularidade de **pagamento** (ver Unicidade): na Etapa 2 é preciso somar os pagamentos de cada parcela antes de medir atraso ou valor pago.
6. 55.374 clientes (18%) têm `dias_desde_emprego_atual` = 365243: são aposentados, ou seja, o sentinela carrega informação (vira "não trabalha" e não um número de dias).
7. **Atributos sensíveis.** `genero` (e, em menor grau, `estado_civil` e `qtd_filhos`) passou nos critérios técnicos. Num modelo de crédito real, usar gênero para decidir concessão é discriminatório e vetado em várias regulações (a LGPD tem o princípio da não discriminação, art. 6º, IX). O mais comum é deixar fora do modelo e usar só para checar se o score é justo entre grupos.
8. `dia_semana_inicio_processo` e `hora_inicio_processo_appr` são conhecidas no dia 0, mas descrevem o processo e não o cliente. Podem captar hábitos operacionais da época da coleta que não se repetem em produção.

### Perguntas para o usuário (antes da Etapa 2): respondidas em 2026-12-09
O usuário aceitou as 8 recomendações. Também decidiu: `estado_civil` fica fora do modelo junto com `genero` (`qtd_filhos` fica), e `dia_semana_inicio_processo` e `hora_inicio_processo_appr` saem. Cada resposta virou uma entrada no Registro de decisões (8b e 9 a 22).

1. **Datas e redundância:** tirar as colunas de data (`dias_*`) do critério de redundância, para que elas fiquem e virem durações/atrasos na Etapa 2? (Recomendo: sim. Voltam `dias_ate_primeiro_saque`, `dias_ate_primeira_parcela_vencida`, `dias_ate_ultima_parcela_vencida` e `dias_ate_termino`.)
2. **`dias_desde_atualizacao_credito`:** descartar a coluna (regra atual) ou remover as 17 linhas do bureau com valor > 0 e manter a coluna? (Recomendo: remover as 17 linhas, junto com o saldo mensal delas.)
3. **Colunas em discutir:** `dias_vencido` (bureau): recomendo **manter** (sinal de atraso atual, 1,1% dos clientes). `dias_entrada_pagamento`: recomendo **manter** (é a base do atraso de pagamento). `taxa_juros_primaria` e `taxa_juros_privilegiada`: recomendo **descartar** (99,66% nulos).
4. **Quase constante no histórico:** reavaliar `valor_credito_vencido`, `qtd_creditos_prorrogados` e as flags de última aplicação **depois de agregar por cliente** (Etapa 2), em vez de descartá-las agora? (Recomendo: sim.)
5. **`genero`:** deixar fora do modelo e usar só na checagem de justiça do score? (Recomendo: sim.)
6. **Validação sem datas:** aceitar a divisão aleatória estratificada, registrando a limitação de não haver teste fora do tempo?
7. **Sentinela 365243:** na Etapa 2, trocar por nulo e criar um indicador quando o sentinela significa algo (ex.: aposentado)?
8. **Clientes sem histórico** (14,3% sem bureau, 5,3% sem pedidos anteriores): vão ficar com as features de histórico nulas (o LightGBM aceita nulo). Concorda?

---

## Etapa 2: Tratamento dos dados e engenharia de features

### Objetivo da etapa
Limpar as 7 tabelas, transformar o histórico (bureau e pedidos anteriores) em **uma linha por cliente** e escolher as features pelos **mesmos critérios da Etapa 1**, agora aplicados na base agregada e **sem olhar o alvo**. A divisão treino/validação/teste fica para a próxima etapa.

Resultado: `data/processed/base_modelo.parquet`, com **307.511 clientes** (1 linha cada, `id_cliente` único) e **128 colunas**: `id_cliente`, `tem_atraso`, `genero` e `estado_civil` (as duas últimas só para a checagem de justiça) e **124 features**.

> **Atualização da Etapa 4 (decisão 36):** o baseline achou 10 dessas 124 features sem utilidade e elas foram removidas **neste script** (`config.REMOVIDAS_ETAPA_04`, aplicada em `src/features.py`; o motivo de cada uma está em `reports/etapa_02/features.csv`). A base final tem **118 colunas: 114 features** (as tabelas e contagens desta seção descrevem a base de 124, antes dessa remoção). As Etapas 2, 3 e 4 foram reexecutadas.

### Como rodar
```
.venv\Scripts\python -m pytest tests/
.venv\Scripts\python -m src.eda
.venv\Scripts\python -m src.features
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/02_tratamento_features.ipynb
```
A Etapa 1 precisa rodar antes, porque a Etapa 2 lê `reports/etapa_01/colunas.csv` e os Parquets de `data/interim/`. A Etapa 2 leva poucos minutos e lê uma tabela por vez.

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `src/config.py` | ganhou `PROCESSED`, `REPORTS_02` e as listas decididas pelo usuário: `VOLTAM`, `SAEM`, `COLUNAS_JUSTICA`, `FORA_DO_MODELO` |
| `src/eda.py` | `validar_colunas` agora deixa as datas fora do critério de redundância (decisão 8b) |
| `src/tratamento.py` | `colunas_mantidas` (o que segue da Etapa 1), `limpar` (sentinela, XNA/XAP, category), `remover_atualizacao_futura` (17 linhas do bureau), `checar_eventos` (nenhum evento observado > 0) |
| `src/features.py` | razões do treino, uma função de agregação por tabela, `montar_base` e a descrição de cada feature |
| `src/features.py` (bloco `__main__`) | roda tudo: lê → limpa → agrega → junta → valida → salva |
| `tests/test_tratamento.py`, `tests/test_features.py` | testes com DataFrames inventados de 2 a 4 linhas |
| `notebooks/02_tratamento_features.ipynb` | conferências visuais e, no fim, a lista das features escolhidas |
| `data/processed/base_modelo.parquet` | base final do modelo, 1 linha por cliente |
| `reports/etapa_02/features.csv` | **uma linha por feature**: origem, como é calculada, medidas, decisão e motivo |
| `reports/etapa_02/colunas_origem.csv` | **uma linha por coluna original**: destino (feature direta / usada na agregação / saiu / fora do modelo) e motivo |
| `reports/etapa_02/tratamento.csv` | o que o tratamento mudou em cada tabela |

### O que o tratamento fez
| Tabela | Sentinela 365243 → nulo | XNA/XAP → nulo | Linhas removidas |
|---|---:|---:|---:|
| aplicacao_treino | 55.374 | 55.378 | 0 |
| bureau_credito | 0 | 0 | 17 |
| saldo_bureau_mensal | 0 | 0 | 102 |
| pagamentos | 0 | 0 | 0 |
| pos | 0 | 2 | 0 |
| cartao | 0 | 0 | 0 |
| aplicacoes_anteriores | 1.286.947 | 6.178.010 | 0 |

- Antes de apagar o sentinela do treino foi criado `sem_emprego` (55.374 clientes = 1).
- As 17 linhas removidas do bureau são os créditos atualizados depois do dia 0. Os 102 meses removidos do saldo mensal são desses créditos.
- Depois do tratamento, um `assert` confere que nenhuma coluna de evento observado tem valor > 0, em nenhuma tabela. Ele passou.
- As categóricas viraram o tipo `category` do pandas, que o LightGBM usa direto.

### Features criadas
Padrão de nome: `<coluna>_<tabela>_<estatística>`. As siglas das tabelas são `bur` (bureau), `sbm` (saldo do bureau mensal), `ant` (anteriores), `pag` (pagamentos), `pos` e `car` (cartão). As estatísticas são `media`, `max`, `soma`, `qtd` (nº de linhas), `pct` (% de linhas com o indicador) e `recente` (mês mais recente). O nome se lê de dentro para fora: `atraso_parcela_pag_max_ant_media` é a **média por cliente** (`ant_media`) do **máximo por contrato** (`pag_max`) do atraso de cada parcela. Como as datas continuam começando com `dias_`, elas ficam fora do critério de redundância também depois de agregadas.

- **Treino (razões do dia 0):** `credito_renda`, `anuidade_renda`, `anuidade_credito` (prazo implícito), `renda_por_pessoa`, `emprego_idade` e `sem_emprego`.
- **Pagamentos → parcela → contrato:** os pagamentos parciais são somados por parcela (10.572.221 pagamentos viram 10.031.541 parcelas, e o total pago é o mesmo antes e depois). Por parcela: atraso (nunca negativo), parcela atrasada (0/1) e quanto falta pagar. Por contrato: média e máximo do atraso, % de parcelas atrasadas e soma do que falta pagar.
- **POS → contrato:** máximo dos dois atrasos, % de meses com atraso, parcelas futuras no mês mais recente e nº de meses.
- **Cartão → contrato:** utilização média (saldo ÷ limite), máximo do atraso, saques médios, pago ÷ mínimo e máximo de parcelas vencidas.
- **Anteriores → cliente:** nº de pedidos, % aprovados e % recusados, médias de valor, anuidade, entrada e nº de pagamentos, pedido mais recente, soma das flags de última aplicação, duração do contrato e término real vs. previsto, mais **média e máximo** de cada agregado de contrato acima.
- **Saldo mensal → crédito do bureau → cliente:** nº de meses, % de meses com atraso (status 1 a 5) e pior status, com a média por cliente.
- **Bureau → cliente:** nº de créditos, % ativos, soma da dívida e do crédito total, dívida ÷ crédito, máximo de `dias_vencido`, soma do valor vencido, máximo de prorrogações, crédito mais recente e médio, média do fim previsto, atualização mais recente e nº de cartões e de créditos de consumo.
- Toda razão passa por `features.dividir`: a divisão por zero vira nulo e não `inf`. A base final não tem nenhum `inf` e nenhum 365243.

### Seleção das features
`eda.validar_colunas` rodou na base agregada sem `id_cliente`, `tem_atraso`, `genero` e `estado_civil` (`qtd_filhos` entra, porque é feature). Das 132 candidatas, **124 ficaram** e **8 caíram, todas por redundância**. Nenhuma passou de 90% de nulos (a maior é `pago_minimo_car_media_ant_media`, com 83,3%), então não há colunas em "discutir" nesta etapa. Nenhuma ficou quase constante.

| Origem | Ficaram | Caíram |
|---|---:|---:|
| aplicacao_treino | 72 | 1 |
| bureau_credito | 14 | 0 |
| saldo_bureau_mensal | 3 | 0 |
| aplicacoes_anteriores | 12 | 2 |
| pagamentos | 8 | 0 |
| pos | 10 | 0 |
| cartao | 5 | 5 |
| **Total** | **124** | **8** |

Destino das 205 colunas originais (`colunas_origem.csv`): 67 entram direto, 39 do histórico ficaram por meio das features, 2 ficaram fora do modelo (justiça) e 97 saíram.

**Tabela A: colunas que saíram** (as 49 do treino que já caíram na Etapa 1 estão agrupadas por critério; o valor medido de cada uma está na tabela da Etapa 1)

| Tabela | Coluna | Motivo |
|---|---|---|
| aplicacao_treino | `tem_telefone_celular`, `flag_contato_celular`, `flag_documento_2`, `flag_documento_4`, `flag_documento_7`, `flag_documento_9`, `flag_documento_10`, `flag_documento_11`, `flag_documento_12`, `flag_documento_13`, `flag_documento_14`, `flag_documento_15`, `flag_documento_16`, `flag_documento_17`, `flag_documento_18`, `flag_documento_19`, `flag_documento_20`, `flag_documento_21` | Etapa 1: quase constante (18 colunas) |
| aplicacao_treino | `preco_bens`, `rating_regiao_cliente_com_cidade`, `moda_apartamentos`, `moda_area_porao`, `moda_anos_exploracao_inicio`, `moda_anos_construcao`, `moda_area_comum`, `moda_elevadores`, `moda_entradas`, `moda_andares_maximo`, `moda_andares_minimo`, `moda_area_terreno`, `moda_apartamentos_habitaveis`, `moda_area_habitavel`, `moda_apartamentos_nao_habitaveis`, `moda_area_nao_habitavel`, `media_apartamentos_medi`, `media_area_porao_medi`, `media_anos_exploracao_inicio_medi`, `media_anos_construcao_medi`, `media_area_comum_medi`, `media_elevadores_medi`, `media_entradas_medi`, `media_andares_maximo_medi`, `media_andares_minimo_medi`, `media_area_terreno_medi`, `media_apartamentos_habitaveis_medi`, `media_area_habitavel_medi`, `media_apartamentos_nao_habitaveis_medi`, `media_area_nao_habitavel_medi`, `qtd_observados_circulo_social_60dias` | Etapa 1: redundante (31 colunas) |
| aplicacao_treino | `genero` | atributo sensível: guardado só para a checagem de justiça |
| aplicacao_treino | `estado_civil` | atributo sensível: guardado só para a checagem de justiça |
| aplicacao_treino | `dia_semana_inicio_processo` | descreve o processo, não o cliente (decisão do usuário) |
| aplicacao_treino | `hora_inicio_processo_appr` | descreve o processo, não o cliente (decisão do usuário) |
| bureau_credito | `moeda_credito` | Etapa 1 (quase_constante): valor mais frequente em 99.92% |
| bureau_credito | `dias_ate_data_final_real` | não agregada nesta etapa |
| bureau_credito | `valor_maximo_credito_vencido` | não agregada nesta etapa |
| bureau_credito | `valor_credito_limite` | não agregada nesta etapa |
| bureau_credito | `valor_anuidade` | não agregada nesta etapa |
| aplicacoes_anteriores | `tipo_contrato` | não agregada nesta etapa |
| aplicacoes_anteriores | `valor_emprestimo` | Etapa 1 (redundante): \|r\|=0.976 com valor_aplicacao |
| aplicacoes_anteriores | `valor_entrada` | não agregada nesta etapa |
| aplicacoes_anteriores | `preco_bens` | Etapa 1 (redundante): \|r\|=0.993 com valor_emprestimo |
| aplicacoes_anteriores | `dia_semana_inicio_processo` | descreve o processo, não o cliente (decisão do usuário) |
| aplicacoes_anteriores | `hora_inicio_processo_appr` | descreve o processo, não o cliente (decisão do usuário) |
| aplicacoes_anteriores | `flag_ultima_aplicacao_por_contrato` | critério na base agregada: ultima_por_contrato_ant_soma (\|r\|=0.998 com id_aplicacao_anterior_ant_qtd) |
| aplicacoes_anteriores | `flag_ultima_aplicacao_dia` | critério na base agregada: flag_ultima_aplicacao_dia_ant_soma (\|r\|=0.999 com ultima_por_contrato_ant_soma) |
| aplicacoes_anteriores | `taxa_juros_primaria` | 99,66% nulos (decisão do usuário) |
| aplicacoes_anteriores | `taxa_juros_privilegiada` | 99,66% nulos (decisão do usuário) |
| aplicacoes_anteriores | `proposito_emprestimo_cash` | não agregada nesta etapa |
| aplicacoes_anteriores | `tipo_pagamento` | não agregada nesta etapa |
| aplicacoes_anteriores | `codigo_motivo_rejeicao` | não agregada nesta etapa |
| aplicacoes_anteriores | `tipo_acompanhante` | não agregada nesta etapa |
| aplicacoes_anteriores | `tipo_cliente` | não agregada nesta etapa |
| aplicacoes_anteriores | `categoria_bens` | não agregada nesta etapa |
| aplicacoes_anteriores | `portafolio` | não agregada nesta etapa |
| aplicacoes_anteriores | `tipo_produto` | não agregada nesta etapa |
| aplicacoes_anteriores | `tipo_canal` | não agregada nesta etapa |
| aplicacoes_anteriores | `area_loja_vendedor` | não agregada nesta etapa |
| aplicacoes_anteriores | `industria_vendedor` | não agregada nesta etapa |
| aplicacoes_anteriores | `grupo_rendimento` | não agregada nesta etapa |
| aplicacoes_anteriores | `combinacao_produto` | não agregada nesta etapa |
| aplicacoes_anteriores | `dias_ate_primeiro_saque` | não agregada nesta etapa |
| aplicacoes_anteriores | `flag_seguro_aprovacao` | não agregada nesta etapa |
| pos | `qtd_parcelas` | não agregada nesta etapa |
| pos | `status_contrato` | não agregada nesta etapa |
| cartao | `mes_relativo` | não agregada nesta etapa |
| cartao | `valor_saques_caixa_mes` | não agregada nesta etapa |
| cartao | `valor_saques_outros_mes` | não agregada nesta etapa |
| cartao | `valor_saques_pos_mes` | não agregada nesta etapa |
| cartao | `valor_pagamento_mes` | Etapa 1 (redundante): \|r\|=0.995 com valor_pagamento_total_mes |
| cartao | `valor_principal_recebivel` | Etapa 1 (redundante): \|r\|=1.000 com valor_saldo |
| cartao | `valor_recebivel` | Etapa 1 (redundante): \|r\|=1.000 com valor_principal_recebivel |
| cartao | `valor_total_recebivel` | Etapa 1 (redundante): \|r\|=1.000 com valor_recebivel |
| cartao | `qtd_saques_caixa_mes` | não agregada nesta etapa |
| cartao | `qtd_saques_mes` | não agregada nesta etapa |
| cartao | `qtd_saques_outros_mes` | não agregada nesta etapa |
| cartao | `qtd_saques_pos_mes` | Etapa 1 (redundante): \|r\|=0.953 com qtd_saques_mes |
| cartao | `status_contrato` | não agregada nesta etapa |
| cartao | `dias_atraso_definido` | não agregada nesta etapa |

Features criadas que caíram no critério da base agregada:

| Feature | Origem | Motivo |
|---|---|---|
| `sem_emprego` | aplicacao_treino | redundante: \|r\|=1.000 com tem_telefone_trabalho |
| `ultima_por_contrato_ant_soma` | aplicacoes_anteriores | redundante: \|r\|=0.998 com id_aplicacao_anterior_ant_qtd |
| `flag_ultima_aplicacao_dia_ant_soma` | aplicacoes_anteriores | redundante: \|r\|=0.999 com ultima_por_contrato_ant_soma |
| `utilizacao_car_media_ant_max` | cartao | redundante: \|r\|=0.999 com utilizacao_car_media_ant_media |
| `dias_atraso_principal_car_max_ant_max` | cartao | redundante: \|r\|=1.000 com dias_atraso_principal_car_max_ant_media |
| `valor_saques_mes_car_media_ant_max` | cartao | redundante: \|r\|=0.998 com valor_saques_mes_car_media_ant_media |
| `pago_minimo_car_media_ant_max` | cartao | redundante: \|r\|=1.000 com pago_minimo_car_media_ant_media |
| `qtd_parcelas_vencidas_acumulada_car_max_ant_max` | cartao | redundante: \|r\|=0.999 com qtd_parcelas_vencidas_acumulada_car_max_ant_media |

**Tabela B: colunas e features que ficaram** (124 features; todas passaram nos três critérios na base agregada)

B1. Colunas originais do treino que entram direto (67): `tipo_contrato`, `possui_carro`, `possui_imovel`, `qtd_filhos`, `renda_total`, `valor_emprestimo`, `valor_anuidade`, `tipo_acompanhante`, `tipo_renda`, `tipo_educacao`, `tipo_moradia`, `populacao_relativa_regiao`, `dias_desde_nascimento`, `dias_desde_emprego_atual`, `dias_desde_registro_cliente`, `dias_desde_publicacao_id`, `idade_carro`, `tem_telefone_trabalho`, `flag_telefone_trabalho`, `tem_telefone_residencial`, `tem_email`, `tipo_ocupacao`, `qtd_membros_familia`, `rating_regiao_cliente`, `regiao_registro_diferente_moradia`, `regiao_registro_diferente_trabalho`, `regiao_moradia_diferente_trabalho`, `cidade_registro_diferente_moradia`, `cidade_registro_diferente_trabalho`, `cidade_moradia_diferente_trabalho`, `tipo_organizacao`, `score_externo_1`, `score_externo_2`, `score_externo_3`, `media_apartamentos_regiao`, `media_area_porao`, `media_anos_exploracao_inicio`, `media_anos_construcao`, `media_area_comum`, `media_elevadores`, `media_entradas`, `media_andares_maximo`, `media_andares_minimo`, `media_area_terreno`, `media_apartamentos_habitaveis`, `media_area_habitavel`, `media_apartamentos_nao_habitaveis`, `media_area_nao_habitavel`, `moda_fundo_reparacao`, `moda_tipo_casa`, `moda_area_total`, `moda_material_paredes`, `moda_estado_emergencia`, `qtd_observados_circulo_social_30dias`, `qtd_atraso_circulo_social_30dias`, `qtd_atraso_circulo_social_60dias`, `dias_desde_ultima_mudanca_telefone`, `flag_documento_3`, `flag_documento_5`, `flag_documento_6`, `flag_documento_8`, `qtd_solicitacoes_bureau_hora`, `qtd_solicitacoes_bureau_dia`, `qtd_solicitacoes_bureau_semana`, `qtd_solicitacoes_bureau_mes`, `qtd_solicitacoes_bureau_trimestre`, `qtd_solicitacoes_bureau_ano`.

B2. Features criadas (razões do treino e agregados do histórico):

| Feature | Origem | Como é calculada | % nulos |
|---|---|---|---:|
| `credito_renda` | aplicacao_treino | `valor_emprestimo` ÷ `renda_total` | 0.0 |
| `anuidade_renda` | aplicacao_treino | `valor_anuidade` ÷ `renda_total` | 0.0 |
| `anuidade_credito` | aplicacao_treino | `valor_anuidade` ÷ `valor_emprestimo` (prazo implícito) | 0.0 |
| `renda_por_pessoa` | aplicacao_treino | `renda_total` ÷ `qtd_membros_familia` | 0.0 |
| `emprego_idade` | aplicacao_treino | `dias_desde_emprego_atual` ÷ `dias_desde_nascimento` | 18.0 |
| `id_bureau_bur_qtd` | bureau_credito | nº de linhas `id_bureau` por cliente | 14.3 |
| `ativo_bur_pct` | bureau_credito | % de linhas com `ativo` por cliente (`ativo` = 1 se `status_credito` = Active) | 14.3 |
| `valor_credito_divida_bur_soma` | bureau_credito | soma `valor_credito_divida` por cliente | 14.3 |
| `valor_credito_total_bur_soma` | bureau_credito | soma `valor_credito_total` por cliente | 14.3 |
| `dias_vencido_bur_max` | bureau_credito | máximo `dias_vencido` por cliente | 14.3 |
| `valor_credito_vencido_bur_soma` | bureau_credito | soma `valor_credito_vencido` por cliente | 14.3 |
| `qtd_creditos_prorrogados_bur_max` | bureau_credito | máximo `qtd_creditos_prorrogados` por cliente | 14.3 |
| `dias_desde_credito_bur_max` | bureau_credito | máximo `dias_desde_credito` por cliente | 14.3 |
| `dias_desde_credito_bur_media` | bureau_credito | média `dias_desde_credito` por cliente | 14.3 |
| `dias_ate_fim_credito_bur_media` | bureau_credito | média `dias_ate_fim_credito` por cliente | 15.1 |
| `dias_desde_atualizacao_credito_bur_max` | bureau_credito | máximo `dias_desde_atualizacao_credito` por cliente | 14.3 |
| `cartao_bur_soma` | bureau_credito | soma `cartao` por cliente (`cartao` = 1 se `tipo_credito` = Credit card) | 14.3 |
| `consumo_bur_soma` | bureau_credito | soma `consumo` por cliente (`consumo` = 1 se `tipo_credito` = Consumer credit) | 14.3 |
| `mes_relativo_sbm_qtd_bur_media` | saldo_bureau_mensal | média por cliente de [nº de linhas `mes_relativo` por crédito do bureau] | 70.0 |
| `status_atraso_sbm_pct_bur_media` | saldo_bureau_mensal | média por cliente de [% de linhas com `status_atraso` por crédito do bureau (`status_atraso` = 1 se `status_balance` entre 1 e 5 (algum atraso no mês))] | 70.0 |
| `pior_status_sbm_max_bur_media` | saldo_bureau_mensal | média por cliente de [máximo `pior_status` por crédito do bureau (`pior_status` = `status_balance` como número (C = 0, X = nulo))] | 70.5 |
| `divida_credito_bur` | bureau_credito | soma de `valor_credito_divida` ÷ soma de `valor_credito_total` por cliente | 14.7 |
| `id_aplicacao_anterior_ant_qtd` | aplicacoes_anteriores | nº de linhas `id_aplicacao_anterior` por cliente | 5.3 |
| `aprovado_ant_pct` | aplicacoes_anteriores | % de linhas com `aprovado` por cliente (`aprovado` = 1 se `status_contrato` = Approved) | 5.3 |
| `recusado_ant_pct` | aplicacoes_anteriores | % de linhas com `recusado` por cliente (`recusado` = 1 se `status_contrato` = Refused) | 5.3 |
| `valor_aplicacao_ant_media` | aplicacoes_anteriores | média `valor_aplicacao` por cliente | 5.3 |
| `valor_anuidade_ant_media` | aplicacoes_anteriores | média `valor_anuidade` por cliente | 5.5 |
| `taxa_entrada_ant_media` | aplicacoes_anteriores | média `taxa_entrada` por cliente | 11.0 |
| `qtd_pagamentos_ant_media` | aplicacoes_anteriores | média `qtd_pagamentos` por cliente | 5.5 |
| `dias_ate_decisao_ant_max` | aplicacoes_anteriores | máximo `dias_ate_decisao` por cliente | 5.3 |
| `duracao_contrato_ant_media` | aplicacoes_anteriores | média `duracao_contrato` por cliente (`duracao_contrato` = `dias_ate_termino` − `dias_ate_primeira_parcela_vencida`) | 13.2 |
| `duracao_contrato_ant_max` | aplicacoes_anteriores | máximo `duracao_contrato` por cliente (`duracao_contrato` = `dias_ate_termino` − `dias_ate_primeira_parcela_vencida`) | 13.2 |
| `termino_vs_previsto_ant_media` | aplicacoes_anteriores | média `termino_vs_previsto` por cliente (`termino_vs_previsto` = `dias_ate_ultima_parcela_vencida` − `dias_ultima_parcela_vencida_v1`) | 13.0 |
| `termino_vs_previsto_ant_max` | aplicacoes_anteriores | máximo `termino_vs_previsto` por cliente (`termino_vs_previsto` = `dias_ate_ultima_parcela_vencida` − `dias_ultima_parcela_vencida_v1`) | 13.0 |
| `atraso_parcela_pag_media_ant_media` | pagamentos | média por cliente de [média `atraso_parcela` por contrato (`atraso_parcela` = max(`dias_entrada_pagamento` − `dias_parcela`, 0), com os pagamentos somados por parcela (`id_aplicacao_anterior` + `numero_versao_parcela` + `numero_parcela`))] | 5.9 |
| `atraso_parcela_pag_media_ant_max` | pagamentos | máximo por cliente de [média `atraso_parcela` por contrato (`atraso_parcela` = max(`dias_entrada_pagamento` − `dias_parcela`, 0), com os pagamentos somados por parcela (`id_aplicacao_anterior` + `numero_versao_parcela` + `numero_parcela`))] | 5.9 |
| `atraso_parcela_pag_max_ant_media` | pagamentos | média por cliente de [máximo `atraso_parcela` por contrato (`atraso_parcela` = max(`dias_entrada_pagamento` − `dias_parcela`, 0), com os pagamentos somados por parcela (`id_aplicacao_anterior` + `numero_versao_parcela` + `numero_parcela`))] | 5.9 |
| `atraso_parcela_pag_max_ant_max` | pagamentos | máximo por cliente de [máximo `atraso_parcela` por contrato (`atraso_parcela` = max(`dias_entrada_pagamento` − `dias_parcela`, 0), com os pagamentos somados por parcela (`id_aplicacao_anterior` + `numero_versao_parcela` + `numero_parcela`))] | 5.9 |
| `parcela_atrasada_pag_media_ant_media` | pagamentos | média por cliente de [média `parcela_atrasada` por contrato (`parcela_atrasada` = 1 se atraso_parcela > 0 (`dias_entrada_pagamento` depois de `dias_parcela`))] | 5.9 |
| `parcela_atrasada_pag_media_ant_max` | pagamentos | máximo por cliente de [média `parcela_atrasada` por contrato (`parcela_atrasada` = 1 se atraso_parcela > 0 (`dias_entrada_pagamento` depois de `dias_parcela`))] | 5.9 |
| `falta_pagar_pag_soma_ant_media` | pagamentos | média por cliente de [soma `falta_pagar` por contrato (`falta_pagar` = `valor_parcela_esperado` − soma de `valor_pagamento_real` da parcela)] | 5.9 |
| `falta_pagar_pag_soma_ant_max` | pagamentos | máximo por cliente de [soma `falta_pagar` por contrato (`falta_pagar` = `valor_parcela_esperado` − soma de `valor_pagamento_real` da parcela)] | 5.9 |
| `dias_atraso_principal_pos_max_ant_media` | pos | média por cliente de [máximo `dias_atraso_principal` por contrato] | 6.7 |
| `dias_atraso_principal_pos_max_ant_max` | pos | máximo por cliente de [máximo `dias_atraso_principal` por contrato] | 6.7 |
| `dias_atraso_definido_pos_max_ant_media` | pos | média por cliente de [máximo `dias_atraso_definido` por contrato] | 6.7 |
| `dias_atraso_definido_pos_max_ant_max` | pos | máximo por cliente de [máximo `dias_atraso_definido` por contrato] | 6.7 |
| `mes_atrasado_pos_pct_ant_media` | pos | média por cliente de [% de linhas com `mes_atrasado` por contrato (`mes_atrasado` = 1 se `dias_atraso_principal` > 0 no mês)] | 6.7 |
| `mes_atrasado_pos_pct_ant_max` | pos | máximo por cliente de [% de linhas com `mes_atrasado` por contrato (`mes_atrasado` = 1 se `dias_atraso_principal` > 0 no mês)] | 6.7 |
| `qtd_parcelas_futuras_pos_recente_ant_media` | pos | média por cliente de [valor do mês mais recente `qtd_parcelas_futuras` por contrato] | 6.7 |
| `qtd_parcelas_futuras_pos_recente_ant_max` | pos | máximo por cliente de [valor do mês mais recente `qtd_parcelas_futuras` por contrato] | 6.7 |
| `mes_relativo_pos_qtd_ant_media` | pos | média por cliente de [nº de linhas `mes_relativo` por contrato] | 6.7 |
| `mes_relativo_pos_qtd_ant_max` | pos | máximo por cliente de [nº de linhas `mes_relativo` por contrato] | 6.7 |
| `utilizacao_car_media_ant_media` | cartao | média por cliente de [média `utilizacao` por contrato (`utilizacao` = `valor_saldo` ÷ `limite_credito_atual`)] | 74.9 |
| `dias_atraso_principal_car_max_ant_media` | cartao | média por cliente de [máximo `dias_atraso_principal` por contrato] | 74.7 |
| `valor_saques_mes_car_media_ant_media` | cartao | média por cliente de [média `valor_saques_mes` por contrato] | 74.7 |
| `pago_minimo_car_media_ant_media` | cartao | média por cliente de [média `pago_minimo` por contrato (`pago_minimo` = `valor_pagamento_total_mes` ÷ `valor_pagamento_minimo`)] | 83.3 |
| `qtd_parcelas_vencidas_acumulada_car_max_ant_media` | cartao | média por cliente de [máximo `qtd_parcelas_vencidas_acumulada` por contrato] | 74.7 |

B3. Colunas originais do histórico que ficaram por meio das features (destino de cada coluna em `colunas_origem.csv`):

| Tabela | Coluna | Vira |
|---|---|---|
| bureau_credito | `status_credito` | ativo_bur_pct |
| bureau_credito | `dias_desde_credito` | dias_desde_credito_bur_max, dias_desde_credito_bur_media |
| bureau_credito | `dias_vencido` | dias_vencido_bur_max (voltou por decisão do usuário) |
| bureau_credito | `dias_ate_fim_credito` | dias_ate_fim_credito_bur_media |
| bureau_credito | `qtd_creditos_prorrogados` | qtd_creditos_prorrogados_bur_max (voltou por decisão do usuário) |
| bureau_credito | `valor_credito_total` | valor_credito_total_bur_soma, divida_credito_bur |
| bureau_credito | `valor_credito_divida` | valor_credito_divida_bur_soma, divida_credito_bur |
| bureau_credito | `valor_credito_vencido` | valor_credito_vencido_bur_soma (voltou por decisão do usuário) |
| bureau_credito | `tipo_credito` | cartao_bur_soma, consumo_bur_soma |
| bureau_credito | `dias_desde_atualizacao_credito` | dias_desde_atualizacao_credito_bur_max (voltou por decisão do usuário) |
| aplicacoes_anteriores | `valor_anuidade` | valor_anuidade_ant_media |
| aplicacoes_anteriores | `valor_aplicacao` | valor_aplicacao_ant_media |
| aplicacoes_anteriores | `taxa_entrada` | taxa_entrada_ant_media |
| aplicacoes_anteriores | `status_contrato` | aprovado_ant_pct, recusado_ant_pct |
| aplicacoes_anteriores | `dias_ate_decisao` | dias_ate_decisao_ant_max |
| aplicacoes_anteriores | `qtd_pagamentos` | qtd_pagamentos_ant_media |
| aplicacoes_anteriores | `dias_ate_primeira_parcela_vencida` | duracao_contrato_ant_media, duracao_contrato_ant_max |
| aplicacoes_anteriores | `dias_ultima_parcela_vencida_v1` | termino_vs_previsto_ant_media, termino_vs_previsto_ant_max |
| aplicacoes_anteriores | `dias_ate_ultima_parcela_vencida` | termino_vs_previsto_ant_media, termino_vs_previsto_ant_max |
| aplicacoes_anteriores | `dias_ate_termino` | duracao_contrato_ant_media, duracao_contrato_ant_max |
| saldo_bureau_mensal | `mes_relativo` | mes_relativo_sbm_qtd_bur_media |
| saldo_bureau_mensal | `status_balance` | status_atraso_sbm_pct_bur_media, pior_status_sbm_max_bur_media |
| pagamentos | `numero_versao_parcela` | atraso_parcela_pag_media_ant_media, atraso_parcela_pag_media_ant_max, atraso_parcela_pag_max_ant_media, atraso_parcela_pag_max_ant_max |
| pagamentos | `numero_parcela` | atraso_parcela_pag_media_ant_media, atraso_parcela_pag_media_ant_max, atraso_parcela_pag_max_ant_media, atraso_parcela_pag_max_ant_max |
| pagamentos | `dias_parcela` | atraso_parcela_pag_media_ant_media, atraso_parcela_pag_media_ant_max, atraso_parcela_pag_max_ant_media, atraso_parcela_pag_max_ant_max, parcela_atrasada_pag_media_ant_media, parcela_atrasada_pag_media_ant_max |
| pagamentos | `dias_entrada_pagamento` | atraso_parcela_pag_media_ant_media, atraso_parcela_pag_media_ant_max, atraso_parcela_pag_max_ant_media, atraso_parcela_pag_max_ant_max, parcela_atrasada_pag_media_ant_media, parcela_atrasada_pag_media_ant_max (voltou por decisão do usuário) |
| pagamentos | `valor_parcela_esperado` | falta_pagar_pag_soma_ant_media, falta_pagar_pag_soma_ant_max |
| pagamentos | `valor_pagamento_real` | falta_pagar_pag_soma_ant_media, falta_pagar_pag_soma_ant_max |
| pos | `mes_relativo` | mes_relativo_pos_qtd_ant_media, mes_relativo_pos_qtd_ant_max |
| pos | `qtd_parcelas_futuras` | qtd_parcelas_futuras_pos_recente_ant_media, qtd_parcelas_futuras_pos_recente_ant_max |
| pos | `dias_atraso_principal` | dias_atraso_principal_pos_max_ant_media, dias_atraso_principal_pos_max_ant_max, mes_atrasado_pos_pct_ant_media, mes_atrasado_pos_pct_ant_max |
| pos | `dias_atraso_definido` | dias_atraso_definido_pos_max_ant_media, dias_atraso_definido_pos_max_ant_max |
| cartao | `valor_saldo` | utilizacao_car_media_ant_media |
| cartao | `limite_credito_atual` | utilizacao_car_media_ant_media |
| cartao | `valor_saques_mes` | valor_saques_mes_car_media_ant_media |
| cartao | `valor_pagamento_minimo` | pago_minimo_car_media_ant_media |
| cartao | `valor_pagamento_total_mes` | pago_minimo_car_media_ant_media |
| cartao | `qtd_parcelas_vencidas_acumulada` | qtd_parcelas_vencidas_acumulada_car_max_ant_media |
| cartao | `dias_atraso_principal` | dias_atraso_principal_car_max_ant_media |

### Achados
1. **`sem_emprego` é o mesmo sinal que `tem_telefone_trabalho`.** Os 55.374 clientes sem emprego são exatamente os que não têm telefone do trabalho, e só 12 outros clientes também não têm (|r| = 1,000). Pela regra, sai a segunda coluna (`sem_emprego`), mas a informação continua no modelo por meio de `tem_telefone_trabalho`. O XNA de `tipo_organizacao` também aparece em 55.374 clientes, o mesmo número.
2. **A soma das flags de última aplicação acompanha o nº de pedidos.** Quase todo pedido tem flag 1 (99,5%), então a soma por cliente é praticamente a contagem de pedidos (|r| = 0,998). O sinal raro (pedidos que **não** foram a última aplicação) se perde nessa soma.
3. **No cartão, o máximo por cliente é igual à média.** Quase todo cliente com cartão tem um só contrato de cartão, então as 5 versões "máximo" caíram por redundância com a "média". As features de cartão têm cerca de 75% de nulos (83% em pago ÷ mínimo), porque só 5,5% dos contratos anteriores têm cartão.
4. **O saldo mensal do bureau cobre poucos créditos:** as 3 features dele têm cerca de 70% de nulos (só 35,7% dos créditos do bureau têm saldo mensal, ver Etapa 1).
5. **`pago_minimo` tem valores extremos** (máximo de cerca de 471 mil vezes o mínimo) quando o pagamento mínimo é quase zero. Para o LightGBM isso não importa, porque ele usa só a ordem dos valores. Para um scorecard com regressão logística seria preciso limitar esses valores.
6. `dias_ate_primeiro_saque` voltou pela decisão 8b, mas nenhuma feature desta etapa usa a coluna, então ela saiu como "não agregada".
7. 1,10% dos clientes têm algum crédito vencido no bureau (`dias_vencido_bur_max` > 0). É o mesmo número da Etapa 1, o que confirma que a agregação não perdeu esse sinal raro.

### Perguntas para o usuário (antes da próxima etapa): respondidas em 2026-12-09
1. **Divisão treino/validação/teste:** aleatória e estratificada pelo alvo, com a limitação de não haver teste fora do tempo (decisão 22). Proporção sugerida: 70% / 15% / 15%. **Resposta: sim, 70/15/15 (decisão 23).**
2. **Flags de última aplicação (achado 2):** trocar a soma pela **contagem de pedidos com flag 0** (o evento raro), ou aceitar o descarte? **Resposta: aceitar o descarte (decisão 26).**
3. **`sem_emprego` (achado 1):** aceitar o descarte, já que a informação está em `tem_telefone_trabalho`? **Resposta: sim, aceitar (decisão 27).**
4. **Colunas não agregadas** (categóricas dos pedidos anteriores, `valor_credito_limite`, saques do cartão etc.): deixar para depois da primeira modelagem e incluir só se o modelo pedir? **Resposta: sim (decisão 28).**

---

## Etapa 3: Divisão treino/validação/teste

### Objetivo da etapa
Dividir `base_modelo.parquet` em treino, validação e teste (70/15/15, aleatória e estratificada pelo alvo) e fixar as categorias das variáveis categóricas **só com o treino**. Só o LightGBM vai usar os arquivos; árvore usa só a ordem dos valores, então não há padronização, imputação nem corte de extremos (decisão 24).

### Como rodar
```
.venv\Scripts\python -m pytest tests/
.venv\Scripts\python -m src.split
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/03_split.ipynb
```
A Etapa 2 precisa rodar antes. O ambiente é `credit-risk-dev/.venv` (criado com `python -m venv .venv` e `pip install -r requirements.txt`); novas bibliotecas entram em `requirements.txt` conforme o desenvolvimento.

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `src/config.py` | ganhou `REPORTS_03`, `SEMENTE` (42) e `PROPORCOES` (0,70/0,15/0,15) |
| `src/split.py` | `dividir` (2 × `train_test_split` estratificado), `ajustar_categorias` (fit só no treino), `aplicar_categorias` (nunca vista → `"outros"`) |
| `src/split.py` (bloco `__main__`) | lê a base → divide → fixa categorias → confere → salva |
| `tests/test_split.py` | proporções, ids disjuntos, taxa do alvo, fit só no treino, nulo, categorias iguais |
| `notebooks/03_split.ipynb` | conferências curtas (sem olhar o alvo nas comparações de features) |
| `data/processed/treino.parquet`, `validacao.parquet`, `teste.parquet` | as 3 partes, com as mesmas 128 colunas da base |
| `reports/etapa_03/divisao.csv` | linhas, % da base, inadimplentes, taxa do alvo e % de cada gênero por parte |
| `reports/etapa_03/categorias.csv` | categorias do treino com a frequência; mais uma linha por coluna com as nunca vistas na validação e no teste |

### Divisão
| Parte | Linhas | % da base | Inadimplentes | Taxa do alvo |
|---|---|---|---|---|
| treino | 215.257 | 70,0% | 17.377 | 8,073% |
| validação | 46.127 | 15,0% | 3.724 | 8,073% |
| teste | 46.127 | 15,0% | 3.724 | 8,073% |

O gênero também ficou equilibrado: 34,2% / 34,1% / 34,0% de `M` e 65,8% / 65,9% / 66,0% de `F` (treino / validação / teste), então a checagem de justiça não terá uma parte desbalanceada.

### Categorias
As categóricas (13 antes da remoção da decisão 36; **10 nas features**, mais `genero` e `estado_civil`) ficam com as categorias vistas no treino, mais `"outros"`, **iguais nas 3 partes** (o LightGBM depende disso). Não houve agrupamento das raras (decisão 25). Categorias nunca vistas no treino: **0 linhas** na validação e no teste em todas as 13 colunas, então `"outros"` existe como proteção para dados novos, mas não foi usado.

### Achados
1. A divisão preservou a taxa do alvo (8,073% em todas as partes) e o perfil de gênero.
2. Nenhuma categoria da validação/teste ficou fora do treino; com 215 mil linhas de treino, isso era esperado.
3. A seleção da Etapa 2 (quase constante, |r|, nulos) foi feita na base inteira, antes da divisão (limitação da decisão 23).

### Regras para a modelagem
1. Early stopping e hiperparâmetros só na validação; o **teste é lido uma única vez**, com o modelo final (decisão 29).
2. Seleção de features pelo alvo, se houver, só com o treino (decisão 21).
3. Colunas não agregadas só entram se a 1ª modelagem pedir (decisão 28).

## Etapa 4: Baseline LightGBM e avaliação

### Objetivo da etapa
Treinar o **primeiro LightGBM (baseline)** com os padrões da biblioteca, medir o que ele achou e **fixar o espaço de busca** do tuning. Tuning, modelo final e a leitura única do teste ficam para a Etapa 5. O pipeline **não lê `teste.parquet`** (regra da decisão 29; um assert não prova isso, então a regra fica no comentário do código).

### Como rodar
```
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/
.venv\Scripts\python -m src.modelo baseline
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/04_modelagem_baseline.ipynb
```
A Etapa 3 precisa rodar antes. O pipeline leva cerca de 2 minutos (treina o baseline e o modelo com peso). `credit-risk-dev` ainda não tem `.venv`: a execução desta etapa usou o de `credit-risk-tcc`, que já tinha `lightgbm` e `scikit-learn`.

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `src/config.py` | ganhou `REPORTS_04`, `MODELOS`, `FEATURES_FORA` e `PARAMS_BASE` |
| `src/modelo.py` | `separar` (X com 114 features + y) e `treinar` (LightGBM, early stopping de 200 rodadas na validação) |
| `src/avaliacao.py` | `ks`, `metricas`, `decis` (calibração e ordenação), `por_grupo` (justiça) |
| `src/modelo.py` (bloco `__main__`, `baseline`) | referência → baseline → modelo com peso (só registro) → métricas, decis, grupos, curva, importância → salva |
| `tests/test_avaliacao.py` | modelo perfeito/aleatório, decis, `por_grupo`, `separar` |
| `notebooks/04_modelagem_baseline.ipynb` | ROC/KS, curva de aprendizado, decis, importância, SHAP, justiça |
| `models/lgbm_baseline.txt` | o baseline salvo |
| `reports/etapa_04/metricas.csv` | modelo (referência, baseline, baseline com peso) × parte (treino, validação) |
| `reports/etapa_04/decis.csv`, `por_grupo.csv`, `curva.csv` | decis da validação, AUC e PD por gênero/estado civil, AUC por iteração |
| `reports/etapa_04/importancia.csv` | gain, split, SHAP médio (do próprio LightGBM), posição e % acumulado do gain |

### Prontidão (conferida antes de treinar)
| Checagem | Resultado |
|---|---|
| Linhas | 215.257 / 46.127 / 46.127 = 307.511 |
| `id_cliente` disjunto; taxa do alvo | sim; 8,073% nas 3 partes |
| Colunas e ordem | iguais; 128 = id, alvo, `genero`, `estado_civil` + **124 features** (118 e **114** depois da decisão 36) |
| Tipos das features | 124: 93 float, 18 int, 13 `category`; 114: 91 float, 13 int, 10 `category` |
| Categorias iguais nas 3 partes | sim (`tipo_organizacao` = 58, a maior) |
| `inf` / 365243 / constantes / duplicadas | 0 / 0 / 0 / 0 |
| Maior % de nulos | 83,3% (`pago_minimo_car_media_ant_media`); o LightGBM trata nulos |
| Sinal de vazamento (|r| com o alvo no treino) | máximo 0,178 (`score_externo_3`); nenhuma feature "perfeita" |

### Baseline × referência
A **referência ingênua** é só a média dos 3 scores externos (nulos pela mediana do treino). O baseline rodou duas vezes: com as **124 features** (onde achou as sem utilidade) e com as **114** (depois da remoção, decisão 36). A segunda é a que vale daqui para frente; os arquivos de `reports/etapa_04/` são os dela.

| Modelo | Parte | AUC | Gini | KS | PR-AUC | Brier | PD média |
|---|---|---:|---:|---:|---:|---:|---:|
| referência | validação | 0,7148 | 0,430 | 0,330 | 0,188 | — | — |
| baseline, 124 features | treino | 0,8917 | 0,784 | 0,620 | 0,508 | 0,0560 | 8,08% |
| baseline, 124 features | validação | 0,7787 | 0,557 | 0,424 | 0,274 | 0,0663 | 7,92% |
| **baseline, 114 features** | treino | 0,8907 | 0,782 | 0,620 | 0,503 | 0,0562 | 8,08% |
| **baseline, 114 features** | **validação** | **0,7786** | 0,557 | 0,423 | 0,272 | 0,0664 | 7,92% |
| baseline com peso, 114 | validação | 0,7779 | 0,556 | 0,421 | 0,273 | 0,1782 | 38,2% |

A taxa real é 8,07%. O baseline ganha da referência por **+0,064 de AUC**. Tirar as 10 features mudou o AUC da validação em 0,0001 (ruído; o limite do ruído é ~0,002), então a remoção não custou nada. O peso de classe não muda o AUC (0,7779 × 0,7786) e infla a PD média de 8% para 38%, então não segue adiante (decisão 31).

### Decis (validação, 114 features)
A taxa real sobe **em todos os 10 decis** (1,15% → 29,03%) e a PD média acompanha de perto (1,13% → 29,70%). O decil 10 captura 64% dos inadimplentes e tem lift de 3,6; o decil 1 tem 1,15% de inadimplência. A PD fica levemente abaixo da taxa real nos decis 7 a 9.

### Importância
1. **Os 3 scores externos** somam 33% do gain (posições 1, 2 e 4 nas duas rodadas): `score_externo_3` (14,6%), `score_externo_2` (13,4%), `score_externo_1` (5,0%); `tipo_organizacao` é a 3ª (gain), mas só a 6ª por SHAP.
2. As 38 primeiras features somam 80% do gain.
3. **Features removidas (decisão 36):** no baseline de 124 features, `moda_fundo_reparacao` e `tem_telefone_trabalho` tinham gain 0 (nunca usadas em um corte) e outras 8 tinham SHAP médio < 0,0001: `dias_vencido_bur_max`, `moda_estado_emergencia`, `qtd_solicitacoes_bureau_hora`, `regiao_registro_diferente_trabalho`, `flag_documento_5`, `possui_carro`, `regiao_registro_diferente_moradia`, `flag_documento_8`. Foram removidas **uma vez só**: com as 114, o próximo grupo já tem SHAP de 0,0002 a 0,0006 (`tem_email`, `cidade_registro_diferente_trabalho`, `flag_documento_6` etc.), e continuar cortando seria perseguir ruído.

### Justiça (1ª checagem, validação)
AUC parecido entre os grupos (0,777 em `F` e 0,772 em `M`; 0,75 a 0,79 no estado civil; `Unknown` tem 1 linha). Em `M` a PD média (9,2%) fica abaixo da taxa real (10,1%) e em `F` acima (7,3% × 7,1%): o modelo subestima um pouco o risco dos homens. **Só registrado** (decisão do usuário, 2026-12-09): `genero` não é feature do modelo, então não há o que tratar na política; a checagem completa fica para a política.

### Achados
1. **Sobreajuste forte:** AUC 0,891 no treino × 0,779 na validação, gap de **0,112** (limite de atenção: 0,05). É o alvo principal do tuning (regularização).
2. O early stopping parou na iteração **482** (`best_iteration`), que é o pico da AUC de validação em `curva.csv`: confirma que só a AUC foi usada como critério. Não há sinal de `learning_rate` alto.
3. Sem sinal de vazamento: a feature mais importante é um score externo, a esperada nesta base, e o AUC de 0,78 está na faixa típica dela.
4. Ordenação e calibração aceitáveis sem calibrar: PD média 7,9% × 8,07% real, decis em ordem.
5. 10 features sem utilidade removidas sem perda de AUC (decisão 36).
6. Limitação: o AUC da validação é otimista (ela faz early stopping **e** tuning; erro-padrão ≈ 0,004). O teste dá o número honesto (decisão 35).

### Espaço de busca da Etapa 5 (documentado agora, implementado lá)
Optuna TPE (`seed=42`), ~100 tentativas, objetivo = AUC na validação com early stopping; durante a busca `learning_rate = 0,05`, e o modelo final usa 0,02 (decisão 34).

| Parâmetro | Faixa | Escala |
|---|---|---|
| `num_leaves` | 16–256 | log |
| `min_child_samples` | 50–1000 | log |
| `feature_fraction` | 0,3–0,9 | linear |
| `bagging_fraction` (+ `bagging_freq=1`) | 0,6–1,0 | linear |
| `lambda_l1` | 1e-3–10 | log |
| `lambda_l2` | 1e-3–100 | log |
| `cat_smooth` | 1–100 | log |
| `min_data_per_group` | 50–500 | log |

Fora da busca: `scale_pos_weight`, `max_depth` (`num_leaves` já controla), `objective` e `metric`. Dado o gap do achado 1, as faixas de regularização (`min_child_samples`, `lambda_*`, `feature_fraction`) são as que mais importam.

### Perguntas para a Etapa 5
1. **Restrição monotônica** em `score_externo_1..3` (PD cai quando o score sobe)? Deixa o score explicável para a política, com custo pequeno de AUC. **Resposta: sim. Pela regra da decisão 40, a restrição custou 0,0004 de AUC e foi adotada (Etapa 5).**
2. **Tirar as 10 features sem utilidade?** **Resposta: sim, no script de features (Etapa 2), documentando o achado desta etapa (decisão 36).**
3. **Risco dos homens subestimado:** tratar na política ou só registrar? **Resposta: só registrar (decisão 37).**
4. **`.venv` de `credit-risk-dev`:** já existia; faltava instalar `requirements.txt` (agora instalado, com `lightgbm`). `optuna` entra na Etapa 5.

## Etapa 5: Tuning, modelo final e leitura única do teste

> **Situação (2026-12-10): executada.** Busca, modelo final, leitura única do teste e notebook rodados nesta máquina. O **teste já foi lido** (`teste_metricas.csv` existe): não reajustar nada olhando para ele.

### Objetivo da etapa
Reduzir o sobreajuste do baseline (gap treino − validação de **0,112**, achado 1 da Etapa 4), escolher o modelo final, compará-lo com o baseline e medir o desempenho no teste **uma única vez**.

### Como funciona
1. **Busca (Optuna):** 100 combinações dos 8 hiperparâmetros da Etapa 4. Cada tentativa treina um modelo com `learning_rate = 0,05` e é avaliada pelo AUC da validação. O Optuna usa as tentativas anteriores para sortear as próximas em regiões melhores (TPE).
2. **Escolha:** diferença de AUC menor que 0,002 é ruído. Entre as tentativas empatadas com a melhor, vence a de **menor gap**, ou seja, a que decorou menos o treino.
3. **Modelo final:** os parâmetros escolhidos com `learning_rate = 0,02` (passos menores, mais árvores), treinado duas vezes: livre e com **restrição monotônica** (a PD nunca sobe quando um score externo sobe). A restrição fica se custar menos de 0,002 de AUC.
4. **Ensaio antes do teste:** o script do teste recarrega os modelos salvos e confere que o AUC de validação é o mesmo registrado. Só depois abre o `teste.parquet`.
5. **Teste:** AUC, KS, calibração, decis e grupos do baseline e do final. As PDs ficam em `models/preds_teste.parquet` para a política não precisar ler o teste de novo.

### Como rodar (em outra máquina)
`data/` e `models/` não vão para o Git. Há dois jeitos de tê-los na outra máquina:

- **Copiar (recomendado, mesma divisão e mesmo baseline):** `data/processed/treino.parquet`, `validacao.parquet`, `teste.parquet` e `models/lgbm_baseline.txt` (cerca de 54 MB), nas mesmas pastas.
- **Gerar de novo:** pôr os CSVs em `data/raw/` e rodar `src.eda`, `src.features`, `src.split` e `src.modelo baseline`, nessa ordem (eles reescrevem os CSVs das Etapas 1 a 4).

Depois, no PowerShell, dentro da pasta do projeto (Python 3.12):
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/
.venv\Scripts\python -W ignore -m src.modelo tuning
.venv\Scripts\python -m src.avaliacao
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/05_tuning_teste.ipynb
```
- O `python -m src.modelo tuning` leva de 1h a 1h45 (estimativa da máquina original), imprime uma linha por tentativa e **não retoma se for interrompido**: recomeça do zero. O computador não pode suspender.
- `-W ignore` só esconde o aviso de que o parâmetro `eval_set` do LightGBM vai mudar numa versão futura.
- O `python -m src.avaliacao` lê o teste **uma vez**. Se `teste_metricas.csv` já existir, entra no **modo de reprodução** (decisão 45): não reescreve nenhum relatório, só confere que as métricas do teste batem com as registradas (< 1e-6) e salva `models/preds_teste.parquet`; se não baterem, para com erro sem salvar. Não apagar o arquivo para rodar de novo, nem reajustar o modelo depois de ver o teste.
- O notebook só pode ser executado depois dos dois pipelines.

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `src/config.py` | ganhou `REPORTS_05`, `N_TENTATIVAS`, `LR_FINAL`, `MONOTONAS` e `RUIDO_AUC` |
| `src/modelo.py` | ganhou `espaco(trial)`: o espaço de busca |
| `src/modelo.py` (bloco `__main__`, `tuning`) | busca → escolha → modelo final com e sem monotonia → comparação → diagnósticos (não lê o teste) |
| `src/avaliacao.py` (bloco `__main__`) | a única leitura do teste |
| `tests/test_avaliacao.py` | ganhou o teste do espaço de busca |
| `notebooks/05_tuning_teste.ipynb` | histórico da busca, importância dos hiperparâmetros, AUC × gap, antes × depois, curva, features, validação × teste |
| `models/lgbm_final.txt` | modelo adotado (gerado na execução) |
| `reports/etapa_05/trials.csv`, `importancia_hiper.csv` | as 100 tentativas (com a escolhida) e o peso de cada hiperparâmetro |
| `reports/etapa_05/metricas.csv` | baseline, final e final monotônico × treino e validação, com gap e qual foi adotado |
| `reports/etapa_05/decis.csv`, `por_grupo.csv`, `curva.csv`, `importancia.csv` | diagnósticos na validação |
| `reports/etapa_05/teste_metricas.csv`, `teste_decis.csv`, `teste_por_grupo.csv` | resultados do teste |

### O que já foi conferido
- 18 testes passando.
- Ensaio dos dois pipelines de ponta a ponta numa pasta temporária, com 2 tentativas e a **validação no lugar do teste**, incluindo a guarda contra releitura.

### Preparação nesta máquina (2026-12-10)
`data/processed` estava desatualizado (o `base_modelo.parquet` era anterior à última mudança da Etapa 2), e faltavam a divisão e o baseline. As Etapas 2, 3 e 4 foram rodadas de novo: os CSVs de `reports/etapa_02` a `etapa_04` saíram **idênticos** aos do Git e o AUC de validação do baseline repetiu 0,7786. A divisão e o baseline são os mesmos da máquina original (decisão 44).

### Resultados da busca
- 100 tentativas (`trials.csv`), melhor AUC de validação **0,7851** (tentativa 83, gap 0,071).
- **80 das 100 tentativas** ficaram a menos de 0,002 da melhor: o AUC é um platô largo e quase qualquer combinação razoável dá o mesmo resultado. O que muda entre elas é o gap (0,053 a 0,126).
- **Escolhida: tentativa 41** (AUC 0,7839, gap **0,053**, o menor das 100). Parâmetros: `num_leaves` 18, `min_child_samples` 790, `feature_fraction` 0,42, `bagging_fraction` 0,99, `lambda_l1` 0,46, `lambda_l2` 0,004, `cat_smooth` 47, `min_data_per_group` 106. São árvores pequenas, com folhas grandes e poucas colunas por árvore: regularização pelo formato, não pelas penalidades `lambda`.
- Hiperparâmetros que mais mexem no AUC (`importancia_hiper.csv`): `bagging_fraction` (25%), `lambda_l1` (22%), `min_data_per_group` (21%) e `min_child_samples` (17%).

### Modelo final e monotonia
| Modelo | AUC treino | AUC validação | Gap | KS validação | Iterações |
|---|---|---|---|---|---|
| baseline | 0,8907 | 0,7786 | 0,112 | 0,423 | 482 |
| final (livre) | 0,8617 | 0,7847 | 0,077 | 0,433 | 2.320 |
| **final_monotono (adotado)** | 0,8538 | **0,7843** | **0,070** | 0,434 | 2.106 |

- A restrição monotônica custou **0,0004** de AUC, abaixo do ruído de 0,002: **adotada** (decisão 40). De quebra, o gap ficou menor.
- Com `learning_rate` 0,02 o gap subiu de 0,053 (busca, 568 iterações) para 0,070 (2.106 iterações): o passo menor deixou o modelo fazer mais árvores, e ele decorou um pouco mais. O AUC de validação subiu só 0,0004.
- Calibração na validação: PD média 8,01% × taxa real 8,07%; Brier 0,0659 (baseline 0,0664).

### Teste (leitura única)
| Modelo | AUC | Gini | KS | PR-AUC | Brier | PD média | Taxa real |
|---|---|---|---|---|---|---|---|
| baseline | 0,7816 | 0,563 | 0,430 | 0,272 | 0,0663 | 7,94% | 8,07% |
| **final** | **0,7872** | **0,574** | **0,438** | 0,280 | 0,0661 | 8,02% | 8,07% |

- O final ganha **0,0056** de AUC do baseline no teste, acima do ruído: o tuning melhorou o modelo de verdade, e não só o gap.
- O AUC do teste (0,787) ficou **acima** do da validação (0,784). O otimismo esperado da validação (achado 6 da Etapa 4) não apareceu; a diferença está dentro do erro-padrão (≈ 0,004).
- Decis do teste em ordem e calibrados: decil 10 com PD 31,0% × 29,9% real; decil 1 com 0,96% × 0,91%. Os 10% de maior PD concentram 37% dos inadimplentes, e os 20% de maior PD concentram 58% (`teste_decis.csv`).

### Achados
1. O tuning reduziu o gap de 0,112 para 0,070 e ganhou 0,006 de AUC no teste. O gap ainda passa do limite de atenção de 0,05, mas a validação e o teste não pioram com ele, então é decoreba do treino sem custo fora dele.
2. O AUC é um platô (80 de 100 tentativas empatadas): mais busca dificilmente sobe o AUC; ganhos futuros viriam de features, não de hiperparâmetros.
3. A monotonia nos três scores externos saiu quase de graça (−0,0004 de AUC), e a política pode afirmar que um score externo maior nunca aumenta a PD.
4. Os scores externos 2 e 3 continuam no topo (27% do gain juntos), seguidos de `anuidade_credito` e `score_externo_1`.
5. **Risco dos homens ainda subestimado no teste:** PD média 9,45% × 10,23% real em `M`; em `F`, 7,28% × 6,96%. AUC parecido (0,784 × 0,783). Só registrado (decisão 37).
6. O modelo está calibrado sem calibração (PD média 8,02% × 8,07%), então a política pode usar a PD como está.

### Perguntas para a política (respondidas em 2026-12-11: decisões 47 a 50)
1. **Faixas de score:** quantas e como cortar (por decis da PD, por taxa de inadimplência alvo ou por aprovação alvo)? O corte é escolhido na validação e só confirmado em `models/preds_teste.parquet`.
2. **Subestimação em `M`:** a política deve olhar a taxa real por faixa separada por gênero (só como checagem de justiça), ou basta registrar?
3. **Calibração:** usar a PD como está (recomendado, achado 6) ou aplicar Platt/isotônica na validação?

---

## Etapa 6: Política de score

> **Situação (2026-12-11): executada.** Etapa 5 regerada nesta máquina (relatórios idênticos ao Git), PDs do teste salvas no modo de reprodução (decisão 45), política e notebook rodados.

### Objetivo da etapa
Transformar a PD do modelo final num **score** e em **faixas com decisão** (aprovar, analisar, recusar), escolhendo tudo na validação e só confirmando no teste, **sem abrir o `teste.parquet` de novo** (decisões 29 e 42).

### Como funciona
1. **PD da validação:** o pipeline carrega `models/lgbm_final.txt`, prevê a validação e confere que o AUC é o mesmo de `reports/etapa_05/metricas.csv` (< 1e-6).
2. **Score (escala PDO, decisão 46):** cada PD vira um score.
3. **Faixas (decisão 47):** 5 faixas pelos próprios valores de PD (3%, 6%, 12%, 25%), fixos de antemão; nada é ajustado. A validação só confere que a taxa real sobe de A para E e se cai dentro do intervalo de cada faixa.
4. **Decisão por faixa (decisão 48):** A e B aprovar, C analisar, D e E recusar.
5. **Confirmação no teste:** os mesmos cortes nas PDs já salvas em `models/preds_teste.parquet`. Só registro, sem assert de ordem; se o teste discordar, vira achado, não corte novo.

### O score em escala PDO, passo a passo
- **Odds** é a chance de ser bom contra a de ser mau: odds = (1 − PD) / PD. PD de 2% → 98 / 2 = **49 bons para cada mau**.
- **Por que o log:** a PD vai de 0 a 1 e as odds de 0 ao infinito, com passos desiguais. No **log das odds**, dobrar a chance de ser bom soma sempre o mesmo valor (ln 2), em qualquer ponto da escala. Por isso o score fica numa régua "linear em risco".
- **A escala:** `score = 600 + 20/ln(2) × ln(odds / 50)`.
  - **600** é a âncora: quem tem **50 bons para 1 mau** (PD = 1/51 ≈ 1,96%) tem 600 pontos.
  - **PDO = 20** ("points to double the odds"): **+20 pontos = a chance de ser bom dobra**; −20 pontos = cai pela metade. 620 pontos = 100 bons por mau; 580 = 25.
- Score maior = risco menor. A transformação é monotônica: **não muda AUC, KS nem a ordem dos clientes**; é só uma régua mais fácil de ler do que a PD.

| PD | Odds (bons por mau) | Score |
|---|---|---|
| 0,5% | 199 | 640 |
| 0,99% | 100 | 620 |
| **1,96%** | **50** | **600** |
| 3% (corte A/B) | 32,3 | 587 |
| 6% (corte B/C) | 15,7 | 567 |
| 12% (corte C/D) | 7,3 | 545 |
| 25% (corte D/E) | 3 | 519 |
| 50% | 1 | 487 |

### Como rodar
```
.venv\Scripts\python -m pytest tests/
.venv\Scripts\python -m src.politica
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/06_politica.ipynb
```
Leva segundos. Precisa de `models/lgbm_final.txt` (Etapa 5, `src.modelo tuning`) e `models/preds_teste.parquet` (`src.avaliacao`).

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `src/config.py` | ganhou `REPORTS_06`, `SCORE_BASE`, `ODDS_BASE`, `PDO`, `CORTES_PD` e `REGRA` |
| `src/politica.py` | `score(pd)`, `faixas(pd)`, `tabela(y, pd)` e `curva_aprovacao(y, pd)`; no fim, o pipeline da etapa |
| `tests/test_politica.py` | PD 1/51 → 600; odds × 2 → +20; score cai com a PD; faixas nos cortes; tabela e curva |
| `notebooks/06_politica.ipynb` | PD → score, faixas, validação × teste, curva de aprovação |
| `reports/etapa_06/faixas_validacao.csv`, `faixas_teste.csv` | por faixa: n, % dos clientes, PD média, taxa real, % dos maus, limites de PD e de score, taxa no intervalo, decisão |
| `reports/etapa_06/curva_aprovacao.csv` | aprovando de 5% a 100% (menor PD primeiro): PD e score de corte, % de maus entre os aprovados e % dos maus recusados |

### Reorganização do código (2026-12-11, decisão 51)
Os 6 scripts soltos de pipeline (um por etapa) deixaram de existir: o pipeline de cada etapa agora fica num bloco `if __name__ == "__main__":` no fim do módulo que ele usa (`src.eda`, `src.features`, `src.split`, `src.modelo baseline|tuning`, `src.avaliacao`, `src.politica`). A lógica não mudou; em `src/modelo.py`, o cálculo de importância e da curva de aprendizado, antes repetido nas Etapas 4 e 5, virou as funções `importancia` e `curva`. Conferência: `python -m src.eda`, `src.features` e `src.split` rodados de novo com `git diff reports/` vazio; a Etapa 5 (`python -m src.modelo tuning`, ~2h) também reproduziu: `trials.csv`, `metricas.csv`, `decis.csv`, `por_grupo.csv`, `curva.csv` e `importancia.csv` idênticos (diferença 0); `importancia_hiper.csv` diferiu em 7e-18 (ruído de ponto flutuante do Optuna) e foi mantido o do Git. Mesma tentativa escolhida (41) e mesmo AUC adotado (0,7843).

### Faixas na validação
| Faixa | Score | Clientes | PD média | Taxa real | % dos maus | Decisão |
|---|---|---:|---:|---:|---:|---|
| A | ≥ 587 | 15.139 (32,8%) | 1,80% | 1,77% | 7,2% | aprovar |
| B | 567 a 587 | 12.119 (26,3%) | 4,33% | 4,23% | 13,8% | aprovar |
| C | 545 a 567 | 9.871 (21,4%) | 8,47% | 8,81% | 23,4% | analisar |
| D | 519 a 545 | 6.355 (13,8%) | 17,01% | 17,21% | 29,4% | recusar |
| E | < 519 | 2.643 (5,7%) | 37,14% | 37,04% | 26,3% | recusar |

- A taxa real sobe em todas as faixas (1,8% → 37,0%) e **cai dentro do intervalo de PD de cada faixa** (`taxa_no_intervalo` verdadeiro nas 5): a PD calibrada vale como risco da faixa.
- Por decisão: **aprovar 59,1%** dos clientes com 2,87% de inadimplência (21,0% dos maus); **analisar 21,4%** (8,81%; 23,4% dos maus); **recusar 19,5%** (23,0%; **55,7% dos maus**).

### Confirmação no teste
| Faixa | Clientes | PD média | Taxa real | % dos maus | Decisão |
|---|---:|---:|---:|---:|---|
| A | 15.315 (33,2%) | 1,80% | 1,64% | 6,7% | aprovar |
| B | 12.201 (26,5%) | 4,31% | 4,34% | 14,2% | aprovar |
| C | 9.709 (21,1%) | 8,47% | 8,68% | 22,6% | analisar |
| D | 6.135 (13,3%) | 17,04% | 18,55% | 30,6% | recusar |
| E | 2.767 (6,0%) | 37,26% | 34,80% | 25,9% | recusar |

- Os mesmos cortes repetem a validação: aprovar **59,7%** (2,83% de inadimplência), analisar 21,1% (8,68%), recusar 19,3% (23,6%; **56,4% dos maus**).
- Ordem mantida e taxa real dentro do intervalo nas 5 faixas. Maior desvio em D (PD 17,0% × 18,6% real) e E (37,3% × 34,8%), ambas recusadas: não muda nenhuma decisão. Só registro (decisão 42).

### Curva de aprovação (validação)
`curva_aprovacao.csv` ordena os clientes do menor para o maior risco e mede o que acontece aprovando de 5% a 100%:
- aprovando 60% (corte em PD 6,1%, score ≈ 566, perto da regra A+B), a inadimplência dos aprovados é **2,92%**, contra 8,07% aprovando todos; 78% dos maus ficam de fora;
- aprovando 80% (PD 11,8%, score ≈ 545, perto de A+B+C), 4,41%; aprovando 90%, 5,61%.
- Cada 10 pontos percentuais a mais de aprovação custam cada vez mais inadimplência: a curva acelera depois de ~80%.

### Achados
1. As faixas fixas pela PD funcionaram sem ajuste: taxa real crescente e dentro do intervalo de PD em todas as faixas, na validação **e** no teste.
2. A regra separa bem os extremos: aprovar ~59% dos clientes deixa a inadimplência em ~2,9% (um terço da média), e recusar ~19% tira ~56% dos maus.
3. A faixa C (21% dos clientes, ~8,8% de inadimplência, igual à média da base) concentra o trabalho de análise: é onde o modelo menos decide.
4. Teste e validação concordam faixa a faixa (diferença de participação < 1 p.p.); os desvios maiores (D e E) ficam em faixas recusadas.
5. O score é só outra régua da PD: os cortes 3/6/12/25% viram 587/567/545/519 pontos.

---

## Etapa 7: Avaliação do modelo final

> **Situação (2026-12-11): executada.** Notebook rodado de ponta a ponta.

### Objetivo da etapa
Juntar num lugar só a avaliação do modelo final no **teste**: discriminação, calibração e, principalmente, as **taxas de inadimplência** de cada corte de PD e da política adotada, em forma de matriz de confusão. Nada é escolhido aqui e o `teste.parquet` não é aberto: tudo sai das PDs já salvas em `models/preds_teste.parquet` (Etapa 5) e dos cortes fixos de `config.CORTES_PD` (Etapa 6).

### Como rodar
```
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/07_avaliacao_final.ipynb
```
Leva segundos. Precisa de `models/preds_teste.parquet` (`src.avaliacao`) e `reports/etapa_06/faixas_teste.csv` (`src.politica`).

### O que é cada arquivo
| Arquivo | Papel |
|---|---|
| `notebooks/07_avaliacao_final.ipynb` | métricas, ROC e KS, decis, matrizes de confusão por corte de PD, matriz da política e cenários da faixa C |

O notebook confere duas vezes que lê os mesmos números já registrados: as métricas recalculadas batem com `reports/etapa_05/teste_metricas.csv` (< 1e-6) e as contagens por decisão batem com `reports/etapa_06/faixas_teste.csv`.

### Métricas no teste
| Modelo | AUC | Gini | KS | PR-AUC | Brier | PD média | Taxa real |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0,7816 | 0,5633 | 0,4298 | 0,2720 | 0,0663 | 7,94% | 8,07% |
| **final** | **0,7872** | **0,5743** | **0,4378** | **0,2795** | **0,0661** | **8,02%** | 8,07% |

Por decil, a taxa real sobe em todos (0,91% no 1º → 29,9% no 10º) e a PD média acompanha (0,96% → 31,0%). O 10º decil tem 3,7 vezes a taxa média.

### Matrizes de confusão por corte de PD (teste, modelo final)
Regra: **PD > corte → recusa** (previsto inadimplente), senão aprova. 46.127 clientes, 3.724 inadimplentes (8,07%).

| Corte | Adimpl. aprovados (VN) | Adimpl. recusados (FP) | Inadimpl. aprovados (FN) | Inadimpl. recusados (VP) |
|---|---:|---:|---:|---:|
| 3% | 15.064 | 27.339 | 251 | 3.473 |
| 6% | 26.736 | 15.667 | 780 | 2.944 |
| 12% | 35.602 | 6.801 | 1.623 | 2.101 |
| 25% | 40.599 | 1.804 | 2.761 | 963 |

As taxas de inadimplência de cada corte:
- **inadimplência dos aprovados** = FN / (VN + FN): o risco que fica na carteira;
- **inadimplência dos recusados** = VP / (VP + FP): a precisão;
- **maus capturados** = VP / (VP + FN): o recall;
- **bons recusados** = FP / (VN + FP): a receita perdida.

| Corte | Modelo | % aprovados | Inadimpl. aprovados | Inadimpl. recusados | Maus capturados | Bons recusados |
|---|---|---:|---:|---:|---:|---:|
| 3% | baseline | 32,7% | 1,86% | 11,10% | 92,5% | 65,1% |
| 3% | **final** | 33,2% | **1,64%** | 11,27% | **93,3%** | 64,5% |
| 6% | baseline | 60,1% | 2,97% | 15,75% | 77,9% | 36,6% |
| 6% | **final** | 59,7% | **2,83%** | 15,82% | **79,1%** | 36,9% |
| 12% | baseline | 81,0% | 4,50% | 23,29% | 54,9% | 15,9% |
| 12% | **final** | 80,7% | **4,36%** | 23,60% | **56,4%** | 16,0% |
| 25% | baseline | 94,2% | 6,43% | 34,57% | 25,0% | 4,2% |
| 25% | **final** | 94,0% | **6,37%** | 34,80% | **25,9%** | 4,3% |

### Matriz da política adotada (teste)
| Decisão | Adimplentes | Inadimplentes | Clientes | Taxa de inadimplência | % dos maus |
|---|---:|---:|---:|---:|---:|
| aprovar (A, B) | 26.736 | 780 | 27.516 (59,7%) | **2,83%** | 20,9% |
| analisar (C) | 8.866 | 843 | 9.709 (21,0%) | 8,68% | 22,6% |
| recusar (D, E) | 6.801 | 2.101 | 8.902 (19,3%) | **23,60%** | **56,4%** |

A faixa C vai para um analista, então a política vira uma matriz 2×2 em dois extremos: **C toda recusada** é o corte de 6% (aprova 59,7%, inadimplência dos aprovados 2,83%) e **C toda aprovada** é o corte de 12% (aprova 80,7%, inadimplência de 4,36%). O resultado real fica entre os dois e depende de quanto o analista aprova da faixa C.

### Achados
1. O modelo final supera o baseline em todas as métricas do teste e, **em todos os cortes**, aprova com menos inadimplência e captura mais maus, aprovando praticamente a mesma fatia de clientes.
2. A PD está calibrada no teste (8,02% × 8,07% no total, decis em ordem), então os cortes de PD podem ser lidos direto como limite de risco.
3. A política adotada aprova ~60% dos clientes com 2,83% de inadimplência (35% da taxa média) e recusa ~19% tirando 56% dos maus.
4. O custo aparece nas matrizes: para tirar 79% dos maus (corte de 6%), também ficam de fora 37% dos bons. Como a classe é rara (8%), a inadimplência entre os recusados pela política não passa de 24%: a maioria dos recusados é adimplente.
5. A acurácia não serve para escolher corte: aprovar todo mundo daria 91,9% de acerto e zero maus capturados. Por isso as matrizes são lidas pelas taxas de inadimplência, não pelo acerto.

---

## Registro de decisões
Uma entrada por decisão, na ordem do pipeline.

**1. Objetivo: previsão no dia 0 + política de score** (2026-12-08)
- Decisão: prever a inadimplência com o que se sabe no dia 0 do empréstimo, sem usar nada do empréstimo atual como feature; a probabilidade vira faixas de score.
- Alternativas: prever durante a vida do empréstimo (behavior score).
- Motivo: é o momento da decisão de conceder o crédito (application score).
- Fonte: `dados_descricao_colunas.csv` (as colunas `DAYS_*` são relativas à data do pedido).

**2. Escopo da Etapa 1: só colunas originais** (2026-12-08)
- Decisão: sem features novas e sem unir tabelas; só entender os dados e decidir manter/descartar/discutir.
- Alternativas: já agregar o histórico por cliente.
- Motivo: decidir primeiro o que entra, com a justificativa documentada.
- Fonte: plano `plans/etapa_01_entendimento_dados.md`.

**3. Ambiente: pandas + matplotlib, tudo em português** (2026-12-08)
- Decisão: Python 3.12, pandas 3.1, pyarrow, matplotlib, jupyter, pytest (`requirements.txt`).
- Alternativas: polars, seaborn/plotly.
- Motivo: as bibliotecas mais comuns e documentadas, mais fáceis de aprender.
- Fonte: documentação do pandas (pandas.pydata.org).

**4. Leitura: CSV → Parquet em `data/interim/`, nomes em português** (2026-12-08)
- Decisão: converter uma vez e ler os Parquets daí em diante.
- Alternativas: ler o CSV toda vez.
- Motivo: o Parquet é colunar e lê só as colunas pedidas, então é muito mais rápido e menor.
- Fonte: documentação do pandas `DataFrame.to_parquet`; Apache Parquet (parquet.apache.org).

**4b. Filtro: só linhas ligadas a um cliente do treino, em cadeia, já no Parquet** (2026-12-08)
- Decisão: treino → bureau e anteriores (por `id_cliente`) → saldo do bureau (por `id_bureau`) → pagamentos, pos, cartão (por `id_aplicacao_anterior`). As remoções ficam em `filtro.csv`.
- Alternativas: manter tudo e filtrar só na análise.
- Motivo: as linhas removidas são de clientes que não temos (eram da base de teste do Kaggle) e só distorceriam as contas.
- Fonte: `reports/etapa_01/filtro.csv`.

**5. Perfil: chaves compostas, duplicatas, resumos sem ids** (2026-12-08)
- Decisão: checar se a chave declarada no `JOINS_E_METADADOS.md` é única e contar linhas 100% duplicadas; resumo numérico sem os ids; resumo categórico à parte.
- Alternativas: confiar na chave declarada.
- Motivo: uma chave que não é única muda a granularidade (caso de `pagamentos`).
- Fonte: documentação do pandas `DataFrame.duplicated` e `DataFrame.describe`.

**6. Períodos: só informação conhecida até o dia 0** (2026-12-08)
- Decisão: datas **previstas** em contrato continuam, mesmo se > 0; **eventos observados** com valor > 0 são vazamento; atrasos de contratos anteriores podem ficar, nada do empréstimo atual. Lista de observados em `config.EVENTOS_OBSERVADOS`.
- Complemento (implementação, 2026-12-08): entraram também na lista `dias_ate_decisao`, `dias_desde_credito`, `mes_relativo` e as 5 datas `dias_desde_*` do treino, que pela descrição do dicionário também são eventos observados. Nenhuma tem valor > 0, então isso não muda nenhuma decisão, mas deixa a checagem completa.
- Alternativas: tratar toda data > 0 como vazamento.
- Motivo: uma data prevista no contrato já é conhecida no dia 0; um evento observado depois do dia 0 não é (vazamento de dados / data leakage).
- Fonte: `dados_descricao_colunas.csv` (descrições das colunas `DAYS_*`); scikit-learn User Guide, seção "Data leakage" (Common pitfalls).

**6b. Sentinela 365243 não conta como valor > 0 nem entra na correlação** (2026-12-08, na implementação; confirmada pelo usuário em 2026-12-09)
- Decisão: na checagem de vazamento e no |r|, 365243 é tratado como "data não existe" (fora da conta). No `periodos.csv`, ele é contado à parte.
- Alternativas: contar o sentinela como valor > 0, mas aí `dias_ate_primeiro_saque` sairia por vazamento sem ter evento depois do dia 0; ou deixá-lo na correlação, mas aí o r entre datas seria inflado porque o sentinela aparece nas mesmas linhas.
- Motivo: o sentinela é um código de ausência (≈ 1000 anos no futuro) e não um evento observado.
- Fonte: `reports/etapa_01/periodos.csv` (colunas `qtd_365243` e `qtd_maior_que_zero`).

**7. Alvo = `tem_atraso` binário** (2026-12-08)
- Decisão: 1 = inadimplente, 0 = adimplente, como o `TARGET` da competição.
- Alternativas: reconstruir atraso de 60/90 dias (descartada pelo usuário).
- Motivo: é o alvo oficial dos dados. Limitação: o dicionário fala em "atraso de mais de X dias em uma das primeiras Y parcelas" sem dizer X e Y.
- Fonte: `dados_descricao_colunas.csv` (linha TARGET); página de dados da competição Kaggle "Home Credit Default Risk".

**8. Validação das colunas** (2026-12-08)
- Decisão: vazamento, quase constante (≥ 99%) e redundante (|r| > 0,95) descartam; > 90% de nulos vai para discussão e prevalece sobre quase constante; coluna principal cai em discutir em vez de sair; evento observado com qualquer valor > 0 tira a coluna inteira; a relação com o alvo fica para depois.
- Alternativas: descartar por nulos > 60%; descartar por IV < 0,02.
- Motivo: tirar só o que é claramente inútil ou proibido, sem olhar o alvo, para não decidir com base no que o modelo vai prever.
- Fonte: documentação do pandas `DataFrame.corr` e `Series.value_counts`; scikit-learn `VarianceThreshold` (referência para o critério de quase constante); `reports/etapa_01/colunas.csv`.

**8b. Datas fora do critério de redundância** (2026-12-09, resposta à pergunta 1 da Etapa 1)
- Decisão: colunas de data (`dias_*`, menos as contagens de atraso de `DIAS_CONTAGEM`) não entram no |r| > 0,95, nem nas tabelas originais nem nas features agregadas. A Etapa 1 foi rodada de novo e 5 colunas passaram a "manter".
- Alternativas: manter a regra (perder as 4 datas de anteriores e só segurar `dias_entrada_pagamento` por ser principal).
- Motivo: duas datas relativas ao dia 0 se correlacionam porque as duas medem "há quanto tempo foi". A informação útil está na diferença entre elas (duração do contrato, atraso do pagamento), que só dá para calcular com as duas colunas.
- Fonte: Etapa 1, Achado 1; `notebooks/01_entendimento_dados.ipynb`, seção 6b; `tests/test_eda.py::test_datas_fora_da_redundancia`.

**9. Colunas em "discutir" e quase constantes por linha** (2026-12-09, perguntas 3 e 4 da Etapa 1)
- Decisão: `dias_vencido` e `dias_entrada_pagamento` ficam. `valor_credito_vencido`, `qtd_creditos_prorrogados` e as duas flags de última aplicação voltam e são reavaliadas depois de agregar por cliente (`config.VOLTAM`). `taxa_juros_primaria` e `taxa_juros_privilegiada` saem (`config.SAEM`).
- Alternativas: aplicar a regra da Etapa 1 (descartar as quase constantes por linha).
- Motivo: um evento raro por linha (crédito vencido, prorrogação) pode atingir uma parte relevante dos clientes, e em crédito esse evento costuma ser o sinal de risco. As taxas têm 99,66% de nulos.
- Fonte: Etapa 1, Achados 2 e 4; `reports/etapa_02/colunas_origem.csv`.

**10. `dia_semana_inicio_processo` e `hora_inicio_processo_appr` saem** (2026-12-09, decisão do usuário)
- Decisão: as duas saem do treino e dos pedidos anteriores.
- Alternativas: manter (passaram nos critérios técnicos).
- Motivo: descrevem o processo, não o cliente, e podem captar hábitos operacionais da época da coleta que não se repetem em produção.
- Fonte: Etapa 1, Achado 8.

**11. `genero` e `estado_civil` fora do modelo; `qtd_filhos` fica** (2026-12-09, pergunta 5 da Etapa 1 e decisão do usuário)
- Decisão: as duas ficam em `base_modelo.parquet` só para a checagem de justiça do score (`config.FORA_DO_MODELO`) e não entram na validação nem nas features. `qtd_filhos` é feature e também entra na checagem (`config.COLUNAS_JUSTICA`).
- Alternativas: usar como feature; apagar da base.
- Motivo: decidir crédito por gênero ou estado civil é discriminatório. Guardar as colunas permite medir se o score trata os grupos de forma parecida.
- Fonte: LGPD (Lei 13.709/2018), art. 6º, IX (não discriminação); Etapa 1, Achado 7.

**12. Remover as 17 linhas do bureau atualizadas depois do dia 0** (2026-12-09, pergunta 2 da Etapa 1)
- Decisão: saem os 17 créditos com `dias_desde_atualizacao_credito` > 0 e os 102 meses deles no saldo mensal (`tratamento.remover_atualizacao_futura`). A coluna volta.
- Alternativas: descartar a coluna inteira (regra da Etapa 1).
- Motivo: o vazamento está nas 17 linhas e não na coluna. As outras colunas dessas linhas (dívida, status) podem refletir um momento posterior ao dia 0.
- Fonte: `reports/etapa_01/periodos.csv`; `reports/etapa_02/tratamento.csv`.

**13. Sentinela 365243 → nulo, com o indicador `sem_emprego`** (2026-12-09, pergunta 7 da Etapa 1; confirma a 6b)
- Decisão: em toda coluna `dias_*`, 365243 vira nulo. No treino, antes disso, cria-se `sem_emprego` = 1 quando `dias_desde_emprego_atual` = 365243.
- Alternativas: manter o número (distorce médias, diferenças e correlações); trocar por um valor fixo.
- Motivo: é um código de "não existe" e não uma data. No emprego, o código carrega informação (aposentado ou desempregado), por isso vira um indicador.
- Fonte: `reports/etapa_01/periodos.csv`; `tests/test_tratamento.py::test_limpar_sentinela_e_xna`.

**14. `XNA`/`XAP` → nulo; categóricas → `category`** (2026-12-09, na implementação)
- Decisão: os códigos de "não se aplica" viram nulo, e o texto vira o tipo `category` do pandas, sem target encoding.
- Alternativas: tratar XNA como uma categoria; one-hot; target encoding.
- Motivo: XNA/XAP não são categorias reais. O LightGBM trata `category` e nulos direto, e sem target encoding não existe risco de vazar o alvo.
- Fonte: documentação do LightGBM, "Advanced Topics" (Categorical Feature Support e Missing Value Handle); documentação do pandas, "Categorical data".

**15. Conferência de eventos observados depois do tratamento** (2026-12-09)
- Decisão: `tratamento.checar_eventos` para o pipeline se qualquer coluna de `EVENTOS_OBSERVADOS` tiver valor > 0, em qualquer tabela, depois da limpeza.
- Alternativas: confiar no `validar_colunas` da base agregada.
- Motivo: o `validar_colunas` só testa vazamento pelo nome exato da coluna, e os nomes agregados (`..._bur_max`) passariam sem checagem.
- Fonte: `tests/test_tratamento.py::test_checar_eventos`.

**16. Agregação neto → filho → cliente, com pagamentos somados por parcela** (2026-12-09)
- Decisão: pagamentos, POS e cartão viram uma linha por contrato anterior. O saldo mensal vira uma linha por crédito do bureau. Depois, anteriores e bureau viram uma linha por cliente, com média e máximo dos agregados de contrato. Em pagamentos, os pagamentos parciais são somados por `id_aplicacao_anterior + numero_versao_parcela + numero_parcela` antes de medir o atraso. Nome das features: `<coluna>_<tabela>_<estatística>`.
- Alternativas: agregar direto do neto para o cliente; medir o atraso por pagamento.
- Motivo: o modelo precisa de uma linha por cliente. Medir por pagamento contaria um pagamento parcial como parcela inteira (a Etapa 1 mostrou que 1 linha = 1 pagamento).
- Fonte: documentação do pandas, "Group by: split-apply-combine" (named aggregation); `notebooks/02_tratamento_features.ipynb`, seção 2a; `tests/test_features.py::test_agregar_pagamentos`.

**17. Parcela sem pagamento** (2026-12-09)
- Decisão: quando a parcela não tem pagamento (`dias_entrada_pagamento` nulo, 0,02%), o atraso fica nulo e `falta_pagar` = valor esperado.
- Alternativas: tirar essas parcelas; considerar o atraso até o dia 0.
- Motivo: sem a data do pagamento não dá para medir o atraso, mas dá para saber que nada foi pago.
- Fonte: `tests/test_features.py::test_agregar_pagamentos`.

**18. Razões com divisão por zero → nulo** (2026-12-09)
- Decisão: toda razão passa por `features.dividir`, que troca `inf`/`-inf` por nulo (limite 0, mínimo 0, membros da família nulos etc.).
- Alternativas: somar um valor pequeno ao denominador; trocar por 0.
- Motivo: `inf` quebraria o `corr()` do `validar_colunas`. Nulo diz a verdade (a razão não existe), e o LightGBM aceita nulo.
- Fonte: `tests/test_features.py::test_dividir_por_zero_vira_nulo`.

**19. Colunas do histórico não agregadas ficam de fora** (2026-12-09, decisão do usuário)
- Decisão: as numéricas que a Etapa 1 manteve mas o plano não agrega (por exemplo `valor_credito_limite`, `valor_entrada`, `area_loja_vendedor` e os demais saques do cartão) e as categóricas dos pedidos anteriores saem com o motivo "não agregada nesta etapa".
- Alternativas: agregar tudo (média/máximo ou proporções por cliente).
- Motivo: começar com features que têm uma leitura clara de risco. Dá para incluir as outras se a modelagem pedir.
- Fonte: `reports/etapa_02/colunas_origem.csv`.

**20. Cliente sem histórico fica com nulo** (2026-12-09, pergunta 8 da Etapa 1)
- Decisão: left join dos agregados no treino. Quem não tem bureau (14,3%) ou pedidos anteriores (5,3%) fica com nulo nessas features.
- Alternativas: preencher com 0 ou com a mediana.
- Motivo: "sem histórico" é diferente de "histórico com valor 0". O LightGBM aprende para que lado mandar os nulos.
- Fonte: documentação do LightGBM, "Advanced Topics" (Missing Value Handle); `tests/test_features.py::test_cliente_sem_historico_fica_nulo`.

**21. Seleção final pelos critérios da Etapa 1, na base agregada** (2026-12-09, decisão do usuário)
- Decisão: `validar_colunas` roda na base por cliente (sem id, alvo, `genero` e `estado_civil`). Quase constante e redundante descartam. Mais de 90% de nulos ficaria fora da base até o usuário decidir, mas nesta rodada nenhuma feature chegou a isso. As colunas de `VOLTAM` também podem cair aqui, e as duas flags caíram (Achado 2).
- Alternativas: selecionar pela relação com o alvo (IV, importância do modelo).
- Motivo: decidir sem olhar o alvo evita escolher features com base no que o modelo vai prever. A seleção pelo alvo, se houver, fica para depois da divisão, só com o conjunto de treino.
- Fonte: `reports/etapa_02/features.csv`; scikit-learn User Guide, seção "Data leakage" (Common pitfalls).

**22. Divisão aleatória estratificada na próxima etapa** (2026-12-09, pergunta 6 da Etapa 1)
- Decisão: a divisão treino/validação/teste fica para uma etapa própria e vai ser aleatória e estratificada pelo alvo.
- Alternativas: divisão no tempo (impossível sem datas de calendário).
- Motivo: os dados só têm dias relativos ao pedido de cada cliente. Limitação registrada: não há teste "fora do tempo", então o desempenho medido pode ser otimista se o perfil dos clientes mudar com o tempo.
- Fonte: Etapa 1, seção Períodos; scikit-learn `train_test_split` (parâmetro `stratify`).

**23. Proporção 70/15/15, semente 42** (2026-12-09, decisão do usuário)
- Decisão: divisão aleatória estratificada pelo alvo em 70% treino, 15% validação e 15% teste, com `random_state=42`.
- Alternativas: 60/20/20 e 80/10/10. Com 70/15/15 há cerca de 3.700 inadimplentes em cada parte de validação/teste.
- Motivo: validação e teste grandes o bastante para medir o desempenho sem tirar muito do treino. Limitação: a seleção da Etapa 2 (quase constante, |r|, nulos) foi feita na base inteira, antes da divisão; ela não usa o alvo, então o vazamento é desprezível.
- Fonte: scikit-learn `train_test_split` (parâmetros `stratify` e `random_state`); `reports/etapa_03/divisao.csv`.

**24. Só LightGBM: nada de escala, imputação ou corte** (2026-12-09, decisão do usuário)
- Decisão: o único fit no treino é o das categóricas.
- Alternativas: versão linear (mediana + indicador de nulo, corte p1/p99, padronização, one-hot).
- Motivo: a árvore usa só a ordem dos valores. shortcut: se entrar regressão logística, criar a versão linear, tudo fitado no treino.
- Fonte: documentação do LightGBM, "Features" e "Advanced Topics".

**25. Categorias fixas pelo treino, sem agrupar as raras; nunca vistas viram `"outros"`** (2026-12-09, decisão do usuário)
- Decisão: cada categórica fica com as categorias do treino mais `"outros"`, iguais nas 3 partes; nulo continua nulo.
- Alternativas: juntar as categorias com menos de 1% do treino. Descartada: perderia 38 das 57 categorias de `tipo_organizacao` (13,3% das linhas) num só grupo e misturaria em `tipo_renda` "Desempregado"/"Licença maternidade" (alto risco) com "Empresário"/"Estudante".
- Motivo: o LightGBM já protege contra categoria pequena (`min_data_per_group=100`).
- Fonte: documentação do LightGBM, "Parameters" (`min_data_per_group`, `max_cat_threshold`, `cat_smooth`); `tests/test_split.py::test_categorias_fit_so_no_treino`.

**26. Soma das flags de última aplicação descartada** (2026-12-09, decisão do usuário)
- Decisão: aceitar o descarte e ficar só com o nº de pedidos.
- Como foi calculada: `ultima_por_contrato` = 1 se `flag_ultima_aplicacao_por_contrato` = Y, somada por cliente; idem `flag_ultima_aplicacao_dia`. A flag não diz *se houve* pedido, mas *se aquele pedido foi o último* do contrato/dia.
- Motivo: 99,5% dos pedidos têm flag 1, então a soma é praticamente o nº de pedidos (|r| = 0,998), que já carrega a informação (achado 2 da Etapa 2).
- Alternativas: contar os pedidos com flag 0.
- Fonte: `reports/etapa_02/features.csv`.

**27. `sem_emprego` descartada** (2026-12-09, decisão do usuário)
- Decisão: aceitar o descarte.
- Como foi calculada: 1 se `dias_desde_emprego_atual` = 365243, antes de o sentinela virar nulo.
- Motivo: os 55.374 são exatamente os sem `tem_telefone_trabalho`, mais 12 (|r| = 1,000); a informação fica por `tem_telefone_trabalho` (achado 1 da Etapa 2).
- Alternativas: manter as duas.
- Fonte: `reports/etapa_02/features.csv`.

**28. Colunas não agregadas ficam para depois da 1ª modelagem** (2026-12-09, decisão do usuário)
- Decisão: só entram se a modelagem pedir.
- Alternativas: agregar tudo agora.
- Motivo: começar com features de leitura clara de risco (decisão 19).
- Fonte: `reports/etapa_02/colunas_origem.csv` (motivo "não agregada nesta etapa").

**29. Validação para ajuste, teste uma vez** (2026-12-09, decisão do usuário)
- Decisão: early stopping e hiperparâmetros só na validação; o teste é lido uma única vez, com o modelo final.
- Alternativas: validação cruzada estratificada nos 70%.
- Motivo: um teste lido várias vezes deixa de medir o desempenho real.
- Fonte: scikit-learn User Guide, "Cross-validation" (conjunto de teste reservado para a avaliação final).

**30. Etapa 4 = baseline + avaliação; tuning e teste na Etapa 5** (2026-12-09, decisão do usuário)
- Decisão: a Etapa 4 treina o baseline, mede e fixa o espaço de busca; tuning, modelo final e o teste ficam na Etapa 5.
- Alternativas: tuning já na Etapa 4.
- Motivo: ver o diagnóstico do baseline antes de decidir o que ajustar.
- Fonte: `plans/etapa_04_modelagem.md`.

**31. Sem peso de classe; o corte é da política** (2026-12-09, decisão do usuário)
- Decisão: LightGBM sem peso. O corte sai da política (faixas de PD e taxa de aprovação), escolhido na validação e só confirmado no teste.
- Alternativas: `scale_pos_weight = neg/pos`. Testada só para registro: AUC 0,7780 (igual) e PD média 37,7% (inflada; a taxa real é 8,07%).
- Motivo: as faixas de score precisam de uma PD perto da taxa real.
- Fonte: `reports/etapa_04/metricas.csv`.

**32. Hierarquia de métricas** (2026-12-09)
- Decisão: AUC/Gini é o objetivo do tuning; KS, ordenação por decil e calibração (Brier, log loss, PD × taxa real) são critérios de aceite; PR-AUC complementa; gap treino − validação e `best_iteration` são diagnóstico. Sem acurácia, F1, precisão nem recall@0,5 (dependem de corte).
- Alternativas: F1/recall num corte de 0,5.
- Motivo: a política ordena clientes em faixas; o que importa é ordenar e ter PD calibrada.
- Fonte: scikit-learn User Guide, "Model evaluation"; Siddiqi, *Credit Risk Scorecards*.

**33. Baseline com os padrões do LightGBM e early stopping de 200 rodadas** (2026-12-09)
- Decisão: só `objective`, `metric="auc"`, `learning_rate=0.05`, `n_estimators=10000`, semente e `n_jobs` fixos; o resto no padrão. A métrica vem de `metric` em `PARAMS_BASE`, sem `eval_metric` no `fit`: com os dois, o LightGBM acompanha logloss e AUC e o early stopping pararia quando qualquer um parasse de melhorar.
- Alternativas: parâmetros já ajustados à mão.
- Motivo: baseline honesto, para medir o ganho do tuning.
- Fonte: documentação do LightGBM, "Parameters Tuning".

**34. Espaço de busca e Optuna TPE para a Etapa 5** (2026-12-09, decisão do usuário)
- Decisão: ver a tabela da seção "Espaço de busca"; `optuna` entra só na Etapa 5.
- Alternativas: busca em grade ou aleatória.
- Motivo: o TPE acha boas regiões com ~100 tentativas num espaço de 8 parâmetros.
- Fonte: documentação do Optuna (TPESampler); LightGBM "Parameters Tuning".

**35. Limitação: a validação faz early stopping e tuning** (2026-12-09, decisão do usuário; mantém a 29)
- Decisão: o AUC de validação é otimista (erro-padrão ≈ 0,004 com 3.724 inadimplentes); o teste, lido uma vez, é o número honesto.
- Alternativas: validação cruzada nos 70%.
- Motivo: mais simples e já decidido na 29.
- Fonte: `plans/etapa_04_modelagem.md`.

**36. 10 features sem utilidade removidas no script de features** (2026-12-09, decisão do usuário)
- Decisão: as 10 features com gain 0 ou SHAP médio < 0,0001 no baseline de 124 features saem em `src/features.py` (lista e motivos em `config.REMOVIDAS_ETAPA_04`; ficam em `features.csv` como "descartar", com o motivo). A base passa a ter 114 features; Etapas 2, 3 e 4 foram reexecutadas.
- Alternativas: só registrar, ou deixar o tuning ignorá-las.
- Motivo: o AUC da validação não mudou (0,7787 → 0,7786) e o modelo fica mais simples. Remoção feita uma vez só: a seleção usa gain (treino) e SHAP (validação), e repetir o corte seguiria ruído. Limitação: a seleção olhou a validação, então ela fica um pouco mais otimista (já registrado na decisão 35).
- Fonte: `reports/etapa_04/importancia.csv` (baseline de 124 features); `reports/etapa_04/metricas.csv` (114).

**37. Risco dos homens subestimado: só registrar** (2026-12-09, decisão do usuário)
- Decisão: registrar (PD média 9,2% × taxa real 10,1% em `M`) e não tratar.
- Alternativas: ajustar faixas na política.
- Motivo: `genero` não é feature do modelo.
- Fonte: `reports/etapa_04/por_grupo.csv`.

**38. Optuna TPE com 100 tentativas e desempate pelo gap** (2026-12-09, decisão do usuário)
- Decisão: Optuna TPE (`seed=42`), 100 tentativas, objetivo = AUC na validação. Entre as tentativas a menos de 0,002 do melhor AUC, vence a de menor gap treino − validação.
- Alternativas: ficar sempre com o maior AUC.
- Motivo: uma diferença menor que 0,002 é ruído (erro-padrão ≈ 0,004), e o problema do baseline é o sobreajuste.
- Fonte: `plans/etapa_05_tuning_teste.md`; documentação do Optuna (`TPESampler`).

**39. `learning_rate` 0,02 no modelo final** (2026-12-09, decisão do usuário)
- Decisão: busca com 0,05; modelo final com 0,02 e early stopping na validação.
- Alternativas: 0,02 já na busca.
- Motivo: a busca fica mais rápida, e o passo menor no final costuma generalizar um pouco melhor.
- Fonte: documentação do LightGBM, "Parameters Tuning".

**40. Restrição monotônica se custar menos de 0,002 de AUC** (2026-12-09, decisão do usuário)
- Decisão: `monotone_constraints=-1` em `score_externo_1..3` (método `advanced`) é adotada se o AUC cair menos de 0,002.
- Alternativas: nunca restringir; restringir sempre.
- Motivo: para a política é explicável: score externo maior nunca aumenta a PD. Dentro do ruído, essa garantia vale mais.
- Resultado (2026-12-10): custou 0,0004 de AUC (0,7847 → 0,7843) → **adotada**.
- Fonte: documentação do LightGBM, "Parameters" (`monotone_constraints`); `reports/etapa_05/metricas.csv`.

**41. Calibração só medida** (2026-12-09, decisão do usuário)
- Decisão: medir Brier, log loss e PD × taxa real por decil, sem calibrar.
- Alternativas: Platt ou isotônica agora.
- Motivo: o baseline já tem PD próxima da taxa real; calibrar, se preciso, fica para a política.
- Fonte: `reports/etapa_04/decis.csv`.

**42. Corte fica para a política; PDs do teste salvas** (2026-12-09, decisão do usuário)
- Decisão: a Etapa 5 lê o teste sem corte e salva `models/preds_teste.parquet`.
- Alternativas: escolher o corte agora.
- Motivo: a política escolhe o corte na validação e só o confirma nesse arquivo, sem rodar o modelo no teste de novo.
- Fonte: decisões 29 e 31.

**43. Baseline também é medido no teste** (2026-12-09, decisão do usuário)
- Decisão: baseline e modelo final entram na mesma leitura única.
- Alternativas: medir só o final.
- Motivo: o baseline já está congelado, então a leitura é honesta e mostra o ganho real do tuning. Se o ganho for menor que 0,002, o final continua adotado por ter gap menor, e isso entra como achado.
- Fonte: `plans/etapa_05_tuning_teste.md`.

**44. Etapas 2 a 4 regeradas na nova máquina em vez de copiar os arquivos** (2026-12-10)
- Decisão: rodar as Etapas 2, 3 e 4 (`src.features`, `src.split`, `src.modelo baseline`) de novo antes da Etapa 5 e conferir com `git diff` que os relatórios saíram idênticos.
- Alternativas: copiar `data/processed` e `models/lgbm_baseline.txt` da máquina original.
- Motivo: os arquivos não estavam aqui, e o `base_modelo.parquet` local era antigo. Relatórios idênticos e o mesmo AUC do baseline (0,7786) provam que a divisão e o baseline são os mesmos.
- Fonte: `git diff` vazio em `reports/etapa_02` a `etapa_04`; saída de `src.modelo baseline`.

**45. Modo de reprodução da leitura do teste** (2026-12-11)
- Decisão: se `teste_metricas.csv` já existe, `python -m src.avaliacao` não reescreve nenhum relatório; prevê o teste com o modelo recarregado, confere que as métricas batem com as registradas (< 1e-6) e salva `models/preds_teste.parquet`. Se não bater, para com erro sem salvar.
- Alternativas: copiar `preds_teste.parquet` da máquina original (não estava disponível); apagar `teste_metricas.csv` e ler o teste "pela primeira vez" de novo.
- Motivo: os modelos finais não estavam nesta máquina e foram regerados. Nada é escolhido e o resultado tem que ser idêntico ao já registrado, então não é uma nova "olhada" no teste.
- Fonte: `src/avaliacao.py` (bloco `__main__`); saída `reprodução conferida`: AUC do teste 0,7872 (final) e 0,7816 (baseline), iguais a `teste_metricas.csv`.

**46. Score na escala PDO: 600 pontos = 50 bons para 1 mau, +20 pontos dobram as odds** (2026-12-11, decisão do usuário)
- Decisão: `score = 600 + 20/ln(2) × ln(odds / 50)`, com odds = (1 − PD) / PD.
- Alternativas: usar a PD direto; score linear (ex.: 1000 × (1 − PD)).
- Motivo: é a escala usada no mercado; a diferença de pontos tem sempre o mesmo significado (20 pontos = odds × 2). Monotônica: não muda AUC nem ordem.
- Fonte: `config.SCORE_BASE`, `ODDS_BASE`, `PDO`; Siddiqi, *Credit Risk Scorecards* (escala de pontos).

**47. 5 faixas pelos próprios valores de PD (3%, 6%, 12%, 25%)** (2026-12-11, decisão do usuário, opção B)
- Decisão: cortes fixos de antemão em PD; nada é ajustado na validação.
- Alternativas: (A) faixas por decis da PD; (C) cortes buscados para uma taxa de aprovação ou de inadimplência alvo.
- Motivo: a PD é calibrada (achado 6 da Etapa 5), então o corte em PD já é o risco esperado da faixa, e não há busca de cortes que possa sobreajustar.
- Fonte: `config.CORTES_PD`; `reports/etapa_06/faixas_validacao.csv`.

**48. A e B aprovar; C analisar; D e E recusar** (2026-12-11, decisão do usuário)
- Decisão: `config.REGRA`.
- Alternativas: aprovar até C; recusar só E.
- Motivo: até 6% de PD o risco é baixo para aprovar direto; de 6% a 12% vale um analista olhar; acima de 12% recusa.
- Fonte: `reports/etapa_06/faixas_validacao.csv` e `curva_aprovacao.csv`.

**49. Sem checagem por gênero/estado civil nas faixas** (2026-12-11, decisão do usuário)
- Decisão: as faixas não são abertas por grupo; vale a decisão 37 (só registrar a subestimação em `M`).
- Alternativas: `faixas_por_grupo.csv` com a taxa real por faixa e gênero.
- Motivo: `genero` não é feature e a diferença já está registrada nas Etapas 4 e 5.
- Fonte: `reports/etapa_05/teste_por_grupo.csv`.

**50. PD usada sem calibrar** (2026-12-11, decisão do usuário)
- Decisão: as faixas usam a PD do modelo como está.
- Alternativas: Platt ou isotônica ajustadas na validação.
- Motivo: PD média 8,02% × 8,07% real no teste e decis em ordem (achado 6 da Etapa 5); calibrar seria mais um ajuste sem ganho visível.
- Fonte: `reports/etapa_05/teste_decis.csv`.

**51. Pipelines dentro dos módulos** (2026-12-11, decisão do usuário)
- Decisão: cada script solto de pipeline vira um bloco `if __name__ == "__main__":` no fim do módulo que ele usa; `src/modelo.py` escolhe a etapa pelo argumento (`baseline` ou `tuning`).
- Alternativas: manter os 6 arquivos soltos.
- Motivo: o código de cada etapa fica junto das funções que usa; a guarda evita que `import` em testes e notebooks rode o pipeline.
- Fonte: `README.md` ("Como o código está organizado"); `git diff reports/` vazio nas Etapas 1 a 3.

**52. Variáveis de recusas anteriores e tendência de atraso não testadas** (2026-12-11, decisão do usuário)
- Decisão: fora do escopo; entram como limitação na `APRESENTACAO.md`.
- Alternativas: criar e testar as variáveis antes da política.
- Motivo: prazo; o AUC dos hiperparâmetros já está num platô, então é o próximo passo natural, mas não deste trabalho.
- Fonte: achado 2 da Etapa 5.
