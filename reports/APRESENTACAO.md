# Guia de apresentação do TCC: modelo de risco de crédito

> Material de preparação para a banca. Cada etapa tem o que foi feito, os números, as decisões e uma **fala sugerida** (💬). No fim há perguntas prováveis da banca com respostas, um glossário e um roteiro de slides.

---

## 1. O projeto em 1 minuto

💬 *"Construí um modelo que estima a probabilidade de um cliente atrasar as primeiras parcelas de um empréstimo, a chamada PD. A partir dela, montei uma política de crédito com score de 0 a 1000 e faixas de risco de A a E. Usei a base pública Home Credit, traduzida para português: 7 tabelas, 2,6 GB e 307 mil clientes, dos quais 8% inadimplentes. O modelo final é um LightGBM calibrado com AUC de 0,79 no teste, contra 0,77 do scorecard tradicional com WoE e regressão logística. Na simulação financeira, a política aprova 89% dos clientes, reduz a inadimplência da carteira aprovada de 8,1% para 5,4% e aumenta o lucro em 9,9% em relação a aprovar todo mundo."*

**Três mensagens para a banca guardar:**
1. **Rigor contra vazamento de dados**: cada conjunto (treino, validação e teste) tem um papel fixo, e o teste foi usado uma única vez.
2. **Decisões justificadas por números**: a seleção de features e de tabelas foi feita por validação cruzada, não por intuição.
3. **Do modelo à decisão de negócio**: a PD calibrada vira score, faixas e cutoff, com lucro simulado.

---

## 2. Como o projeto roda, do começo ao fim

```
CSVs (data/raw) ─► load ─► split ─► clean ─► features ─► selection ─► baseline / train ─► final
                  parquet  70/15/15  tratamento  195 feats   84 feats    WoE+LR / LightGBM   calibração
                  tipado   +5 folds                                      + Optuna            cutoff, TESTE
```

| # | Comando | O que faz | Saída |
|---|---|---|---|
| 0 | `python -m src.data.load` | Lê os CSVs e reduz os tipos (float32, category). Não transforma nada | `data/interim/raw_*.parquet` |
| 0 | `python -m src.models.split` | Separação estratificada 70/15/15 + 5 folds no treino (seed 42) | `data/processed/split_ids.parquet` |
| 2 | `python -m src.data.clean` | Tratamento aprovado na EDA | `data/interim/clean_*.parquet` |
| 3 | `python -m src.features.build` | Agrega as 6 tabelas auxiliares por cliente | `data/processed/features.parquet` |
| 4 | `python -m src.features.selection` | Quase-constantes, null importance, ablação | `models/features.json` |
| 5 | `python -m src.models.baseline` | Scorecard WoE + regressão logística (CV) | `reports/05_baseline_woe.json` |
| 5 | `python -m src.models.train` | LightGBM default, Optuna, monotonicidade, modelo final | `models/lgbm.txt` |
| 6 | `python -m src.evaluation.final` | Calibração e cutoff na validação; **teste uma única vez** | `models/calibrador.pkl`, `reports/06_resultados.json` |

Organização: **a lógica fica em `src/`** (scripts testáveis) e **os notebooks `01`–`06` explicam e mostram os resultados** importando essas funções. São 14 testes automatizados (`pytest`), cobrindo split, tratamento, features, métricas, calibração e score.

💬 *"Separei a lógica, que fica em scripts Python testados, da explicação, que fica nos notebooks. Assim qualquer pessoa reproduz o projeto inteiro com uma sequência de comandos, e os notebooks servem como documentação viva."*

---

## 3. A regra de ouro: quem usa cada parte dos dados

| Conjunto | Clientes | Uso permitido |
|---|---|---|
| **Treino (70%)** | 215.257 | EDA supervisionada, decisões de tratamento, seleção de features, tuning (CV 5-fold), treino final |
| **Validação (15%)** | 46.127 | **Só** calibração da probabilidade e escolha do cutoff |
| **Teste (15%)** | 46.127 | **Uma única avaliação**, no fim |

A inadimplência ficou em 8,07% nos três conjuntos e nos cinco folds (estratificação).

💬 *"Toda decisão que olha o alvo foi tomada só no treino. A validação só calibrou a probabilidade e escolheu o ponto de corte. O teste foi aberto uma vez, no final. Por isso o 0,79 do teste é uma estimativa honesta de desempenho em dados novos."*

**Por que não houve validação temporal (out-of-time)?** A base não tem data de aplicação: todas as colunas de tempo são relativas à data de cada cliente ("dias antes da aplicação"). Ordenar por qualquer outra coluna criaria uma falsa validação temporal. Isso está registrado como limitação.

---

## 4. Etapa por etapa

### Etapa 0 — Setup
- Ambiente `.venv` com versões fixas (`requirements.txt`), git e estrutura de pastas.
- Conversão de CSV para parquet com tipos reduzidos: 2,6 GB de CSV viraram ~1,4 GB em memória, e a conversão leva ~37 s.
- O split foi gerado **antes de qualquer análise**, para que nenhuma decisão fosse influenciada pelo teste.

💬 *"A primeira coisa que fiz, antes até de explorar os dados, foi separar o teste e guardá-lo. É a forma mais simples de garantir que ele não influenciasse nenhuma escolha."*

### Etapa 1 — Análise exploratória (EDA)
Duas partes: **não supervisionada em toda a base** (estrutura, integridade, anomalias) e **supervisionada só no treino** (relação com o alvo).

**Principais achados:**
| Achado | Número | Consequência |
|---|---|---|
| Parcelas com vários pagamentos parciais | 653 mil linhas repetidas | Não eram duplicatas: os pagamentos são somados por parcela |
| Sentinela `365243` em "dias de emprego" | 55.374 clientes, que coincidem **exatamente** com `tipo_organizacao = XNA` (pensionistas) | O valor não é um número real: vira nulo + flag |
| Registros órfãos | 43 mil créditos do bureau mensal sem bureau; 37–39 mil contratos sem `anteriores` | Os primeiros saem (sem `id_cliente`); os demais são agregados pelo próprio `id_cliente` |
| Cobertura das tabelas | bureau 86%, anteriores 95%, cartão 28% | Ausência de histórico também é informação |
| Valores impossíveis | crédito terminando há 115 anos, atualização no futuro, limite negativo | Viram nulo |

**Sinais com o alvo (treino):**
- **IV**: `score_externo_3` 0,33, `score_externo_2` 0,31, `score_externo_1` 0,15, tempo de emprego 0,10. O IV foi usado só como descrição, não como critério de seleção.
- Os scores externos e a idade são **monotônicos**: quanto maior o score, menor a inadimplência (de 18% no pior decil a 3% no melhor).
- **A ausência é sinal**: quem não tem histórico no bureau inadimple 10,3%, contra 7,7% de quem tem.
- **Taxa de recusa em pedidos anteriores**: 7% de inadimplência para quem nunca foi recusado, 14% para quem teve mais de 40% de recusas.

💬 *"Na EDA, mais do que gráficos, procurei problemas que enganariam o modelo. O melhor exemplo é o valor 365243 em 'dias de emprego'. Parece um número, mas são mil anos no futuro. Descobri que ele aparece exatamente nos 55 mil pensionistas, então é um código de 'não se aplica', não um dado. Transformei em nulo e criei uma flag."*

### Etapa 2 — Tratamento de dados
**Princípio: não imputar.** O LightGBM trata nulos nativamente, e o próprio nulo carrega sinal. A tabela de aplicação manteve as **307.511 linhas**; só as tabelas auxiliares perderam linhas inválidas.

| Regra | Efeito |
|---|---|
| Sentinelas → NaN (+ flag `flag_sem_vinculo_emprego` na aplicação) | 55.374 na aplicação; 5 colunas em `anteriores` |
| `XNA`/`XAP` como **categoria própria** quando informativos (pensionista, "não se aplica"); NaN só quando o valor é desconhecido (`genero` XNA = 4 clientes, `estado_civil` Unknown = 2) | Preserva a informação |
| 47 colunas de imóvel em 3 versões redundantes (média, moda, mediana) → só a média | 122 → 95 colunas |
| Dias negativos → anos positivos (`idade_anos`, `anos_emprego`…) | Legibilidade no SHAP |
| Status mensal do bureau (C/X/0–5) → atraso ordinal | C = 0 + flag de fechado; X = nulo |
| Versões antigas de pedidos (`flag_ultima_aplicacao = N`) removidas | −8.475 linhas, para não contar o mesmo pedido duas vezes |
| Colunas de juros 99,6% nulas → descartadas | — |
| Saldos negativos (dívida, cartão) → **mantidos** | São saldo credor (pagamento a maior), não erro |

💬 *"Minha regra foi: só vira nulo o que é comprovadamente impossível ou código de 'não se aplica'. Saldo negativo no cartão parece estranho, mas é cliente que pagou a mais. Isso é informação real, então ficou."*

### Etapa 3 — Feature engineering
Agregações **não supervisionadas** por cliente, sem uso do alvo. O alvo é retirado da tabela antes de construir as features, e um teste automatizado confere que nenhuma feature tem correlação ≥ 0,5 com ele.

| Bloco | Nº | Exemplos |
|---|---|---|
| Aplicação | 105 | crédito/renda, parcela/renda, crédito/valor do bem, **prazo implícito** (crédito ÷ parcela), média/mín/máx dos scores externos |
| Bureau | 30 | nº de créditos ativos, microcrédito, dívida/crédito, pior atraso mensal (total e últimos 12 meses) |
| Pedidos anteriores | 19 | **taxa de recusa**, valor concedido/pedido, último pedido recusado |
| POS | 12 | atraso máximo, % de meses em atraso, parcelas futuras |
| Parcelas | 15 | dias de atraso, % de parcelas atrasadas, % pago (total e último ano) |
| Cartão | 14 | **utilização do limite**, saques, pagamento/mínimo |

**Teste de sanidade (dentro do treino):** AUC de 0,790 com todas as tabelas, contra 0,767 só com a aplicação.

💬 *"As tabelas auxiliares têm várias linhas por cliente, como meses de cartão ou parcelas pagas, e o modelo precisa de uma linha por cliente. Por isso resumi o histórico em indicadores de negócio, como 'que fração do limite o cliente usa' ou 'quantas vezes foi recusado'. Só esse histórico adiciona mais de 2 pontos de AUC."*

### Etapa 4 — Seleção de features (só no treino, CV 5-fold)
1. **Quase-constantes** (≥ 99,9% de um mesmo valor): 10 removidas, como o telefone celular, que só tem um zero.
2. **Null importance**: treinei o modelo 40 vezes com o **alvo embaralhado** para medir quanta "importância" uma feature ganha por puro acaso. Sai a feature cuja importância real não supera o percentil 90 desse ruído. **185 → 82 features, sem perda de AUC** (0,7850 → 0,7856).
3. **Decisão de negócio**: duas features clássicas descartadas por redundância (`score_externo_2` e `credito_renda`) foram **mantidas por interpretabilidade**. Total final: **84 features**, AUC 0,7849.
4. **Ablação por tabela**: retirar cada tabela custa AUC. Por isso **todas ficaram**:

| Sem a tabela | Δ AUC |
|---|---|
| bureau | −0,0039 |
| parcelas | −0,0038 |
| anteriores | −0,0028 |
| cartão | −0,0023 |
| POS | −0,0016 |

💬 *"A null importance responde a uma pergunta simples: essa variável é melhor que o acaso? Embaralhei o alvo 40 vezes e vi quanta importância cada variável ganhava mesmo sem relação real. Mais da metade não superou esse ruído. Removi essas e o desempenho não mudou, então ganhei um modelo bem mais simples de graça."*

### Etapa 5 — Modelagem
| Modelo | AUC (CV 5-fold) |
|---|---|
| Scorecard WoE + regressão logística (baseline clássico) | 0,7720 |
| LightGBM default | 0,7849 |
| LightGBM default + peso de classe (`scale_pos_weight`) | 0,7839 |
| **LightGBM com Optuna (40 trials)** | **0,7913** |
| + restrição monotônica nos scores externos | 0,7906 → **adotado** |

**Decisões:**
- **Baseline WoE**: o binning é ajustado **dentro de cada fold**, para não vazar informação. É o padrão de mercado e serve de referência.
- **Desbalanceamento (8% de maus)**: o peso de classe não melhorou o AUC e distorce a probabilidade. A escolha foi **não usar peso e calibrar depois**.
- **Optuna**: maximiza o AUC médio da CV, com early stopping em cada fold. Os melhores parâmetros foram árvores pequenas (17 folhas), 30% das colunas por árvore, regularização L2 forte e suavização das categóricas (`cat_smooth`, útil para a `tipo_organizacao`, que tem 58 níveis). Os 5 melhores trials ficaram entre 0,7909 e 0,7913, então o resultado é estável.
- **Monotonicidade**: forçar a PD a cair quando o score externo sobe custou só 0,0007 de AUC e garante um comportamento coerente para o negócio e para a regulação.
- **Modelo final**: treinado no treino completo, com 948 iterações (a média da CV).

**Explicabilidade (SHAP):** as principais variáveis são a média dos scores externos, gênero, prazo implícito, parcelas futuras em POS, valor da parcela e tipo de organização.
- Os scores externos são decrescentes, e o atraso médio em parcelas é crescente. Tudo coerente.
- **Idade (ponto contraintuitivo, explicado):** o SHAP da idade é *negativo* para jovens de 21 a 27 anos, embora eles inadimplam mais. Isso acontece porque `score_externo_1` tem correlação de 0,60 com a idade e já penaliza os jovens além da conta; a idade apenas corrige o excesso. **A PD prevista por faixa etária está correta** (20–25 anos: 12,5% prevista contra 12,4% real).

💬 *"Comparei com o scorecard tradicional porque é o que o mercado usa e o que um regulador entende. O LightGBM ganhou quase 2 pontos de AUC. Para não perder interpretabilidade, impus que o risco nunca suba quando o score externo melhora e expliquei cada decisão com SHAP."*

### Etapa 6 — Calibração, política e avaliação final
**Calibração (validação):** comparei Platt e isotônica pelo Brier em CV dentro da validação. A Platt venceu por pouco, porque o modelo **já saía calibrado** (Brier de 0,06563 → 0,06561), consequência de não ter usado peso de classe.

**Score de 0 a 1000:** score = 374,2 + 57,7 × ln(odds bom:mau). Isso equivale a uma âncora de 600 pontos para odds de 50:1, e a **cada 40 pontos as odds dobram** (PDO = 40).

**Cutoff (validação), pelo máximo lucro simulado:**
- Lucro = 10% × EAD nos bons aprovados − 45% (LGD de Basileia) × EAD nos maus aprovados, com EAD = valor do empréstimo.
- Cutoff ótimo: **PD de 18,75% (score 459)**. O equilíbrio teórico é 10/(10+45) = **18,2%**. A coincidência confirma que a PD está bem calibrada.

**Teste (avaliado uma vez):**
| Métrica | LightGBM | WoE + LR |
|---|---|---|
| AUC | **0,7925** | 0,7743 |
| Gini | **0,585** | 0,549 |
| KS | **0,447** | 0,417 |
| PR-AUC | **0,286** | 0,257 |
| Brier | **0,0656** | 0,0670 |
| Recall dos maus no cutoff | **40,2%** | 34,0% |
| Precisão no cutoff | 30,2% | 28,9% |
| Aprovação | 89,2% | 90,5% |
| Inadimplência dos aprovados | **5,4%** | 5,9% |
| Lucro simulado | **+9,9% vs aprovar todos** | +7,4% |

O AUC do teste (0,7925) ficou próximo ao da CV (0,7906) e da validação (0,7899): **não houve sobreajuste**.

**Faixas de risco (teste)**, com default observado colado na PD prevista e crescente:
| Faixa | PD | Score | % da carteira | PD prevista | Default real | % dos maus |
|---|---|---|---|---|---|---|
| A | < 2,5% | 586–743 | 28,5% | 1,5% | 1,4% | 4,9% |
| B | 2,5–5% | 544–586 | 25,1% | 3,6% | 3,7% | 11,5% |
| C | 5–10% | 501–544 | 21,8% | 7,1% | 7,0% | 19,0% |
| D | 10–18,75% | 459–501 | 13,9% | 13,6% | 14,2% | 24,4% |
| E (recusa) | > 18,75% | < 459 | 10,8% | 30,5% | 30,2% | 40,2% |

💬 *"O número que mais me dá confiança é este: o cutoff que maximizou o lucro na prática, 18,75%, ficou quase igual ao ponto de equilíbrio da conta teórica, 18,2%. Isso só acontece quando a probabilidade prevista é confiável. E, nas faixas, um cliente classificado com 3,6% de risco inadimple de fato 3,7%."*

💬 *"Recusando apenas 11% dos clientes, a faixa E, o banco evita 40% dos maus pagadores. Lá dentro, 30% inadimplem, quase quatro vezes a média da base."*

---

## 5. Em linguagem simples: o que os números querem dizer

Esta seção serve para explicar o resultado a quem não é da área (parte da banca, gestores, família). Todos os números são do **teste**, a parte dos dados que o modelo nunca viu.

### 5.1 As métricas, uma por uma

| Métrica | Valor | Como explicar para um leigo |
|---|---|---|
| **AUC** | 0,79 | Pegue ao acaso um cliente que pagou e um que atrasou. Em **79 de cada 100** sorteios, o modelo dá nota de risco maior a quem de fato atrasou. Jogar uma moeda acertaria 50; um modelo perfeito, 100. |
| **Gini** | 0,585 | É o mesmo AUC numa régua em que 0 é "chute" e 1 é "perfeito" (Gini = 2 × AUC − 1). É a métrica que os bancos costumam usar, e entre 0,5 e 0,6 já é considerado um bom modelo de varejo. |
| **KS** | 0,447 | Existe uma nota de corte em que o modelo separa os grupos ao máximo: abaixo dela ficam 44,7 pontos percentuais a mais dos maus pagadores do que dos bons. Acima de 0,40 é considerado bom em crédito. |
| **PR-AUC** | 0,286 | Mede o quanto o modelo acerta quando aponta alguém como arriscado. Se chutasse, acertaria na taxa da base (8%). O modelo fica em **3,5 vezes** isso. |
| **Brier** | 0,0656 | É o "erro médio" da probabilidade prevista (quanto menor, melhor). Dizer "8% de risco" para todo mundo daria 0,0742; o modelo erra **12% menos**. |
| **Calibração** | PD média 8,06% × real 8,07% | Quando o modelo diz "3,6% de chance de atrasar", de cada 100 clientes assim **3,7 atrasam**. A probabilidade pode ser usada como número de verdade, e não só como ranking. |

💬 *"O AUC diz se o modelo coloca as pessoas na ordem certa. A calibração diz se o número que ele dá é verdadeiro. Para concessão de crédito eu preciso dos dois: a ordem para decidir quem aprovar e o número para calcular quanto vou perder."*

### 5.2 A política de crédito, como uma regra de negócio

**1. A nota (score de 0 a 1000).** A probabilidade de atraso vira uma nota, como no Serasa: **quanto maior, melhor o cliente**.
- 600 pontos = para cada 50 clientes que pagam, 1 atrasa.
- **A cada 40 pontos a mais, o risco cai pela metade**: 640 pontos = 1 em 100; 560 pontos = 1 em 25.

**2. A conta que define quem é aprovado.** A cada R$ 100 emprestados:
- se o cliente paga, o banco **ganha R$ 10** (margem de 10%);
- se o cliente não paga, o banco **perde R$ 45** (perde 45% do valor depois da recuperação, número padrão de Basileia).

Ou seja, **um calote apaga o lucro de 4,5 bons clientes**. Vale emprestar enquanto "chance de pagar × 10" for maior que "chance de atrasar × 45". Esse ponto de virada é **18,2% de chance de atraso** (10 ÷ 55).

**3. O corte escolhido.** Testei todos os cortes possíveis na validação e escolhi o que deu mais lucro: **18,75% de risco, ou score 459**. Ficou quase igual aos 18,2% da conta teórica, outro sinal de que as probabilidades do modelo são confiáveis.
- **Score ≥ 459** → aprova.
- **Score < 459** → recusa.

**4. As faixas (semáforo de risco).**
| Faixa | Score | Risco previsto | Atraso real | Fatia dos clientes | Leitura |
|---|---|---|---|---|---|
| A | 586 ou mais | < 2,5% | 1,4% | 28,5% | cliente excelente |
| B | 544–585 | 2,5–5% | 3,7% | 25,1% | bom |
| C | 501–543 | 5–10% | 7,0% | 21,8% | na média da base |
| D | 459–500 | 10–18,75% | 14,2% | 13,9% | arriscado, mas ainda lucrativo |
| E | abaixo de 459 | > 18,75% | 30,2% | 10,8% | **recusado** |

As faixas A–D foram aprovadas na simulação. Separá-las serve para usos futuros (por exemplo, limite ou juros diferentes por faixa), mas isso **não foi simulado**.

### 5.3 O que a política entrega

| Pergunta | Resposta (teste) |
|---|---|
| Quantos clientes são aprovados? | **89 de cada 100** |
| Dos maus pagadores, quantos são barrados? | **4 de cada 10** (recall de 40,2%) |
| Dos recusados, quantos eram maus de fato? | **3 de cada 10** (precisão de 30,2%) |
| Quanto cai a inadimplência da carteira? | De **8,1% para 5,4%**, um terço a menos |
| E o lucro? | **+9,9%** sobre aprovar todo mundo e +2,3% sobre o scorecard tradicional |

**"Mas então 7 em cada 10 recusados eram bons pagadores?"** Sim, e mesmo assim recusar compensa. Um cliente da faixa E tem cerca de 30% de chance de atrasar. Em cada R$ 100 emprestados a ele, o banco espera ganhar 0,70 × R$ 10 = R$ 7 e perder 0,30 × R$ 45 = R$ 13,50, ou seja, **perder R$ 6,50 em média**. Quem quiser recusar menos bons pagadores pode subir o corte, mas o lucro cai.

💬 *"Em uma frase: recusando só 1 em cada 9 pedidos, o banco deixa de fora 40% dos calotes, a inadimplência da carteira cai um terço e o lucro sobe 10%. E a regra de corte não foi um chute: ela sai da conta de quanto se ganha com um bom cliente e quanto se perde com um mau."*

---

## 6. Limitações (diga antes que perguntem)
1. **Sem validação out-of-time**: não há data de aplicação, então as métricas não medem degradação ao longo do tempo. Em produção seriam necessários validação por safra e monitoramento de PSI.
2. **Alvo de default precoce**: "atraso de mais de X dias nas Y primeiras parcelas", com X e Y não informados. É uma PD de atraso precoce, não de perda definitiva.
3. **Base traduzida**: o dicionário foi mapeado por posição, e há nomes enganosos (ex.: `qtd_parcelas_vencidas_acumulada` significa parcelas *pagas*).
4. **`genero` no modelo** (2ª variável no SHAP), sem análise de fairness. O uso real exigiria avaliação ética e regulatória.
5. **Simulação financeira simplificada**: LGD e margem fixas, sem prazo, custo de capital nem **rejeição inferida** (só existem clientes que foram aprovados no passado).

💬 *"Prefiro ser transparente sobre o que o modelo não garante. A principal limitação é temporal: ele foi validado em clientes da mesma época. Antes de uso real, eu faria uma validação por safra e acompanharia a estabilidade das variáveis."*

---

## 7. Perguntas prováveis da banca

**"Por que LightGBM e não só regressão logística?"**
💬 *"Testei os dois. A regressão logística com WoE, padrão de mercado, teve AUC de 0,774 no teste; o LightGBM, 0,792. Ele captura interações e não linearidades, como o prazo implícito, que tem efeitos diferentes em 12, 24 ou 36 meses. Para não perder a interpretabilidade, usei restrições monotônicas e SHAP."*

**"Como você garante que não houve vazamento de dados?"**
💬 *"Em quatro níveis. Primeiro, o split foi feito antes de qualquer análise. Segundo, toda decisão supervisionada usou só o treino, com CV. Terceiro, o alvo é removido da tabela antes da construção das features, e um teste automatizado confere que nenhuma feature é cópia dele. Quarto, o teste foi avaliado uma única vez, e o AUC dele (0,79) ficou igual ao da validação cruzada, o que é exatamente o esperado sem vazamento."*

**"A base é desbalanceada (8%). Por que não usou SMOTE ou peso de classe?"**
💬 *"Testei peso de classe e o AUC caiu levemente, de 0,785 para 0,784. Além disso, balancear distorce a probabilidade, e em crédito eu preciso da PD correta para calcular perda esperada e score. Mantive a proporção real e calibrei. O modelo já saiu praticamente calibrado."*

**"Recall de 40% não é baixo?"**
💬 *"O recall depende do cutoff, e o cutoff foi escolhido pelo lucro, não pelo recall. Para pegar mais maus, eu teria de recusar muitos bons. Com margem de 10% e perda de 45%, só vale recusar quem tem mais de ~18% de chance de inadimplir. Se o banco quiser mais recall, basta baixar o cutoff. A simulação na validação mostra esse trade-off: com cutoff de 10%, a aprovação cai de 89% para 75% e o recall sobe de 40% para 64%, mas o lucro cai cerca de 5%."*

**"O que é AUC 0,79? É bom?"**
💬 *"Significa que, sorteando um bom e um mau pagador, o modelo dá risco maior ao mau em 79% das vezes. Em crédito de varejo, Gini entre 0,5 e 0,6 (aqui 0,585) é considerado bom, e é a faixa dos melhores resultados conhecidos para essa base."*

**"Por que gênero está no modelo?"**
💬 *"Foi uma decisão de projeto: tratar como variável comum, sem análise de fairness, e deixar isso registrado como limitação. Em uso real, essa variável provavelmente precisaria sair ou passar por análise de impacto discriminatório. Seria um próximo passo natural."*

**"Por que o efeito da idade parece invertido no SHAP?"**
💬 *"Porque o SHAP mede o efeito da variável dado que as outras já estão no modelo. O score externo 1 está muito correlacionado com a idade e já penaliza os jovens. A idade entra corrigindo esse excesso. Conferi que a PD prevista por faixa etária bate com a real: 12,5% contra 12,4% nos jovens."*

**"Por que descartou mais da metade das features?"**
💬 *"Porque elas não superaram o ruído. Na null importance, treinei o modelo 40 vezes com o alvo embaralhado, e 103 features tiveram importância real igual à que teriam por acaso. Removê-las não mudou o AUC (0,785). Mantive duas por interpretabilidade."*

**"O que são o 600 e o 40 do score?"**
💬 *"É a convenção de mercado para scorecards: 600 pontos correspondem a 50 bons para cada mau, e a cada 40 pontos essa razão dobra. Com 640 pontos são 100 para 1; com 560, 25 para 1. Fica fácil de comunicar para quem não é técnico."*

**"Por que não fez validação temporal?"**
💬 *"Porque a base não permite: todas as datas são relativas à aplicação de cada cliente, e não existe uma data absoluta. Ordenar por qualquer outra coluna criaria uma validação temporal falsa. Deixei isso documentado como a principal limitação."*

**"O que você faria com mais tempo?"**
💬 *"Validação por safra e monitoramento de estabilidade (PSI), análise de fairness para gênero e idade, rejeição inferida e uma simulação financeira com prazo e custo de capital."*

---

## 8. Glossário rápido
| Termo | Explicação em uma frase |
|---|---|
| **PD** | Probabilidade de default (inadimplência) do cliente |
| **AUC** | Probabilidade de o modelo ordenar corretamente um par mau × bom (0,5 = acaso, 1 = perfeito) |
| **Gini** | 2 × AUC − 1; o padrão de mercado em crédito |
| **KS** | Maior distância entre as distribuições acumuladas de score de bons e maus |
| **PR-AUC** | Área sob a curva precisão × recall; base de comparação = taxa de maus (0,08) |
| **Brier** | Erro quadrático médio da probabilidade (mede calibração e discriminação) |
| **Recall** | % dos maus que o cutoff recusa |
| **Precisão** | % dos recusados que eram de fato maus |
| **WoE / IV** | Peso de evidência de cada faixa de uma variável / força total da variável no scorecard clássico |
| **Null importance** | Importância da feature com o alvo real comparada à importância com o alvo embaralhado |
| **Ablação** | Retirar um bloco de variáveis e medir quanto o desempenho cai |
| **Optuna** | Biblioteca de busca bayesiana (TPE) de hiperparâmetros |
| **Early stopping** | Parar de adicionar árvores quando o AUC no fold de fora para de melhorar |
| **Calibração (Platt)** | Ajuste da probabilidade com regressão logística para que "10% previsto" signifique 10% real |
| **SHAP** | Decomposição da previsão em contribuições de cada variável |
| **LGD / EAD** | Perda dado o default (45%) / exposição no default (valor do empréstimo) |
| **PDO** | Pontos para dobrar as odds (40) |
| **Sentinela** | Valor-código que significa "não se aplica" (aqui, 365243) |

---

## 9. Roteiro de slides sugerido (~15 min)
| # | Slide | Tempo | Conteúdo |
|---|---|---|---|
| 1 | Problema | 1 min | Concessão de crédito, PD e objetivo |
| 2 | Dados | 1 min | 7 tabelas, 307 mil clientes, 8% de maus, diagrama de joins (`data/raw/JOINS_E_METADADOS.md`) |
| 3 | Metodologia e regra dos dados | 1,5 min | Pipeline + tabela treino/validação/teste |
| 4 | EDA | 2 min | Sentinela 365243, ausência como sinal, `01_default_por_decil.png` |
| 5 | Tratamento e features | 2 min | Princípio de não imputar; exemplos de features de negócio |
| 6 | Seleção | 1,5 min | Null importance (`04_null_importance.png`) + ablação (`04_ablacao.png`) |
| 7 | Modelagem | 2 min | Tabela de modelos, Optuna, monotonicidade |
| 8 | Explicabilidade | 1,5 min | `05_shap_global.png` + caso da idade |
| 9 | Resultado no teste | 1,5 min | Tabela LightGBM × WoE + `06_roc_calibracao.png` |
| 10 | Política | 1,5 min | Score, faixas A–E, `06_lucro_cutoff.png`, cutoff ≈ equilíbrio teórico; explicação leiga da seção 5 |
| 11 | Limitações e próximos passos | 1 min | Seção 6 |

Todas as figuras estão em `reports/figures/`. Os números completos estão em `reports/*.md` e `reports/06_resultados.json`.
