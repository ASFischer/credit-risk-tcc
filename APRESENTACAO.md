# Apresentação: risco de crédito no dia do pedido

Guia de leitura para a defesa. O PDF projetado para a banca é [../Apresentacao_banca_risco_credito.pdf](../Apresentacao_banca_risco_credito.pdf) (12 slides); este arquivo explica o que está por trás de cada slide. Os números vêm dos CSVs de `reports/` e os motivos de cada decisão estão em [RELATORIO.md](RELATORIO.md) (as "decisões N" citadas abaixo são de lá).

---

## Em 1 minuto
- **Problema:** decidir, no dia do pedido, se o crédito é concedido. Só entra o que se sabe no dia 0.
- **Entrega:** a probabilidade de inadimplência (PD) de cada cliente → um score em pontos (maior = menos risco) → 5 faixas com decisão (aprovar, analisar, recusar).
- **Resultado no teste (aberto uma única vez):** AUC **0,787**, KS **0,438**, PD média **8,02%** contra **8,07%** de taxa real, sem nenhuma calibração extra.
- **Política:** aprovando as faixas A e B (~60% dos clientes), a inadimplência dos aprovados cai de 8,07% para **~2,8%**. Recusando D e E (~19%), ficam de fora **~56% dos maus**.

---

## O caminho, em 7 etapas

| Etapa | O que foi feito | Por que importa | Slide |
|---|---|---|---|
| 1. Dados | 205 colunas avaliadas por 3 critérios sem olhar o alvo: vazamento, quase constante, redundante | nenhuma informação do futuro entra no modelo | 2 |
| 2. Features | 7 tabelas agregadas em cadeia (mês → contrato → cliente); 114 features, cada uma rastreável até a coluna original | o histórico vira uma linha por cliente | 2 |
| 3. Divisão | 70 / 15 / 15 aleatória e estratificada; teste lido uma única vez | o número do teste não foi "escolhido" | 3 |
| 4. Baseline | LightGBM com os padrões: AUC 0,779 na validação contra 0,715 da regra de referência; gap treino − validação de 0,112 | mostra que o modelo agrega e que decora o treino | 5 |
| 5. Ajuste | Optuna (100 tentativas); entre as empatadas no topo, a de menor gap; monotonia nos scores externos | modelo melhor (+0,006 no teste) e mais estável | 5 a 7 |
| 6. Política | PD → score PDO → 5 faixas com cortes fixos de antemão | transforma a PD numa decisão que um analista lê | 8 a 10 |
| 7. Avaliação final | matrizes de confusão nos cortes de PD e na política, baseline × final, no teste | mostra quanto de inadimplência fica na carteira e quantos bons são recusados | fora do PDF (notebook 07) |

**Regra da referência:** a média dos 3 scores externos (bureaus) usada direto como nota, sem modelo. Ela é o "piso": se o modelo não passar dela, não serve para nada.

---

## As métricas: o que cada uma diz e por que foi escolhida

**Princípio (decisão 32):** a política não usa um corte de 0,5. Ela **ordena** os clientes e usa a **PD como risco esperado** de cada faixa. Então o modelo precisa de duas coisas: ordenar bem e acertar o nível. As métricas foram escolhidas para medir exatamente essas duas coisas.

### 1. Ordenação: o modelo põe os maus acima dos bons?

| Métrica | Como ler | Valor no teste | Leitura |
|---|---|---|---|
| **AUC** | probabilidade de que, sorteando um mau e um bom, o mau receba a PD maior. 0,5 = moeda, 1 = perfeito | **0,787** | em ~79% dos pares o modelo acerta quem é mais arriscado |
| **Gini** | 2 × AUC − 1; é a mesma informação na escala usada em crédito (0 = acaso, 1 = perfeito) | **0,574** | |
| **KS** | maior distância entre a distribuição acumulada dos bons e a dos maus ao longo da PD | **0,438** | em algum corte, 44 p.p. a mais dos maus que dos bons ficam de um lado |
| **Decis / lift** | clientes em 10 grupos iguais pela PD; taxa real de cada grupo | decil 10: **29,9%** de maus (3,7× a média); decil 1: **0,9%** | a taxa real sobe nos 10 decis, sem inversão |

- **Por que AUC é o objetivo do ajuste:** não depende de corte e mede a ordenação, que é o que as faixas usam.
- **Por que KS também:** é a métrica que o mercado de crédito reporta; serve para comparar com outros modelos de concessão. Como referência de mercado, KS acima de 0,40 costuma ser considerado bom para um score de concessão.
- **Por que decis:** são a visão "de negócio" do AUC: mostram que a ordem vale em toda a escala, não só na média.

### 2. Calibração: a PD acerta o nível de risco?

| Métrica | Como ler | Valor no teste |
|---|---|---|
| **PD média × taxa real** | se o modelo diz 8% em média, ~8% precisam ser maus | **8,02% × 8,07%** |
| **PD × taxa real por decil** | a mesma conferência em cada grupo de risco | próximas nos 10 decis (slide 6) |
| **Brier** | erro quadrático médio da PD (0 = perfeito). Referência: chutar 8,07% para todos dá 0,0742 | **0,0661** (11% melhor que o chute) |
| **Log loss** | parecida com o Brier, mas pune mais a PD muito confiante e errada | 0,237 |

- **Por que importa:** as faixas são definidas em PD (3%, 6%, 12%, 25%). Se a PD não for calibrada, "faixa de 3% a 6%" não significa 3% a 6% de risco.
- **Por que não houve calibração extra (Platt, isotônica, decisão 41):** a PD já sai calibrada, porque o LightGBM otimiza log loss e não foi usado peso de classe. Calibrar de novo seria mais um ajuste sem ganho.

### 3. Complementos e diagnóstico

| Métrica | Papel | Valor |
|---|---|---|
| **PR-AUC** | precisão na classe rara; o acaso vale a taxa de maus (0,081) | 0,280 (3,5× o acaso) |
| **Gap treino − validação** | quanto o modelo decorou o treino; usado como desempate entre ajustes com o mesmo AUC | 0,112 (baseline) → 0,069 (final) |

### Por que **não** acurácia, F1, precisão ou recall
- Com 8,07% de maus, dizer "todo mundo é bom" já dá **91,9% de acurácia** e não serve para nada.
- Todas dependem de um corte (normalmente 0,5). Aqui o corte é decisão da política, não do modelo, e é feito em faixas.
- A matriz de confusão continua útil, mas **nos cortes da política** e lida pelas taxas de inadimplência, não pelo acerto (próxima seção).

---

## Matrizes de confusão: as taxas de inadimplência de cada corte
Avaliação final no teste (`notebooks/07_avaliacao_final.ipynb`), feita só com as PDs já salvas: nada foi escolhido aqui. Regra: **PD acima do corte → recusa**. São 46.127 clientes, 3.724 deles inadimplentes (8,07%).

**Como ler cada matriz:**
- **inadimplência dos aprovados** = maus aprovados / aprovados. É o risco que fica na carteira e o número que mais importa.
- **inadimplência dos recusados** = maus recusados / recusados (a precisão).
- **maus capturados** = maus recusados / todos os maus (o recall).
- **bons recusados** = bons recusados / todos os bons. É a receita perdida.

**Modelo final nos 4 cortes da política:**

| Corte de PD | Aprovados | Inadimpl. aprovados | Inadimpl. recusados | Maus capturados | Bons recusados |
|---|---:|---:|---:|---:|---:|
| 3% (só A) | 33,2% | 1,64% | 11,3% | 93,3% | 64,5% |
| **6% (A + B, a regra)** | **59,7%** | **2,83%** | **15,8%** | **79,1%** | **36,9%** |
| 12% (A + B + C) | 80,7% | 4,36% | 23,6% | 56,4% | 16,0% |
| 25% (só E recusada) | 94,0% | 6,37% | 34,8% | 25,9% | 4,3% |

**Matriz da política (decisão × realidade):**

| Decisão | Adimplentes | Inadimplentes | Taxa de inadimplência | % dos maus |
|---|---:|---:|---:|---:|
| aprovar (A, B) | 26.736 | 780 | **2,83%** | 20,9% |
| analisar (C) | 8.866 | 843 | 8,68% | 22,6% |
| recusar (D, E) | 6.801 | 2.101 | **23,60%** | **56,4%** |

**Mensagens:**
- **O ajuste valeu em todos os cortes:** com a mesma fatia de aprovados, o modelo final aprova com menos inadimplência que o baseline (no corte de 6%: 2,83% × 2,97%) e captura mais maus (79,1% × 77,9%).
- **O custo da regra:** para deixar de fora 79% dos maus, ficam de fora também 37% dos bons. Como só 8% dos clientes são maus, a maioria dos recusados é adimplente, inclusive em D e E (76% deles pagam).
- **A faixa C decide o resultado final:** recusando toda a faixa C, a carteira fica com 2,83% de inadimplência e 59,7% de aprovação; aprovando toda a faixa C, fica com 4,36% e 80,7%. O analista trabalha entre esses dois extremos.

---

## A política: da PD ao score e às faixas

### Passo 1: PD → odds
**Odds** = bons para cada mau = (1 − PD) / PD. PD de 2% → 98 / 2 = **49 bons para 1 mau**.

### Passo 2: odds → score (escala PDO, decisão 46)
`score = 600 + 20 / ln(2) × ln(odds / 50)`

- **600 pontos** = 50 bons para 1 mau (PD ≈ 1,96%). É a âncora.
- **PDO = 20** ("points to double the odds"): **+20 pontos = a chance de ser bom dobra**, em qualquer ponto da escala. 620 = 100 bons por mau; 580 = 25.
- **Por que log:** sem ele, a mesma diferença de pontos significaria riscos diferentes em partes diferentes da escala. Com ele, 20 pontos têm sempre o mesmo significado.
- **Por que esses valores (600 / 50 / 20):** é a convenção de mercado (Siddiqi, *Credit Risk Scorecards*). São uma escolha de régua: qualquer outra âncora daria a mesma ordem.
- **O score não muda o modelo:** a transformação é monotônica; AUC, KS e a ordem dos clientes são os mesmos da PD.

| PD | Bons por mau | Score |
|---|---:|---:|
| 0,5% | 199 | 640 |
| 0,99% | 100 | 620 |
| **1,96%** | **50** | **600** |
| 3% (corte A/B) | 32,3 | 587 |
| 6% (corte B/C) | 15,7 | 567 |
| 12% (corte C/D) | 7,3 | 545 |
| 25% (corte D/E) | 3 | 519 |
| 50% | 1 | 487 |

### Passo 3: 5 faixas pelos próprios valores de PD (decisão 47)
- **Cortes em 3%, 6%, 12% e 25%:** cada faixa tem **cerca do dobro do risco** da anterior. Em pontos, isso dá degraus de 21 a 26 pontos.
- **Fixados de antemão**, antes de olhar a validação. A validação só conferiu se a taxa real sobe de A para E e cai dentro do intervalo de cada faixa; o teste só confirmou.
- **Alternativas descartadas:** faixas por decis (sem significado de risco: "decil 7" não diz quanto se perde) e cortes buscados para maximizar alguma métrica (mais uma escolha que pode sobreajustar).

### Passo 4: decisão por faixa (decisão 48)

| Faixa | Score | PD | Clientes (teste) | Taxa real validação | Taxa real teste | % dos maus (teste) | Decisão |
|---|---|---|---:|---:|---:|---:|---|
| A | ≥ 587 | < 3% | 33,2% | 1,77% | 1,64% | 6,7% | aprovar |
| B | 567 a 587 | 3% a 6% | 26,5% | 4,23% | 4,34% | 14,2% | aprovar |
| C | 545 a 567 | 6% a 12% | 21,1% | 8,81% | 8,68% | 22,6% | analisar |
| D | 519 a 545 | 12% a 25% | 13,3% | 17,21% | 18,55% | 30,6% | recusar |
| E | < 519 | ≥ 25% | 6,0% | 37,04% | 34,80% | 25,9% | recusar |

**Como ler:**
- **A e B (aprovar, ~60%):** inadimplência de ~2,8% nos aprovados, um terço da média.
- **C (analisar, ~21%):** taxa real ≈ média da base. É onde o modelo menos decide e um analista agrega mais.
- **D e E (recusar, ~19%):** concentram ~56% de todos os maus.
- **Validação e teste concordam** faixa a faixa (diferença de participação < 1 p.p.). Os maiores desvios (D e E) estão em faixas recusadas e não mudam nenhuma decisão.

### Curva de aprovação (slide 10)
Quanto custa aprovar mais (validação): aprovando 60% → 2,9% de inadimplência; 80% → 4,4%; 90% → 5,6%; todos → 8,07%. A curva acelera depois de ~80%: cada cliente a mais aprovado ali é bem mais arriscado.

---

## Perguntas que a banca provavelmente vai fazer

**"AUC 0,787 é bom?"**
Três comparações: (1) contra a regra de referência só com os scores externos, 0,715; (2) contra o baseline, 0,782 no mesmo teste; (3) em termos de mercado, Gini 0,57 e KS 0,44 estão na faixa considerada boa para um score de concessão. O ajuste de hiperparâmetros chegou num platô (80 de 100 tentativas empatadas), então o próximo ganho viria de features novas.

**"Por que não acurácia ou F1?"**
Com 8% de maus, acurácia de 91,9% sai de graça. E essas métricas exigem um corte; aqui o corte é da política, em faixas de PD.

**"E a matriz de confusão?"**
Ela foi feita nos cortes da política (3%, 6%, 12% e 25%) e lida pelas taxas de inadimplência. Na regra adotada (corte de 6%), os aprovados têm 2,83% de inadimplência e 79% dos maus ficam de fora.

**"Quanto custa recusar tanta gente boa?"**
No corte de 6%, 37% dos bons são recusados. Sem o lucro de um bom e a perda de um mau não dá para dizer se compensa; por isso a faixa C vai para análise e não para recusa direta. Aprovando toda a faixa C, a recusa de bons cai para 16%, mas a inadimplência dos aprovados sobe para 4,4%.

**"Por que LightGBM e não regressão logística, que é o padrão de scorecard?"**
O LightGBM captura interações e não linearidades sem precisar discretizar cada variável à mão. Para manter a explicabilidade: restrição monotônica nos scores externos (score externo maior nunca aumenta a PD), importância e SHAP nos notebooks, e o resultado final é uma escala de pontos igual à de um scorecard. _Prepare-se:_ a regressão logística não foi comparada nesta versão; diga isso com clareza e coloque como trabalho futuro se perguntarem.

**"Por que não balancear as classes (peso, SMOTE)?"**
Foi testado o peso de classe: o AUC ficou igual (0,778) e a PD média subiu para 38% contra 8% real. O balanceamento destrói a calibração, e a política depende dela.

**"Como garantir que o teste não foi usado para escolher nada?"**
O teste foi lido uma vez, com baseline e final juntos. A política foi escolhida na validação e só conferida nas PDs salvas do teste. A reprodução em outra máquina deu métricas idênticas (diferença < 1e-6).

**"Com 100 tentativas na validação, ela não ficou otimista?"**
O teste (0,787) ficou até um pouco acima da validação (0,784). Se houvesse sobreajuste à validação, o teste cairia.

**"O gap de 0,069 ainda não é grande?"**
O gap é diagnóstico, não critério de aceite: árvores sempre acertam mais no treino. O que importa é que validação e teste concordam. Mesmo assim, entre ajustes com o mesmo AUC, foi escolhido o de menor gap.

**"O modelo é só o score externo?"**
Os 3 scores externos somam ~32% do ganho das árvores. Sozinhos dão AUC 0,715; o modelo chega a 0,787 com o histórico interno e de bureau. Há dependência deles, e ela está nas limitações.

**"Por que os cortes 3/6/12/25%?"**
Cada faixa tem o dobro do risco da anterior, e foram fixados antes de olhar os dados. Sem os valores de lucro e perda por cliente, otimizar o corte não teria base; com eles, seria o próximo passo.

**"O modelo é justo?"**
Gênero e estado civil não são features. Ainda assim, o risco dos homens é subestimado (PD 9,45% × 10,23% real; mulheres 7,28% × 6,96%). O AUC é igual nos dois grupos (0,78). Foi registrado e deveria ser monitorado em produção.

---

## Limitações
- **Sem teste fora do tempo:** a base não tem datas de calendário; o desempenho num período futuro não foi medido, nem a estabilidade da população (PSI).
- **Homens com risco subestimado** em ~0,8 p.p.
- **Cortes sem custo do erro:** lucro de um bom e perda de um mau não estão na base.
- **Features não testadas:** recusas em pedidos anteriores e piora recente de atraso; são o próximo passo mais promissor.
- **Regressão logística não comparada.**

---

## Fechamento
- Modelo sem vazamento, AUC **0,787** no teste, PD calibrada sem ajuste extra.
- Score em escala de mercado (PDO) e 5 faixas cujo risco previsto se confirmou na validação e no teste.
- Na regra adotada, a inadimplência dos aprovados cai de 8,07% para **2,83%** e 79% dos maus ficam de fora, ao custo de recusar 37% dos bons (matrizes de confusão no notebook 07).
- Todo número tem um CSV de origem em `reports/` e toda decisão está registrada no `RELATORIO.md`.
