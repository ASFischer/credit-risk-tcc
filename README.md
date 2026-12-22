# Risco de crédito: probabilidade de inadimplência e política de score

> **Dados:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle). Os dados são os originais da Home Credit; a única modificação foi a tradução dos nomes de tabelas e colunas para o português.

Projeto de TCC que estima a **probabilidade de inadimplência (PD)** de cada cliente usando apenas o que se sabe **no dia do pedido de crédito**, e transforma essa PD em um **score** e em **5 faixas de risco**, cada uma com uma decisão: aprovar, analisar ou recusar.

**Stack:** Python 3.12 · pandas · LightGBM · Optuna · scikit-learn · pytest · Jupyter

---

## Resultados

Base com **307.511 clientes** e **8,07% de inadimplentes**, dividida em treino (70%), validação (15%) e teste (15%), estratificada pelo alvo.

| Modelo | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Baseline (LightGBM com parâmetros padrão) | 0,786 | 0,572 | 0,433 | 0,277 | 0,0661 |
| **Final (Optuna + restrição monotônica)** | **0,790** | **0,580** | **0,442** | **0,285** | **0,0658** |

*Métricas no conjunto de teste, depois de todas as escolhas feitas em treino e validação. O teste já tinha sido lido com uma versão anterior do modelo; todas as escolhas desta foram feitas sem olhar para ele.*

- **Calibração:** PD média de 8,00% contra taxa real de 8,07% no teste, sem nenhum ajuste de calibração.
- **Interpretabilidade:** restrição monotônica nos 3 scores externos (score maior nunca aumenta a PD).

### Política de crédito (teste)

Score na escala PDO: 600 pontos = 50 bons para 1 mau; cada +20 pontos dobra a chance de o cliente ser bom.

| Faixa | PD | % clientes | Inadimplência real | Decisão |
|---|---|---|---|---|
| A | até 3% | 34,2% | 1,7% | aprovar |
| B | 3% a 6% | 25,7% | 4,2% | aprovar |
| C | 6% a 12% | 20,5% | 8,9% | analisar |
| D | 12% a 25% | 13,4% | 18,0% | recusar |
| E | acima de 25% | 6,2% | 34,9% | recusar |

As faixas A e B aprovam **~60% dos clientes com 2,8% de inadimplência** (contra 8,07% da base). As faixas D e E concentram **57% dos inadimplentes** com 20% dos clientes.

### Seleção de features (ablação)

Além das agregações por cliente, foram testados grupos de features inspirados na solução vencedora do Home Credit no Kaggle, um grupo por vez (ablação gulosa, AUC em 5 folds do treino; o grupo fica se melhorar em pelo menos 4 de 5 folds, [reports/etapa_04/ablacao.csv](reports/etapa_04/ablacao.csv)):

| Grupo | O que mede | Decisão |
|---|---|---|
| anteriores | taxa de juros implícita (aproximada), recebido ÷ pedido, os 3 e 5 pedidos mais recentes, categorias do último pedido | fica (4/5 folds) |
| parcelas | atraso nas parcelas vencidas nos últimos 90/180/365 dias, pago − esperado em 1000 dias, parcela atual ÷ maior parcela | fica (4/5) |
| bureau | crédito ativo mais recente, dívida ÷ crédito dos ativos, créditos abertos no último ano | fica (5/5) |
| dia0 | crédito ÷ preço do bem, entrada, combinações dos scores externos | sai (3/5) |
| vizinhos | inadimplência dos 500 clientes mais parecidos em scores externos e prazo (out-of-fold) | sai (0/5) |

O modelo final tem **162 features**. A ablação é gulosa e depende da ordem dos grupos: um grupo rejeitado poderia ajudar em outra ordem.

**Perfil de vizinhos.** A feature era lida como um perfil de cliente (a taxa de inadimplência de quem tem scores e prazo parecidos), não como recusa "por causa de outros". Ela piorou o AUC em todos os folds e na validação: o perfil é uma versão mais ruidosa do que os próprios scores já dizem. Estudar quais combinações de score e prazo concentram os maus fica como evolução, fora do modelo.

**Justiça:** a PD dos homens fica um pouco abaixo da taxa real deles (9,4% contra 10,2%) ([reports/etapa_05/teste_por_grupo.csv](reports/etapa_05/teste_por_grupo.csv)).

---

## Como funciona

```
CSVs brutos ──► 1. Entendimento ──► 2. Features ──► 3. Split ──► 4. Baseline ──► 5. Tuning ──► 6. Política
 (8 tabelas)     filtros e          agregação       treino /       LightGBM        Optuna +      score e
                 vazamento          por cliente     val / teste    padrão          monotonia     faixas
```

1. **Entendimento dos dados:** chaves, períodos e remoção de informação posterior ao pedido (evita vazamento).
2. **Tratamento e features:** as tabelas de histórico (bureau, pedidos anteriores, parcelas, cartão) são agregadas em uma linha por cliente, também em janelas recentes; 162 features entram no modelo.
3. **Divisão:** treino / validação / teste estratificados, com semente fixa.
4. **Ablação e baseline:** cada grupo de features candidatas é testado em 5 folds do treino; depois, LightGBM com parâmetros padrão, para servir de referência.
5. **Tuning e teste:** 100 tentativas no Optuna; entre as melhores, escolhe a de menor gap treino × validação. O teste só é lido depois de todas as escolhas.
6. **Política:** converte a PD em score e define os cortes das faixas só na validação; o teste apenas confirma.

`genero` e `estado_civil` **não são features**: ficam na base apenas para checar se o modelo se comporta de forma parecida entre grupos.

---

## Estrutura do repositório

```
src/              código do pipeline (um módulo por etapa)
notebooks/        um notebook por etapa, com gráficos a partir de reports/
reports/etapa_0N/ CSVs de saída de cada etapa: a origem de cada número acima
tests/            testes com pytest, usando DataFrames pequenos inventados
models/           lgbm_final.txt, o modelo final (os demais arquivos ficam fora do Git)
data/             dados brutos e processados (fora do Git)
```

| Etapa | Módulo | Notebook |
|---|---|---|
| 1. Entendimento dos dados | [src/eda.py](src/eda.py) | [01](notebooks/01_entendimento_dados.ipynb) |
| 2. Tratamento e features | [src/features.py](src/features.py), [src/tratamento.py](src/tratamento.py) | [02](notebooks/02_tratamento_features.ipynb) |
| 3. Treino / validação / teste | [src/split.py](src/split.py) | [03](notebooks/03_split.ipynb) |
| 4. Baseline | [src/modelo.py](src/modelo.py) | [04](notebooks/04_modelagem_baseline.ipynb) |
| 5. Tuning e leitura do teste | [src/modelo.py](src/modelo.py), [src/avaliacao.py](src/avaliacao.py) | [05](notebooks/05_tuning_teste.ipynb) |
| 6. Política de score | [src/politica.py](src/politica.py) | [06](notebooks/06_politica.ipynb) |
| 7. Avaliação final | | [07](notebooks/07_avaliacao_final.ipynb) |

Cada módulo de `src/` tem as funções no topo e o pipeline da etapa no fim, dentro de `if __name__ == "__main__":`, para que testes e notebooks possam importar as funções sem rodar o pipeline. [src/config.py](src/config.py) concentra caminhos e parâmetros fixos.

---

## Usar o modelo final

```python
import lightgbm as lgb

modelo = lgb.Booster(model_file="models/lgbm_final.txt")
pds = modelo.predict(X)  # X com as mesmas 162 features, na mesma ordem do treino
```

As categóricas de `X` precisam ser do tipo `category`, com as categorias do treino (o LightGBM recusa texto). Os arquivos `data/processed/{treino,validacao,teste}.parquet` já vêm assim; dados novos passam por `split.aplicar_categorias` com as categorias de [reports/etapa_03/categorias.csv](reports/etapa_03/categorias.csv) (a que nunca apareceu no treino vira `outros`).

---

## Reproduzir

**Ambiente** (Windows, Python 3.12, PowerShell):
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/
```

**Pipeline:** colocar os CSVs em `data/raw/` e rodar, nesta ordem:
```
.venv\Scripts\python -m src.eda
.venv\Scripts\python -m src.features
.venv\Scripts\python -m src.split
.venv\Scripts\python -m src.modelo ablacao
.venv\Scripts\python -m src.modelo baseline
.venv\Scripts\python -W ignore -m src.modelo tuning
.venv\Scripts\python -m src.avaliacao
.venv\Scripts\python -m src.politica
```

- A ablação leva ~40 min e o tuning de 1h a 1h45; nenhum dos dois retoma se for interrompido. A ablação roda com todos os grupos (`config.GRUPOS_REJEITADOS` vazio); os grupos que saem vão para esse dicionário e o pipeline roda de novo a partir de `src.features`.
- **O teste é lido uma vez.** Se `reports/etapa_05/teste_metricas.csv` já existe, `src.avaliacao` só confere que o resultado se repete, sem reescrever nada.
- A política não abre o conjunto de teste: os cortes são escolhidos na validação.
- A semente 42 fixa a divisão dos dados, os folds e o modelo.
