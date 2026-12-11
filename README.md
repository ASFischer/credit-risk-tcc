# Risco de crédito: probabilidade de inadimplência e política de score

> **Dados:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (Kaggle). Os dados são os originais da Home Credit; a única modificação foi a tradução dos nomes de tabelas e colunas para o português.

Projeto de TCC que estima a **probabilidade de inadimplência (PD)** de cada cliente usando apenas o que se sabe **no dia do pedido de crédito**, e transforma essa PD em um **score** e em **5 faixas de risco**, cada uma com uma decisão: aprovar, analisar ou recusar.

**Stack:** Python 3.12 · pandas · LightGBM · Optuna · scikit-learn · pytest · Jupyter

---

## Resultados

Base com **307.511 clientes** e **8,07% de inadimplentes**, dividida em treino (70%), validação (15%) e teste (15%), estratificada pelo alvo.

| Modelo | AUC | Gini | KS | PR-AUC | Brier |
|---|---|---|---|---|---|
| Baseline (LightGBM com parâmetros padrão) | 0,782 | 0,563 | 0,430 | 0,272 | 0,0663 |
| **Final (Optuna + restrição monotônica)** | **0,787** | **0,574** | **0,438** | **0,280** | **0,0661** |

*Métricas no conjunto de teste, lido uma única vez, depois de todas as escolhas feitas na validação.*

- **Calibração:** PD média de 8,02% contra taxa real de 8,07% no teste, sem nenhum ajuste de calibração.
- **Interpretabilidade:** restrição monotônica nos 3 scores externos (score maior nunca aumenta a PD).

### Política de crédito (teste)

Score na escala PDO: 600 pontos = 50 bons para 1 mau; cada +20 pontos dobra a chance de o cliente ser bom.

| Faixa | PD | % clientes | Inadimplência real | Decisão |
|---|---|---|---|---|
| A | até 3% | 33,2% | 1,6% | aprovar |
| B | 3% a 6% | 26,5% | 4,3% | aprovar |
| C | 6% a 12% | 21,0% | 8,7% | analisar |
| D | 12% a 25% | 13,3% | 18,5% | recusar |
| E | acima de 25% | 6,0% | 34,8% | recusar |

As faixas A e B aprovam **~60% dos clientes com 2,8% de inadimplência** (contra 8,07% da base). As faixas D e E concentram **56% dos inadimplentes** com 19% dos clientes.

---

## Como funciona

```
CSVs brutos ──► 1. Entendimento ──► 2. Features ──► 3. Split ──► 4. Baseline ──► 5. Tuning ──► 6. Política
 (8 tabelas)     filtros e          agregação       treino /       LightGBM        Optuna +      score e
                 vazamento          por cliente     val / teste    padrão          monotonia     faixas
```

1. **Entendimento dos dados:** chaves, períodos e remoção de informação posterior ao pedido (evita vazamento).
2. **Tratamento e features:** as tabelas de histórico (bureau, pedidos anteriores, parcelas, cartão) são agregadas em uma linha por cliente; 114 features entram no modelo.
3. **Divisão:** treino / validação / teste estratificados, com semente fixa.
4. **Baseline:** LightGBM com parâmetros padrão, para servir de referência.
5. **Tuning e teste:** 100 tentativas no Optuna; entre as melhores, escolhe a de menor gap treino × validação. O teste é lido uma única vez.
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
pds = modelo.predict(X)  # X com as mesmas 114 features, na mesma ordem do treino
```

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
.venv\Scripts\python -m src.modelo baseline
.venv\Scripts\python -W ignore -m src.modelo tuning
.venv\Scripts\python -m src.avaliacao
.venv\Scripts\python -m src.politica
```

- O tuning leva de 1h a 1h45 e não retoma se for interrompido.
- **O teste é lido uma única vez.** Se `reports/etapa_05/teste_metricas.csv` já existe, `src.avaliacao` só confere que o resultado se repete, sem reescrever nada.
- A política não abre o conjunto de teste: os cortes são escolhidos na validação.
- Com a semente 42, os resultados se repetem: as etapas 1 a 5 foram rodadas de novo em outra máquina e geraram relatórios idênticos.
