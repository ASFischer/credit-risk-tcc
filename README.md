# Risco de crédito (TCC)

Prevê a probabilidade de inadimplência (PD) de cada cliente com o que se sabe **no dia do pedido** (dia 0) e transforma essa PD em um **score** e em **5 faixas** com uma decisão: aprovar, analisar ou recusar. Base: Home Credit (307.511 clientes, 8,07% inadimplentes), com nomes de colunas em português.

## Resultados principais
- **Modelo:** LightGBM com 114 features, ajustado com Optuna (100 tentativas) e restrição monotônica nos 3 scores externos.
- **Teste (lido uma única vez):** AUC **0,787** (Gini 0,574, KS 0,438), contra 0,782 do modelo sem ajuste.
- **Calibração:** PD média 8,02% × taxa real 8,07% no teste, sem calibrar; a PD é usada como está.
- **Política:** score na escala PDO (600 = 50 bons para 1 mau; +20 pontos = chance de ser bom dobra) e 5 faixas pelos cortes de PD 3%, 6%, 12% e 25%: **A e B aprovar, C analisar, D e E recusar**. Resultado por faixa em `reports/etapa_06/`.

## Estrutura
```
data/raw/         CSVs originais (fora do Git)
data/interim/     Parquets filtrados pela Etapa 1 (fora do Git)
data/processed/   base por cliente e as partes treino/validação/teste (fora do Git)
models/           modelos LightGBM salvos; só o lgbm_final.txt vai para o Git
src/              código: funções no topo de cada módulo e o pipeline da etapa num bloco no fim
tests/            pytest, com DataFrames inventados
notebooks/        um notebook por etapa: gráficos e conferências a partir dos CSVs
reports/etapa_0N/ CSVs de saída de cada etapa (vão para o Git: são a prova de cada número)
```

### Como o código está organizado
Cada módulo de `src/` tem as funções no topo e, no fim, um bloco com o pipeline da etapa:

| Etapa | Módulo | Rodar |
|---|---|---|
| 1. Entendimento dos dados | `src/eda.py` | `python -m src.eda` |
| 2. Tratamento e features | `src/features.py` | `python -m src.features` |
| 3. Treino / validação / teste | `src/split.py` | `python -m src.split` |
| 4. Baseline | `src/modelo.py` | `python -m src.modelo baseline` |
| 5. Tuning e modelo final | `src/modelo.py` | `python -W ignore -m src.modelo tuning` |
| 5. Leitura do teste | `src/avaliacao.py` | `python -m src.avaliacao` |
| 6. Política de score | `src/politica.py` | `python -m src.politica` |

O bloco fica dentro de `if __name__ == "__main__":`. Isso é obrigatório: testes e notebooks **importam** esses módulos, e sem a guarda o simples `import` rodaria o pipeline inteiro. Com ela, o pipeline só roda quando o módulo é chamado com `python -m`. `src/config.py` guarda caminhos e decisões fixas (sem pipeline); `src/dados.py` e `src/tratamento.py` só têm funções.

## Ambiente
Windows, Python 3.12, no PowerShell, dentro desta pasta:
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest tests/
```

## Ordem de execução
Pôr os 7 CSVs em `data/raw/` e rodar, nessa ordem:
```
.venv\Scripts\python -m src.eda
.venv\Scripts\python -m src.features
.venv\Scripts\python -m src.split
.venv\Scripts\python -m src.modelo baseline
.venv\Scripts\python -W ignore -m src.modelo tuning
.venv\Scripts\python -m src.avaliacao
.venv\Scripts\python -m src.politica
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/0N_*.ipynb
```
- `src.modelo tuning` leva de 1h a 1h45, não retoma se for interrompido e o computador não pode suspender.
- Os notebooks só leem os CSVs de `reports/`: rodar depois do pipeline da etapa.

## Avisos
- **O teste é lido uma única vez** (`src.avaliacao`). Se `reports/etapa_05/teste_metricas.csv` já existe, o script entra em modo de reprodução: não reescreve nada, só confere que o resultado é o mesmo e salva as PDs do teste em `models/preds_teste.parquet`. Nada é ajustado olhando o teste.
- A política (`src.politica`) **não abre o `teste.parquet`**: escolhe tudo na validação e só confirma nas PDs salvas.
- `data/` e `models/` ficam fora do Git (tamanho), exceto `models/lgbm_final.txt`, o modelo final. Os resultados reproduzem com a semente 42: as Etapas 1 a 5 foram regeradas em uma segunda máquina com relatórios idênticos.
- `genero` e `estado_civil` não são features: ficam na base só para a checagem de justiça.

## Carregar o modelo final
```python
import lightgbm as lgb
modelo = lgb.Booster(model_file="models/lgbm_final.txt")
pds = modelo.predict(X)  # X com as mesmas 114 features, na mesma ordem do treino
```
