# Etapa 6 + reorganização dos pipelines + README + apresentação (`credit-risk-dev`)

## Contexto
- Este plano **substitui** o rascunho `plans/etapa_06_politica.md` (apagado); as 3 perguntas dele estão respondidas abaixo.
- Os 6 `src/pipeline_etapa_*.py` ficaram soltos; o usuário quer o código de cada pipeline **dentro do módulo que ele usa**, num bloco separado.
- Faltam: `README.md` (não existe no `credit-risk-dev`), seção da Etapa 6 no `RELATORIO.md` e um modelo de apresentação escrita.

## Respostas do usuário (2026-12-11)
- Faixas: **B, 5 faixas por PD** (cortes 3/6/12/25%); regra **A,B aprovar; C analisar; D,E recusar**.
- **Sem** checagem por gênero/estado civil nas faixas (fica a decisão 37); **PD sem calibrar**.
- Score em **log-odds com PDO**, com explicação didática no RELATORIO e na APRESENTACAO (o que é odds, por que log, o que 600 e +20 pontos querem dizer, tabela PD → score).
- **Regerar a Etapa 5 nesta máquina** (os modelos finais não estão aqui).
- Etapas 4 e 5 em `modelo.py`; leitura do teste em `avaliacao.py`. Apresentação em `APRESENTACAO.md`.

## Validação do plano da Etapa 6 (o que muda)
1. **Bloqueio: os artefatos da Etapa 5 não estão nesta máquina.** `models/` só tem `lgbm_baseline.txt` (que é o mesmo da máquina original, decisão 44); faltam `lgbm_final.txt` e `preds_teste.parquet`. Como regerar sem quebrar a regra do teste:
   - Rodar a busca de novo (`python -m src.modelo tuning`, 1h–1h45, em segundo plano). TPE com semente 42 e LightGBM com `random_state` devem repetir as 100 tentativas: conferir com `git diff reports/etapa_05/` (`trials.csv`, `metricas.csv` idênticos ou diferença < 1e-6 no AUC). Risco: `n_jobs=-1` com outro número de núcleos pode mudar somas de ponto flutuante e as tentativas divergirem. Se **não** reproduzir, `git checkout reports/etapa_05/` restaura os CSVs; parar e trazer para o usuário antes de qualquer coisa.
   - A guarda da leitura do teste ganha um **modo de reprodução**: se `teste_metricas.csv` já existe, o script não reescreve nada; só prevê o teste com o modelo recarregado, **confere que as métricas batem com `teste_metricas.csv` (< 1e-6)** e salva `preds_teste.parquet`. Nada é escolhido e o resultado tem que ser igual ao já registrado, então não é uma nova "olhada". Entra como **decisão 45**. Se não bater, para com erro sem salvar.
2. **A opção B fica mais simples do que o rascunho diz.** Como a PD é calibrada (achado 6), os cortes de B **são os próprios valores de PD** (3%, 6%, 12%, 25%), fixos de antemão. Nada é "ajustado" na validação: ela só confere que a taxa real de cada faixa cai dentro do intervalo. Elimina a busca de cortes.
3. `src/pipeline_etapa_06.py` deixa de existir: o pipeline vai para um bloco em `src/politica.py` (mesma regra da reorganização abaixo).
4. Regras que continuam valendo (vindas do rascunho):
   - **o teste não é lido de novo** (decisões 29 e 42): `politica.py` não abre `teste.parquet`; tudo é escolhido na validação e só **confirmado** com `preds_teste.parquet`;
   - nada de reajustar cortes depois de ver o teste: se o teste discordar da validação, vira achado, não novo corte;
   - no teste a ordem das faixas só é **registrada**, sem assert;
   - escala PDO: `score = 600 + 20/ln(2) × ln((1 − PD)/PD) − 20/ln(2) × ln(50)` (600 = 50 bons para 1 mau, PD ≈ 1,96%; +20 pontos = chance de ser bom dobra); transformação monotônica, não muda AUC nem ordenação;
   - mínimo de código, reaproveitar `avaliacao.*` e `modelo.separar`, comentário em cada linha, tudo em português, sem commits.

## Reorganização dos pipelines
Padrão em cada módulo: funções no topo (código anterior, sem mudança) e, no fim, um bloco com banner:

```python
# =====================================================================
# PIPELINE DA ETAPA N (antes em src/pipeline_etapa_0N.py)
# Rodar: .venv\Scripts\python -m src.<modulo>
# =====================================================================
# O if __name__ == "__main__" é obrigatório: testes e notebooks importam este módulo,
# e sem a guarda o import rodaria o pipeline inteiro. Só roda com "python -m src.<modulo>".
if __name__ == "__main__":
    from src import ...  # imports só do pipeline ficam aqui: evita import circular
    ...
```
- O `if __name__ == "__main__"` é obrigatório: testes e notebooks importam esses módulos, e sem a guarda o import rodaria o pipeline inteiro. **Essa explicação fica escrita como comentário no próprio código**, no banner de cada bloco (ver acima), e também no README ("como o código está organizado").
- Dentro do bloco, as funções do próprio módulo são chamadas sem prefixo (ex.: `agregar_bureau(...)` e não `features.agregar_bureau`), senão o `features.DESCRICOES` seria outro objeto que o `descrever` não enxerga.
- Funções que hoje estão nos pipelines (`carregar`, `referencia`, `objetivo`, `progresso`) entram no bloco, sem mudar.

| Pipeline atual | Vai para | Como rodar |
|---|---|---|
| `pipeline_etapa_01` | `src/eda.py` | `python -m src.eda` |
| `pipeline_etapa_02` | `src/features.py` | `python -m src.features` |
| `pipeline_etapa_03` | `src/split.py` | `python -m src.split` |
| `pipeline_etapa_04` | `src/modelo.py` (bloco `baseline`) | `python -m src.modelo baseline` |
| `pipeline_etapa_05` | `src/modelo.py` (bloco `tuning`) | `python -W ignore -m src.modelo tuning` |
| `pipeline_etapa_05_teste` | `src/avaliacao.py` | `python -m src.avaliacao` |
| (novo) Etapa 6 | `src/politica.py` | `python -m src.politica` |

- `config.py` não recebe pipeline (só configuração).
- Apagar os 6 `pipeline_etapa_*.py`; atualizar referências em `RELATORIO.md` ("Como rodar" e tabelas "O que é cada arquivo"), cabeçalhos dos notebooks 01–05 e docstrings. Os `plans/` antigos ficam como histórico.
- Conferência de que nada mudou: rodar `python -m src.split` e `python -m src.features` e checar `git diff reports/` vazio (Etapa 1 relê os CSVs crus: rodar se `data/raw` existir). Etapas 4/5 não são reexecutadas (5 leva 1h+ e o teste não pode ser relido); só conferir que `python -c "import src.modelo, src.avaliacao"` não dispara nada e o pytest passa.

## Etapa 6 (depois das respostas)
- `src/config.py`: `REPORTS_06`, `PDO = 20`, `SCORE_BASE = 600`, `ODDS_BASE = 50`, `CORTES_PD` e `REGRA` (faixa → aprovar/analisar/recusar).
- `src/politica.py`: `score(pd)`, `faixas(pd)` (`pd.cut` nos cortes de PD), `tabela(y, p)` (n, %, PD média, taxa real, % dos maus, decisão). Reaproveita `avaliacao.metricas` e `modelo.separar`.
- Bloco pipeline: carrega `lgbm_final.txt` → prevê validação → assert do AUC contra `reports/etapa_05/metricas.csv` → `faixas_validacao.csv` → `curva_aprovacao.csv` (5% a 100%) → mesmos cortes em `preds_teste.parquet` → `faixas_teste.csv` → asserts (taxa cai por faixa na validação, nenhuma vazia, soma = n). Sem `faixas_por_grupo.csv`.
- `modelo.py`: um único `if __name__ == "__main__"` com `if/elif` em `sys.argv[1]` ∈ {`baseline`, `tuning`}; outro valor → erro com o uso. O banner diz isso.

## Ordem de execução
1. Reorganizar os pipelines (sem mudar lógica) + pytest + `git diff reports/` das Etapas 2–3.
2. `python -m src.modelo tuning` em segundo plano (regera a Etapa 5 e já testa a reorganização) → conferir diff.
3. `python -m src.avaliacao` (modo reprodução) → `preds_teste.parquet`.
4. Etapa 6 → notebook → RELATORIO (Etapa 6, decisão 45 = modo reprodução, Etapa 6 a partir da 46, "como rodar" novos) → README → APRESENTACAO.
- `tests/test_politica.py`: PD 1/51 → 600; odds ×2 → +20; score cai com PD; faixas respeitam cortes.
- `notebooks/06_politica.ipynb` e seção **Etapa 6** no `RELATORIO.md`, decisões a partir da 46.

## README.md (novo, raiz do `credit-risk-dev`)
Objetivo, estrutura de pastas, ambiente, ordem de execução (`src.eda` → `src.features` → `src.split` → … → `src.politica`), avisos (teste lido uma vez; `data/` e `models/` fora do Git), resultados principais e link para `RELATORIO.md`.

## Modelo de apresentação escrita
`APRESENTACAO.md` na raiz do `credit-risk-dev`: por etapa, *pergunta → decisão → alternativa descartada → evidência (número/arquivo) → o que isso significa*, mais abertura (problema/dados), resultado final (AUC teste 0,787, calibração, faixas) e limitações. Preenchido com os números reais, com os marcadores onde o usuário completa a fala.

## Fora do escopo
- Variáveis novas de recusas anteriores e tendência de atraso: **não serão testadas** (decisão do usuário, 2026-12-11). Pode entrar como limitação na APRESENTACAO.

## Verificação
1. `.venv\Scripts\python -m pytest tests/` verde.
2. `python -m src.eda` / `src.features` / `src.split` reproduzem os CSVs (`git diff reports/` vazio).
3. `python -m src.politica` (segundos); `grep '"teste.parquet"' src/politica.py` vazio (com aspas: `preds_teste.parquet` é lido de propósito).
4. `jupyter nbconvert --execute --inplace notebooks/06_politica.ipynb`.
5. README, RELATORIO e APRESENTACAO sem menção a `pipeline_etapa_`.
