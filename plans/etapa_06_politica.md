# Etapa 6: política de score (`credit-risk-dev`)

> **Rascunho (2026-12-11).** As 3 perguntas abaixo estão **em aberto** e são do usuário. O código só começa depois das respostas.

## Contexto
A Etapa 5 deixou:
- o modelo final monotônico (`models/lgbm_final.txt`), com AUC de 0,7872 no teste e calibrado sem calibração (PD média de 8,02% × taxa real de 8,07%);
- as PDs do teste já calculadas em `models/preds_teste.parquet` (`id_cliente`, `tem_atraso`, `pd_final`, `pd_baseline`).

A Etapa 6 transforma a PD numa **decisão de crédito**:
- um score, em que número maior significa menos risco;
- faixas de score;
- uma regra de aprovar, analisar ou recusar por faixa.

## Regras que continuam valendo
- **O teste não é lido de novo** (decisões 29 e 42). O `teste.parquet` não é aberto. Tudo é escolhido na **validação**, prevendo com o `lgbm_final.txt` carregado, e só **confirmado** com `models/preds_teste.parquet`.
- Nada de reajustar cortes depois de ver o resultado do teste. Se o teste discordar da validação, isso vira achado, não um novo corte.
- O mínimo de código e reaproveitamento de `avaliacao.*` e `modelo.separar`. Comentário em cada linha, tudo em português, sem commits.

## Perguntas para o usuário (em aberto)

### 1. Faixas de score: quantas e como cortar?
| Opção | Como funciona | A favor | Contra |
|---|---|---|---|
| **A. Por quantis da PD** (ex.: 5 faixas de 20% dos clientes) | os cortes são os percentis da PD na validação | simples; faixas do mesmo tamanho | a taxa de cada faixa não é escolhida, é consequência |
| **B. Por taxa de inadimplência alvo** (ex.: A < 3%, B 3–6%, C 6–12%, D 12–25%, E > 25%) | os cortes são os valores de PD que separam essas taxas | cada faixa tem um significado de negócio claro | faixas de tamanhos muito diferentes |
| **C. Por aprovação alvo** (ex.: aprovar 70%) | um único corte: os 70% de menor PD são aprovados | responde direto "quanto o banco empresta" | dá só 2 grupos, sem graduação de risco |

**Recomendação (minha):** a **B**, com 5 faixas, e mostrar ao lado a curva da C (aprovação × inadimplência dos aprovados) para mostrar o trade-off. Os limites exatos de B saem da validação.

Quantas faixas e qual regra cada uma leva (aprovar / analisar / recusar): **a resposta é do usuário.**

### 2. Checagem por gênero e estado civil nas faixas?
- **Sim (recomendado):** taxa real e PD média por faixa × `genero` e `estado_civil`, só como checagem e sem mudar os cortes. Na validação e na confirmação do teste, juntando por `id_cliente`. Isso mostra se a subestimação em `M` (achado 5 da Etapa 5) muda a faixa de alguém.
- **Não:** fica só o registro da Etapa 5 (decisão 37).

### 3. Calibração
- **Usar a PD como está (recomendado):** a PD média bate com a taxa real e os decis também batem (achado 6 da Etapa 5).
- **Calibrar na validação** (Platt ou isotônica): só faria sentido se as faixas da validação mostrassem PD × taxa real fora. Como a validação também escolhe os cortes, calibrar nela gastaria os mesmos dados duas vezes.

## Proposta técnica (pode mudar com as respostas)

### Escala do score
O padrão de mercado é por **log-odds com PDO** ("points to double the odds"):

`score = 600 + 20/ln(2) × ln((1 − PD) / PD) − 20/ln(2) × ln(50)`

- 600 pontos = chance de 50 bons para 1 mau (PD ≈ 1,96%); a cada **20 pontos** a mais, a chance de ser bom dobra.
- Como a PD é calibrada, cada número de score corresponde a uma probabilidade.
- É uma transformação monotônica da PD: **não muda o AUC nem a ordenação**, só a forma de mostrar.
- Alternativa mais simples: `score = round(1000 × (1 − PD))`. É fácil de explicar, mas quase todo mundo fica entre 700 e 1000.

### Código
- `src/config.py`: + `REPORTS_06` e os parâmetros da escala e das faixas (sairão das respostas).
- `src/politica.py`:
  - `score(pd)`: a fórmula acima;
  - `faixas(score, cortes)`: devolve a letra da faixa com `pd.cut`;
  - `tabela(df)`: por faixa, n, % dos clientes, PD média, taxa real, % dos inadimplentes e decisão.
- `src/pipeline_etapa_06.py`:
  1. Carrega o `lgbm_final.txt`, prevê a validação e confere que o AUC bate com `reports/etapa_05/metricas.csv`, como no ensaio da Etapa 5.
  2. Define os cortes **na validação** e salva `faixas_validacao.csv`.
  3. Salva `curva_aprovacao.csv`: para cada % de aprovação de 5 em 5, a inadimplência dos aprovados e o % dos maus evitados.
  4. Aplica os **mesmos cortes** às PDs de `preds_teste.parquet` e salva `faixas_teste.csv`.
  5. Se a pergunta 2 for "sim", salva `faixas_por_grupo.csv`, juntando `genero`/`estado_civil` pelo `id_cliente`.
  6. Asserts:
     - a taxa real cai faixa a faixa na validação, porque score maior tem que significar menos risco;
     - nenhuma faixa vazia;
     - soma dos clientes = tamanho da validação.
     No teste a ordem só é **registrada**, sem assert, para não "escolher olhando o teste".
- `tests/test_politica.py`: PD = 1/51 → score 600; dobrar a chance → +20 pontos; score cai quando a PD sobe; `faixas` respeita os cortes.
- `notebooks/06_politica.ipynb`:
  - distribuição do score;
  - taxa real por faixa, validação × teste;
  - curva aprovação × inadimplência;
  - faixas por grupo (se houver).
- `RELATORIO.md`: seção **Etapa 6** (objetivo, como rodar, faixas, regra, confirmação no teste, achados) e decisões a partir da **45**.

## Verificação
1. `.venv\Scripts\python -m pytest tests/` tudo verde.
2. `.venv\Scripts\python -m src.pipeline_etapa_06` (segundos: não treina nada). Conferir que o `teste.parquet` não aparece no código.
3. `.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks/06_politica.ipynb`.

## Fora do escopo (pode entrar se o usuário quiser)
- **Motivos da recusa** (reason codes): as 3 features que mais pesaram contra cada cliente, pelo SHAP (`pred_contrib`). É comum em crédito para explicar uma negativa.
- Perda esperada (PD × LGD × EAD): a base não tem LGD.
- Monitoramento ao longo do tempo (PSI): a base não tem datas de concessão para simular safras.
