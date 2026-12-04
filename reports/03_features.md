# Etapa 3 — Feature engineering

Código: `src/features/build_*.py` (um módulo por tabela) e `src/features/build.py`. Notebook: `notebooks/03_feature_engineering.ipynb`.
Saída: `data/processed/features.parquet`, com **307.511 linhas × 195 features** (+ id e alvo), `id_cliente` único.

| Bloco | Nº features | AUC univ. máx. (treino) | % nulo médio |
|---|---|---|---|
| aplicação | 105 (89 numéricas) | 0,717 (`score_ext_media`) | 13% |
| bureau | 30 | 0,589 | 27% (14% sem bureau) |
| anteriores | 19 | 0,572 | 8% |
| parcelas | 15 | 0,564 | 10% |
| POS | 12 | 0,545 | 8% |
| cartão | 14 | 0,551 | 73% (só 28% têm cartão) |

## Garantias contra vazamento
- O alvo é retirado da aplicação **antes** de construir as features e só é anexado no fim.
- As agregações são não supervisionadas e não há target encoding.
- O teste `test_feature_store` verifica que nenhuma feature tem |correlação| ≥ 0,5 com o alvo.
- Parcelas: os pagamentos parciais de uma mesma parcela são somados antes de medir atraso e % pago (há teste unitário).

## Sanidade (só dentro do treino: folds 2–5 treinam, fold 1 avalia)
- LightGBM default (lr 0,05, early stopping): **AUC 0,790 com todas as tabelas** e **0,767 só com a aplicação**.
- Maiores ganhos de importância: `score_ext_media` (31%), `tipo_organizacao` (6%), `prazo_implicito`, `credito_bens`, `par_dias_atraso_media_1a`, `ant_concedido_pedido_media`, `bur_razao_divida_credito`, `ant_taxa_recusa` e `car_utilizacao_media_12m`.
- Ponto de atenção: `tipo_organizacao` (58 níveis) tem um ganho alto, um possível sobreajuste da categórica nativa. Isso será tratado na etapa 5 com `cat_smooth`/`min_data_per_group`.
- O early stopping parou na iteração 222: o default sobreajusta rápido, o que reforça a necessidade de tuning na etapa 5.

## Simplificações (fora do escopo, por decisão minha)
- Janela recente só de **12 meses** (o plano citava 6/12). Os 6 meses podem ser acrescentados se a ablação mostrar ganho nas janelas recentes.
- Sem tendências (inclinação ao longo dos meses) e sem features por tipo de contrato em anteriores.
