"""A ÚNICA leitura do teste (decisões 29 e 43): baseline e modelo final, uma vez, sem escolher nada aqui.

Salva as PDs do teste para a política poder confirmar o corte sem rodar o modelo de novo.
"""
import sys  # sair com erro

import lightgbm as lgb  # carrega os modelos salvos
import pandas as pd  # tabelas

from src import avaliacao, config, modelo  # configurações e métricas

SAIDA = config.REPORTS_05 / "teste_metricas.csv"  # escrito por último: marca que o teste já foi lido
if SAIDA.exists():  # guarda contra releitura, antes de abrir o teste
    sys.exit(f"{SAIDA} já existe: o teste só é lido uma vez.")

modelos = {n: lgb.Booster(model_file=str(config.MODELOS / f"lgbm_{n}.txt")) for n in ["baseline", "final"]}

# ensaio na validação: os modelos recarregados têm que reproduzir o AUC já registrado, antes de gastar o teste
validacao = pd.read_parquet(config.PROCESSED / "validacao.parquet")
X_va, y_va = modelo.separar(validacao)
m = pd.read_csv(config.REPORTS_05 / "metricas.csv").query("parte == 'validacao'")
esperado = {"baseline": m.loc[m["modelo"] == "baseline", "auc"].item(), "final": m.loc[m["adotado"], "auc"].item()}
for nome, booster in modelos.items():
    auc = avaliacao.metricas(y_va, booster.predict(X_va))["auc"]
    assert abs(auc - esperado[nome]) < 1e-6, (nome, auc, esperado[nome])  # pega categorias ou arquivo errado

teste = pd.read_parquet(config.PROCESSED / "teste.parquet")  # a leitura única
X_te, y_te = modelo.separar(teste)
pds = {nome: booster.predict(X_te) for nome, booster in modelos.items()}

pd.DataFrame({"id_cliente": teste["id_cliente"], config.ALVO: y_te, "pd_final": pds["final"],
              "pd_baseline": pds["baseline"]}).to_parquet(config.MODELOS / "preds_teste.parquet", index=False)
pd.concat([avaliacao.decis(y_te, p).assign(modelo=n) for n, p in pds.items()]).to_csv(
    config.REPORTS_05 / "teste_decis.csv", index=False)
pd.concat([avaliacao.por_grupo(teste, p, c).assign(modelo=n) for n, p in pds.items() for c in config.FORA_DO_MODELO]
          ).to_csv(config.REPORTS_05 / "teste_por_grupo.csv", index=False)
metricas = pd.DataFrame([{"modelo": n, **avaliacao.metricas(y_te, p)} for n, p in pds.items()])
metricas.to_csv(SAIDA, index=False)
print(metricas.round(4).to_string(index=False))
