"""Etapa 6: calibração e cutoff na VALIDAÇÃO; métricas no TESTE (rodar uma única vez)."""
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import GANHO_BOM, ID, LGD, MODELS, PROCESSED, REPORTS, TARGET
from src.evaluation.metrics import summary
from src.models.baseline import make_woe_lr, to_obj
from src.models.calibrate import fit_best
from src.models.split import load_split
from src.policy.scorecard import bandas, lucro, pd_to_score

GRID = np.round(np.arange(0.02, 0.50, 0.0025), 4)


def best_cutoff(y, pd_, ead):
    curve = pd.Series([lucro(y, pd_, ead, c, GANHO_BOM, LGD) for c in GRID], index=GRID)
    return float(curve.idxmax()), curve


def main():
    feats = json.loads((MODELS / "features.json").read_text(encoding="utf-8"))["features"]
    f = pd.read_parquet(PROCESSED / "features.parquet").merge(load_split(), on=ID)
    parts = {s: f[f.split == s].reset_index(drop=True) for s in ["treino", "validacao", "teste"]}
    model = lgb.Booster(model_file=str(MODELS / "lgbm.txt"))
    raw = {s: model.predict(parts[s][feats]) for s in ["validacao", "teste"]}
    yv, yt = parts["validacao"][TARGET], parts["teste"][TARGET]
    eadv, eadt = parts["validacao"].valor_emprestimo, parts["teste"].valor_emprestimo

    # calibração + cutoff: só validação
    metodo, cal, brier = fit_best(raw["validacao"], yv)
    pdv, pdt = cal.predict(raw["validacao"]), cal.predict(raw["teste"])
    cutoff, curva = best_cutoff(yv, pdv, eadv)
    with open(MODELS / "calibrador.pkl", "wb") as fh:
        pickle.dump(cal, fh)

    # baseline WoE+LR: treinado no treino, cutoff próprio na validação
    woe = make_woe_lr(parts["treino"][feats]).fit(to_obj(parts["treino"][feats]), parts["treino"][TARGET])
    wv, wt = (woe.predict_proba(to_obj(parts[s][feats]))[:, 1] for s in ["validacao", "teste"])
    cut_woe, _ = best_cutoff(yv, wv, eadv)

    # TESTE — avaliado uma única vez
    res = {
        "calibracao": {"metodo": metodo, "brier_cv_validacao": brier},
        "cutoff": {"pd": cutoff, "score": float(pd_to_score([cutoff])[0]), "equilibrio_teorico": GANHO_BOM / (GANHO_BOM + LGD)},
        "teste_lgbm": summary(yt, pdt, cutoff) | {"lucro": lucro(yt, pdt, eadt, cutoff, GANHO_BOM, LGD)},
        "teste_lgbm_sem_calibrar": summary(yt, raw["teste"]),
        "teste_woe": summary(yt, wt, cut_woe) | {"lucro": lucro(yt, wt, eadt, cut_woe, GANHO_BOM, LGD)},
        "teste_aprovar_todos": {"lucro": lucro(yt, np.zeros(len(yt)), eadt, 1, GANHO_BOM, LGD)},
        "validacao_lgbm": summary(yv, pdv, cutoff),
    }
    (REPORTS / "06_resultados.json").write_text(json.dumps(res, indent=1))
    curva.to_csv(REPORTS / "06_curva_lucro_validacao.csv", header=["lucro"])
    preds = pd.concat([pd.DataFrame({ID: parts[s][ID], "split": s, TARGET: parts[s][TARGET], "ead": parts[s].valor_emprestimo,
                                     "pd_bruta": raw[s], "pd": p, "pd_woe": w})
                       for s, p, w in [("validacao", pdv, wv), ("teste", pdt, wt)]])
    preds["score"] = pd_to_score(preds.pd)
    preds["banda"] = bandas(preds.pd, cutoff)
    preds.to_parquet(MODELS / "preds_validacao_teste.parquet", index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
