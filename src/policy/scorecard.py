"""Score 0–1000 a partir da PD calibrada: score = offset + fator * ln(odds bom:mau)."""
import numpy as np

from src.config import SCORE_ANCHOR, SCORE_ODDS, SCORE_PDO

FACTOR = SCORE_PDO / np.log(2)
OFFSET = SCORE_ANCHOR - FACTOR * np.log(SCORE_ODDS)


def pd_to_score(pd_):
    p = np.clip(np.asarray(pd_, dtype=float), 1e-9, 1 - 1e-9)
    return np.clip(OFFSET + FACTOR * np.log((1 - p) / p), 0, 1000)


def score_to_pd(score):
    return 1 / (1 + np.exp((np.asarray(score, dtype=float) - OFFSET) / FACTOR))


BANDAS_PD = [0.025, 0.05, 0.10]  # cortes de PD para A|B|C|D; E = acima do cutoff (recusado)


def bandas(pd_, cutoff: float):
    assert cutoff > BANDAS_PD[-1], "cutoff precisa ficar acima do limite da faixa D"
    return np.array(list("ABCDE"))[np.searchsorted(BANDAS_PD + [cutoff], np.asarray(pd_), side="left")]


def lucro(y, pd_, ead, cutoff: float, ganho: float, lgd: float) -> float:
    """Lucro realizado: ganho nos bons aprovados - perda (LGD x EAD) nos maus aprovados."""
    y, ead, aprov = np.asarray(y), np.asarray(ead), np.asarray(pd_) <= cutoff
    return float((ganho * ead * (aprov & (y == 0))).sum() - (lgd * ead * (aprov & (y == 1))).sum())
