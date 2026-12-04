"""Etapa 6: calibração da PD na validação. Platt × isotônica × nada, escolhida pelo Brier em CV dentro da validação."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from src.config import N_FOLDS, SEED


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p)).reshape(-1, 1)


class SemCalibracao:
    def fit(self, p, y):
        return self

    def predict(self, p):
        return np.asarray(p, dtype=float)


class Platt:
    """Regressão logística sobre o logit da PD bruta."""
    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6).fit(_logit(p), y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(_logit(p))[:, 1]


METODOS = {"sem_calibracao": SemCalibracao, "platt": Platt,
           "isotonica": lambda: IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")}


def compare(p, y) -> dict:
    """Brier médio de cada método em CV estratificada dentro do conjunto dado."""
    p, y = np.asarray(p, dtype=float), np.asarray(y)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    return {nome: float(np.mean([brier_score_loss(y[va], make().fit(p[tr], y[tr]).predict(p[va])) for tr, va in skf.split(p, y)]))
            for nome, make in METODOS.items()}


def fit_best(p, y):
    """-> (método, calibrador ajustado em todo o conjunto, Brier de cada método)."""
    scores = compare(p, y)
    best = min(scores, key=scores.get)
    return best, METODOS[best]().fit(np.asarray(p, dtype=float), np.asarray(y)), scores
