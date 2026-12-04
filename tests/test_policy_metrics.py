import numpy as np

from src.evaluation.metrics import ks, summary
from src.models.calibrate import compare, fit_best
from src.policy.scorecard import pd_to_score, score_to_pd


def test_score_ancora_e_pdo():
    # odds 50:1 -> PD 1/51 -> 600 pontos; dobrar odds (100:1) -> +40
    np.testing.assert_allclose(pd_to_score([1 / 51, 1 / 101]), [600, 640], atol=1e-6)
    assert pd_to_score([0.999999])[0] == 0 and pd_to_score([1e-12])[0] == 1000
    np.testing.assert_allclose(score_to_pd(pd_to_score([0.02, 0.3])), [0.02, 0.3])


def test_metricas():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .4, .35, .8])
    s = summary(y, p, cutoff=0.3)
    assert s["auc"] == 0.75 and s["gini"] == 0.5 and ks(y, p) == 0.5
    assert s["recall"] == 1.0 and s["taxa_aprovacao"] == 0.25 and s["precision"] == 2 / 3


def test_calibracao_corrige_pd_inflada():
    rng = np.random.default_rng(0)
    true = rng.uniform(0, .3, 20000); y = (rng.random(20000) < true).astype(int)
    p = np.clip(true * 2, 0, 1)  # modelo superestima a PD
    best, cal, scores = fit_best(p, y)
    assert scores[best] < scores["sem_calibracao"]
    assert abs(cal.predict(p).mean() - y.mean()) < 0.01


def test_bandas_e_lucro():
    from src.policy.scorecard import bandas, lucro
    assert list(bandas([0.01, 0.025, 0.03, 0.07, 0.15, 0.5], cutoff=0.18)) == list("AABCDE")
    # aprova PD<=0.2: bom de 100 (+10) e mau de 100 (-45); recusa o resto
    assert lucro([0, 1, 1], [0.1, 0.2, 0.9], [100, 100, 100], 0.2, 0.10, 0.45) == -35
