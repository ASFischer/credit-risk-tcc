import numpy as np
import pandas as pd

from src.config import ID, TARGET
from src.models.split import make_split


def _fake(n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({ID: np.arange(n), TARGET: (rng.random(n) < 0.08).astype("int8")})


def test_split_proporcoes_e_estratificacao():
    app = _fake()
    s = make_split(app).merge(app, on=ID)
    assert s[ID].is_unique and len(s) == len(app)
    frac = s.split.value_counts(normalize=True)
    assert abs(frac["treino"] - 0.70) < 0.01 and abs(frac["validacao"] - 0.15) < 0.01
    rates = s.groupby("split")[TARGET].mean()
    assert (rates - app[TARGET].mean()).abs().max() < 0.005
    tr = s[s.split == "treino"]
    assert set(tr.fold) == {1, 2, 3, 4, 5} and (s[s.split != "treino"].fold == 0).all()
    assert (tr.groupby("fold")[TARGET].mean() - app[TARGET].mean()).abs().max() < 0.01


def test_split_deterministico():
    app = _fake()
    pd.testing.assert_frame_equal(make_split(app), make_split(app))
