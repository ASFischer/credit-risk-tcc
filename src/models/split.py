"""Etapa 0: split estratificado 70/15/15 + 5 folds no treino. Feito antes de qualquer análise."""
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import ID, N_FOLDS, PROCESSED, SEED, TARGET
from src.data.load import load

SPLIT_FILE = PROCESSED / "split_ids.parquet"


def make_split(app: pd.DataFrame) -> pd.DataFrame:
    """-> [id_cliente, split, fold]; fold 1..5 no treino, 0 em validação/teste."""
    tr, resto = train_test_split(app[[ID, TARGET]], test_size=0.30, stratify=app[TARGET], random_state=SEED)
    va, te = train_test_split(resto, test_size=0.50, stratify=resto[TARGET], random_state=SEED)
    tr = tr.assign(split="treino", fold=0)
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(skf.split(tr, tr[TARGET]), start=1):
        tr.iloc[idx, tr.columns.get_loc("fold")] = k
    out = pd.concat([tr, va.assign(split="validacao", fold=0), te.assign(split="teste", fold=0)])
    return out[[ID, "split", "fold"]].astype({"fold": "int8"}).sort_values(ID).reset_index(drop=True)


def load_split() -> pd.DataFrame:
    return pd.read_parquet(SPLIT_FILE)


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    app = load("aplicacao")
    s = make_split(app)
    s.to_parquet(SPLIT_FILE, index=False)
    print(s.merge(app[[ID, TARGET]], on=ID).groupby(["split", "fold"])[TARGET].agg(["size", "mean"]))


if __name__ == "__main__":
    main()
