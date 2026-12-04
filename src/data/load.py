"""Etapa 0: CSV -> parquet com tipos reduzidos (float32, menor int, category). Não transforma nada."""
import pandas as pd

from src.config import INTERIM, RAW, TABLES


def shrink(df: pd.DataFrame) -> pd.DataFrame:
    for c in df:
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
        elif pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype("float32")
        elif not pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype("category")
    return df


def load(name: str, stage: str = "raw") -> pd.DataFrame:
    """stage: 'raw' (saída deste módulo) ou 'clean' (saída de src.data.clean)."""
    return pd.read_parquet(INTERIM / f"{stage}_{name}.parquet")


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    for name, file in TABLES.items():
        df = shrink(pd.read_csv(RAW / file))
        df.to_parquet(INTERIM / f"raw_{name}.parquet", index=False)
        print(f"{name}: {df.shape}, {df.memory_usage(deep=True).sum() / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
