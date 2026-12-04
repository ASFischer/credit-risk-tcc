"""Monta a feature store: 1 linha por id_cliente da aplicação -> data/processed/features.parquet."""
import pandas as pd

from src.config import ID, PROCESSED, TARGET
from src.data.load import load
from src.features import build_application, build_bureau, build_card, build_installments, build_pos, build_previous

# prefixo -> bloco de tabela (usado na ablação da etapa 4); sem prefixo = aplicação
BLOCKS = {build_bureau.PREFIX: "bureau", build_previous.PREFIX: "anteriores", build_pos.PREFIX: "pos_cash",
          build_installments.PREFIX: "parcelas", build_card.PREFIX: "cartao"}


def block_of(col: str) -> str:
    return next((b for p, b in BLOCKS.items() if col.startswith(p)), "aplicacao")


def main():
    app = load("aplicacao", "clean")
    target = app.set_index(ID)[TARGET]
    base = build_application.build(app.drop(columns=TARGET))  # alvo fora: nenhuma feature pode usá-lo
    parts = [base]
    for name, part in [
        ("bureau", lambda: build_bureau.build(load("bureau", "clean"), load("bureau_mensal", "clean"))),
        ("anteriores", lambda: build_previous.build(load("anteriores", "clean"))),
        ("pos_cash", lambda: build_pos.build(load("pos_cash", "clean"))),
        ("parcelas", lambda: build_installments.build(load("parcelas", "clean"))),
        ("cartao", lambda: build_card.build(load("cartao", "clean"))),
    ]:
        parts.append(part().reindex(base.index))  # descarta clientes fora do treino do Kaggle
        print(f"{name}: {parts[-1].shape[1]} features")
    feats = pd.concat([*parts, target], axis=1)
    assert feats.index.is_unique and len(feats) == len(app)
    feats = feats.astype({c: "float32" for c in feats.select_dtypes("float64")})
    feats.reset_index().to_parquet(PROCESSED / "features.parquet", index=False)
    print("feature store:", feats.shape)


if __name__ == "__main__":
    main()
