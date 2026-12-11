"""Testes da política (Etapa 6): escala PDO, faixas e tabela, com PDs inventadas."""
import numpy as np  # contas
import pytest  # comparação aproximada

from src import config, politica  # cortes e funções testadas


def test_score_ancora_600():
    """PD 1/51 = 50 bons para 1 mau = 600 pontos."""
    assert politica.score(1 / 51) == pytest.approx(600)


def test_score_dobra_odds_soma_pdo():
    """Odds de 50 para 100 (PD 1/51 → 1/101): +20 pontos."""
    assert politica.score(1 / 101) - politica.score(1 / 51) == pytest.approx(config.PDO)


def test_score_cai_com_pd():
    """Score é monotônico: PD maior, score menor."""
    assert np.all(np.diff(politica.score(np.linspace(0.01, 0.99, 50))) < 0)


def test_faixas_respeitam_cortes():
    """Cada corte fica na faixa de baixo (intervalo fechado à direita)."""
    p = [0.0, 0.03, 0.0301, 0.06, 0.12, 0.25, 0.2501, 1.0]
    assert list(politica.faixas(p)) == ["A", "A", "B", "B", "C", "D", "E", "E"]


def test_tabela_soma_e_decisao():
    """Tabela: soma = n, faixa vazia aparece com n = 0 e a decisão segue a regra."""
    y, p = [0, 0, 1, 1], [0.01, 0.05, 0.10, 0.50]  # nenhuma PD em D
    t = politica.tabela(y, p)
    assert t["n"].sum() == 4 and t.set_index("faixa").loc["D", "n"] == 0
    assert t["pct_maus"].sum() == pytest.approx(1)
    assert list(t["decisao"]) == ["aprovar", "aprovar", "analisar", "recusar", "recusar"]


def test_curva_aprovacao():
    """100% aprovados: nenhum mau recusado e a taxa de maus é a da base."""
    y, p = np.array([0, 1] * 50), np.linspace(0.01, 0.9, 100)
    c = politica.curva_aprovacao(y, p).iloc[-1]
    assert c["pct_maus_recusados"] == 0 and c["taxa_maus_aprovados"] == 0.5
