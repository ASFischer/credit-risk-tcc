"""Gera apresentacao_modelo.pdf: figuras dos notebooks + números de reports/ → slides HTML → PDF pelo Edge.

Rodar da raiz: .venv\\Scripts\\python apresentacao/gerar.py
Nada é re-treinado e o teste não é relido: tudo vem dos CSVs e das saídas já salvas nos notebooks.
"""
import base64, io, json, subprocess, sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import config  # noqa: E402

AQUI = RAIZ / "apresentacao"
FIG = AQUI / "figuras"
R = RAIZ / "reports"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


# ---------- 1. figuras: PNGs embutidos nos notebooks → figuras/NN_k.png ----------
def extrair_figuras():
    FIG.mkdir(parents=True, exist_ok=True)
    for nb in sorted((RAIZ / "notebooks").glob("*.ipynb")):
        k = 0
        for c in json.loads(nb.read_text(encoding="utf-8"))["cells"]:
            for o in c.get("outputs", []):
                png = o.get("data", {}).get("image/png")
                if png:
                    k += 1
                    (FIG / f"{nb.name[:2]}_{k}.png").write_bytes(base64.b64decode(png))


# ---------- 2. utilidades de texto ----------
def br(x, d=3):
    """Número no formato brasileiro."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=1):
    return br(100 * x, d) + "%"


USADAS = set()


def fig(nome, alt="", h=None):
    assert (FIG / f"{nome}.png").exists(), f"figura {nome} não existe"
    USADAS.add(nome)
    estilo = f' style="max-height:{h}mm"' if h else ""
    return f'<figure><img src="figuras/{nome}.png"{estilo}><figcaption>{alt}</figcaption></figure>'


def formula(expr, intuicao):
    return f'<div class="f"><div class="fx">{expr}</div><div class="fi">{intuicao}</div></div>'


def tabela(df):
    return df.to_html(index=False, border=0, escape=False, classes="t")


SLIDES = []


def slide(secao, titulo, corpo, lead=""):
    lead = f'<p class="lead">{lead}</p>' if lead else ""
    SLIDES.append(f'<section><div class="tag">{secao}</div><h1>{titulo}</h1>{lead}<div class="body">{corpo}</div>'
                  f'<div class="pg">{len(SLIDES) + 1}</div></section>')


def cols(*partes, w=None):
    w = w or " ".join(["1fr"] * len(partes))
    return f'<div class="cols" style="grid-template-columns:{w}">' + "".join(f"<div>{p}</div>" for p in partes) + "</div>"


# ---------- 3. dados ----------
def ler(etapa, nome):
    return pd.read_csv(R / f"etapa_{etapa}" / f"{nome}.csv")


def ler_main(etapa, nome):
    """O mesmo CSV na 1ª versão do modelo (branch main), para o slide antes × depois."""
    txt = subprocess.run(["git", "show", f"main:reports/etapa_{etapa}/{nome}.csv"], cwd=RAIZ, check=True,
                         capture_output=True, text=True, encoding="utf-8").stdout
    return pd.read_csv(io.StringIO(txt))


resumo, filtro, trat = ler("01", "resumo"), ler("01", "filtro"), ler("02", "tratamento")
feats, divisao = ler("02", "features"), ler("03", "divisao")
m4, m5, mt = ler("04", "metricas"), ler("05", "metricas"), ler("05", "teste_metricas")
imp5, hiper, trials = ler("05", "importancia"), ler("05", "importancia_hiper"), ler("05", "trials")
grupos, ablacao = ler("05", "teste_por_grupo"), ler("04", "ablacao")
fv, ft, curva = ler("06", "faixas_validacao"), ler("06", "faixas_teste"), ler("06", "curva_aprovacao")

n_clientes = int(resumo.loc[resumo.tabela == "aplicacao_treino", "linhas"].iloc[0])
taxa = divisao["taxa_alvo"].iloc[0]
feats["derivada"] = feats["como_calculada"] != "coluna original"
mantidas = feats[feats.decisao == "manter"]
n_feat, n_der = len(mantidas), int(mantidas.derivada.sum())
assert n_feat == 162, n_feat
base_t, fin_t = mt.set_index("modelo").loc["baseline"], mt.set_index("modelo").loc["final"]
esc = trials[trials.escolhida].iloc[0]
m5i = m5.set_index(["modelo", "parte"])
ab_t = ft[ft.decisao == "aprovar"]
de_t = ft[ft.faixa.isin(["D", "E"])]
taxa_ab = (ab_t.n * ab_t.taxa_real).sum() / ab_t.n.sum()
gap_b, gap_f = m5i.loc[("baseline", "treino"), "gap"], m5i.loc[("final_monotono", "treino"), "gap"]
queda_gap = pct(gap_f / gap_b - 1, 0)  # variação relativa do gap baseline -> final


# ---------- 4. slides ----------
def montar():
    # 1 capa
    SLIDES.append(f"""<section class="capa"><div>
<div class="tag">Portfólio · TCC · Ciência de dados aplicada a crédito</div>
<h1 class="big">Risco de crédito: da probabilidade de inadimplência à política de score</h1>
<p class="lead">Estimar a <b>PD</b> de cada cliente usando só o que se sabe <b>no dia do pedido</b>, transformá-la em um
<b>score</b> e em <b>5 faixas de risco</b> com decisão: aprovar, analisar ou recusar.</p>
<p class="meta">Dados: Home Credit Default Risk (Kaggle) · {br(n_clientes, 0)} clientes · {pct(taxa, 2)} inadimplentes<br>
Stack: Python 3.12 · pandas · LightGBM · Optuna · scikit-learn · pytest · Jupyter<br>
Código: github.com/ASFischer/credit-risk-tcc</p></div></section>""")

    # 2 resumo
    linhas = [("AUC", "auc", 3), ("Gini", "gini", 3), ("KS", "ks", 3), ("PR-AUC", "pr_auc", 3), ("Brier", "brier", 4)]
    t = pd.DataFrame([{"Métrica": n, "Baseline": br(base_t[c], d), "Final (Optuna + monotonia)": f"<b>{br(fin_t[c], d)}</b>"}
                      for n, c, d in linhas])
    tf = ft[["faixa", "pct_clientes", "taxa_real", "decisao"]].assign(
        pct_clientes=ft.pct_clientes.map(pct), taxa_real=ft.taxa_real.map(pct)).rename(
        columns={"faixa": "Faixa", "pct_clientes": "% clientes", "taxa_real": "Inadimpl. real", "decisao": "Decisão"})
    slide("Resumo", "Resultados em um slide", cols(
        "<h3>Modelo no conjunto de teste</h3>" + tabela(t) +
        f"<p class='nota'>PD média {pct(fin_t.pd_media, 2)} × taxa real {pct(fin_t.taxa_real, 2)}: calibrado sem ajuste.</p>",
        "<h3>Política de crédito (teste)</h3>" + tabela(tf) +
        f"<p class='nota'>A+B aprovam <b>{pct(ab_t.pct_clientes.sum(), 0)}</b> dos clientes com <b>{pct(taxa_ab)}</b> de "
        f"inadimplência (base: {pct(taxa, 2)}). D+E concentram <b>{pct(de_t.pct_maus.sum(), 0)}</b> dos maus em "
        f"{pct(de_t.pct_clientes.sum(), 0)} dos clientes.</p>"),
        lead="Pipeline em 7 etapas: entendimento → features → split → baseline → tuning → política → avaliação final.")

    # 3 análise: tabelas
    r = resumo.merge(filtro[["tabela", "removidas"]], on="tabela")[["tabela", "linhas", "colunas", "removidas", "pct_nulos"]]
    r = r.assign(linhas=r.linhas.map(lambda x: br(x, 0)), removidas=r.removidas.map(lambda x: br(x, 0)),
                 pct_nulos=r.pct_nulos.map(lambda x: br(x, 1) + "%"))
    r.columns = ["Tabela", "Linhas", "Colunas", "Linhas removidas (vazamento)", "% nulos"]
    slide("1 · Análise e exploração", "Do histórico em várias tabelas a um cliente por linha", cols(
        tabela(r) + "<p class='nota'>A tabela principal tem 1 linha por pedido. As demais são históricos "
        "(bureau, pedidos anteriores, parcelas, POS, cartão) e precisam ser agregadas por cliente.</p>",
        fig("01_1", "% de registros pais com pelo menos um filho em cada ligação") +
        fig("01_2", "Contratos por cliente (escala log): cauda longa"), w="1.25fr 1fr"),
        lead="Antes de modelar: entender as chaves, o período coberto e o que pode virar vazamento.")

    # 4 vazamento
    slide("1 · Análise e exploração", "Vazamento: só entra o que existia no dia do pedido", cols(
        "<p>Todas as datas são contadas em dias <b>relativos ao pedido</b> (dia 0). Um evento <i>observado</i> com valor "
        "positivo aconteceu <b>depois</b> do pedido: o modelo não teria essa informação em produção.</p>" +
        formula("evento observado com dias &gt; 0 &nbsp;⇒&nbsp; posterior ao pedido &nbsp;⇒&nbsp; linha removida",
                "Datas <i>previstas</i> (ex.: vencimento futuro) podem ser positivas e ficam: são conhecidas no dia 0.") +
        formula("dias = 365243 &nbsp;⇒&nbsp; nulo",
                f"Código do Home Credit para “data inexistente” (≈ 1000 anos). Em <code>dias_desde_emprego_atual</code> "
                f"marca {br(55374, 0)} aposentados/desempregados; tratado como nulo, não como número.") +
        "<p class='nota'>Ao todo, milhões de linhas de histórico posteriores ao pedido foram removidas na Etapa 1.</p>",
        fig("01_3", "Distribuição das colunas de tempo da tabela principal") +
        fig("01_4", "Colunas de tempo do bureau: datas previstas passam do zero")),
        lead="O erro mais caro em crédito é treinar com o futuro: o modelo parece ótimo e falha em produção.")

    # 5 alvo, nulos, redundância
    slide("1 · Análise e exploração", "Alvo desbalanceado, muitos nulos e colunas redundantes", cols(
        fig("01_10", f"Alvo: {pct(taxa, 2)} de inadimplentes", h=62) +
        "<p>Com ~8% de positivos, acurácia não serve (prever “todos bons” já acerta 92%). Por isso as métricas são de "
        "<b>ordenação</b> e <b>calibração</b> (slide 12).</p>",
        fig("01_11", "% de nulos e % do valor mais frequente por coluna") +
        fig("01_13", "|r| entre colunas de pedidos anteriores: blocos quase iguais", h=55),
        w="0.8fr 1.2fr"),
        lead="Três achados da exploração que moldaram as escolhas seguintes.")

    # 6 tratamento
    tt = trat.assign(**{c: trat[c].map(lambda x: br(x, 0)) for c in ["sentinelas_para_nulo", "xna_xap_para_nulo", "linhas_removidas"]})
    tt.columns = ["Tabela", "Sentinela 365243 → nulo", "XNA/XAP → nulo", "Linhas removidas"]
    slide("2 · Features e tratamento", "Tratamento: valores que fingem ser dados", cols(
        tabela(tt),
        "<p><b>XNA / XAP</b> são códigos de “não se aplica” nas categorias: viram nulo para não formarem uma categoria falsa.</p>"
        "<p><b>Nulos ficam nulos.</b> O LightGBM aprende, em cada corte, para que lado mandar os ausentes; "
        "imputar a média apagaria o sinal (ex.: não ter score externo já é informação).</p>"
        "<p><b>Categorias raras</b> são agrupadas usando só o treino (Etapa 3), para não vazar validação/teste.</p>"),
        lead="Limpar é transformar códigos especiais em nulos honestos, sem inventar valores.")

    # 7 agregação + derivadas
    der_ex = ["credito_renda", "anuidade_renda", "anuidade_credito", "renda_por_pessoa", "emprego_idade",
              "divida_credito_bur", "recusado_ant_pct", "parcela_atrasada_pag_media_ant_media",
              "utilizacao_car_media_ant_media", "termino_vs_previsto_ant_media"]
    d = feats.set_index("coluna").loc[der_ex, ["origem", "como_calculada"]].reset_index()
    d["como_calculada"] = d.como_calculada.str.replace(r"`([^`]*)`", r"<code>\1</code>", regex=True)
    d.columns = ["Feature derivada", "Origem", "Como é calculada"]
    slide("2 · Features e tratamento", f"Engenharia de features: {n_der} derivadas de {n_feat}", cols(
        formula("f<sub>cliente</sub> = agg<sub>cliente</sub>( agg<sub>contrato</sub>( x ) ) &nbsp;&nbsp; agg ∈ {média, máx, soma, %, qtd}",
                "Históricos têm várias linhas por contrato e vários contratos por cliente: agrega-se em 2 níveis. "
                "Ex.: <i>média por cliente do % de parcelas atrasadas de cada contrato</i>.") +
        formula("credito_renda = valor_emprestimo / renda_total &nbsp;·&nbsp; anuidade_credito = anuidade / emprestimo ≈ 1 / prazo",
                "Razões medem <b>esforço</b> e <b>alavancagem</b>: o mesmo empréstimo pesa diferente para rendas diferentes.") +
        formula("atraso_parcela = max(dia_pagamento − dia_vencimento, 0) &nbsp;·&nbsp; divida_credito_bur = Σ dívida / Σ crédito",
                "Comportamento passado de pagamento é o melhor preditor de pagamento futuro."),
        tabela(d), w="1fr 1.15fr"),
        lead=f"{n_feat - n_der} colunas originais da tabela principal + {n_der} features criadas a partir dos históricos e de razões.")

    # 8 seleção
    rem = feats[(feats.decisao == "descartar") & (feats.grupo == "base")][["coluna", "motivo"]].fillna("")
    rem["motivo"] = rem.motivo.where(rem.motivo != "", "redundante/sem informação (Etapa 2)").str.replace(
        "baseline da Etapa 4: ", "Etapa 4: ").str.replace("baseline com as features novas (164): ", "2ª versão: ").str.replace(
        " na validação", "").str.replace(" (nunca usada em um corte)", "")  # motivo curto: uma linha por feature
    rem.columns = ["Feature descartada", "Motivo"]
    slide("2 · Features e tratamento", "Seleção: tirar o que o modelo não usa", cols(
        formula("descarta se &nbsp; gain<sub>j</sub> = 0 &nbsp; ou &nbsp; mean<sub>i</sub> |φ<sub>ij</sub>| &lt; 10<sup>−4</sup>",
                "<b>gain</b> = redução total da perda nos cortes que usam a feature; <b>φ</b> = contribuição SHAP (slide 14). "
                "Se nenhum dos dois enxerga a feature, ela só adiciona ruído e custo.") +
        "<p><code>genero</code> e <code>estado_civil</code> <b>não são features</b>: ficam na base só para checar se o "
        "modelo se comporta igual entre grupos (slide 20).</p>" +
        fig("02_2", "Mediana de % nulos das features por tabela de origem", h=52),
        tabela(rem), w="1fr 1fr"),
        lead=f"Resultado: {n_feat} features entram no modelo (as features novas passam antes pela ablação, próximo slide).")

    # 9 distribuições derivadas
    slide("2 · Features e tratamento", "Como as features derivadas se distribuem", fig("02_1",
          "atraso médio das parcelas, duração média dos contratos anteriores e crédito/renda (escala log)") +
          fig("02_3", "% de nulos e % do valor mais frequente por feature, ordenado", h=60),
          lead="Caudas longas e muitos zeros: árvores lidam bem com isso sem transformar as variáveis.")

    # 9b features novas e ablação (2ª versão do modelo)
    ab = ablacao.assign(auc_cv_media=ablacao.auc_cv_media.map(lambda x: br(x, 4)),
                        auc_validacao=ablacao.auc_validacao.map(lambda x: br(x, 4)),
                        folds_melhores=ablacao.folds_melhores.map(lambda x: "–" if pd.isna(x) else f"{int(x)}/5"))
    ab = ab[["grupo", "n_features", "auc_cv_media", "auc_validacao", "folds_melhores", "decisao"]]
    ab.columns = ["Grupo", "Features", "AUC CV (5 folds)", "AUC validação", "Folds melhores", "Decisão"]
    slide("2 · Features e tratamento", "Features novas: cada grupo testado antes de entrar", cols(
        "<ul><li><b>anteriores</b>: taxa de juros implícita, recebido ÷ pedido, últimos 3 e 5 pedidos, categorias do último pedido.</li>"
        "<li><b>parcelas</b>: atraso nas parcelas dos últimos 90/180/365 dias, parcela atual ÷ maior parcela já cobrada.</li>"
        "<li><b>bureau</b>: crédito ativo mais recente, dívida ÷ crédito dos ativos, créditos do último ano.</li>"
        "<li><b>dia0</b>: crédito ÷ preço do bem, combinações dos scores externos.</li>"
        "<li><b>vizinhos</b>: inadimplência dos 500 clientes mais parecidos em scores e prazo (out-of-fold).</li></ul>" +
        formula("grupo fica se AUC<sub>com</sub> &gt; AUC<sub>sem</sub> em ≥ 4 de 5 folds do treino",
                "Ablação gulosa, na ordem da tabela, com os parâmetros do baseline. A validação é só registro: a escolha "
                "não olha para ela. Limite: depende da ordem dos grupos."),
        tabela(ab) + fig("04_1", "AUC acumulado por grupo", h=50) +
        "<p class='nota'><b>dia0</b> não acrescenta nada (a árvore já combina as colunas originais) e <b>vizinhos</b> "
        "piora em todos os folds: o “perfil” é uma versão mais ruidosa dos próprios scores. Os dois saem.</p>"),
        lead="Inspiradas na solução vencedora do Home Credit no Kaggle: janelas recentes, último pedido e razões de negócio.")

    # 10 split
    dv = divisao.assign(linhas=divisao.linhas.map(lambda x: br(x, 0)), pct_base=divisao.pct_base.map(pct),
                        inadimplentes=divisao.inadimplentes.map(lambda x: br(x, 0)), taxa_alvo=divisao.taxa_alvo.map(lambda x: pct(x, 2)),
                        pct_M=divisao.pct_M.map(pct), pct_F=divisao.pct_F.map(pct))
    dv.columns = ["Parte", "Clientes", "% base", "Inadimplentes", "Taxa", "% M", "% F"]
    slide("3 · Split e período", "Treino, validação e teste: cada um com um papel", cols(
        tabela(dv) +
        formula("P(y = 1 | parte) = P(y = 1) = 8,07% &nbsp;&nbsp;(estratificação, semente 42)",
                "A proporção de maus é a mesma nas 3 partes, então diferenças de métrica vêm do modelo, não do sorteio."),
        "<ul><li><b>Treino (70%)</b>: ajusta as árvores.</li>"
        "<li><b>Validação (15%)</b>: early stopping, escolha do Optuna e cortes da política.</li>"
        "<li><b>Teste (15%)</b>: lido só no fim, <b>uma vez por versão do modelo</b>. Se o arquivo de métricas já existe, o pipeline só confere.</li></ul>"
        "<p><b>Período:</b> a base é um retrato de pedidos sem data absoluta; o recorte temporal é feito por cliente, "
        "mantendo só o histórico anterior ao dia 0 (slide 4). Não há validação fora do tempo: limitação registrada no fim.</p>"),
        lead="Separar antes de qualquer escolha evita que o modelo seja avaliado nos dados que o moldaram.")

    # 11 métricas
    slide("Métricas", "Como ler cada métrica", cols(
        formula("AUC = P( PD<sub>mau</sub> &gt; PD<sub>bom</sub> )", "Sorteie um mau e um bom: chance de o modelo dar PD maior ao mau. 0,5 = moeda; 1 = perfeito.") +
        formula("Gini = 2 · AUC − 1", "A mesma AUC em escala 0–1 a partir do acaso; padrão no mercado de crédito.") +
        formula("KS = max<sub>s</sub> | F<sub>mau</sub>(s) − F<sub>bom</sub>(s) |", "Maior distância entre as distribuições acumuladas de PD de maus e de bons: o quanto as duas populações se separam.") +
        formula("Precisão = TP / (TP + FP) &nbsp;·&nbsp; Recall = TP / (TP + FN) &nbsp;→&nbsp; PR-AUC", "Área sob precisão × recall. Foca nos maus (classe rara); o acaso vale a taxa base, 0,081."),
        formula("Brier = (1/n) Σ (p<sub>i</sub> − y<sub>i</sub>)²", "Erro quadrático da probabilidade: mede ordenação e calibração juntas. Menor é melhor.") +
        formula("LogLoss = −(1/n) Σ [ y ln p + (1 − y) ln(1 − p) ]", "Pune forte a confiança errada. É a função que o LightGBM minimiza.") +
        formula("calibração: mean(PD) ≈ mean(y)", "Se a PD diz 5%, cerca de 5% devem ficar inadimplentes. Essencial para usar a PD como preço/limite.") +
        formula("gap = AUC<sub>treino</sub> − AUC<sub>validação</sub>", "Quanto o modelo “decorou” o treino. Gap alto = overfitting.")),
        lead="Com 8% de maus, acurácia engana. Usa-se ordenação (AUC, Gini, KS, PR-AUC) e qualidade da probabilidade (Brier, LogLoss).")

    # 12 baseline
    b = m4[m4.modelo.isin(["referencia", "baseline"])].copy()
    b["modelo"] = b.modelo.map({"referencia": "referência (melhor score externo sozinho)", "baseline": "LightGBM padrão"})
    b = b[["modelo", "parte", "auc", "ks", "pr_auc"]].assign(**{c: b[c].map(br) for c in ["auc", "ks", "pr_auc"]})
    b.columns = ["Modelo", "Parte", "AUC", "KS", "PR-AUC"]
    slide("4 · Modelo: baseline", "Baseline: LightGBM com parâmetros padrão", cols(
        formula("F<sub>m</sub>(x) = F<sub>m−1</sub>(x) + η · h<sub>m</sub>(x) &nbsp;&nbsp;·&nbsp;&nbsp; PD = σ(F) = 1 / (1 + e<sup>−F</sup>)",
                "Gradient boosting: cada árvore h<sub>m</sub> corrige o erro das anteriores, com passo η (learning rate). "
                "A soma vira probabilidade pela sigmoide.") +
        formula("min Σ LogLoss(y<sub>i</sub>, p<sub>i</sub>) + λ<sub>1</sub>‖w‖<sub>1</sub> + ½ λ<sub>2</sub>‖w‖²<sub>2</sub>",
                "λ<sub>1</sub> e λ<sub>2</sub> encolhem os pesos das folhas: freio contra overfitting (o baseline usa 0).") +
        tabela(b) +
        f"<p class='nota'>Early stopping na AUC da validação (200 rodadas sem melhora) parou em {int(m4.set_index('modelo').loc['baseline', 'best_iteration'].iloc[0])} árvores. "
        f"Gap treino × validação: <b>{br(m5i.loc[('baseline', 'treino'), 'gap'])}</b>.</p>",
        fig("04_3", "AUC por iteração: o treino sobe sem parar, a validação estabiliza", h=68) +
        fig("04_2", "ROC e KS na validação", h=42)),
        lead="Um ponto de partida honesto: qualquer melhoria depois precisa superar este número.")

    # 13 SHAP / importância baseline
    slide("4 · Modelo: baseline", "O que o baseline aprendeu: importância e SHAP", cols(
        fig("04_5", "Top 30 features por gain e por |SHAP| médio (validação)"),
        formula("logit(PD<sub>i</sub>) = φ<sub>0</sub> + Σ<sub>j</sub> φ<sub>ij</sub> &nbsp;&nbsp;·&nbsp;&nbsp; importância<sub>j</sub> = mean<sub>i</sub> |φ<sub>ij</sub>|",
                "SHAP reparte a previsão de cada cliente entre as features, de forma aditiva. A média do valor absoluto diz quanto cada uma move a PD.") +
        fig("04_4", "PD média × taxa real por decil e lift", h=48) +
        fig("04_6", "Dependência SHAP: quanto maior o score externo, menor a PD", h=30), w="1fr 1.1fr"),
        lead="Os três scores externos dominam, seguidos de tipo de organização e da derivada anuidade/crédito.")

    # 14 optuna
    esp = pd.DataFrame([
        ("num_leaves", "16 – 256 (log)", "tamanho de cada árvore"), ("min_child_samples", "50 – 1000 (log)", "mínimo de clientes por folha"),
        ("feature_fraction", "0,3 – 0,9", "fração de features por árvore"), ("bagging_fraction", "0,6 – 1,0", "fração de linhas por árvore"),
        ("lambda_l1", "0,001 – 10 (log)", "regularização L1"), ("lambda_l2", "0,001 – 100 (log)", "regularização L2"),
        ("cat_smooth", "1 – 100 (log)", "suaviza categorias pequenas"), ("min_data_per_group", "50 – 500 (log)", "mínimo por grupo de categorias")],
        columns=["Hiperparâmetro", "Intervalo", "Controla"])
    esp["Escolhido"] = [str(int(esc[p])) if p in ("num_leaves", "min_child_samples", "min_data_per_group") else br(esc[p], 3)
                        for p in esp["Hiperparâmetro"]]
    slide("5 · Modelo: Optuna", f"Tuning: {config.N_TENTATIVAS} tentativas com Optuna (TPE)", cols(
        tabela(esp) +
        formula("próximo x = argmax l(x) / g(x)",
                "TPE: l(x) é a densidade dos hiperparâmetros das melhores tentativas, g(x) a das piores. "
                "Sorteia onde a razão é alta: busca guiada, não aleatória."),
        fig("05_1", "AUC de validação por tentativa e melhor até ali") +
        fig("05_2", "Importância dos hiperparâmetros (fANOVA)", h=55)),
        lead="Busca com learning rate 0,05; o modelo final é retreinado com 0,02 (passos menores, mais árvores, mais estável).")

    # 15 regra de escolha
    slide("5 · Modelo: Optuna", "Escolha: entre as melhores, a que menos decorou", cols(
        formula(f"candidatas = {{ t : AUC<sub>val</sub>(t) &gt; AUC<sub>max</sub> − {br(config.RUIDO_AUC)} }} &nbsp;⇒&nbsp; escolhida = argmin gap(t)",
                "Diferenças de AUC abaixo de 0,002 são ruído de amostra. Entre as empatadas, a de menor gap treino × validação "
                "tende a generalizar melhor.") +
        f"<p>Escolhida a tentativa <b>{int(esc.numero)}</b>: AUC validação {br(esc.auc_validacao, 4)}, "
        f"gap <b>{br(esc.gap)}</b> (o baseline tinha {br(m5i.loc[('baseline', 'treino'), 'gap'])}). "
        f"Folhas pequenas ({int(esc.num_leaves)}), mínimo alto de clientes por folha ({int(esc.min_child_samples)}) e só "
        f"{pct(esc.feature_fraction, 0)} das features por árvore: um modelo mais conservador.</p>",
        fig("05_3", "Cada ponto é uma tentativa: a estrela é a escolhida, à direita do limite do ruído")),
        lead="Pegar só a maior AUC de validação é sobreajustar à validação. A regra prefere robustez.")

    # 16 monotonia
    slide("5 · Modelo: Optuna", "Restrição monotônica nos scores externos", cols(
        formula("x<sub>1</sub> ≤ x<sub>2</sub> &nbsp;⇒&nbsp; PD(x<sub>1</sub>) ≥ PD(x<sub>2</sub>) &nbsp;&nbsp; para score_externo_1, 2, 3",
                "Garante que um score externo melhor nunca aumenta a PD: regra que um analista ou regulador espera e "
                "consegue auditar.") +
        formula(f"adota se AUC<sub>final</sub> − AUC<sub>monótono</sub> &lt; {br(config.RUIDO_AUC)}",
                f"Validação: {br(m5i.loc[('final', 'validacao'), 'auc'], 4)} sem restrição × "
                f"{br(m5i.loc[('final_monotono', 'validacao'), 'auc'], 4)} com restrição. Custo dentro do ruído → adotado."),
        fig("04_6", "Sem restrição, a curva SHAP dos scores tem pequenos “dentes”; a restrição os remove") +
        fig("05_5", "AUC por iteração do modelo adotado (lr 0,02)", h=55)),
        lead="Interpretabilidade de graça: mesma AUC, comportamento previsível.")

    # 17 baseline → final
    comp = []
    for n, c, d in linhas + [("LogLoss", "logloss", 4)]:
        bv, bt, fvv, ftt = m5i.loc[("baseline", "validacao"), c], base_t[c], m5i.loc[("final_monotono", "validacao"), c], fin_t[c]
        comp.append({"Métrica": n, "Baseline val.": br(bv, d), "Final val.": br(fvv, d),
                     "Baseline teste": br(bt, d), "Final teste": f"<b>{br(ftt, d)}</b>", "Δ teste": ("+" if ftt >= bt else "") + br(ftt - bt, d)})
    comp.append({"Métrica": "Gap treino×val.", "Baseline val.": br(m5i.loc[("baseline", "treino"), "gap"]),
                 "Final val.": br(m5i.loc[("final_monotono", "treino"), "gap"]), "Baseline teste": "–", "Final teste": "–",
                 "Δ teste": br(m5i.loc[("final_monotono", "treino"), "gap"] - m5i.loc[("baseline", "treino"), "gap"])})
    slide("5 · Modelo: baseline → Optuna", "O que o tuning melhorou", cols(
        tabela(pd.DataFrame(comp)) +
        "<p>Todas as métricas melhoram no teste, que só foi lido depois de todas as escolhas. O maior ganho é em "
        f"<b>robustez</b>: o gap cai de {br(m5i.loc[('baseline', 'treino'), 'gap'])} para "
        f"{br(m5i.loc[('final_monotono', 'treino'), 'gap'])} ({queda_gap}). Os ganhos de AUC são modestos, o esperado quando o "
        "baseline já é um GBM forte.</p>",
        fig("05_4", "AUC treino/validação e gap por modelo") +
        fig("07_1", "ROC no teste (baseline × final) e KS do final", h=58)),
        lead="Mesmas features, mesmo split: a diferença vem só dos hiperparâmetros, do learning rate e da monotonia.")

    # 18 importância final
    top = imp5.head(15).merge(feats[["coluna", "derivada", "origem"]], left_on="feature", right_on="coluna")
    top = top.assign(tipo=top.derivada.map({True: "<b>derivada</b>", False: "original"}),
                     gain=(top.gain / imp5.gain.sum()).map(pct), shap_medio=top.shap_medio.map(br))
    top = top[["posicao", "feature", "tipo", "origem", "gain", "shap_medio"]]
    top.columns = ["#", "Feature", "Tipo", "Origem", "% gain", "|SHAP| médio"]
    n_der_top = int(imp5.head(20).merge(feats, left_on="feature", right_on="coluna").derivada.sum())
    slide("5 · Modelo final", "Features mais importantes do modelo final", cols(
        tabela(top),
        fig("05_6", "|SHAP| médio das 20 maiores em gain") +
        f"<p class='nota'>{n_der_top} das 20 mais importantes são <b>derivadas</b>: anuidade/crédito (prazo implícito), "
        "dívida/crédito no bureau, uso do cartão e, entre as novas, a categoria do último pedido, recebido ÷ pedido, "
        "parcela atual ÷ maior parcela e a taxa de juros implícita. A engenharia de features entrega sinal que as "
        "colunas originais não tinham.</p>", w="1.15fr 1fr"),
        lead="Scores externos lideram; logo depois vêm prazo, emprego, idade e o comportamento no histórico.")

    # 19 avaliação final + justiça
    gf = grupos[grupos.modelo == "final"]
    hom = gf[(gf.coluna == "genero") & (gf.grupo == "M")].iloc[0]
    g = gf.copy()
    g = g.assign(n=g.n.map(lambda x: br(x, 0)), auc=g.auc.map(br), pd_media=g.pd_media.map(pct), taxa_real=g.taxa_real.map(pct))
    g = g[["coluna", "grupo", "n", "auc", "pd_media", "taxa_real"]]
    g.columns = ["Variável", "Grupo", "n", "AUC", "PD média", "Taxa real"]
    slide("Avaliação final", "Teste: calibração e comportamento entre grupos", cols(
        fig("07_2", "Calibração por decil no teste: PD média acompanha a taxa real") +
        fig("05_7", "Decis: validação × teste quase idênticos", h=48),
        tabela(g) + f"<p class='nota'>AUC entre {br(gf.auc.min(), 2)} e {br(gf.auc.max(), 2)} em todos os grupos: o modelo "
        f"ordena bem em todos. Os homens têm taxa real maior que a PD média ({pct(hom.taxa_real)} × {pct(hom.pd_media)}): "
        "subestimação leve a monitorar.</p>"),
        lead="Gênero e estado civil não entram no modelo; são usados só para esta checagem.")

    # 20 score PDO
    slide("6 · Política de crédito", "Da PD ao score: escala PDO", cols(
        formula("odds = (1 − PD) / PD", "Chance de ser bom: quantos bons para cada mau.") +
        formula(f"score = {config.SCORE_BASE} + ({config.PDO} / ln 2) · ln( odds / {config.ODDS_BASE} )",
                f"Âncora: {config.ODDS_BASE} bons para 1 mau (PD ≈ 1,96%) vale {config.SCORE_BASE} pontos. "
                f"<b>+{config.PDO} pontos dobram a chance de ser bom</b> (PDO = points to double the odds).") +
        formula("score(PD) é estritamente decrescente", "Transformação monotônica: não muda AUC, KS nem a ordem dos clientes; só "
                "deixa o número legível e comparável ao padrão do mercado.") +
        "<p>Exemplos: PD 3% → 587 · PD 6% → 567 · PD 12% → 545 · PD 25% → 519.</p>",
        fig("06_1", "Score × PD: cai rápido nas PDs baixas e devagar nas altas (linhas = cortes das faixas)")),
        lead="O score não acrescenta informação: ele traduz a PD numa escala que o negócio usa.")

    # 21 faixas
    def fmt(f):
        f = f.copy()
        f["PD"] = [f"{pct(a, 0)} – {pct(b, 0)}" for a, b in zip(f.pd_min, f.pd_max)]
        f["Score"] = [f"&lt; {round(b)}" if a == float("-inf") else f"≥ {round(a)}" if b == float("inf") else f"<span style=\"white-space:nowrap\">{round(a)}–{round(b)}</span>"
                      for a, b in zip(f.score_min, f.score_max)]
        return f
    a, b = fmt(fv), fmt(ft)
    tb = pd.DataFrame({"Faixa": a.faixa, "PD": a.PD, "Score": a.Score, "% clientes (val)": a.pct_clientes.map(pct),
                       "Inad. val": a.taxa_real.map(pct), "Inad. teste": b.taxa_real.map(pct),
                       "% maus (teste)": b.pct_maus.map(pct), "Dentro da faixa?": b.taxa_no_intervalo.map({True: "sim", False: "não"}),
                       "Decisão": a.decisao})
    slide("6 · Política de crédito", "Cinco faixas de risco e a decisão de cada uma", cols(
        tabela(tb) +
        formula("faixa = A se PD ≤ 3% · B ≤ 6% · C ≤ 12% · D ≤ 25% · E acima",
                "Cortes fixados <b>de antemão</b> em PD (dobrando a cada faixa), não otimizados. Score de corte = score(PD de corte).") +
        formula("checagem: pd_min ≤ taxa_real ≤ pd_max em cada faixa",
                "A taxa real de cada faixa cai dentro do próprio intervalo de PD, na validação e no teste: as faixas são confiáveis."),
        fig("06_2", "PD × taxa real por faixa e onde ficam clientes e inadimplentes (validação)") +
        "<p class='nota'>A e B: aprovar. C: análise manual (risco perto da média da base). D e E: recusar.</p>",
        w="1.25fr 1fr"),
        lead="Os cortes são definidos na validação; o teste apenas confirma.")

    # 22 curva de aprovação
    cv = curva[curva.pct_aprovados.round(2).isin([0.2, 0.4, 0.6, 0.8, 1.0])]
    cv = cv.assign(pct_aprovados=cv.pct_aprovados.map(lambda x: pct(x, 0)), pd_corte=cv.pd_corte.map(pct),
                   score_corte=cv.score_corte.map(lambda x: int(round(x))), taxa_maus_aprovados=cv.taxa_maus_aprovados.map(pct),
                   pct_maus_recusados=cv.pct_maus_recusados.map(pct))
    cv.columns = ["% aprovados", "PD de corte", "Score de corte", "Inad. entre aprovados", "% dos maus recusados"]
    slide("6 · Política de crédito", "Trade-off: quanto aprovar e quanto risco aceitar", cols(
        formula("aprovação(c) = P(PD ≤ c) &nbsp;·&nbsp; inad.<sub>aprov</sub>(c) = P(y = 1 | PD ≤ c) &nbsp;·&nbsp; maus recusados(c) = P(PD &gt; c | y = 1)",
                "Aprovando em ordem de menor PD, cada corte c define um ponto da curva. O negócio escolhe o ponto "
                "pelo apetite de risco.") + tabela(cv) +
        f"<p>Política A+B ≈ 60% de aprovação com {pct(taxa_ab)} de inadimplência, contra {pct(taxa, 2)} aprovando todos.</p>",
        fig("06_3", "Curva de aprovação (validação): ponto vermelho = política A+B") +
        fig("07_5", f"Teste: recusar C (aprova {pct(ft.pct_clientes[:2].sum(), 0)}) × aprovar C "
                    f"(aprova {pct(ft.pct_clientes[:3].sum(), 0)})", h=52)),
        lead="Mostra o custo de cada ponto percentual extra de aprovação.")

    # 22b 1ª × 2ª versão do modelo
    mt0, m50 = ler_main("05", "teste_metricas").set_index("modelo").loc["final"], ler_main("05", "metricas")
    cur0, ft0 = ler_main("06", "curva_aprovacao"), ler_main("06", "faixas_teste")
    val0 = m50[m50.adotado & (m50.parte == "validacao")].auc.iloc[0]
    val1 = m5[m5.adotado & (m5.parte == "validacao")].auc.iloc[0]
    def inad60(c):  # inadimplência dos aprovados no ponto de 60% de aprovação
        return c.loc[(c.pct_aprovados - 0.6).abs().idxmin(), "taxa_maus_aprovados"]
    de = lambda f: f[f.faixa.isin(["D", "E"])].pct_maus.sum()  # % dos maus em D+E
    vv = pd.DataFrame([("Features", "114", str(n_feat)), ("AUC validação", br(val0, 4), br(val1, 4)),
                       *[(n, br(mt0[c], d), br(fin_t[c], d)) for n, c, d in linhas[:3] + [linhas[4]]],
                       ("Inad. dos aprovados a 60% de aprovação", pct(inad60(cur0), 2), pct(inad60(curva), 2)),
                       ("% dos maus em D+E", pct(de(ft0)), pct(de(ft)))],
                      columns=["Teste (modelo final)", "1ª versão (main)", "2ª versão"])
    vv["2ª versão"] = "<b>" + vv["2ª versão"] + "</b>"
    slide("Avaliação final", "1ª × 2ª versão: o que as features novas trouxeram", cols(
        tabela(vv),
        "<p>A 2ª versão acrescenta os grupos <b>anteriores</b>, <b>parcelas</b> e <b>bureau</b> (slide 10) e repete o "
        "tuning. O ganho é pequeno e consistente: AUC, KS e Brier melhoram no teste, a validação sobe "
        f"{br(val1 - val0, 4)} (acima do ruído de {br(config.RUIDO_AUC)}) e a política aprova os mesmos ~60% com um pouco "
        "menos de inadimplência.</p>"
        "<p><b>Segunda leitura do teste.</b> O teste já tinha sido lido na 1ª versão. Na 2ª, todas as escolhas foram "
        "feitas antes em treino e validação, sem meta para o teste; mesmo assim ele deixou de ser totalmente inédito, "
        "e isso fica registrado.</p>"),
        lead="Mesmo split, mesma semente: a diferença vem só das features novas e do novo tuning.")

    # 23 conclusão
    slide("Conclusão", "O que funcionou, limites e próximos passos", cols(
        "<h3>O que funcionou</h3><ul>"
        f"<li>Pipeline sem vazamento, reproduzível (semente 42, testes com pytest) e teste lido só depois das escolhas.</li>"
        f"<li>AUC {br(fin_t.auc)} · Gini {br(fin_t.gini)} · KS {br(fin_t.ks)} no teste, calibrado sem ajuste.</li>"
        f"<li>Tuning focado em robustez: gap {queda_gap} com AUC maior.</li>"
        f"<li>{n_der} features derivadas, várias entre as mais importantes; grupos novos só entram se passam na ablação.</li>"
        "<li>Política simples e auditável: 5 faixas com taxa real dentro do intervalo de PD.</li></ul>",
        "<h3>Limites</h3><ul><li>Dados públicos do Kaggle, sem data absoluta: não há validação fora do tempo.</li>"
        "<li>Sem <i>reject inference</i>: só se observa quem já foi aprovado no passado.</li>"
        "<li>Leve subestimação da PD para homens.</li>"
        "<li>O teste foi lido duas vezes (uma por versão do modelo).</li></ul>"
        "<h3>Próximos passos</h3><ul><li>Validação temporal e monitoramento de estabilidade (PSI).</li>"
        "<li>Política com custo/lucro por faixa, em vez de cortes fixos.</li>"
        "<li>Calibração por grupo, se o desvio persistir.</li></ul>"),
        lead="Código e relatórios: github.com/ASFischer/credit-risk-tcc")


CSS = """
@page { size: 338mm 190mm; margin: 0 }
* { box-sizing: border-box }
body { margin: 0; font-family: "Segoe UI", Arial, sans-serif; color: #1d2330; font-size: 10.5pt }
section { width: 338mm; height: 190mm; padding: 11mm 14mm 9mm; page-break-after: always; position: relative; overflow: hidden }
.tag { color: #1f5fa8; font-size: 8.5pt; font-weight: 600; text-transform: uppercase; letter-spacing: .06em }
h1 { font-size: 19pt; margin: 1mm 0 1mm; color: #0f2747 }
h3 { font-size: 11pt; margin: 0 0 2mm; color: #0f2747 }
.lead { color: #4a5568; margin: 0 0 4mm; font-size: 10.5pt; border-left: 3px solid #1f5fa8; padding-left: 3mm }
.cols { display: grid; gap: 7mm; align-items: start }
figure { margin: 0 0 2mm; text-align: center }
img { max-width: 100%; max-height: 120mm }
figcaption { font-size: 8pt; color: #6b7280 }
.t { border-collapse: collapse; width: 100%; font-size: 8.5pt; margin-bottom: 2mm }
.t th { background: #0f2747; color: #fff; text-align: left; padding: 1.2mm 2mm; font-weight: 600 }
.t td { padding: 1mm 2mm; border-bottom: 1px solid #e3e7ee; vertical-align: top }
.t tr:nth-child(even) td { background: #f6f8fb }
.f { background: #f2f6fc; border-left: 3px solid #1f5fa8; padding: 2mm 3mm; margin: 0 0 2.5mm; break-inside: avoid }
.fx { font-family: "Cambria Math", Cambria, "Times New Roman", serif; font-size: 11.5pt; color: #0f2747 }
.fi { font-size: 8.8pt; color: #374151; margin-top: 1mm }
.nota { font-size: 9pt; color: #374151 }
code { font-family: Consolas, monospace; font-size: 8.5pt; background: #eef1f5; padding: 0 1mm }
ul { margin: 0 0 3mm; padding-left: 5mm } li { margin-bottom: 1.2mm }
p { margin: 0 0 2.5mm }
.pg { position: absolute; bottom: 5mm; right: 14mm; font-size: 8pt; color: #9aa3b2 }
.capa { background: #0f2747; color: #fff; display: flex; align-items: center }
.capa .tag { color: #9cc3f0 } .capa .lead { color: #dbe6f5; border-color: #9cc3f0; font-size: 13pt; max-width: 230mm }
.big { font-size: 30pt; color: #fff; max-width: 250mm; margin: 4mm 0 6mm }
.meta { color: #b8c7dc; font-size: 10pt; margin-top: 10mm; line-height: 1.6 }
"""


if __name__ == "__main__":
    extrair_figuras()
    montar()
    html = AQUI / "apresentacao.html"
    html.write_text(f'<!DOCTYPE html><html lang="pt-br"><head><meta charset="utf-8"><title>Risco de crédito</title>'
                    f"<style>{CSS}</style></head><body>{''.join(SLIDES)}</body></html>", encoding="utf-8")
    pdf = AQUI / "apresentacao_modelo.pdf"
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf-no-header",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=120)
    assert pdf.exists() and pdf.stat().st_size > 100_000, "PDF não gerado"
    print(f"{len(SLIDES)} slides, {len(USADAS)} figuras -> {pdf}")
