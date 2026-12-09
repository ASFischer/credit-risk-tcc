"""Pipeline da Etapa 1: converte os CSVs e salva os 6 CSVs de entendimento em reports/etapa_01/."""
import pandas as pd  # tabelas

from src import config, eda  # configurações e funções de análise
from src.dados import converter_tudo, ler_tabela  # leitura dos dados

config.REPORTS.mkdir(parents=True, exist_ok=True)  # cria reports/etapa_01 se não existir
converter_tudo().to_csv(config.REPORTS / "filtro.csv", index=False)  # CSV -> Parquet filtrado

resumos, unicidades, tempos, colunas = [], [], [], []  # acumuladores, uma tabela por vez
for nome, (_, chave) in config.TABELAS.items():  # percorre as 7 tabelas
    df = ler_tabela(nome)  # carrega só esta tabela
    resumos.append(eda.resumo(df, nome))  # tamanho e nulos
    unicidades.append(eda.unicidade(df, nome, chave))  # chave declarada é única?
    tempos += eda.periodos(df, nome)  # colunas de tempo
    colunas.append(eda.validar_colunas(df, nome))  # manter/descartar/discutir
    print(f"analisada: {nome}")  # acompanha no terminal
    del df  # libera memória

chaves = [eda.cobertura(ler_tabela(pai, [chave])[chave], ler_tabela(filho, [chave])[chave], pai, filho, chave)
          for pai, filho, chave in config.LIGACOES]  # lê só a coluna de chave de cada lado

pd.DataFrame(resumos).to_csv(config.REPORTS / "resumo.csv", index=False)  # salva as saídas
pd.DataFrame(unicidades).to_csv(config.REPORTS / "unicidade.csv", index=False)
pd.DataFrame(chaves).to_csv(config.REPORTS / "chaves.csv", index=False)
pd.DataFrame(tempos).to_csv(config.REPORTS / "periodos.csv", index=False)
pd.concat(colunas).to_csv(config.REPORTS / "colunas.csv", index=False)
print("pronto: reports/etapa_01/")  # fim
