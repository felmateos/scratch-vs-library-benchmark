"""Etapa 00 (piloto): ajuda a escolher N e min_df pelo tempo da árvore.

Lê só o TREINO. Para cada par (N, min_df), no treino do fold 0 (o mesmo fold que a etapa 01 vai
gerar), mede o tamanho do vocabulário, o tempo do TF-IDF próprio e o `fit` das duas árvores na
configuração mais cara do grid (max_depth=None, min_samples_leaf=1). Com isso estima a busca em
grade da árvore própria no TF-IDF: tempo do fit × configurações × folds. É um teto, porque as
configurações rasas são mais rápidas.

Os pares vão do mais barato ao mais caro. Quando um fit da árvore própria passa de --limite segundos,
os pares mais pesados que ele (N maior ou igual e min_df menor ou igual) são pulados.
Grava results/piloto/piloto.csv. Nada é gravado em data/processed/.

Exemplo:
    python scripts/00_piloto_tempo.py --n 50 100 200 500 --min-df 50 20 10 5 --limite 600
"""

from bench import caminho, iniciar, semente

cfg = iniciar()

import argparse  # noqa: E402
import logging  # noqa: E402

import pandas as pd  # noqa: E402

from bench import carregar_config, data, library, representations, search  # noqa: E402
from bench.timing import cronometrar, limitar_threads  # noqa: E402

log = logging.getLogger("00")
CONFIG_MAIS_CARA = {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", nargs="+", type=int, default=[50, 100, 200, 500], help="valores de N")
    ap.add_argument("--min-df", nargs="+", type=int, default=[50, 20, 10, 5], help="valores de min_df")
    ap.add_argument("--limite", type=float, default=600, help="segundos por fit da árvore própria")
    args = ap.parse_args()

    grade_arvore = carregar_config("grades")["decision_tree"]["grade"]
    n_configs = len(search.configuracoes(grade_arvore))
    n_folds = cfg["validacao"]["n_folds"]
    sem = semente(cfg, "modelos")
    saida = caminho(cfg, "results") / "piloto"
    saida.mkdir(exist_ok=True)
    t = cfg["tfidf"]
    params_base = {"lowercase": t["lowercase"], "smooth_idf": t["smooth_idf"],
                   "sublinear_tf": t["sublinear_tf"], "norm": t["norm"]}

    # com seleção aleatória, cada N é lido à parte (o sorteio de N=50 não é o início do de N=200)
    ler = lambda n: data.ler_corpus_bruto(caminho(cfg, "raw"), n_max=n, divisoes=("treino",),  # noqa: E731
                                          selecao=cfg["dados"]["selecao"], semente=semente(cfg, "postagens"))
    postagens, usuarios = ler(max(args.n))
    usuarios = usuarios.sort_values("user_id").reset_index(drop=True)
    y = usuarios["rotulo"].to_numpy()
    # o mesmo fold 0 que a etapa 01 vai gravar (mesma ordem de usuários, mesma semente)
    tr, va = data.gerar_folds(y, n_folds, semente(cfg, "folds"))[0]
    log.info("fold 0: %d treino, %d validação", len(tr), len(va))

    linhas, estouros = [], []
    for n in sorted(args.n):
        if cfg["dados"]["selecao"] == "recentes":
            sel = data.selecionar_postagens(postagens, n)
        else:
            sel = postagens if n == max(args.n) else ler(n)[0]
        docs = data.documentos(sel, usuarios["user_id"], cfg["dados"]["separador"])
        docs_tr, docs_va = [docs[i] for i in tr], [docs[i] for i in va]
        for min_df in sorted(args.min_df, reverse=True):
            if any(n >= n0 and min_df <= m0 for n0, m0 in estouros):
                log.info("N=%d min_df=%d: pulado (mais pesado que um par que passou do limite)", n, min_df)
                continue
            params = {**params_base, "min_df": min_df}
            X_tr, X_va, tempo_tfidf = representations.tfidf("propria", docs_tr, docs_va, **params)
            linha = {"n": n, "min_df": min_df, "n_termos": X_tr.shape[1], "nnz_por_usuario": X_tr.nnz / X_tr.shape[0],
                     "tfidf_fit_transform": tempo_tfidf["fit_transform"]}
            with limitar_threads(cfg["tempo"]["threads"]):
                for lado in ("biblioteca", "propria"):
                    modelo = library.construir("decision_tree", lado, sem, cfg["lote"], **CONFIG_MAIS_CARA)
                    _, segundos = cronometrar(lambda: modelo.fit(X_tr, y[tr]))
                    linha[f"arvore_fit_{lado}"] = segundos
            linha["razao_arvore"] = linha["arvore_fit_propria"] / linha["arvore_fit_biblioteca"]
            linha["estimativa_busca_arvore_h"] = linha["arvore_fit_propria"] * n_configs * n_folds / 3600
            linhas.append(linha)
            log.info("N=%d min_df=%d: %d termos, TF-IDF %.1fs, árvore própria %.1fs (biblioteca %.2fs), "
                     "busca da árvore própria ≤ %.1f h", n, min_df, linha["n_termos"], linha["tfidf_fit_transform"],
                     linha["arvore_fit_propria"], linha["arvore_fit_biblioteca"], linha["estimativa_busca_arvore_h"])
            if linha["arvore_fit_propria"] > args.limite:
                estouros.append((n, min_df))

    df = pd.DataFrame(linhas)
    df.to_csv(saida / "piloto.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        log.info("Resumo (estimativa = teto da busca em grade da árvore própria no TF-IDF, %d configs × %d folds)\n%s",
                 n_configs, n_folds, df.to_string(index=False))


if __name__ == "__main__":
    main()
