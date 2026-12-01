"""Etapa 04: busca em grade com validação cruzada, para cada (representação, método, lado).
Grava uma linha por (configuração, fold) em results/busca/<representação>_<método>_<lado>.parquet e os
tempos do TF-IDF por fold em results/busca/tfidf_tempos.parquet.

Exemplos:
    python scripts/04_busca_em_grade.py
    python scripts/04_busca_em_grade.py --representacoes embeddings --metodos knn decision_tree
    python scripts/04_busca_em_grade.py --jobs 8

--jobs distribui os pares (configuração, fold) entre processos de 1 thread cada. O F1 não muda; os
tempos gravados aqui ficam ruidosos e servem só de referência (os da comparação vêm da etapa 05).
Memória: cada processo recebe uma cópia dos dados do fold (o NB densifica o TF-IDF).
"""

from bench import caminho, exigir, iniciar, params_tfidf, semente

cfg = iniciar()

import argparse  # noqa: E402
import logging  # noqa: E402

import pandas as pd  # noqa: E402

from bench import carregar_config, data, library, representations, search  # noqa: E402

log = logging.getLogger("04")
REPRESENTACOES = ["tfidf", "embeddings"]


def folds_tfidf(lado, docs, y, folds, params):
    dados, tempos = [], []
    for k, (tr, va) in enumerate(folds):
        X_tr, X_va, t = representations.tfidf(lado, [docs[i] for i in tr], [docs[i] for i in va], **params)
        dados.append((X_tr, y[tr], X_va, y[va]))
        tempos.append({"lado": lado, "fold": k, **t})
    return dados, tempos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--representacoes", nargs="+", default=REPRESENTACOES, choices=REPRESENTACOES)
    ap.add_argument("--metodos", nargs="+", default=library.METODOS, choices=library.METODOS)
    ap.add_argument("--lados", nargs="+", default=library.LADOS, choices=library.LADOS)
    ap.add_argument("--jobs", type=int, default=1, help="processos em paralelo na busca")
    args = ap.parse_args()

    grades = carregar_config("grades")
    proc, res = caminho(cfg, "processed"), caminho(cfg, "results")
    dir_busca = res / "busca"
    dir_busca.mkdir(exist_ok=True)
    usuarios, postagens = data.carregar(proc, "treino")
    y = usuarios["rotulo"].to_numpy()
    folds = data.carregar_folds(proc, usuarios["user_id"])
    sem = semente(cfg, "modelos")

    for rep in args.representacoes:
        # representação de cada lado, por fold; calculada uma vez e reaproveitada por todos os métodos
        por_lado = {}
        if rep == "tfidf":
            params = params_tfidf(cfg)
            docs = data.documentos(postagens, usuarios["user_id"], cfg["dados"]["separador"])
            tempos = []
            for lado in args.lados:
                try:
                    por_lado[lado], t = folds_tfidf(lado, docs, y, folds, params)
                    tempos += t
                except NotImplementedError as e:
                    log.warning("tfidf/%s: pendente (%s)", lado, e)
            if tempos:
                pd.DataFrame(tempos).to_parquet(dir_busca / "tfidf_tempos.parquet", index=False)
        else:
            X = representations.carregar_embeddings(proc, exigir(cfg, "embeddings.modelo"), "treino",
                                                    usuarios["user_id"])
            pad = cfg["embeddings"]["padronizar"]
            dados = []
            for tr, va in folds:        # padronização estimada só no treino de cada fold
                A, B = representations.padronizar(X[tr], X[va]) if pad else (X[tr], X[va])
                dados.append((A, y[tr], B, y[va]))
            por_lado = {lado: dados for lado in args.lados}     # a mesma matriz para os dois lados

        for metodo in args.metodos:
            g = grades[metodo]
            for lado, dados in por_lado.items():
                n_cfg = len(search.configuracoes(g["grade"]))
                log.info("%s / %s / %s: %d configurações × %d folds, %d processo(s)",
                         rep, metodo, lado, n_cfg, len(folds), args.jobs)
                try:
                    df = search.busca_em_grade(metodo, lado, g["grade"], g["fixos"] or {}, dados, sem,
                                               cfg["lote"], n_jobs=args.jobs, threads=cfg["tempo"]["threads"])
                except NotImplementedError as e:
                    log.warning("%s / %s / %s: pendente (%s)", rep, metodo, lado, e)
                    continue
                df.insert(0, "representacao", rep)
                df.to_parquet(dir_busca / f"{rep}_{metodo}_{lado}.parquet", index=False)
                cid, params_melhor, f1 = search.melhor_configuracao(df)
                log.info("  melhor: config %d %s, F1 médio %.4f", cid, params_melhor, f1)


if __name__ == "__main__":
    main()
