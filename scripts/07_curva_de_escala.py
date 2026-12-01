"""Etapa 07 (opcional): tempos em frações do treino, com a melhor configuração de cada lado.

Usa o fold 0: treina numa fração estratificada do treino do fold e faz a inferência sempre na mesma
validação do fold (o teste oficial não é tocado). Mostra se a diferença de tempo entre os lados é um
fator constante ou de complexidade. Grava results/escala/escala.parquet e escala.png.
"""

from bench import caminho, exigir, iniciar, params_tfidf, semente

cfg = iniciar()

import logging  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from bench import carregar_config, data, library, representations, search  # noqa: E402
from bench.timing import limitar_threads, medir  # noqa: E402

log = logging.getLogger("07")


def main():
    grades = carregar_config("grades")
    t = cfg["tempo"]
    proc, res = caminho(cfg, "processed"), caminho(cfg, "results")
    saida = res / "escala"
    saida.mkdir(exist_ok=True)
    sem, lote = semente(cfg, "modelos"), cfg["lote"]

    usuarios, postagens = data.carregar(proc, "treino")
    y = usuarios["rotulo"].to_numpy()
    tr0, va0 = data.carregar_folds(proc, usuarios["user_id"])[0]

    busca = [pd.read_parquet(p) for p in sorted((res / "busca").glob("*_*_*.parquet")) if p.stem != "tfidf_tempos"]
    if not busca:
        raise SystemExit("nenhum resultado da etapa 04 em results/busca/")

    linhas = []
    for frac in t["fracoes_escala"]:
        if frac < 1:
            sub, _ = train_test_split(tr0, train_size=frac, stratify=y[tr0], random_state=semente(cfg, f"escala{frac}"))
            sub = np.sort(sub)
        else:
            sub = tr0
        matrizes = {}
        for df in busca:
            rep, metodo, lado = df["representacao"].iloc[0], df["metodo"].iloc[0], df["lado"].iloc[0]
            if (rep, lado) not in matrizes:
                if rep == "tfidf":
                    docs = data.documentos(postagens, usuarios["user_id"], cfg["dados"]["separador"])
                    X_tr, X_va, _ = representations.tfidf(lado, [docs[i] for i in sub], [docs[i] for i in va0],
                                                          **params_tfidf(cfg))
                else:
                    X = representations.carregar_embeddings(proc, exigir(cfg, "embeddings.modelo"), "treino",
                                                            usuarios["user_id"])
                    X_tr, X_va = X[sub], X[va0]
                    if cfg["embeddings"]["padronizar"]:
                        X_tr, X_va = representations.padronizar(X_tr, X_va)
                matrizes[(rep, lado)] = (X_tr, X_va)
            X_tr, X_va = matrizes[(rep, lado)]
            _, params_grid, _ = search.melhor_configuracao(df)
            params = {**(grades[metodo]["fixos"] or {}), **params_grid}
            with limitar_threads(t["threads"]):
                fit = medir(lambda: library.construir(metodo, lado, sem, lote, **params).fit(X_tr, y[sub]),
                            t["repeticoes"], t["aquecimento"])
                inf = medir(lambda: fit["resultado"].predict_proba(X_va), t["repeticoes"], t["aquecimento"])
            linhas.append({"representacao": rep, "metodo": metodo, "lado": lado, "fracao": frac, "n_treino": len(sub),
                           "fit": fit["mediana"], "predict_proba": inf["mediana"]})
            log.info("%.0f%% %s / %s / %s: fit %.3fs, proba %.3fs", 100 * frac, rep, metodo, lado,
                     fit["mediana"], inf["mediana"])

    df = pd.DataFrame(linhas)
    df.to_parquet(saida / "escala.parquet", index=False)

    grupos = list(df.groupby(["representacao", "metodo"]))
    fig, eixos = plt.subplots(len(grupos), 2, figsize=(9, 2.8 * len(grupos)), squeeze=False)
    for (chave, g), linha_eixos in zip(grupos, eixos):
        for ax, etapa in zip(linha_eixos, ["fit", "predict_proba"]):
            for lado, d in g.groupby("lado"):
                ax.plot(d["n_treino"], d[etapa], "o-", label=lado)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{chave[1]} ({chave[0]}): {etapa}", fontsize=9)
            ax.set_xlabel("usuários de treino")
            ax.set_ylabel("segundos")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(saida / "escala.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
