"""Etapa 03: confere que o TF-IDF próprio e o da biblioteca dão a mesma matriz, no treino inteiro e em
cada fold (ajustado no treino do fold, aplicado na validação). Grava results/tfidf_verificacao.json."""

from bench import caminho, iniciar, params_tfidf

cfg = iniciar()

import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from bench import data, representations  # noqa: E402

log = logging.getLogger("03")

TOLERANCIA = 1e-10      # diferença absoluta máxima aceita entre as matrizes (só erro de arredondamento)


def comparar(docs_tr, docs_ap, params) -> dict:
    Xp_tr, Xp_ap, tp = representations.tfidf("propria", docs_tr, docs_ap, **params)
    Xb_tr, Xb_ap, tb = representations.tfidf("biblioteca", docs_tr, docs_ap, **params)
    mesma_forma = Xp_tr.shape == Xb_tr.shape and Xp_ap.shape == Xb_ap.shape
    r = {"n_termos_propria": Xp_tr.shape[1], "n_termos_biblioteca": Xb_tr.shape[1], "mesma_forma": mesma_forma,
         "tempo_propria": tp, "tempo_biblioteca": tb}
    if mesma_forma:
        r["dif_max_treino"] = float(abs(Xp_tr - Xb_tr).max())
        r["dif_max_aplicado"] = float(abs(Xp_ap - Xb_ap).max())
        # o vocabulário dos dois é ordenado alfabeticamente: mesma forma + mesmos valores = mesma matriz
        r["igual"] = r["dif_max_treino"] <= TOLERANCIA and r["dif_max_aplicado"] <= TOLERANCIA
    else:
        r["igual"] = False
    return r


def main():
    params = params_tfidf(cfg)
    proc, res = caminho(cfg, "processed"), caminho(cfg, "results")
    usuarios, postagens = data.carregar(proc, "treino")
    docs = data.documentos(postagens, usuarios["user_id"], cfg["dados"]["separador"])
    folds = data.carregar_folds(proc, usuarios["user_id"])

    saida = {"params": params, "casos": {}}
    casos = [("treino inteiro", np.arange(len(docs)), np.arange(len(docs)))]
    casos += [(f"fold {k}", tr, va) for k, (tr, va) in enumerate(folds)]
    for nome, tr, va in casos:
        r = comparar([docs[i] for i in tr], [docs[i] for i in va], params)
        saida["casos"][nome] = r
        log.info("%-15s %s  termos %d/%d  dif. máx. %s", nome, "ok" if r["igual"] else "DIFERENTE",
                 r["n_termos_propria"], r["n_termos_biblioteca"],
                 f"{max(r.get('dif_max_treino', np.inf), r.get('dif_max_aplicado', np.inf)):.1e}")

    with open(res / "tfidf_verificacao.json", "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)
    if not all(r["igual"] for r in saida["casos"].values()):
        sys.exit("TF-IDF próprio e da biblioteca diferem: ver results/tfidf_verificacao.json")


if __name__ == "__main__":
    main()
