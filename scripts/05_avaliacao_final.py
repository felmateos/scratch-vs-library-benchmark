"""Etapa 05: única leitura do conjunto de teste oficial.

Para cada (representação, método, lado) com resultado na etapa 04: pega a melhor configuração DAQUELE
lado, retreina no treino inteiro e faz a inferência no teste. Tempos com aquecimento + R repetições.
Grava em results/final/: predicoes.parquet, tempos.parquet, configs.json e ambiente.json.
"""

from bench import caminho, exigir, iniciar, params_tfidf, semente

cfg = iniciar()

import json  # noqa: E402
import logging  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench import carregar_config, data, library, metrics, representations, search  # noqa: E402
from bench.timing import ambiente, limitar_threads, medir  # noqa: E402

log = logging.getLogger("05")


def main():
    grades = carregar_config("grades")
    proc, res = caminho(cfg, "processed"), caminho(cfg, "results")
    dir_final = res / "final"
    dir_final.mkdir(exist_ok=True)
    t = cfg["tempo"]
    R, aquec, sem, lote = t["repeticoes"], t["aquecimento"], semente(cfg, "modelos"), cfg["lote"]

    busca = {}
    for arq in sorted((res / "busca").glob("*_*_*.parquet")):
        if arq.stem == "tfidf_tempos":
            continue
        df = pd.read_parquet(arq)
        busca[(df["representacao"].iloc[0], df["metodo"].iloc[0], df["lado"].iloc[0])] = df
    if not busca:
        raise SystemExit("nenhum resultado da etapa 04 em results/busca/")

    usu_tr, post_tr = data.carregar(proc, "treino")
    usu_te, post_te = data.carregar(proc, "teste", permitir_teste=True)
    y_tr, y_te = usu_tr["rotulo"].to_numpy(), usu_te["rotulo"].to_numpy()
    log.info("teste: %d usuários", len(y_te))

    reps = sorted({r for r, _, _ in busca})
    matrizes, tempos, predicoes, configs = {}, [], [], {}

    with limitar_threads(t["threads"]):
        # representações no treino inteiro → teste
        if "tfidf" in reps:
            params = params_tfidf(cfg)
            sep = cfg["dados"]["separador"]
            docs_tr = data.documentos(post_tr, usu_tr["user_id"], sep)
            docs_te = data.documentos(post_te, usu_te["user_id"], sep)
            for lado in {la for r, _, la in busca if r == "tfidf"}:
                vec_fit = medir(lambda: library.tfidf(lado, **params).fit(docs_tr), R, aquec)
                vec = vec_fit["resultado"]
                tr = medir(lambda: vec.transform(docs_te), R, aquec)
                matrizes[("tfidf", lado)] = (vec.transform(docs_tr), tr["resultado"])
                for etapa, m in (("tfidf_fit", vec_fit), ("tfidf_transform", tr)):
                    tempos += [{"representacao": "tfidf", "metodo": "tfidf", "lado": lado, "etapa": etapa,
                                "repeticao": i, "segundos": s} for i, s in enumerate(m["tempos"])]
        if "embeddings" in reps:
            modelo = exigir(cfg, "embeddings.modelo")
            e = cfg["embeddings"]
            X_tr = representations.carregar_embeddings(proc, modelo, "treino", usu_tr["user_id"])
            X_te = representations.gerar_embeddings(post_te, usu_te["user_id"], modelo, e["lote"],
                                                    e["dispositivo"], proc, "teste",
                                                    prompt_name=e["prompt_name"], threads=e["threads"])
            if e["padronizar"]:
                X_tr, X_te = representations.padronizar(X_tr, X_te)      # estimada só no treino
            for lado in library.LADOS:
                matrizes[("embeddings", lado)] = (X_tr, X_te)

        for (rep, metodo, lado), df in sorted(busca.items()):
            cid, params_grid, f1_cv = search.melhor_configuracao(df)
            params_modelo = {**(grades[metodo]["fixos"] or {}), **params_grid}
            configs[f"{rep}/{metodo}/{lado}"] = {"config_id": cid, "params": params_modelo, "f1_cv": f1_cv}
            X_tr, X_te = matrizes[(rep, lado)]

            fit = medir(lambda: library.construir(metodo, lado, sem, lote, **params_modelo).fit(X_tr, y_tr),
                        R, aquec)
            modelo_final = fit["resultado"]
            inf = medir(lambda: modelo_final.predict_proba(X_te), R, aquec)
            proba = inf["resultado"]
            pred = np.asarray(modelo_final.classes_)[np.argmax(proba, axis=1)]
            proba_pos = metrics.proba_positiva(modelo_final, proba)

            n_iter = getattr(modelo_final, "n_iter_", None)
            n_iter = int(np.max(n_iter)) if n_iter is not None else None
            for etapa, m in (("fit", fit), ("predict_proba", inf)):
                tempos += [{"representacao": rep, "metodo": metodo, "lado": lado, "etapa": etapa,
                            "repeticao": i, "segundos": s, "n_iter": n_iter} for i, s in enumerate(m["tempos"])]
            predicoes.append(pd.DataFrame({"representacao": rep, "metodo": metodo, "lado": lado,
                                           "user_id": usu_te["user_id"], "y": y_te, "pred": pred,
                                           "proba_pos": proba_pos}))
            m = metrics.todas(y_te, pred, proba_pos)
            log.info("%s / %s / %s: F1 teste %.4f, fit %.3fs, proba %.3fs", rep, metodo, lado, m["f1"],
                     fit["mediana"], inf["mediana"])

    pd.concat(predicoes).to_parquet(dir_final / "predicoes.parquet", index=False)
    pd.DataFrame(tempos).to_parquet(dir_final / "tempos.parquet", index=False)
    with open(dir_final / "configs.json", "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2, ensure_ascii=False)
    with open(dir_final / "ambiente.json", "w", encoding="utf-8") as f:
        json.dump(ambiente(), f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
