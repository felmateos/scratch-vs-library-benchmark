"""Etapa 05: única leitura do conjunto de teste oficial.

Para cada (representação, método, lado) com resultado na etapa 04: pega a melhor configuração DAQUELE
lado, retreina no treino inteiro e faz a inferência no teste. Tempos com aquecimento + R repetições.
Cada modelo é gravado em results/final/partes/ assim que termina; no fim (ou com --juntar), as partes
viram results/final/: predicoes.parquet, tempos.parquet, configs.json e ambiente.json.

Para caber em pouco tempo, dá para rodar um processo por (representação, método, lado) em paralelo e
juntar depois. Os tempos ficam mais ruidosos (processos disputam cache e memória):
    python scripts/05_avaliacao_final.py --representacoes tfidf --metodos mlp --lados propria
    python scripts/05_avaliacao_final.py --juntar
"""

from bench import caminho, exigir, iniciar, params_tfidf, semente

cfg = iniciar()

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench import carregar_config, data, library, metrics, representations, search  # noqa: E402
from bench.timing import ambiente, limitar_threads, medir  # noqa: E402

log = logging.getLogger("05")


def juntar(dir_final):
    partes = dir_final / "partes"
    pred = [pd.read_parquet(a) for a in sorted(partes.glob("*__predicoes.parquet"))]
    if not pred:
        raise SystemExit(f"nenhuma parte em {partes}")
    tempos = [pd.read_parquet(a) for a in sorted(partes.glob("*__tempos.parquet"))]
    # TF-IDF: cada processo do mesmo lado mediu o seu; fica uma medição por lado
    vistos = set()
    for a in sorted(partes.glob("tfidf_*__tfidf_tempos.parquet")):
        lado = a.name.split("__")[0].removeprefix("tfidf_")
        if lado not in vistos:
            vistos.add(lado)
            tempos.append(pd.read_parquet(a))
    configs = {}
    for a in sorted(partes.glob("*__config.json")):
        configs.update(json.loads(a.read_text(encoding="utf-8")))
    pd.concat(pred).to_parquet(dir_final / "predicoes.parquet", index=False)
    pd.concat(tempos).to_parquet(dir_final / "tempos.parquet", index=False)
    with open(dir_final / "configs.json", "w", encoding="utf-8") as f:
        json.dump(configs, f, indent=2, ensure_ascii=False)
    with open(dir_final / "ambiente.json", "w", encoding="utf-8") as f:
        json.dump(ambiente(), f, indent=2, ensure_ascii=False)
    log.info("juntadas %d partes em %s", len(pred), dir_final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--representacoes", nargs="+")
    ap.add_argument("--metodos", nargs="+")
    ap.add_argument("--lados", nargs="+")
    ap.add_argument("--repeticoes", type=int, help="sobrepõe tempo.repeticoes")
    ap.add_argument("--aquecimento", type=int, help="sobrepõe tempo.aquecimento")
    ap.add_argument("--juntar", action="store_true", help="só junta as partes já gravadas")
    args = ap.parse_args()

    grades = carregar_config("grades")
    proc, res = caminho(cfg, "processed"), caminho(cfg, "results")
    dir_final = res / "final"
    partes = dir_final / "partes"
    partes.mkdir(parents=True, exist_ok=True)
    if args.juntar:
        juntar(dir_final)
        return
    t = cfg["tempo"]
    R = t["repeticoes"] if args.repeticoes is None else args.repeticoes
    aquec = t["aquecimento"] if args.aquecimento is None else args.aquecimento
    sem, lote = semente(cfg, "modelos"), cfg["lote"]

    busca = {}
    for arq in sorted((res / "busca").glob("*_*_*.parquet")):
        if arq.stem == "tfidf_tempos":
            continue
        df = pd.read_parquet(arq)
        chave = (df["representacao"].iloc[0], df["metodo"].iloc[0], df["lado"].iloc[0])
        if ((args.representacoes and chave[0] not in args.representacoes)
                or (args.metodos and chave[1] not in args.metodos) or (args.lados and chave[2] not in args.lados)):
            continue
        busca[chave] = df
    if not busca:
        raise SystemExit("nenhum resultado da etapa 04 em results/busca/")

    usu_tr, post_tr = data.carregar(proc, "treino")
    usu_te, post_te = data.carregar(proc, "teste", permitir_teste=True)
    y_tr, y_te = usu_tr["rotulo"].to_numpy(), usu_te["rotulo"].to_numpy()
    log.info("teste: %d usuários", len(y_te))

    reps = sorted({r for r, _, _ in busca})
    matrizes = {}
    nome_metodos = "-".join(sorted({m for _, m, _ in busca}))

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
                t_tfidf = [{"representacao": "tfidf", "metodo": "tfidf", "lado": lado, "etapa": etapa,
                            "repeticao": i, "segundos": s}
                           for etapa, m in (("tfidf_fit", vec_fit), ("tfidf_transform", tr))
                           for i, s in enumerate(m["tempos"])]
                pd.DataFrame(t_tfidf).to_parquet(partes / f"tfidf_{lado}__{nome_metodos}__tfidf_tempos.parquet",
                                                 index=False)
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
            base = partes / f"{rep}_{metodo}_{lado}"
            pd.DataFrame([{"representacao": rep, "metodo": metodo, "lado": lado, "etapa": etapa,
                           "repeticao": i, "segundos": s, "n_iter": n_iter}
                          for etapa, m in (("fit", fit), ("predict_proba", inf))
                          for i, s in enumerate(m["tempos"])]).to_parquet(f"{base}__tempos.parquet", index=False)
            pd.DataFrame({"representacao": rep, "metodo": metodo, "lado": lado, "user_id": usu_te["user_id"],
                          "y": y_te, "pred": pred, "proba_pos": proba_pos}).to_parquet(
                f"{base}__predicoes.parquet", index=False)
            with open(f"{base}__config.json", "w", encoding="utf-8") as f:
                json.dump({f"{rep}/{metodo}/{lado}": {"config_id": cid, "params": params_modelo, "f1_cv": f1_cv,
                                                      "repeticoes": R, "aquecimento": aquec}},
                          f, indent=2, ensure_ascii=False)
            m = metrics.todas(y_te, pred, proba_pos)
            log.info("%s / %s / %s: F1 teste %.4f, fit %.3fs, proba %.3fs", rep, metodo, lado, m["f1"],
                     fit["mediana"], inf["mediana"])

    juntar(dir_final)


if __name__ == "__main__":
    main()
