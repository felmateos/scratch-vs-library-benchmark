"""Etapa 06: testes estatísticos, tabelas e figuras, a partir das saídas das etapas 04 e 05.
Grava em results/analise/."""

from bench import caminho, exigir, iniciar, semente

cfg = iniciar()

import json  # noqa: E402
import logging  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bench import metrics, statistics  # noqa: E402

log = logging.getLogger("06")


def equivalencia(pred: pd.DataFrame, delta, nivel, n_boot, sem) -> pd.DataFrame:
    linhas = []
    for (rep, metodo), g in pred.groupby(["representacao", "metodo"]):
        lados = {la: d.sort_values("user_id") for la, d in g.groupby("lado")}
        if set(lados) != {"propria", "biblioteca"}:
            continue
        p, b = lados["propria"], lados["biblioteca"]
        if not np.array_equal(p["user_id"].to_numpy(), b["user_id"].to_numpy()):
            raise ValueError(f"{rep}/{metodo}: os dois lados não têm os mesmos usuários")
        y = p["y"].to_numpy()
        boot = statistics.bootstrap_pareado_f1(y, p["pred"].to_numpy(), b["pred"].to_numpy(), n_boot, sem)
        lo, hi = statistics.ic_percentil(boot["bootstrap"], nivel)
        tost = statistics.tost_bootstrap(boot["bootstrap"], delta)
        mc = statistics.mcnemar(y, p["pred"].to_numpy(), b["pred"].to_numpy())
        linha = {"representacao": rep, "metodo": metodo, "dif_f1": boot["diferenca"], "ic_inf": lo, "ic_sup": hi,
                 "p_tost": tost["p"], "mcnemar_p": mc["p"], "so_propria_acerta": mc["so_propria_acerta"],
                 "so_biblioteca_acerta": mc["so_biblioteca_acerta"], "concordancia": mc["concordancia"]}
        for lado, d in (("propria", p), ("biblioteca", b)):
            for k, v in metrics.todas(y, d["pred"].to_numpy(), d["proba_pos"].to_numpy()).items():
                linha[f"{k}_{lado}"] = v
        linhas.append(linha)
    df = pd.DataFrame(linhas)
    if not df.empty:
        df["p_tost_holm"] = statistics.holm(df["p_tost"])
        df["equivalente"] = df["p_tost_holm"] < cfg["avaliacao"]["alfa"]
        df["ic_dentro_de_delta"] = (df["ic_inf"] > -delta) & (df["ic_sup"] < delta)
    return df


def concordancia_cv(busca: pd.DataFrame) -> pd.DataFrame:
    """F1 das duas implementações em cada (configuração, fold) da busca em grade."""
    chave = ["representacao", "metodo", "config_id", "fold"]
    larga = busca.pivot_table(index=chave, columns="lado", values="f1").dropna()
    if larga.empty or not {"propria", "biblioteca"} <= set(larga.columns):
        return pd.DataFrame()
    larga["dif"] = larga["propria"] - larga["biblioteca"]
    return larga.groupby(["representacao", "metodo"]).agg(
        n_pares=("dif", "size"), dif_media=("dif", "mean"), dif_abs_max=("dif", lambda d: d.abs().max()),
        identicos=("dif", lambda d: float(np.mean(d.abs() < 1e-12))),
        correlacao=("dif", lambda d: larga.loc[d.index, "propria"].corr(larga.loc[d.index, "biblioteca"])),
    ).reset_index()


def razoes_tempo(tempos: pd.DataFrame, n_teste: int, nivel, n_boot, sem) -> pd.DataFrame:
    linhas = []
    for (rep, metodo, etapa), g in tempos.groupby(["representacao", "metodo", "etapa"]):
        lados = {la: d["segundos"].to_numpy() for la, d in g.groupby("lado")}
        if set(lados) != {"propria", "biblioteca"}:
            continue
        r = statistics.bootstrap_razao_tempos(lados["propria"], lados["biblioteca"], n_boot, sem, nivel)
        linha = {"representacao": rep, "metodo": metodo, "etapa": etapa,
                 "mediana_propria": float(np.median(lados["propria"])),
                 "mediana_biblioteca": float(np.median(lados["biblioteca"])), **r}
        if etapa == "predict_proba":
            linha["por_usuario_propria"] = linha["mediana_propria"] / n_teste
            linha["por_usuario_biblioteca"] = linha["mediana_biblioteca"] / n_teste
        if "n_iter" in g:
            for lado in ("propria", "biblioteca"):
                v = g.loc[g["lado"] == lado, "n_iter"].dropna()
                linha[f"n_iter_{lado}"] = int(v.iloc[0]) if len(v) else None
        linhas.append(linha)
    return pd.DataFrame(linhas)


def figura_equivalencia(eq: pd.DataFrame, delta, arq):
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(eq) + 1.5))
    rotulos = [f"{m} ({r})" for r, m in zip(eq["representacao"], eq["metodo"])]
    yy = np.arange(len(eq))
    ax.errorbar(eq["dif_f1"], yy, xerr=[eq["dif_f1"] - eq["ic_inf"], eq["ic_sup"] - eq["dif_f1"]],
                fmt="o", color="black", capsize=3)
    ax.axvspan(-delta, delta, color="tab:green", alpha=0.15, label=f"±δ = {delta}")
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks(yy, rotulos)
    ax.set_xlabel("diferença de F1 (própria − biblioteca), IC por bootstrap pareado")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(arq, dpi=150)
    plt.close(fig)


def figura_tempos(rz: pd.DataFrame, arq):
    rz = rz[rz["etapa"].isin(["fit", "predict_proba", "tfidf_fit", "tfidf_transform"])]
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(rz) + 1.5))
    rotulos = [e.replace("tfidf_", "TF-IDF ") if m == "tfidf" else f"{m} ({r}) {e}"
               for r, m, e in zip(rz["representacao"], rz["metodo"], rz["etapa"])]
    yy = np.arange(len(rz))
    ax.errorbar(rz["razao"], yy, xerr=[rz["razao"] - rz["ic_inf"], rz["ic_sup"] - rz["razao"]],
                fmt="o", color="black", capsize=3)
    ax.axvline(1, color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(yy, rotulos)
    ax.set_xlabel("tempo próprio / tempo da biblioteca (escala log)")
    fig.tight_layout()
    fig.savefig(arq, dpi=150)
    plt.close(fig)


def main():
    a = cfg["avaliacao"]
    delta = exigir(cfg, "avaliacao.delta")
    res = caminho(cfg, "results")
    saida = res / "analise"
    saida.mkdir(exist_ok=True)
    sem = semente(cfg, "bootstrap")

    pred = pd.read_parquet(res / "final" / "predicoes.parquet")
    tempos = pd.read_parquet(res / "final" / "tempos.parquet")
    busca = pd.concat([pd.read_parquet(p) for p in sorted((res / "busca").glob("*_*_*.parquet"))
                       if p.stem != "tfidf_tempos"], ignore_index=True)

    eq = equivalencia(pred, delta, a["nivel_ic"], a["n_bootstrap"], sem)
    cv = concordancia_cv(busca)
    n_teste = pred["user_id"].nunique()
    rz = razoes_tempo(tempos, n_teste, a["nivel_ic"], a["n_bootstrap"], sem)

    eq.to_csv(saida / "equivalencia.csv", index=False)
    cv.to_csv(saida / "concordancia_cv.csv", index=False)
    rz.to_csv(saida / "tempos.csv", index=False)
    if not eq.empty:
        figura_equivalencia(eq, delta, saida / "equivalencia.png")
    if not rz.empty:
        figura_tempos(rz, saida / "tempos.png")
    with open(saida / "parametros.json", "w", encoding="utf-8") as f:
        json.dump({"delta": delta, **a}, f, indent=2)

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        for nome, df in (("Equivalência no teste", eq), ("Concordância na validação cruzada", cv),
                         ("Razão de tempos", rz)):
            log.info("%s\n%s", nome, df.to_string(index=False) if not df.empty else "(sem pares completos)")


if __name__ == "__main__":
    main()
