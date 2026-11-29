"""Testes estatísticos: bootstrap pareado, TOST, McNemar, Holm e razão de tempos.

Equivalência de desempenho: diferença de F1 (própria − biblioteca) com IC por bootstrap pareado
sobre os usuários de teste. O par é equivalente se o IC de 90% couber em ±δ, o que corresponde ao
TOST a 5%: o p-valor do TOST por bootstrap é max(P(Δ ≤ −δ), P(Δ ≥ δ)) na distribuição bootstrap.
"""

import numpy as np
from scipy.stats import binomtest


def _f1_contagens(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0)


def bootstrap_pareado_f1(y, pred_a, pred_b, n_bootstrap: int, semente: int, lote: int = 500) -> dict:
    """Reamostra os usuários (com reposição) e recalcula o F1 dos dois lados NA MESMA amostra."""
    y, pred_a, pred_b = (np.asarray(v) == 1 for v in (y, pred_a, pred_b))
    n = len(y)
    ind = {lado: (p & y, p & ~y, ~p & y) for lado, p in (("a", pred_a), ("b", pred_b))}   # tp, fp, fn
    rng = np.random.default_rng(semente)
    difs = np.empty(n_bootstrap)
    for inicio in range(0, n_bootstrap, lote):
        fim = min(inicio + lote, n_bootstrap)
        idx = rng.integers(0, n, size=(fim - inicio, n))
        f1 = {lado: _f1_contagens(*(c[idx].sum(axis=1) for c in cs)) for lado, cs in ind.items()}
        difs[inicio:fim] = f1["a"] - f1["b"]
    observada = float(_f1_contagens(*(c.sum() for c in ind["a"])) - _f1_contagens(*(c.sum() for c in ind["b"])))
    return {"diferenca": observada, "bootstrap": difs}


def ic_percentil(amostras: np.ndarray, nivel: float) -> tuple[float, float]:
    cauda = (1 - nivel) / 2
    lo, hi = np.quantile(amostras, [cauda, 1 - cauda])
    return float(lo), float(hi)


def tost_bootstrap(difs: np.ndarray, delta: float) -> dict:
    """TOST sobre a distribuição bootstrap da diferença: H0 é |Δ| ≥ δ."""
    p_inferior = float(np.mean(difs <= -delta))     # H0: Δ ≤ −δ
    p_superior = float(np.mean(difs >= delta))      # H0: Δ ≥ δ
    return {"p_inferior": p_inferior, "p_superior": p_superior, "p": max(p_inferior, p_superior)}


def holm(pvalores) -> np.ndarray:
    """p-valores ajustados por Holm (step-down), na ordem original."""
    p = np.asarray(pvalores, dtype=float)
    m = len(p)
    ordem = np.argsort(p, kind="stable")
    ajustados = np.maximum.accumulate((m - np.arange(m)) * p[ordem])
    saida = np.empty(m)
    saida[ordem] = np.minimum(ajustados, 1.0)
    return saida


def mcnemar(y, pred_a, pred_b) -> dict:
    """Teste exato de McNemar sobre as discordâncias de acerto: as discordâncias pendem para um lado?"""
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    acerto_a, acerto_b = pred_a == y, pred_b == y
    b = int(np.sum(acerto_a & ~acerto_b))       # só a própria acerta
    c = int(np.sum(~acerto_a & acerto_b))       # só a biblioteca acerta
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return {"so_propria_acerta": b, "so_biblioteca_acerta": c, "p": float(p),
            "concordancia": float(np.mean(pred_a == pred_b))}


def bootstrap_razao_tempos(tempos_a, tempos_b, n_bootstrap: int, semente: int, nivel: float) -> dict:
    """Razão mediana(a) / mediana(b), com IC reamostrando as repetições de cada lado."""
    a, b = np.asarray(tempos_a, dtype=float), np.asarray(tempos_b, dtype=float)
    rng = np.random.default_rng(semente)
    ra = np.median(a[rng.integers(0, len(a), size=(n_bootstrap, len(a)))], axis=1)
    rb = np.median(b[rng.integers(0, len(b), size=(n_bootstrap, len(b)))], axis=1)
    lo, hi = ic_percentil(ra / rb, nivel)
    return {"razao": float(np.median(a) / np.median(b)), "ic_inf": lo, "ic_sup": hi}
