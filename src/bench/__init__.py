"""Maquinário do experimento, comum às duas implementações."""

from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]


class ConfigPendente(RuntimeError):
    """Um valor de configs/ ainda é `null` e a etapa precisa dele."""


def carregar_config(nome: str = "experimento") -> dict:
    with open(RAIZ / "configs" / f"{nome}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def exigir(cfg: dict, chave: str):
    """Lê `cfg["a"]["b"]` a partir de "a.b" e para com uma mensagem clara se o valor for null."""
    valor = cfg
    for parte in chave.split("."):
        valor = valor[parte]
    if valor is None:
        raise ConfigPendente(f"defina `{chave}` em configs/experimento.yaml antes de rodar esta etapa")
    return valor


def iniciar() -> dict:
    """Início de todo script: lê o config, fixa as threads ANTES de o NumPy ser importado e
    configura o log (só contagens e métricas, nunca texto de postagem)."""
    import logging
    import warnings

    from bench.timing import fixar_threads

    cfg = carregar_config()
    fixar_threads(cfg["tempo"]["threads"])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    # aviso de convergência do sklearn uma vez só: o número de iterações já vai para os resultados
    warnings.filterwarnings("once", message=".*Maximum iterations.*")
    return cfg


def semente(cfg: dict, proposito: str) -> int:
    """Semente derivada da global para um propósito ("folds", "bootstrap", "mlp"...): reproduzível e
    independente entre propósitos."""
    import zlib

    import numpy as np

    estado = np.random.SeedSequence([cfg["semente"], zlib.crc32(proposito.encode())]).generate_state(1)
    return int(estado[0])


def params_tfidf(cfg: dict) -> dict:
    t = cfg["tfidf"]
    return {"min_df": exigir(cfg, "tfidf.min_df"), "lowercase": t["lowercase"],
            "smooth_idf": t["smooth_idf"], "sublinear_tf": t["sublinear_tf"], "norm": t["norm"]}


def caminho(cfg: dict, nome: str) -> Path:
    """Caminho absoluto de `caminhos.<nome>` (raw, processed, results), criado se não existir."""
    p = RAIZ / cfg["caminhos"][nome]
    p.mkdir(parents=True, exist_ok=True)
    return p
