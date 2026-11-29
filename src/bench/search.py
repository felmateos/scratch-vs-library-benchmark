"""Busca em grade: uma função só para os dois lados.

Mesmos folds, mesmo grid, mesma ordem de configurações, mesma semente; o único argumento que muda
entre os lados é `lado`. A predição é sempre o argmax de `predict_proba` (uma inferência só por
avaliação, e o mesmo critério de decisão nos dois lados).
"""

import itertools
import json

import numpy as np
import pandas as pd

from bench import library, metrics
from bench.timing import cronometrar


def configuracoes(grade: dict) -> list[dict]:
    """Produto cartesiano do grid, na ordem do YAML (é a ordem de desempate na seleção)."""
    chaves = list(grade)
    return [dict(zip(chaves, valores)) for valores in itertools.product(*(grade[k] for k in chaves))]


def chave(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def ajustar_e_prever(metodo, lado, params, X_tr, y_tr, X_ap, semente, lote):
    """Treina e faz a inferência uma vez. Devolve (modelo, proba_pos, pred, tempo_fit, tempo_proba)."""
    modelo = library.construir(metodo, lado, semente, lote, **params)
    _, t_fit = cronometrar(lambda: modelo.fit(X_tr, y_tr))
    proba, t_proba = cronometrar(lambda: modelo.predict_proba(X_ap))
    pred = np.asarray(modelo.classes_)[np.argmax(proba, axis=1)]
    return modelo, metrics.proba_positiva(modelo, proba), pred, t_fit, t_proba


def busca_em_grade(metodo: str, lado: str, grade: dict, fixos: dict, folds_dados: list,
                   semente: int, lote: int, ao_terminar=None) -> pd.DataFrame:
    """`folds_dados`: lista de (X_treino, y_treino, X_validacao, y_validacao), um item por fold,
    já na representação do lado. Devolve uma linha por (configuração, fold)."""
    linhas = []
    for config_id, cfg in enumerate(configuracoes(grade)):
        params = {**fixos, **cfg}
        for fold, (X_tr, y_tr, X_va, y_va) in enumerate(folds_dados):
            modelo, proba_pos, pred, t_fit, t_proba = ajustar_e_prever(
                metodo, lado, params, X_tr, y_tr, X_va, semente, lote)
            linha = {
                "metodo": metodo, "lado": lado, "config_id": config_id, "params": chave(cfg),
                "fold": fold, **metrics.todas(y_va, pred, proba_pos),
                "tempo_fit": t_fit, "tempo_proba": t_proba, "n_validacao": len(y_va),
                "n_iter": getattr(modelo, "n_iter_", None),
            }
            linhas.append(linha)
            if ao_terminar:
                ao_terminar(linha)
    return pd.DataFrame(linhas)


def melhor_configuracao(resultados: pd.DataFrame) -> tuple[int, dict, float]:
    """Maior F1 médio entre os folds; empate → a primeira configuração na ordem do grid.
    Devolve (config_id, params do grid, F1 médio)."""
    medias = resultados.groupby("config_id")["f1"].mean().sort_index()
    config_id = int(medias.idxmax())                # idxmax devolve a primeira ocorrência do máximo
    params = json.loads(resultados.loc[resultados["config_id"] == config_id, "params"].iloc[0])
    return config_id, params, float(medias.loc[config_id])
