"""Métricas de desempenho. A principal é o F1 da classe positiva (1), usado também na seleção."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))


def todas(y_true, y_pred, proba_pos) -> dict:
    y_true = np.asarray(y_true)
    return {
        "f1": f1(y_true, y_pred),
        "precisao": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "revocacao": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "auc_roc": float(roc_auc_score(y_true, proba_pos)) if len(np.unique(y_true)) == 2 else float("nan"),
    }


def proba_positiva(modelo, proba: np.ndarray) -> np.ndarray:
    """Coluna de `predict_proba` da classe 1 (a ordem segue `classes_`)."""
    return proba[:, list(modelo.classes_).index(1)]
