"""Paridade da MLP com o MLPClassifier alinhado de bench/library.py. Pulados enquanto pendente.

O que se confere:
- forward pass: com os MESMOS pesos, `predict_proba` igual ao do sklearn
- inicialização e treino: com a mesma semente, mesmos pesos iniciais e mesma curva de perda
- desempenho comparável num problema simples
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bench.library import biblioteca
from conftest import ajustar
from scratch import MLP

PARAMS = dict(hidden_layer_sizes=(8,), alpha=1e-4, learning_rate_init=0.5, max_iter=500, tol=1e-6,
              n_iter_no_change=20)


@pytest.fixture
def dados():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 4))
    y = ((X[:, 0] ** 2 + X[:, 1] ** 2) < 1.4).astype(int)        # não linear
    return X[:300], y[:300], X[300:], y[300:]


@pytest.mark.parametrize("esparso", [False, True])
def test_forward_pass_com_os_mesmos_pesos(dados, esparso):
    X, y, X_te, _ = dados
    sk = biblioteca("mlp", semente=0, lote=0, **PARAMS).fit(X, y)
    meu = ajustar(MLP(random_state=0, **PARAMS), X, y)
    meu.coefs_ = [w.copy() for w in sk.coefs_]
    meu.intercepts_ = [b.copy() for b in sk.intercepts_]
    if esparso:
        X_te = csr_matrix(X_te)
    np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te), atol=1e-10)


@pytest.mark.parametrize("esparso", [False, True])
def test_mesma_semente_mesmo_treino(dados, esparso):
    X, y, X_te, _ = dados
    if esparso:
        X, X_te = csr_matrix(X), csr_matrix(X_te)
    params = {**PARAMS, "max_iter": 50, "tol": 0.0}
    sk = biblioteca("mlp", semente=7, lote=0, **params).fit(X, y)
    meu = ajustar(MLP(random_state=7, **params), X, y)
    assert meu.n_iter_ == sk.n_iter_
    np.testing.assert_allclose(meu.loss_curve_, sk.loss_curve_, rtol=1e-9)
    for a, b in zip(meu.coefs_ + meu.intercepts_, sk.coefs_ + sk.intercepts_):
        np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te), atol=1e-9)


# treino até convergir: com poucas épocas os dois lados ainda estão no platô inicial e a acurácia é ruído
PARAMS_CONVERGIDO = dict(hidden_layer_sizes=(16,), alpha=1e-4, learning_rate_init=1.0, max_iter=5000, tol=1e-7,
                         n_iter_no_change=50)


@pytest.mark.parametrize("semente", [0, 1, 2])
def test_desempenho_comparavel(dados, semente):
    X, y, X_te, y_te = dados
    sk = biblioteca("mlp", semente=semente, lote=0, **PARAMS_CONVERGIDO).fit(X, y)
    meu = ajustar(MLP(random_state=semente, **PARAMS_CONVERGIDO), X, y)
    acc_meu = np.mean(meu.predict(X_te) == y_te)
    acc_sk = np.mean(sk.predict(X_te) == y_te)
    assert acc_sk > 0.9                                  # o problema é aprendível nesta configuração
    assert abs(acc_meu - acc_sk) <= 0.05, (acc_meu, acc_sk)
    assert abs(meu.loss_ - sk.loss_) <= 0.01, (meu.loss_, sk.loss_)


def test_interface_e_perda(dados):
    X, y, X_te, _ = dados
    meu = ajustar(MLP(random_state=0, **PARAMS), X, y)
    assert [w.shape for w in meu.coefs_] == [(4, 8), (8, 1)]
    assert [b.shape for b in meu.intercepts_] == [(8,), (1,)]
    assert len(meu.loss_curve_) == meu.n_iter_
    assert meu.loss_curve_[-1] < meu.loss_curve_[0]
    np.testing.assert_allclose(meu.predict_proba(X_te).sum(axis=1), 1)


def test_mesma_semente_mesmo_resultado(dados):
    X, y, X_te, _ = dados
    a = ajustar(MLP(random_state=3, **PARAMS), X, y).predict_proba(X_te)
    b = ajustar(MLP(random_state=3, **PARAMS), X, y).predict_proba(X_te)
    np.testing.assert_array_equal(a, b)
