"""Paridade da regressão logística L2. Pulados enquanto a implementação estiver pendente.

O objetivo é o mesmo do sklearn (convexo, mínimo único), então, bem convergidas, as duas devem dar as
mesmas probabilidades até a tolerância; o otimizador pode ser outro.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

from conftest import ajustar
from scratch import LogisticRegression


@pytest.fixture
def dados():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 5))
    w = np.array([1.5, -2.0, 0.5, 0.0, 1.0])
    y = (rng.random(300) < 1 / (1 + np.exp(-(X @ w - 0.3)))).astype(int)
    return X, y, rng.normal(size=(50, 5))


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("esparso", [False, True])
def test_mesmas_probabilidades(dados, C, esparso):
    X, y, X_te = dados
    if esparso:
        X, X_te = csr_matrix(X), csr_matrix(X_te)
    meu = ajustar(LogisticRegression(C=C, tol=1e-8, max_iter=100_000), X, y)
    sk = SkLogisticRegression(C=C, tol=1e-10, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te), atol=1e-3)
    np.testing.assert_allclose(np.ravel(meu.coef_), sk.coef_.ravel(), atol=1e-2)
    np.testing.assert_allclose(np.ravel(meu.intercept_), sk.intercept_, atol=1e-2)


def test_interface(dados):
    X, y, X_te = dados
    meu = ajustar(LogisticRegression(), X, y)
    proba = meu.predict_proba(X_te)
    assert proba.shape == (len(X_te), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    assert np.ravel(meu.coef_).shape == (X.shape[1],)
    assert meu.n_iter_ is not None
    assert set(meu.predict(X_te)) <= set(meu.classes_)
