"""Paridade do Naive Bayes gaussiano: determinístico, tem de dar o mesmo resultado (allclose).
Pulados enquanto pendente."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

from conftest import ajustar
from scratch import GaussianNB


@pytest.mark.parametrize("var_smoothing", [1e-9, 1e-5, 1e-2])
def test_mesmos_parametros_e_probabilidades(continuo, var_smoothing):
    X, y, X_te = continuo
    meu = ajustar(GaussianNB(var_smoothing=var_smoothing), X, y)
    sk = SkGaussianNB(var_smoothing=var_smoothing).fit(X, y)
    np.testing.assert_array_equal(meu.classes_, sk.classes_)
    np.testing.assert_allclose(meu.class_prior_, sk.class_prior_)
    np.testing.assert_allclose(meu.theta_, sk.theta_)
    np.testing.assert_allclose(meu.var_, sk.var_)
    np.testing.assert_allclose(meu.epsilon_, sk.epsilon_)
    np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te))
    np.testing.assert_array_equal(meu.predict(X_te), sk.predict(X_te))


def test_atributo_constante_numa_classe():
    # variância zero numa classe: só o var_smoothing evita divisão por zero
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [3.0, 5.0], [4.0, 6.0], [5.0, 7.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    meu = ajustar(GaussianNB(), X, y)
    sk = SkGaussianNB().fit(X, y)
    X_te = np.array([[1.0, 1.0], [4.0, 3.0]])
    np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te))


def test_entrada_esparsa(tfidf_esparso):
    X, y, X_te = tfidf_esparso
    meu = ajustar(GaussianNB(), X, y)
    sk = SkGaussianNB().fit(X.toarray(), y)
    np.testing.assert_allclose(meu.predict_proba(csr_matrix(X_te)), sk.predict_proba(X_te.toarray()))
